#E2E-проверка ML-пути: seed БД → запуск api.py → запросы к FastAPI
#Запуск: python scripts/e2e_check.py (нужен доступный Postgres и установленные requirements)
import os
import subprocess
import sys
import time

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DB_ENV = {
    'DB_HOST': os.getenv('DB_HOST', 'localhost'),
    'DB_PORT': os.getenv('DB_PORT', '5433'),
    'DB_NAME': os.getenv('DB_NAME', 'fraudreturn'),
    'DB_USER': os.getenv('DB_USER', 'postgres'),
    'DB_PASSWORD': os.getenv('DB_PASSWORD', 'postgres'),
}
TOKEN = os.getenv('INTERNAL_API_TOKEN', 'e2e-test-token')
BASE = 'http://127.0.0.1:8000'


def run_seed():
    env = {**os.environ, **DB_ENV}
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'seed_data.py')], env=env, cwd=ROOT)
    assert r.returncode == 0, 'seed failed'


def start_api():
    env = {**os.environ, **DB_ENV, 'INTERNAL_API_TOKEN': TOKEN}
    proc = subprocess.Popen(
        [sys.executable, '-m', 'uvicorn', 'api:app', '--host', '127.0.0.1', '--port', '8000'],
        cwd=ROOT, env=env,
    )
    for _ in range(60):
        try:
            r = httpx.get(f'{BASE}/health', timeout=2)
            if r.status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError('API did not start')


def main():
    run_seed()
    proc = start_api()
    ok = True
    try:
        h = httpx.get(f'{BASE}/health', timeout=10).json()
        print('health:', h)
        assert h['fraud_v4_loaded'], 'v4 model not loaded'

        #без токена → 401
        r = httpx.post(f'{BASE}/api/predict-fraud-payload', json={'client_id': 1, 'order_id': 1}, timeout=10)
        assert r.status_code == 401, f'expected 401 without token, got {r.status_code}'
        print('OK: no-token request rejected (401)')

        #load-models с произвольным путём → отказ
        r = httpx.post(f'{BASE}/api/load-models', headers={'X-Internal-Token': TOKEN},
                       json={'model_path': '../../etc/passwd', 'model_type': 'fraud'}, timeout=10)
        assert r.status_code == 200 and not r.json()['success'], 'arbitrary model path accepted!'
        print('OK: arbitrary model path rejected')

        #находим реальный возврат в БД
        import psycopg2
        conn = psycopg2.connect(host=DB_ENV['DB_HOST'], port=DB_ENV['DB_PORT'],
                                dbname=DB_ENV['DB_NAME'], user=DB_ENV['DB_USER'],
                                password=DB_ENV['DB_PASSWORD'])
        cur = conn.cursor()
        cur.execute('SELECT return_id, client_id, order_id FROM returns LIMIT 1')
        row = cur.fetchone()
        conn.close()
        assert row, 'no returns in DB'
        return_id, client_id, order_id = row

        #главный тест: скор реально от модели
        r = httpx.post(f'{BASE}/api/predict-fraud-payload', headers={'X-Internal-Token': TOKEN},
                       json={'client_id': client_id, 'order_id': order_id, 'return_id': return_id}, timeout=60)
        body = r.json()
        print('predict:', body)
        assert body['success'], f'prediction failed: {body.get("error")}'
        assert body['probability_fraud'] is not None
        assert body['decision'] in ('APPROVE', 'REVIEW', 'BLOCK')
        assert body['top_features'], 'no SHAP features returned'
        print(f'OK: model scored return {return_id}: prob={body["probability_fraud"]}, decision={body["decision"]}')

        #predict по return_id
        r = httpx.post(f'{BASE}/api/predict-fraud-v4', headers={'X-Internal-Token': TOKEN},
                       json={'return_id': return_id}, timeout=60)
        body = r.json()
        assert body['success'], f'v4 predict failed: {body.get("error")}'
        print(f'OK: predict-fraud-v4: prob={body["probability_fraud"]}, decision={body["decision"]}')
    except AssertionError as e:
        ok = False
        print('FAIL:', e)
    finally:
        proc.terminate()
        proc.wait(timeout=15)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
