#Проверка: размеченный фрод получает высокий скор, легит — низкий (через реальный инференс)
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import conftest  # noqa: F401
import psycopg2
from onnx_pipeline_3_ import OnnxFraudService

conn = psycopg2.connect(host=os.getenv('DB_HOST', 'localhost'), port=int(os.getenv('DB_PORT', '5433')),
                        dbname=os.getenv('DB_NAME', 'fraudreturn'), user=os.getenv('DB_USER', 'postgres'),
                        password=os.getenv('DB_PASSWORD', 'postgres'))
cur = conn.cursor()
cur.execute("""
    (SELECT return_id, label FROM returns WHERE label IN ('organized_fraud','confirmed_fraud') LIMIT 4)
    UNION ALL
    (SELECT return_id, label FROM returns WHERE label = 'friendly_fraud' LIMIT 3)
    UNION ALL
    (SELECT return_id, label FROM returns WHERE label = 'legit' LIMIT 4)
""")
rows = cur.fetchall()
conn.close()

s = OnnxFraudService()
fraud_probs, legit_probs = [], []
for rid, lab in rows:
    r = s.predict_for_return(rid)
    print(f"return {rid:>5} [{lab:>16}]: prob={r['probability_fraud']:.4f} decision={r['decision']}")
    if lab == 'legit':
        legit_probs.append(r['probability_fraud'])
    else:
        fraud_probs.append(r['probability_fraud'])

print(f"\nСредний скор фрода: {sum(fraud_probs)/len(fraud_probs):.4f}")
print(f"Средний скор легита: {sum(legit_probs)/len(legit_probs):.4f}")
assert sum(fraud_probs) / len(fraud_probs) > sum(legit_probs) / len(legit_probs)
print('OK: фрод скорится выше легита')
