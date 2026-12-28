#Комплексная проверка утечек в будущее (look-ahead leakage):
#  A) временные инварианты сгенерированных данных
#  B) accounts_per_phone не учитывает будущие регистрации
#  C) паритет признаков train vs serve на выборке возвратов
#  D) serving: вставка будущих событий в БД не меняет признаки возврата (с откатом)
import bisect
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import conftest  # noqa: F401
import numpy as np
import pandas as pd
import psycopg2

from fraudcore.features import build_features, ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES
from training.train_v5 import load_events, PointInTimeAggregator
from training.train_v6 import build_dataset_v6
from onnx_pipeline_3_ import (
    get_transaction_features, get_point_in_time_aggregates, get_graph_features,
)

DB = dict(host=os.getenv('DB_HOST', 'localhost'), port=int(os.getenv('DB_PORT', '5433')),
          dbname=os.getenv('DB_NAME', 'fraudreturn'), user=os.getenv('DB_USER', 'postgres'),
          password=os.getenv('DB_PASSWORD', 'postgres'))
conn = psycopg2.connect(**DB)
ev = load_events(conn)
problems = []

#--- A) временные инварианты ---
m = ev['sessions'].merge(ev['clients'][['client_id', 'created_at']], on='client_id', suffixes=('', '_client'))
sess_before = int((m['login_timestamp'] < m['created_at_client']).sum())
print(f"A) сессий раньше регистрации клиента: {sess_before} (должно быть 0)")
if sess_before:
    problems.append('sessions before client creation')

#--- B) accounts_per_phone point-in-time ---
clients = ev['clients']
phone_created = {ph: sorted(g['created_at'].tolist()) for ph, g in clients.groupby('phone_hash')}
cid_phone = clients.set_index('client_id')['phone_hash']
ret = ev['returns'][ev['returns']['label'] != 'unknown'].copy()
agg = PointInTimeAggregator(ev)
future_cases, bad_cases = 0, 0
for _, r in ret.iterrows():
    ph = cid_phone.get(int(r['client_id']))
    total = int((clients['phone_hash'] == ph).sum()) if ph else 1
    before = max(1, bisect.bisect_left(phone_created.get(ph, []), r['created_at'])) if ph else 1
    if total != before:
        future_cases += 1
        got = agg.aggregates(int(r['client_id']), r['created_at'], ph)['accounts_per_phone']
        if got != before:
            bad_cases += 1
print(f"B) возвратов, где наивный COUNT(*) видел бы будущих клиентов: {future_cases}; "
      f"ошибок point-in-time aggregator: {bad_cases}")
if bad_cases:
    problems.append('accounts_per_phone leak')

#--- C) паритет train vs serve ---
df = build_dataset_v6(ev)
sample = df.sample(min(120, len(df)), random_state=11)
mismatch = {}
for _, tr in sample.iterrows():
    rid = int(tr['return_id'])
    tx = get_transaction_features(rid)
    row = tx.iloc[0]
    as_of = row['return_created_at']
    a = get_point_in_time_aggregates(int(row['client_id']), as_of, row.get('phone_hash'))
    a.update(get_graph_features(int(row['client_id']), as_of))
    raw = row.to_dict()
    if a.get('account_age_days_pit') is not None:
        raw['account_age_days'] = a['account_age_days_pit']
    if a.get('avg_order_amount_pit') is not None:
        raw['avg_order_amount'] = a['avg_order_amount_pit']
    if a.get('days_since_last_return') is not None:
        raw['days_since_last_return'] = a['days_since_last_return']
    sv = build_features(raw, a)
    for col in ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        v1, v2 = tr[col], sv[col]
        if isinstance(v1, (int, float, np.integer, np.floating)) and not isinstance(v1, bool):
            same = np.isclose(float(v1), float(v2), atol=1e-6)
        else:
            same = str(v1) == str(v2)
        if not same:
            mismatch[col] = mismatch.get(col, 0) + 1
print(f"C) train vs serve на {len(sample)} возвратах: расхождения: {mismatch or 'нет'}")
if mismatch:
    problems.append(f'train/serve mismatch: {mismatch}')

#--- D) будущие события в БД не меняют serving-признаки ---
from datetime import timedelta
TID_C, TID_O, TID_R = 990001, 990001, 990001
TID_S = 990001


def cleanup(cur):
    cur.execute("DELETE FROM chargebacks WHERE chargeback_id=%s OR client_id=%s", (TID_C, TID_C))
    cur.execute("DELETE FROM product_reviews WHERE review_id=%s OR client_id=%s", (TID_C, TID_C))
    cur.execute("DELETE FROM support_tickets WHERE ticket_id=%s OR client_id=%s", (TID_C, TID_C))
    cur.execute("DELETE FROM returns WHERE return_id=%s OR client_id=%s", (TID_R, TID_C))
    cur.execute("DELETE FROM orders WHERE order_id=%s OR client_id=%s", (TID_O, TID_C))
    cur.execute("DELETE FROM client_sessions WHERE session_id >= %s OR client_id=%s", (TID_S, TID_C))
    cur.execute("DELETE FROM clients WHERE client_id=%s", (TID_C,))
    cur.execute("DELETE FROM client_sessions WHERE device_id = 'dev_future_leak' OR ip_address = '203.0.113.99'")


target = df.sample(1, random_state=5).iloc[0]
rid = int(target['return_id'])
tx = get_transaction_features(rid)
row = tx.iloc[0]
client_id = int(row['client_id'])
as_of = row['return_created_at']
phone = row.get('phone_hash')


def serving_features():
    a = get_point_in_time_aggregates(client_id, as_of, phone)
    a.update(get_graph_features(client_id, as_of))
    raw = row.to_dict()
    if a.get('account_age_days_pit') is not None:
        raw['account_age_days'] = a['account_age_days_pit']
    if a.get('avg_order_amount_pit') is not None:
        raw['avg_order_amount'] = a['avg_order_amount_pit']
    if a.get('days_since_last_return') is not None:
        raw['days_since_last_return'] = a['days_since_last_return']
    return build_features(raw, a), a


before_feats, before_agg = serving_features()
cur = conn.cursor()
cleanup(cur)
conn.commit()
try:
    cur.execute("""INSERT INTO clients (client_id, account_age_days, total_orders, total_returns,
                   global_return_rate, avg_order_amount, phone_hash, created_at)
                   VALUES (%s, 0, 0, 0, 0, 0, %s, %s)""",
                (TID_C, phone, as_of + timedelta(days=1)))
    cur.execute("""INSERT INTO client_sessions (session_id, client_id, ip_address, device_id,
                   device_fingerprint, is_emulator, login_timestamp, device_first_seen_at, created_at)
                   VALUES (%s, %s, '203.0.113.99', 'dev_future_leak', 'x', TRUE, %s, %s, %s)""",
                (TID_S, client_id, as_of + timedelta(minutes=1), as_of + timedelta(minutes=1), as_of + timedelta(minutes=1)))
    cur.execute("""INSERT INTO client_sessions (session_id, client_id, ip_address, device_id,
                   device_fingerprint, is_emulator, login_timestamp, device_first_seen_at, created_at)
                   VALUES (%s, %s, '203.0.113.99', 'dev_future_leak', 'x', TRUE, %s, %s, %s)""",
                (TID_S + 1, client_id, as_of, as_of, as_of))  # ровно в момент возврата — тоже не должно учитываться
    cur.execute("""INSERT INTO client_sessions (session_id, client_id, ip_address, device_id,
                   device_fingerprint, is_emulator, login_timestamp, device_first_seen_at, created_at)
                   VALUES (%s, %s, '203.0.113.99', 'dev_future_leak', 'x', TRUE, %s, %s, %s)""",
                (TID_S + 2, TID_C, as_of + timedelta(days=1), as_of + timedelta(days=1), as_of + timedelta(days=1)))
    cur.execute("""INSERT INTO orders (order_id, client_id, order_amount, items_count, discount_amount,
                   payment_method, order_timestamp, orders_last_30d, product_category, is_electronics,
                   shipping_region, region_risk_score, delivery_city, distance_from_registration_km,
                   card_country_mismatch, delivery_address_type, is_address_match, created_at)
                   VALUES (%s, %s, 77777, 9, 5000, 'crypto', %s, 9, 'Электроника', TRUE, 'FarEast', 0.9,
                   'FarEast', 999, TRUE, 'pickup_point', FALSE, %s)""",
                (TID_O, client_id, as_of + timedelta(hours=2), as_of + timedelta(hours=2)))
    cur.execute("""INSERT INTO returns (return_id, order_id, client_id, returns_last_30d, return_rate_last_30d,
                   days_since_last_return, days_since_purchase, return_channel, has_receipt, tags_removed,
                   missing_components, claimed_reason, created_at, label, label_source, labeled_at, fraud_pattern)
                   VALUES (%s, %s, %s, 9, 1.0, 0, 0, 'online', FALSE, TRUE, TRUE, 'Брак', %s,
                   'confirmed_fraud', 'chargeback', %s, 'price_arbitrage')""",
                (TID_R, TID_O, client_id, as_of + timedelta(hours=3), as_of + timedelta(days=30)))
    cur.execute("""INSERT INTO support_tickets (ticket_id, client_id, order_id, subject, message_text,
                   sentiment_score, has_threat, has_legal_claim, threat_language_detected, legal_claim_threat, created_at)
                   VALUES (%s, %s, %s, 'x', 'x', -1, TRUE, TRUE, TRUE, TRUE, %s)""",
                (TID_C, client_id, TID_O, as_of + timedelta(hours=1)))
    cur.execute("""INSERT INTO product_reviews (review_id, client_id, order_id, rating, review_text,
                   is_negative, similarity_score, created_at)
                   VALUES (%s, %s, %s, 1, 'x', TRUE, 0.99, %s)""",
                (TID_C, client_id, TID_O, as_of + timedelta(hours=1)))
    cur.execute("""INSERT INTO chargebacks (chargeback_id, order_id, client_id, chargeback_amount,
                   chargeback_reason, status, chargeback_date, created_at)
                   VALUES (%s, %s, %s, 77777, 'Fraud', 'RESOLVED', %s, %s)""",
                (TID_C, TID_O, client_id, as_of + timedelta(hours=1), as_of + timedelta(hours=1)))
    conn.commit()
    after_feats, after_agg = serving_features()
    diffs = {k: (before_feats[k], after_feats[k]) for k in before_feats if before_feats[k] != after_feats[k]}
    print(f"D) после вставки будущих событий (клиент/сессии/заказ/возврат/тикет/отзыв/чарджбэк, "
          f"в т.ч. ровно в момент возврата): изменённых признаков {len(diffs)}")
    if diffs:
        print('  различия:', diffs)
        problems.append('future events affect serving features')
finally:
    cleanup(cur)
    conn.commit()
    cur.close()
    conn.close()

print('\nИТОГ:', 'УТЕЧЕК НЕ НАЙДЕНО' if not problems else f'ПРОБЛЕМЫ: {problems}')
sys.exit(1 if problems else 0)
