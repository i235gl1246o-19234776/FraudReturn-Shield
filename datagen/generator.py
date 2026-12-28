#Честный симулятор возвратов: повторные клиенты, общие IP/устройства, вероятностные
#сигналы (без идеальной разделимости), таксономия меток и отложенные chargeback-метки.
#
#Запуск:  python -m datagen.generator --clients 1200 --seed 42
#Данные пишутся в Postgres (схема из seed_data.py). Метки: returns.label.
#
#Отличия от старого генератора (modelv4.1.py):
#  - клиент имеет ИСТОРИЮ (много заказов), а не одну транзакцию
#  - фрод-сигналы вероятностные и пересекаются с легит-поведением
#  - часть фрода остаётся unknown (selection bias, как в жизни)
#  - chargeback приходит через 30-90 дней -> подтверждённая метка с задержкой
#  - признаки НЕ хранятся готовыми: их считает fraudcore из событий (train=serve)

import argparse
import hashlib
import math
import os
import random
from datetime import datetime, timedelta

import psycopg2
from psycopg2.extras import execute_batch

from fraudcore.vocab import (
    CATEGORIES, CLAIMED_REASONS, ADDRESS_TYPES, RETURN_CHANNELS, REGION_RISK,
)

NOW = datetime.now()

REGIONS = list(REGION_RISK.keys())
CITIES = {'Moscow': (55.75, 37.62), 'SPB': (59.93, 30.33), 'South': (45.03, 38.98),
          'Siberia': (55.03, 82.92), 'FarEast': (43.12, 131.89)}


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    d_lat, d_lon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(d_lat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class ReturnFraudSimulator:
    def __init__(self, seed=42, n_clients=1200):
        self.rng = random.Random(seed)
        self.n_clients = n_clients
        self.clients = []
        self.orders = []
        self.returns = []
        self.sessions = []
        self.tickets = []
        self.reviews = []
        self.chargebacks = []

    #--- профили ---
    def _make_client(self, cid, kind, ring=None, household_ip=None):
        if kind == 'ring':
            age = self.rng.randint(30, 700)          # кольца существуют весь год, не только в конце
        else:
            age = self.rng.randint(20, 730)
        region = self.rng.choice(REGIONS)
        lat, lng = CITIES[region]
        lat += self.rng.uniform(-0.4, 0.4)
        lng += self.rng.uniform(-0.4, 0.4)
        phone = f'+79{self.rng.randint(10**8, 10**9 - 1)}'
        if ring is not None:
            phone = ring['phone']  # общий телефон на кольцо
        return {
            'client_id': cid, 'kind': kind, 'ring': ring,
            'account_age_days': age,
            'created_at': NOW - timedelta(days=age),
            'region': region, 'lat': lat, 'lng': lng,
            'phone_hash': hashlib.sha256(phone.encode()).hexdigest(),
            'preferred_category': self.rng.choices(
                CATEGORIES, weights=[0.28, 0.32, 0.14, 0.10, 0.09, 0.07])[0],
            'home_ip': household_ip or f'10.{self.rng.randint(0, 255)}.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}',
            'home_device': f'dev_{cid:05d}_{self.rng.randint(100, 999)}',
        }

    def _make_ring(self, ring_id, size):
        return {
            'ring_id': ring_id,
            'ips': [f'185.220.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}'
                    for _ in range(self.rng.randint(1, 2))],
            'devices': [f'emu_{ring_id}_{i}' for i in range(self.rng.randint(1, 2))],
            'phone': f'+79{self.rng.randint(10**8, 10**9 - 1)}',
            'device_first_seen': NOW - timedelta(days=self.rng.randint(60, 365)),
        }

    #--- события ---
    def _order_time(self, client):
        start = max(client['created_at'], NOW - timedelta(days=365))
        span = max(1, (NOW - timedelta(days=3) - start).days)
        ts = start + timedelta(days=self.rng.randint(0, span),
                               hours=self.rng.randint(0, 23), minutes=self.rng.randint(0, 59))
        if client['kind'] == 'ring' and self.rng.random() < 0.45:
            ts = ts.replace(hour=self.rng.choice([0, 1, 2, 3, 4, 5]))
        return ts

    def _gen_order(self, client, oid):
        kind = client['kind']
        cat = client['preferred_category']
        if kind == 'ring' and self.rng.random() < 0.7:
            cat = 'Электроника'
        if kind == 'friendly' and self.rng.random() < 0.6:
            cat = 'Одежда'
        base = {'Электроника': 9.6, 'Одежда': 8.2, 'Косметика': 7.6,
                'Книги': 6.9, 'Спорттовары': 8.4, 'Продукты питания': 7.2}[cat]
        amount = round(self.rng.lognormvariate(base, 0.75), 2)
        amount = min(amount, 250000)
        items = self.rng.randint(1, 3)
        if kind == 'friendly' and cat == 'Одежда' and self.rng.random() < 0.5:
            items = self.rng.randint(3, 8)  # массовые примерки
        if kind == 'ring':
            items = self.rng.randint(1, 2)
            amount = max(amount, self.rng.uniform(15000, 60000))  # дорогой товар

        discount_pct = self.rng.uniform(0, 12)
        if kind == 'ring' and self.rng.random() < 0.8:
            discount_pct = self.rng.uniform(22, 45)  # abuse скидок первого заказа
        elif self.rng.random() < 0.15:
            discount_pct = self.rng.uniform(10, 25)

        ts = self._order_time(client)
        d_lat = client['lat'] + self.rng.uniform(-0.15, 0.15)
        d_lng = client['lng'] + self.rng.uniform(-0.15, 0.15)
        region = client['region']
        if kind == 'ring' and self.rng.random() < 0.4:
            region = self.rng.choice(REGIONS)
            d_lat, d_lng = CITIES[region]
            d_lat += self.rng.uniform(-0.3, 0.3)
            d_lng += self.rng.uniform(-0.3, 0.3)
        dist = haversine(client['lat'], client['lng'], d_lat, d_lng)

        payment = self.rng.choices(['card', 'sbp', 'cash', 'electronic_wallet'],
                                   weights=[0.55, 0.25, 0.12, 0.08])[0]
        addr_type = self.rng.choices(ADDRESS_TYPES, weights=[0.62, 0.22, 0.16])[0]
        address_match = self.rng.random() > (0.35 if kind == 'ring' else 0.06)

        order = {
            'order_id': oid, 'client_id': client['client_id'],
            'order_amount': amount, 'items_count': items,
            'discount_amount': round(amount * discount_pct / 100, 2),
            'payment_method': payment, 'order_timestamp': ts,
            'product_category': cat, 'is_electronics': cat == 'Электроника',
            'shipping_region': region,
            'delivery_city': region, 'delivery_lat': d_lat, 'delivery_lng': d_lng,
            'distance_from_registration_km': round(dist, 2),
            'card_country_mismatch': self.rng.random() < (0.3 if kind == 'ring' else 0.04),
            'delivery_address_type': addr_type,
            'is_address_match': address_match,
            'address_match_score': round(self.rng.uniform(0.8, 1.0) if address_match
                                         else self.rng.uniform(0.1, 0.6), 2),
            'region_risk_score': REGION_RISK[region],
            'orders_last_30d': 0, 'amount_deviation': 0,
            'payment_card_bin': str(self.rng.randint(100000, 999999)),
            'card_issuing_country': 'RU' if self.rng.random() > 0.08 else 'US',
        }
        self.orders.append(order)
        self._gen_sessions(client, order)
        return order

    def _gen_sessions(self, client, order):
        kind = client['kind']
        n = self.rng.randint(1, 3)
        for _ in range(n):
            if kind == 'ring':
                ip = self.rng.choice(client['ring']['ips'])
                device = self.rng.choice(client['ring']['devices'])
                emulator = self.rng.random() < 0.55
                first_seen = client['ring']['device_first_seen']
            else:
                ip = client['home_ip'] if self.rng.random() < 0.85 else \
                    f'10.{self.rng.randint(0, 255)}.{self.rng.randint(0, 255)}.{self.rng.randint(1, 254)}'
                device = client['home_device'] if self.rng.random() < 0.9 else \
                    f'dev_{client["client_id"]}_new_{self.rng.randint(100, 999)}'
                emulator = self.rng.random() < 0.01
                first_seen = client['created_at']
            ts = order['order_timestamp'] - timedelta(hours=self.rng.randint(0, 48))
            self.sessions.append({
                'client_id': client['client_id'], 'ip_address': ip, 'device_id': device,
                'device_fingerprint': hashlib.md5(device.encode()).hexdigest(),
                'is_emulator': emulator, 'user_agent': 'Mozilla/5.0 (demo)',
                'login_timestamp': ts, 'is_new_device': device != client['home_device'],
                'device_first_seen_at': first_seen,
            })

    def _gen_return(self, client, order, rid):
        kind = client['kind']
        p_return = {'normal': 0.08, 'friendly': 0.45, 'ring': 0.75}[kind]
        if self.rng.random() > p_return:
            return
        days = {'normal': int(self.rng.gauss(14, 5)),
                'friendly': self.rng.randint(3, 12),
                'ring': self.rng.randint(0, 3)}[kind]
        days = max(0, min(30, days))
        created = order['order_timestamp'] + timedelta(days=days, hours=self.rng.randint(0, 23))
        if created > NOW:
            return

        if kind == 'normal':
            reason = self.rng.choices(
                ['Не подошёл размер', 'Передумал', 'Брак', 'Не соответствует описанию', 'Нашел дешевле'],
                weights=[0.35, 0.30, 0.15, 0.12, 0.08])[0]
            receipt, tags, missing = self.rng.random() < 0.95, self.rng.random() < 0.03, self.rng.random() < 0.02
            label, source = 'legit', 'generator'
        elif kind == 'friendly':
            reason = self.rng.choices(['Не подошёл размер', 'Брак', 'Передумал'],
                                      weights=[0.55, 0.30, 0.15])[0]
            receipt = self.rng.random() < 0.85
            tags = self.rng.random() < 0.55       # wardrobing: бирки срезаны
            missing = self.rng.random() < 0.25
            label, source = 'friendly_fraud', 'generator'
            if self.rng.random() < 0.35:
                label, source = 'unknown', None   # не выявлен
        else:
            reason = self.rng.choices(['Не получил товар', 'Брак', 'Не работает', 'Первый заказ', 'Потерял чек'],
                                      weights=[0.30, 0.25, 0.20, 0.15, 0.10])[0]
            receipt = self.rng.random() < 0.45
            tags = self.rng.random() < 0.4
            missing = self.rng.random() < 0.45
            label, source = 'organized_fraud', 'generator'
            if self.rng.random() < 0.30:
                label, source = 'unknown', None

        ret = {
            'return_id': rid, 'order_id': order['order_id'], 'client_id': client['client_id'],
            'days_since_purchase': days,
            'return_channel': self.rng.choice(RETURN_CHANNELS),
            'has_receipt': receipt, 'tags_removed': tags, 'missing_components': missing,
            'claimed_reason': reason, 'created_at': created,
            'label': label, 'label_source': source,
            'labeled_at': created if source else None,
            'returns_last_30d': 0, 'return_rate_last_30d': 0, 'days_since_last_return': 999,
        }
        self.returns.append(ret)

        #отложенная метка: chargeback через 30-90 дней (если успел прийти)
        if label in ('friendly_fraud', 'organized_fraud'):
            p_cb = 0.12 if label == 'friendly_fraud' else 0.35
            if self.rng.random() < p_cb:
                cb_date = created + timedelta(days=self.rng.randint(30, 90))
                if cb_date <= NOW:
                    self.chargebacks.append({
                        'order_id': order['order_id'], 'client_id': client['client_id'],
                        'chargeback_amount': order['order_amount'],
                        'chargeback_reason': self.rng.choice(['Fraud', 'Not Received', 'Duplicate']),
                        'status': 'RESOLVED', 'chargeback_date': cb_date,
                    })
                    ret['label'], ret['label_source'], ret['labeled_at'] = \
                        'confirmed_fraud', 'chargeback', cb_date

        #тикеты и отзывы (вероятностные сигналы, не детерминированные)
        p_ticket = {'normal': 0.05, 'friendly': 0.25, 'ring': 0.30}[kind]
        if self.rng.random() < p_ticket:
            threat = self.rng.random() < (0.25 if kind != 'normal' else 0.02)
            legal = self.rng.random() < (0.30 if kind == 'ring' else 0.03)
            self.tickets.append({
                'client_id': client['client_id'], 'order_id': order['order_id'],
                'subject': 'Возврат товара', 'message_text': 'demo ticket',
                'sentiment_score': round(self.rng.uniform(-1, 0.2 if kind != 'normal' else 1), 2),
                'has_threat': threat, 'has_legal_claim': legal,
                'threat_language_detected': threat, 'legal_claim_threat': legal,
                'created_at': created + timedelta(hours=self.rng.randint(1, 72)),
            })
        p_review = {'normal': 0.20, 'friendly': 0.35, 'ring': 0.40}[kind]
        if self.rng.random() < p_review:
            rating = self.rng.randint(1, 2) if kind != 'normal' and self.rng.random() < 0.7 \
                else self.rng.randint(3, 5)
            self.reviews.append({
                'client_id': client['client_id'], 'order_id': order['order_id'],
                'rating': rating, 'review_text': 'demo review',
                'is_negative': rating <= 2,
                'similarity_score': round(self.rng.uniform(0.7, 0.98) if kind == 'ring'
                                          else self.rng.uniform(0, 0.4), 4),
                'created_at': created + timedelta(days=self.rng.randint(1, 10)),
            })

    #--- сборка ---
    def generate(self):
        cid, oid, rid = 1, 1, 1
        ring_id = 0
        n_rings = max(1, int(self.n_clients * 0.04 / 4))
        n_friendly = int(self.n_clients * 0.06)
        n_normal = self.n_clients - n_friendly - n_rings * 4

        #«семейные» общие IP: небольшой шум, чтобы графовые признаки не были идеальными
        household_ips = [f'10.250.{i}.{self.rng.randint(1, 254)}' for i in range(max(1, int(self.n_clients * 0.05)))]
        household_members = {}

        for _ in range(n_normal):
            hh = None
            if self.rng.random() < 0.08:
                hh = self.rng.choice(household_ips)
                household_members.setdefault(hh, []).append(cid)
            c = self._make_client(cid, 'normal', household_ip=hh); cid += 1
            self.clients.append(c)
            for _ in range(self.rng.randint(2, 25)):
                o = self._gen_order(c, oid); oid += 1
                self._gen_return(c, o, rid); rid += 1
        for _ in range(n_friendly):
            c = self._make_client(cid, 'friendly'); cid += 1
            self.clients.append(c)
            for _ in range(self.rng.randint(5, 30)):
                o = self._gen_order(c, oid); oid += 1
                self._gen_return(c, o, rid); rid += 1
        for _ in range(n_rings):
            ring = self._make_ring(ring_id, 4); ring_id += 1
            for _ in range(self.rng.randint(4, 7)):
                c = self._make_client(cid, 'ring', ring); cid += 1
                self.clients.append(c)
                for _ in range(self.rng.randint(2, 6)):
                    o = self._gen_order(c, oid); oid += 1
                    self._gen_return(c, o, rid); rid += 1

        #агрегаты для демо-UI (не используются обучением — оно считает point-in-time)
        by_client_orders = {}
        for o in self.orders:
            by_client_orders.setdefault(o['client_id'], []).append(o)
        for c in self.clients:
            os_ = by_client_orders.get(c['client_id'], [])
            c['total_orders'] = len(os_)
            c['avg_order_amount'] = round(sum(o['order_amount'] for o in os_) / max(1, len(os_)), 2)
        ret_by_client = {}
        for r in self.returns:
            ret_by_client.setdefault(r['client_id'], []).append(r)
        for c in self.clients:
            rs = ret_by_client.get(c['client_id'], [])
            c['total_returns'] = len(rs)
            c['global_return_rate'] = round(len(rs) / max(1, c['total_orders']), 4)
        return self

    def stats(self):
        labels = {}
        for r in self.returns:
            labels[r['label']] = labels.get(r['label'], 0) + 1
        return {
            'clients': len(self.clients), 'orders': len(self.orders), 'returns': len(self.returns),
            'sessions': len(self.sessions), 'tickets': len(self.tickets),
            'reviews': len(self.reviews), 'chargebacks': len(self.chargebacks),
            'labels': labels,
            'fraud_share_of_returns': round(sum(v for k, v in labels.items()
                                                if k != 'legit' and k != 'unknown')
                                          / max(1, len(self.returns)), 4),
        }

    #--- запись в БД ---
    def write_to_db(self, conn):
        cur = conn.cursor()
        execute_batch(cur, """
            INSERT INTO clients (client_id, account_age_days, total_orders, total_returns,
                global_return_rate, avg_order_amount, registration_city, client_lat, client_lng,
                phone_hash, created_at)
            VALUES (%(client_id)s, %(account_age_days)s, %(total_orders)s, %(total_returns)s,
                %(global_return_rate)s, %(avg_order_amount)s, %(region)s, %(lat)s, %(lng)s,
                %(phone_hash)s, %(created_at)s)
            ON CONFLICT (client_id) DO NOTHING""", self.clients)
        execute_batch(cur, """
            INSERT INTO orders (order_id, client_id, order_amount, items_count, discount_amount,
                payment_method, order_timestamp, amount_deviation, orders_last_30d,
                product_category, is_electronics, shipping_region, region_risk_score,
                delivery_city, delivery_lat, delivery_lng, distance_from_registration_km,
                payment_card_bin, card_issuing_country, card_country_mismatch,
                delivery_address_type, address_match_score, is_address_match)
            VALUES (%(order_id)s, %(client_id)s, %(order_amount)s, %(items_count)s, %(discount_amount)s,
                %(payment_method)s, %(order_timestamp)s, %(amount_deviation)s, %(orders_last_30d)s,
                %(product_category)s, %(is_electronics)s, %(shipping_region)s, %(region_risk_score)s,
                %(delivery_city)s, %(delivery_lat)s, %(delivery_lng)s, %(distance_from_registration_km)s,
                %(payment_card_bin)s, %(card_issuing_country)s, %(card_country_mismatch)s,
                %(delivery_address_type)s, %(address_match_score)s, %(is_address_match)s)
            ON CONFLICT (order_id) DO NOTHING""", self.orders)
        execute_batch(cur, """
            INSERT INTO returns (return_id, order_id, client_id, returns_last_30d, return_rate_last_30d,
                days_since_last_return, days_since_purchase, return_channel, has_receipt,
                tags_removed, missing_components, claimed_reason, created_at,
                label, label_source, labeled_at)
            VALUES (%(return_id)s, %(order_id)s, %(client_id)s, %(returns_last_30d)s, %(return_rate_last_30d)s,
                %(days_since_last_return)s, %(days_since_purchase)s, %(return_channel)s, %(has_receipt)s,
                %(tags_removed)s, %(missing_components)s, %(claimed_reason)s, %(created_at)s,
                %(label)s, %(label_source)s, %(labeled_at)s)
            ON CONFLICT (return_id) DO NOTHING""", self.returns)
        execute_batch(cur, """
            INSERT INTO client_sessions (client_id, ip_address, device_id, device_fingerprint,
                is_emulator, user_agent, login_timestamp, is_new_device, device_first_seen_at)
            VALUES (%(client_id)s, %(ip_address)s, %(device_id)s, %(device_fingerprint)s,
                %(is_emulator)s, %(user_agent)s, %(login_timestamp)s, %(is_new_device)s,
                %(device_first_seen_at)s)""", self.sessions)
        if self.tickets:
            execute_batch(cur, """
                INSERT INTO support_tickets (client_id, order_id, subject, message_text,
                    sentiment_score, has_threat, has_legal_claim, threat_language_detected,
                    legal_claim_threat, created_at)
                VALUES (%(client_id)s, %(order_id)s, %(subject)s, %(message_text)s,
                    %(sentiment_score)s, %(has_threat)s, %(has_legal_claim)s,
                    %(threat_language_detected)s, %(legal_claim_threat)s, %(created_at)s)""", self.tickets)
        if self.reviews:
            execute_batch(cur, """
                INSERT INTO product_reviews (client_id, order_id, rating, review_text,
                    is_negative, similarity_score, created_at)
                VALUES (%(client_id)s, %(order_id)s, %(rating)s, %(review_text)s,
                    %(is_negative)s, %(similarity_score)s, %(created_at)s)""", self.reviews)
        if self.chargebacks:
            execute_batch(cur, """
                INSERT INTO chargebacks (order_id, client_id, chargeback_amount,
                    chargeback_reason, status, chargeback_date)
                VALUES (%(order_id)s, %(client_id)s, %(chargeback_amount)s,
                    %(chargeback_reason)s, %(status)s, %(chargeback_date)s)""", self.chargebacks)
        #сдвигаем сиквенсы, чтобы новые записи (клиентские возвраты) не конфликтовали
        for table, col in [('clients', 'client_id'), ('orders', 'order_id'), ('returns', 'return_id')]:
            cur.execute(f"SELECT setval(pg_get_serial_sequence('{table}', '{col}'), "
                        f"(SELECT COALESCE(MAX({col}), 1) FROM {table}))")
        conn.commit()
        cur.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clients', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--wipe', action='store_true', help='очистить таблицы перед генерацией')
    args = ap.parse_args()

    params = {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': int(os.getenv('DB_PORT', '5432')),
        'database': os.getenv('DB_NAME', 'fraudreturn'),
        'user': os.getenv('DB_USER', 'postgres'),
        'password': os.getenv('DB_PASSWORD', 'postgres'),
    }
    sim = ReturnFraudSimulator(seed=args.seed, n_clients=args.clients).generate()
    print('Статистика:', sim.stats())
    conn = psycopg2.connect(**params)
    if args.wipe:
        cur = conn.cursor()
        cur.execute('TRUNCATE chargebacks, product_reviews, support_tickets, client_sessions, '
                    'returns, orders, user_accounts, clients RESTART IDENTITY CASCADE')
        conn.commit()
        cur.close()
    sim.write_to_db(conn)
    conn.close()
    print('OK: данные записаны в БД')


if __name__ == '__main__':
    main()
