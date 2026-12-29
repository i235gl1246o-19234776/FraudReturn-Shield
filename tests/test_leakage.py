#Тесты против утечек в будущее (look-ahead leakage):
#  - point-in-time агрегаты не меняются при добавлении будущих событий
#  - accounts_per_phone не учитывает клиентов, зарегистрированных после возврата
#  - граф не видит события с тем же timestamp (строгое «до момента возврата»)
#  - fraudcore не берёт итоговые поля clients (total_orders и т.п.) из raw
#  - детерминированный тай-брейк «последней сессии» при равных login_timestamp
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd

from fraudcore.features import build_features
from fraudcore.graph import build_point_in_time_graph, GRAPH_DEFAULTS
from training.train_v5 import PointInTimeAggregator

T = datetime(2026, 6, 1, 12, 0, 0)


def _events():
    """Минимальный набор событий: всё «прошлое» строго до T, «будущее» — после T."""
    clients = pd.DataFrame([
        {'client_id': 1, 'created_at': T - timedelta(days=100), 'phone_hash': 'phone_A'},
        {'client_id': 2, 'created_at': T - timedelta(days=90), 'phone_hash': 'phone_A'},
    ])
    orders = pd.DataFrame([
        {'order_id': 10, 'client_id': 1, 'order_timestamp': T - timedelta(days=20), 'order_amount': 1000.0},
        {'order_id': 11, 'client_id': 1, 'order_timestamp': T - timedelta(days=10), 'order_amount': 2000.0},
    ])
    returns = pd.DataFrame([
        {'return_id': 100, 'client_id': 1, 'created_at': T - timedelta(days=5), 'label': 'legit', 'labeled_at': T - timedelta(days=5)},
        {'return_id': 101, 'client_id': 1, 'created_at': T, 'label': 'legit', 'labeled_at': T},
    ])
    sessions = pd.DataFrame([
        {'session_id': 1000, 'client_id': 1, 'ip_address': '10.0.0.1', 'device_id': 'dev_1',
         'login_timestamp': T - timedelta(days=2), 'device_first_seen_at': T - timedelta(days=100),
         'is_emulator': False},
    ])
    empty_tickets = pd.DataFrame(columns=['ticket_id', 'client_id', 'created_at',
                                          'threat_language_detected', 'legal_claim_threat'])
    empty_reviews = pd.DataFrame(columns=['review_id', 'client_id', 'created_at', 'is_negative'])
    empty_cbs = pd.DataFrame(columns=['chargeback_id', 'client_id', 'chargeback_date'])
    return {'clients': clients, 'orders': orders, 'returns': returns, 'sessions': sessions,
            'tickets': empty_tickets, 'reviews': empty_reviews, 'chargebacks': empty_cbs}


def _with_future(ev):
    """Добавляем события ПОСЛЕ T: новый клиент с тем же телефоном, сессии, заказы,
    возвраты, тикеты, отзывы, чарджбэк, новое устройство/IP."""
    ev = {k: v.copy() for k, v in ev.items()}
    ev['clients'] = pd.concat([ev['clients'], pd.DataFrame([
        {'client_id': 3, 'created_at': T + timedelta(days=5), 'phone_hash': 'phone_A'},
    ])], ignore_index=True)
    ev['orders'] = pd.concat([ev['orders'], pd.DataFrame([
        {'order_id': 12, 'client_id': 1, 'order_timestamp': T + timedelta(days=1), 'order_amount': 9999.0},
    ])], ignore_index=True)
    ev['returns'] = pd.concat([ev['returns'], pd.DataFrame([
        {'return_id': 102, 'client_id': 1, 'created_at': T + timedelta(hours=1), 'label': 'organized_fraud', 'labeled_at': T + timedelta(days=40)},
        {'return_id': 103, 'client_id': 2, 'created_at': T + timedelta(days=2), 'label': 'confirmed_fraud', 'labeled_at': T + timedelta(days=45)},
    ])], ignore_index=True)
    ev['sessions'] = pd.concat([ev['sessions'], pd.DataFrame([
        {'session_id': 1001, 'client_id': 1, 'ip_address': '185.1.1.1', 'device_id': 'emu_future',
         'login_timestamp': T + timedelta(minutes=1), 'device_first_seen_at': T + timedelta(minutes=1),
         'is_emulator': True},
        {'session_id': 1002, 'client_id': 3, 'ip_address': '10.0.0.1', 'device_id': 'dev_1',
         'login_timestamp': T + timedelta(days=5), 'device_first_seen_at': T + timedelta(days=5),
         'is_emulator': False},
    ])], ignore_index=True)
    ev['tickets'] = pd.concat([ev['tickets'], pd.DataFrame([
        {'ticket_id': 1, 'client_id': 1, 'created_at': T + timedelta(hours=2),
         'threat_language_detected': True, 'legal_claim_threat': True},
    ])], ignore_index=True)
    ev['reviews'] = pd.concat([ev['reviews'], pd.DataFrame([
        {'review_id': 1, 'client_id': 1, 'created_at': T + timedelta(hours=3), 'is_negative': True},
    ])], ignore_index=True)
    ev['chargebacks'] = pd.concat([ev['chargebacks'], pd.DataFrame([
        {'chargeback_id': 1, 'client_id': 1, 'chargeback_date': T + timedelta(days=1)},
    ])], ignore_index=True)
    return ev


def test_aggregates_ignore_future_events():
    base = _events()
    future = _with_future(base)
    a1 = PointInTimeAggregator(base).aggregates(1, T, 'phone_A')
    a2 = PointInTimeAggregator(future).aggregates(1, T, 'phone_A')
    assert a1 == a2, f'утечка из будущего: {[(k, a1[k], a2[k]) for k in a1 if a1[k] != a2[k]]}'


def test_phone_accounts_exclude_future_registrations():
    base = _with_future(_events())  # клиент 3 зарегистрирован через 5 дней после T, тот же телефон
    agg = PointInTimeAggregator(base).aggregates(1, T, 'phone_A')
    #на момент T зарегистрированы только клиенты 1 и 2
    assert agg['accounts_per_phone'] == 2
    later = PointInTimeAggregator(base).aggregates(1, T + timedelta(days=10), 'phone_A')
    assert later['accounts_per_phone'] == 3


def test_aggregates_exclude_same_timestamp_events():
    ev = _events()
    #возврат в момент T не должен считать себя в returns_before
    agg = PointInTimeAggregator(ev).aggregates(1, T, 'phone_A')
    assert agg['returns_before'] == 1  # только return 100 (T-5d); return 101 в момент T не считается
    assert agg['orders_before'] == 2


def test_graph_strictly_before_and_no_future():
    t0 = T - timedelta(days=10)
    clients = [(1, 'phone_A', T - timedelta(days=100)), (2, 'phone_B', T - timedelta(days=100))]
    sessions = [(1, 'dev_1', '10.0.0.1', T - timedelta(days=2))]
    #события ровно в момент T и после него
    sessions.append((2, 'dev_1', '10.0.0.1', T))                      # тот же timestamp
    sessions.append((2, 'dev_1', '10.0.0.1', T + timedelta(hours=1)))  # будущее
    confirmed = [(2, T)]                                              # метка в тот же timestamp
    confirmed_future = [(2, T + timedelta(hours=2))]
    returns = [(500, 1, T), (501, 1, T + timedelta(hours=3))]

    out = build_point_in_time_graph(clients, sessions, confirmed + confirmed_future, returns)
    #в момент T клиент 2 и его сессия/метка ещё не видны (строго до T); граф при этом доступен
    assert out[500] == {**GRAPH_DEFAULTS, 'graph_available': 1.0}
    #через 3 часа — видны и связность, и подтверждённый фрод (метка в T уже в прошлом)
    later = out[501]
    assert later['graph_component_size'] == 2
    assert later['graph_neighbors_count'] == 1
    assert later['graph_fraud_neighbors'] == 1
    assert later['graph_fraud_component'] == 1


def test_fraudcore_ignores_raw_client_totals():
    f = build_features({'total_orders': 999, 'total_returns': 99, 'total_purchases': 999,
                        'customer_return_rate': 0.9, 'order_amount': 1000})
    #без agg используются дефолты, а не «итоговые» поля клиента из raw
    assert f['total_purchases'] == 1
    assert f['total_returns'] == 0
    assert f['customer_return_rate'] == 0.0
    #с point-in-time agg — значения из agg
    f2 = build_features({}, {'orders_before': 4, 'returns_before': 1})
    assert f2['total_purchases'] == 4
    assert f2['total_returns'] == 1
    assert abs(f2['customer_return_rate'] - 0.25) < 1e-9


def test_last_session_tiebreak_by_session_id():
    ev = _events()
    s = ev['sessions']
    same_ts = T - timedelta(days=2)
    ev['sessions'] = pd.concat([s, pd.DataFrame([
        {'session_id': 999, 'client_id': 1, 'ip_address': '10.0.0.99', 'device_id': 'dev_99',
         'login_timestamp': same_ts, 'device_first_seen_at': T - timedelta(days=100), 'is_emulator': False},
        {'session_id': 1005, 'client_id': 1, 'ip_address': '10.0.0.55', 'device_id': 'dev_55',
         'login_timestamp': same_ts, 'device_first_seen_at': T - timedelta(days=100), 'is_emulator': False},
    ])], ignore_index=True)
    agg = PointInTimeAggregator(ev)
    rows = agg._rows_before(agg.sessions_by_client, 1, T)
    #при равном времени выбирается сессия с наибольшим session_id (совпадает с SQL ORDER BY ... session_id DESC)
    assert rows[-1]['session_id'] == 1005
    assert rows[-1]['ip_address'] == '10.0.0.55'
