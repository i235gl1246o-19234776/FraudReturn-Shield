#Тесты графа мошенничества: связность через общие сущности, point-in-time, утечки меток
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fraudcore.graph import FraudGraph, GRAPH_FEATURES, build_point_in_time_graph, build_snapshot_graph


def _graph_with_ring():
    g = FraudGraph()
    g.add_client(1, 'phone_A')
    g.add_client(2, 'phone_B')
    g.add_client(3, 'phone_A')
    g.add_session(1, 'dev_X', '10.0.0.1')
    g.add_session(2, 'dev_X', '10.0.0.1')
    g.add_session(3, 'dev_Y', '10.0.0.1')
    return g


def test_ring_connected_via_shared_device_and_ip():
    g = _graph_with_ring()
    f = g.features_for(1)
    for name in GRAPH_FEATURES:
        assert name in f
    assert f['graph_component_size'] == 3
    assert f['graph_neighbors_count'] == 2          # 2 и 3 связаны через dev_X / 10.0.0.1
    assert f['graph_max_shared_accounts'] == 3      # IP 10.0.0.1 у всех трёх; dev_X у 1 и 2
    assert f['graph_shared_entities'] == 3          # phone + device + ip


def test_single_client_no_signal():
    g = FraudGraph()
    g.add_client(10, 'phone_Z')
    g.add_session(10, 'dev_Z', '192.168.0.1')
    f = g.features_for(10)
    assert f['graph_component_size'] == 1
    assert f['graph_neighbors_count'] == 0
    assert f['graph_fraud_component'] == 0
    assert g.features_for(999)['graph_component_size'] == 1  # неизвестный клиент = дефолты


def test_fraud_neighbors_and_component():
    g = _graph_with_ring()
    g.mark_fraud(2)
    f1 = g.features_for(1)
    assert f1['graph_fraud_neighbors'] == 1
    assert f1['graph_fraud_component'] == 1
    assert f1['graph_component_fraud_ratio'] == round(1 / 3, 4)
    #сам фрод-клиент видит себя в компоненте, но не в соседях
    f2 = g.features_for(2)
    assert f2['graph_fraud_component'] == 1
    assert f2['graph_fraud_neighbors'] == 0


def test_hops2_signal():
    g = FraudGraph()
    #цепочка: 1 --dev-- 2 --ip-- 3
    g.add_session(1, 'dev_A', '10.1.0.1')
    g.add_session(2, 'dev_A', '10.1.0.2')
    g.add_session(2, 'dev_B', '10.1.0.2')
    g.add_session(3, 'dev_B', '10.1.0.3')
    g.mark_fraud(3)
    f1 = g.features_for(1)
    assert f1['graph_neighbors_count'] == 1
    assert f1['graph_fraud_neighbors'] == 0
    assert f1['graph_fraud_hops2'] == 1     # фрод на 2 шага
    assert f1['graph_component_size'] == 3


def test_point_in_time_no_future_leak():
    t0 = datetime(2026, 1, 1)
    clients = [(1, 'p1', t0), (2, 'p2', t0)]
    sessions = [(1, 'd1', 'ip1', t0), (2, 'd6', 'ip6', t0)]
    #клиент 2 присоединяется к устройству клиента 1 только ПОСЛЕ возврата клиента 1
    sessions.append((2, 'd1', 'ip1', t0 + timedelta(days=5)))
    confirmed = [(2, t0 + timedelta(days=6))]
    returns = [(101, 1, t0 + timedelta(days=1)),   # до связывания
               (102, 1, t0 + timedelta(days=7))]   # после связывания и метки
    out = build_point_in_time_graph(clients, sessions, confirmed, returns)
    assert out[101]['graph_component_size'] == 1
    assert out[101]['graph_fraud_component'] == 0
    assert out[102]['graph_component_size'] == 2
    assert out[102]['graph_fraud_component'] == 1   # метка клиента 2 наступила до t=+7


def test_point_in_time_label_not_visible_before_labeled_at():
    t0 = datetime(2026, 1, 1)
    clients = [(1, 'p1', t0), (2, 'p2', t0)]
    sessions = [(1, 'shared', 'ip', t0), (2, 'shared', 'ip', t0)]
    confirmed = [(2, t0 + timedelta(days=10))]    # chargeback пришёл через 10 дней
    returns = [(201, 1, t0 + timedelta(days=3)),  # метки ещё нет
               (202, 1, t0 + timedelta(days=11))] # метка уже есть
    out = build_point_in_time_graph(clients, sessions, confirmed, returns)
    assert out[201]['graph_fraud_neighbors'] == 0
    assert out[202]['graph_fraud_neighbors'] == 1


def test_snapshot_matches_pit_after_all_events():
    t0 = datetime(2026, 1, 1)
    clients = [(1, 'p1', t0), (2, 'p2', t0)]
    sessions = [(1, 'd1', 'ip1', t0), (2, 'd1', 'ip1', t0)]
    confirmed = [(2, t0 + timedelta(days=2))]
    t_query = t0 + timedelta(days=3)
    g = build_snapshot_graph(clients, sessions, [2])
    snap = g.features_for(1, at=t_query)
    pit = build_point_in_time_graph(clients, sessions, confirmed, [(301, 1, t_query)])[301]
    assert snap == pit


def test_temporal_windows_and_reuse_features():
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    clients = [(1, 'p1', t0 - timedelta(days=100)), (2, 'p2', t0 - timedelta(days=100)),
               (3, 'p3', t0 - timedelta(days=100))]
    sessions = [
        (1, 'dev_1', '10.0.0.1', t0 - timedelta(days=40)),
        (2, 'dev_1', '10.0.0.1', t0 - timedelta(days=3)),     # 3 дня назад -> 7d/30d
        (2, 'dev_2', '10.0.0.2', t0 - timedelta(hours=2)),    # 2 часа назад -> 1h? нет, 24h да (2ч>1ч)
        (2, 'dev_3', '10.0.0.3', t0 - timedelta(minutes=10)),  # 10 минут назад -> 1h да
    ]
    out = build_point_in_time_graph(clients, sessions, [], [(501, 1, t0)])[501]
    #у клиента 1 устройство dev_1 и IP 10.0.0.1; другие клиенты на них: клиент 2 (3 дня назад)
    assert out['shared_device_24h'] == 0      # 3 дня > 24ч
    assert out['shared_device_7d'] == 1
    assert out['shared_device_30d'] == 1
    assert out['shared_ip_1h'] == 0           # клиент 1 не использовал 10.0.0.2/3
    assert out['shared_ip_24h'] == 0
    assert out['shared_ip_7d'] == 1
    assert out['device_reuse_count'] == 1
    assert out['ip_reuse_count'] == 1
    assert abs(out['last_shared_event_days'] - 3.0) < 1e-6
    assert out['graph_available'] == 1.0


def test_temporal_window_ip_1h():
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    clients = [(1, 'p1', t0 - timedelta(days=10)), (2, 'p2', t0 - timedelta(days=10))]
    sessions = [
        (1, 'dev_a', '10.0.0.1', t0 - timedelta(hours=5)),
        (2, 'dev_b', '10.0.0.1', t0 - timedelta(minutes=15)),  # тот же IP, 15 минут назад
    ]
    out = build_point_in_time_graph(clients, sessions, [], [(601, 1, t0)])[601]
    assert out['shared_ip_1h'] == 1
    assert out['shared_ip_24h'] == 1
    assert out['shared_device_24h'] == 0     # устройства разные
