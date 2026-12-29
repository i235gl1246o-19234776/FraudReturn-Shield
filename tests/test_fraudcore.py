#Тесты единого feature pipeline: контракт признаков, point-in-time агрегаты, дефолты
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fraudcore.features import build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES, DEFAULTS
from fraudcore.vocab import PAYMENT_RISK, REGION_RISK


def test_contract_complete():
    f = build_features({'order_amount': 5000})
    for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
        assert name in f, f'missing feature {name}'
    for name in NUMERIC_FEATURES:
        assert isinstance(f[name], (int, float)), f'{name} not numeric'


def test_graph_features_passed_from_agg():
    f = build_features({'order_amount': 5000}, {'graph_component_size': 7, 'graph_fraud_neighbors': 2})
    assert f['graph_component_size'] == 7
    assert f['graph_fraud_neighbors'] == 2
    assert f['graph_neighbors_count'] == 0  # дефолт, если не передан


def test_policy_cost_threshold():
    from fraudcore.policy import (analytical_thresholds, thresholds, decide, rule_veto,
                                  expected_cost, DecisionConfig, DEFAULT_CONFIG)
    t_rev, t_blk = analytical_thresholds()
    #REVIEW vs APPROVE: (25 + 0)/(0.8*350) = 0.0892857; BLOCK vs REVIEW: (75-25)/(75+0.2*350) = 0.3448276
    assert abs(t_rev - 25.0 / 280.0) < 1e-9
    assert abs(t_blk - 50.0 / 145.0) < 1e-9
    assert thresholds() == (t_rev, t_blk)
    assert decide(0.9) == 'BLOCK'
    assert decide(0.0) == 'APPROVE'
    assert decide(0.15) == 'REVIEW'
    assert decide(0.40) == 'BLOCK'
    assert decide(0.0, is_anomaly=True) == 'REVIEW'
    assert decide(0.0, rule_veto=True) == 'REVIEW'
    #деградация (граф недоступен) запрещает авто-одобрение
    assert decide(0.0, graph_available=False) == 'REVIEW'
    assert decide(0.9, graph_available=False) == 'BLOCK'
    assert rule_veto({'chargeback_history_90d': 1, 'account_age_days': 5}) is True
    #expected_cost монотонны и согласованы с решением
    cfg = DEFAULT_CONFIG
    assert expected_cost(0.0, 'APPROVE', cfg) == 0.0
    assert expected_cost(1.0, 'BLOCK', cfg) == 0.0
    assert abs(expected_cost(0.5, 'REVIEW', cfg) - (25 + 0.5 * 0.2 * 350)) < 1e-9
    #пороги — точки безразличия
    p = t_blk
    assert abs(expected_cost(p, 'BLOCK', cfg) - expected_cost(p, 'REVIEW', cfg)) < 1e-9
    p = t_rev
    assert abs(expected_cost(p, 'REVIEW', cfg) - expected_cost(p, 'APPROVE', cfg)) < 1e-9


def test_policy_tune_and_report_consistency():
    from fraudcore.policy import (tune_thresholds, with_thresholds, policy_report, decide,
                                  DEFAULT_CONFIG, base_action, config_to_dict, config_from_dict)
    import numpy as np
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(0.8 * y + rng.normal(0, 0.2, 200), 0.001, 0.999)
    t_rev, t_blk, cost = tune_thresholds(y, p, DEFAULT_CONFIG, grid_size=20)
    assert 0 <= t_rev <= t_blk <= 1
    cfg = with_thresholds(DEFAULT_CONFIG, t_rev, t_blk)
    rep = policy_report(y, p, cfg)
    #evaluator использует ту же decide: ручной пересчёт числа действий совпадает
    actions = [decide(float(x), cfg=cfg) for x in p]
    assert rep['counts']['APPROVE'] == actions.count('APPROVE')
    assert rep['counts']['REVIEW'] == actions.count('REVIEW')
    assert rep['counts']['BLOCK'] == actions.count('BLOCK')
    assert rep['n'] == 200
    assert rep['expected_cost_per_case'] > 0
    #roundtrip конфига
    cfg2 = config_from_dict(config_to_dict(cfg))
    assert cfg2 == cfg


def test_expected_cost_policy_optimal_choice():
    """При калиброванной вероятности cost-оптимальное действие совпадает с decide()."""
    from fraudcore.policy import expected_cost, decide, DEFAULT_CONFIG
    for p in [0.01, 0.05, 0.08, 0.1, 0.2, 0.3, 0.35, 0.5, 0.8, 0.99]:
        best = min(('APPROVE', 'REVIEW', 'BLOCK'), key=lambda a: expected_cost(p, a, DEFAULT_CONFIG))
        assert decide(p) == best, (p, decide(p), best)


def test_velocity_from_events_not_labels():
    agg = {'returns_7d': 2, 'returns_30d': 5, 'orders_30d': 10,
           'orders_before': 20, 'returns_before': 6}
    f = build_features({'order_amount': 1000}, agg)
    assert f['refund_velocity_7d'] == 2
    assert f['refund_velocity_30d'] == 5
    assert f['return_rate_30d'] == 0.5
    assert f['customer_return_rate'] == 0.3


def test_payment_and_region_maps():
    f = build_features({'payment_method': 'crypto', 'shipping_region': 'FarEast'})
    assert f['payment_method_risk'] == PAYMENT_RISK['crypto']
    assert f['shipping_region_risk'] == REGION_RISK['FarEast']
    f2 = build_features({'payment_method': 'unknown_method', 'shipping_region': 'Nowhere'})
    assert f2['payment_method_risk'] == DEFAULTS['payment_method_risk']
    assert f2['shipping_region_risk'] == DEFAULTS['shipping_region_risk']


def test_flags_and_time():
    ts = datetime(2026, 12, 26, 3, 30)  # суббота, ночь
    f = build_features({'order_timestamp': ts, 'order_amount': 45000,
                        'account_age_days': 3, 'days_since_purchase': 1,
                        'discount_amount': 15000, 'total_orders': 1})
    assert f['order_hour'] == 3 and f['order_time_night'] == 1 and f['weekend_purchase'] == 1
    assert f['high_value_flag'] == 1 and f['new_account_flag'] == 1
    assert f['fast_return_flag'] == 1 and f['first_order_discount_abuse'] == 1
    assert abs(f['discount_percent'] - 15000 / 45000 * 100) < 0.001


def test_trust_scores():
    agg = {'device_fraud_90d': 2, 'device_age_days': 3, 'ip_fraud_90d': 1, 'ip_age_days': 100}
    f = build_features({}, agg)
    assert f['device_new'] == 1
    assert f['device_trust_score'] < 0.5   # 0.9 - 0.5 - 0.2
    assert f['ip_trust_score'] == 0.7      # 0.9 - 0.2
    assert f['device_is_emulator'] == 0


def test_unknown_category_falls_back():
    f = build_features({'product_category': 'Clothing', 'claimed_reason': 'Defective'})
    assert f['category'] == DEFAULTS['category']
    assert f['claimed_reason'] == DEFAULTS['claimed_reason']
    f2 = build_features({'product_category': 'Одежда', 'claimed_reason': 'Брак'})
    assert f2['category'] == 'Одежда' and f2['is_electronics'] == 0


def test_distance_haversine():
    f = build_features({'client_lat': 55.75, 'client_lng': 37.62,
                        'delivery_lat': 59.93, 'delivery_lng': 30.33})
    assert 600 < f['distance_from_registration_city'] < 700  # Москва-СПб ~635 км
