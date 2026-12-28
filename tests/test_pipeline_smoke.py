#Смоук-тесты ML-пайплайна v6: fraudcore + граф + калибровка + политика решений
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer
from fraudcore.policy import cost_threshold

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'v6')


@pytest.fixture(scope='module')
def service():
    return OnnxFraudService(model_dir=MODELS_DIR)


RISKY_RAW = {
    'client_id': 1, 'order_id': 1, 'return_id': 1,
    'account_age_days': 3, 'order_amount': 45000.0,
    'product_category': 'Электроника', 'claimed_reason': 'Брак',
    'delivery_address_type': 'home', 'days_since_purchase': 1,
    'has_receipt': 0, 'tags_removed': 1, 'missing_components': 1,
    'payment_method': 'card', 'shipping_region': 'FarEast',
}
RISKY_AGG = {
    'orders_before': 1, 'returns_before': 0, 'returns_7d': 3, 'returns_30d': 4,
    'orders_30d': 2, 'accounts_per_ip': 4, 'accounts_per_device': 3,
    'device_is_emulator': 1, 'device_age_days': 2, 'ip_age_days': 3,
    'device_fraud_90d': 1, 'ip_fraud_90d': 2, 'chargebacks_90d': 1,
}
RING_GRAPH = {
    'graph_component_size': 6, 'graph_neighbors_count': 4,
    'graph_fraud_neighbors': 2, 'graph_fraud_component': 2,
    'graph_component_fraud_ratio': 0.33, 'graph_max_shared_accounts': 4,
    'graph_shared_entities': 3, 'graph_fraud_hops2': 1,
}
CALM_RAW = {
    'client_id': 2, 'order_id': 2, 'return_id': 2,
    'account_age_days': 500, 'order_amount': 2000.0,
    'product_category': 'Книги', 'claimed_reason': 'Передумал',
    'delivery_address_type': 'home', 'days_since_purchase': 10,
    'has_receipt': 1, 'payment_method': 'sbp', 'shipping_region': 'Moscow',
}
CALM_AGG = {
    'orders_before': 40, 'returns_before': 1, 'returns_7d': 0, 'returns_30d': 0,
    'orders_30d': 3, 'accounts_per_ip': 1, 'accounts_per_device': 1,
    'device_age_days': 400, 'ip_age_days': 400,
}


def test_prepare_features_no_nameerror():
    """Регрессия: datetime импортирован, prepare_features не падает, дефолты и граф заполнены"""
    eng = ProductionFeatureEngineer()
    feats = eng.prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    assert feats['high_value_flag'] == 1
    assert feats['new_account_flag'] == 1
    assert feats['fast_return_flag'] == 1
    assert feats['device_is_emulator'] == 1
    assert feats['accounts_per_ip'] == 4
    assert feats['refund_velocity_30d'] == 4
    assert feats['graph_component_size'] == 6
    assert feats['graph_fraud_neighbors'] == 2


def test_inference_returns_model_score(service):
    feats = ProductionFeatureEngineer().prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    result = service._run_inference(feats, return_id=1, order_id=1, client_id=1)
    assert 0.0 <= result['probability_fraud'] <= 1.0
    assert result['decision'] in ('APPROVE', 'REVIEW', 'BLOCK')
    assert result['timestamp']
    assert isinstance(result['top_features'], list) and result['top_features']
    assert result['model_version'] == 'v6-graph-ensemble'
    assert 'member_probabilities' in result and 'catboost' in result['member_probabilities']


def test_inference_risky_vs_calm(service):
    """Рискованный профиль скорится выше спокойного"""
    eng = ProductionFeatureEngineer()
    risky = eng.prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    calm = eng.prepare_features(dict(CALM_RAW), agg=CALM_AGG)
    r_risky = service._run_inference(risky, 1, 1, 1)
    r_calm = service._run_inference(calm, 2, 2, 2)
    assert r_risky['probability_fraud'] > r_calm['probability_fraud']
    assert r_risky['decision'] == 'BLOCK'
    assert r_calm['decision'] == 'APPROVE'


def test_graph_features_raise_risk(service):
    """Тот же профиль, но в составе фрод-кольца (граф) — риск не ниже"""
    eng = ProductionFeatureEngineer()
    no_graph = eng.prepare_features(dict(RISKY_RAW), agg=RISKY_AGG)
    with_graph = eng.prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    r0 = service._run_inference(no_graph, 1, 1, 1)
    r1 = service._run_inference(with_graph, 1, 1, 1)
    assert r1['probability_fraud'] >= r0['probability_fraud']


def test_policy_threshold_from_metadata(service):
    """Порог решения — единая cost-политика, а не выдуманные 0.4/0.7"""
    assert abs(service.threshold - cost_threshold()) < 1e-9
    assert service.review_band_ratio == 0.5


def test_anomaly_branch_alive(service):
    """В v6 metadata есть numeric_columns (включая графовые) -> IsolationForest реально считается"""
    assert service.numeric_columns
    feats = ProductionFeatureEngineer().prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    result = service._run_inference(feats, 1, 1, 1)
    assert result['anomaly_score'] != 0.0
