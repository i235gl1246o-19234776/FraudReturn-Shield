#Смоук-тесты ML-пайплайна v6.1: строгая загрузка manifest, fraudcore + временной граф,
#калибровка, cost-политика и явная деградация при недоступности графа.
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer
from fraudcore.policy import thresholds

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'v6.1')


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
    'shared_device_24h': 2, 'shared_device_7d': 3, 'shared_device_30d': 4,
    'shared_ip_1h': 1, 'shared_ip_24h': 2, 'shared_ip_7d': 3,
    'device_reuse_count': 5, 'ip_reuse_count': 6, 'last_shared_event_days': 0.5,
    'graph_available': 1.0,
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
    'shared_device_24h': 0, 'shared_device_7d': 0, 'shared_device_30d': 0,
    'shared_ip_1h': 0, 'shared_ip_24h': 0, 'shared_ip_7d': 0,
    'device_reuse_count': 0, 'ip_reuse_count': 0, 'last_shared_event_days': 999.0,
    'graph_available': 1.0,
}


def test_service_loaded_strictly_via_manifest(service):
    assert service.model_version == 'v6.1'
    assert service.feature_schema_version == 'v6.1'
    assert service.policy_version == 'v6.1'
    assert service.degraded is False
    assert service.manifest['required']
    #все заявленные в manifest файлы прошли проверку SHA-256 при загрузке
    assert 'mlp' in service.required_members


def test_prepare_features_contract():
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
    assert feats['shared_device_24h'] == 2
    assert feats['shared_ip_1h'] == 1
    assert feats['graph_available'] == 1.0


def test_inference_returns_model_score_with_policy_detail(service):
    feats = ProductionFeatureEngineer().prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    result = service._run_inference(feats, return_id=1, order_id=1, client_id=1)
    assert 0.0 <= result['probability_fraud'] <= 1.0
    assert result['decision'] in ('APPROVE', 'REVIEW', 'BLOCK')
    assert result['graph_available'] is True and result['degraded'] is False
    assert result['warnings'] == []
    assert result['model_version'] == 'v6.1' and result['policy_version'] == 'v6.1'
    assert result['champion'] in ('mlp', 'catboost', 'logreg', 'ensemble')
    assert set(result['member_probabilities'].keys()) == set(service.required_members)
    detail = result['decision_detail']
    assert set(detail['expected_costs'].keys()) == {'APPROVE', 'REVIEW', 'BLOCK'}
    assert detail['thresholds'] == dict(zip(('review', 'block'), thresholds(service.policy_cfg)))
    assert isinstance(result['top_features'], list)


def test_inference_risky_vs_calm(service):
    eng = ProductionFeatureEngineer()
    risky = eng.prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    calm = eng.prepare_features(dict(CALM_RAW), agg=CALM_AGG)
    r_risky = service._run_inference(risky, 1, 1, 1)
    r_calm = service._run_inference(calm, 2, 2, 2)
    assert r_risky['probability_fraud'] > r_calm['probability_fraud']
    assert r_risky['decision'] == 'BLOCK'
    assert r_calm['decision'] == 'APPROVE'


def test_graph_unavailable_is_explicit_and_blocks_auto_approve(service):
    """Нет графа -> graph_available=False, degraded=True, warning, APPROVE эскалируется до REVIEW."""
    eng = ProductionFeatureEngineer()
    calm_no_graph = eng.prepare_features(dict(CALM_RAW), agg={**CALM_AGG, 'graph_available': 0.0})
    r = service._run_inference(calm_no_graph, 2, 2, 2)
    assert r['graph_available'] is False
    assert r['degraded'] is True
    assert 'graph_unavailable' in r['warnings']
    assert r['decision'] == 'REVIEW'  # нельзя авто-одобрить без графа


def test_anomaly_branch_alive(service):
    assert service.numeric_columns
    feats = ProductionFeatureEngineer().prepare_features(dict(RISKY_RAW), agg={**RISKY_AGG, **RING_GRAPH})
    result = service._run_inference(feats, 1, 1, 1)
    assert result['anomaly_score'] != 0.0
