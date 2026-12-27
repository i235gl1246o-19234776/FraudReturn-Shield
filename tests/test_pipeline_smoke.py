#Смоук-тесты ML-пайплайна v5: инференс через общий fraudcore работает и разделяет профили
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'v5')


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
    """Регрессия: datetime импортирован, prepare_features не падает, дефолты заполнены"""
    eng = ProductionFeatureEngineer()
    feats = eng.prepare_features(dict(RISKY_RAW), agg=RISKY_AGG)
    assert feats['high_value_flag'] == 1
    assert feats['new_account_flag'] == 1
    assert feats['fast_return_flag'] == 1
    assert feats['order_time_night'] in (0, 1)
    assert feats['device_is_emulator'] == 1
    assert feats['accounts_per_ip'] == 4
    assert feats['refund_velocity_30d'] == 4


def test_inference_returns_model_score(service):
    feats = ProductionFeatureEngineer().prepare_features(dict(RISKY_RAW), agg=RISKY_AGG)
    result = service._run_inference(feats, return_id=1, order_id=1, client_id=1)
    assert 0.0 <= result['probability_fraud'] <= 1.0
    assert result['decision'] in ('APPROVE', 'REVIEW', 'BLOCK')
    assert result['timestamp']
    assert isinstance(result['top_features'], list) and result['top_features']
    assert result['model_version'].startswith('v5')


def test_inference_risky_vs_calm(service):
    """Рискованный профиль скорится выше спокойного (skew устранён: fraudcore в train и serve)"""
    eng = ProductionFeatureEngineer()
    risky = eng.prepare_features(dict(RISKY_RAW), agg=RISKY_AGG)
    calm = eng.prepare_features(dict(CALM_RAW), agg=CALM_AGG)
    r_risky = service._run_inference(risky, 1, 1, 1)
    r_calm = service._run_inference(calm, 2, 2, 2)
    assert r_risky['probability_fraud'] > r_calm['probability_fraud']
    assert r_risky['probability_fraud'] > 0.5
    assert r_calm['probability_fraud'] < 0.3


def test_anomaly_branch_alive(service):
    """В v5 metadata есть numeric_columns -> IsolationForest реально считается"""
    assert service.numeric_columns, 'numeric_columns пусты — аномалия не работает'
    eng = ProductionFeatureEngineer()
    feats = eng.prepare_features(dict(RISKY_RAW), agg=RISKY_AGG)
    result = service._run_inference(feats, 1, 1, 1)
    assert result['anomaly_score'] != 0.0
