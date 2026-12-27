#Смоук-тесты ML-пайплайна: проверяют, что инференс реально работает (регрессия на баг datetime)
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')


@pytest.fixture(scope='module')
def service():
    return OnnxFraudService(model_dir=MODELS_DIR)


def _sample_features():
    return {
        'client_id': 1, 'order_id': 1, 'return_id': 1,
        'account_age_days': 3, 'total_purchases': 1, 'total_returns': 0,
        'customer_return_rate': 0.0, 'order_amount': 45000.0,
        'category': 'Электроника', 'claimed_reason': 'Брак',
        'delivery_address_type': 'home', 'days_since_purchase': 1,
        'has_receipt': 0, 'receipt_provided': 0, 'tags_removed': 1,
        'missing_components': 1, 'device_is_emulator': 1,
        'accounts_per_ip': 4, 'refund_velocity_30d': 4,
    }


def test_prepare_features_no_nameerror():
    """Регрессия: datetime должен быть импортирован, prepare_features не падает"""
    eng = ProductionFeatureEngineer()
    feats = eng.prepare_features(_sample_features())
    assert feats['high_value_flag'] == 1
    assert feats['new_account_flag'] == 1
    assert feats['fast_return_flag'] == 1
    assert feats['order_time_night'] in (0, 1)
    #дефолты заполнены
    assert feats['payment_method_risk'] == 0.3
    assert feats['device_trust_score'] == 0.9


def test_inference_returns_model_score(service):
    """Инференс возвращает вероятность от модели и корректное решение"""
    feats = ProductionFeatureEngineer().prepare_features(_sample_features())
    result = service._run_inference(feats, return_id=1, order_id=1, client_id=1)
    assert 0.0 <= result['probability_fraud'] <= 1.0
    assert result['decision'] in ('APPROVE', 'REVIEW', 'BLOCK')
    assert 'timestamp' in result and result['timestamp']
    assert isinstance(result['top_features'], list)


@pytest.mark.xfail(reason='train/serve skew: payment_method_risk и shipping_region_risk — константы 0.3 '
                          'при инференсе, модель скорит ими (см. scripts/skew_demo.py). Чинится на Этапе 2.',
                   strict=True)
def test_inference_risky_vs_calm(service):
    """Рискованный профиль должен скориться выше спокойного (монотонность здравого смысла)"""
    eng = ProductionFeatureEngineer()
    risky = eng.prepare_features(_sample_features())
    calm = eng.prepare_features({
        'client_id': 2, 'order_id': 2, 'return_id': 2,
        'account_age_days': 500, 'total_purchases': 40, 'total_returns': 1,
        'customer_return_rate': 0.02, 'order_amount': 2000.0,
        'category': 'Книги', 'claimed_reason': 'Передумал',
        'delivery_address_type': 'home', 'days_since_purchase': 10,
        'has_receipt': 1, 'receipt_provided': 1,
    })
    r_risky = service._run_inference(risky, 1, 1, 1)
    r_calm = service._run_inference(calm, 2, 2, 2)
    assert r_risky['probability_fraud'] > r_calm['probability_fraud']
