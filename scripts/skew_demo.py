#Диагностика train/serve skew: влияние payment_method_risk на скор модели
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import conftest  # noqa: F401  (pickle-регистрация)

from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer

s = OnnxFraudService(model_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'))
eng = ProductionFeatureEngineer()

base = {
    'client_id': 1, 'order_id': 1, 'return_id': 1,
    'account_age_days': 3, 'total_purchases': 1, 'total_returns': 0,
    'customer_return_rate': 0.0, 'order_amount': 45000.0,
    'category': 'Электроника', 'claimed_reason': 'Брак',
    'delivery_address_type': 'home', 'days_since_purchase': 1,
    'has_receipt': 0, 'receipt_provided': 0, 'tags_removed': 1,
    'missing_components': 1, 'device_is_emulator': 1,
    'accounts_per_ip': 4, 'refund_velocity_30d': 4,
}

f1 = eng.prepare_features(dict(base))
f2 = eng.prepare_features(dict(base, payment_method_risk=0.7, shipping_region_risk=0.7,
                               distance_from_registration_city=600))
r1 = s._run_inference(f1, 1, 1, 1)
r2 = s._run_inference(f2, 1, 1, 1)
print('defaults (pmr=0.3, srr=0.3, dist=50):     prob=%.4f decision=%s' % (r1['probability_fraud'], r1['decision']))
print('fraud-like (pmr=0.7, srr=0.7, dist=600):  prob=%.4f decision=%s' % (r2['probability_fraud'], r2['decision']))
print('top features (fraud-like):', [(t['feature'], t['contribution']) for t in r2['top_features']])
