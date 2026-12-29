#Демонстрация v6: калиброванная вероятность + граф + политика решений на трёх профилях.
#Запуск: python scripts/skew_demo.py (модель берётся из models/v6)
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import conftest  # noqa: F401  (pickle-регистрация)

from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer

s = OnnxFraudService(model_dir=os.path.join(ROOT, 'models', 'v6.1'))
eng = ProductionFeatureEngineer()

CALM = {
    'raw': {'client_id': 1, 'order_id': 1, 'return_id': 1, 'account_age_days': 500,
            'order_amount': 2000.0, 'product_category': 'Книги', 'claimed_reason': 'Передумал',
            'payment_method': 'sbp', 'shipping_region': 'Moscow', 'days_since_purchase': 10},
    'agg': {'orders_before': 40, 'returns_before': 1, 'returns_7d': 0, 'returns_30d': 0,
            'orders_30d': 3, 'accounts_per_ip': 1, 'accounts_per_device': 1,
            'device_age_days': 400, 'ip_age_days': 400, 'graph_available': 1.0},
}
RISKY = {
    'raw': {'client_id': 2, 'order_id': 2, 'return_id': 2, 'account_age_days': 3,
            'order_amount': 45000.0, 'product_category': 'Электроника', 'claimed_reason': 'Брак',
            'payment_method': 'card', 'shipping_region': 'FarEast', 'days_since_purchase': 1,
            'has_receipt': 0, 'tags_removed': 1, 'missing_components': 1},
    'agg': {'orders_before': 1, 'returns_before': 0, 'returns_7d': 3, 'returns_30d': 4,
            'orders_30d': 2, 'accounts_per_ip': 4, 'accounts_per_device': 3,
            'device_is_emulator': 1, 'device_age_days': 2, 'ip_age_days': 3,
            'device_fraud_90d': 1, 'ip_fraud_90d': 2, 'chargebacks_90d': 1,
            'graph_available': 1.0},
}
RISKY_RING = {**RISKY, 'agg': {**RISKY['agg'], 'graph_component_size': 6, 'graph_neighbors_count': 4,
                               'graph_fraud_neighbors': 2, 'graph_fraud_component': 2,
                               'graph_component_fraud_ratio': 0.33, 'graph_max_shared_accounts': 4,
                               'graph_shared_entities': 3, 'graph_fraud_hops2': 1,
                               'shared_device_24h': 2, 'shared_device_7d': 3, 'shared_device_30d': 4,
                               'shared_ip_1h': 1, 'shared_ip_24h': 2, 'shared_ip_7d': 3,
                               'device_reuse_count': 5, 'ip_reuse_count': 6,
                               'last_shared_event_days': 0.5, 'graph_available': 1.0}}

print(f"Порог политики (cost): {s.threshold:.4f}; чемпион: {s.champion}\n")
for name, prof in [('спокойный легитимный', CALM), ('рискованный (без графа)', RISKY),
                   ('тот же + фрод-кольцо (граф)', RISKY_RING)]:
    feats = eng.prepare_features(dict(prof['raw']), agg=prof['agg'])
    r = s._run_inference(feats, 1, 1, 1)
    print(f"{name:<30} p={r['probability_fraud']:.4f}  decision={r['decision']:<7} "
          f"anomaly={r['anomaly_score']:.3f}")
    print(f"{'':<30} members={r['member_probabilities']}")
