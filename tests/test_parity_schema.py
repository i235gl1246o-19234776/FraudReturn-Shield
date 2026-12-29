#Train/serve parity на уровне контракта: metadata, manifest, policy, encoder и fraudcore согласованы;
#один и тот же набор признаков и порогов используется обучением и сервингом.
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fraudcore.artifacts import load_manifest
from fraudcore.features import (
    ALL_NUMERIC_FEATURES, GRAPH_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features,
)
from fraudcore.graph import BASE_GRAPH_FEATURES, TEMPORAL_GRAPH_FEATURES
from fraudcore.policy import config_from_dict, thresholds
from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'v6.1')


def _load(name):
    with open(os.path.join(MODEL_DIR, name), 'r', encoding='utf-8') as f:
        return json.load(f)


def test_contract_files_agree():
    manifest = load_manifest(MODEL_DIR)
    meta = _load('metadata_v6.1.json')
    policy = _load('policy_v6.1.json')
    svc = OnnxFraudService(model_dir=MODEL_DIR)

    assert manifest['model_version'] == meta['model_version'] == svc.model_version == 'v6.1'
    assert manifest['feature_schema_version'] == meta['feature_schema_version'] == svc.feature_schema_version
    assert manifest['policy_version'] == meta['policy_version'] == policy['policy_version'] == svc.policy_version
    assert manifest['champion'] == meta['champion'] == svc.champion

    #признаки: единый контракт fraudcore == metadata == сервис
    assert meta['numeric_columns'] == ALL_NUMERIC_FEATURES
    assert meta['graph_features'] == GRAPH_FEATURES
    assert meta['categorical_features'] == CATEGORICAL_FEATURES
    assert meta['graph_feature_sets'] == {'base': BASE_GRAPH_FEATURES, 'temporal': TEMPORAL_GRAPH_FEATURES}
    assert svc.feature_columns == meta['feature_columns']
    assert svc.numeric_columns == ALL_NUMERIC_FEATURES
    assert svc.graph_features == GRAPH_FEATURES
    #все базовые/графовые признаки присутствуют в feature_columns (OHE-колонки добавляются энкодером)
    for col in ALL_NUMERIC_FEATURES:
        assert col in svc.feature_columns, col
    #encoder обучен на тех же категориальных колонках
    assert list(svc.encoder.cat_cols) == CATEGORICAL_FEATURES
    for col in svc.encoder.expected_columns:
        assert col in svc.feature_columns, col

    #политика: policy_v6.1.json == metadata thresholds == сервис
    cfg_file = config_from_dict(policy['config'])
    assert cfg_file == svc.policy_cfg
    assert thresholds(cfg_file) == (policy['thresholds']['review'], policy['thresholds']['block'])
    assert meta['thresholds'] == policy['thresholds']
    assert thresholds(svc.policy_cfg) == (svc.review_threshold, svc.threshold)
    assert svc.policy_doc == policy


def test_feature_vector_covers_model_columns_and_is_finite():
    svc = OnnxFraudService(model_dir=MODEL_DIR)
    eng = ProductionFeatureEngineer()
    raw = {'client_id': 1, 'order_id': 1, 'account_age_days': 10, 'order_amount': 2500.0,
           'product_category': 'Одежда', 'claimed_reason': 'Не подошёл размер',
           'delivery_address_type': 'pickup_point', 'payment_method': 'card',
           'shipping_region': 'SPB', 'days_since_purchase': 5, 'has_receipt': 1,
           'tags_removed': 0, 'missing_components': 0, 'order_timestamp': None}
    agg = {'orders_before': 3, 'returns_before': 1, 'returns_7d': 1, 'returns_30d': 1,
           'orders_30d': 2, 'accounts_per_ip': 1, 'accounts_per_device': 1, 'accounts_per_phone': 1,
           'device_age_days': 90, 'ip_age_days': 90, 'graph_available': 1.0,
           'shared_device_24h': 0, 'shared_device_7d': 0, 'shared_device_30d': 0,
           'shared_ip_1h': 0, 'shared_ip_24h': 0, 'shared_ip_7d': 0,
           'device_reuse_count': 0, 'ip_reuse_count': 0, 'last_shared_event_days': 999.0}
    feats = eng.prepare_features(raw, agg=agg)
    #fraudcore.build_features — тот же результат, что и обёртка сервинга
    assert feats == build_features(raw, agg)
    encoded = svc.encoder.transform_single(feats)
    vec = np.array([float(encoded.get(c, 0.0)) for c in svc.feature_columns], dtype=float)
    assert vec.shape == (len(svc.feature_columns),)
    assert np.all(np.isfinite(vec))
    #все ключевые группы признаков ненулевые/присутствуют
    assert feats['category'] == 'Одежда' and feats['claimed_reason'] == 'Не подошёл размер'
    assert feats['delivery_address_type'] == 'pickup_point'
    assert 'graph_available' in feats and feats['graph_available'] == 1.0
