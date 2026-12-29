#Тесты целостности артефактов: manifest, SHA-256, строгий ансамбль, явный fallback, отказы.
import json
import os
import shutil
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fraudcore.artifacts import (
    ArtifactError, load_manifest, validate_ensemble_config, verify_required,
)
from onnx_pipeline_3_ import OnnxFraudService, ProductionFeatureEngineer

SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'v6.1')


@pytest.fixture
def model_copy(tmp_path):
    dst = tmp_path / 'model'
    shutil.copytree(SRC, dst)
    return dst


def _manifest_copy(model_copy):
    return json.loads((model_copy / 'manifest.json').read_text(encoding='utf-8'))


def test_valid_manifest_loads(model_copy):
    svc = OnnxFraudService(model_dir=str(model_copy))
    assert svc.model_version == 'v6.1'
    assert svc.degraded is False
    assert svc.required_members


def test_missing_manifest_rejected(tmp_path):
    with pytest.raises(ArtifactError):
        OnnxFraudService(model_dir=str(tmp_path))


def test_sha256_mismatch_rejected(model_copy):
    #изменяем байт в metadata -> sha256 не совпадает
    p = model_copy / 'metadata_v6.1.json'
    p.write_text(p.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    with pytest.raises(ArtifactError, match='sha256 mismatch'):
        OnnxFraudService(model_dir=str(model_copy))


def test_missing_required_file_rejected_without_silent_degradation(model_copy, monkeypatch):
    monkeypatch.delenv('ALLOW_EXPLICIT_FALLBACK', raising=False)
    (model_copy / 'mlp_v6.1.pkl').unlink()
    with pytest.raises(ArtifactError, match='required artifact missing'):
        OnnxFraudService(model_dir=str(model_copy))


def test_missing_member_with_explicit_fallback_uses_own_model_and_calibrator(model_copy, monkeypatch):
    monkeypatch.setenv('ALLOW_EXPLICIT_FALLBACK', '1')
    (model_copy / 'mlp_v6.1.pkl').unlink()
    svc = OnnxFraudService(model_dir=str(model_copy))
    assert svc.degraded is True
    assert svc.champion == 'catboost'
    assert svc.required_members == ['catboost']
    assert any('fallback_used' in w for w in svc.warnings)
    #fallback реально считает (без выкидывания члена ансамбля из смеси)
    eng = ProductionFeatureEngineer()
    feats = eng.prepare_features({'account_age_days': 500, 'order_amount': 1000.0}, agg={
        'orders_before': 5, 'returns_before': 0, 'graph_available': 1.0})
    r = svc._run_inference(feats, 1, 1, 1)
    assert 0.0 <= r['probability_fraud'] <= 1.0
    assert r['degraded'] is True
    assert 'catboost' in r['member_probabilities']


def test_ensemble_weights_must_sum_to_one(model_copy):
    mf = _manifest_copy(model_copy)
    mf['champion'] = 'ensemble'
    mf['ensemble_members'] = ['catboost', 'mlp', 'logreg']
    mf['ensemble_weights'] = {'catboost': 0.5, 'mlp': 0.2, 'logreg': 0.2}
    with pytest.raises(ArtifactError, match='sum to 1'):
        validate_ensemble_config(mf)
    (model_copy / 'manifest.json').write_text(json.dumps(mf), encoding='utf-8')
    with pytest.raises(ArtifactError):
        OnnxFraudService(model_dir=str(model_copy))


def test_ensemble_requires_all_member_files_and_weights_keys(model_copy):
    mf = _manifest_copy(model_copy)
    mf['champion'] = 'ensemble'
    mf['ensemble_members'] = ['catboost', 'mlp', 'logreg']
    #не хватает ключа весов для logreg
    mf['ensemble_weights'] = {'catboost': 0.6, 'mlp': 0.4}
    with pytest.raises(ArtifactError, match='weights keys'):
        validate_ensemble_config(mf)
    #лишний член без файла
    mf['ensemble_members'] = ['catboost', 'mlp', 'logreg', 'xgb']
    mf['ensemble_weights'] = {'catboost': 0.4, 'mlp': 0.3, 'logreg': 0.2, 'xgb': 0.1}
    with pytest.raises(ArtifactError, match='no file'):
        validate_ensemble_config(mf)
    #отрицательный вес
    mf['ensemble_members'] = ['catboost', 'mlp', 'logreg']
    mf['ensemble_weights'] = {'catboost': 1.2, 'mlp': -0.2, 'logreg': 0.0}
    with pytest.raises(ArtifactError, match='non-negative'):
        validate_ensemble_config(mf)


def test_ensemble_valid_weights_accepted(model_copy):
    mf = _manifest_copy(model_copy)
    mf['champion'] = 'ensemble'
    mf['ensemble_members'] = ['catboost', 'mlp', 'logreg']
    mf['ensemble_weights'] = {'catboost': 0.6, 'mlp': 0.2, 'logreg': 0.2}
    assert validate_ensemble_config(mf) == mf['ensemble_weights']
    (model_copy / 'manifest.json').write_text(json.dumps(mf), encoding='utf-8')
    svc = OnnxFraudService(model_dir=str(model_copy))
    assert svc.champion == 'ensemble'
    assert set(svc.required_members) == {'catboost', 'mlp', 'logreg'}
    eng = ProductionFeatureEngineer()
    feats = eng.prepare_features({'account_age_days': 500, 'order_amount': 1000.0}, agg={
        'orders_before': 5, 'returns_before': 0, 'graph_available': 1.0})
    r = svc._run_inference(feats, 1, 1, 1)
    assert set(r['member_probabilities'].keys()) == {'catboost', 'mlp', 'logreg'}


def test_member_inference_failure_is_not_silently_swallowed(model_copy):
    svc = OnnxFraudService(model_dir=str(model_copy))

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError('member crashed')

    svc.members[svc.required_members[0]] = Broken()
    X = pd.DataFrame([{c: 0.0 for c in svc.feature_columns}])
    with pytest.raises(RuntimeError, match='member crashed'):
        svc._member_probabilities(X)


def test_metadata_version_must_match_manifest(model_copy):
    mf = _manifest_copy(model_copy)
    mf['feature_schema_version'] = 'v6.0-unknown'
    (model_copy / 'manifest.json').write_text(json.dumps(mf), encoding='utf-8')
    with pytest.raises(ArtifactError, match='unsupported feature_schema_version'):
        load_manifest(str(model_copy))


def test_path_traversal_in_manifest_rejected(model_copy):
    mf = _manifest_copy(model_copy)
    mf['files']['metadata']['path'] = '../outside.json'
    (model_copy / 'manifest.json').write_text(json.dumps(mf), encoding='utf-8')
    with pytest.raises(ArtifactError):
        verify_required(str(model_copy), mf)
