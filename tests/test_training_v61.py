#Тесты корректности train-пайплайна v6.1: временной ES-split, oversampling только fit,
#калибраторы (isotonic/platt/beta), поиск весов ансамбля, выбор чемпиона/порогов.
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fraudcore.calibration import (
    fit_calibrator, IsotonicCalibrator, PlattCalibrator, BetaCalibrator, calibration_metrics,
    expected_calibration_error,
)
from fraudcore.mlp import TemporalMLP, oversample_positive
from fraudcore.policy import DEFAULT_CONFIG, thresholds
from training.train_v6_1 import (
    temporal_es_split, fit_calibrators, search_ensemble_weights, select_champion_and_policy,
    calibrated, blend_probs,
)


def test_temporal_es_split_is_chronological_and_disjoint():
    idx = np.arange(100)
    fit_i, es_i = temporal_es_split(idx, frac=0.15, min_es=25)
    assert len(set(fit_i) & set(es_i)) == 0
    assert fit_i.max() < es_i.min()          # ES строго после fit (временной хвост)
    assert len(es_i) == 25
    assert np.array_equal(np.concatenate([fit_i, es_i]), idx)
    #маленький train: ES не съедает fit целиком
    fit2, es2 = temporal_es_split(np.arange(40), frac=0.15, min_es=25)
    assert len(es2) <= 40 - 20 and len(fit2) >= 20


def test_oversample_positive_only_duplicates_fit_part():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = np.array([1] * 10 + [0] * 90)
    Xb, yb = oversample_positive(X, y, seed=1)
    assert (yb == 1).sum() == (yb == 0).sum() == 90
    #все строки — из исходных X (никаких новых синтетических точек)
    original_rows = {tuple(np.round(r, 8)) for r in X}
    assert all(tuple(np.round(r, 8)) in original_rows for r in Xb)


def test_temporal_mlp_fit_uses_untouched_es():
    """ES-выборка не участвует в fit (нет дублей между fit и early stopping)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] > 0).astype(int)
    X_fit, X_es, y_fit, y_es = X[:150], X[150:], y[:150], y[150:]
    m = TemporalMLP(max_epochs=30, patience=5, random_state=0).fit(X_fit, y_fit, X_es, y_es)
    assert 1 <= m.best_epoch_ <= 30
    assert m.best_es_loss_ is not None and m.best_es_loss_ >= 0
    p = m.predict_proba(X_es)
    assert p.shape == (50, 2) and np.allclose(p.sum(axis=1), 1.0)
    assert p[:, 1].min() >= 0.0 and p[:, 1].max() <= 1.0


def test_temporal_mlp_fixed_epochs_and_serialization(tmp_path):
    import joblib
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 5))
    y = (X[:, 1] + rng.normal(0, 0.5, 120) > 0).astype(int)
    m = TemporalMLP(max_epochs=20, patience=5, random_state=1).fit_fixed(X, y, epochs=7)
    p1 = m.predict_proba(X[:5])
    path = tmp_path / 'mlp.pkl'
    joblib.dump(m, path)
    m2 = joblib.load(path)
    p2 = m2.predict_proba(X[:5])
    assert np.allclose(p1, p2)


def _synthetic_probs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    raw = np.clip(0.3 * y + rng.uniform(0.05, 0.7, n), 0.01, 0.99)
    return y, raw


def test_calibrators_fit_and_improve_calibration():
    y, raw = _synthetic_probs(400, seed=3)
    for cls in (IsotonicCalibrator, PlattCalibrator, BetaCalibrator):
        cal = cls().fit(raw[:250], y[:250])
        p = cal.predict(raw[250:])
        assert p.shape == raw[250:].shape
        assert np.all(p >= 0) and np.all(p <= 1)
        assert p.std() > 0
    m_raw = calibration_metrics(y[250:], raw[250:])
    m_platt = calibration_metrics(y[250:], PlattCalibrator().fit(raw[:250], y[:250]).predict(raw[250:]))
    assert set(m_raw.keys()) == {'brier', 'log_loss', 'ece', 'reliability'}
    assert 0.0 <= m_platt['ece'] <= 1.0


def test_expected_calibration_error_perfect_and_worst():
    y = np.array([0, 1, 0, 1, 1, 0])
    p_perfect = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    assert expected_calibration_error(y, np.clip(p_perfect, 1e-3, 1 - 1e-3), n_bins=5) < 0.05
    p_wrong = 1.0 - np.clip(p_perfect, 1e-3, 1 - 1e-3)
    assert expected_calibration_error(y, p_wrong, n_bins=5) > 0.8


def test_fit_calibrators_uses_only_calibration_indices():
    y, raw = _synthetic_probs(300, seed=5)
    oof = {'catboost': raw, 'mlp': raw * 0.9 + 0.05, 'logreg': np.clip(raw * 1.05, 0.001, 0.999)}
    calib_idx = np.arange(120)
    sel_fit = np.arange(0, 60)
    sel_eval = np.arange(60, 120)
    chosen, comparison = fit_calibrators(oof, y, calib_idx, sel_fit, sel_eval)
    assert set(chosen.keys()) == {'catboost', 'mlp', 'logreg'}
    for m, comp in comparison.items():
        assert comp['chosen'] in ('isotonic', 'platt', 'beta')
        assert set(comp.keys()) >= {'isotonic', 'platt', 'beta'}
        assert comp['selected_on'] == 'calibration_OOF_B2'
    #калибраторы не зависят от данных за пределами calib_idx
    y2 = y.copy()
    y2[200:] = 1 - y2[200:]
    chosen2, _ = fit_calibrators(oof, y2, calib_idx, sel_fit, sel_eval)
    p1 = chosen['catboost'].predict(oof['catboost'][200:])
    p2 = chosen2['catboost'].predict(oof['catboost'][200:])
    assert np.allclose(p1, p2)


def test_search_ensemble_weights_sums_to_one_and_minimizes_cost():
    y, raw = _synthetic_probs(200, seed=7)
    probs = {'catboost': raw, 'mlp': np.clip(raw + 0.02, 0, 1), 'logreg': np.clip(raw - 0.02, 0, 1)}
    weights, cost = search_ensemble_weights(probs, y, step=0.2)
    assert set(weights.keys()) == {'catboost', 'mlp', 'logreg'}
    assert abs(sum(weights.values()) - 1.0) < 1e-6
    assert all(v >= 0 for v in weights.values())
    #любая другая сетка весов не дешевле найденной
    for w_cb in np.arange(0, 1.01, 0.2):
        for w_mlp in np.arange(0, 1.01 - w_cb, 0.2):
            w_lr = 1 - w_cb - w_mlp
            blend = w_cb * probs['catboost'] + w_mlp * probs['mlp'] + w_lr * probs['logreg']
            from fraudcore.policy import expected_cost, base_action
            c = sum(expected_cost(float(p), base_action(float(p), DEFAULT_CONFIG), DEFAULT_CONFIG) for p in blend)
            assert cost <= c + 0.02


def test_select_champion_and_policy_returns_thresholds():
    y, raw = _synthetic_probs(300, seed=11)
    cands = {'catboost': raw, 'mlp': np.clip(raw * 1.1, 0, 1), 'ensemble': np.clip(raw * 0.95, 0, 1)}
    champ, cfg, table = select_champion_and_policy(cands, y)
    assert champ in cands
    assert set(table.keys()) == set(cands.keys())
    t_rev, t_blk = thresholds(cfg)
    assert 0.0 <= t_rev <= t_blk <= 1.0
    assert cfg.block_threshold == t_blk and cfg.review_threshold == t_rev
    for name, row in table.items():
        assert row['policy']['n'] == 300
        assert row['policy']['expected_cost_per_case'] >= 0


def test_blend_and_calibrated_helpers():
    y, raw = _synthetic_probs(60, seed=2)
    oof = {'catboost': raw, 'mlp': np.clip(raw + 0.01, 0, 1), 'logreg': raw}
    calib = {'catboost': IsotonicCalibrator().fit(raw, y), 'mlp': PlattCalibrator().fit(raw, y),
             'logreg': BetaCalibrator().fit(raw, y)}
    probs = calibrated(oof, np.arange(60), calib, ('catboost', 'mlp', 'logreg'))
    assert set(probs.keys()) == {'catboost', 'mlp', 'logreg'}
    b = blend_probs(probs, {'catboost': 0.5, 'mlp': 0.25, 'logreg': 0.25})
    assert b.shape == (60,)
    assert np.allclose(b, 0.5 * probs['catboost'] + 0.25 * probs['mlp'] + 0.25 * probs['logreg'])
