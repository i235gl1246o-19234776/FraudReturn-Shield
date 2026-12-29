#Обучение v6.1: раздельные этапы TRAIN → CALIBRATION → ENSEMBLE VALIDATION → POLICY VALIDATION → TEST.
#
#Схема (строго временная, без повторного использования одной выборки для разных задач):
#  1) TEST = последние 15% размеченных возвратов по времени; не участвует ни в чём до финальной оценки.
#  2) DEV = первые 85%, делится на 5 временных блоков B0..B4.
#  3) Rolling temporal OOF: для i=1..4 модель обучается на B0..B(i-1) (внутри — early stopping
#     на последних 15% прошлого, БЕЗ oversampling для ES) и предсказывает B(i).
#        CALIBRATION      = OOF B1+B2   -> сравнение и обучение калибраторов (isotonic/platt/beta)
#        ENSEMBLE_VAL     = OOF B3      -> подбор весов ансамбля (и проверка суммы весов)
#        POLICY_VAL       = OOF B4      -> подбор порогов BLOCK/REVIEW и выбор чемпиона по Expected Cost
#  4) Финальные модели обучаются на всём DEV (фиксированные итерации/эпохи из OOF-фолдов).
#  5) TEST — независимая out-of-time оценка: метрики, policy report, bootstrap CI, unseen-client, ring-segment.
#  6) Ablation графа A (base) / B (+старый граф) / C (+временной граф) — только CatBoost.
#  7) Повторные seeds для оценки устойчивости (артефакты сохраняются для primary seed).
#  8) Артефакты + policy_v6.1.json + metadata_v6.1.json + manifest.json (SHA-256) + отчёт эксперимента.
#
#Запуск: python -m training.train_v6_1 --out models/v6.1

import argparse
import hashlib
import json
import os
import subprocess
import time
import warnings
from datetime import datetime
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import psycopg2
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraudcore.artifacts import sha256_file
from fraudcore.calibration import fit_calibrator, calibration_metrics
from fraudcore.features import (
    NUMERIC_FEATURES, GRAPH_FEATURES, ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    build_features,
)
from fraudcore.graph import BASE_GRAPH_FEATURES, TEMPORAL_GRAPH_FEATURES
from fraudcore.mlp import TemporalMLP
from fraudcore.policy import (
    DecisionConfig, DEFAULT_CONFIG, tune_thresholds, with_thresholds, config_to_dict,
    thresholds, policy_report, expected_cost, base_action, rule_veto,
)
from test.feature_encoder import OneHotFeatureEncoder
from training.train_v5 import load_events
from training.train_v6 import build_dataset_v6

warnings.filterwarnings('ignore')
MODEL_VERSION = 'v6.1'
SCHEMA_VERSION = 'v6.1'
POLICY_VERSION = 'v6.1'
FEATURE_COLS_ALL = ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
SEEDS_DEFAULT = [42, 7, 13, 2024, 99]
_T0 = time.time()


def log(msg):
    print(f'[{time.time() - _T0:6.1f}s] {msg}', flush=True)


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    except Exception:
        return 'unknown'


def data_hash(df: pd.DataFrame) -> str:
    cols = [c for c in ('return_id', 'client_id', 'label', 'created_at') if c in df.columns]
    if not cols:
        return 'unknown'
    h = hashlib.sha256()
    h.update(df[cols].sort_values(cols[0]).to_csv(index=False).encode('utf-8'))
    return h.hexdigest()[:16]


#--- метрики ---
def ranking_metrics(y, p) -> Dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = {'n': int(len(y)), 'fraud_rate': round(float(y.mean()), 4) if len(y) else 0.0}
    if len(set(y.tolist())) > 1:
        out['pr_auc'] = round(float(average_precision_score(y, p)), 4)
        out['roc_auc'] = round(float(roc_auc_score(y, p)), 4)
    else:
        out['pr_auc'] = None
        out['roc_auc'] = None
    neg = p[y == 0]
    pos = p[y == 1]
    if len(neg) and len(pos):
        thr = np.quantile(neg, 0.99)
        out['recall_at_fpr1'] = round(float((pos >= thr).mean()), 4)
    else:
        out['recall_at_fpr1'] = None
    cm = calibration_metrics(y, p) if len(y) else {'brier': None, 'log_loss': None, 'ece': None}
    out.update({'brier': cm['brier'], 'log_loss': cm['log_loss'], 'ece': cm['ece']})
    if 'reliability' in cm:
        out['reliability'] = cm['reliability']
    return out


def bootstrap_ci(y, p, cfg: DecisionConfig, n_boot: int = 300, seed: int = 42) -> Dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    prs, r1, costs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb, pb = y[idx], p[idx]
        if len(set(yb.tolist())) > 1:
            prs.append(average_precision_score(yb, pb))
            neg, pos = pb[yb == 0], pb[yb == 1]
            if len(neg) and len(pos):
                r1.append((pos >= np.quantile(neg, 0.99)).mean())
        rep = policy_report(yb, pb, cfg)
        costs.append(rep['expected_cost_per_case'])

    def ci(v):
        if not v:
            return None
        return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]

    return {'pr_auc_95ci': ci(prs), 'recall_at_fpr1_95ci': ci(r1),
            'expected_cost_per_case_95ci': ci(costs), 'n_boot': n_boot}


#--- разбиение и обучение моделей ---
def temporal_es_split(idx: np.ndarray, frac: float = 0.15, min_es: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """Делит упорядоченный по времени индекс на fit-часть и независимый хвост для early stopping."""
    n_es = max(min_es, int(round(len(idx) * frac)))
    n_es = min(n_es, len(idx) - 20)
    if n_es <= 0:
        return idx, idx[:0]
    return idx[:-n_es], idx[-n_es:]


def fit_catboost(X_fit, y_fit, X_es, y_es, seed: int):
    spw = float((np.asarray(y_fit) == 0).sum() / max(1, (np.asarray(y_fit) == 1).sum()))
    model = CatBoostClassifier(
        iterations=1000, learning_rate=0.05, depth=6, loss_function='Logloss', eval_metric='PRAUC',
        scale_pos_weight=spw, early_stopping_rounds=60, random_seed=seed, verbose=False, thread_count=4,
    )
    if X_es is not None and len(X_es) > 5 and len(set(np.asarray(y_es).tolist())) > 1:
        model.fit(Pool(X_fit, y_fit), eval_set=Pool(X_es, y_es))
        best_it = int(model.get_best_iteration() + 1)
    else:
        model.fit(Pool(X_fit, y_fit))
        best_it = 300
    return model, best_it


def fit_catboost_fixed(X, y, iters: int, seed: int):
    spw = float((np.asarray(y) == 0).sum() / max(1, (np.asarray(y) == 1).sum()))
    model = CatBoostClassifier(
        iterations=max(50, int(iters)), learning_rate=0.05, depth=6, loss_function='Logloss',
        scale_pos_weight=spw, random_seed=seed, verbose=False, thread_count=4,
    )
    model.fit(Pool(X, y))
    return model


def fit_logreg(X, y):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0)),
    ]).fit(X, y)


def fit_mlp_temporal(X_fit, y_fit, X_es, y_es, seed: int, max_epochs: int = 250, patience: int = 20):
    mlp = TemporalMLP(random_state=seed, max_epochs=max_epochs, patience=patience)
    if X_es is not None and len(X_es) > 5 and len(set(np.asarray(y_es).tolist())) > 1:
        mlp.fit(X_fit, y_fit, X_es, y_es)
        epochs = mlp.best_epoch_ or 50
    else:
        epochs = 100
        mlp.fit_fixed(X_fit, y_fit, epochs)
    return mlp, int(epochs)


def rolling_oof_catboost(X_dev, y_dev, blocks, cols, seed):
    oof = np.full(len(y_dev), np.nan)
    best_iters = []
    for i in range(1, len(blocks)):
        tr = np.concatenate(blocks[:i])
        val = blocks[i]
        fit_i, es_i = temporal_es_split(tr)
        cb, bi = fit_catboost(X_dev.iloc[fit_i][cols], y_dev[fit_i], X_dev.iloc[es_i][cols], y_dev[es_i], seed)
        oof[val] = cb.predict_proba(X_dev.iloc[val][cols])[:, 1]
        best_iters.append(bi)
    return oof, best_iters


def rolling_oof_all(X_dev, y_dev, blocks, cols, seed):
    """OOF для catboost, mlp, logreg на временных блоках blocks[1..K-1]."""
    oof = {m: np.full(len(y_dev), np.nan) for m in ('catboost', 'mlp', 'logreg')}
    best_iters, best_epochs = [], []
    for i in range(1, len(blocks)):
        tr = np.concatenate(blocks[:i])
        val = blocks[i]
        fit_i, es_i = temporal_es_split(tr)
        Xf, yf = X_dev.iloc[fit_i][cols], y_dev[fit_i]
        Xe, ye = X_dev.iloc[es_i][cols], y_dev[es_i]
        cb, bi = fit_catboost(Xf, yf, Xe, ye, seed)
        oof['catboost'][val] = cb.predict_proba(X_dev.iloc[val][cols])[:, 1]
        best_iters.append(bi)
        lr = fit_logreg(X_dev.iloc[tr][cols], y_dev[tr])
        oof['logreg'][val] = lr.predict_proba(X_dev.iloc[val][cols])[:, 1]
        mlp, ep = fit_mlp_temporal(Xf, yf, Xe, ye, seed)
        oof['mlp'][val] = mlp.predict_proba(X_dev.iloc[val][cols])[:, 1]
        best_epochs.append(ep)
    return oof, best_iters, best_epochs


def fit_calibrators(oof, y_dev, calib_idx, sel_fit_idx, sel_eval_idx, members=('catboost', 'mlp', 'logreg')):
    """Выбор метода калибровки на CALIBRATION (fit B1 -> eval B2, строго вперёд по времени),
    затем финальный калибратор выбранного метода обучается на всём CALIBRATION (B1+B2).
    POLICY_VAL (B4) в выборе калибровки не участвует."""
    chosen, comparison = {}, {}
    for m in members:
        res = {}
        for method in ('isotonic', 'platt', 'beta'):
            c = fit_calibrator(method, oof[m][sel_fit_idx], y_dev[sel_fit_idx])
            p_eval = c.predict(oof[m][sel_eval_idx])
            met = calibration_metrics(y_dev[sel_eval_idx], p_eval)
            res[method] = {'brier': met['brier'], 'log_loss': met['log_loss'], 'ece': met['ece']}
        best = min(res, key=lambda k: (res[k]['log_loss'], res[k]['brier']))
        chosen[m] = fit_calibrator(best, oof[m][calib_idx], y_dev[calib_idx])
        comparison[m] = {'chosen': best, 'selected_on': 'calibration_OOF_B2', **res}
    return chosen, comparison


def calibrated(oof, idx, cal_dict, members):
    return {m: cal_dict[m].predict(oof[m][idx]) for m in members}


def search_ensemble_weights(probs: Dict[str, np.ndarray], y, members=('catboost', 'mlp', 'logreg'),
                            cfg: DecisionConfig = DEFAULT_CONFIG, step: float = 0.1) -> Tuple[Dict[str, float], float]:
    """Подбор весов ансамбля на ENSEMBLE_VAL: минимум ожидаемой стоимости (tie-break — Brier)."""
    grid = [round(i * step, 4) for i in range(int(round(1 / step)) + 1)]
    best = (None, float('inf'), float('inf'))
    for w_cb in grid:
        for w_mlp in grid:
            w_lr = round(1.0 - w_cb - w_mlp, 4)
            if w_lr < -1e-9 or w_lr > 1:
                continue
            weights = {'catboost': w_cb, 'mlp': w_mlp, 'logreg': max(0.0, w_lr)}
            blend = sum(weights[m] * probs[m] for m in members)
            cost = sum(expected_cost(float(p), base_action(float(p), cfg), cfg) for p in blend)
            brier = float(np.mean((blend - y) ** 2))
            key = (cost, brier)
            if key < (best[1], best[2]):
                best = (weights, cost, brier)
    weights = best[0]
    total = sum(weights.values())
    weights = {k: round(v / total, 6) for k, v in weights.items()}
    return weights, round(float(best[1]), 2)


def blend_probs(probs: Dict[str, np.ndarray], weights: Dict[str, float]):
    return sum(weights[m] * probs[m] for m in weights)


def select_champion_and_policy(policy_probs: Dict[str, np.ndarray], y_pol):
    """POLICY_VAL: для каждого кандидата подбор порогов REVIEW/BLOCK и оценка Expected Cost."""
    out = {}
    for name, p in policy_probs.items():
        t_review, t_block, exp_sum = tune_thresholds(y_pol, p, DEFAULT_CONFIG, grid_size=50)
        cfg = with_thresholds(DEFAULT_CONFIG, t_review, t_block)
        rep = policy_report(y_pol, p, cfg)
        out[name] = {'cfg': cfg, 'policy': rep, 'ranking': ranking_metrics(y_pol, p)}
    champion = min(out, key=lambda k: (out[k]['policy']['expected_cost_per_case'],
                                       out[k]['ranking']['log_loss']))
    return champion, out[champion]['cfg'], out


def anomaly_scores(scaler, iforest, X_numeric):
    return iforest.score_samples(scaler.transform(X_numeric))


def run_pipeline(df: pd.DataFrame, encoder: OneHotFeatureEncoder, seed: int, save_dir: str = None,
                 members=('catboost', 'mlp', 'logreg')) -> Dict:
    """Полный цикл v6.1 для одного seed. Возвращает dict с артефактами и метриками."""
    df = df.sort_values('created_at').reset_index(drop=True)
    n = len(df)
    n_test = int(round(n * 0.15))
    dev = df.iloc[:n - n_test].reset_index(drop=True)
    test = df.iloc[n - n_test:].reset_index(drop=True)
    X_dev = encoder.transform(dev[FEATURE_COLS_ALL])
    X_test = encoder.transform(test[FEATURE_COLS_ALL])
    feature_columns = list(X_dev.columns)
    y_dev = dev['is_fraud'].astype(int).values
    y_test = test['is_fraud'].astype(int).values

    blocks = np.array_split(np.arange(len(dev)), 5)
    calib_idx = np.concatenate([blocks[1], blocks[2]])
    ens_idx = blocks[3]
    pol_idx = blocks[4]

    oof, best_iters, best_epochs = rolling_oof_all(X_dev, y_dev, blocks, feature_columns, seed)
    #CALIBRATION: выбор метода на B1->B2, финальный калибратор — на B1+B2
    cal_dict, cal_comparison = fit_calibrators(oof, y_dev, calib_idx, blocks[1], blocks[2], members=members)

    probs_ens = calibrated(oof, ens_idx, cal_dict, members)
    weights, ens_val_cost = search_ensemble_weights(probs_ens, y_dev[ens_idx], members=members)

    probs_pol = calibrated(oof, pol_idx, cal_dict, members)
    candidates_pol = {m: probs_pol[m] for m in members}
    candidates_pol['ensemble'] = blend_probs(probs_pol, weights)
    champion, cfg, policy_val_table = select_champion_and_policy(candidates_pol, y_dev[pol_idx])

    #--- финальные модели на всём DEV ---
    cb_iters = int(round(float(np.median(best_iters))))
    mlp_epochs = int(round(float(np.median(best_epochs))))
    cb_final = fit_catboost_fixed(X_dev[feature_columns], y_dev, cb_iters, seed)
    lr_final = fit_logreg(X_dev[feature_columns], y_dev)
    mlp_final = TemporalMLP(random_state=seed).fit_fixed(X_dev[feature_columns], y_dev, mlp_epochs)

    #--- аномалия на легитиме DEV ---
    legit_mask = y_dev == 0
    scaler = StandardScaler().fit(X_dev[ALL_NUMERIC_FEATURES][legit_mask])
    iforest = IsolationForest(contamination=0.05, random_state=seed, n_jobs=-1)
    iforest.fit(scaler.transform(X_dev[ALL_NUMERIC_FEATURES][legit_mask]))
    sc = anomaly_scores(scaler, iforest, X_dev[ALL_NUMERIC_FEATURES][legit_mask])
    anomaly_threshold = float(np.percentile(sc, 5))

    #--- TEST: финальные модели + замороженные калибраторы/веса/пороги ---
    raw_test = {
        'catboost': cb_final.predict_proba(X_test[feature_columns])[:, 1],
        'mlp': mlp_final.predict_proba(X_test[feature_columns])[:, 1],
        'logreg': lr_final.predict_proba(X_test[feature_columns])[:, 1],
    }
    cal_test = {m: cal_dict[m].predict(raw_test[m]) for m in members}
    test_probs = {m: cal_test[m] for m in members}
    test_probs['ensemble'] = blend_probs(cal_test, weights)
    p_test = test_probs[champion]

    #правила/аномалия для policy report (на тесте)
    test_anomaly = anomaly_scores(scaler, iforest, X_test[ALL_NUMERIC_FEATURES]) < anomaly_threshold
    feat_dicts = test[ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES].to_dict('records')
    test_veto = np.array([rule_veto(r) for r in feat_dicts])

    metrics_test = ranking_metrics(y_test, p_test)
    metrics_test['policy'] = policy_report(y_test, p_test, cfg, test_anomaly, test_veto)
    metrics_test['policy_no_anomaly'] = policy_report(y_test, p_test, cfg, [False] * len(y_test), test_veto)
    metrics_test['policy_no_veto'] = policy_report(y_test, p_test, cfg, test_anomaly, [False] * len(y_test))
    metrics_test['policy_probability_only'] = policy_report(y_test, p_test, cfg)
    metrics_test['calibration'] = calibration_metrics(y_test, p_test)
    metrics_test['bootstrap_ci'] = bootstrap_ci(y_test, p_test, cfg, n_boot=300, seed=seed)
    metrics_test['test_probs_by_model'] = {k: ranking_metrics(y_test, v) for k, v in test_probs.items()}

    #--- сегменты: unseen clients и fraud-ring ---
    dev_clients = set(dev['client_id'].astype(int))
    unseen_mask = ~test['client_id'].astype(int).isin(dev_clients).values
    seg = {}
    if unseen_mask.any():
        seg['unseen_clients'] = {'n': int(unseen_mask.sum()),
                                 **ranking_metrics(y_test[unseen_mask], p_test[unseen_mask]),
                                 'policy': policy_report(y_test[unseen_mask], p_test[unseen_mask], cfg)}
    #ring-сегмент: клиенты, делящие устройство с другим клиентом (без использования признаков в обучении)
    ring_clients = RING_CLIENTS_CACHE.get('set')
    if ring_clients:
        ring_mask = test['client_id'].astype(int).isin(ring_clients).values
        if ring_mask.any():
            yy, pp = y_test[ring_mask], p_test[ring_mask]
            seg['fraud_ring_segment'] = {
                'n': int(ring_mask.sum()), 'fraud_rate': round(float(yy.mean()), 4),
                'mean_prob': round(float(pp.mean()), 4),
                'detection_rate_non_approve': round(float((pp >= thresholds(cfg)[0]).mean()), 4),
                'policy': policy_report(yy, pp, cfg),
            }
    metrics_test['segments'] = seg

    #--- latency однократного инференса (мс/строка) ---
    lat = []
    for i in range(len(X_test)):
        row = X_test.iloc[[i]]
        t0 = time.perf_counter()
        raw = {m: float(model.predict_proba(row[feature_columns])[0][1])
               for m, model in (('catboost', cb_final), ('mlp', mlp_final), ('logreg', lr_final))}
        cm = {m: float(cal_dict[m].predict([raw[m]])[0]) for m in members}
        p = float(blend_probs({m: np.array([cm[m]]) for m in members}, weights)[0]) if champion == 'ensemble' else cm[champion]
        _ = anomaly_scores(scaler, iforest, row[ALL_NUMERIC_FEATURES])
        _ = base_action(p, cfg)
        lat.append((time.perf_counter() - t0) * 1000.0)
    metrics_test['latency_ms_per_row'] = round(float(np.mean(lat)), 3)

    result = {
        'seed': seed, 'splits': {'dev': len(dev), 'test': len(test),
                                 'blocks_dev': [len(b) for b in blocks]},
        'champion': champion, 'ensemble_weights': weights, 'cfg': cfg,
        'calibration_methods': {m: cal_comparison[m]['chosen'] for m in members},
        'calibration_comparison': cal_comparison,
        'policy_val_table': {k: {'thresholds': v['policy']['thresholds'],
                                 'expected_cost_per_case': v['policy']['expected_cost_per_case'],
                                 'review_share': v['policy']['review_share'],
                                 'pr_auc': v['ranking']['pr_auc'], 'brier': v['ranking']['brier']}
                             for k, v in policy_val_table.items()},
        'metrics_test': metrics_test,
        'best_iters_cb': int(cb_iters), 'best_epochs_mlp': int(mlp_epochs),
        'anomaly_threshold': anomaly_threshold,
        'models': {'catboost': cb_final, 'mlp': mlp_final, 'logreg': lr_final},
        'calibrators': cal_dict, 'scaler': scaler, 'iforest': iforest,
        'encoder': encoder, 'feature_columns': feature_columns,
        'X_dev': X_dev, 'y_dev': y_dev, 'X_test': X_test, 'y_test': y_test,
        'dev': dev, 'test': test, 'oof': oof, 'blocks': blocks,
        'calib_idx': calib_idx, 'ens_idx': ens_idx, 'pol_idx': pol_idx,
    }
    return result


RING_CLIENTS_CACHE: Dict = {}


def compute_ring_clients(ev: dict) -> set:
    """Клиенты, которые делят device_id хотя бы с одним другим клиентом (группировка для оценки)."""
    s = ev['sessions'].dropna(subset=['device_id'])
    dev_users = s.groupby('device_id')['client_id'].nunique()
    shared_devs = set(dev_users[dev_users >= 2].index)
    return set(s[s['device_id'].isin(shared_devs)]['client_id'].astype(int).unique())


def ablation_graph(df: pd.DataFrame, encoder: OneHotFeatureEncoder, seed: int) -> Dict:
    """A (base) / B (base + старые 8 графовых) / C (base + временные графовые) — только CatBoost."""
    df = df.sort_values('created_at').reset_index(drop=True)
    n_test = int(round(len(df) * 0.15))
    dev, test = df.iloc[:len(df) - n_test].reset_index(drop=True), df.iloc[len(df) - n_test:].reset_index(drop=True)
    X_dev = encoder.transform(dev[FEATURE_COLS_ALL])
    X_test = encoder.transform(test[FEATURE_COLS_ALL])
    y_dev = dev['is_fraud'].astype(int).values
    y_test = test['is_fraud'].astype(int).values
    all_cols = list(X_dev.columns)
    graph_cols = set(GRAPH_FEATURES)
    base_cols = [c for c in all_cols if c not in graph_cols]
    old_cols = base_cols + [c for c in all_cols if c in set(BASE_GRAPH_FEATURES)]
    new_cols = base_cols + [c for c in all_cols if c in set(TEMPORAL_GRAPH_FEATURES)]
    variants = {'A_catboost_base': base_cols, 'B_catboost_old_graph': old_cols,
                'C_catboost_temporal_graph': new_cols}
    blocks = np.array_split(np.arange(len(dev)), 5)
    calib_idx = np.concatenate([blocks[1], blocks[2]])
    pol_idx = blocks[4]
    out = {}
    for name, cols in variants.items():
        oof, best_iters = rolling_oof_catboost(X_dev, y_dev, blocks, cols, seed)
        cal = fit_calibrator('isotonic', oof[calib_idx], y_dev[calib_idx])
        p_pol = cal.predict(oof[pol_idx])
        t_rev, t_blk, _ = tune_thresholds(y_dev[pol_idx], p_pol, DEFAULT_CONFIG, grid_size=50)
        cfg = with_thresholds(DEFAULT_CONFIG, t_rev, t_blk)
        cb = fit_catboost_fixed(X_dev[cols], y_dev, int(round(float(np.median(best_iters)))), seed)
        p_test = cal.predict(cb.predict_proba(X_test[cols])[:, 1])
        out[name] = {
            'n_features': len(cols), **ranking_metrics(y_test, p_test),
            'policy': policy_report(y_test, p_test, cfg),
        }
    return out


def save_artifacts(out_dir: str, res: Dict, df: pd.DataFrame, seeds_metrics: Dict, ablation: Dict,
                   git_commit_sha: str, data_ver: str, runtime_sec: float):
    os.makedirs(out_dir, exist_ok=True)
    f = lambda name: os.path.join(out_dir, name)
    enc: OneHotFeatureEncoder = res['encoder']
    enc.save(f('ohe_encoder_v6.1.pkl'))
    joblib.dump(res['scaler'], f('scaler_v6.1.pkl'))
    joblib.dump(res['iforest'], f('anomaly_model_v6.1.pkl'))
    res['models']['catboost'].save_model(f('catboost_v6.1.cbm'))
    onnx_ok = True
    try:
        res['models']['catboost'].save_model(f('fraud_model_v6.1.onnx'), format='onnx')
    except Exception as e:
        onnx_ok = False
        log(f"[WARN] ONNX export skipped: {e}")
    joblib.dump(res['models']['mlp'], f('mlp_v6.1.pkl'))
    joblib.dump(res['models']['logreg'], f('logreg_v6.1.pkl'))
    joblib.dump(res['calibrators'], f('calibrators_v6.1.pkl'))

    cfg: DecisionConfig = res['cfg']
    t_review, t_block = thresholds(cfg)
    policy_doc = {
        'policy_version': POLICY_VERSION,
        'config': config_to_dict(cfg),
        'thresholds': {'review': t_review, 'block': t_block},
        'costs': {'fp_cost': cfg.fp_cost, 'fn_cost': cfg.fn_cost, 'review_cost': cfg.review_cost,
                  'review_catch_rate': cfg.review_catch_rate, 'review_friction': cfg.review_friction},
        'tuned_on': 'policy_validation_oof_block_B4',
        'expected_cost_function': 'APPROVE=p*FN; BLOCK=(1-p)*FP; REVIEW=RC+(1-p)*F + p*(1-catch)*FN',
    }
    with open(f('policy_v6.1.json'), 'w', encoding='utf-8') as fh:
        json.dump(policy_doc, fh, indent=2, ensure_ascii=False)

    metrics = res['metrics_test']
    metadata = {
        'model_version': MODEL_VERSION,
        'feature_schema_version': SCHEMA_VERSION,
        'policy_version': POLICY_VERSION,
        'champion': res['champion'],
        'ensemble_members': ['catboost', 'mlp', 'logreg'],
        'ensemble_weights': res['ensemble_weights'],
        'feature_columns': res['feature_columns'],
        'numeric_columns': ALL_NUMERIC_FEATURES,
        'graph_features': GRAPH_FEATURES,
        'graph_feature_sets': {'base': BASE_GRAPH_FEATURES, 'temporal': TEMPORAL_GRAPH_FEATURES},
        'categorical_features': CATEGORICAL_FEATURES,
        'anomaly_threshold': res['anomaly_threshold'],
        'calibration_methods': res['calibration_methods'],
        'calibration_comparison': res['calibration_comparison'],
        'thresholds': policy_doc['thresholds'],
        'split_policy': {
            'test_fraction': 0.15, 'dev_blocks': 5,
            'calibration': 'OOF blocks B1+B2', 'ensemble_validation': 'OOF block B3',
            'policy_validation': 'OOF block B4', 'final_test': 'last 15% chronological',
        },
        'splits': res['splits'],
        'policy_validation_table': res['policy_val_table'],
        'metrics_test': {k: v for k, v in metrics.items() if k != 'calibration'},
        'calibration_test': metrics.get('calibration'),
        'seeds_metrics': seeds_metrics,
        'ablation_graph': ablation,
        'hyperparameters': {'catboost_iters': res['best_iters_cb'], 'mlp_epochs': res['best_epochs_mlp'],
                            'mlp_hidden': [64, 32], 'lr_C': 1.0},
        'git_commit': git_commit_sha, 'data_hash': data_ver,
        'trained_at': datetime.now().isoformat(), 'runtime_sec': round(runtime_sec, 1),
    }
    with open(f('metadata_v6.1.json'), 'w', encoding='utf-8') as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False, default=str)

    files = {}
    rel_files = {
        'metadata': 'metadata_v6.1.json', 'catboost': 'catboost_v6.1.cbm',
        'mlp': 'mlp_v6.1.pkl', 'logreg': 'logreg_v6.1.pkl',
        'calibrators': 'calibrators_v6.1.pkl', 'encoder': 'ohe_encoder_v6.1.pkl',
        'scaler': 'scaler_v6.1.pkl', 'anomaly_model': 'anomaly_model_v6.1.pkl',
        'policy': 'policy_v6.1.json',
    }
    if onnx_ok:
        rel_files['onnx'] = 'fraud_model_v6.1.onnx'
    for key, rel in rel_files.items():
        files[key] = {'path': rel, 'sha256': sha256_file(f(rel))}
    manifest = {
        'model_version': MODEL_VERSION,
        'feature_schema_version': SCHEMA_VERSION,
        'policy_version': POLICY_VERSION,
        'champion': res['champion'],
        'ensemble_members': ['catboost', 'mlp', 'logreg'],
        'ensemble_weights': res['ensemble_weights'],
        'ensemble_calibrator': None,
        'fallback': {'model': 'catboost', 'calibrator': 'catboost'},
        'required': ['metadata', 'catboost', 'mlp', 'logreg', 'calibrators', 'encoder',
                     'scaler', 'anomaly_model', 'policy'],
        'files': files,
        'git_commit': git_commit_sha, 'data_hash': data_ver,
        'created_at': datetime.now().isoformat(),
    }
    with open(f('manifest.json'), 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    #отчёт эксперимента (для воспроизводимости)
    os.makedirs('docs/reports', exist_ok=True)
    experiment = {
        'experiment_id': f'v6.1_seed{res["seed"]}_{data_ver}_{git_commit_sha}',
        'git_commit': git_commit_sha, 'data_version': data_ver, 'feature_schema': SCHEMA_VERSION,
        'policy_version': POLICY_VERSION, 'model_parameters': metadata['hyperparameters'],
        'random_seed': res['seed'], 'split_definition': metadata['split_policy'],
        'calibration_method': res['calibration_methods'],
        'champion': res['champion'], 'ensemble_weights': res['ensemble_weights'],
        'metrics_test': metadata['metrics_test'], 'calibration_test': metadata['calibration_test'],
        'policy_validation_table': res['policy_val_table'],
        'seeds_metrics': seeds_metrics, 'ablation_graph': ablation,
        'artifact_hashes': {k: v['sha256'] for k, v in files.items()},
    }
    with open(os.path.join('docs', 'reports', 'experiment_v6_1.json'), 'w', encoding='utf-8') as fh:
        json.dump(experiment, fh, indent=2, ensure_ascii=False, default=str)
    return manifest, metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/v6.1')
    ap.add_argument('--seeds', default=','.join(str(s) for s in SEEDS_DEFAULT))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    primary_seed = seeds[0]

    params = {'host': os.getenv('DB_HOST', 'localhost'), 'port': int(os.getenv('DB_PORT', '5432')),
              'database': os.getenv('DB_NAME', 'fraudreturn'), 'user': os.getenv('DB_USER', 'postgres'),
              'password': os.getenv('DB_PASSWORD', 'postgres')}
    conn = psycopg2.connect(**params)
    ev = load_events(conn)
    conn.close()
    RING_CLIENTS_CACHE['set'] = compute_ring_clients(ev)

    df = build_dataset_v6(ev)
    df = df.sort_values('created_at').reset_index(drop=True)
    dver = data_hash(df)
    gsha = git_commit()
    log(f"Датасет v6.1: {len(df)} размеченных возвратов, фрод {df['is_fraud'].mean():.2%}, "
        f"data_hash={dver}, git={gsha}")

    encoder = OneHotFeatureEncoder()
    encoder.fit(df[FEATURE_COLS_ALL], CATEGORICAL_FEATURES)

    #--- основной прогон (primary seed) с артефактами ---
    res = run_pipeline(df, encoder, primary_seed, save_dir=args.out)
    m = res['metrics_test']
    log(f"[seed {primary_seed}] champion={res['champion']} weights={res['ensemble_weights']} "
        f"thresholds={thresholds(res['cfg'])}")
    log(f"  TEST: PR-AUC={m['pr_auc']} ROC-AUC={m['roc_auc']} Brier={m['brier']} ECE={m['ece']} "
        f"R@FPR1={m['recall_at_fpr1']} | policy={m['policy']['expected_cost_per_case']} "
        f"review_share={m['policy']['review_share']} latency={m['latency_ms_per_row']}ms")
    log('  policy_val: ' + json.dumps(res['policy_val_table'], ensure_ascii=False))
    log('  calibration: ' + json.dumps(res['calibration_methods']))

    #--- ablation графа (CatBoost) ---
    ablation = ablation_graph(df, encoder, primary_seed)
    log('  ablation: ' + json.dumps({k: {'pr_auc': v['pr_auc'], 'brier': v['brier'],
                                          'cost': v['policy']['expected_cost_per_case'],
                                          'recall': v['policy']['recall_all_fraud']}
                                      for k, v in ablation.items()}, ensure_ascii=False))

    #--- повторные seeds: устойчивость ---
    seeds_metrics = {'primary_seed': primary_seed,
                     f'seed_{primary_seed}': {k: m[k] for k in ('pr_auc', 'roc_auc', 'brier', 'log_loss',
                                                                'ece', 'recall_at_fpr1', 'policy')}}
    for s in seeds[1:]:
        rs = run_pipeline(df, encoder, s)
        ms = rs['metrics_test']
        seeds_metrics[f'seed_{s}'] = {k: ms[k] for k in ('pr_auc', 'roc_auc', 'brier', 'log_loss',
                                                         'ece', 'recall_at_fpr1', 'policy')}
        seeds_metrics[f'seed_{s}']['champion'] = rs['champion']
        seeds_metrics[f'seed_{s}']['thresholds'] = thresholds(rs['cfg'])
        log(f"[seed {s}] champion={rs['champion']} PR-AUC={ms['pr_auc']} cost={ms['policy']['expected_cost_per_case']}")

    #--- агрегированные mean/std по seeds ---
    agg = {}
    keys = ['pr_auc', 'roc_auc', 'brier', 'log_loss', 'ece', 'recall_at_fpr1']
    seed_vals = [v for k, v in seeds_metrics.items() if k.startswith('seed_')]
    for k in keys:
        vals = [float(v[k]) for v in seed_vals if v.get(k) is not None]
        if vals:
            agg[k] = {'mean': round(float(np.mean(vals)), 4), 'std': round(float(np.std(vals)), 4),
                      'values': [round(x, 4) for x in vals]}
    costs = [float(v['policy']['expected_cost_per_case']) for v in seed_vals]
    agg['expected_cost_per_case'] = {'mean': round(float(np.mean(costs)), 3),
                                     'std': round(float(np.std(costs)), 3),
                                     'values': [round(x, 3) for x in costs]}
    seeds_metrics['aggregate'] = agg

    runtime = time.time() - _T0
    manifest, metadata = save_artifacts(args.out, res, df, seeds_metrics, ablation, gsha, dver, runtime)
    log(f"Артефакты сохранены в {args.out}; champion={res['champion']}; runtime={runtime:.1f}s")
    log('seeds aggregate: ' + json.dumps(agg, ensure_ascii=False))


if __name__ == '__main__':
    main()
