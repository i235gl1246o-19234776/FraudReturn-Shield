#Обучение v6: графовые признаки + сравнение архитектур (CatBoost, MLP-нейросеть,
#логистическая регрессия, ансамбль) + калибровка + единая политика решений.
#
#Запуск:  python -m training.train_v6 --out models/v6
#
#Что отличается от v5:
#  - графовые сигналы (fraudcore.graph): компонента, соседи, фрод-соседи, 2-й шаг
#  - абляция: CatBoost без графа vs с графом — видно вклад графовых признаков
#  - три архитектуры сравниваются на одном out-of-time тесте
#  - калибровка isotonic на валидации, решение — fraudcore.policy (cost-порог)
#  - сохраняется ансамбль с весами, выбранными на валидации

import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import psycopg2
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraudcore.features import (
    build_features, NUMERIC_FEATURES, GRAPH_FEATURES, ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES,
)
from fraudcore.graph import build_point_in_time_graph
from fraudcore.policy import cost_threshold, decide, rule_veto
from fraudcore.vocab import FRAUD_LABELS
from test.feature_encoder import OneHotFeatureEncoder
from training.train_v5 import load_events, PointInTimeAggregator, FP_COST, FN_COST

TRAIN_FRACTION, VAL_FRACTION = 0.70, 0.85
_T0 = time.time()


def log(msg):
    print(f'[{time.time() - _T0:6.1f}s] {msg}', flush=True)


def build_dataset_v6(ev: dict) -> pd.DataFrame:
    """Признаки (fraudcore) + point-in-time агрегаты + point-in-time граф."""
    agg = PointInTimeAggregator(ev)
    orders = ev['orders'].set_index('order_id')
    clients = ev['clients'].set_index('client_id')
    labeled = ev['returns'][ev['returns']['label'] != 'unknown'].copy()

    clients_ev = [(int(c['client_id']), c['phone_hash'], c['created_at'])
                  for _, c in ev['clients'].iterrows()]
    sessions_ev = [(int(s['client_id']), s['device_id'], s['ip_address'], s['login_timestamp'])
                   for _, s in ev['sessions'].iterrows()]
    confirmed = [(int(r['client_id']), r['labeled_at'])
                 for _, r in ev['returns'][(ev['returns']['label'] == 'confirmed_fraud')
                                            & (ev['returns']['labeled_at'].notna())].iterrows()]
    to_score = [(int(r['return_id']), int(r['client_id']), r['created_at'])
                for _, r in labeled.iterrows()]
    graph_feats = build_point_in_time_graph(clients_ev, sessions_ev, confirmed, to_score)

    rows, labels, times, return_ids, client_ids = [], [], [], [], []
    for _, r in labeled.iterrows():
        o = orders.loc[r['order_id']]
        c = clients.loc[r['client_id']]
        t = r['created_at']
        a = agg.aggregates(int(r['client_id']), t, c['phone_hash'])
        a.update(graph_feats.get(int(r['return_id']), {}))
        raw = {**o.to_dict(), **r.to_dict()}
        raw['account_age_days'] = max(0, (t - c['created_at']).days)
        raw['client_lat'], raw['client_lng'] = c['client_lat'], c['client_lng']
        raw['total_orders'] = a['orders_before']
        raw['total_returns'] = a['returns_before']
        if a['avg_order_amount_pit'] is not None:
            raw['avg_order_amount'] = a['avg_order_amount_pit']
        raw['days_since_last_return'] = a['days_since_last_return']
        f = build_features(raw, a)
        rows.append({k: f[k] for k in ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES})
        labels.append(int(r['label'] in FRAUD_LABELS))
        times.append(t)
        return_ids.append(int(r['return_id']))
        client_ids.append(int(r['client_id']))
    df = pd.DataFrame(rows)
    df['is_fraud'] = labels
    df['created_at'] = times
    df['return_id'] = return_ids
    df['client_id'] = client_ids
    return df.sort_values('created_at').reset_index(drop=True)


def _pr_auc(y, p):
    return float(average_precision_score(y, p)) if len(set(y)) > 1 else 0.0


def _recall_at_fpr(y, p, max_fpr=0.01):
    neg = p[y == 0]
    if not len(neg) or not (y == 1).any():
        return 0.0
    thr = np.quantile(neg, 1 - max_fpr)
    return float((p[y == 1] >= thr).mean())


def _policy_metrics(y, proba, thr_policy):
    """Метрики решения по единой политике: BLOCK если p >= cost-порог, иначе APPROVE/REVIEW."""
    decisions = np.array([decide(float(p)) for p in proba])
    blocked = decisions == 'BLOCK'
    tp = int((blocked & (y == 1)).sum())
    fp = int((blocked & (y == 0)).sum())
    fn = int((~blocked & (y == 1)).sum())
    review = int((decisions == 'REVIEW').sum())
    return {
        'threshold': float(thr_policy),
        'precision': float(tp / max(1, tp + fp)),
        'recall': float(tp / max(1, tp + fn)),
        'fpr': float(fp / max(1, fp + int((~blocked & (y == 0)).sum()))),
        'tp': tp, 'fp': fp, 'fn': fn, 'review': review,
        'expected_cost': int(fp * FP_COST + fn * FN_COST + review * 150),
    }


def _summary(y, proba_raw, calibrator, y_cal, proba_cal, thr_policy):
    cal_te = calibrator.predict(proba_raw).clip(0, 1)
    return {
        'pr_auc': _pr_auc(y, cal_te),
        'roc_auc': float(roc_auc_score(y, cal_te)),
        'brier': float(brier_score_loss(y, cal_te)),
        'recall_at_fpr1': _recall_at_fpr(y, cal_te),
        'policy': _policy_metrics(y, cal_te, thr_policy),
        'pr_auc_val': _pr_auc(y_cal, proba_cal),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/v6')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = {
        'host': os.getenv('DB_HOST', 'localhost'), 'port': int(os.getenv('DB_PORT', '5432')),
        'database': os.getenv('DB_NAME', 'fraudreturn'), 'user': os.getenv('DB_USER', 'postgres'),
        'password': os.getenv('DB_PASSWORD', 'postgres'),
    }
    conn = psycopg2.connect(**params)
    ev = load_events(conn)
    conn.close()

    df = build_dataset_v6(ev)
    log(f"Датасет v6: {len(df)} размеченных возвратов, фрод {df['is_fraud'].mean():.2%}")
    n = len(df)
    tr, va = int(n * TRAIN_FRACTION), int(n * VAL_FRACTION)
    df_tr, df_va, df_te = df.iloc[:tr], df.iloc[tr:va], df.iloc[va:]
    assert df_tr['created_at'].max() < df_va['created_at'].min()

    encoder = OneHotFeatureEncoder()
    all_cols = ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_tr = encoder.fit_transform(df_tr[all_cols], CATEGORICAL_FEATURES)
    X_va = encoder.transform(df_va[all_cols])
    X_te = encoder.transform(df_te[all_cols])
    feature_cols = list(X_tr.columns)
    X_tr, X_va, X_te = X_tr[feature_cols], X_va[feature_cols], X_te[feature_cols]
    y_tr, y_va, y_te = df_tr['is_fraud'].values, df_va['is_fraud'].values, df_te['is_fraud'].values
    print(f"Сплит: train {len(df_tr)} (фрод {y_tr.mean():.1%}) | val {len(df_va)} ({y_va.mean():.1%}) "
          f"| test {len(df_te)} ({y_te.mean():.1%})")
    print(f"Признаков: {len(feature_cols)} (из них графовых {len(GRAPH_FEATURES)}), "
          f"деревьев-кандидатов: CatBoost base/graph, MLP, LogReg, Ensemble")

    thr_policy = cost_threshold()
    spw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    results, cal_va_probs = {}, {}

    def fit_catboost(cols, name):
        t = time.time()
        m = CatBoostClassifier(
            iterations=1500, learning_rate=0.05, depth=6, loss_function='Logloss',
            eval_metric='PRAUC', scale_pos_weight=spw, early_stopping_rounds=100,
            random_seed=args.seed, verbose=False, thread_count=4,
        )
        m.fit(Pool(X_tr[cols], y_tr), eval_set=Pool(X_va[cols], y_va))
        log(f"CatBoost {name} обучен за {time.time() - t:.1f}s, деревьев: {m.tree_count_}")
        cal = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(
            m.predict_proba(X_va[cols])[:, 1], y_va)
        return m, cal

    def _val_metrics(y, p_cal):
        return {'pr_auc': _pr_auc(y, p_cal), 'policy': _policy_metrics(y, p_cal, thr_policy)}

    val_results = {}

    #--- 1. Абляция: CatBoost без графовых признаков
    base_cols = [c for c in feature_cols if c not in GRAPH_FEATURES]
    cb_base, cal_base = fit_catboost(base_cols, 'catboost_base')
    p_va = cb_base.predict_proba(X_va[base_cols])[:, 1]
    p_te = cb_base.predict_proba(X_te[base_cols])[:, 1]
    base_val_cal = cal_base.predict(p_va).clip(0, 1)
    results['catboost_base (без графа)'] = _summary(y_te, p_te, cal_base, y_va, base_val_cal, thr_policy)
    val_results['catboost_base'] = _val_metrics(y_va, base_val_cal)

    #--- 2. CatBoost + граф
    cb, cal_cb = fit_catboost(feature_cols, 'catboost_graph')
    p_va = cb.predict_proba(X_va)[:, 1]
    p_te = cb.predict_proba(X_te)[:, 1]
    results['catboost_graph'] = _summary(y_te, p_te, cal_cb, y_va, cal_cb.predict(p_va).clip(0, 1), thr_policy)
    cal_va_probs['catboost'] = cal_cb.predict(p_va).clip(0, 1)
    val_results['catboost_graph'] = _val_metrics(y_va, cal_va_probs['catboost'])

    #--- 3. Логистическая регрессия (линейный baseline)
    t = time.time()
    lr = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0)),
    ]).fit(X_tr, y_tr)
    p_va_lr = lr.predict_proba(X_va)[:, 1]
    cal_lr = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(p_va_lr, y_va)
    results['logreg'] = _summary(y_te, lr.predict_proba(X_te)[:, 1], cal_lr, y_va, cal_lr.predict(p_va_lr).clip(0, 1), thr_policy)
    cal_va_probs['logreg'] = cal_lr.predict(p_va_lr).clip(0, 1)
    val_results['logreg'] = _val_metrics(y_va, cal_va_probs['logreg'])
    log(f"LogReg обучен за {time.time() - t:.1f}s")

    #--- 4. Нейросеть MLP (2 слоя): с оверсэмплингом позитивов и scaled features
    t = time.time()
    rng = np.random.default_rng(args.seed)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    extra = rng.choice(pos_idx, size=max(0, len(neg_idx) - len(pos_idx)), replace=True) if len(pos_idx) < len(neg_idx) else np.array([], dtype=int)
    aug_idx = np.concatenate([np.arange(len(y_tr)), extra])
    #перемешиваем, чтобы early stopping не зависел от порядка
    rng.shuffle(aug_idx)
    mlp = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', alpha=1e-3,
                              learning_rate_init=1e-3, max_iter=500, early_stopping=True,
                              n_iter_no_change=25, validation_fraction=0.15, random_state=args.seed)),
    ]).fit(X_tr.iloc[aug_idx], y_tr[aug_idx])
    p_va_mlp = mlp.predict_proba(X_va)[:, 1]
    cal_mlp = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(p_va_mlp, y_va)
    results['mlp'] = _summary(y_te, mlp.predict_proba(X_te)[:, 1], cal_mlp, y_va, cal_mlp.predict(p_va_mlp).clip(0, 1), thr_policy)
    cal_va_probs['mlp'] = cal_mlp.predict(p_va_mlp).clip(0, 1)
    val_results['mlp'] = _val_metrics(y_va, cal_va_probs['mlp'])
    log(f"MLP обучена за {time.time() - t:.1f}s")

    #--- 5. Ансамбль: веса выбираем на ВАЛИДАЦИИ по ожидаемым потерям (cost),
    #      а не по PR-AUC — решение cost-sensitive, поэтому и подбор весов такой же
    best_w, best_key = None, (float('inf'), -1.0)
    grid = [0.1 * i for i in range(11)]
    for w_cb in grid:
        for w_mlp in grid:
            w_lr = round(1.0 - w_cb - w_mlp, 4)
            if w_lr < -1e-9 or w_lr > 1:
                continue
            blend = w_cb * cal_va_probs['catboost'] + w_mlp * cal_va_probs['mlp'] + w_lr * cal_va_probs['logreg']
            m = _policy_metrics(y_va, blend, thr_policy)
            key = (m['expected_cost'], -_pr_auc(y_va, blend))
            if key < best_key:
                best_key, best_w = key, {'catboost': w_cb, 'mlp': w_mlp, 'logreg': max(0.0, w_lr)}
    total_w = sum(best_w.values())
    best_w = {k: round(v / total_w, 4) for k, v in best_w.items()}
    best_val = _pr_auc(y_va, (best_w['catboost'] * cal_va_probs['catboost']
                              + best_w['mlp'] * cal_va_probs['mlp']
                              + best_w['logreg'] * cal_va_probs['logreg']))
    cal_models = {'catboost': cal_cb, 'mlp': cal_mlp, 'logreg': cal_lr}
    p_va_ens = (best_w['catboost'] * cal_va_probs['catboost'] + best_w['mlp'] * cal_va_probs['mlp']
                + best_w['logreg'] * cal_va_probs['logreg'])
    p_te_ens = (
        best_w['catboost'] * cal_cb.predict(p_te).clip(0, 1)
        + best_w['mlp'] * cal_mlp.predict(mlp.predict_proba(X_te)[:, 1]).clip(0, 1)
        + best_w['logreg'] * cal_lr.predict(lr.predict_proba(X_te)[:, 1]).clip(0, 1)
    )
    #ансамбль уже смесь калиброванных вероятностей -> калибруем ещё раз для надёжности
    cal_ens = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(p_va_ens, y_va)
    ens_val_cal = cal_ens.predict(p_va_ens).clip(0, 1)
    results['ensemble (cb+mlp+lr)'] = _summary(y_te, p_te_ens, cal_ens, y_va, ens_val_cal, thr_policy)
    val_results['ensemble'] = _val_metrics(y_va, ens_val_cal)

    #чемпион выбираем на ВАЛИДАЦИИ: минимум ожидаемых потерь, тай-брейк — PR-AUC
    champion = min(val_results, key=lambda k: (val_results[k]['policy']['expected_cost'],
                                               -val_results[k]['pr_auc']))
    print('\n=== СРАВНЕНИЕ АРХИТЕКТУР (out-of-time test) ===')
    print(f"{'model':<28} {'PR-AUC':>7} {'ROC':>6} {'Brier':>6} {'R@FPR1%':>8} {'Prec':>6} {'Rec':>6} {'Cost':>6}")
    for name, r in results.items():
        pol = r['policy']
        print(f"{name:<28} {r['pr_auc']:>7.4f} {r['roc_auc']:>6.4f} {r['brier']:>6.4f} "
              f"{r['recall_at_fpr1']:>8.3f} {pol['precision']:>6.3f} {pol['recall']:>6.3f} {pol['expected_cost']:>6d}")
    print('\nВыбор на валидации (cost -> PR-AUC):')
    for name, vm in val_results.items():
        print(f"   {name:<18} cost={vm['policy']['expected_cost']:>6d} pr_auc={vm['pr_auc']:.4f}")
    print(f"\nВеса ансамбля (подобраны по val cost): {best_w} (val PR-AUC={best_val:.4f})")
    print(f"Чемпион по валидации: {champion}")
    print(f"Порог политики (cost): {thr_policy:.4f} | REVIEW-полоса: [{thr_policy*0.5:.4f}, {thr_policy:.4f})")

    #какие признаки важнее всего (CatBoost gain + SHAP-топ по графовым)
    imp = cb.get_feature_importance()
    imp_sorted = sorted(zip(feature_cols, imp), key=lambda x: -x[1])
    top_feats = [(n_, round(float(v), 2)) for n_, v in imp_sorted[:15]]
    print('Топ-15 признаков (CatBoost importance):')
    for n_, v in top_feats:
        print(f'   {n_:<36} {v:>6.2f}')

    #--- аномалия
    scaler = StandardScaler().fit(X_tr[ALL_NUMERIC_FEATURES][y_tr == 0])
    iforest = IsolationForest(contamination=0.05, random_state=args.seed, n_jobs=-1)
    iforest.fit(scaler.transform(X_tr[ALL_NUMERIC_FEATURES][y_tr == 0]))
    scores = iforest.score_samples(scaler.transform(X_tr[ALL_NUMERIC_FEATURES][y_tr == 0]))
    anomaly_threshold = float(np.percentile(scores, 5))

    #--- сохраняем артефакты
    encoder.save(os.path.join(args.out, 'ohe_encoder_v6.pkl'))
    cb.save_model(os.path.join(args.out, 'catboost_v6.cbm'))
    cb.save_model(os.path.join(args.out, 'fraud_model_v6.onnx'), format='onnx')
    joblib.dump(mlp, os.path.join(args.out, 'mlp_v6.pkl'))
    joblib.dump(lr, os.path.join(args.out, 'logreg_v6.pkl'))
    joblib.dump(cal_models, os.path.join(args.out, 'calibrators_v6.pkl'))
    joblib.dump(cal_ens, os.path.join(args.out, 'calibrator_ensemble_v6.pkl'))
    joblib.dump(scaler, os.path.join(args.out, 'scaler_v6.pkl'))
    joblib.dump(iforest, os.path.join(args.out, 'anomaly_model_v6.pkl'))

    metadata = {
        'model_version': 'v6-graph-ensemble',
        'champion': champion,
        'ensemble_weights': best_w,
        'ensemble_members': ['catboost', 'mlp', 'logreg'],
        'models': {
            'catboost': {'file': 'catboost_v6.cbm'},
            'mlp': {'file': 'mlp_v6.pkl'},
            'logreg': {'file': 'logreg_v6.pkl'},
        },
        'calibrators': {'catboost': 'calibrators_v6.pkl', 'mlp': 'calibrators_v6.pkl',
                        'logreg': 'calibrators_v6.pkl', 'ensemble': 'calibrator_ensemble_v6.pkl'},
        'feature_columns': feature_cols,
        'numeric_columns': ALL_NUMERIC_FEATURES,
        'base_numeric_columns': NUMERIC_FEATURES,
        'graph_features': GRAPH_FEATURES,
        'categorical_features': CATEGORICAL_FEATURES,
        'optimal_threshold': float(thr_policy),
        'review_band_ratio': 0.5,
        'anomaly_threshold': anomaly_threshold,
        'fp_cost': FP_COST, 'fn_cost': FN_COST,
        'model_comparison': results,
        'top_features_importance': top_feats,
        'training_samples': len(df_tr), 'validation_samples': len(df_va), 'test_samples': len(df_te),
        'fraud_rate_train': float(y_tr.mean()), 'fraud_rate_val': float(y_va.mean()),
        'fraud_rate_test': float(y_te.mean()),
        'calibration': 'isotonic',
    }
    with open(os.path.join(args.out, 'metadata_v6.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    #отчёт для docs
    report = {'results': results, 'ensemble_weights': best_w, 'top_features': top_feats,
              'splits': {'train': len(df_tr), 'val': len(df_va), 'test': len(df_te)},
              'policy_threshold': float(thr_policy), 'champion': metadata['champion']}
    os.makedirs('docs/reports', exist_ok=True)
    with open('docs/reports/model_comparison_v6.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nАртефакты сохранены в {args.out}; чемпион: {metadata['champion']}")


if __name__ == '__main__':
    main()
