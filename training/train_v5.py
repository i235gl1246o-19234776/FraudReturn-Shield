#Обучение v5: признаки считает ОБЩИЙ fraudcore (как и инференс), метки из БД,
#временной сплит, честные метрики (PR-AUC, Recall@FPR, cost-порог).
#
#Запуск:  python -m training.train_v5 --out models/v5
#Требует: заполненную БД (datagen.generator) и установленные requirements.
#
#Point-in-time правила:
#  - все агрегаты считаются СТРОГО до момента возврата (created_at)
#  - account_age/avg_order пересчитываются на момент возврата, не берутся из профиля
#  - device/ip fraud-история использует только метки, подтверждённые ДО момента возврата
#    (labeled_at < t_return) — корректная работа с отложенными метками

import argparse
import bisect
import json
import os
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import psycopg2
from catboost import CatBoostClassifier, Pool
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, brier_score_loss
from sklearn.preprocessing import StandardScaler

from fraudcore.features import build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from fraudcore.vocab import FRAUD_LABELS
from test.feature_encoder import OneHotFeatureEncoder

FP_COST = 75
FN_COST = 350


def load_events(conn) -> dict:
    tables = {}
    for name, query in {
        'clients': 'SELECT * FROM clients',
        'orders': 'SELECT * FROM orders',
        'returns': 'SELECT * FROM returns',
        'sessions': 'SELECT * FROM client_sessions',
        'tickets': 'SELECT * FROM support_tickets',
        'reviews': 'SELECT * FROM product_reviews',
        'chargebacks': 'SELECT * FROM chargebacks',
    }.items():
        tables[name] = pd.read_sql_query(query, conn)
    return tables


class PointInTimeAggregator:
    """Считает агрегаты событий строго до момента возврата."""

    def __init__(self, ev: dict):
        #детерминированный тай-брейк по id: при равных timestamp train и SQL-инференс
        #выбирают одну и ту же «последнюю» сессию/событие
        self.orders_by_client = self._group_sorted(ev['orders'], 'client_id', 'order_timestamp', 'order_id')
        self.returns_by_client = self._group_sorted(ev['returns'], 'client_id', 'created_at', 'return_id')
        self.tickets_by_client = self._group_sorted(ev['tickets'], 'client_id', 'created_at', 'ticket_id')
        self.reviews_by_client = self._group_sorted(ev['reviews'], 'client_id', 'created_at', 'review_id')
        self.cb_by_client = self._group_sorted(ev['chargebacks'], 'client_id', 'chargeback_date', 'chargeback_id')
        self.sessions_by_client = self._group_sorted(ev['sessions'], 'client_id', 'login_timestamp', 'session_id')
        self.sessions_by_ip = self._group_sorted(ev['sessions'], 'ip_address', 'login_timestamp', 'session_id')
        self.sessions_by_device = self._group_sorted(ev['sessions'], 'device_id', 'login_timestamp', 'session_id')
        #телефон: только клиенты, зарегистрированные ДО момента возврата (иначе утечка будущих аккаунтов)
        self.phone_created = {
            ph: sorted(g['created_at'].tolist())
            for ph, g in ev['clients'].groupby('phone_hash')
        } if not ev['clients'].empty else {}
        self.clients = ev['clients'].set_index('client_id')

        #события подтверждённого фрода на устройстве/IP: (device/ip, labeled_at)
        self.device_fraud_events = {}
        self.ip_fraud_events = {}
        conf = ev['returns'][ev['returns']['label'] == 'confirmed_fraud']
        for _, r in conf.iterrows():
            if pd.isna(r['labeled_at']):
                continue
            sess = self._last_session(r['client_id'], r['created_at'])
            if sess is None:
                continue
            self.device_fraud_events.setdefault(sess['device_id'], []).append(r['labeled_at'])
            self.ip_fraud_events.setdefault(sess['ip_address'], []).append(r['labeled_at'])
        for d in self.device_fraud_events.values():
            d.sort()
        for d in self.ip_fraud_events.values():
            d.sort()

    @staticmethod
    def _group_sorted(df, key, timecol, tiebreak=None):
        out = {}
        if df.empty:
            return out
        sort_cols = [timecol] + ([tiebreak] if tiebreak and tiebreak in df.columns else [])
        for k, g in df.groupby(key):
            g = g.sort_values(sort_cols, kind='mergesort')
            out[k] = (g[timecol].tolist(), g.to_dict('records'))
        return out

    def _rows_before(self, grouped, key, t, window_days=None):
        if key not in grouped:
            return []
        times, rows = grouped[key]
        hi = bisect.bisect_left(times, t)
        lo = 0 if window_days is None else bisect.bisect_left(times, t - timedelta(days=window_days))
        return rows[lo:hi]

    def _last_session(self, client_id, t):
        rows = self._rows_before(self.sessions_by_client, client_id, t)
        return rows[-1] if rows else None

    def aggregates(self, client_id, t_return, phone_hash) -> dict:
        orders_before = self._rows_before(self.orders_by_client, client_id, t_return)
        returns_before = self._rows_before(self.returns_by_client, client_id, t_return)
        returns_7d = self._rows_before(self.returns_by_client, client_id, t_return, 7)
        returns_30d = self._rows_before(self.returns_by_client, client_id, t_return, 30)
        orders_30d = self._rows_before(self.orders_by_client, client_id, t_return, 30)
        tickets = self._rows_before(self.tickets_by_client, client_id, t_return, 30)
        reviews = self._rows_before(self.reviews_by_client, client_id, t_return, 30)
        cbs = self._rows_before(self.cb_by_client, client_id, t_return, 90)

        sess = self._last_session(client_id, t_return)
        ip = sess['ip_address'] if sess else None
        device = sess['device_id'] if sess else None

        accounts_per_ip = len({r['client_id'] for r in self._rows_before(self.sessions_by_ip, ip, t_return)}) if ip else 1
        accounts_per_device = len({r['client_id'] for r in self._rows_before(self.sessions_by_device, device, t_return)}) if device else 1
        ip_sessions_24h = len(self._rows_before(self.sessions_by_ip, ip, t_return, 1)) if ip else 0
        ip_sessions_7d = len(self._rows_before(self.sessions_by_ip, ip, t_return, 7)) if ip else 0

        device_age, ip_age = 365.0, 365.0
        emulator = 0
        if sess:
            first_seen = sess.get('device_first_seen_at')
            if first_seen is not None and not pd.isna(first_seen):
                device_age = max(0.0, (t_return - first_seen).total_seconds() / 86400)
            emulator = int(bool(sess.get('is_emulator')))
        if ip and ip in self.sessions_by_ip:
            ip_age = max(0.0, (t_return - self.sessions_by_ip[ip][0][0]).total_seconds() / 86400)

        def fraud_count(events, key):
            if not key or key not in events:
                return 0
            times = events[key]
            hi = bisect.bisect_left(times, t_return)
            lo = bisect.bisect_left(times, t_return - timedelta(days=90))
            return hi - lo

        last_return_days = 999
        if returns_before:
            last_return_days = max(0, (t_return - returns_before[-1]['created_at']).days)

        avg_amount = float(np.mean([o['order_amount'] for o in orders_before])) if orders_before else None

        return {
            'orders_before': len(orders_before),
            'returns_before': len(returns_before),
            'returns_7d': len(returns_7d),
            'returns_30d': len(returns_30d),
            'orders_30d': len(orders_30d),
            'chargebacks_90d': len(cbs),
            'tickets_30d': len(tickets),
            'threat_tickets_30d': sum(1 for x in tickets if x.get('threat_language_detected')),
            'legal_tickets_30d': sum(1 for x in tickets if x.get('legal_claim_threat')),
            'reviews_30d': len(reviews),
            'negative_reviews_30d': sum(1 for x in reviews if x.get('is_negative')),
            'accounts_per_ip': max(1, accounts_per_ip),
            'accounts_per_device': max(1, accounts_per_device),
            'accounts_per_phone': max(1, bisect.bisect_left(self.phone_created.get(phone_hash, []), t_return))
                                   if phone_hash else 1,
            'ip_sessions_24h': ip_sessions_24h,
            'ip_sessions_7d': ip_sessions_7d,
            'device_is_emulator': emulator,
            'device_age_days': device_age,
            'ip_age_days': ip_age,
            'device_fraud_90d': fraud_count(self.device_fraud_events, device),
            'ip_fraud_90d': fraud_count(self.ip_fraud_events, ip),
            'days_since_last_return': last_return_days,
            'avg_order_amount_pit': avg_amount,
            'account_age_days_pit': None,  # заполняется ниже по clients.created_at
        }


def build_dataset(ev: dict) -> pd.DataFrame:
    agg = PointInTimeAggregator(ev)
    orders = ev['orders'].set_index('order_id')
    clients = ev['clients'].set_index('client_id')
    rows, labels, patterns, times = [], [], [], []
    for _, r in ev['returns'].iterrows():
        if r['label'] == 'unknown':
            continue  # не размеченные не участвуют в обучении/оценке
        o = orders.loc[r['order_id']]
        c = clients.loc[r['client_id']]
        t = r['created_at']
        a = agg.aggregates(r['client_id'], t, c['phone_hash'])
        raw = {**o.to_dict(), **r.to_dict()}
        raw['account_age_days'] = max(0, (t - c['created_at']).days)
        raw['client_lat'], raw['client_lng'] = c['client_lat'], c['client_lng']
        raw['total_orders'] = a['orders_before']
        raw['total_returns'] = a['returns_before']
        if a['avg_order_amount_pit'] is not None:
            raw['avg_order_amount'] = a['avg_order_amount_pit']
        raw['days_since_last_return'] = a['days_since_last_return']
        f = build_features(raw, a)
        rows.append({k: f[k] for k in NUMERIC_FEATURES + CATEGORICAL_FEATURES})
        labels.append(int(r['label'] in FRAUD_LABELS))
        patterns.append(r['label'])
        times.append(t)
    df = pd.DataFrame(rows)
    df['is_fraud'] = labels
    df['label'] = patterns
    df['created_at'] = times
    return df.sort_values('created_at').reset_index(drop=True)


def evaluate(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr = fp / max(1, fp + tn)
    return {
        'threshold': float(threshold),
        'precision': float(tp / max(1, tp + fp)),
        'recall': float(tp / max(1, tp + fn)),
        'fpr': float(fpr),
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
        'expected_cost': int(fp * FP_COST + fn * FN_COST),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='models/v5')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': int(os.getenv('DB_PORT', '5432')),
        'database': os.getenv('DB_NAME', 'fraudreturn'),
        'user': os.getenv('DB_USER', 'postgres'),
        'password': os.getenv('DB_PASSWORD', 'postgres'),
    }
    conn = psycopg2.connect(**params)
    ev = load_events(conn)
    conn.close()
    print(f"События: { {k: len(v) for k, v in ev.items()} }")

    df = build_dataset(ev)
    print(f"Датасет: {len(df)} размеченных возвратов, фрод {df['is_fraud'].mean():.2%}")
    print(df['label'].value_counts().to_string())

    #временной сплит 70/15/15
    n = len(df)
    tr, va = int(n * 0.7), int(n * 0.85)
    df_tr, df_va, df_te = df.iloc[:tr], df.iloc[tr:va], df.iloc[va:]
    assert df_tr['created_at'].max() < df_va['created_at'].min()

    encoder = OneHotFeatureEncoder()
    X_tr = encoder.fit_transform(df_tr[NUMERIC_FEATURES + CATEGORICAL_FEATURES], CATEGORICAL_FEATURES)
    X_va = encoder.transform(df_va[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    X_te = encoder.transform(df_te[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    feature_cols = [c for c in X_tr.columns if c not in ('is_fraud', 'label', 'created_at')]
    X_tr, X_va, X_te = X_tr[feature_cols], X_va[feature_cols], X_te[feature_cols]
    y_tr, y_va, y_te = df_tr['is_fraud'].values, df_va['is_fraud'].values, df_te['is_fraud'].values

    spw = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
    model = CatBoostClassifier(
        iterations=1500, learning_rate=0.05, depth=6, loss_function='Logloss',
        eval_metric='PRAUC', scale_pos_weight=spw, early_stopping_rounds=100,
        random_seed=42, verbose=200,
    )
    model.fit(Pool(X_tr, y_tr), eval_set=Pool(X_va, y_va))

    proba_va_raw = model.predict_proba(X_va)[:, 1]
    proba_te_raw = model.predict_proba(X_te)[:, 1]

    #калибровка: isotonic на валидации (честно: test не участвует в обучении калибратора)
    calibrator = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    calibrator.fit(proba_va_raw, y_va)
    proba_va = calibrator.predict(proba_va_raw)
    proba_te = calibrator.predict(proba_te_raw)

    pr_auc_va = average_precision_score(y_va, proba_va)
    pr_auc_te = average_precision_score(y_te, proba_te)
    roc_te = roc_auc_score(y_te, proba_te)
    brier_raw = float(brier_score_loss(y_te, proba_te_raw))

    #cost-оптимальный порог на валидации
    thresholds = np.arange(0.05, 0.95, 0.01)
    costs = []
    for t in thresholds:
        pred = (proba_va >= t).astype(int)
        fp = int(((pred == 1) & (y_va == 0)).sum())
        fn = int(((pred == 0) & (y_va == 1)).sum())
        costs.append(fp * FP_COST + fn * FN_COST)
    best_t = float(thresholds[int(np.argmin(costs))])

    #recall при FPR=1%
    neg = proba_te[y_te == 0]
    t_fpr1 = float(np.quantile(neg, 0.99)) if len(neg) else 1.0
    recall_fpr1 = float((proba_te[y_te == 1] >= t_fpr1).mean()) if (y_te == 1).any() else 0.0

    metrics_va = evaluate(y_va, proba_va, best_t)
    metrics_te = evaluate(y_te, proba_te, best_t)
    brier = float(brier_score_loss(y_te, proba_te))

    #reliability diagram (10 бинов) по калиброванным вероятностям
    bins = np.linspace(0, 1, 11)
    reliability = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (proba_te >= lo) & (proba_te < hi)
        if mask.any():
            reliability.append({'bin': [float(lo), float(hi)], 'n': int(mask.sum()),
                                'mean_pred': float(proba_te[mask].mean()),
                                'observed_freq': float(y_te[mask].mean())})

    #по типам фрода
    per_pattern = {}
    for lab in df_te['label'].unique():
        mask = (df_te['label'] == lab).values
        if lab in FRAUD_LABELS and mask.any():
            per_pattern[lab] = float((proba_te[mask] >= best_t).mean())

    #аномалия: IsolationForest на легитимных train
    numeric_cols = NUMERIC_FEATURES
    scaler = StandardScaler().fit(X_tr[numeric_cols][y_tr == 0])
    iforest = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    iforest.fit(scaler.transform(X_tr[numeric_cols][y_tr == 0]))
    scores = iforest.score_samples(scaler.transform(X_tr[numeric_cols][y_tr == 0]))
    anomaly_threshold = float(np.percentile(scores, 5))

    #артефакты
    model.save_model(os.path.join(args.out, 'fraud_model_v5.cbm'))
    model.save_model(os.path.join(args.out, 'fraud_model_v5.onnx'), format='onnx')
    encoder.save(os.path.join(args.out, 'ohe_encoder_v5.pkl'))
    joblib.dump(calibrator, os.path.join(args.out, 'calibrator_v5.pkl'))
    joblib.dump(scaler, os.path.join(args.out, 'scaler_v5.pkl'))
    joblib.dump(iforest, os.path.join(args.out, 'anomaly_model_v5.pkl'))
    metadata = {
        'model_version': 'v5-fraudcore',
        'feature_columns': feature_cols,
        'numeric_columns': numeric_cols,
        'categorical_features': CATEGORICAL_FEATURES,
        'optimal_threshold': best_t,
        'anomaly_threshold': anomaly_threshold,
        'fp_cost': FP_COST, 'fn_cost': FN_COST,
        'pr_auc_val': float(pr_auc_va), 'pr_auc_test': float(pr_auc_te),
        'roc_auc_test': float(roc_te), 'brier_test': brier, 'brier_test_raw': brier_raw,
        'calibration': 'isotonic', 'reliability_test': reliability,
        'recall_at_fpr1_test': recall_fpr1,
        'training_samples': len(df_tr), 'validation_samples': len(df_va), 'test_samples': len(df_te),
        'fraud_rate_train': float(y_tr.mean()), 'fraud_rate_test': float(y_te.mean()),
        'scale_pos_weight': spw,
        'metrics_val': metrics_va, 'metrics_test': metrics_te,
        'recall_by_pattern_test': per_pattern,
        'encoder_type': 'one_hot',
        'label_taxonomy': sorted(FRAUD_LABELS | {'legit', 'unknown'}),
    }
    with open(os.path.join(args.out, 'metadata_v5.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print('\n=== РЕЗУЛЬТАТЫ (test, out-of-time, калиброванные вероятности) ===')
    print(f"PR-AUC: {pr_auc_te:.4f} | ROC-AUC: {roc_te:.4f} | Brier: {brier:.4f} (raw: {brier_raw:.4f})")
    print(f"Recall@FPR=1%: {recall_fpr1:.3f}")
    print(f"Cost-порог: {best_t:.2f} -> {metrics_te}")
    print(f"Recall по паттернам: {per_pattern}")
    print(f"Артефакты сохранены в {args.out}")


if __name__ == '__main__':
    main()
