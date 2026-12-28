#Инференс-пайплайн v5: признаки считает ОБЩИЙ fraudcore (train=serve),
#агрегаты событий из БД строго до момента возврата (point-in-time).
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List
import joblib
import warnings
import json
import psycopg2
import os
from contextlib import contextmanager

from fraudcore.features import (
    build_features, NUMERIC_FEATURES, GRAPH_FEATURES, ALL_NUMERIC_FEATURES, CATEGORICAL_FEATURES,
)
from fraudcore.graph import build_snapshot_graph, GRAPH_DEFAULTS
from fraudcore.policy import decide, rule_veto, risk_level, cost_threshold

try:
    from test.feature_encoder import OneHotFeatureEncoder
except ImportError:
    print("feature_encoder.py not found. Ensure it's in sys.path.")
    warnings.filterwarnings('ignore')

warnings.filterwarnings('ignore', message='.*pandas only supports SQLAlchemy connectable.*', category=UserWarning)

#параметры подключения к postgresql из переменных окружения (единый конфиг для Go/Python/seed)
conn_params = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': int(os.getenv('DB_PORT', '5432')),
    'database': os.getenv('DB_NAME', 'fraudreturn'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'postgres')
}

MODEL_DIR = os.getenv('MODEL_DIR', 'models/v6')
METADATA_PATH = os.path.join(MODEL_DIR, "metadata_v6.json")
ANOMALY_SCALER_PATH = os.path.join(MODEL_DIR, "scaler_v6.pkl")
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model_v6.pkl")
OHE_ENCODER_PATH = os.path.join(MODEL_DIR, "ohe_encoder_v6.pkl")
CBM_PATH = os.path.join(MODEL_DIR, "catboost_v6.cbm")


@contextmanager
def get_db_connection():
    conn = psycopg2.connect(**conn_params)
    conn.set_client_encoding('UTF8')
    try:
        yield conn
    finally:
        conn.close()


def get_transaction_features(return_id: int) -> pd.DataFrame:
    query = """
    SELECT
        c.client_id, c.phone_hash, c.created_at as client_created_at,
        c.client_lat, c.client_lng,
        o.order_id, o.order_amount, o.items_count, o.discount_amount,
        o.payment_method, o.order_timestamp, o.product_category,
        o.shipping_region, o.delivery_lat, o.delivery_lng,
        o.card_country_mismatch, o.delivery_address_type, o.is_address_match,
        r.return_id, r.created_at as return_created_at, r.days_since_purchase,
        r.return_channel, r.has_receipt, r.tags_removed, r.missing_components,
        r.claimed_reason
    FROM returns r
    JOIN orders o ON r.order_id = o.order_id
    JOIN clients c ON r.client_id = c.client_id
    WHERE r.return_id = %s
    """
    with get_db_connection() as conn:
        df = pd.read_sql_query(query, conn, params=(return_id,))
    if df.empty:
        raise ValueError(f"Return ID {return_id} not found")
    return df


def get_graph_features(client_id: int, as_of: datetime) -> Dict:
    """Граф мошенничества на момент as_of (та же логика, что в обучении: fraudcore.graph)."""
    try:
        with get_db_connection() as conn:
            cur = conn.cursor()
            cur.execute("SELECT client_id, phone_hash FROM clients WHERE created_at < %s", (as_of,))
            clients = cur.fetchall()
            cur.execute(
                "SELECT client_id, device_id, ip_address FROM client_sessions "
                "WHERE login_timestamp < %s", (as_of,))
            sessions = cur.fetchall()
            cur.execute(
                "SELECT DISTINCT client_id FROM returns "
                "WHERE label = 'confirmed_fraud' AND labeled_at < %s", (as_of,))
            confirmed = [r[0] for r in cur.fetchall()]
            cur.close()
        g = build_snapshot_graph(clients, sessions, confirmed)
        return g.features_for(client_id)
    except Exception as e:
        print(f"[WARN] graph features unavailable: {e}")
        return dict(GRAPH_DEFAULTS)


def get_point_in_time_aggregates(client_id: int, as_of: datetime, phone_hash: str = None) -> Dict:
    """Агрегаты событий СТРОГО до as_of — те же определения, что в training.train_v5."""
    with get_db_connection() as conn:
        cur = conn.cursor()

        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE order_timestamp < %s) as orders_before,
                COUNT(*) FILTER (WHERE order_timestamp < %s AND order_timestamp >= %s - INTERVAL '30 days') as orders_30d,
                AVG(order_amount) FILTER (WHERE order_timestamp < %s) as avg_amount
            FROM orders WHERE client_id = %s
        """, (as_of, as_of, as_of, as_of, client_id))
        orders_before, orders_30d, avg_amount = cur.fetchone()

        cur.execute("""
            SELECT
                COUNT(*) FILTER (WHERE created_at < %s) as returns_before,
                COUNT(*) FILTER (WHERE created_at < %s AND created_at >= %s - INTERVAL '7 days') as returns_7d,
                COUNT(*) FILTER (WHERE created_at < %s AND created_at >= %s - INTERVAL '30 days') as returns_30d,
                MAX(created_at) FILTER (WHERE created_at < %s) as last_return
            FROM returns WHERE client_id = %s
        """, (as_of, as_of, as_of, as_of, as_of, as_of, client_id))
        returns_before, returns_7d, returns_30d, last_return = cur.fetchone()

        cur.execute("""
            SELECT COUNT(*) FROM chargebacks
            WHERE client_id = %s AND chargeback_date < %s AND chargeback_date >= %s - INTERVAL '90 days'
        """, (client_id, as_of, as_of))
        chargebacks_90d = cur.fetchone()[0]

        cur.execute("""
            SELECT COUNT(*),
                   COUNT(*) FILTER (WHERE threat_language_detected),
                   COUNT(*) FILTER (WHERE legal_claim_threat)
            FROM support_tickets
            WHERE client_id = %s AND created_at < %s AND created_at >= %s - INTERVAL '30 days'
        """, (client_id, as_of, as_of))
        tickets_30d, threat_tickets, legal_tickets = cur.fetchone()

        cur.execute("""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE is_negative)
            FROM product_reviews
            WHERE client_id = %s AND created_at < %s AND created_at >= %s - INTERVAL '30 days'
        """, (client_id, as_of, as_of))
        reviews_30d, negative_reviews = cur.fetchone()

        #последняя сессия клиента до as_of -> текущие IP/устройство (тай-брейк по session_id, как в обучении)
        cur.execute("""
            SELECT ip_address, device_id, is_emulator, device_first_seen_at
            FROM client_sessions
            WHERE client_id = %s AND login_timestamp < %s
            ORDER BY login_timestamp DESC, session_id DESC LIMIT 1
        """, (client_id, as_of))
        sess = cur.fetchone()
        ip, device, emulator, device_first_seen = sess if sess else (None, None, False, None)

        accounts_per_ip = accounts_per_device = 1
        ip_sessions_24h = ip_sessions_7d = 0
        ip_age_days = 365.0
        device_fraud_90d = ip_fraud_90d = 0
        if ip:
            cur.execute("""
                SELECT COUNT(DISTINCT client_id),
                       COUNT(*) FILTER (WHERE login_timestamp >= %s - INTERVAL '24 hours'),
                       COUNT(*) FILTER (WHERE login_timestamp >= %s - INTERVAL '7 days'),
                       MIN(login_timestamp)
                FROM client_sessions WHERE ip_address = %s AND login_timestamp < %s
            """, (as_of, as_of, ip, as_of))
            accounts_per_ip, ip_sessions_24h, ip_sessions_7d, ip_first = cur.fetchone()
            if ip_first:
                ip_age_days = max(0.0, (as_of - ip_first).total_seconds() / 86400)
        if device:
            cur.execute("""
                SELECT COUNT(DISTINCT client_id) FROM client_sessions
                WHERE device_id = %s AND login_timestamp < %s
            """, (device, as_of))
            accounts_per_device = cur.fetchone()[0]

        #подтверждённый фрод на устройстве/IP за 90 дней (метки, подтверждённые ДО as_of)
        if device:
            cur.execute("""
                SELECT COUNT(*) FROM returns r
                WHERE r.label = 'confirmed_fraud' AND r.labeled_at < %s
                  AND r.labeled_at >= %s - INTERVAL '90 days'
                  AND (SELECT s.device_id FROM client_sessions s
                       WHERE s.client_id = r.client_id AND s.login_timestamp < r.created_at
                       ORDER BY s.login_timestamp DESC, s.session_id DESC LIMIT 1) = %s
            """, (as_of, as_of, device))
            device_fraud_90d = cur.fetchone()[0]
        if ip:
            cur.execute("""
                SELECT COUNT(*) FROM returns r
                WHERE r.label = 'confirmed_fraud' AND r.labeled_at < %s
                  AND r.labeled_at >= %s - INTERVAL '90 days'
                  AND (SELECT s.ip_address FROM client_sessions s
                       WHERE s.client_id = r.client_id AND s.login_timestamp < r.created_at
                       ORDER BY s.login_timestamp DESC, s.session_id DESC LIMIT 1) = %s
            """, (as_of, as_of, ip))
            ip_fraud_90d = cur.fetchone()[0]

        accounts_per_phone = 1
        if phone_hash:
            #только аккаунты, зарегистрированные ДО момента возврата (без утечки будущих клиентов)
            cur.execute("SELECT COUNT(*) FROM clients WHERE phone_hash = %s AND created_at < %s",
                        (phone_hash, as_of))
            accounts_per_phone = cur.fetchone()[0]

        cur.execute("SELECT created_at FROM clients WHERE client_id = %s", (client_id,))
        row = cur.fetchone()
        account_age_pit = max(0, (as_of - row[0]).days) if row and row[0] else None
        cur.close()

    device_age_days = 365.0
    if device_first_seen is not None:
        device_age_days = max(0.0, (as_of - device_first_seen).total_seconds() / 86400)

    return {
        'orders_before': int(orders_before or 0),
        'returns_before': int(returns_before or 0),
        'returns_7d': int(returns_7d or 0),
        'returns_30d': int(returns_30d or 0),
        'orders_30d': int(orders_30d or 0),
        'chargebacks_90d': int(chargebacks_90d or 0),
        'tickets_30d': int(tickets_30d or 0),
        'threat_tickets_30d': int(threat_tickets or 0),
        'legal_tickets_30d': int(legal_tickets or 0),
        'reviews_30d': int(reviews_30d or 0),
        'negative_reviews_30d': int(negative_reviews or 0),
        'accounts_per_ip': max(1, int(accounts_per_ip or 1)),
        'accounts_per_device': max(1, int(accounts_per_device or 1)),
        'accounts_per_phone': max(1, int(accounts_per_phone or 1)),
        'ip_sessions_24h': int(ip_sessions_24h or 0),
        'ip_sessions_7d': int(ip_sessions_7d or 0),
        'device_is_emulator': int(bool(emulator)),
        'device_age_days': device_age_days,
        'ip_age_days': ip_age_days,
        'device_fraud_90d': int(device_fraud_90d),
        'ip_fraud_90d': int(ip_fraud_90d),
        'days_since_last_return': max(0, (as_of - last_return).days) if last_return else 999,
        'avg_order_amount_pit': float(avg_amount) if avg_amount is not None else None,
        'account_age_days_pit': account_age_pit,
    }


class ProductionFeatureEngineer:
    """Тонкая обёртка над общим fraudcore: raw + point-in-time агрегаты -> признаки."""

    def prepare_features(self, raw_data: Dict, history_df: pd.DataFrame = None,
                         agg: Dict = None) -> Dict:
        raw = dict(raw_data)
        agg = dict(agg) if agg else {}
        #point-in-time возраст и средний чек, если посчитаны
        if agg.get('account_age_days_pit') is not None:
            raw['account_age_days'] = agg['account_age_days_pit']
        if agg.get('avg_order_amount_pit') is not None:
            raw['avg_order_amount'] = agg['avg_order_amount_pit']
        if agg.get('days_since_last_return') is not None:
            raw['days_since_last_return'] = agg['days_since_last_return']
        return build_features(raw, agg)

    def get_feature_columns(self) -> List[str]:
        return ALL_NUMERIC_FEATURES + CATEGORICAL_FEATURES


class OnnxFraudService:
    def __init__(self, model_dir: str = ""):
        global MODEL_DIR, METADATA_PATH, ANOMALY_SCALER_PATH, ANOMALY_MODEL_PATH, OHE_ENCODER_PATH, CBM_PATH
        if model_dir:
            MODEL_DIR = model_dir
        METADATA_PATH = os.path.join(MODEL_DIR, "metadata_v6.json")
        ANOMALY_SCALER_PATH = os.path.join(MODEL_DIR, "scaler_v6.pkl")
        ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model_v6.pkl")
        OHE_ENCODER_PATH = os.path.join(MODEL_DIR, "ohe_encoder_v6.pkl")
        CBM_PATH = os.path.join(MODEL_DIR, "catboost_v6.cbm")
        self._load_models()
        self.feature_engineer = ProductionFeatureEngineer()
        print(f"[OK] OnnxFraudService initialized (v6, champion={self.champion})")

    def _load_models(self):
        required = {
            'metadata': METADATA_PATH, 'encoder': OHE_ENCODER_PATH,
            'scaler': ANOMALY_SCALER_PATH, 'anomaly_model': ANOMALY_MODEL_PATH,
            'catboost': CBM_PATH,
        }
        missing = [name for name, path in required.items() if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(
                f"Отсутствуют файлы моделей: {', '.join(missing)}\n"
                f"Обучите модель: python -m training.train_v6 (MODEL_DIR='{MODEL_DIR}')"
            )
        print(f"Загрузка моделей из {MODEL_DIR}...")
        with open(METADATA_PATH, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        self.champion = self.metadata.get('champion', 'catboost_graph')
        self.ensemble_weights = self.metadata.get('ensemble_weights', {})
        self.feature_columns = self.metadata.get('feature_columns', [])
        self.numeric_columns = self.metadata.get('numeric_columns', ALL_NUMERIC_FEATURES)
        self.base_columns = [c for c in self.feature_columns
                             if c not in set(self.metadata.get('graph_features', GRAPH_FEATURES))]
        self.threshold = self.metadata.get('optimal_threshold', cost_threshold())
        self.review_band_ratio = self.metadata.get('review_band_ratio', 0.5)
        self.anomaly_threshold = self.metadata.get('anomaly_threshold', -0.1)
        print(f"   metadata: {len(self.feature_columns)} признаков, "
              f"графовых {len(self.metadata.get('graph_features', []))}, порог {self.threshold:.3f}")

        self.encoder = OneHotFeatureEncoder.load(OHE_ENCODER_PATH)
        self.scaler = joblib.load(ANOMALY_SCALER_PATH)
        self.iforest = joblib.load(ANOMALY_MODEL_PATH)

        from catboost import CatBoostClassifier
        self.pattern_model = CatBoostClassifier()
        self.pattern_model.load_model(CBM_PATH)
        print(f"   catboost: {self.pattern_model.tree_count_} деревьев")

        #дополнительные члены ансамбля (нейросеть MLP и логистическая регрессия)
        self.extra_models = {}
        models_meta = self.metadata.get('models', {})
        for name in ('mlp', 'logreg'):
            path = os.path.join(MODEL_DIR, models_meta.get(name, {}).get('file', f'{name}_v6.pkl'))
            if os.path.exists(path):
                self.extra_models[name] = joblib.load(path)
        cal_path = os.path.join(MODEL_DIR, 'calibrators_v6.pkl')
        self.calibrators = joblib.load(cal_path) if os.path.exists(cal_path) else {}
        ens_cal_path = os.path.join(MODEL_DIR, 'calibrator_ensemble_v6.pkl')
        self.ensemble_calibrator = joblib.load(ens_cal_path) if os.path.exists(ens_cal_path) else None
        print("Все модели загружены успешно")

    def _apply_calibrator(self, name: str, proba: float) -> float:
        cal = self.calibrators.get(name)
        if cal is None:
            return float(np.clip(proba, 0.0, 1.0))
        return float(np.clip(cal.predict([proba])[0], 0.0, 1.0))

    def _member_probabilities(self, X_df: pd.DataFrame) -> Dict[str, float]:
        """Калиброванные вероятности членов ансамбля."""
        out = {}
        cat_cols = self.base_columns if self.champion == 'catboost_base' else self.feature_columns
        out['catboost'] = self._apply_calibrator('catboost', float(self.pattern_model.predict_proba(X_df[cat_cols])[0][1]))
        for name, model in self.extra_models.items():
            try:
                out[name] = self._apply_calibrator(name, float(model.predict_proba(X_df[self.feature_columns])[0][1]))
            except Exception as e:
                print(f"[WARN] {name} inference failed: {e}")
        return out

    def _probability(self, X_df: pd.DataFrame):
        members = self._member_probabilities(X_df)
        if self.champion == 'ensemble' and 'catboost' in members:
            members_all = self.ensemble_weights
            blend = sum(members_all.get(k, 0.0) * members[k] for k in members if k in members_all)
            if self.ensemble_calibrator is not None:
                blend = float(np.clip(self.ensemble_calibrator.predict([blend])[0], 0.0, 1.0))
            return blend, members
        name = self.champion.replace('_graph', '').replace('_base', '')
        if name in members:
            return members[name], members
        return members.get('catboost', 0.0), members

    def _run_inference(self, features: Dict, return_id: int, order_id: int, client_id: int) -> Dict:
        encoded = self.encoder.transform_single(features)
        X_dict = {k: float(encoded.get(k, 0.0)) for k in self.feature_columns}
        X_df = pd.DataFrame([X_dict]).reindex(columns=self.feature_columns, fill_value=0.0)

        prob_fraud, member_probs = self._probability(X_df)

        top_contributions = []
        try:
            from catboost import Pool
            cat_cols = self.base_columns if self.champion == 'catboost_base' else self.feature_columns
            shap_vals = self.pattern_model.get_feature_importance(data=Pool(X_df[cat_cols]), type='ShapValues')
            row_vals = shap_vals[0]
            contributions = {col: float(row_vals[i]) for i, col in enumerate(cat_cols)}
            top_5 = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
            top_contributions = [
                {"feature": feat, "contribution": round(val, 4),
                 "effect": "повышает риск" if val > 0 else "снижает риск"}
                for feat, val in top_5
            ]
        except Exception as e:
            print(f"[WARN] Объяснение пропущено: {e}")

        anomaly_score, is_anomaly = 0.0, False
        if self.numeric_columns and all(c in X_df.columns for c in self.numeric_columns):
            X_scaled = self.scaler.transform(X_df[self.numeric_columns])
            anomaly_score = float(self.iforest.score_samples(X_scaled)[0])
            is_anomaly = anomaly_score < self.anomaly_threshold

        #единая политика решений (fraudcore.policy): калиброванная вероятность + независимые сигналы
        decision = decide(prob_fraud, is_anomaly=bool(is_anomaly), rule_veto=rule_veto(features))

        return {
            "return_id": int(return_id), "client_id": int(client_id), "order_id": int(order_id),
            "probability_fraud": round(prob_fraud, 4),
            "member_probabilities": {k: round(v, 4) for k, v in member_probs.items()},
            "anomaly_score": round(anomaly_score, 4), "is_anomaly": bool(is_anomaly),
            "combined_score": round(prob_fraud, 4),
            "decision": decision, "top_features": top_contributions,
            "model_version": self.metadata.get('model_version', 'v6'),
            "champion": self.champion,
            "timestamp": datetime.now().isoformat(),
        }

    def predict_for_return(self, return_id: int) -> Dict:
        tx_df = get_transaction_features(return_id)
        row = tx_df.iloc[0]
        client_id = int(row["client_id"])
        as_of = row["return_created_at"] or datetime.now()
        agg = get_point_in_time_aggregates(client_id, as_of, row.get("phone_hash"))
        agg.update(get_graph_features(client_id, as_of))
        clean = self.feature_engineer.prepare_features(row.to_dict(), agg=agg)
        return self._run_inference(clean, return_id, int(row['order_id']), client_id)

    def predict_from_web_payload(self, payload: Dict) -> Dict:
        client_id, order_id = payload.get("client_id"), payload.get("order_id")
        if not client_id or not order_id:
            raise ValueError("client_id and order_id required")
        return_id = payload.get("return_id") or 0

        db_context = {}
        query = """
        SELECT r.return_id, r.created_at as return_created_at, c.phone_hash,
               c.client_lat, c.client_lng, c.created_at as client_created_at,
               o.order_amount, o.items_count, o.discount_amount, o.payment_method,
               o.order_timestamp, o.product_category, o.shipping_region,
               o.delivery_lat, o.delivery_lng, o.card_country_mismatch,
               o.delivery_address_type, o.is_address_match
        FROM returns r JOIN orders o ON r.order_id = o.order_id
        JOIN clients c ON r.client_id = c.client_id
        WHERE r.client_id = %s AND r.order_id = %s
        ORDER BY r.created_at DESC LIMIT 1
        """
        with get_db_connection() as conn:
            df = pd.read_sql_query(query, conn, params=(client_id, order_id))
        if not df.empty:
            db_context = df.iloc[0].to_dict()
            if not return_id:
                return_id = db_context.get('return_id') or 0

        raw = {**db_context, **payload}
        raw["tags_removed"] = 0 if raw.get("tag_present", True) else 1
        raw["has_receipt"] = 1 if raw.get("receipt_provided", raw.get("has_receipt", True)) else 0
        raw["missing_components"] = 1 if raw.get("has_damage", raw.get("missing_components", False)) else 0
        if raw.get("return_reason"):
            raw["claimed_reason"] = str(raw["return_reason"])

        as_of = raw.get("return_created_at") or datetime.now()
        agg = get_point_in_time_aggregates(client_id, as_of, raw.get("phone_hash"))
        agg.update(get_graph_features(client_id, as_of))
        clean = self.feature_engineer.prepare_features(raw, agg=agg)
        return self._run_inference(clean, return_id, order_id, client_id)

    def process_all_returns_sequentially(self, return_ids: List[int] = None) -> List[Dict]:
        if return_ids is None:
            with get_db_connection() as conn:
                df = pd.read_sql_query("SELECT return_id FROM returns ORDER BY return_id", conn)
            return_ids = [int(x) for x in df['return_id']]
        results = []
        for idx, rid in enumerate(return_ids, 1):
            try:
                res = self.predict_for_return(rid)
                clean = {}
                for k, v in res.items():
                    if isinstance(v, (np.integer, np.floating)):
                        clean[k] = v.item()
                    elif isinstance(v, list):
                        clean[k] = json.dumps(v, ensure_ascii=False)
                    else:
                        clean[k] = v
                results.append(clean)
                if idx % 50 == 0 or idx == len(return_ids):
                    print(f"[{idx}/{len(return_ids)}] return_id={rid} -> {clean['decision']}")
            except Exception as e:
                print(f"Ошибка на return_id {rid}: {e}")
                results.append({"return_id": rid, "error": str(e), "decision": "ERROR"})
        return results


if __name__ == "__main__":
    service = OnnxFraudService()
    with get_db_connection() as conn:
        rid = pd.read_sql_query("SELECT return_id FROM returns LIMIT 1", conn)['return_id'][0]
    print(json.dumps(service.predict_for_return(int(rid)), indent=2, ensure_ascii=False))
