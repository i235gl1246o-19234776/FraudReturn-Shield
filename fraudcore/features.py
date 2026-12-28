#Единый feature pipeline для обучения и инференса (устранение train/serve skew).
#
#Контракт:
#  raw — сырые поля заказа/клиента/возврата (имена как в SQL-алиасах БД)
#  agg — агрегаты событий, посчитанные ДО момента возврата (point-in-time):
#        вызывающая сторона считает их сама (SQL на инференсе, pandas на обучении),
#        но ВСЕ формулы и дефолты живут здесь.
#
#Правила:
#  - velocity считаются по СОБЫТИЯМ возвратов, не по меткам is_fraud
#  - никакого заглядывания в будущее: agg должны быть строго до as_of
#  - неизвестные категории/причины не зануляются молча, а попадают в явный дефолт

from datetime import datetime
from typing import Mapping, Optional

from .vocab import (
    PAYMENT_RISK, PAYMENT_RISK_DEFAULT, REGION_RISK, REGION_RISK_DEFAULT,
    HIGH_VALUE_THRESHOLD, NEW_ACCOUNT_DAYS, FAST_RETURN_DAYS, NIGHT_HOURS,
    FIRST_ORDER_DISCOUNT_THRESHOLD, CATEGORIES, CLAIMED_REASONS, ADDRESS_TYPES,
)
from .graph import GRAPH_FEATURES, GRAPH_DEFAULTS

#числовые признаки модели v4/v5 (порядок как в metadata feature_columns до OHE)
NUMERIC_FEATURES = [
    'account_age_days', 'total_purchases', 'total_returns', 'customer_return_rate',
    'order_amount', 'high_value_flag', 'weekend_purchase', 'address_match', 'device_new',
    'receipt_provided', 'discount_percent', 'promo_code_used', 'first_order_discount_abuse',
    'is_electronics', 'items_in_order', 'payment_method_risk', 'chargeback_history_90d',
    'card_bin_country_mismatch', 'shipping_region_risk', 'distance_from_registration_city',
    'order_hour', 'order_time_night', 'ip_velocity_24h', 'ip_velocity_7d', 'accounts_per_ip',
    'accounts_per_phone', 'accounts_per_device', 'device_is_emulator', 'device_trust_score',
    'ip_trust_score', 'avg_order_amount', 'return_rate_30d', 'refund_velocity_7d',
    'refund_velocity_30d', 'support_ticket_count_30d', 'review_count_30d',
    'negative_review_cluster', 'threat_language_detected', 'legal_claim_threat',
]

CATEGORICAL_FEATURES = ['category', 'claimed_reason', 'delivery_address_type']

#полный набор для v6+ (базовые + графовые); v5-модель использует только базовые
ALL_NUMERIC_FEATURES = NUMERIC_FEATURES + GRAPH_FEATURES

#дефолты: используются И при обучении (пропуски), И при инференсе (отсутствующие поля)
DEFAULTS = {
    'account_age_days': 365, 'total_purchases': 1, 'total_returns': 0,
    'customer_return_rate': 0.0, 'order_amount': 1000.0, 'high_value_flag': 0,
    'weekend_purchase': 0, 'address_match': 1, 'device_new': 0, 'receipt_provided': 1,
    'discount_percent': 0.0, 'promo_code_used': 0, 'first_order_discount_abuse': 0,
    'is_electronics': 0, 'items_in_order': 1, 'payment_method_risk': PAYMENT_RISK_DEFAULT,
    'chargeback_history_90d': 0, 'card_bin_country_mismatch': 0,
    'shipping_region_risk': REGION_RISK_DEFAULT, 'distance_from_registration_city': 50.0,
    'order_hour': 12, 'order_time_night': 0, 'ip_velocity_24h': 0, 'ip_velocity_7d': 0,
    'accounts_per_ip': 1, 'accounts_per_phone': 1, 'accounts_per_device': 1,
    'device_is_emulator': 0, 'device_trust_score': 0.9, 'ip_trust_score': 0.9,
    'avg_order_amount': 1000.0, 'return_rate_30d': 0.0, 'refund_velocity_7d': 0,
    'refund_velocity_30d': 0, 'support_ticket_count_30d': 0, 'review_count_30d': 0,
    'negative_review_cluster': 0, 'threat_language_detected': 0, 'legal_claim_threat': 0,
    'category': 'Электроника', 'claimed_reason': 'Передумал', 'delivery_address_type': 'home',
    **GRAPH_DEFAULTS,
}


def _num(value, default):
    """Безопасное приведение к float: None/NaN -> дефолт"""
    if value is None:
        return float(default)
    try:
        f = float(value)
    except (TypeError, ValueError):
        return float(default)
    if f != f:  # NaN
        return float(default)
    return f


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def haversine_km(lat1, lon1, lat2, lon2):
    import math
    r = 6371.0
    d_lat, d_lon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = (math.sin(d_lat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2)
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def device_trust(device_fraud_90d: int, device_age_days: float) -> float:
    """Доверие к устройству: старое устройство без фрода = 0.9;
    каждый подтверждённый фрод -0.25; новое устройство -0.2. Диапазон [0.05, 0.99]."""
    score = 0.9 - 0.25 * int(device_fraud_90d)
    if device_age_days < NEW_ACCOUNT_DAYS:
        score -= 0.2
    return round(_clip(score, 0.05, 0.99), 4)


def ip_trust(ip_fraud_90d: int, ip_age_days: float) -> float:
    """Доверие к IP: аналогично устройству, штраф за новизну -0.15."""
    score = 0.9 - 0.20 * int(ip_fraud_90d)
    if ip_age_days < NEW_ACCOUNT_DAYS:
        score -= 0.15
    return round(_clip(score, 0.05, 0.99), 4)


def build_features(raw: Mapping, agg: Optional[Mapping] = None) -> dict:
    """Собирает полный набор признаков (39 numeric + 3 categorical).
    raw — поля заказа/клиента/возврата; agg — point-in-time агрегаты событий."""
    agg = agg or {}
    f = {}

    #--- профиль клиента (point-in-time, если есть агрегаты) ---
    orders_before = agg.get('orders_before', raw.get('total_orders'))
    returns_before = agg.get('returns_before', raw.get('total_returns'))
    f['account_age_days'] = _num(raw.get('account_age_days'), DEFAULTS['account_age_days'])
    f['total_purchases'] = max(0, int(_num(orders_before, 1)))
    f['total_returns'] = max(0, int(_num(returns_before, 0)))
    f['customer_return_rate'] = round(
        f['total_returns'] / max(f['total_purchases'], 1), 4)
    f['avg_order_amount'] = _num(raw.get('avg_order_amount'), DEFAULTS['avg_order_amount'])

    #--- заказ ---
    f['order_amount'] = _num(raw.get('order_amount'), DEFAULTS['order_amount'])
    f['items_in_order'] = max(1, int(_num(raw.get('items_count', raw.get('items_in_order')), 1)))
    discount_amount = _num(raw.get('discount_amount'), 0.0)
    f['discount_percent'] = round(
        discount_amount / f['order_amount'] * 100.0, 4) if f['order_amount'] > 0 else 0.0
    if 'discount_percent' in raw and raw['discount_percent'] is not None:
        f['discount_percent'] = _num(raw['discount_percent'], f['discount_percent'])
    f['promo_code_used'] = int(bool(raw.get('promo_code_used', f['discount_percent'] > 10.0)))
    f['first_order_discount_abuse'] = int(
        f['total_purchases'] <= 1 and f['discount_percent'] > FIRST_ORDER_DISCOUNT_THRESHOLD)
    f['high_value_flag'] = int(f['order_amount'] > HIGH_VALUE_THRESHOLD)

    category = str(raw.get('product_category', raw.get('category', DEFAULTS['category'])))
    f['category'] = category if category in CATEGORIES else DEFAULTS['category']
    f['is_electronics'] = int(category == 'Электроника')

    reason = str(raw.get('claimed_reason', DEFAULTS['claimed_reason']))
    f['claimed_reason'] = reason if reason in CLAIMED_REASONS else DEFAULTS['claimed_reason']

    addr_type = str(raw.get('delivery_address_type', DEFAULTS['delivery_address_type']))
    f['delivery_address_type'] = addr_type if addr_type in ADDRESS_TYPES else DEFAULTS['delivery_address_type']

    #--- время заказа ---
    ts = raw.get('order_timestamp')
    if isinstance(ts, datetime):
        f['order_hour'] = ts.hour
        f['weekend_purchase'] = int(ts.weekday() >= 5)
    else:
        f['order_hour'] = int(_num(raw.get('order_hour'), 12))
        f['weekend_purchase'] = int(bool(raw.get('weekend_purchase', 0)))
    f['order_time_night'] = int(f['order_hour'] in NIGHT_HOURS)

    #--- оплата и гео ---
    method = str(raw.get('payment_method', '')).lower()
    f['payment_method_risk'] = PAYMENT_RISK.get(method, PAYMENT_RISK_DEFAULT)
    region = str(raw.get('shipping_region', ''))
    f['shipping_region_risk'] = REGION_RISK.get(region, REGION_RISK_DEFAULT)
    f['card_bin_country_mismatch'] = int(bool(raw.get('card_country_mismatch',
                                                      raw.get('card_bin_country_mismatch', 0))))
    coords = (raw.get('client_lat'), raw.get('client_lng'),
              raw.get('delivery_lat'), raw.get('delivery_lng'))
    if all(c is not None for c in coords):
        f['distance_from_registration_city'] = round(haversine_km(*[float(c) for c in coords]), 2)
    else:
        f['distance_from_registration_city'] = _num(
            raw.get('distance_from_registration_km', raw.get('distance_from_registration_city')),
            DEFAULTS['distance_from_registration_city'])
    f['address_match'] = int(bool(raw.get('is_address_match', raw.get('address_match', 1))))

    #--- возврат ---
    days_since_purchase = _num(raw.get('days_since_purchase'), 14)
    f['fast_return_flag'] = int(days_since_purchase <= FAST_RETURN_DAYS)  # служебный, не в модели
    f['new_account_flag'] = int(f['account_age_days'] < NEW_ACCOUNT_DAYS)  # служебный
    has_receipt = raw.get('has_receipt', raw.get('receipt_provided', 1))
    f['receipt_provided'] = int(bool(has_receipt))
    f['tags_removed'] = int(bool(raw.get('tags_removed', 0)))
    f['missing_components'] = int(bool(raw.get('missing_components', 0)))

    #--- поведенческие агрегаты (события, не метки!) ---
    returns_7d = int(_num(agg.get('returns_7d'), 0))
    returns_30d = int(_num(agg.get('returns_30d'), 0))
    orders_30d = int(_num(agg.get('orders_30d'), 0))
    f['refund_velocity_7d'] = returns_7d
    f['refund_velocity_30d'] = returns_30d
    f['return_rate_30d'] = round(returns_30d / max(orders_30d, 1), 4)
    f['chargeback_history_90d'] = int(int(_num(agg.get('chargebacks_90d'), 0)) > 0)
    f['support_ticket_count_30d'] = int(_num(agg.get('tickets_30d'), 0))
    f['review_count_30d'] = int(_num(agg.get('reviews_30d'), 0))
    f['negative_review_cluster'] = int(int(_num(agg.get('negative_reviews_30d'), 0)) >= 3)
    f['threat_language_detected'] = int(int(_num(agg.get('threat_tickets_30d'), 0)) > 0)
    f['legal_claim_threat'] = int(int(_num(agg.get('legal_tickets_30d'), 0)) > 0)

    #--- устройства и сеть (честная семантика) ---
    f['accounts_per_ip'] = max(1, int(_num(agg.get('accounts_per_ip'), 1)))
    f['accounts_per_device'] = max(1, int(_num(agg.get('accounts_per_device'), 1)))
    f['accounts_per_phone'] = max(1, int(_num(agg.get('accounts_per_phone'), 1)))
    f['ip_velocity_24h'] = int(_num(agg.get('ip_sessions_24h'), 0))
    f['ip_velocity_7d'] = int(_num(agg.get('ip_sessions_7d'), 0))
    f['device_is_emulator'] = int(bool(agg.get('device_is_emulator', 0)))
    device_age = _num(agg.get('device_age_days'), 365)
    ip_age = _num(agg.get('ip_age_days'), 365)
    f['device_new'] = int(device_age < NEW_ACCOUNT_DAYS)
    f['device_trust_score'] = device_trust(int(_num(agg.get('device_fraud_90d'), 0)), device_age)
    f['ip_trust_score'] = ip_trust(int(_num(agg.get('ip_fraud_90d'), 0)), ip_age)

    #--- графовые признаки (из agg['graph_*'], считаются fraudcore.graph) ---
    for name in GRAPH_FEATURES:
        f[name] = _num(agg.get(name), DEFAULTS[name])

    #--- заполнение пропусков дефолтами ---
    for k, v in DEFAULTS.items():
        if k not in f or f[k] is None:
            f[k] = v
    return f
