#Словари предметной области: единые для генератора, обучения и инференса.
#Категории и причины возврата совпадают с OHE-схемой модели.

CATEGORIES = ['Электроника', 'Одежда', 'Косметика', 'Книги', 'Спорттовары', 'Продукты питания']

CLAIMED_REASONS = [
    'Брак', 'Возврат по гарантии', 'Испорченный товар', 'Нашел дешевле',
    'Не подошёл размер', 'Не получил товар', 'Не пришёл товар', 'Не работает',
    'Не соответствует описанию', 'Не тот товар', 'Ошибка кассы', 'Первый заказ',
    'Передумал', 'Потерял чек', 'Проблема с доставкой',
]

ADDRESS_TYPES = ['home', 'office', 'pickup_point']
RETURN_CHANNELS = ['online', 'store', 'pickup_point', 'courier']

#риск метода оплаты: документированная эвристика (одинакова в train и serve)
PAYMENT_RISK = {
    'card': 0.15, 'sbp': 0.10, 'cash': 0.30,
    'electronic_wallet': 0.35, 'crypto': 0.75, 'invoice': 0.25,
}
PAYMENT_RISK_DEFAULT = 0.30

#риск региона доставки: статическая таблица (в проде заменяется на обучаемую/статистику)
REGION_RISK = {
    'Moscow': 0.15, 'SPB': 0.18, 'South': 0.30,
    'Siberia': 0.38, 'FarEast': 0.45,
}
REGION_RISK_DEFAULT = 0.30

#пороги производных флагов (единые для train/serve)
HIGH_VALUE_THRESHOLD = 30000.0     # руб.
NEW_ACCOUNT_DAYS = 7               # аккаунт моложе 7 дней
FAST_RETURN_DAYS = 3               # возврат быстрее 3 дней
NIGHT_HOURS = (0, 1, 2, 3, 4, 5)
FIRST_ORDER_DISCOUNT_THRESHOLD = 20.0  # % скидки на первом заказе

#метки возвратов (таксономия)
LABELS = ['unknown', 'legit', 'friendly_fraud', 'organized_fraud', 'confirmed_fraud']
FRAUD_LABELS = {'friendly_fraud', 'organized_fraud', 'confirmed_fraud'}
