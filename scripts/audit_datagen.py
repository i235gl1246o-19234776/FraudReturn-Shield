#Аудит генераторов синтетических данных:
#  1) статический разбор модели v4.1 (modelv4.1.py): распределение паттернов, дубли, инварианты
#  2) прогон генератора v4.1 на выборке и проверка производных флагов
#  3) проверка нового datagen/generator.py на статистическую согласованность
import ast
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

print('=' * 78)
print('1. СТАТИЧЕСКИЙ РАЗБОР models/modelv4.1.py')
print('=' * 78)
src = open(os.path.join(ROOT, 'models', 'modelv4.1.py'), encoding='utf-8').read()
tree = ast.parse(src)

#дубли методов/функций на верхнем уровне
top_defs = [(n.name, n.lineno, n.end_lineno) for n in tree.body if isinstance(n, ast.FunctionDef)]
for name, a, b in top_defs:
    print(f'  top-level def {name}: строки {a}-{b}')

cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FraudDataGenerator')
methods = [(n.name, n.lineno, n.end_lineno) for n in cls.body if isinstance(n, ast.FunctionDef)]
from collections import Counter
dup_methods = {k: v for k, v in Counter(m[0] for m in methods).items() if v > 1}
print('  дубли методов FraudDataGenerator:', dup_methods or 'нет')
print('  всего методов FraudDataGenerator:', len(methods))

#вытаскиваем словарь fraud_distribution из generate_dataset
dist = None
for node in ast.walk(cls):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'fraud_distribution':
        dist = ast.literal_eval(node.value)
print(f'  паттернов в fraud_distribution: {len(dist)} (README заявляет 27)')
print(f'  сумма весов: {sum(dist.values()):.3f}  <-- должна быть 1.0; фрода генерится в {sum(dist.values()):.2f} раз больше n_fraud')
paper_types = {
    'wardrobing', 'price_arbitrage', 'shipping_fraud', 'returning_stolen_merchandise',
    'employee_fraud', 'payment_refund_fraud', 'multi_channel_refund', 'discount_fraud',
    'damage_fraud', 'points_fraud',
}
mapped_to_paper = {
    'wardrobing': 'Wardrobing (#1)',
    'price_arbitrage': 'Price arbitrage (#2)',
    'shipping_fraud': 'Shipping-related fraud (#3)',
    'receipt_fraud': 'Возврат украденного: receipt fraud (подтип #4)',
    'employee_fraud': 'Employee returns fraud (#5)',
    'multi_channel_refund': 'Multi-channel refund fraud (#7)',
    'discount_fraud': 'Discount fraud (#8)',
    'damage_fraud': 'Damage fraud (#9)',
    'points_fraud': 'Points fraud (#10)',
    'bricking': 'ПОДТИП Price arbitrage (#2), не отдельный тип в статье',
    'professional_refunder': 'НЕ тип фрода в Table 2 — сервис-посредник (раздел 4.2.6)',
    'multi_accounting': 'В статье отсутствует',
}
print('  Сверка «12 паттернов Zhang et al. (2023)» с Table 2 статьи:')
for k in ['wardrobing', 'price_arbitrage', 'shipping_fraud', 'receipt_fraud', 'employee_fraud',
          'multi_channel_refund', 'discount_fraud', 'damage_fraud', 'points_fraud', 'bricking',
          'professional_refunder', 'multi_accounting']:
    print(f'    {k:<24} -> {mapped_to_paper.get(k, "?")}  [в dict: {k in dist}]')
print('  Типы статьи, ОТСУТСТВУЮЩИЕ в генераторе:')
print('    #4 Returning stolen merchandise: non-receipt returns fraud, receipt switching')
print('    #6 Payment refund fraud: card fraud, stolen card, chargeback fraud')
print('  Примечание: chargeback_history_90d — отдельный признак, но паттерна chargeback_fraud нет')

#неиспользуемые / несогласованные имена
for name in ('tag_removed', 'tags_removed', 'missing_components', 'wear_evidence_detected'):
    print(f'  упоминаний "{name}" в modelv4.1.py:', src.count(name))

print()
print('=' * 78)
print('2. ПРОГОН ГЕНЕРАТОРА v4.1 (FraudDataGenerator)')
print('=' * 78)
#вырезаем класс в отдельное пространство имён (модуль требует matplotlib/seaborn/shap)
cls_src = ast.get_source_segment(src, cls)
ns = {'pd': pd, 'np': np, 'Dict': dict, 'Tuple': tuple}
exec(cls_src, ns)
Gen = ns['FraudDataGenerator']

#перехватываем фактический target fraud rate через seed
for seed in (42, 7):
    g = Gen(seed=seed)
    np.random.seed(seed + 100)
    df = g.generate_dataset(n_samples=20000)
    actual = df['is_fraud'].mean()
    n_fraud_actual = int(df['is_fraud'].sum())
    print(f'  seed={seed}: строк={len(df)}, фактический фрод={actual:.3%} ({n_fraud_actual})')
    #сколько должно было быть по n_samples и target_fraud_rate
    print(f'    (при n=20000 и диапазоне 0.5-2% ожидается <=400 фрод-строк; получено {n_fraud_actual})')

print()
print('  Проверка согласованности производных флагов на фрод-строках (seed=42):')
g = Gen(seed=42)
np.random.seed(142)
df = g.generate_dataset(n_samples=20000)
fraud = df[df['is_fraud'] == True]
legit = df[df['is_fraud'] == False]

def rate(mask):
    return f'{mask.mean():.1%}'

checks = {
    'fast_return_flag == (days_to_return<=3)': (fraud['fast_return_flag'] == (fraud['days_to_return'] <= 3)),
    'is_electronics == (category=="Электроника")': (fraud['is_electronics'].astype(bool) == (fraud['category'] == 'Электроника')),
    'high_value_flag == (order_amount>30000)': (fraud['high_value_flag'].astype(bool) == (fraud['order_amount'] > 30000)),
    'order_time_night == (order_hour in 0..5)': (fraud['order_time_night'].astype(bool) == fraud['order_hour'].isin([0, 1, 2, 3, 4, 5])),
}
for name, ok in checks.items():
    print(f'    {name:<48} согласовано {rate(ok)}')

print('  Доля фрода с "битой" несогласованностью хотя бы одного флага:',
      rate(~(checks['fast_return_flag == (days_to_return<=3)'] &
             checks['is_electronics == (category=="Электроника")'] &
             checks['high_value_flag == (order_amount>30000)'] &
             checks['order_time_night == (order_hour in 0..5)'])))

#проверка утечки одиночного признака
print('\n  Одномерное разделение классовых распределений (AUC одного признака):')
from sklearn.metrics import roc_auc_score
for col in ['payment_method_risk', 'shipping_region_risk', 'distance_from_registration_city',
            'refund_velocity_7d', 'ip_velocity_24h']:
    if col in df.columns:
        auc = roc_auc_score(df['is_fraud'].astype(int), df[col].fillna(0))
        print(f'    {col:<32} AUC={auc:.3f}')

print('\n  Доля паттернов по факту в сгенерированных fraud-строках:')
print(fraud['fraud_pattern'].value_counts().to_string())

print()
print('=' * 78)
print('3. НОВЫЙ datagen/generator.py — статистическая проверка')
print('=' * 78)
from datagen.generator import ReturnFraudSimulator
sim = ReturnFraudSimulator(seed=42, n_clients=1200).generate()
st = sim.stats()
print('  статистика:', {k: v for k, v in st.items() if k != 'labels'})
print('  метки:', st['labels'])
ret = pd.DataFrame(sim.returns)
ordr = pd.DataFrame(sim.orders)
cl = pd.DataFrame(sim.clients)
#инварианты
mine = ordr.set_index('order_id')['order_timestamp']
dt = (ret['created_at'] - ret['order_id'].map(mine)).dt.total_seconds() / 86400
print('  возврат раньше заказа:', int((dt < 0).sum()), '| возвратов в будущем:', int((ret['created_at'] > pd.Timestamp.now()).sum()))
print('  заказов раньше создания аккаунта:', int((ordr['order_timestamp'] < ordr['client_id'].map(cl.set_index('client_id')['created_at'])).sum()))
print('  days_since_purchase != факт (created_at-order_timestamp):', int((abs(dt - ret['days_since_purchase']) > 1.01).sum()))
print('  отрицательные суммы/количества:', int((ordr['order_amount'] <= 0).sum() + (ordr['items_count'] <= 0).sum()))
print('  дубли order_id:', int(ordr['order_id'].duplicated().sum()), '| дубли return_id:', int(ret['return_id'].duplicated().sum()))
#хронология по сплитам (для обучения): доля фрода по периодам
lab = ret.set_index('return_id')['label']
tmp = ret[['return_id', 'created_at', 'label']].sort_values('created_at').reset_index(drop=True)
n = len(tmp)
for name, sl in [('train', slice(0, int(n * .7))), ('val', slice(int(n * .7), int(n * .85))), ('test', slice(int(n * .85), n))]:
    part = tmp.iloc[sl]
    fraud_share = part['label'].isin(['friendly_fraud', 'organized_fraud', 'confirmed_fraud']).mean()
    print(f'  {name:<5}: возвратов={len(part):>4}, доля фрода={fraud_share:.1%}')
print('  доля возвратов с fraud_pattern:', round(ret['fraud_pattern'].notna().mean(), 3))
if 'fraud_pattern' in ret.columns:
    print(ret.loc[ret['fraud_pattern'].notna(), 'fraud_pattern'].value_counts().to_string())
