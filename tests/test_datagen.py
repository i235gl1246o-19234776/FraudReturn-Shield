#Тесты генератора синтетических данных: соответствие таксономии Zhang et al. (2023) и инварианты
import os
import sys
from datetime import datetime

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from datagen.generator import (
    ReturnFraudSimulator, ARTICLE_FRAUD_TYPES, FRAUD_PATTERNS_BY_KIND, PATTERN_SIGNALS,
)
from fraudcore.vocab import CLAIMED_REASONS, RETURN_CHANNELS, CATEGORIES, ADDRESS_TYPES, LABELS


@pytest.fixture(scope='module')
def sim():
    return ReturnFraudSimulator(seed=42, n_clients=1200).generate()


def test_taxonomy_matches_article_table2():
    """Table 2 Zhang et al. (2023): 10 типов; employee_returns_fraud не клиентский — не моделируем."""
    assert len(ARTICLE_FRAUD_TYPES) == 10
    modelled = set(ARTICLE_FRAUD_TYPES) - {'employee_returns_fraud'}
    assert set(PATTERN_SIGNALS) == modelled
    assert set(FRAUD_PATTERNS_BY_KIND['friendly']) <= modelled
    assert set(FRAUD_PATTERNS_BY_KIND['ring']) <= modelled
    #сумма вероятностей внутри kind = 1
    for kind, weights in FRAUD_PATTERNS_BY_KIND.items():
        assert abs(sum(weights.values()) - 1.0) < 1e-9, kind


def test_all_modelled_patterns_present(sim):
    ret = pd.DataFrame(sim.returns)
    present = set(ret['fraud_pattern'].dropna())
    assert present == set(PATTERN_SIGNALS)


def test_no_temporal_or_value_invariants(sim):
    ret = pd.DataFrame(sim.returns)
    ordr = pd.DataFrame(sim.orders)
    cl = pd.DataFrame(sim.clients)
    assert len(ret) > 0
    created = ret['created_at']
    order_ts = ret['order_id'].map(ordr.set_index('order_id')['order_timestamp'])
    delta_days = (created - order_ts).dt.total_seconds() / 86400.0
    assert (delta_days >= 0).all(), 'возврат раньше заказа'
    assert (created <= datetime.now() + pd.Timedelta(minutes=1)).all(), 'возврат в будущем'
    assert (abs(delta_days - ret['days_since_purchase']) <= 1.01).all(), 'days_since_purchase не совпадает с датами'
    assert (ordr['order_timestamp'] >= ordr['client_id'].map(cl.set_index('client_id')['created_at'])).all()
    assert (ordr['order_amount'] > 0).all() and (ordr['items_count'] >= 1).all()
    assert not ordr['order_id'].duplicated().any() and not ret['return_id'].duplicated().any()


def test_categorical_values_from_vocab(sim):
    ret = pd.DataFrame(sim.returns)
    ordr = pd.DataFrame(sim.orders)
    assert set(ret['claimed_reason']) <= set(CLAIMED_REASONS)
    assert set(ret['return_channel']) <= set(RETURN_CHANNELS)
    assert set(ordr['product_category']) <= set(CATEGORIES)
    assert set(ordr['delivery_address_type']) <= set(ADDRESS_TYPES)
    assert set(ret['label']) <= set(LABELS)


def test_labels_and_patterns_consistent(sim):
    ret = pd.DataFrame(sim.returns)
    #легитимные возвраты без паттерна; у всех мошеннических попыток паттерн есть
    legit = ret[ret['label'] == 'legit']
    assert legit['fraud_pattern'].isna().all()
    fraud_labels = ret[ret['label'] != 'legit']
    assert fraud_labels['fraud_pattern'].notna().all()
    #unknown — только среди мошеннических (нет легит-возвратов с меткой unknown)
    assert (ret.loc[ret['label'] == 'unknown', 'fraud_pattern'].notna()).all()
    #confirmed_fraud приходит только через chargeback и только с датой метки
    conf = ret[ret['label'] == 'confirmed_fraud']
    if len(conf):
        assert (conf['label_source'] == 'chargeback').all()
        assert conf['labeled_at'].notna().all()
        cb = pd.DataFrame(sim.chargebacks)
        assert set(conf['order_id']).issubset(set(cb['order_id']))


def test_unknown_share_not_total(sim):
    ret = pd.DataFrame(sim.returns)
    fraud_attempts = ret[ret['label'] != 'legit']
    unknown_share = (fraud_attempts['label'] == 'unknown').mean()
    assert 0.1 < unknown_share < 0.6, f'unknown share={unknown_share}'
    assert (ret['label'] == 'legit').mean() > 0.4


def test_rings_share_infrastructure_and_spread_across_time(sim):
    sessions = pd.DataFrame(sim.sessions)
    #у эмулированных кольцевых устройств (emu_) несколько разных клиентов
    emu = sessions[sessions['device_id'].str.startswith('emu_')]
    assert emu.groupby('device_id')['client_id'].nunique().max() >= 2
    #связи распределены по всему периоду (не только в конце)
    ret = pd.DataFrame(sim.returns).sort_values('created_at').reset_index(drop=True)
    n = len(ret)
    train_ret = ret.iloc[:int(n * 0.7)]
    train_sessions = sessions[sessions['login_timestamp'] <= train_ret['created_at'].max()]
    emu_train = train_sessions[train_sessions['device_id'].str.startswith('emu_')]
    assert emu_train['client_id'].nunique() >= 2, 'граф-связи должны быть видны уже в train'
    #семейные общие IP создают доброкачественный шум
    shared_home = sessions[sessions['ip_address'].str.startswith('10.250.')]
    assert shared_home.groupby('ip_address')['client_id'].nunique().max() >= 1


def test_pattern_signals_are_probabilistic(sim):
    """Ни один сигнал паттерна не является детерминированным разделителем классов."""
    ret = pd.DataFrame(sim.returns)
    fraud = ret[ret['label'] != 'legit']
    legit = ret[ret['label'] == 'legit']
    for col in ('has_receipt', 'tags_removed', 'missing_components'):
        #у фрода встречаются оба значения, у легита тоже (кроме почти нулевой доли)
        assert fraud[col].nunique() == 2, f'{col}: у фрода нет вариативности'
    #доля возвратов с бирками у легита ненулевая (шум)
    assert legit['tags_removed'].mean() > 0
    #чек отсутствует у части фрода, но и у легита бывает
    assert 0.03 < legit['has_receipt'].mean() < 1.0
    assert fraud['has_receipt'].mean() > 0.05


def test_deterministic_by_seed():
    a = ReturnFraudSimulator(seed=7, n_clients=150).generate().stats()
    b = ReturnFraudSimulator(seed=7, n_clients=150).generate().stats()
    assert a == b
