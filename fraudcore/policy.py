#Единая политика решений для train/serve/Go (один источник порогов).
#
#Теория (cost-sensitive decision making):
#  Для КАЛИБРОВАННОЙ вероятности p ожидаемые потери решения «блокировать»:
#     E[block] = (1 - p) * FP_COST   (ошибочно блокируем легит)
#  решения «одобрить»:
#     E[approve] = p * FN_COST       (пропускаем фрод)
#  Порог безразличия: p* = FP_COST / (FP_COST + FN_COST).
#  Выше p* блокировать дешевле, ниже — одобрять.
#
#  REVIEW-полоса: ручная проверка стоит REVIEW_COST; отправляем на проверку,
#  когда p близко к порогу (неуверенность) или есть независимые сигналы
#  (аномалия, rule-veto). Граница полосы: p* * REVIEW_BAND_RATIO.
#
#  Правила НЕ примешиваются к вероятности (это ломало калибровку в v4),
#  а работают как отдельный veto-слой: могут повысить решение до REVIEW.

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionConfig:
    fp_cost: float = 75.0     # стоимость ошибочной блокировки (лояльность, поддержка)
    fn_cost: float = 350.0    # стоимость пропущенного фрода (товар + логистика)
    review_cost: float = 150.0  # стоимость ручной проверки оператором
    review_band_ratio: float = 0.5  # нижняя граница REVIEW-полосы = p* * ratio


DEFAULT_CONFIG = DecisionConfig()


def cost_threshold(cfg: DecisionConfig = DEFAULT_CONFIG) -> float:
    """Оптимальный порог блокировки для калиброванной вероятности."""
    return cfg.fp_cost / (cfg.fp_cost + cfg.fn_cost)


def decide(probability: float, is_anomaly: bool = False, rule_veto: bool = False,
           cfg: DecisionConfig = DEFAULT_CONFIG) -> str:
    """APPROVE / REVIEW / BLOCK по калиброванной вероятности + независимым сигналам."""
    t_block = cost_threshold(cfg)
    t_review = t_block * cfg.review_band_ratio
    if probability >= t_block:
        return 'BLOCK'
    if probability >= t_review or is_anomaly or rule_veto:
        return 'REVIEW'
    return 'APPROVE'


def rule_veto(features: dict) -> bool:
    """Жёсткие правила-эскалаторы (не влияют на скор, только на решение)."""
    if features.get('chargeback_history_90d', 0) and features.get('account_age_days', 365) < 30:
        return True
    if features.get('device_is_emulator', 0) and features.get('accounts_per_ip', 1) >= 3:
        return True
    return False


def risk_level(decision: str) -> tuple:
    """(уровень, класс, рекомендация) — единый маппинг для Go/UI."""
    if decision == 'BLOCK':
        return 'Высокий', 'high', '❌ Отклонить возврат: высокий риск мошенничества'
    if decision == 'REVIEW':
        return 'Средний', 'medium', '⚠️ Требуется проверка оператором'
    return 'Низкий', 'low', '✅ Автоматическое одобрение возврата'
