#Единая политика решений для train/serve/Go (один источник порогов и стоимости действий).
#
#Трёхвариантная cost-модель (для КАЛИБРОВАННОЙ вероятности p — риск фрода):
#  APPROVE: E[cost] = p * FN_COST
#  BLOCK:   E[cost] = (1 - p) * FP_COST
#  REVIEW:  E[cost] = REVIEW_COST + (1 - p) * REVIEW_FRICTION + p * (1 - CATCH_RATE) * FN_COST
#           (ручная проверка стоит REVIEW_COST; легитимному клиенту — фрикция ожидания;
#            часть фрода на проверке ловится с вероятностью CATCH_RATE, остальное — потеря FN)
#
#  Пороги по умолчанию — аналитические точки безразличия:
#    REVIEW vs APPROVE: p = (REVIEW_COST + FRICTION) / (CATCH_RATE * FN_COST + FRICTION)
#    BLOCK  vs REVIEW : p = (FP_COST - REVIEW_COST - FRICTION) / (FP_COST + (1-CATCH_RATE)*FN_COST - FRICTION)
#  Для малых выборок пороги можно уточнить на policy-validation (tune_thresholds) и сохранить
#  в policy_vX.json — production читает их оттуда (единый evaluator для train/serve).
#
#  Правила/аномалия/недоступность графа НЕ меняются с вероятностью: они только эскалируют
#  APPROVE до REVIEW (нельзя автоматически одобрять в деградированном режиме).

from dataclasses import dataclass, asdict, replace
from typing import Dict, Optional, Tuple

ACTIONS = ('APPROVE', 'REVIEW', 'BLOCK')


@dataclass(frozen=True)
class DecisionConfig:
    fp_cost: float = 75.0            # стоимость ошибочной блокировки легитима
    fn_cost: float = 350.0           # стоимость пропущенного фрода
    review_cost: float = 25.0        # стоимость ручной проверки оператором
    review_catch_rate: float = 0.8   # вероятность, что проверка выявляет фрод
    review_friction: float = 0.0     # фрикция/задержка для легитима на проверке
    block_threshold: Optional[float] = None   # из policy-validation (None -> аналитический)
    review_threshold: Optional[float] = None  # из policy-validation (None -> аналитический)


DEFAULT_CONFIG = DecisionConfig()


def analytical_thresholds(cfg: DecisionConfig = DEFAULT_CONFIG) -> Tuple[float, float]:
    """(t_review, t_block) — точки безразличия трёх действий."""
    t_review = (cfg.review_cost + cfg.review_friction) / (
        cfg.review_catch_rate * cfg.fn_cost + cfg.review_friction)
    denom_block = cfg.fp_cost + (1.0 - cfg.review_catch_rate) * cfg.fn_cost - cfg.review_friction
    t_block = (cfg.fp_cost - cfg.review_cost - cfg.review_friction) / denom_block
    t_review = max(0.0, min(1.0, t_review))
    t_block = max(t_review, min(1.0, t_block))
    return t_review, t_block


def thresholds(cfg: DecisionConfig = DEFAULT_CONFIG) -> Tuple[float, float]:
    """Итоговые пороги: сохранённые из policy-validation или аналитические."""
    t_review, t_block = analytical_thresholds(cfg)
    if cfg.review_threshold is not None:
        t_review = cfg.review_threshold
    if cfg.block_threshold is not None:
        t_block = cfg.block_threshold
    return t_review, max(t_review, t_block)


def cost_threshold(cfg: DecisionConfig = DEFAULT_CONFIG) -> float:
    """Порог BLOCK для калиброванной вероятности (совместимость с прежним API)."""
    return thresholds(cfg)[1]


def expected_cost(probability: float, action: str, cfg: DecisionConfig = DEFAULT_CONFIG) -> float:
    """Ожидаемая стоимость действия при калиброванной вероятности фрода p."""
    p = max(0.0, min(1.0, float(probability)))
    if action == 'APPROVE':
        return p * cfg.fn_cost
    if action == 'BLOCK':
        return (1.0 - p) * cfg.fp_cost
    if action == 'REVIEW':
        return (cfg.review_cost + (1.0 - p) * cfg.review_friction
                + p * (1.0 - cfg.review_catch_rate) * cfg.fn_cost)
    raise ValueError(f'unknown action: {action}')


def base_action(probability: float, cfg: DecisionConfig = DEFAULT_CONFIG) -> str:
    """Действие только по калиброванной вероятности (без аномалии/правил/деградации)."""
    t_review, t_block = thresholds(cfg)
    if probability >= t_block:
        return 'BLOCK'
    if probability >= t_review:
        return 'REVIEW'
    return 'APPROVE'


def decide(probability: float, is_anomaly: bool = False, rule_veto: bool = False,
           graph_available: bool = True, cfg: DecisionConfig = DEFAULT_CONFIG) -> str:
    """APPROVE / REVIEW / BLOCK: cost-политика + независимая эскалация до REVIEW.
    В деградированном режиме (нет графа/признаков) автоматическое одобрение запрещено."""
    action = base_action(probability, cfg)
    if action == 'APPROVE' and (is_anomaly or rule_veto or not graph_available):
        return 'REVIEW'
    return action


def decide_detailed(probability: float, is_anomaly: bool = False, rule_veto: bool = False,
                    graph_available: bool = True,
                    cfg: DecisionConfig = DEFAULT_CONFIG) -> Dict:
    """Решение + ожидаемые стоимости всех действий (для отчётов/аудита)."""
    action = decide(probability, is_anomaly, rule_veto, graph_available, cfg)
    return {
        'decision': action,
        'base_action': base_action(probability, cfg),
        'escalated': action != base_action(probability, cfg),
        'thresholds': dict(zip(('review', 'block'), thresholds(cfg))),
        'expected_costs': {a: round(expected_cost(probability, a, cfg), 4) for a in ACTIONS},
    }


def rule_veto(features: dict) -> bool:
    """Жёсткие правила-эскалаторы (не влияют на вероятность, только поднимают APPROVE до REVIEW)."""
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


#--- evaluator: один и тот же в обучении, тестах и production-отчётах ---

def policy_report(y_true, proba, cfg: DecisionConfig = DEFAULT_CONFIG,
                  is_anomaly=None, rule_veto_flags=None) -> Dict:
    """Отчёт по решениям политики: матрица решений, доли, ожидаемая и фактическая стоимость.
    y_true — 0/1, proba — калиброванные вероятности."""
    n = len(proba)
    is_anomaly = is_anomaly if is_anomaly is not None else [False] * n
    rule_veto_flags = rule_veto_flags if rule_veto_flags is not None else [False] * n
    counts = {a: 0 for a in ACTIONS}
    tp = fp = fn = tn = 0
    exp_total = 0.0
    realized_total = 0.0
    fraud_in_review = legit_in_review = 0
    for y, p, an, rv in zip(y_true, proba, is_anomaly, rule_veto_flags):
        action = decide(float(p), bool(an), bool(rv), True, cfg)
        counts[action] += 1
        exp_total += expected_cost(float(p), action, cfg)
        if action == 'BLOCK':
            if y: tp += 1
            else:
                fp += 1
                realized_total += cfg.fp_cost
        elif action == 'APPROVE':
            if y:
                fn += 1
                realized_total += cfg.fn_cost
            else:
                tn += 1
        else:  # REVIEW
            realized_total += cfg.review_cost
            if y:
                fraud_in_review += 1
                realized_total += (1.0 - cfg.review_catch_rate) * cfg.fn_cost
            else:
                legit_in_review += 1
                realized_total += cfg.review_friction
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn + fraud_in_review)
    return {
        'n': n,
        'thresholds': dict(zip(('review', 'block'), thresholds(cfg))),
        'counts': counts,
        'review_share': round(counts['REVIEW'] / max(1, n), 4),
        'block_share': round(counts['BLOCK'] / max(1, n), 4),
        'block_tp': tp, 'block_fp': fp, 'approve_fn': fn, 'approve_tn': tn,
        'fraud_in_review': fraud_in_review, 'legit_in_review': legit_in_review,
        'precision_block': round(precision, 4),
        'recall_all_fraud': round(recall, 4),
        'expected_cost_sum': round(exp_total, 2),
        'expected_cost_per_case': round(exp_total / max(1, n), 4),
        'realized_cost_sum': round(realized_total, 2),
        'realized_cost_per_case': round(realized_total / max(1, n), 4),
    }


def tune_thresholds(y_true, proba, cfg: DecisionConfig = DEFAULT_CONFIG,
                    grid_size: int = 40) -> Tuple[float, float, float]:
    """Подбор (t_review, t_block) на policy-validation по минимуму ожидаемой стоимости.
    Возвращает (t_review, t_block, expected_cost_sum)."""
    ys = list(y_true)
    ps = [max(0.0, min(1.0, float(p))) for p in proba]
    grid = [i / grid_size for i in range(grid_size + 1)]
    best = (None, None, float('inf'))
    #базовая стоимость альтернатив для ускорения
    for t_review in grid:
        if t_review > 0.95:
            break
        for t_block in grid:
            if t_block < t_review:
                continue
            total = 0.0
            for p in ps:
                a = 'BLOCK' if p >= t_block else ('REVIEW' if p >= t_review else 'APPROVE')
                total += expected_cost(p, a, cfg)
            if total < best[2] - 1e-9:
                best = (round(t_review, 4), round(t_block, 4), round(total, 2))
    return best


def with_thresholds(cfg: DecisionConfig, t_review: float, t_block: float) -> DecisionConfig:
    return replace(cfg, review_threshold=round(float(t_review), 6), block_threshold=round(float(t_block), 6))


def config_to_dict(cfg: DecisionConfig = DEFAULT_CONFIG) -> Dict:
    return asdict(cfg)


def config_from_dict(d: Dict) -> DecisionConfig:
    fields = {k: v for k, v in d.items() if k in DecisionConfig.__dataclass_fields__}
    return DecisionConfig(**fields)
