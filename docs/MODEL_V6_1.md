# FraudReturn Shield v6.1 — стабилизация, корректный ML-пайплайн, cost-policy, временной граф

Дата: 2026-12-29. Артефакты: `models/v6.1/` (+ `manifest.json`), код: `training/train_v6_1.py`,
`fraudcore/{artifacts,calibration,mlp,policy,graph,features}.py`, `onnx_pipeline_3_.py`, `api.py`.
Эксперимент: `docs/reports/experiment_v6_1.json`. Модельная карта: `docs/MODEL_CARD.md`.

## 1. Что изменилось относительно v6

| Блок | v6 | v6.1 |
|---|---|---|
| Загрузка артефактов | проверка наличия 4 файлов; `mlp/logreg` грузились «если есть»; ансамбль мог молча стать неполным | `manifest.json` + SHA-256 всех required-файлов; несовпадение хэша/отсутствие файла/неверные веса → отказ запуска; API не стартует без проверенной модели; явный fallback только из manifest + `ALLOW_EXPLICIT_FALLBACK=1` (отдельная модель и её калибратор) |
| Разделение данных | train 70% / val 15% / test 15%; val использовался для early stopping, калибровки, весов ансамбля и выбора чемпиона | TEST 15%; DEV 85% → 5 временных блоков; rolling OOF: **CALIBRATION = B1+B2**, **ENSEMBLE_VAL = B3**, **POLICY_VAL = B4**, финальные модели на всём DEV; тест не участвует ни в чём |
| MLP | `early_stopping=True` на случайном сплите oversampled-данных (дубли позитивов попадали в ES) | `TemporalMLP`: `StandardScaler` на исходном fit; oversampling ТОЛЬКО fit-части; early stopping по `log_loss` на независимом временном хвосте без дублей |
| Калибровка | один isotonic на val | сравнение **isotonic / Platt / beta** на CALIBRATION (fit B1 → eval B2), выбор по log-loss, финальный калибратор на B1+B2; отчёт Brier/LogLoss/ECE/reliability |
| Ансамбль | веса по cost на val; при отсутствии члена — молчаливый пропуск | сумма весов = 1, неотрицательны, ключи = members, все члены и их калибраторы обязательны; ошибка инференса любого члена — исключение; после смены состава — отдельный калибратор/проверка |
| Политика | 2 порога (block p*=FP/(FP+FN), review=0.5·p*) | трёхвариантная cost-модель APPROVE/REVIEW/BLOCK с review_catch_rate, review_cost, friction; единый evaluator (`policy_report`) для val/теста/сервинга; пороги тюнятся на POLICY_VAL; `policy_v6.1.json` |
| Граф | 8 признаков (union-find по всей истории) | + 10 временных: `shared_device_24h/7d/30d`, `shared_ip_1h/24h/7d`, `device_reuse_count`, `ip_reuse_count`, `last_shared_event_days`; явный `graph_available`; при недоступности графа — `degraded`, warning, запрет авто-APPROVE |
| Оценка | один тест, один seed | независимый OOT тест, bootstrap CI, 5 seeds, unseen-client сегмент, fraud-ring сегмент, ablation графа A/B/C, ablation anomaly/veto, latency |
| Наблюдаемость артефактов | metadata | `manifest.json` (SHA-256), `policy_v6.1.json`, `experiment_v6_1.json`, CI workflow |

## 2. Пайплайн `training/train_v6_1.py`

```
df (sorted by created_at, 1573 размеченных возврата)
├─ TEST = последние 15% (236) — независимая оценка
└─ DEV = 1337 → 5 временных блоков [268,268,267,267,267]
     rolling OOF (CatBoost / MLP / LogReg):
       B1: train B0 (ES на хвосте B0)
       B2: train B0..B1 (ES на хвосте)     → CALIBRATION = B1+B2 (калибровка: fit B1 → eval B2 → fit B1+B2)
       B3: train B0..B2 (ES на хвосте)     → ENSEMBLE_VAL: подбор весов ансамбля (cost, tie-break Brier)
       B4: train B0..B3 (ES на хвосте)     → POLICY_VAL: tune порогов REVIEW/BLOCK, выбор чемпиона по Expected Cost
     финальные модели: обучены на всём DEV (CatBoost — median best_iteration фолдов; MLP — median best_epoch,
     фиксированное число эпох; LogReg — все DEV), кодировщик/scaler/IsolationForest — на DEV
     TEST: финальные модели + замороженные калибраторы/веса/пороги
```

## 3. Политика решений (`fraudcore/policy.py`, `models/v6.1/policy_v6.1.json`)

Стоимость действий для калиброванной вероятности `p`:
```
E[APPROVE] = p * FN
E[BLOCK]   = (1 - p) * FP
E[REVIEW]  = REVIEW_COST + (1 - p) * FRICTION + p * (1 - CATCH_RATE) * FN
```
Параметры (v6.1): `FP=75`, `FN=350`, `REVIEW_COST=25`, `CATCH_RATE=0.8`, `FRICTION=0`.
Аналитические точки безразличия: `REVIEW vs APPROVE = 25/(0.8·350) = 0.0893`,
`BLOCK vs REVIEW = (75-25)/(75+0.2·350) = 0.3448`.
Пороги, подобранные на POLICY_VAL (OOF B4): **REVIEW ≥ 0.10, BLOCK ≥ 0.40** (сохранены в `policy_v6.1.json`).

Независимые сигналы только эскалируют APPROVE→REVIEW (не меняют вероятность):
аномалия IsolationForest, rule-veto (chargeback + аккаунт < 30д; эмулятор + ≥3 аккаунта на IP),
`graph_available=false` (деградация). `policy_report()` считает: counts по действиям, precision/recall,
review_share, expected_cost (по формуле выше) и realized_cost (эмпирика: FP·75, FN·350,
review·25, пропущенный на ревью фрод·(1-catch)·350).

## 4. Временной граф (`fraudcore/graph.py`)

18 признаков: 8 базовых (`graph_component_size/…/graph_fraud_hops2`) + 10 временных:
- `shared_device_24h / 7d / 30d` — чужие аккаунты на устройствах клиента за окно;
- `shared_ip_1h / 24h / 7d` — чужие аккаунты на IP клиента за окно;
- `device_reuse_count`, `ip_reuse_count` — число чужих сессий на устройствах/IP (вся история до t);
- `last_shared_event_days` — давность последнего чужого события;
- `graph_available` — 1/0 (доступность графа; при 0 скоринг помечается degraded, авто-APPROVE запрещён).

Строгое «до момента возврата»: запрос обрабатывается раньше событий того же timestamp;
SQL-снимок фильтрует `created_at/login_timestamp/labeled_at < as_of` (см. `docs/LEAKAGE_AUDIT.md`).

## 5. Результаты (seed 42, независимый TEST: 236 возвратов, фрод 19.1%)

Кандидаты (калиброванные, заморожены на POLICY_VAL):

| Кандидат | PR-AUC | ROC-AUC | Brier | ECE | Expected cost/case (TEST policy) |
|---|---|---|---|---|---|
| CatBoost (β-калибровка) | **0.9919** | **0.9978** | **0.0158** | 0.0418 | — (не чемпион) |
| LogReg (isotonic) | 0.9749 | 0.9930 | 0.0230 | **0.0268** | — |
| MLP (Platt) — **чемпион** | 0.9783 | 0.9934 | 0.0293 | 0.0325 | **3.79** |
| Ансамбль (веса 0/1/0) | 0.9783 | 0.9934 | 0.0293 | 0.0325 | 3.79 |

Выбор на POLICY_VAL (B4): `mlp` expected cost 1.95 → `ensemble` 1.95 → `logreg` 6.38 → `catboost` 9.05.
Веса ансамбля на ENSEMBLE_VAL (B3) выродились в `{catboost: 0.0, mlp: 1.0, logreg: 0.0}`.
Методы калибровки на CALIBRATION: `catboost=beta`, `mlp=platt`, `logreg=isotonic`.

Политика на TEST (MLP, REVIEW≥0.10, BLOCK≥0.40):
APPROVE 166 / REVIEW 22 / BLOCK 48; review_share 9.3%; precision@BLOCK 0.875;
recall по всем видам фрода 0.933; expected cost/case **3.79**; realized cost/case 7.50.
Bootstrap 95% CI (300 ресемплов): PR-AUC [0.948, 0.998], Recall@FPR1% [0.794, 1.0],
expected cost/case [1.16, 3.05].

Сегменты:
- **unseen clients** (108 возвратов новых клиентов, 3 фрода): PR-AUC 1.0 (мало позитивов!), block-tp 3, block-fp 3;
- **fraud-ring segment** (клиенты с общим устройством, 9 возвратов, 100% фрод): mean prob 1.0, все 9 → BLOCK.

### Влияние сигналов (ablation на TEST, seed 42)
| Вариант | PR-AUC | ROC-AUC | Brier | Expected cost/case | Recall | Review share |
|---|---|---|---|---|---|---|
| A CatBoost base (61 колонка) | 0.9915 | 0.9983 | 0.0135 | 2.89 | 0.956 | 1.7% |
| B CatBoost + старый граф (8) | 0.9930 | 0.9983 | 0.0148 | 5.87 | 0.933 | 5.1% |
| C CatBoost + временной граф (18) | 0.9914 | 0.9979 | 0.0138 | 4.94 | 0.978 | 11.4% |

Честный вывод: на этом сплите/seed графовые признаки **не улучшают** expected cost CatBoost
(ранжирование примерно то же; выше recall у временного графа — 0.978, но выше доля REVIEW).
Ранее на v6 граф давал снижение cost, т.е. польза графа нестабильна и требует большего числа
наблюдений/колец и проверки на реальных данных. Аналогично, anomaly/rule-veto на этом тесте
эскалируют часть APPROVE в REVIEW и повышают expected cost (3.79 vs 1.997 без эскалаций) —
это цена консервативной защиты; параметры политики нужно согласовать с бизнесом.

### Повторные seeds (5 seeds: 42, 7, 13, 2024, 99), TEST
| Метрика | mean | std | values |
|---|---|---|---|
| PR-AUC | 0.9592 | 0.0472 | 0.9783, 0.9830, 0.9848, 0.8649, 0.9848 |
| ROC-AUC | 0.9865 | 0.0158 | — |
| Brier | 0.0257 | 0.0077 | — |
| ECE | 0.0260 | 0.0083 | — |
| Recall@FPR1% | 0.9155 | 0.0089 | — |
| Expected cost/case | 3.58 | 0.81 | 3.79, 4.14, 4.48, 2.15, 3.32 |

Все 5 seeds выбрали чемпионом `mlp`; seed 2024 дал выброс PR-AUC 0.865 (малый тест, шум обучения MLP).

## 6. Артефакты и манифест

`models/v6.1/manifest.json`: `model_version`, `feature_schema_version`, `policy_version`,
`champion`, `ensemble_members`, `ensemble_weights`, `fallback` (catboost + его калибратор),
`required` (metadata, catboost, mlp, logreg, calibrators, encoder, scaler, anomaly_model, policy),
`files` с SHA-256, `git_commit`, `data_hash`, `created_at`.

Загрузка (`onnx_pipeline_3_.py::OnnxFraudService`):
1. читает manifest, проверяет версию схемы;
2. проверяет наличие и SHA-256 всех required-файлов (защита от path traversal);
3. для champion=`ensemble` — проверяет веса (сумма 1, неотрицательны, ключи = members), наличие
   файлов и калибраторов всех членов;
4. любая ошибка → `ArtifactError`; при `ALLOW_EXPLICIT_FALLBACK=1` и валидном `fallback` из manifest
   используется только fallback-модель со своим калибратором (`degraded=true`, warning);
5. API (`api.py::lifespan`) не стартует, если модель не прошла проверку.

## 7. Definition of Done v6.1

| Критерий | Статус |
|---|---|
| Docker build и smoke tests в CI | workflow добавлен (`.github/workflows/ci.yml`: pytest + docker build); локально Docker build/smoke проверены; прогон в GitHub Actions — после пуша |
| Все артефакты проверяются при старте | ✅ manifest + SHA-256, `test_manifest.py` |
| Неполный ансамбль не выдаёт штатный результат | ✅ ArtifactError / явный fallback (`test_manifest.py`) |
| Policy evaluator идентичен production-логике | ✅ `policy_report` использует `decide`; тесты |
| Expected Cost согласован с бизнесом | ⚠️ параметры `FP=75, FN=350, review_cost=25, catch_rate=0.8, friction=0` задокументированы; требуется подтверждение бизнеса |
| MLP без дубликатов между fit и early stopping | ✅ `TemporalMLP`, `test_training_v61.py` |
| Calibration и веса на независимых прогнозах | ✅ CALIBRATION B1+B2 / ENSEMBLE_VAL B3 / POLICY_VAL B4 |
| Графовые признаки проходят temporal leakage tests | ✅ `test_graph.py`, `test_leakage.py`, `scripts/leakage_check.py` |
| Ошибка графа явно отражается в статусе | ✅ `graph_available`, `degraded`, `warnings`, APPROVE→REVIEW |
| Train/serve parity покрыт тестами | ✅ `test_parity_schema.py` (контракт) + `scripts/leakage_check.py` (БД, 120 возвратов) |
| Temporal OOT + unseen-client evaluation | ✅ |
| Доверительные интервалы и повторные seeds | ✅ bootstrap 300, 5 seeds |
| README и MODEL_CARD соответствуют коду | ✅ `docs/MODEL_CARD.md`, README |

## 8. Ограничения и что осталось на v6.2/v7

- Малый независимый тест (236 возвратов, ~45 фродов) → широкие CI; выбор чемпиона на одном блоке
  POLICY_VAL шумен (MLP выбран по cost 1.95 vs CatBoost 9.05, хотя на TEST CatBoost лучше по PR-AUC/Brier).
  Кандидат на v6.2: cross-fitting/повторные временные окна для выбора чемпиона, усреднение по seeds.
- Ablation не подтвердил стабильную пользу графа и anomaly/veto на текущих синтетических данных.
- Synthetic data (Zhang et al. taxonomy), `unknown` исключены, нет реальных chargeback-меток в объёме.
- Stages 6 (MLflow/Evidently/Prometheus/Grafana, model registry, shadow/challenger) — v7.
- `ALLOW_EXPLICIT_FALLBACK` задокументирован; по умолчанию fail-fast.

## 9. Воспроизведение

```
export DB_PORT=5433
python -m datagen.generator --clients 1200 --seed 42 --wipe
python seed_data.py
python -m training.train_v6_1 --out models/v6.1
pytest tests/ -q                                # 77 тестов
python scripts/leakage_check.py                 # parity + leakage на БД
python scripts/score_check.py
docker compose up -d --build
```
