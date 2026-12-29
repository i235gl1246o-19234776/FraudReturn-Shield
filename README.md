# FraudReturn Shield

Система оценки риска мошеннических возвратов для e-commerce: Go-веб-интерфейс + Python ML-сервис
(FastAPI) + PostgreSQL. Скоринг возвратов в реальном времени, объяснение вклада признаков (SHAP),
единая cost-sensitive политика решений, граф мошенничества по общим устройствам/IP/телефонам,
чат-помощник по базе знаний.

> **Статус:** **v6.1** — строгая загрузка артефактов по `manifest.json` (SHA-256, fail-fast + явный fallback),
> корректный временной pipeline (rolling OOF: TRAIN → CALIBRATION → ENSEMBLE_VAL → POLICY_VAL → TEST),
> трёхвариантная cost-политика (APPROVE/REVIEW/BLOCK), временной граф, калибровка isotonic/Platt/beta,
> 5 seeds + bootstrap CI, RAG-чат. Все метрики получены на **синтетических данных**.
> Модельная карта: [docs/MODEL_CARD.md](docs/MODEL_CARD.md), релиз: [docs/MODEL_V6_1.md](docs/MODEL_V6_1.md),
> аудит кода: [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md), аудит утечек: [docs/LEAKAGE_AUDIT.md](docs/LEAKAGE_AUDIT.md).

---

## Быстрый старт (Docker)

```bash
git clone https://github.com/i235gl1246o-19234776/FraudReturn-Shield
cd FraudReturn-Shield
docker compose up -d --build
```

- Веб-интерфейс: http://localhost:8083
- Логин: `admin` / пароль `admin123` (демо; задаётся через `ADMIN_PASSWORD`)
- PostgreSQL доступен на `localhost:5433` (проброшен для разработки)
- ML-сервис FastAPI (порт 8000) **наружу не публикуется** — доступ только через Go по internal-токену

### Переменные окружения (безопасность)

Для запуска вне локального демо задайте секреты (`.env` рядом с `docker-compose.yml`):

```
SESSION_SECRET=<случайная строка>      # подпись сессионных кук (HMAC-SHA256)
INTERNAL_API_TOKEN=<случайная строка>  # токен Go <-> FastAPI
ADMIN_PASSWORD=<пароль админа>
DB_PASSWORD=<пароль БД>
# опционально:
ALLOW_EXPLICIT_FALLBACK=0              # 1 = при сбое проверки использовать fallback из manifest (CatBoost + его калибратор), иначе fail-fast
```

---

## Архитектура

```
Браузер
  │  HTTP :8083 (сессии: HMAC-подписанная HttpOnly-кука)
  ▼
Go-сервер (main.go): UI, авторизация/RBAC, CRUD, проксирование скоринга
  │  HTTP :8000 + X-Internal-Token
  ▼
FastAPI ML-сервис (api.py)
  ├─ fraudcore/            единый feature pipeline (train = serve)
  │    ├─ features.py      контракт признаков, дефолты, формулы
  │    ├─ vocab.py         словари категорий, причин, рисков
  │    ├─ graph.py         граф мошенничества (компоненты + временные окна)
  │    ├─ policy.py        трёхвариантная cost-политика (APPROVE/REVIEW/BLOCK) + единый evaluator
  │    ├─ calibration.py   isotonic / Platt / beta, Brier/LogLoss/ECE/reliability
  │    ├─ mlp.py           TemporalMLP (oversampling только fit, ES на независимом хвосте)
  │    └─ artifacts.py     manifest.json + SHA-256 + проверка ансамбля
  ├─ onnx_pipeline_3_.py   инференс v6.1: строгая загрузка + модели + калибровка + SHAP + граф + policy
  ├─ rag/service.py        RAG-чат: BM25 + BERT-эмбеддинги + extractive/LLM генерация
  └─ чат: BM25 + BERT-эмбеддинги (Bert.onnx, tokenizers)
  │
  ▼
PostgreSQL (fraudreturn): clients, orders, returns (label, fraud_pattern), client_sessions,
support_tickets, product_reviews, chargebacks, check_history, user_accounts
models/v6.1/: manifest.json (SHA-256), metadata, policy_v6.1.json, catboost/mlp/logreg, калибраторы, encoder/scaler/anomaly
```

Стек: Go 1.25, Python 3.11 (в Docker), FastAPI, CatBoost, scikit-learn, ONNX Runtime, PostgreSQL 15.

---

## Как работает скоринг

1. **Единый контракт признаков** (`fraudcore/features.py`): 39 базовых числовых + 18 графовых
   (8 базовых + 10 временных) + 3 категориальных признака (79 колонок после OHE). Обучение
   (`training/train_v6_1.py`) и инференс (`onnx_pipeline_3_.py`) вызывают одну и ту же функцию
   `build_features` — train/serve skew исключён; контракт проверяется `tests/test_parity_schema.py`.
2. **Point-in-time (строгое `< as_of`)**: агрегаты и граф считаются только по событиям до момента
   возврата; `accounts_per_phone` — только по клиентам, зарегистрированным до возврата; тай-брейк
   «последней сессии» и сортировки — по `session_id` (детерминированно train/serve). Проверка:
   `tests/test_leakage.py`, `scripts/leakage_check.py`.
3. **Граф мошенничества** (`fraudcore/graph.py`): компоненты/соседи по общим `device_id`, `ip_address`,
   `phone_hash` + временные признаки: `shared_device_24h/7d/30d`, `shared_ip_1h/24h/7d`,
   `device_reuse_count`, `ip_reuse_count`, `last_shared_event_days`, `graph_available`.
   При недоступности графа скоринг помечается `degraded=true`, `graph_available=false`, `warnings=["graph_unavailable"]`,
   и авто-APPROVE запрещён (эскалация в REVIEW).
4. **Модели, калибровка, ансамбль** (`training/train_v6_1.py`): временной TEST (15%) не используется
   ни в чём; DEV (5 временных блоков) → rolling OOF: CALIBRATION (B1→B2: сравнение isotonic/Platt/beta),
   ENSEMBLE_VAL (B3: веса ансамбля, сумма=1), POLICY_VAL (B4: пороги и выбор чемпиона по Expected Cost);
   финальные модели обучаются на всём DEV. MLP: oversampling только fit-части, early stopping на
   независимом временном хвосте без дублей (`TemporalMLP`). Тест — только независимая оценка
   (+bootstrap CI, 5 seeds, unseen-client, fraud-ring, ablation).
5. **Политика решений** (`fraudcore/policy.py`, `models/v6.1/policy_v6.1.json`): трёхвариантная
   cost-модель `E[APPROVE]=p·FN`, `E[BLOCK]=(1-p)·FP`, `E[REVIEW]=REVIEW_COST+(1-p)·FRICTION+p·(1-CATCH_RATE)·FN`
   (FP=75, FN=350, REVIEW_COST=25, CATCH_RATE=0.8, FRICTION=0). Пороги подобраны на POLICY_VAL:
   **REVIEW ≥ 0.10, BLOCK ≥ 0.40**. Аномалия/rule-veto/деградация графа только эскалируют
   APPROVE→REVIEW. Единый `policy_report` (expected/realized cost, counts, review_share) используется
   в обучении, тестах и отчётах; `decision_detail` возвращается API.
6. **Объяснения**: SHAP-вклады CatBoost возвращаются в API (`top_features`).
7. **Fail-safe**: если ML-сервис недоступен, Go не одобряет возврат автоматически, а возвращает
   `REVIEW` с `scoreSource: "rules"`. API не стартует, если артефакты модели не прошли проверку
   manifest/SHA-256 (или явный fallback из manifest при `ALLOW_EXPLICIT_FALLBACK=1`).

### Метрики модели v6.1 (независимый out-of-time TEST: 236 возвратов, фрод 19.1%, seed 42)

| Модель (калиброванная) | PR-AUC | ROC-AUC | Brier | ECE |
|---|---|---|---|---|
| CatBoost (β) | **0.9919** | **0.9978** | **0.0158** | 0.0418 |
| LogReg (isotonic) | 0.9749 | 0.9930 | 0.0230 | **0.0268** |
| **MLP (Platt) — чемпион по POLICY_VAL** | 0.9783 | 0.9934 | 0.0293 | 0.0325 |

- Политика чемпиона на TEST (REVIEW ≥ 0.10, BLOCK ≥ 0.40): APPROVE 166 / REVIEW 22 / BLOCK 48;
  precision@BLOCK 0.875; recall по фроду 0.933; **expected cost 3.79/кейс**; review_share 9.3%.
- Bootstrap 95% CI: PR-AUC [0.948, 0.998], Recall@FPR1% [0.794, 1.0], cost/case [1.16, 3.05].
- 5 seeds: PR-AUC 0.959±0.047, ROC-AUC 0.987±0.016, Brier 0.026±0.008, cost/case 3.58±0.81.
- Ablation графа (CatBoost): A base PR-AUC 0.9915 / cost 2.89; B старый граф 0.9930 / 5.87;
  C временной граф 0.9914 / 4.94 — на текущем синтетическом сплите польза графа для cost не подтверждена
  (честно зафиксировано; см. ограничения в MODEL_CARD).
- Сегменты: unseen clients (n=108) block-tp 3 / fp 3; fraud-ring (n=9, 100% фрод) — все в BLOCK.
- Подробности и ограничения: [docs/MODEL_V6_1.md](docs/MODEL_V6_1.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md);
  предыдущие итерации: [docs/MODEL_V6.md](docs/MODEL_V6.md), [docs/MODEL_V5.md](docs/MODEL_V5.md).

---

## Синтетические данные и первоисточник

Таксономия возвратного фрода основана на статье:

> **Zhang, D., Frei, R., Senyo, P. K., Bayer, S., Gerding, E., Wills, G. B., & Beck, A. (2023).**
> *Understanding fraudulent returns and mitigation strategies in multichannel retailing.*
> Journal of Retailing and Consumer Services, **70**, 103145.
> https://doi.org/10.1016/j.jretconser.2022.103145

В Table 2 статьи — **10 типов** возвратного фрода. Генератор `datagen/generator.py` моделирует
**9 клиентских типов** (поле `fraud_pattern` в `returns`): wardrobing, price_arbitrage,
shipping_fraud, returning_stolen_merchandise, payment_refund_fraud, multi_channel_refund,
discount_fraud, damage_fraud, points_fraud. `employee_returns_fraud` — внутренний фрод
сотрудников — не моделируется.

Особенности симулятора:
- повторные клиенты с историей (заказы → возвраты → тикеты → отзывы → чарджбэки);
- организованные группы (кольца) с общими IP/устройствами/телефоном + «семейные» общие IP у части
  легитимных клиентов (шум для графа);
- вероятностные сигналы паттернов (пересекаются с легитимным поведением), а не идеальные разделители;
- метки: `legit / friendly_fraud / organized_fraud / confirmed_fraud / unknown`;
  часть фрода остаётся `unknown` (selection bias), chargeback приходит через 30–90 дней и даёт
  отложенную метку `confirmed_fraud`.

Полное соответствие Table 2 → паттерны → сигналы, а также результаты аудита генераторов
(исправленные ошибки v4.1 и legacy-скриптов): [docs/REFERENCES.md](docs/REFERENCES.md).

---

## Чат-помощник: два режима

- **hybrid** (по умолчанию) — старый гибридный поиск: BM25 + BERT-эмбеддинги, ответ = лучший
  найденный QA-фрагмент.
- **RAG** (`mode: "rag"` или `POST /api/chat/rag`) — retrieval по базе знаний
  (`other/qa.json` + чанки `other/rag_docs/*.md`) → генерация ответа по контексту → возврат
  `sources`; при отсутствии релевантных источников — честный отказ (abstain).
  Генерация: опциональная LLM (OpenAI-совместимый API через `RAG_LLM_BASE_URL`/`RAG_LLM_API_KEY`/
  `RAG_LLM_MODEL`), без неё — extractive-ответ из лучшего источника. В UI чата есть переключатель
  «RAG-режим». Подробности: [docs/RAG.md](docs/RAG.md).

---

## Локальная разработка

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt pytest        # Windows: .venv\Scripts\pip
pytest tests/ -v                                         # 77 тестов
```

Тесты: `tests/test_fraudcore.py` (контракт признаков, cost-политика, пороги, evaluator),
`tests/test_graph.py` (граф, временные окна, point-in-time), `tests/test_leakage.py` (утечки в будущее),
`tests/test_manifest.py` (SHA-256, строгий ансамбль, явный fallback, отказы),
`tests/test_training_v61.py` (временной ES-split, oversampling только fit, калибраторы, веса, пороги),
`tests/test_parity_schema.py` (согласованность metadata/manifest/policy/encoder),
`tests/test_pipeline_smoke.py` (инференс v6.1, policy detail, деградация без графа),
`tests/test_datagen.py` (таксономия и инварианты генератора), `tests/test_rag.py` (RAG).
Интеграционная проверка на БД: `python scripts/leakage_check.py` (parity + future-perturbation).
CI: `.github/workflows/ci.yml` (pytest + docker build).

### Данные и переобучение модели

Нужен доступный PostgreSQL (например, `docker compose up -d db`, тогда `DB_PORT=5433`):

```bash
export DB_PORT=5433                                        # Windows: $env:DB_PORT='5433'
python -m datagen.generator --clients 1200 --seed 42 --wipe   # сгенерировать данные и метки
python seed_data.py                                            # миграции + админ (bcrypt)
python -m training.train_v6_1 --out models/v6.1                # rolling OOF + калибровка + policy + manifest
python scripts/leakage_check.py                                # утечки + parity train/serve на БД
python scripts/e2e_check.py                                    # e2e ML-API (токен, whitelist, скоринг)
python scripts/score_check.py                                  # санити: фрод vs легит
python scripts/audit_datagen.py                                # аудит генераторов
python scripts/skew_demo.py                                    # демо: профили + граф + политика
```

`requirements.txt` — только runtime-зависимости; тяжёлые пакеты для обучения/экспериментов —
`requirements-train.txt`. Актуальный пайплайн — `training/train_v6_1.py`; предыдущие —
`training/train_v6.py`, `training/train_v5.py`, legacy v4 — `models/modelv4.1.py`.

---

## Структура проекта

```
main.go                   Go-сервер: UI, auth (HMAC-сессии, bcrypt), API, проксирование ML
api.py                    FastAPI: /api/predict-fraud-payload, /api/predict-fraud-v4, /api/chat(+/rag), /health
onnx_pipeline_3_.py       инференс v6.1: строгая загрузка manifest, модели, калибровка, SHAP, граф, policy
fraudcore/                features.py, vocab.py, graph.py (временной граф), policy.py (3-way cost),
                          calibration.py, mlp.py (TemporalMLP), artifacts.py (manifest/SHA-256)
rag/service.py            RAG-ассистент: корпус QA+docs, гибридный retrieval, LLM/extractive генерация
datagen/generator.py      симулятор возвратов по таксономии Zhang et al. (2023)
training/train_v6_1.py    актуальное обучение v6.1 (rolling OOF, калибровка, ensemble, policy, seeds, ablation)
training/train_v6.py, train_v5.py  предыдущие итерации
models/v6.1/              manifest.json (SHA-256), metadata_v6.1.json, policy_v6.1.json, catboost/mlp/logreg,
                          калибраторы, encoder/scaler/anomaly
models/v6/, models/v5/, models/*.onnx  предыдущие/legacy артефакты
seed_data.py              схема БД, миграции, генерация демо-данных, админ (bcrypt)
scripts/                  e2e_check.py, leakage_check.py, score_check.py, audit_datagen.py, skew_demo.py, rag_check.py, graph_diagnostics.py
tests/                    pytest: fraudcore, graph, leakage, manifest, training_v61, parity_schema, smoke, datagen, rag
docs/                     MODEL_CARD.md, MODEL_V6_1.md, MODEL_V6.md, MODEL_V5.md, REPORT.md, CODE_REVIEW.md,
                          REFERENCES.md, RAG.md, LEAKAGE_AUDIT.md, reports/experiment_v6_1.json
.github/workflows/ci.yml  CI: pytest + docker build
templates/, static/       веб-интерфейс (Go templates + CSS/JS)
other/                    qa.json (база знаний чата), rag_docs/*.md (документы для RAG), вспомогательные данные
```

---

## Безопасность (что уже сделано)

- Сессии: HMAC-подписанные `HttpOnly`-куки, bcrypt-проверка паролей, миграция legacy plaintext-хешей.
- Доступ: `client_id` берётся из сессии (`?client_id=` — только админу), админ-эндпоинты за `requireAdmin`.
- ML-сервис: internal-token middleware, CORS только для origin Go, whitelist имён моделей
  (защита от подмены пути/pickle-RCE), порт 8000 не публикуется наружу.
- Секреты БД — из переменных окружения (единый конфиг Go/Python/seed).
- Fail-safe при недоступности ML (REVIEW вместо автоматического одобрения).

Подробнее о найденных и исправленных уязвимостях и ограничениях: [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md),
[docs/REPORT.md](docs/REPORT.md).

---

## Проблема, которую решает система

Типичные проблемы возвратного фрода в e-commerce:
- прямые убытки от возвратов некачественных/несоответствующих заявленным причинам товаров,
  логистика возвратов, чарджбэки;
- ручная проверка каждого подозрительного возврата, субъективность и разрозненность данных;
- злоупотребления скидками первого заказа, массовые «примерки» (wardrobing), поддельные причины
  возврата, ночная активность, гео-аномалии;
- организованные группы, использующие одни и те же IP, устройства и телефоны;
- отсутствие превентивной защиты и накопления размеченных данных для обучения моделей.

FraudReturn Shield объединяет данные о клиентах, заказах, возвратах, сессиях, обращениях, отзывах
и чарджбэках в одной БД, скорит возвраты в реальном времени, объясняет решение и сохраняет решения
операторов для обратной связи. Количественные эффекты внедрения (снижение потерь, ROI) в этом
репозитории не измерялись — метрики качества модели на синтетических данных приведены выше.

---

## Документация

- [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md) — аудит исходного кода, найденные ошибки, роадмап
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — модельная карта v6.1 (назначение, данные, метрики, риски, эксплуатация)
- [docs/MODEL_V6_1.md](docs/MODEL_V6_1.md) — релиз v6.1: pipeline, policy, временной граф, результаты, DoD
- [docs/REPORT.md](docs/REPORT.md) — отчёт о проделанной работе
- [docs/MODEL_V6.md](docs/MODEL_V6.md) — модель v6: граф, архитектуры, калибровка, политика, идеи
- [docs/MODEL_V5.md](docs/MODEL_V5.md) — предыдущая итерация (честные данные, fraudcore)
- [docs/REFERENCES.md](docs/REFERENCES.md) — первоисточник таксономии и аудит генераторов
- [docs/RAG.md](docs/RAG.md) — RAG-вариант чат-ассистента: retrieval, генерация, LLM, ограничения
- [docs/LEAKAGE_AUDIT.md](docs/LEAKAGE_AUDIT.md) — аудит утечек в будущее и исправления
