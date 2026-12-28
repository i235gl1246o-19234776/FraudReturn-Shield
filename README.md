# FraudReturn Shield

Система оценки риска мошеннических возвратов для e-commerce: Go-веб-интерфейс + Python ML-сервис
(FastAPI) + PostgreSQL. Скоринг возвратов в реальном времени, объяснение вклада признаков (SHAP),
единая cost-sensitive политика решений, граф мошенничества по общим устройствам/IP/телефонам,
чат-помощник по базе знаний.

> **Статус:** модели v6 (CatBoost+граф / MLP / LogReg / ансамбль), калибровка вероятностей и единая
> политика решений работают end-to-end. Все метрики получены на **синтетических данных** (симулятор).
> Подробный аудит кода и план развития: [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md),
> отчёт о работе: [docs/REPORT.md](docs/REPORT.md).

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
  │    ├─ graph.py         граф мошенничества (union-find, point-in-time)
  │    └─ policy.py        cost-порог, REVIEW-полоса, rule-veto
  ├─ onnx_pipeline_3_.py   инференс: CatBoost/MLP/LogReg + калибровка + SHAP + IsolationForest
  └─ чат: BM25 + BERT-эмбеддинги (Bert.onnx, tokenizers)
  │
  ▼
PostgreSQL (fraudreturn): clients, orders, returns (label, fraud_pattern), client_sessions,
support_tickets, product_reviews, chargebacks, check_history, user_accounts
```

Стек: Go 1.25, Python 3.11 (в Docker), FastAPI, CatBoost, scikit-learn, ONNX Runtime, PostgreSQL 15.

---

## Как работает скоринг

1. **Единый контракт признаков** (`fraudcore/features.py`): 39 базовых числовых + 8 графовых +
   3 категориальных признака. Обучение (`training/train_v6.py`) и инференс
   (`onnx_pipeline_3_.py`) вызывают одну и ту же функцию `build_features` — train/serve skew исключён.
2. **Point-in-time**: агрегаты (возвраты за 7/30 дней, заказы, чеки, тикеты, отзывы, чарджбэки)
   считаются строго до момента возврата; возраст аккаунта и средний чек пересчитываются на момент
   возврата; fraud-история устройства/IP — только по меткам с `labeled_at < t_return`.
3. **Граф мошенничества** (`fraudcore/graph.py`): клиенты связываются общими `device_id`,
   `ip_address`, `phone_hash`; признаки — размер компоненты, число соседей, фрод-соседи,
   фрод в компоненте, 2-й шаг и др. Для обучения — инкрементальный point-in-time проход событий,
   для инференса — снимок БД на `as_of`.
4. **Модели и ансамбль**: CatBoost (с графом / без), нейросеть MLP, логистическая регрессия.
   Чемпион и веса ансамбля выбираются на валидации по ожидаемым потерям (cost), тест — только отчёт.
   Калибровка вероятностей — изотоническая регрессия на валидации.
5. **Политика решений** (`fraudcore/policy.py`): `BLOCK` при `p >= FP/(FP+FN) = 0.1765`,
   `REVIEW` в полосе `[0.088, 0.1765)` или при аномалии/rule-veto, иначе `APPROVE`.
   Правила не примешиваются к вероятности — только эскалируют решение.
6. **Объяснения**: SHAP-вклады CatBoost возвращаются в API (`top_features`).
7. **Fail-safe**: если ML-сервис недоступен, Go не одобряет возврат автоматически,
   а возвращает `REVIEW` с `scoreSource: "rules"`.

### Метрики модели v6 (out-of-time test, 236 возвратов, фрод 19.1%)

| Модель | PR-AUC | ROC-AUC | Brier | Recall@FPR=1% | Expected cost@BLOCK |
|---|---|---|---|---|---|
| CatBoost base (без графа) | 0.9673 | 0.9953 | **0.0129** | 0.978 | 4475 |
| CatBoost + граф | 0.9864 | **0.9976** | 0.0148 | 0.956 | 1775 |
| Logistic Regression | 0.9665 | 0.9877 | 0.0162 | 0.956 | 2800 |
| MLP | 0.9563 | 0.9809 | 0.0167 | 0.956 | 1975 |
| **Ансамбль (0.7·CB + 0.1·MLP + 0.2·LogReg) — чемпион** | 0.9848 | 0.9964 | 0.0168 | 0.956 | **725** |

- Выбор на валидации: `ensemble` cost 500 (лучший), `mlp` 1700, `catboost_graph` 2050, `logreg` 2875, `catboost_base` 5775.
- Граф улучшает CatBoost: cost 4475 → 1775 (−60%), PR-AUC 0.9673 → 0.9864.
- Аудит утечек в будущее: [docs/LEAKAGE_AUDIT.md](docs/LEAKAGE_AUDIT.md) (исправлены `accounts_per_phone`,
  строгое `< as_of` в графе, тай-брейк сессий, fallback на итоговые поля клиента).
- Подробности, ограничения и идеи следующих архитектур (GNN, sequence-модели, NLP-детектор угроз,
  stacking, PU-learning): [docs/MODEL_V6.md](docs/MODEL_V6.md), предыдущая итерация: [docs/MODEL_V5.md](docs/MODEL_V5.md).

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
pytest tests/ -v                                         # 50 тестов
```

Тесты: `tests/test_fraudcore.py` (контракт признаков, политика), `tests/test_graph.py` (граф,
point-in-time, утечки меток), `tests/test_pipeline_smoke.py` (v6 инференс, калибровка, аномалия),
`tests/test_datagen.py` (таксономия и инварианты генератора), `tests/test_rag.py` (RAG: retrieval,
abstain, LLM-мок, источники), `tests/test_leakage.py` (утечки в будущее: point-in-time агрегаты,
граф, телефон, тай-брейк сессий). Интеграционная проверка утечек на БД: `python scripts/leakage_check.py`.

### Данные и переобучение модели

Нужен доступный PostgreSQL (например, `docker compose up -d db`, тогда `DB_PORT=5433`):

```bash
export DB_PORT=5433                                        # Windows: $env:DB_PORT='5433'
python -m datagen.generator --clients 1200 --seed 42 --wipe   # сгенерировать данные и метки
python seed_data.py                                            # миграции + админ (bcrypt)
python -m training.train_v6 --out models/v6                    # граф + CatBoost/MLP/LogReg/ансамбль
python scripts/e2e_check.py                                    # e2e ML-API (токен, whitelist, скоринг)
python scripts/score_check.py                                  # санити: фрод vs легит
python scripts/audit_datagen.py                                # аудит генераторов
python scripts/skew_demo.py                                    # демо: профили + граф + политика
```

`requirements.txt` — только runtime-зависимости; тяжёлые пакеты для обучения/экспериментов —
`requirements-train.txt`. Legacy-обучение v4: `models/modelv4.1.py` (оставлено для воспроизводимости,
актуальный пайплайн — `training/train_v6.py`).

---

## Структура проекта

```
main.go                   Go-сервер: UI, auth (HMAC-сессии, bcrypt), API, проксирование ML
api.py                    FastAPI: /api/predict-fraud-payload, /api/predict-fraud-v4, /api/chat, /health
onnx_pipeline_3_.py       инференс v6: модели + калибровка + SHAP + граф + policy
fraudcore/                единый feature pipeline: features.py, vocab.py, graph.py, policy.py
rag/service.py            RAG-ассистент: корпус QA+docs, гибридный retrieval, LLM/extractive генерация
datagen/generator.py      симулятор возвратов по таксономии Zhang et al. (2023)
training/train_v6.py      обучение и сравнение архитектур (CatBoost/MLP/LogReg/ансамбль)
training/train_v5.py      предыдущая итерация (общий fraudcore, калибровка)
models/v6/                артефакты актуальной модели + metadata_v6.json (метрики, чемпион, веса)
models/v5/, models/*.onnx legacy-артефакты
seed_data.py              схема БД, миграции, генерация демо-данных, админ (bcrypt)
scripts/                  e2e_check.py, score_check.py, audit_datagen.py, skew_demo.py, graph_diagnostics.py
tests/                    pytest: fraudcore, graph, policy, v6 smoke, datagen
docs/                     CODE_REVIEW.md, REPORT.md, MODEL_V5.md, MODEL_V6.md, REFERENCES.md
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
- [docs/REPORT.md](docs/REPORT.md) — отчёт о проделанной работе
- [docs/MODEL_V6.md](docs/MODEL_V6.md) — модель v6: граф, архитектуры, калибровка, политика, идеи
- [docs/MODEL_V5.md](docs/MODEL_V5.md) — предыдущая итерация (честные данные, fraudcore)
- [docs/REFERENCES.md](docs/REFERENCES.md) — первоисточник таксономии и аудит генераторов
- [docs/RAG.md](docs/RAG.md) — RAG-вариант чат-ассистента: retrieval, генерация, LLM, ограничения
- [docs/LEAKAGE_AUDIT.md](docs/LEAKAGE_AUDIT.md) — аудит утечек в будущее и исправления
