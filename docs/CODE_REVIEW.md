# FraudReturn Shield — код-ревью и точки роста

> **Статус (2026-12-28):** Этап 0 выполнен (ML-путь оживлён, безопасность закрыта, тесты есть).
> Этапы 1–2 выполнены: честный генератор `datagen/`, единый `fraudcore/`, модель v5 с честными
> метриками (`docs/MODEL_V5.md`, PR-AUC 0.987 out-of-time).
> Этап 3 и графовый слой выполнены: `fraudcore/graph.py` (point-in-time граф по общим устройствам/IP/телефонам),
> `fraudcore/policy.py` (cost-порог + REVIEW-полоса), изотоническая калибровка, сравнение архитектур
> CatBoost(+граф)/MLP/LogReg/ансамбль — `docs/MODEL_V6.md`.
> Аудит синтетических данных: `docs/REFERENCES.md` (таксономия Zhang et al. 2023, Table 2; 9 из 10
> клиентских типов в `datagen/generator.py`). Аудит утечек в будущее: `docs/LEAKAGE_AUDIT.md`
> (исправлены accounts_per_phone, строгое `< as_of` в графе, тай-брейк сессий, fallback на clients totals).
> После всех исправлений чемпион по валидации — ансамбль 0.7·CatBoost + 0.1·MLP + 0.2·LogReg
> (val cost 500; test cost 725); CatBoost+граф: test cost 1775 против 4475 без графа.
> Далее: GNN/sequence-модели, NLP-детектор угроз, drift-мониторинг, shadow-режим.

Дата: 2026-12-28. Проанализированы: `main.go` (~3300 строк), `api.py`, `onnx_pipeline_3_.py`,
`models/modelv4.1.py`, `seed_data.py`, `test/feature_encoder.py`, `dockerfile`, `docker-compose.yml`,
`models/metadata_v4_27patterns.json`, схема БД.

## 0. Архитектура как есть

```
Браузер → Go (net/http, :8083) → FastAPI (uvicorn, :8000) → CatBoost .cbm + IsolationForest (pickle)
                ↓                        ↓
             PostgreSQL ←───────────────┘
Go сам запускает api.py как subprocess (startFastAPIService).
```

- Go: веб-UI, авторизация, CRUD, «обогащение» признаков из БД, rule-based fallback.
- Python: инференс v4 (CatBoost native, не ONNX!), эвристики, SHAP, чат (BM25 + BERT-эмбеддинги).
- Обучение: `models/modelv4.1.py` на синтетическом генераторе (150k транзакций, 26 паттернов).

---

## 1. ГЛАВНОЕ: ML-модель в проде фактически не работает

Цепочка доказательств (всё проверяемо):

1. **`onnx_pipeline_3_.py:4`** — импортирован только `timedelta`, а `datetime` используется
   безусловно в `prepare_features` (строки 146, 161) и `_run_inference` (строка 330).
   Проверено AST-анализом: `datetime` не импортирован на уровне модуля.
   → **каждый** вызов инференса падает с `NameError: name 'datetime' is not defined`.
2. `api.py:287` ловит исключение и возвращает `success: False`.
3. `main.go:1794-1798` (`calculateRisk`) при ошибке молча переключается на
   `calculateRiskFallback` — ручные правила.
4. Даже если починить импорт: в Docker Python подключается к `localhost:5432/fraud_return_db`
   с паролем `OmegaBloody13` (`onnx_pipeline_3_.py:23-29`, `api.py:738-744`), а compose поднимает
   `db:5432/fraudreturn` с паролем `postgres`. Go читает env корректно, Python — нет.
   → второй независимый блокер того же пути.

**Итог:** демо «работает», но все скоры в UI — это эвристики из `calculateRiskFallback`
+ `enrichRiskFromDB`, а не ML. Заявленные в README «>90% точность ML-модели v4» к работающему
приложению отношения не имеют.

Починка: `from datetime import datetime, timedelta` + единый конфиг БД из env для Python.
После этого обязательно проверить путь end-to-end тестом.

---

## 2. Критические баги (P0)

| # | Где | Что |
|---|-----|-----|
| 0 | `main.go:1` | **Отсутствует `package main`** (потерян в коммите «комментарии к коду») — Go-код не компилируется, docker-сборка падает. Исправлено |
| 1 | `onnx_pipeline_3_.py:4,146,161,330` | `datetime` не импортирован → NameError на каждом инференсе (см. выше) |
| 2 | `onnx_pipeline_3_.py:23-29`, `api.py` (3 места) | Хардкод `localhost/fraud_return_db/OmegaBloody13` вместо env; в Docker не соединится |
| 3 | `main.go:3009-3019` vs `seed_data.py:157-168` | `apiHandleDecision` пишет в колонки `decision`, `decided_at`, которых **нет в схеме** (нет ни одной миграции). Решения оператора не сохраняются → петля обратной связи разорвана |
| 4 | `main.go:2513-2514` | `bcrypt.CompareHashAndPassword(...)` — результат игнорируется; ниже сравнение `passwordHash != req.Password` в открытом виде. bcrypt — декорация |
| 5 | `seed_data.py:403-407` | Пароль админа хранится plaintext (`'admin123'` в колонке `password_hash`) |
| 6 | `main.go:2520-2527, 268-291` | «Сессия» = base64(JSON) в куке **без подписи**, `HttpOnly=false`. Любой может подделать `{"id":1,"role":"admin"}` и стать админом |
| 7 | `api.py:901-910` | `/api/load-models` без авторизации принимает произвольный `model_path` и грузит pickle/joblib → **RCE** через вредоносный pickle-файл |
| 8 | `main.go:2820-2832` | FastAPI недоступен → ответ `success:true, decision:"approve", score:0.25`. **Fail-open**: антифрод молча одобряет всё при падении ML |
| 9 | `main.go:233-264, 2561-2571` | `client_id` из query-параметра важнее куки → IDOR: любой авторизованный читает чужие заказы/возвраты. `/api/orders`, `/api/users`, `/api/stats` вообще без auth |
| 10 | `main.go:1721-1723` | Каждый POST `/check` создаёт новую запись в `returns` (`SaveReturnToDB`) — таблица возвратов засоряется тестовыми проверками, velocity-признаки завышаются |

## 3. Методология детекции фрода — главные точки роста

### 3.1. Данные: модель учит правила генератора, а не фрод
- Обучение только на синтетике (`FraudDataGenerator`). В генераторе
  `payment_method_risk` и `shipping_region_risk` для фрода рисуются из U(0.4, 0.9),
  для легита — U(0.1, 0.4). **Один признак идеально разделяет классы** → `pr_auc_val: 1.0`
  в метадате. Это не качество модели, это маркер вырожденной задачи.
- В БД **нет ground truth**: у `returns` нет метки подтверждённого фрода. Измерить реальное
  качество и переобучиться не на чем.
- Что изучать: *label taxonomy* (first-party/friendly fraud vs организованное мошенничество),
  задержка меток (chargeback приходит через 30–90 дней), selection bias (видим только то,
  что пропустили/проверили), reject inference.

### 3.2. Train/serve skew — семантика признаков расходится
| Признак | При обучении | При инференсе |
|---|---|---|
| `payment_method_risk` | U(0.4,0.9) у фрода — сильнейший сигнал | **всегда дефолт 0.3** (`onnx_pipeline_3_.py:182`); ни Go, ни API его не передают |
| `accounts_per_ip` | nunique клиентов на ip_prefix (~58 у всех — шум, т.к. каждый клиент уникален) | `get_ip_device_stats`: число **уникальных IP клиента** (перевёрнутая семантика!); в Go `EnrichFromDB:2659` — `address_change_frequency + 1` |
| `refund_velocity_7d/30d` | rolling sum **прошлых меток is_fraud** (`modelv4.1.py:675-678`); из-за уникальных customer_id всегда NaN→0 | реальные counts возвратов из БД |
| `distance_from_registration_city` | 50–1000 км у фрода | в Go: `addrFreq * 100` (`main.go:2684`) — выдумано из частоты смены адреса |
| `device_trust_score`, `ip_trust_score` | случайные U(0.7,1.0) | константы 0.9 в Python; в Go `1 - returnRate*0.5` |
| `support_ticket_count_30d` | тикеты поддержки | в Go: count возвратов с tags_removed/missing_components (`main.go:2653`) |
| `review_count_30d` | отзывы | в Go: `TotalOrders / 3` (`main.go:2708`) |
| `category`, `claimed_reason` | русские значения («Одежда», «Брак») | seed генерит **английские** ('Clothing', 'Defective') → все OHE-дамми нулевые |
| `delivery_address_type` | home/office/pickup_point | seed: home/office/**pickup/post_office** |
| `region_risk_score` | 0.1–0.9 | seed: random 0–**9.99** |

Вывод: даже после починки импорта модель будет скорить мусор. Нужен **единый feature pipeline**
(одни и те же функции/определения для train и serve) + контракт признаков (имя, тип, диапазон,
источник, дефолт) и тесты на консистентность.

### 3.3. Утечки и валидация
- `refund_velocity` из прошлых `is_fraud` — это label leakage по построению (в проде такой
  признак считается иначе). Прошлые *подтверждённые* метки использовать можно, но определение
  должно совпадать.
- Каждый сэмпл = новый customer_id → все groupby-фичи (cum_returns, velocity, accounts_per_ip)
  вырождаются. Генератор должен создавать **повторных клиентов с историей**.
- Временной сплит 70/15/15 есть (это плюс), но нужен ещё group-split по клиентам и
  out-of-time тест на «новых» паттернах.
- Что изучать: time-based CV, group leakage, target encoding с out-of-fold, leakage audit.

### 3.4. Композиция скоров ломает калибровку
- `combined_score = 0.6*proba + 0.25*rule_score + 0.15*anomaly_risk`
  (`onnx_pipeline_3_.py:314`). Смесь вероятности и эвристик — **не вероятность**.
- Порог `optimal_threshold=0.59` оптимизирован по cost-матрице (fp=75, fn=350) **для proba**,
  а применяется к combined. Три разные политики решений: Go 0.30/0.65, api.py 0.4/0.7,
  Python 0.59/0.472.
- `enrichRiskFromDB` (`main.go:2015`) накидывает +0.15/+0.10/... поверх ML — двойной учёт
  (модель уже видит return_rate и account_age).
- Что изучать: калибровка (Platt/isotonic, reliability diagram, Brier), cost-sensitive decision
  theory (порог = fp_cost/(fp_cost+fn_cost) для калиброванной вероятности), единый decision
  service, review-полоса как отдельное решение с собственной стоимостью.

### 3.5. Аномалия-ветка мертва
- В метадате нет `numeric_columns` → `onnx_pipeline_3_.py:304` всегда False →
  `anomaly_score=0.0`, `is_anomaly=False` **всегда**. IsolationForest загружен, но не используется.
- В трейне scaler обучен на всех numeric-колонках (включая OHE-дамми), в инференсе другой набор.
- Что изучать: зачем anomaly detection рядом с supervised (новые паттерны), как правильно
  нормировать score_samples, contamination vs реальный fraud rate.

### 3.6. Объяснения фиктивные
- CatBoost честно считает SHAP (`onnx_pipeline_3_.py:282-300`), но Go
  `normalizeContributions` (`main.go:1863-1871`) **заменяет реальные вклады на константы**
  25/20/15/12/10...% для красоты. Оператор видит выдуманные проценты.
- Что изучать: SHAP для деревьев, monotonic constraints, reason codes для операторов,
  adverse action reasons (требования к объяснимости в финтехе).

### 3.7. Нет петли обучения и мониторинга
- Решения оператора не сохраняются (баг #3), меток фрода нет, переобучения нет,
  дрейф не мониторится, champion/challenger нет.
- Что изучать: feedback loop design, delayed labels, PSI/KS drift monitoring, shadow mode,
  champion/challenger, model registry, retraining triggers.

---

## 4. Безопасность (сводка)

1. Подделка админ-куки (base64 без подписи) — **полный обход авторизации**.
2. Plaintext-пароли + игнор bcrypt.
3. Хардкод прод-пароля БД в git (`OmegaBloody13`) — ротировать, вычистить историю (git filter-repo/BFG).
4. `/api/load-models` без auth + pickle = RCE. Убрать эндпоинт или whitelist путей + auth.
5. IDOR через `?client_id=`, публичные `/api/users`, `/api/orders`, `/api/stats`.
6. FastAPI CORS `allow_origins=["*"]` + `allow_credentials=True` (api.py:692-698) — несовместимая
   и опасная пара; весь FastAPI порт 8000 проброшен наружу без auth.
7. Кука `HttpOnly=false` → кража через XSS.
8. `get_client_history`: f-string SQL с INTERVAL (`onnx_pipeline_3_.py:82`) — параметризовать.

## 5. Инженерная гигиена

- В git закоммичены `venv/` (862 файла), `__pycache__/`, `.idea/`, `old_files/`; нет `.gitignore`.
- `main.go` — 3300-строчный монолит (handlers + SQL + бизнес-логика + шаблоны).
- Мёртвый код: `prepareFeatures`/`predictRisk`/`pythonModelLoaded` в Go (48 нормализованных
  признаков не соответствуют ни одной модели), дубль `_generate_fraud_transaction` вне класса
  в `modelv4.1.py:35-262`, legacy-ветки в api.py.
- «OnnxFraudService» грузит CatBoost .cbm, ONNX не используется; legacy ONNX-путь ждёт 48
  признаков, а v4-модель — 63 OHE.
- `test/` — не тесты, а генераторы данных. Тестов нет вообще, CI нет.
- requirements.txt тянет torch+transformers+sentence-transformers ради BM25-чата — тяжёлый образ.
- Новое соединение с БД на каждый запрос в api.py (нет пула); ThreadPoolExecutor(4) общий для
  инференса/чата/загрузки моделей.
- README обещает «27 паттернов» (в генераторе 26), «>90% точность», «снижение потерь 60–80%» —
  ничем не подтверждено; для антифрод-продукта такие заявления без метрик — красный флаг.

---

## 6. Роадмап: учимся детекции фрода и применяем к проекту

### Этап 0 — Заставить ML реально работать (1–2 дня)
- [ ] `from datetime import datetime, timedelta` в onnx_pipeline_3_.py
- [ ] Конфиг БД Python из env (как в seed_data.py), единый на весь проект
- [ ] Миграция: `decision`, `decided_at` в check_history (и метка `label` в returns)
- [ ] Смоук-тест end-to-end: POST /check → ответ содержит `probability_fraud` от модели,
      а не fallback (логировать источник скора: `model` vs `rules`)
- **Темы:** train/serve consistency, smoke tests для ML-сервисов.

### Этап 1 — Честные данные и метки (неделя)
- [ ] Генератор с повторными клиентами, историями, сессиями; русские категории/причины как в модели
- [ ] Убрать label leakage (velocity из событий, не из is_fraud)
- [ ] Таксономия меток в БД: `confirmed_fraud / friendly_fraud / legit / unknown`, источник метки
      (оператор, chargeback), timestamp метки
- [ ] Петля: решение оператора → метка (после починки #3)
- [ ] Метрики: PR-AUC, Recall@FPR=1%, precision в review-полосе, cost curve; отчёт в README
- **Темы:** imbalanced learning, delayed labels, selection bias, cost-sensitive evaluation.

### Этап 2 — Единый feature pipeline (неделя)
- [ ] Один модуль признаков для train и serve (вынести из modelv4.1.py и onnx_pipeline_3_.py)
- [ ] Контракт признаков: имя/тип/диапазон/источник/дефолт + unit-тесты консистентности
- [ ] Честные device/IP-фичи из client_sessions (velocity по IP, аккаунты на устройство,
      новые устройства), а не константы и не addrFreq
- [ ] OHE: явный маппинг категорий, unknown-категории → отдельный бакет, алерт при unknown
- **Темы:** feature store lite, training-serving skew, feature contracts.

### Этап 3 — Калибровка и политика решений (неделя)
- [ ] Калибровка вероятности (isotonic/Platt на отложенной выборке), reliability diagram
- [ ] Единый decision-модуль: пороги из cost-матрицы в одном конфиге (Go/Python читают одно)
- [ ] Убрать двойной учёт enrichRiskFromDB; правила — отдельный слой veto/escalation, не примесь к proba
- [ ] Fail-safe: при недоступности ML → REVIEW, не APPROVE
- [ ] Реальные SHAP в UI вместо визуальных весов
- **Темы:** probability calibration, decision theory, explainability, reason codes.

### Этап 4 — Продвинутая детекция (2–4 недели, ядро роста знаний)
- [ ] Граф-признаки: связность аккаунтов по IP/устройству/телефону/адресу, компоненты связности,
     community detection (Louvain) против multi-accounting и device farming
- [ ] Поведенческие последовательности: burst-детекция, время между событиями, сессии
- [ ] NLP: реальная детекция угроз/юридических претензий в тикетах (сейчас флаги random в seed),
      similarity отзывов против review blackmail
- [ ] Anomaly-слой починить и использовать как отдельный сигнал «неизвестный паттерн» → REVIEW
- [ ] Симуляция adversarial: как мошенник обойдёт текущие правила (generator уже умеет паттерны)
- **Темы:** graph-based fraud detection, sequence modeling, NLP for fraud, adversarial robustness.

### Этап 5 — MLOps и эксплуатация (параллельно)
- [ ] Дрейф-мониторинг (PSI по признакам, доля REVIEW/BLOCK, распределение скоров)
- [ ] Shadow mode для новых моделей, champion/challenger
- [ ] Переобучение по расписанию/триггеру, версионирование моделей и метадаты
- [ ] Алерты на fail-open/fallback (сейчас тихий)
- **Темы:** concept drift, model monitoring, shadow deployment.

### Параллельно — безопасность (сразу, до всего остального)
- [ ] Подписанные сессии (HMAC/JWT) или серверные сессии; HttpOnly+Secure
- [ ] bcrypt по-настоящему; секреты из env; ротация утёкшего пароля; чистка git-истории
- [ ] Auth на FastAPI (хотя бы internal token), убрать /api/load-models с произвольным путём
- [ ] Закрыть IDOR: client_id только из сессии; auth на все /api/*
- [ ] .gitignore, удалить venv/__pycache__/.idea/old_files из git

## 7. Что читать/изучать по теме
- Калибровка и cost-sensitive decisions: sklearn calibration docs; «The Foundations of
  Cost-Sensitive Learning» (Elkan).
- Disbalanced classification: PR-AUC vs ROC-AUC при 1% фрода; стратификация.
- Graph fraud detection: обзоры по community detection в антифроде (Louvain/Label Propagation),
  фичи связности.
- Feedback loops и delayed labels в кредитном/платёжном фроде (reject inference, selection bias).
- Drift: PSI, KS-test, champion/challenger, shadow mode.
- Практика: IEEE-CIS Fraud Detection (Kaggle) — эталонный датасет с реальными метками,
  можно прогнать через свой пайплайн вместо синтетики.
