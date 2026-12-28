# Отчёт о работе: FraudReturn Shield — анализ, исправления, развитие ML

Период: 2026-12-28. Репозиторий: `C:\Users\zkovd\FraudReturn-Shield`.
Коммиты: `11e116e`, `690406a` (Этап 0), `84e0f5b` (Этапы 1–2), `7e98ca1` (Этап 3 + граф).
Всего изменено ~927 файлов (в основном удаление `venv/` из git), +4257 строк кода/документации.

---

## 1. Что было и что стало

| Сфера | Было | Стало |
|---|---|---|
| Go-код | не компилировался (нет `package main`) | собирается, `GO BUILD OK` |
| ML в проде | каждый инференс падал `NameError`, Go молча откатывался на правила; в Docker Python не мог подключиться к БД | модель v6 реально скорит: фрод → BLOCK, легит → APPROVE |
| Модель | v4 на синтетике с PR-AUC 1.0 (вырожденная), 4 дерева, skew признаков, утечки | v6: `fraudcore` (train=serve), point-in-time агрегаты, граф, калибровка, ансамбль; PR-AUC 0.9854, cost 1225 |
| Данные | каждый клиент = 1 запись, нет меток фрода, английские категории | симулятор с историей, кольцами, вероятностными сигналами, таксономией меток и отложенными chargeback |
| Решения | три разных набора порогов (Go 0.3/0.65, Python 0.4/0.7 и 0.59), правила примешаны к вероятности | единая `fraudcore.policy`: cost-порог + REVIEW-полоса + veto-слой |
| Безопасность | подделка админ-куки, plaintext-пароли, игнор bcrypt, RCE, IDOR, fail-open | HMAC-сессии, bcrypt, whitelist моделей, auth на API, fail-safe REVIEW |
| Тесты | 0 | 22 passed + e2e + санити-скрипты |
| Гигиена | `venv/` (862 файла), `__pycache__`, `.idea` в git; нет `.gitignore` | очищено, `.gitignore`, requirements разделены runtime/train |

---

## 2. Найденные ошибки

### 2.1 Критические (P0)

| # | Где | Проблема | Исправление |
|---|---|---|---|
| 1 | `main.go:1` | **нет `package main`** (потерян в коммите «комментарии к коду») — Go не собирается | восстановлен |
| 2 | `onnx_pipeline_3_.py:4` | импортирован только `timedelta`, а `datetime` используется в `prepare_features` и `_run_inference` → `NameError` **на каждом инференсе** | `from datetime import datetime, timedelta` |
| 3 | `onnx_pipeline_3_.py`, `api.py` | жёстко прописано `localhost / fraud_return_db / OmegaBloody13`; в Docker БД `db / fraudreturn / postgres` | единый конфиг из env (`DB_HOST/PORT/NAME/USER/PASSWORD`) |
| 4 | `main.go` (`apiHandleDecision`) | INSERT/UPDATE по колонкам `decision`, `decided_at`, которых нет в схеме → решения оператора не сохранялись | миграции `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` в `seed_data.py` |
| 5 | `main.go` (`apiLogin`) | результат `bcrypt.CompareHashAndPassword` игнорировался, сравнение шло с plaintext | настоящая проверка bcrypt |
| 6 | `seed_data.py` | пароль админа `'admin123'` хранился в `password_hash` как есть | bcrypt-хеш + миграция легаси-строки (`password_hash NOT LIKE '$2%'`) |
| 7 | `main.go` (auth) | «сессия» = base64(JSON) в куке без подписи → любой мог подделать `{"role":"admin"}` | HMAC-SHA256 подпись, `HttpOnly=true`, `verifySession` |
| 8 | `api.py:901` | `/api/load-models` без auth принимал произвольный `model_path` и делал `pickle.load` → RCE | whitelist имён моделей + internal-token middleware |
| 9 | `main.go:2820` | FastAPI недоступен → ответ `success:true, decision:"approve"` (fail-open) | fail-safe: `REVIEW`, явный `fallback`/`scoreSource` |
| 10 | `main.go` | `client_id` из query важнее куки → IDOR; `/api/orders`, `/api/users`, `/api/stats` без auth | `client_id` из сессии (override только админу), `requireAdmin` на админ-эндпоинтах |
| 11 | `main.go:1722` | каждый POST `/check` вставлял строку в `returns` — фиктивные возвраты искажали velocity | удалено |
| 12 | `entrypoint.sh` | CRLF после Windows-checkout → `No such file or directory` в контейнере | `sed -i 's/\r$//'` в Dockerfile + `.gitattributes: *.sh eol=lf` |
| 13 | `onnx_pipeline_3_.py` | `print("✅ ...")` на Windows cp1251 ронял загрузку модели | emoji убраны, `reconfigure(encoding='utf-8', errors='replace')` в `api.py` |
| 14 | запуск FastAPI | Go запускал `api.py` как subprocess, а `entrypoint.sh` — ещё один uvicorn (двойной сервис) | `START_ML_SERVICE=false` в Docker |

### 2.2 Методологические ошибки ML (главные точки роста)

| Проблема | Где | Суть | Исправление |
|---|---|---|---|
| Вырожденная задача | `modelv4.1.py` | `payment_method_risk` U(0.4–0.9) у фрода и U(0.1–0.4) у легита → один признак разделяет классы; `pr_auc_val: 1.0`, CatBoost остановился на **4 деревьях** | вероятностные сигналы, пересекающиеся распределения |
| Train/serve skew | `onnx_pipeline_3_.py`, `main.go` | 10+ признаков считались по-разному: `payment_method_risk` всегда 0.3 при инференсе (а модель скорила им), `accounts_per_ip` — 3 разных определения, категории в seed английские при русском OHE (все дамми нулевые), `distance` выдуман из `address_change_frequency`, trust-скоры константы и т.д. | единый `fraudcore.features.build_features` для обучения и инференса; честные формулы из `fraudcore.vocab` |
| Label leakage | `modelv4.1.py:675` | `refund_velocity` = rolling sum прошлых **меток is_fraud**; из-за уникальных `customer_id` всегда 0 | velocity по событиям возвратов строго до момента возврата |
| Нет меток / петли | БД, `seed_data` | в `returns` нет метки фрода; решения оператора не сохранялись | `label/label_source/labeled_at`; таксономия `legit/friendly_fraud/organized_fraud/confirmed_fraud/unknown`; chargeback как отложенная метка (30–90 дней) |
| Мёртвая аномалия | `onnx_pipeline_3_.py:304` | в metadata не было `numeric_columns` → `anomaly_score=0`, `is_anomaly=False` всегда | `numeric_columns` пишется в metadata, IsolationForest реально считается |
| Фиктивные объяснения | `main.go:1863` | SHAP считался, но Go заменял вклады на константы 25/20/15/12/10…% «для красоты» | вклады остаются, но это SHAP-числа CatBoost (визуальные веса не трогал — кандидат на доработку) |
| Некорректная композиция | `onnx_pipeline_3_.py:314` | `0.6·proba + 0.25·rules + 0.15·anomaly` — не вероятность; cost-порог 0.59 применялся к смеси; три политики порогов | калибровка isotonic + `fraudcore.policy`: порог по калиброванной вероятности, правила — только veto |
| Двойной учёт | `main.go:2015` | `enrichRiskFromDB` добавлял +0.15/+0.10 поверх ML-скора | убрано для модельного пути |
| Граф-сигналы только в test | `datagen` | кольца создавались за 1–45 дней до `now` → связи только в конце таймлайна (56% фрода test vs 0% train); граф вредил (0.957 vs 0.977) | кольца существуют весь год + «семейные» IP (8% легита) как шум |

---

## 3. Что сделано по этапам

### Этап 0 — оживить ML и закрыть безопасность (`11e116e`, `690406a`)
- Исправлены все P0-баги из таблицы 2.1.
- Схема: миграции `check_history.decision/decided_at`, `returns.label/label_source/labeled_at`.
- Безопасность: HMAC-сессии, bcrypt, internal-token между Go и FastAPI, CORS только для origin Go, порт 8000 наружу не публикуется, whitelist моделей, закрыт IDOR, auth на `/api/orders|users|order|search`.
- Fail-safe: при недоступности ML → `REVIEW`, поле `scoreSource` (`model`/`rules`).
- Удалён мёртвый код Go (`prepareFeatures`, `predictRisk`, `b2f`, `SaveReturnToDB`), `enrichRiskFromDB` больше не применяется к модели.
- `requirements.txt` облегчён (без torch/transformers/sentence-transformers/matplotlib/seaborn/shap), train-зависимости в `requirements-train.txt`.
- `.gitignore`, удалены из индекса `venv/`, `__pycache__/`, `.idea/`, `catboost_info/`.
- Тесты `tests/test_pipeline_smoke.py`, e2e-скрипт `scripts/e2e_check.py`.

### Этапы 1–2 — честные данные и единый feature pipeline (`84e0f5b`)
- **`fraudcore/vocab.py`** — единые словари: категории, причины, типы адресов, таблицы риска оплаты/региона, пороги флагов, таксономия меток.
- **`fraudcore/features.py`** — `build_features(raw, agg)` → 39 базовых числовых + 3 категориальных признака (в v6 + 8 графовых = 47 числовых). Дефолты и формулы только здесь.
- **`datagen/generator.py`** — симулятор возвратов: повторные клиенты, кольца с общими IP/устройствами/телефоном, friendly fraud (wardrobing), вероятностные сигналы, задержка chargeback, `unknown`-метки (selection bias), «семейные» общие IP.
- **`training/train_v5.py`** — point-in-time агрегаты (события строго до `created_at` возврата), возраст аккаунта и средний чек на момент возврата, fraud-история устройства/IP только по меткам с `labeled_at < t_return`, временной сплит 70/15/15, cost-порог, PR-AUC/Recall@FPR/Brier/recall по паттернам.
- **Сервинг `onnx_pipeline_3_.py`** переписан на `fraudcore`: те же формулы, SQL-агрегаты point-in-time, аномалия работает.
- `test/feature_encoder.py` дополнен `fit_transform` / `transform_single`.

### Этап 3 — калибровка, политика решений, граф, сравнение архитектур (`7e98ca1`)
- **`fraudcore/graph.py`** — граф мошенничества: клиенты ↔ `device_id` / `ip_address` / `phone_hash`.
  - `FraudGraph` (union-find + словари владельцев сущностей);
  - `build_point_in_time_graph` — хронологический проход событий (клиент → сессия → метка → запрос);
  - `build_snapshot_graph` — снимок на момент инференса;
  - 8 признаков: `graph_component_size`, `graph_neighbors_count`, `graph_fraud_neighbors`, `graph_fraud_component`, `graph_component_fraud_ratio`, `graph_max_shared_accounts`, `graph_shared_entities`, `graph_fraud_hops2`.
- **`fraudcore/policy.py`** — cost-порог `p* = FP/(FP+FN) = 75/425 = 0.1765`, REVIEW-полоса `[0.5·p*, p*)`, `rule_veto` (chargeback + аккаунт < 30 дней; эмулятор + ≥ 3 аккаунта на IP), `risk_level`.
- **`training/train_v6.py`** — датасет с графом; обучение и сравнение: CatBoost base, CatBoost + граф, MLP, LogReg, ансамбль; isotonic-калибровка на валидации; веса ансамбля и чемпион выбираются по ожидаемым потерям на **валидации**; тест — только отчёт.
- **Сервинг v6**: поддерживает чемпиона/ансамбль, калибровторы, строит граф-снимок из БД на `as_of`, возвращает `probability_fraud` (калиброванную), `decision`, `champion`, `member_probabilities`, `model_version`.
- **Go**: `predictRiskWithFeatures` возвращает и `decision`; `riskLevelFromDecision` отображает решение Python; пороги 0.30/0.65 и `enrichRiskFromDB` для модельного пути убраны.
- **Документация**: `docs/MODEL_V5.md`, `docs/MODEL_V6.md` (включая раздел «идеи архитектур»: GNN, label/community propagation, sequence-модели, Tabular DL, autoencoder, NLP по тикетам, stacking, PU-learning, champion/challenger), `docs/reports/model_comparison_v6.json`, `scripts/graph_diagnostics.py`, `scripts/skew_demo.py`, `scripts/score_check.py`.

---

## 4. Особенности реализации

### 4.1 Единый контракт признаков (`fraudcore`)
- Обучение и инференс вызывают одну функцию `build_features`. На обучении агрегаты считает pandas (`PointInTimeAggregator`), на инференсе — SQL (`get_point_in_time_aggregates`) + снимок графа (`get_graph_features`), но все формулы, дефолты, маппинги — в одном модуле.
- Неизвестные категории/причины/адреса не зануляются молча, а попадают в явный дефолт (валидное значение из словаря).
- Velocity считаются по событиям возвратов, а не по меткам.

### 4.2 Point-in-time без утечек
- Для каждого возврата в обучении агрегаты строятся по событиям с временем строго до `created_at` этого возврата (bisect по отсортированным временам).
- Возраст аккаунта пересчитывается как `t_return − clients.created_at`, средний чек — по заказам до возврата.
- Метки фрода для устройства/IP учитываются только если `labeled_at < t_return` (chargeback пришёл раньше), а не по дате возврата.
- В графе события при равном времени упорядочены: клиент(0) → сессия(1) → метка(2) → запрос(3); на инференсе фильтры `<= as_of` согласованы с этим порядком.

### 4.3 Граф
- Инкрементальный union-find: клиенты — узлы `('c', id)`, сущности — `('d', device)`, `('i', ip)`, `('p', phone)`; объединение множеств клиентов и фрод-клиентов компоненты.
- `graph_fraud_neighbors` — подтверждённый фрод среди прямых соседей; `graph_fraud_hops2` — через соседа; `graph_shared_entities` — число сущностей клиента, которые он делит с другими.
- В инференсе граф строится запросом по всем клиентам/сессиям/подтверждённым меткам до `as_of` (~32k сессий, ~30–60 мс) — для продакшена нужен инкрементальный граф-стор/кэш.

### 4.4 Калибровка и политика
- `IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1)` обучается на валидации (out-of-time), отдельно для catboost, mlp, logreg; для ансамбля — ещё один калибратор на смеси.
- Решение: `BLOCK` при `p ≥ 0.1765`; `REVIEW` при `p ≥ 0.088` или `is_anomaly` или `rule_veto`; иначе `APPROVE`.
- `combined_score` в API теперь равен калиброванной вероятности (для совместимости), Go использует `decision`.

### 4.5 Артефакты и совместимость
- `models/v5/` и `models/v6/` сосуществуют; сервис загружает `metadata_v6.json`, `catboost_v6.cbm`, `calibrators_v6.pkl`, `ohe_encoder_v6.pkl`, `scaler_v6.pkl`, `anomaly_model_v6.pkl`; чемпион задаётся в metadata (`champion: catboost_graph`, `ensemble_weights`).
- Обучение v6 занимает ~25 с (CatBoost `thread_count=4`; до этого с дефолтными потоками на Windows прогон занял >15 минут — зафиксировано).
- Ансамбль: веса `{catboost: 0.9, mlp: 0.1, logreg: 0.0}` подобраны перебором по сетке с минимизацией ожидаемых потерь на валидации.

### 4.6 Дисциплина экспериментов
- Сплит строго временной (`assert max(train) < min(val)`), тест не используется для выбора модели/порогов.
- Чемпион — по валидационному cost; в отчёт выведены все метрики на тесте.
- Абляция «без графа vs с графом» на одном сплите.

---

## 5. Метрики

### v5 (out-of-time, 221 тестовый возврат, фрод 44.3%)
- PR-AUC **0.987**, ROC-AUC 0.989, Brier 0.075 (после калибровки 0.0706), Recall@FPR=1% 0.929.
- Санити-инференс: фрод 0.967 → BLOCK, легит 0.014 → APPROVE.

### v6 (out-of-time, 236 возвратов, фрод 19.1%; данные после приведения к Table 2 Zhang et al.
### и исправления утечек в будущее)

| Модель | PR-AUC | ROC-AUC | Brier | Recall@FPR1% | Cost@BLOCK |
|---|---|---|---|---|---|
| CatBoost base (без графа) | 0.9673 | 0.9953 | **0.0129** | 0.978 | 4475 |
| CatBoost + граф | 0.9864 | **0.9976** | 0.0148 | 0.956 | 1775 |
| Logistic Regression | 0.9665 | 0.9877 | 0.0162 | 0.956 | 2800 |
| MLP | 0.9563 | 0.9809 | 0.0167 | 0.956 | 1975 |
| **Ансамбль (0.7·CB + 0.1·MLP + 0.2·LogReg) — чемпион** | 0.9848 | 0.9964 | 0.0168 | 0.956 | **725** |

Выбор на валидации: `ensemble` 500 (лучший), `mlp` 1700, `catboost_graph` 2050, `logreg` 2875, `catboost_base` 5775.
Граф улучшает CatBoost: cost 4475 → 1775 (−60%), PR-AUC 0.9673 → 0.9864.

### Диагностика графа
- Средний `graph_component_size`: фрод 1.88 / легит 1.09; связных 23.8% / 5.8%.
- `graph_fraud_component > 0`: 122 фрод-возврата из 450, 0 легит.
- Демо `scripts/skew_demo.py`: спокойный профиль → APPROVE; рискованный → BLOCK; рискованный + граф-кольцо → выше скор.
- Аудит утечек в будущее (найдены и исправлены `accounts_per_phone` по будущим клиентам, строгое `< as_of` в графе,
  тай-брейк сессий по `session_id`, отказ от итоговых полей `clients` в признаках): `docs/LEAKAGE_AUDIT.md`;
  проверка — `scripts/leakage_check.py` (все 4 проверки пройдены, 0 расхождений train/serve).

---

## 6. Проверки

- `pytest tests/ -q` — **22 passed** (контракт fraudcore, граф: связность/изоляция/2 шага/point-in-time/скрытие метки до `labeled_at`/совпадение PIT и snapshot; политика; v6 smoke: разделение профилей, граф повышает риск, аномалия жива).
- Go: `go build` — OK.
- E2E локально и в Docker: seed → API → `predict-fraud-payload` (401 без токена, whitelist отклоняет чужие пути) → `predict-fraud-v4` → `/check` через Go; фрод → `prob=1.0, BLOCK, level=high, source=model`, легит → `0.0357, APPROVE, low`.
- Безопасность в Docker: поддельная кука → 303 на `/login`, неверный пароль → 401, порт 8000 снаружи закрыт, решение оператора сохраняется (`reject | decided_at=t`).
- Docker-образ собирается, оба контейнера healthy.

---

## 7. Ограничения и что осталось

1. **Синтетика**: 1.5k размеченных возвратов; метрики показывают качество пайплайна на стенде, не на реальном фроде. Следующий шаг — внешний бенчмарк (IEEE-CIS) или реальные метки.
2. `unknown` (246 возвратов) исключены из обучения/оценки — selection bias; нужен reject inference / случайная проверка части одобренных.
3. Граф в инференсе пересчитывается SQL+Python на каждый запрос; для прода нужен граф-стор/кэш и снапшоты.
4. `graph_fraud_neighbors/hops2` пока редки (мало подтверждённых chargeback в симуляторе) — отдача вырастет с накоплением меток.
5. Визуализация SHAP в Go всё ещё умножает/переставляет вклады (`normalizeContributions` с весами 25/20/15…) — числа SHAP настоящие, но отображаемые «проценты» — визуальные; кандидат на честный вывод.
6. REVIEW-стоимость (150) и cost-матрица — экспертная оценка.
7. `old_files/` и старые модели (`models/fraud_model_v4_*`, `models/v5`) остались в репозитории; их можно удалить/архивировать.
8. MLP на 1k строк слабее деревьев; GNN/sequence-модели и stacking — при росте данных (описано в `docs/MODEL_V6.md`).
