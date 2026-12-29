# FraudReturn Shield: факты о системе (v6.1)

## Модель и признаки
Актуальная модель — v6.1 (артефакты в каталоге models/v6.1, манифест manifest.json с SHA-256 всех файлов,
метаданные metadata_v6.1.json, политика policy_v6.1.json). Признаки считает единый модуль fraudcore:
39 базовых числовых, 18 графовых (8 базовых + 10 временных) и 3 категориальных признака
(79 колонок после one-hot кодирования). Кандидаты на роль модели: CatBoost, нейросеть MLP и
логистическая регрессия, а также ансамбль. При обучении используется временная схема: тест — последние
15 процентов возвратов, остальное делится на 5 временных блоков; калибровка настраивается на ранних
out-of-fold прогнозах, веса ансамбля — на отдельном блоке, пороги и чемпион — на следующем блоке.
На текущих данных чемпион — MLP. Калибровка вероятностей: сравниваются isotonic, Platt и beta;
для MLP выбрана Platt, для CatBoost — beta, для логистической регрессии — isotonic.
При загрузке API проверяет manifest и SHA-256; при неполном наборе артефактов запуск блокируется.

## Политика решений
Стоимость ошибок: FP_COST = 75 (ошибочно заблокировать легитимный возврат), FN_COST = 350
(пропустить фрод), REVIEW_COST = 25 (ручная проверка), CATCH_RATE = 0.8 (вероятность выявить фрод
на проверке), FRICTION = 0. Ожидаемая стоимость действий при калиброванной вероятности p:
APPROVE = p * 350; BLOCK = (1 - p) * 75; REVIEW = 25 + p * 0.2 * 350.
Аналитические пороги: REVIEW с 0.0893, BLOCK с 0.3448. Подобранные на policy validation пороги:
REVIEW при p >= 0.10, BLOCK при p >= 0.40. Решение REVIEW также выносится при аномалии IsolationForest,
срабатывании rule-veto (chargeback и возраст аккаунта меньше 30 дней; эмулятор и три и более аккаунта
на одном IP) или при недоступности графа (graph_available = false, режим degraded, авто-одобрение запрещено).

## Граф мошенничества
Граф связывает клиентов через общие device_id, ip_address и phone_hash. Восемнадцать графовых признаков:
восемь базовых (graph_component_size, graph_neighbors_count, graph_fraud_neighbors, graph_fraud_component,
graph_component_fraud_ratio, graph_max_shared_accounts, graph_shared_entities, graph_fraud_hops2)
и десять временных: shared_device_24h, shared_device_7d, shared_device_30d, shared_ip_1h, shared_ip_24h,
shared_ip_7d, device_reuse_count, ip_reuse_count, last_shared_event_days, graph_available.
Все агрегаты point-in-time и строго до момента возврата: события с тем же временем не учитываются,
подтверждённый фрод учитывается только если метка labeled_at наступила раньше возврата.

## Типы фрода (Zhang et al., 2023)
Таксономия основана на статье Zhang, D., Frei, R., Senyo, P. K., Bayer, S., Gerding, E.,
Wills, G. B., & Beck, A. (2023). Understanding fraudulent returns and mitigation strategies
in multichannel retailing. Journal of Retailing and Consumer Services, 70, 103145.
DOI: 10.1016/j.jretconser.2022.103145.
В Table 2 статьи десять типов: wardrobing, price arbitrage (включая bricking),
shipping-related fraud, returning stolen merchandise (включая receipt fraud), employee returns fraud,
payment refund fraud (включая chargeback fraud), multi-channel refund fraud, discount fraud,
damage fraud, points fraud. В генераторе datagen моделируются 9 клиентских типов;
employee returns fraud (внутренний фрод сотрудников) не моделируется.

## Метрики модели v6.1
Независимый out-of-time тест: 236 возвратов, доля фрода 19.1 процента, синтетические данные.
CatBoost: PR-AUC 0.9919, ROC-AUC 0.9978, Brier 0.0158, ECE 0.0418.
MLP (чемпион по policy validation): PR-AUC 0.9783, ROC-AUC 0.9934, Brier 0.0293, ECE 0.0325.
Логистическая регрессия: PR-AUC 0.9749, ROC-AUC 0.9930, Brier 0.0230, ECE 0.0268.
Политика чемпиона на тесте: APPROVE 166, REVIEW 22, BLOCK 48; precision@BLOCK 0.875;
recall по фроду 0.933; ожидаемая стоимость 3.79 за кейс; доля REVIEW 9.3 процента.
По пяти seeds: PR-AUC 0.959 плюс-минус 0.047, ROC-AUC 0.987, Brier 0.026, ожидаемая стоимость 3.58.
Ablation графа на CatBoost: без графа PR-AUC 0.9915 и стоимость 2.89; старый граф 0.9930 и 5.87;
временной граф 0.9914 и 4.94 — польза графа для стоимости на текущих синтетических данных не подтверждена.
Аномалия и rule-veto на этом тесте повышают ожидаемую стоимость (консервативная эскалация в REVIEW).

## Безопасность
Сессии — HMAC-подписанные HttpOnly-куки, пароли хранятся как bcrypt-хеши.
FastAPI защищён internal-token заголовком X-Internal-Token; порт 8000 наружу не публикуется.
Загрузка моделей разрешена только по whitelist имён файлов. Артефакты модели проверяются по manifest и SHA-256.
При недоступности ML-сервиса возврат не одобряется автоматически: решение REVIEW.

## Данные и метки
Таблица returns содержит поля label (legit, friendly_fraud, organized_fraud, confirmed_fraud, unknown),
label_source, labeled_at и fraud_pattern. Chargeback приходит через 30–90 дней после возврата
и переводит метку в confirmed_fraud.
