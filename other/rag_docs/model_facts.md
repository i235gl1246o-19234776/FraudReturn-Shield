# FraudReturn Shield: факты о системе

## Модель и признаки
Актуальная модель — v6 (артефакты в каталоге models/v6, метаданные в metadata_v6.json).
Признаки считает единый модуль fraudcore: 39 базовых числовых, 8 графовых и 3 категориальных признака.
Кандидаты на роль модели: CatBoost (без графа и с графом), нейросеть MLP и логистическая регрессия,
а также ансамбль. Чемпион и веса ансамбля выбираются на валидации по ожидаемым потерям (cost),
а тестовая выборка используется только для отчёта. На текущих данных чемпион по валидации — MLP.
Вероятности калибруются изотонической регрессией на валидации.

## Политика решений
Стоимость ошибок: FP_COST = 75 (ошибочно заблокировать легитимный возврат), FN_COST = 350
(пропустить фрод), REVIEW_COST = 150 (ручная проверка).
Порог блокировки для калиброванной вероятности: BLOCK при p >= 75 / (75 + 350) = 0.1765.
Полоса REVIEW: от 0.0882 до 0.1765. Решение REVIEW также выносится при аномалии IsolationForest
или срабатывании rule-veto: chargeback в истории и возраст аккаунта меньше 30 дней;
эмулятор и три и более аккаунта на одном IP. Ниже порога — APPROVE.

## Граф мошенничества
Граф связывает клиентов через общие device_id, ip_address и phone_hash (union-find компоненты).
Восемь графовых признаков: graph_component_size, graph_neighbors_count, graph_fraud_neighbors,
graph_fraud_component, graph_component_fraud_ratio, graph_max_shared_accounts,
graph_shared_entities, graph_fraud_hops2. Все агрегаты point-in-time: подтверждённый фрод
учитывается только если метка labeled_at наступила раньше момента возврата.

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

## Метрики модели v6
Оценка out-of-time на 236 тестовых возвратах (доля фрода 19.1%, синтетические данные):
ансамбль 0.7·CatBoost + 0.1·MLP + 0.2·LogReg (чемпион по валидации) — PR-AUC 0.9848,
ROC-AUC 0.9964, expected cost 725 (лучший на тесте);
CatBoost с графом — PR-AUC 0.9864, ROC-AUC 0.9976, expected cost 1775;
CatBoost без графа — PR-AUC 0.9673, expected cost 4475;
логистическая регрессия — PR-AUC 0.9665, Brier 0.0162;
MLP — PR-AUC 0.9563.
Граф улучшает CatBoost: expected cost снижается с 4475 до 1775.
Метрики получены после аудита утечек в будущее: accounts_per_phone считается только по клиентам,
зарегистрированным до возврата; граф и агрегаты используют строгое условие «до момента возврата».

## Безопасность
Сессии — HMAC-подписанные HttpOnly-куки, пароли хранятся как bcrypt-хеши.
FastAPI защищён internal-token заголовком X-Internal-Token; порт 8000 наружу не публикуется.
Загрузка моделей разрешена только по whitelist имён файлов.
При недоступности ML-сервиса возврат не одобряется автоматически: решение REVIEW.

## Данные и метки
Таблица returns содержит поля label (legit, friendly_fraud, organized_fraud, confirmed_fraud, unknown),
label_source, labeled_at и fraud_pattern. Chargeback приходит через 30–90 дней после возврата
и переводит метку в confirmed_fraud.
