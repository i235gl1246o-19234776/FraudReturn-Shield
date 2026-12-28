# Синтетические данные: первоисточник и соответствие таксономии

## Статья-первоисточник

> **Zhang, D., Frei, R., Senyo, P. K., Bayer, S., Gerding, E., Wills, G. B., & Beck, A. (2023).**
> Understanding fraudulent returns and mitigation strategies in multichannel retailing.
> *Journal of Retailing and Consumer Services*, **70**, 103145.
> DOI: [10.1016/j.jretconser.2022.103145](https://doi.org/10.1016/j.jretconser.2022.103145)
> (онлайн 27.09.2022; выпуск — 2023).

Открытые версии полного текста:
- ScienceDirect (open access): https://www.sciencedirect.com/science/article/pii/S0969698922002387
- Cardiff University ORCA (eprint 162997): https://orca.cardiff.ac.uk/id/eprint/162997/
- UAL Research Online (eprint 22280): https://ualresearchonline.arts.ac.uk/id/eprint/22280/

Метод статьи: 18 полуструктурированных интервью с ритейлерами и экспертами по борьбе с потерями
(Великобритания/США); кодирование кейсов → **10 типов возвратного фрода (Table 2)**, драйверы и
меры противодействия.

## 10 типов возвратного фрода по Table 2 статьи и их покрытие в проекте

| № | Тип в статье (Table 2) | Подтипы в статье | `fraud_pattern` в `datagen/generator.py` | Моделируется |
|---|---|---|---|---|
| 1 | Wardrobing | «staging» (съёмка контента с возвратом) | `wardrobing` | да |
| 2 | Price arbitrage | merchandise exchange, cross-retailer refund, **bricking**, price tag switching | `price_arbitrage` | да |
| 3 | Shipping-related fraud | не получен, недостача, late-discount, jiffy bag, lost in transit | `shipping_fraud` | да |
| 4 | Returning stolen merchandise | non-receipt returns fraud, **receipt fraud**, receipt switching | `returning_stolen_merchandise` | да |
| 5 | Employee returns fraud | возврат фейка сотрудником / сговор | — | **нет** (внутренний фрод сотрудников, не клиентский возврат) |
| 6 | Payment refund fraud | card fraud, stolen card, **chargeback fraud** | `payment_refund_fraud` | да (chargeback → отложенная метка `confirmed_fraud`) |
| 7 | Multi-channel refund fraud | мультиканальный возврат одного товара | `multi_channel_refund` | да |
| 8 | Discount fraud | возврат со скидкой по полной цене / BOGO | `discount_fraud` | да |
| 9 | Damage fraud | возврат повреждённого самим клиентом товара | `damage_fraud` | да |
| 10 | Points fraud | возврат после начисления баллов | `points_fraud` | да |

Итого: **9 из 10 типов** статьи моделируются явно (тип 5 — employee returns fraud — не входит
в клиентский returning-процесс; для него нужна роль сотрудника). В каждом `returns` пишется
`fraud_pattern` (миграция в `seed_data.py`).

## Сигналы паттернов в `datagen/generator.py` (`PATTERN_SIGNALS`)

Все сигналы вероятностные (пересекаются с легитимным поведением), никаких «идеальных» признаков:

| Паттерн | Причины возврата | Дней до возврата | Чек | Бирки сняты | Нет компонентов | Канал | P(chargeback) |
|---|---|---|---|---|---|---|---|
| wardrobing | Не подошёл размер, Передумал | 3–12 | 0.88 | **0.70** | 0.15 | pickup_point/courier/store | 0.10 |
| price_arbitrage | Брак, Не работает, Не тот товар | 1–4 | 0.55 | 0.35 | **0.70** | online/pickup_point | 0.30 |
| shipping_fraud | Не получил товар, Не пришёл товар | 0–3 | 0.35 | 0.15 | 0.10 | online | 0.35 |
| returning_stolen_merchandise | Потерял чек, Не тот товар, Не пришёл товар | 1–20 | **0.15** | 0.30 | 0.35 | store/pickup_point | 0.15 |
| payment_refund_fraud | Не получил товар, Брак, Не работает | 0–5 | 0.50 | 0.25 | 0.30 | online | **0.65** |
| multi_channel_refund | Проблема с доставкой, Не получил товар | 1–5 | 0.60 | 0.20 | 0.20 | все каналы | 0.25 |
| discount_fraud | Первый заказ, Нашел дешевле | 2–10 | 0.70 | 0.15 | 0.10 | online/pickup_point | 0.15 |
| damage_fraud | Брак, Испорченный товар | 3–20 | 0.80 | 0.45 | 0.40 | online/pickup_point | 0.15 |
| points_fraud | Передумал, Не подошёл размер | 2–15 | 0.30 | 0.25 | 0.10 | store | 0.10 |

Дополнительно:
- **friendly** (одиночный мошенник) и **ring** (организованная группа: общие IP/устройства/телефон) —
  доля каждого паттерна задана в `FRAUD_PATTERNS_BY_KIND`;
- часть фрода остаётся `label='unknown'` (35% friendly / 30% ring) — selection bias;
- `chargeback` через 30–90 дней переводит метку в `confirmed_fraud` с `labeled_at` (отложенная метка);
- легитимные клиенты дают «семейные» общие IP в 8% случаев — графовые признаки не идеальны.

## Что было исправлено в генераторах (аудит 2026-12-28)

### `models/modelv4.1.py` (legacy v4, оставлен для воспроизводимости)
До исправления:
1. Заголовок «12 паттернов Zhang et al. (2023)» не соответствовал статье: в Table 2 **10 типов**;
   из 12 им соответствуют 9 (wardrobing, price_arbitrage, shipping_fraud, receipt_fraud как подтип #4,
   employee_fraud, multi_channel_refund, discount_fraud, damage_fraud, points_fraud); `bricking` — подтип
   price arbitrage; `professional_refunder` — сервис-посредник (раздел 4.2.6), не тип; `multi_accounting`
   в статье отсутствует. Не были представлены payment refund fraud (card/chargeback, #6),
   non-receipt returns fraud / receipt switching (подтипы #4).
2. `fraud_distribution` содержал 26 паттернов (README обещал 27), а **сумма весов = 1.32** —
   мошеннических строк генерировалось в 1.32 раза больше `n_fraud`, фактический процент фрода
   выходил за заданный диапазон (например, цель 0.74% → факт 0.91%).
3. На верхнем уровне файла лежала **мёртвая копия** `_generate_fraud_transaction` (строки 35–262),
   не используемая классом.
4. Производные флаги не пересчитывались после переопределений паттерна: `fast_return_flag`
   согласован с `days_to_return<=3` только в 52.5%, `order_time_night` — 51.1%, `is_electronics` —
   88.7%, `high_value_flag` — 90.8%; у 79.2% фрод-строк был хотя бы один противоречивый флаг.
5. Поле называлось `tag_removed` вместо `tags_removed` (0 вхождений `tags_removed`).
6. `CausalFeatureEngineer`: `cum_returns` считался по списку причин (`claimed_reason isin [...]`),
   а не по факту возвратов; `refund_velocity_*` считались по меткам `is_fraud` (утечка, к тому же
   0 из-за уникальных `customer_id`).

После исправления: дубль удалён; веса нормализуются (факт = цель: 1.85% и 0.74% на seed 42/7);
добавлен `_sync_derived_flags` (согласованность флагов ≥ 93.5%, остальное — намеренный шум 5%);
`tags_removed`; velocity = 0 без использования меток; в заголовке — корректная ссылка и пояснение.
Оставшиеся свойства legacy (не исправляются, т.к. заменено новым пайплайном): AUC=1.0 у
`payment_method_risk`/`shipping_region_risk` (признаки рисовались из разных распределений),
`ip_velocity_24h` AUC=0.97, каждый клиент = одна строка, нет реальных общих IP/устройств.

### `test/ADD_FRAUD_USERS_.py` (legacy dev-скрипт)
- `_insert_returns` вставлял несуществующую колонку `refund_amount` (в схеме `seed_data.py` её нет)
  → скрипт падал на SQL; не заполнял `claimed_reason`. Исправлено: вставка без `refund_amount`,
  добавлен `claimed_reason` (по умолчанию «Не подошёл размер»).
- 27 паттернов в скрипте — расширение сверх Table 2 (в статье 10 типов), метки в БД не пишутся
  (returns.label = 'unknown' по умолчанию) — скрипт оставлен как legacy.

### `datagen/generator.py` (актуальный генератор)
- Добавлена явная таксономия статьи (`ARTICLE_FRAUD_TYPES`, `FRAUD_PATTERNS_BY_KIND`,
  `PATTERN_SIGNALS`), поле `fraud_pattern` у каждого возврата и в БД (миграция `ALTER TABLE`).
- Инварианты проверяются тестами `tests/test_datagen.py`: возврат не раньше заказа и не в будущем,
  `days_since_purchase` совпадает с датами, метки из допустимого множества, `fraud_pattern`
  только из таксономии (9 моделируемых типов), у легитимных возвратов паттерна нет,
  `unknown` только среди мошеннических, граф-связи колец распределены по train/val/test.

## Как воспроизвести проверку

```
python scripts/audit_datagen.py          # аудит legacy v4.1 + статистика нового генератора
pytest tests/test_datagen.py -v          # инварианты генератора
python -m datagen.generator --clients 1200 --seed 42 --wipe
python -m training.train_v6 --out models/v6
```
