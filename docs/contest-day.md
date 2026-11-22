# День контеста: что делать по шагам

## 27 ноября, до выдачи задач

1. Спросить организаторов, ответы записать в `research/judge-pitfalls.md`:
   - **дают ли эталонное решение** (если да, запускаем с `--use-reference`);
   - какая модель, адрес и ключ API, длина контекста, есть ли лимит запросов;
   - формат сдачи теста и лимит попыток на пару, есть ли штраф за невалидный тест;
   - TL/ML, версии g++ и Python на проверке, размер стека;
   - есть ли интерактивные задачи и задачи с чекером («выведите любой»);
   - можно ли использовать тесты из открытых архивов (CodeContests и т.п.).
2. Прописать модель в `.env`:
   ```
   LLM_BASE_URL=<адрес от ФКН>/v1
   LLM_API_KEY=<ключ>
   LLM_MODEL=<имя модели>
   LLM_LOG=experiments/runs/llm.jsonl
   LLM_CACHE=.cache/llm
   ```
3. Проверить, что всё работает:
   ```bash
   source .venv/bin/activate
   pytest -q
   hacker solve tasks/example --out .cache/answers   # должно быть 1/1 hacked
   ```
4. Замерить на офлайн-наборе с моделью ФКН: настоящий baseline для защиты.
   ```bash
   hacker eval data/cc_valid --limit 10 --name fkn-naive --strategies naive
   hacker eval data/cc_valid --limit 10 --name fkn-full
   hacker report experiments/runs/fkn-naive experiments/runs/fkn-full
   ```

## Работа над задачами

1. Разложить каждую задачу в папку по формату `tasks/README.md`: `statement.md` и `wrong_*.cpp|py`.
   Эталон, если дали, кладём в `ref.*`.
2. Запуск:
   ```bash
   hacker solve contest/ --out answers/
   ```
   На каждую пару пишется `answers/<задача>/<решение>.txt`, а в `answers/<задача>/report.json`
   лежат кем найден тест, вердикт и все попытки.
3. Для пар без теста:
   - посмотреть `notes` в `report.json`: нет валидатора, генератора или оракула;
   - артефакты (валидатор, брутфорсы, генератор) лежат в `.cache/work/<задача>/`;
   - **руками тесты писать нельзя**, но можно добавить проверенный человеком `validator.py`
     или `checker.py` в папку задачи и перезапустить: это инфраструктура, тесты по-прежнему генерирует система;
   - увеличить бюджет: `--llm-budget 24 --time-budget 1800`.
4. Следить за прогонами: `hacker progress --watch 10` (прогресс, заявленные и подтверждённые взломы).
5. Каждое изменение промптов или стратегий замерять: `hacker eval` → строка в `experiments/LOG.md`.

## Защита (29 ноября, 18:00)

Таблицы берём из `hacker report`: baseline против итога, вклад каждой стратегии, пропущенные пары
по классам. Архитектура описана в `docs/architecture.md`, чек-лист презентации — в `docs/defense.md`.
