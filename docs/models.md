# Модели для разработки и замеров

До 27 ноября модели ФКН у нас нет, поэтому мерим на двух заменах:

| Модель | Где | Зачем |
|---|---|---|
| `glm-5.3-flash` | z.ai, подписка Coding Plan | сильная модель: «потолок» архитектуры, основные замеры |
| `qwen2.5-coder:7b` | локально через ollama | слабая открытая модель: что архитектура вытягивает без сильной модели |

Конфиги лежат в `.env` и `.env.*`, они в `.gitignore`. Шаблон в `.env.example`.

## GLM (z.ai)

```
LLM_BASE_URL=https://api.z.ai/api/coding/paas/v4
LLM_API_KEY=<ключ с подпиской>
LLM_MODEL=glm-5.3-flash
LLM_MAX_TOKENS=16000          # рассуждения съедают токены, 4096 мало
LLM_MAX_CONCURRENCY=3         # больше — ловим 429
LLM_LOG=experiments/runs/llm-glm.jsonl
LLM_CACHE=.cache/llm
```

Запуск с отдельным конфигом и рабочей папкой, чтобы артефакты не смешивались с другими моделями:

```bash
set -a; source .env.glm; set +a
hacker eval data/cc_valid --limit 10 --name glm-x --workdir .cache/work-glm-flash
```

- Эндпоинт `/api/coding/paas/v4` списывает запросы с подписки, `/api/paas/v4` — с баланса.
- Ключ без подписки и баланса отвечает `1113 Insufficient balance`.
- Ответ 429 — это лимит частоты запросов. Клиент повторяет запрос с backoff до 120 с, но два параллельных `hacker eval` с 5 парами всё равно упираются в лимит.
- Вызовы модели внутри пары ограничены сроком: бюджет пары (`--time-budget`, 300 с) + 60 с.
  Таймаут запроса, ожидание свободного слота и паузы между повторами обрезаются до оставшегося
  времени, после срока вызов бросается (`llm_deadline` в итогах `hacker eval`). Фолбэк получает
  свои 120 с. Анализ задачи срока не имеет: без валидатора и генератора пара почти безнадёжна.
  На контесте модель одна на все команды, и без срока один вызов мог занять до ~24 мин.
- Рассуждения включены по умолчанию: один ответ идёт 40–300 с. На генераторе модель **тратит
  на рассуждения весь `max_tokens` и возвращает пустой ответ** (`finish_reason=length`, 8–16 тыс.
  токенов). Отключить можно так: `LLM_EXTRA_BODY='{"thinking": {"type": "disabled"}}'`, кавычки
  обязательны, иначе `source` в zsh не разберёт строку. Тогда ответ идёт 4–11 с, рассуждений 0.
  **glm-5.3-flash** этот параметр игнорирует: рассуждения у неё не отключаются («This model
  always engages in thinking»), медиана ответа `direct` 59 с, 9% ответов пустые (LOG №26).
  Конфиг для быстрого режима — `.env.glm-fast`.

## qwen2.5-coder:7b (ollama)

```bash
brew install ollama
ollama pull qwen2.5-coder:7b
# Важно: по умолчанию контекст маленький и длинные промпты МОЛЧА обрезаются
OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=8192 ollama serve
```

```
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5-coder:7b
```

- Скорость около 9 токенов в секунду на каждый из 4 параллельных запросов (Apple Silicon, 16 ГБ). Задача из 5 решений идёт 10–30 минут.
- Частые провалы: валидатор отвергает собственные примеры, генератор падает с RE, два брутфорса ошибаются одинаково. От этого защищают мягкая самопроверка, `refine`, `PeerOracle`, `mutate` и вето соседей.

## Windows + qwen: долгий прогон без присмотра

Нужны Python 3.11+, MinGW-w64 `g++` в `PATH` (проверка: `g++ --version`) и ollama.

```powershell
git pull
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[dev,data]"
pytest -q                                   # должно быть зелёным и на Windows
hacker fetch-cc --split valid --out data/cc_valid

# .env: LLM_BASE_URL=http://localhost:11434/v1, LLM_MODEL=qwen2.5-coder:7b,
#       LLM_MAX_CONCURRENCY=1, LLM_TIMEOUT=600
$env:RUN4H_NAME="e9-qwen7b-v3"; $env:RUN4H_LIMIT="14"; $env:RUN4H_SECONDS="13200"
python experiments\run4h.py
```

- `run4h.py` (как и `hacker eval`) не даёт ноутбуку уснуть; после выключения или сна
  `$env:RUN4H_RESUME="1"` продолжает с последней сохранённой задачи. Сам поднимает ollama (`OLLAMA_EXE`, если её нет в `PATH`),
  сохраняет `results.json` после каждой задачи и не начинает задачу за 12 минут до дедлайна.
- Для слабой модели сравните с `RUN4H_STRATEGIES=free` (без LLM-стратегий на пару): в №8 все
  засчитанные тесты дали samples, stress и mutate, а targeted, direct и tl потратили 102 вызова без результата.
- Следить за прогоном: `hacker progress --watch 10` в соседнем окне.
- Отчёт: `hacker report experiments\runs\e9-qwen7b-v3`.
