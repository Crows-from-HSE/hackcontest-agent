# Прогон №21: qwen2.5-coder:7b + строгий оракул (изоляция)

Автоматический отчёт ночного прогона. Полные данные: `experiments/runs/e20-qwen7b-isolation/results.json`.

```
- name: e20-qwen7b-isolation
- date: 2026-11-24
- model: qwen2.5-coder:7b
- strategies: ['samples', 'slow-probe', 'stress', 'mutate', 'targeted', 'direct', 'tl', 'max']
- use_reference: False
- use_peers: True
- tasks: 13
- pairs: 65
- hacked: 30
- hack_rate: 0.462
- claimed: 40
- false_claims: 10
- verified_hacked: 29
- fallback_submitted: 2
- fallback_hacked: 1
- false_verified: 9
- by_strategy: {'stress:edge': 4, 'mutate': 15, 'slow-probe': 3, 'stress:tiny': 3, 'samples': 1, 'fallback:suspect': 1, 'stress:small': 3}
- by_expected_verdict: {'WA': '28/62', 'RE': '2/3'}
- llm_calls: 241
- llm_calls_uncached: 0
- llm_tokens: 0
- seconds: 3776.0
```

Тот же набор, что №8 (28/70, 11 ложных). В PR назывался «№20»; номер занят A/B-замером
@rypleshhh (#64), поэтому №21.

## Разбор

- **Это не чистая изоляция #44**: по сравнению с №8 здесь ещё фолбэк (#51), slow-probe (#53)
  и все исправления с #31 по #42. Чистый A/B #44 на 7B — №19 → №20 (#64): 33 → 31 взлом,
  2 → 3 ложных, то есть #44 на 7B не помогает.
- **Все 241 обращение к модели — из кэша №8**: брутфорсы, валидаторы и генераторы те же, что
  в №8. Поэтому и ложные почти те же: 11 → 10, из них **9 подтверждённых** (`false_verified`).
  В №19/№20 на другой машине модель написала другие брутфорсы, и ложных там 2–3.
- Вывод: на 7B число ложных определяется тем, **какие брутфорсы модель написала**, — разброс
  между прогонами больше, чем эффект правил #44.

## Что дальше

Разобрать 9 подтверждённых ложных по `grade_reason` и оракулу (`attempts[-1].oracle`): если
это `PeerOracle` — та же причина, что ложные WA в №20 и на GLM (соседи ошибаются одинаково).
