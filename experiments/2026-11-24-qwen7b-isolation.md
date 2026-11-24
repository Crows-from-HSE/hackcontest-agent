# Прогон №20: qwen2.5-coder:7b + строгий оракул (изоляция)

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

Тот же набор, что №8 (28/70, 11 ложных); изолирует вклад правил #44.
