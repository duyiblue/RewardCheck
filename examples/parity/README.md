# Sample parity cases

[Parity guide](../../docs/parity.md) · [How the cases were made](../../experiments/parity.py) · [Labels](labels.json) · [Results on real bugs](../../docs/validation/parity.md)

Four captures of one small mixture-of-experts model, eight responses each. One is healthy, the others carry one fault. [`limits.json`](limits.json) comes from four other healthy runs.

```bash
rewardcheck parity check examples/parity/healthy --baseline examples/parity/limits.json
```

| Case | What was changed | Status | Next step in the report |
|---|---|---|---|
| `healthy` | Nothing | PASS | |
| `stale-prefix-cache` | Four responses start from prompt states cached before the last weight update | FAIL | `compare_score_definition_first_token_and_cache` |
| `swapped-experts` | Two experts were loaded in each other's place in the trainer | FAIL | `check_weights_then_compare_layers_and_routing` |
| `top-p` | The engine sampled with top-p 0.95, the trainer scores the full vocabulary | UNKNOWN | `recapture_raw_scores_at_temperature_1` |

Only the ratio diagnostic flags the top-p example. The scores alone cannot establish why the mean moved. Capture raw and processed scores together to check the sampling claim directly.

`manifest.json` holds the scores and `prefill.json` the engine's second pass. `tokens.json` and `prefill.json` hold token IDs, which spell the text. Here that is source code from Python's standard library and what the model made of it. **For your own jobs, pass on a copy made by [`rewardcheck parity share`](../../docs/parity.md#share-a-case).**
