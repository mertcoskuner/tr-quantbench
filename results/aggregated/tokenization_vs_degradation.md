## Tokenization vs TR Degradation (Q3)

| model | method | calibration | tr_over_en_tpw | tr_ppl_relative |
|---|---|---|---|---|
| llama-3.1-8b-instruct | awq | english | 1.6192 | 0.1022 |
| llama-3.1-8b-instruct | awq | multilingual | 1.6192 | 0.0871 |
| llama-3.1-8b-instruct | awq | turkish | 1.6192 | 0.0828 |
| llama-3.1-8b-instruct | gptq | english | 1.6192 | 0.4969 |
| llama-3.1-8b-instruct | gptq | multilingual | 1.6192 | 0.4066 |
| llama-3.1-8b-instruct | gptq | turkish | 1.6192 | 0.1908 |
| qwen-2.5-7b-instruct | awq | english | 1.8415 | 0.0857 |
| qwen-2.5-7b-instruct | awq | multilingual | 1.8415 | 0.0664 |
| qwen-2.5-7b-instruct | awq | turkish | 1.8415 | 0.0469 |

**Pearson correlation (r):** -0.4920 over 9 runs.

> Note: only 2 distinct TR/EN tokens-per-word values are present (one per model). Within-model variance in degradation reflects method and calibration, not tokenization density, so this correlation is **not meaningful** until more tokenizers are added. Compare the two model means instead.

_A higher TR/EN tokens-per-word ratio paired with a larger TR perplexity increase would support the hypothesis that tokenization density helps explain differential Turkish degradation under 4-bit PTQ._
