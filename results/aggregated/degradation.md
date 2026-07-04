## Degradation vs FP16 Baseline (TR vs EN, joined with tokenizer density)

| model | method | calibration | tr_belebele_delta | en_belebele_delta | tr_mmlu_delta | en_mmlu_delta | tr_ppl_relative | en_ppl_relative | tr_over_en_tokens_per_word |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b-instruct | awq | english | 0.0067 | 0.0011 | -0.0076 | 0.0208 | 0.1022 | 0.0631 | 1.6192 |
| llama-3.1-8b-instruct | awq | multilingual | 0.0144 | 0.0022 | 0.0324 | 0.0218 | 0.0871 | 0.0644 | 1.6192 |
| llama-3.1-8b-instruct | awq | turkish | 0.0122 | 0.0111 | -0.0116 | 0.0418 | 0.0828 | 0.0679 | 1.6192 |
| llama-3.1-8b-instruct | gptq | english | 0.0433 | 0.0100 | 0.0414 | 0.0387 | 0.4969 | 0.1227 | 1.6192 |
| llama-3.1-8b-instruct | gptq | multilingual | 0.0300 | -0.0033 | 0.0304 | 0.0058 | 0.4066 | 0.0993 | 1.6192 |
| llama-3.1-8b-instruct | gptq | turkish | 0.0400 | 0.0233 | 0.0254 | 0.0238 | 0.1908 | 0.1326 | 1.6192 |
| qwen-2.5-7b-instruct | awq | english | 0.0056 | 0.0156 | -0.0140 | 0.0054 | 0.0857 | 0.0594 | 1.8415 |
| qwen-2.5-7b-instruct | awq | multilingual | 0.0011 | 0.0056 | 0.0200 | 0.0264 | 0.0664 | 0.0615 | 1.8415 |
| qwen-2.5-7b-instruct | awq | turkish | -0.0056 | 0.0200 | 0.0120 | 0.0004 | 0.0469 | 0.0551 | 1.8415 |
| qwen-2.5-7b-instruct | gptq | english | 0.1967 | 0.3378 | 0.0720 | 0.1634 | - | - | 1.8415 |
| qwen-2.5-7b-instruct | gptq | multilingual | 0.2022 | 0.3411 | 0.1330 | 0.2464 | - | - | 1.8415 |
| qwen-2.5-7b-instruct | gptq | turkish | 0.1989 | 0.3278 | 0.1290 | 0.2644 | - | - | 1.8415 |

### Degenerate runs (excluded from headline claims)

- **qwen-2.5-7b-instruct/gptq/english**: Belebele near random (<0.30 both langs); TR perplexity NaN
- **qwen-2.5-7b-instruct/gptq/multilingual**: Belebele near random (<0.30 both langs); TR perplexity NaN
- **qwen-2.5-7b-instruct/gptq/turkish**: Belebele near random (<0.30 both langs); TR perplexity NaN

_These runs likely reflect a quantizer/model compatibility failure rather than a calibration-language effect. Report them as such; do not include in TR-vs-EN degradation conclusions._
