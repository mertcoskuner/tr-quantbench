## Tokenizer Density (TR vs EN)

| model | tr_tokens_per_word | en_tokens_per_word | ratio_tr_over_en | tr_tokens_per_sentence | en_tokens_per_sentence | tr_n_words | en_n_words |
|---|---|---|---|---|---|---|---|
| llama-3.1-8b-instruct | 2.2772 | 1.4064 | 1.6192 | 30.5666 | 25.2467 | 79343 | 98086 |
| qwen-2.5-7b-instruct | 2.6704 | 1.4501 | 1.8415 | 35.8449 | 26.0311 | 79343 | 98086 |

### Methodology

Tokens-per-word and tokens-per-sentence are computed on held-out Turkish (mC4-TR / Turkish Wikipedia) and English (C4-EN / English Wikipedia) corpora, matched in target token budget. Words are counted by whitespace splitting on Unicode-normalised text; sentences are split with a Unicode-aware regex on terminal punctuation. Both corpora are tokenised with the model's own fast tokenizer, excluding added special tokens. The TR/EN ratio is the headline indicator because it cancels corpus-length effects and is the quantity directly relevant to activation-window utilisation under PTQ. All raw counts (n_words, n_tokens, n_sentences) are emitted alongside the ratios for full reproducibility.
