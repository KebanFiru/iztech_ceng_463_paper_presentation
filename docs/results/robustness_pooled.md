| dataset | scaling | method | n | auroc | aupr | fpr95 |
|---|---|---|---|---|---|---|
| csqa | raw logits | Energy (sum) | 6000 | 63.9 | 55.1 | 76.3 |
| csqa | raw logits | Energy (cluster mean) | 6000 | 46.7 | 42.5 | 93.4 |
| csqa | z-scored per model | Energy (sum) | 6000 | 61.3 | 55.9 | 94.1 |
| csqa | z-scored per model | Energy (cluster mean) | 6000 | 58.1 | 50.5 | 89.3 |
| triviaqa | raw logits | Energy (sum) | 10000 | 64.6 | 77.4 | 73.7 |
| triviaqa | raw logits | Energy (cluster mean) | 10000 | 51.2 | 70.6 | 89.8 |
| triviaqa | z-scored per model | Energy (sum) | 10000 | 63.6 | 79.2 | 91.8 |
| triviaqa | z-scored per model | Energy (cluster mean) | 10000 | 65.8 | 78.7 | 85.5 |
