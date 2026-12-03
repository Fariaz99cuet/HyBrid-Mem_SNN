# SNN accelerator accuracy vs weight-memory bit errors (200 test images)

| unreliable bits (of 8) | flip probability | Python int8 model | Vivado xsim | drop |
|---|---|---|---|---|
| 2 (25 %) | 0.0 | 93.50 % | 93.50 % | 0.00 |
| 2 (25 %) | 0.1 | 94.50 % | 94.50 % | -1.00 |
| 2 (25 %) | 0.25 | 92.50 % | 92.50 % | 1.00 |
| 2 (25 %) | 0.5 | 93.00 % | 93.00 % | 0.50 |
| 2 (25 %) | 1.0 | 92.00 % | 92.00 % | 1.50 |
| 4 (50 %) | 0.25 | 91.00 % | 91.00 % | 2.50 |
| 8 (100 %) | 0.25 | 21.00 % | 21.00 % | 72.50 |
