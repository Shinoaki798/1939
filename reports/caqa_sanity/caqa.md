# Success criterion 5: ChroniclingAmericaQA sanity check

Frozen caqa_test items of the fine-tuning pairs (sha256 3cb236de8f29): 2000 items, pre-1920 1990. Answer bits per byte (lower is better), 95 % CIs over items; passage gain = question only minus with passage.

## pre1920

| model | with passage | question only | passage gain | passage, minus Transformer |
|---|---|---|---|---|
| Transformer | 1.2770 [1.2413, 1.3132] | 1.7714 [1.7323, 1.8109] | +0.4944 [+0.4665, +0.5217] | - |
| GRU | 1.9897 [1.9496, 2.0295] | 2.0982 [2.0556, 2.1383] | +0.1085 [+0.1009, +0.1160] | +0.7127 [+0.6825, +0.7405] |
| LSTM | 1.9540 [1.9136, 1.9927] | 2.0373 [1.9953, 2.0758] | +0.0834 [+0.0752, +0.0918] | +0.6769 [+0.6479, +0.7054] |
| RNN | 2.1360 [2.0929, 2.1770] | 2.1503 [2.1056, 2.1917] | +0.0143 [+0.0097, +0.0194] | +0.8590 [+0.8276, +0.8896] |
| KN 5-gram | 2.2644 [2.2231, 2.3037] | 2.2644 [2.2231, 2.3037] | +0.0000 [+0.0000, +0.0000] | +0.9874 [+0.9540, +1.0196] |

Every model gains from the passage (CI above 0): False

## all

| model | with passage | question only | passage gain | passage, minus Transformer |
|---|---|---|---|---|
| Transformer | 1.2766 [1.2375, 1.3114] | 1.7706 [1.7300, 1.8116] | +0.4940 [+0.4691, +0.5214] | - |
| GRU | 1.9891 [1.9465, 2.0303] | 2.0972 [2.0526, 2.1416] | +0.1081 [+0.1001, +0.1152] | +0.7125 [+0.6827, +0.7419] |
| LSTM | 1.9532 [1.9100, 1.9952] | 2.0366 [1.9905, 2.0791] | +0.0834 [+0.0756, +0.0912] | +0.6766 [+0.6479, +0.7061] |
| RNN | 2.1355 [2.0910, 2.1788] | 2.1499 [2.1047, 2.1941] | +0.0144 [+0.0094, +0.0190] | +0.8590 [+0.8286, +0.8911] |
| KN 5-gram | 2.2639 [2.2210, 2.3063] | 2.2639 [2.2210, 2.3063] | +0.0000 [+0.0000, +0.0000] | +0.9874 [+0.9569, +1.0190] |

Every model gains from the passage (CI above 0): False

