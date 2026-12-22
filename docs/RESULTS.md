# PCB1 PatchCore Results

## Validation Experiments (`results/experiments.csv`)

| name | n_train | image_size | coreset | backbone | fit_seconds | val_auroc | val_recall_at_5pct_far |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| E0 | 200 | 256 | 0.01 | resnet18 | 358.22 | 0.927947 | 0.50 |
| E1 | 200 | 384 | 0.005 | resnet18 | 798.93 | 0.888874 | 0.42 |
| E2 | 200 | 256 | 0.01 | wide_resnet50_2 | 340.85 | 0.944106 | 0.70 |
| E3 | 400 | 256 | 0.005 | resnet18 | 558.29 | 0.920662 | 0.48 |
| E4 | 200 | 256 | 0.02 | wide_resnet50_2 | 815.44 | 0.935232 | 0.60 |
| E5 | 400 | 256 | 0.01 | wide_resnet50_2 | 1686.20 | 0.935099 | 0.62 |

## Final Test Evaluation (`E2`: `models/pcb1_patchcore.ckpt`)

| operating_point | threshold | test_auroc | tp | fp | tn | fn | recall | false_alarm_rate | total_cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5pct_far | 61.623722 | 0.928344 | 30 | 11 | 140 | 20 | 0.600000 | 0.072848 | 411 |
| cost_20_1 | 39.135880 | 0.928344 | 50 | 43 | 108 | 0 | 1.000000 | 0.284768 | 43 |

## Summary

Relative to the `E0` baseline (`resnet18`, `256x256`, `n_train=200`, `coreset=0.01`), `E2` swapped the backbone to `wide_resnet50_2` and achieved the best validation performance (`val_auroc=0.944106`, `val_recall_at_5pct_far=0.70`) while also fitting slightly faster. `E1` increased `image_size` to `384` while halving `coreset` to `0.005`, and `E3` doubled `n_train` to `400` while halving `coreset` to `0.005`; because both changed two variables at once, neither isolated a single factor and both scored below `E0`. Doubling the coreset ratio (`E4`) or doubling `n_train` (`E5`) on top of `wide_resnet50_2` increased fit time substantially without beating `E2`. Note that `E0`–`E5` were initially scored with a normalization bug where reusing the `fit` `Engine` caused Lightning's `PostProcessor` callback to normalize `raw_score` during `predict`; this was caught and fixed by loading each checkpoint in a fresh `Engine` with `post_processor=False` and rescoring all six checkpoints.
