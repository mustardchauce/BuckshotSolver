# Solver benchmarks

**English** · [简体中文](STATS.md) · [Project overview](README.en.md) · [Simulation sample](benchmarks/1.0.jsonl) · [Statistics script](benchmarks/summarize.py)

## BuckshotSolver 1.0 win rates

Each test used 300 independently generated starts, played once each. Every start ended in defeat or completion of the specified number of rounds.

| Objective | Wins / starts | Win rate | 95% confidence interval |
| --- | ---: | ---: | ---: |
| Standalone round | 287 / 300 | 95.67% | 92.73%–97.45% |
| First round of a pair | 283 / 300 | 94.33% | 91.11%–96.43% |
| Second round, given a first-round win | 273 / 283 | 96.47% | 93.62%–98.07% |
| Both rounds | 273 / 300 | 91.00% | 87.22%–93.74% |

A standalone trial starts with an empty table before the item deal. A paired trial starts the same way in round three of a set. A win carries unused items from both players into round one of the next set. That makes saving items a possible part of the strategy.

Of 300 pairs, 17 ended in the first round and 10 in the second. The other 273 completed both rounds. Only 283 pairs reached round two, so the conditional rate is 273 / 283. The rate for completing both rounds is 273 / 300.

Wilson intervals describe sampling uncertainty. They do not capture differences between the simulator and game, errors in the Dealer model, or interaction delays. The three paired metrics share the same trials.

## Version 1.0 search latency

| Decisions | Median | P90 | P95 | P99 | Mean | Maximum |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7,170 | 1.70 ms | 70.35 ms | 173.84 ms | 941.61 ms | 48.98 ms | 9.05 s |

**7,105 decisions (99.09%)** took less than one second. P95 is the time at the 95th percentile of sorted observations. A few complex positions raise the mean.

- **Environment.** Windows x64, Intel Core i9-13900HX, Python 3.12.7 and MinGW-w64 GCC 8.1.0. One search thread ran at below-normal process priority.
- **Policy.** Public observations, neural evaluation and the move ranking used in version 1.0. Main search limits per move were 9 seconds, 40 million nodes and depth 30. Only the simulator had access to the underlying hidden state.
- **Timing.** The clock ran from root preparation through move ranking and cleanup. It excluded model loading, simulator transitions, panel communication and animation. Budget checks and cleanup can add a small overhead.
- **Timeouts.** Three searches ran out of time. The simulator continued with the best available move. The results and timings include these trials. The other 7,167 decisions completed the search for the current load. Outcomes beyond a reload or item carryover still rely on estimates.

### Check the numbers

From the repository root, run the following with Python 3.10 or later. It uses only the standard library.

```console
python benchmarks/summarize.py
```

Each line in [the sample](benchmarks/1.0.jsonl) contains the trial length, seed, rounds won, timeout count and per-decision times in milliseconds. Standalone seeds range from 6780000 to 6780299. Paired seeds range from 6781000 to 6781299. The script recomputes rates, intervals and nearest-rank percentiles from these observations. Run [demo.py](demo.py) to time the example positions on your computer.

## Larger study of an earlier version

Version 1.0 uses the same public observations and neural weights as the earlier version. It applies the same ranking rule during tree search and final selection. When several moves guarantee a win before inventory clearing or cashing out, it favors shorter estimated animation time. The two versions can choose different moves, so the earlier results are shown separately.

### Inventory-based segments

The study split 4,000 continuous simulations at verified inventory resets and added 10,000 dedicated trials of each type. It excluded transitional starts before a reset could be confirmed. Multiple segments may come from the same run.

| Objective | Continuous simulations | Dedicated trials | Combined | Win rate |
| --- | ---: | ---: | ---: | ---: |
| Standalone round | 30,385 / 32,149 | 9,431 / 10,000 | 39,816 / 42,149 | 94.46% |
| First round of a pair | 25,085 / 26,637 | 9,454 / 10,000 | 34,539 / 36,637 | 94.27% |
| Second round, given a first-round win | 24,403 / 25,085 | 9,199 / 9,454 | 33,602 / 34,539 | 97.29% |
| Both rounds | 24,403 / 26,637 | 9,199 / 10,000 | 33,602 / 36,637 | 91.72% |

In steady play, a three-round cycle contains one standalone round and one pair. Assuming independent deals after resets, the product (39,816 / 42,149) × (33,602 / 36,637) gives **86.64%** per cycle. The approximate 95% interval clustered by starting run is 86.31%–86.97%. The cube root gives an equivalent long-run rate of **95.33%** per round. Use the table for a specific round type.

### Run length and search cost

With continuous doubling until defeat, the earlier solver cleared a mean of **19.98 rounds** across 4,000 starts. The median was 14, P90 was 47 and P99 was 93. Across 696,006 decisions the median search took 2.24 ms, P95 took 153.97 ms and P99 took 667.73 ms. Some trajectories reused decisions from matching objectives. Resource-limited cases were rechecked individually. Differences in sample design, load and retry rules prevent a direct speed comparison with version 1.0.

### Estimated room for improvement

The study rescored candidate moves under several continuation models and accumulated the estimated value of missed opportunities. Under the main assumptions, an improved policy might reach 94.57% on standalone rounds and 91.97% on pairs. That implies 86.98% per three-round cycle, or **95.46%** per equivalent round.

This estimate depends on assumptions about Dealer behavior, model error and future positions. No tested strategy has established that figure as an optimum. The historical study is available here in summary form. The release includes inference code, weights, synthetic examples and the version 1.0 sample. It omits the training environment and full research simulator.
