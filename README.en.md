# BuckshotSolver 1.0

**English** · [简体中文](README.md) · [Benchmark details](STATS.en.md)

BuckshotSolver is an offline decision assistant for **Double or Nothing**, the single-player endless mode in *Buckshot Roulette*. It compares moves using information available to the player. The in-game panel can show advice, play one step, finish your turn, or play the current run. You can switch between English and Simplified Chinese at any time.

**Version 1.0 simulation** · **95.67%** single-round win rate · **91.00%** two-round win rate · **1.70 ms** median search time

[How it works](#how-it-works) · [Results](#results) · [Setup](#setup) · [Controls](#controls) · [Try the examples](#try-the-examples)

## How it works

Imagine a load with one live shell and one blank. You and the Dealer each have one charge left. With no items, either shot gives you a 50% chance to win. Add a magnifying glass and you can win in both cases. If you see a live shell, shoot the Dealer. If you see a blank, shoot yourself to keep the turn and use the remaining live shell on the Dealer.

The solver applies this reasoning to larger positions in three steps.

1. **Track possible shell orders.** Start with the announced shell counts. Use inspections, ejections, phone calls and visible actions to update the possibilities. While two possibilities look identical to the player, the solver must choose the same move in both.
2. **Search the current load.** The C++ engine explores legal moves, item effects, shell outcomes and likely Dealer responses. It weights the branches by their probabilities.
3. **Estimate what happens next.** When a reload is needed, a neural network estimates the chance of success from health, items and other features. If both sides can carry items into the next round, the solver considers the chance of winning both rounds.

### When is it worth saving an item?

Give the player a second charge. Keep the Dealer at one charge and leave one blank, one live shell and a single magnifying glass for the player. The recommended move now depends on what happens to unused items.

| Inventory rule | Objective | Inspect first | Shoot Dealer first | Recommendation |
| --- | --- | ---: | ---: | --- |
| Items clear after winning | Win this round | **100%** | 99.07% | Inspect |
| Items carry over after doubling | Win both rounds | 94.41% | **95.18%** | Shoot Dealer |

The extra charge lets you survive a normal hit. If your first shot hits the Dealer, the magnifying glass is still available next round. With carryover, the model puts the advantage of shooting first at about **0.77 percentage points**.

[Example positions](examples.json) · [Public tracking](solver/public_tracker.py) · [Search](solver/native/exact.hpp) · [Neural evaluation](lab/neural/neural.hpp) · [Move ranking](lab/policy/ranking.hpp)

## Results

BuckshotSolver 1.0 played two sets of 300 simulated starts. The two-round test starts in the third round of a set and continues into the first round of the next set with both inventories carried over.

| Objective | Wins / starts | Win rate |
| --- | ---: | ---: |
| Standalone round | 287 / 300 | **95.67%** |
| First round of a pair | 283 / 300 | 94.33% |
| Second round, given a first-round win | 273 / 283 | 96.47% |
| Both rounds | 273 / 300 | **91.00%** |

Across 7,170 decisions on one search thread on an Intel Core i9-13900HX, median search time was **1.70 ms**. The 95th percentile was **173.84 ms** and **99.09%** of searches took less than one second. These figures include three timeouts and exclude game animations and panel communication.

The panel shows estimates for the current position. Results depend on the Dealer model and the search budget. Optimal play is not guaranteed. See [methods, confidence intervals and the larger study of an earlier version](STATS.en.md).

## Setup

Use Windows x64 and your own [Steam installation of Buckshot Roulette](https://store.steampowered.com/app/2835570/Buckshot_Roulette/). The tested version is v2.2.0.6, Steam build 16736575.

1. Install [Python 3.12 x64](https://www.python.org/downloads/windows/) and MinGW-w64 with C++17 support. One option is the `mingw-w64-ucrt-x86_64-gcc` package in [MSYS2 UCRT64](https://www.msys2.org/). Check that `python --version` and `g++ --version` work in Windows Command Prompt.
2. Clone this repository or use **Code → Download ZIP**. Extract the entire archive into a writable folder. Preserve the original file bytes for the model and kernel integrity checks.
3. Run **Start.cmd**. On first launch it creates a virtual environment, installs NumPy and psutil, compiles the native engine and creates an isolated offline copy from your installation. Allow about 2 GB of free space.
4. Enter Double or Nothing. Suggestions appear after loading when it is your turn. Keep the command window open while playing.

If the game is installed in a custom directory, put the absolute path to `Buckshot Roulette.exe` on one line in `game_path.txt` beside Start.cmd, or set `BUCKSHOT_GAME_EXE`.

## Controls

The panel starts in Chinese on Chinese-language systems and English elsewhere. Open **General / 常规 → Language / 语言 → English** to switch immediately. Your choice is saved locally and only affects the solver.

| Control | Behavior |
| --- | --- |
| F8 | Show or hide the panel |
| F9 | Stop automatic actions and return control to you. An animation already in progress can finish |
| Play step | Execute the suggested move once |
| Play turn | Continue until the Dealer takes over, the load changes or the round ends |
| Auto play this run | Collect items, play moves and keep doubling. Stops on defeat or F9 |
| Evaluate future rounds | Include the value of items that carry over. Enabled by default |

The panel starts in advice mode. **Press F9 before the offer if you want to cash out manually.** Starting another run is up to you.

### Compare a first move

Press **F8** to open the panel. Press **F9** first if automatic play is active. In **Moves**, wait for a suggestion, open **Compare first moves** and select an alternative. The preview leaves both the recommendation and automatic play unchanged. **Play step** still performs the recommendation.

Both lines start from the same position. After each possible first move the solver follows its own policy for that branch. Check the goal first. Winning this round and winning both rounds are different outcomes. For example, 93.58% versus 89.59% is a gap of 3.99 percentage points. Both values use the same uncalibrated model. Small differences may reflect model error. When estimates are close, the solver can favor survival and winning this load, so an alternative may have a slightly higher goal estimate. Scroll down for risk before reloading and available item statistics.

If a saved plan has no alternatives, select **Recalculate to compare first moves**. Full goal estimates require future evaluation, a known stage and a completed search for this load. Search scores are not percentages.

## Try the examples

After installation, run these commands in the repository folder.

```bat
.venv\Scripts\python.exe demo.py
Start.cmd --check
```

The first command solves four synthetic positions and shows the action, probability, node count and elapsed time. The second checks the offline panel, language switching, public observations and local communication without starting a match.

To run just the examples without installing the game, use Windows x64, Python 3.12 and MinGW-w64.

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m lab.neural.build
.venv\Scripts\python.exe -m lab.policy.build
.venv\Scripts\python.exe demo.py
```

## Offline operation and license

The original game installation stays unchanged. The offline copy disables Steam integration, uses a separate save directory under `runtime/profile` and contacts the solver on a random local loopback port. Multiplayer and score submission are unavailable. Local logs and observations in `runtime/` and `replays/` are excluded from Git. Keep generated game files, Steam libraries, game assets and saves private.

Original solver code and bundled inference weights are released under the [MIT License](LICENSE). The game and third-party components belong to their respective owners. This project is independent of the game developer and publisher.
