# results

`python main.py <experiment>` saves each run to `results/<experiment>/<timestamp>/`:

- `config.yaml`: the exact settings used, including command-line overrides
- `log.txt`: everything the run printed
- `results.json`: every number in the report, plus per-game outcomes for win-rate experiments
- its figures (see `experiments/figures.py`), e.g. `win_rate_and_score.png`, `regret_vs_calls.png`; `--no-plots` skips them

Commit the runs that back numbers in the paper.
