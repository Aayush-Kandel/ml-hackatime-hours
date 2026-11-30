# ml-hackatime-hours

My solution for Haggle's **Hour Detective** competition: predicting approved `hours_spent` on student coding projects from git history, codebase stats, and live site metadata.

- **Metric:** RMSLE
- **10-Fold Stratified CV RMSLE:** `0.64848`
- **Runtime:** ~3m 15s on laptop CPU (CPU-only, well under the 10-minute cap)

## How to run

Make sure `train.csv` (and `test.csv` if evaluating) are in the same folder as `predict.py`. If `test.csv` isn't present, the script falls back to predicting on the first 20 rows of `train.csv` as a quick sanity check.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python predict.py