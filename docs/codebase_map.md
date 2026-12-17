# Codebase map

Written 2026-12-17 from the code, not the README (which still said no models were trained).

## Entry points
| Command | What it does |
|---|---|
| `run_gui.command`, `run_gui.sh`, `run_gui.bat` | Create `.venv`, install `gui/requirements.txt`, start the app |
| `python -m gui.server [--port N] [--no-browser]` | Start the app directly. Standard-library HTTP server, default port 8765 |
| `python -m causal_prep.run {hillstrom,x5,lenta,all}` | Raw data to train/test parquet, artifacts and reports. Needs `pip install -e .` and Python 3.11+ |
| `bash scripts/fetch_lenta.sh` | Download Lenta |
| `python -m pytest -q` | All tests |

## Data flow
```
datasets/ -> data/raw/ (symlinks) -> causal_prep: clean, split 80/20, fit preprocessor on train
   -> data/processed/<ds>/{train,test}.parquet     model input
   -> artifacts/<ds>/{feature_spec.json,preprocessor.joblib}
   -> reports/<ds>/                                audit, balance, figures

Explore screens:  gui/engine.py -> src/learners/meta.py + src/evaluation/uplift_metrics.py   (Hillstrom only, in memory)
Decide screens:   gui/decision_api.py -> src/causal_uplift/*  -> uplift_runs/                (all datasets, saved)
```
`feature_spec.json` is the only source of feature names.

## Modules
| Path | Role |
|---|---|
| `src/causal_prep/` | Preprocessing pipeline and dataset definitions |
| `src/learners/meta.py` | S, T and X learners on gradient-boosted trees |
| `src/evaluation/uplift_metrics.py` | Curves, Qini, deciles, the four segments |
| `src/causal_uplift/data.py` | Dataset catalog, loading, cache, leakage guard, data fingerprint |
| `src/causal_uplift/models.py` | Multi-arm wrapper, plus regression learners for spend |
| `src/causal_uplift/metrics.py` | Qini, AUUC, uplift@k with bootstrap ranges, arm-policy value |
| `src/causal_uplift/training.py`, `store.py` | One training run; everything saved under `uplift_runs/` |
| `src/causal_uplift/scoring.py` | Raw customer to features, validation, what-if, file scoring |
| `src/causal_uplift/optimizer.py`, `report.py` | Contact list under a budget; HTML decision report |
| `src/causal_uplift/segments.py`, `experiment.py` | Observed lift by group; power, sample ratio, balance |
| `src/ingestion`, `src/eda`, `src/preprocessing`, `src/config.py` | Earlier utilities, tested, not used by the app except the assumed contact cost |

## Screens
| Screen | Files | Content |
|---|---|---|
| Explore: Customer map, Customer impact, Operations & decisions | `gui/static/app.js`, `style.css` | Original Hillstrom app |
| Decide: Model Lab, Scoring, Targeting, Segments, Experiments, History | `gui/static/dp/*.js`, `dp.css` | One file per screen. `core.js` holds routing, requests and charts. URLs look like `#decide/target/x5` |

## Design tokens (`gui/static/style.css`)
- Colours: `--bg #F3F6F8`, `--ink #0E1B2B`, `--muted #6C7A8C`, `--green #0E9F7E`, `--blue #2F7DEB`, `--coral #F0603B`, `--amber #C9830A`, `--slate #98A4B4`
- Type: Bricolage Grotesque (headings), Hanken Grotesk (text), JetBrains Mono (numbers, labels)
- Parts reused by Decide: `.rail`, `.board`, `.bcard`, `.kpi`, `.tbl`, `.seg`, `.chipbtn`, `.run`, `.step`, `.dtag`, `.syn`
- 440 px rail; single column below 900 px

## Baseline before this work
14 tests passing. Screens captured: start, map, customer impact, operations, customer inspector, mobile.
