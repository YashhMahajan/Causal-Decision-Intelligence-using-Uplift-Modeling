# Status (2026-09-29)

- **Data:** done via `src/causal_prep` (Hillstrom, X5, Lenta) — see `stats/preprocessing_stats.md` and `reports/`.
- **Utilities:** `src/ingestion/validate.py`, `src/eda/balance.py`, `src/preprocessing/splits.py` (tested).
- **GUI demo (`gui/`, see `START_HERE.md`):** real S/T/X learners (`src/learners/meta.py`) + uplift metrics (`src/evaluation/uplift_metrics.py`) driving a browser app. These are first versions of roadmap steps 4-5 (no DR-learner, Causal Forest or MLflow yet).
- **Not started:** propensity/overlap module, baselines, DR-learner, Causal Forest, optimizer, API, MLflow, deployment.
- **Next steps, in order and in detail:** [build_roadmap.md](build_roadmap.md).

Note: [causal_assumptions.md](causal_assumptions.md) was written before the merge; where its X5 details (e.g. redemption features)
differ from `stats/preprocessing_stats.md`, the latter is correct (X5 `first_redeem_date` is censored at the campaign date).
