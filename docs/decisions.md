# Decisions

Choices made while building the Decide screens (2026-12-17), and what is blocked.

## Blocked
- **Lenta can't be downloaded.** The public mirror in `scripts/fetch_lenta.sh` answers 403 Forbidden. I did not substitute a copy from another source. The app shows Lenta as not prepared, with the commands. Its code path is tested on generated data with Lenta's real columns, and timed at full size (549,623 training rows, X-learner, 24 GB Mac): quick mode 6 s, full 20 s, 5.8 GB peak memory. **It has never run on real Lenta data, and no Lenta result exists.**

## Changes to existing files
- `src/causal_prep/datasets/lenta.py`: the column list was read from the Lenta file on import, so without that file *every* `causal_prep.run` command failed, including Hillstrom's. The list is now empty when the file is absent, and running Lenta still fails with "file not found". Re-running Hillstrom and X5 reproduces the committed reports and artifacts exactly.
- `gui/server.py`: passes `/api/dp/` requests to `gui/decision_api.py`.
- `gui/static/index.html`: an Explore/Decide switch in the side panel, and the new scripts.
- `.gitignore`: `uplift_runs/`.

## Left as they were
- The Explore screens show each step for at least 0.33 s, and draw illustrative weekly variation labelled *synthetic*. Both predate this work, and the brief was to keep existing screens. Decide has neither.

## Method
- **Learners.** Yes/no results use `src/learners/meta.py` unchanged, so Model Lab and Explore give identical scores. Spend uses the same recipes with regression models.
- **Three Hillstrom arms.** Any email, men's or women's against none, or "best email per customer": one model per email with a shared control group, recommending the higher estimate. That plan is measured on control customers plus those whose random email matches the recommendation. Arms were assigned 1:1:1 regardless of features, so this is a fair sample. It is also compared with sending one email to everyone, with that email chosen on training data.
- **Metrics.** Qini is the area between the uplift curve and the random-targeting line, per customer, as in the existing library. AUUC is the area under the curve. Ties in scores are broken at random with a fixed seed.
- **Ranges.** 95% percentile bootstrap over held-out customers, 400 resamples (1,000 for plans). They leave out retraining variation, and the screens say so.
- **"Beats random"** means the whole Qini range is above zero.
- **Choosing a model.** Each run also fits on 75% of train and checks on the other 25%. The screen asks people to choose on that column and treat held-out as the final check. The first model trained for a dataset becomes active automatically.
- **Expected profit** is measured on held-out customers in the selection, next to the model's own estimate. For an uploaded file it uses held-out customers scoring at or above the list's cut-off, which assumes the new customers respond alike.
- **Every contact costs the same**, so ranking by estimated lift is the best list for a budget.
- **Segments** use all customers, since no model is involved. Holm's correction covers every group on screen. Under 100 customers or 10 results on a side is "too few results".
- **Sample ratio alarm** at p < 0.001. Lenta's planned split is not documented, so 1:3 is inferred from its data.
- **Power calculator** covers yes/no results only.

## Scoring
- The raw-to-feature steps are repeated in `scoring.py`, because importing `causal_prep` pulls in plotting packages the app doesn't install. A test checks they reproduce the prepared held-out features exactly for Hillstrom and X5.
- Rows with errors are rejected, never guessed. X5 ages outside 14 to 99 are treated as unknown, as in the pipeline.
- The what-if form uses whole dates. X5 source files include times, so a what-if can differ slightly from a file score for the same client.
- Scoring uses the committed preprocessor, saved with scikit-learn 1.9.0. On Python 3.9 or 3.10, which can't install that version, it may not open; the app then says so.

## Product
- No new dependencies. SciPy and joblib already come with scikit-learn.
- One background worker, so two trainings never compete for memory. Cancelling takes effect between steps.
- Only Hillstrom records money, so only it suggests a value per result (40% margin, matching the Explore default). Other datasets start empty.
- Models, scored files, plans and logs stay in `uplift_runs/` on this computer and are not committed.
