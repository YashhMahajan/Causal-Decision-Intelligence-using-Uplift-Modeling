# Uplift Lab: how to open the app

A small app that shows the project working: it learns who an email *actually* changes, sorts 2,200 real customers into four groups, and prices the targeting decision. It runs on your own computer. No account, no cloud.

## 1. Get the project
```bash
git clone https://github.com/YashhMahajan/Causal-Decision-Intelligence-using-Uplift-Modeling-.git
cd Causal-Decision-Intelligence-using-Uplift-Modeling-
```
Already have it? Run `git pull` inside the folder to get the latest.

## 2. Start it

| Your computer | Do this |
|---|---|
| **Mac** | Double-click **`run_gui.command`** in the project folder. (First time, if macOS blocks it: right-click the file, choose **Open**, then **Open** again.) |
| **Windows** | Double-click **`run_gui.bat`**. |
| **Linux, or you prefer the terminal** | `./run_gui.sh` |

**The first run takes a few minutes** while it installs what it needs (about 150 MB, needs internet). After that it starts in a few seconds.

You need **Python 3.9 or newer**. If you don't have it, the launcher tells you, and you can get it from https://www.python.org/downloads/ (on Windows, tick **"Add Python to PATH"** during install).

Your browser opens by itself at **http://127.0.0.1:8765**. If it doesn't, paste that address into your browser.

## 3. Use it
1. Pick a method (**S**, **T** or **X-learner**). They are three ways of estimating the same thing. Any works.
2. Press **Run causal analysis**. Watch the steps tick off, then the customer dots sort themselves into groups.
3. Drag the **"Who should get the email?"** slider. Dots outside your selection fade, and the numbers update.
4. **Click any dot** to see that customer. Change their recency, spend or channel and watch the predicted lift change.
5. Use the tabs at the top of the map to see **what changed** once the company switches to causal targeting:
   - **Customer impact**: what customers experience. Emails received, customers left alone, extra purchases and visits, purchase rate, Sleeping dogs no longer emailed, unsubscribes and complaints, how each of the four groups is treated, and a profile of who gets the email now.
   - **Operations & decisions**: what the company decides and earns. The recommended send/skip decision for each group, spend, revenue, profit, ROI, cost per extra purchase, wasted spend, a profit curve at every cut-off, and the causal plan next to the alternatives (email everyone, random, an RFM rule, a purchase-likelihood model).
   Every number shows **before → after** and the change (added, removed, increased, reduced). Pick what "before" means with the chips at the top. The slider there is the same one as in the side panel.

## 4. Stop it
Close the black window, or press **Ctrl+C** in it.

## If something goes wrong
| What you see | Fix |
|---|---|
| "Python was not found" | Install Python (link above), then start again. |
| "Install failed" | Check your internet and start again. It resumes. |
| Page says "Could not load the experiment data" | Run `git pull`. The data files `data/processed/hillstrom/train.parquet` and `test.parquet` must exist. If they are missing: `pip install -e .` then `python -m causal_prep.run hillstrom`. |
| Address already in use | The app picks the next free port and prints the address. Use that one. |
| Anything else | Copy the text from the black window and send it to the team. |

## What you are looking at
- **Data:** Hillstrom email experiment, 64,000 customers, emailed or held back at random. The app learns from 51,200 and tests on 12,800 it has never seen.
- **The result to trust:** the model's average lift per email (+0.49 points) matches what the experiment measured (+0.50). That is the correctness check.
- **The result to be honest about:** only about 1 in 110 customers buys, so the data can't yet prove the model ranks customers better than chance. The app says "Not proven" rather than hiding it. Fixing that is the next stage of the project (see `docs/build_roadmap.md`).
- **Cost per email ($0.10) is an assumption.** Change it in the app.
- **The dashboards project, the experiment checks.** Dashboard counts come from the model's estimate for each held-out customer, scaled to the list size you set. The plan table also shows what each plan *measured* on the held-out experiment, so you can see where the two agree.
- **Anything marked *synthetic* is assumed, not measured:** gross margin, unsubscribe and complaint rates, profit lost per unsubscribe, the industry benchmarks, and the week-to-week noise in the rollout charts. Edit them under Operations → Assumptions.

## For developers
- Engine: `gui/engine.py`. It calls the real library code in `src/learners/` and `src/evaluation/`. Server: `gui/server.py` (standard library only). Front end: `gui/static/`.
- Tests: `python -m pytest -q`.
