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

## For developers
- Engine: `gui/engine.py`. It calls the real library code in `src/learners/` and `src/evaluation/`. Server: `gui/server.py` (standard library only). Front end: `gui/static/`.
- Tests: `python -m pytest -q`.
