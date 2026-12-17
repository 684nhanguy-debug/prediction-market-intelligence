# Setup guide (first time with GitHub, Actions and Streamlit)

Everything below is free. Steps marked **(done)** were already completed on this Mac.

## 1. GitHub CLI: install and log in **(done)**

For reference, on a new Mac:

```bash
brew install gh          # installs the GitHub command-line tool
gh auth login            # choose GitHub.com → HTTPS → "Login with a web browser"
gh auth status           # should say "Logged in to github.com account <you>"
```

## 2. Create the public repo and push **(done)**

From the project folder:

```bash
git init -b main
git add -A
git commit -m "Initial commit"
gh repo create prediction-market-intelligence --public --source=. --remote=origin --push
```

`.gitignore` keeps `.env`, `.venv/`, `__pycache__/` and the database out of the main branch.

## 3. Add your FRED key as a GitHub Secret (optional, recommended)

The pipeline works without a key (it uses FRED's public CSV download). With a key it uses the
official API, which is more reliable.

1. Get a free key: <https://fred.stlouisfed.org/docs/api/api_key.html> → "Request API Key"
   (needs a free FRED account).
2. Open your repo on GitHub → **Settings** → **Secrets and variables** → **Actions**.
3. Click **New repository secret**. Name: `FRED_API_KEY`. Value: paste the key. **Add secret**.

Or from Terminal (it will prompt you to paste the key, which keeps it out of your shell history):

```bash
gh secret set FRED_API_KEY
```

Secrets are encrypted; workflow logs show them as `***`. Never put keys in code or commit `.env`.

## 4. The daily GitHub Actions job

`.github/workflows/daily.yml` runs every day at 15:00 UTC (7am Pacific). It:
1. installs Python and the requirements, runs the unit tests,
2. downloads yesterday's database from the `data` branch,
3. runs `python -m src.pipeline daily` (fresh data → predictions → signals → paper trades → backtest),
4. compresses the database and force-pushes it to the `data` branch as a single commit (`pmi.db.gz`).

Why a separate `data` branch? A database committed to `main` every day would add a full copy to
the repo history each time (gigabytes within a year). The `data` branch is overwritten daily,
so the repo stays small, and the database is still a normal file anyone can download.

**Run it by hand:** repo → **Actions** tab → **Daily pipeline** → **Run workflow**. Or:

```bash
gh workflow run "Daily pipeline"
gh run watch            # live progress
```

**If a run fails:** click the red ❌ run → the failed step shows the error log.

## 5. Deploy the dashboard on Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and click **Continue with GitHub**. Authorize Streamlit
   (it asks for access to your repos so it can read the app code).
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `684nhanguy-debug/prediction-market-intelligence`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **App URL:** pick a name, e.g. `prediction-market-intelligence`
4. Open **Advanced settings** → **Python version: 3.12** → Save.
5. Click **Deploy**. The first build takes 2–4 minutes.

The app downloads the latest database from the `data` branch on startup and refreshes it
hourly, so it updates itself after each daily run. No secrets are needed for the dashboard.

6. Copy the app URL into the README's "Live dashboard" line and commit:

```bash
git add README.md && git commit -m "Add live dashboard link" && git push
```

**If the app shows an error:** in the Streamlit Cloud dashboard click **Manage app** (bottom
right of the app) to read the logs; **Reboot app** after fixing.

## 6. Run everything locally

```bash
cd ~/Documents/prediction-market-intelligence
source .venv/bin/activate
python -m src.pipeline daily
streamlit run app/streamlit_app.py      # opens http://localhost:8501
pytest
```
