# Prediction Market Intelligence Engine

**Estimate my own probability for Kalshi event contracts, compare it with the market's implied
probability, flag mispricings, paper-trade them, and prove it with an out-of-sample backtest plus
live tracking.** Sports · economics · weather · politics. Free data only. Paper trading only.

**Live dashboard:** _(deploying to Streamlit Community Cloud)_ · **Updated daily** by GitHub Actions

---

## Results (walk-forward, out-of-sample)

<!-- RESULTS:START -->
Out-of-sample window: **2023-05-09 → 2026-12-17**, **10,256 resolved Kalshi markets**. Run at 2026-12-17T22:27:51Z UTC.

**Forecast accuracy** (Brier score, lower is better)

| Scope | Markets | Mine (blend) | Market | Stats-only model |
|---|---:|---:|---:|---:|
| **All** | 10,256 | 0.1342 | 0.1342 | 0.1711 |
| ECONOMICS | 573 | 0.0976 | 0.0971 | 0.1701 |
| POLITICS | 481 | 0.0624 | 0.0624 | 0.1138 |
| SPORTS | 2,490 | 0.2067 | 0.2066 | 0.2169 |
| WEATHER | 6,712 | 0.1156 | 0.1156 | 0.1583 |
| KXAPRPOTUS | 481 | 0.0624 | 0.0624 | 0.1138 |
| KXCPI | 107 | 0.0675 | 0.0669 | 0.1877 |
| KXCPICORE | 72 | 0.1149 | 0.1158 | 0.1231 |
| KXCPIYOY | 157 | 0.0540 | 0.0533 | 0.2110 |
| KXHIGHAUS | 1,680 | 0.1146 | 0.1146 | 0.1530 |
| KXHIGHCHI | 1,776 | 0.1174 | 0.1174 | 0.1614 |
| KXHIGHMIA | 1,606 | 0.1183 | 0.1183 | 0.1620 |
| KXHIGHNY | 1,650 | 0.1121 | 0.1121 | 0.1567 |
| KXPAYROLLS | 127 | 0.1701 | 0.1688 | 0.1957 |
| KXU3 | 110 | 0.0939 | 0.0939 | 0.0960 |
| NBA | 1,909 | 0.2031 | 0.2030 | 0.2147 |
| NFL | 581 | 0.2186 | 0.2188 | 0.2242 |

**Paper trading** ($10,000 bankroll per strategy, after Kalshi fees and the bid/ask spread)

| Strategy | Fills | Orders | Filled | Win rate | ROI on stake | ROI 95% range | P(loss) | Profitable quarters | Total return | Max DD | Sharpe | Verdict |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| Blend | ideal | 1 | 1 | 0% | -100.0% | -100.0% to -100.0% | 100% | 0/0 | -1.4% | -1.4% | -1.31 | ❌ No edge |
| Blend | realistic | 1 | 1 | 0% | -100.0% | -100.0% to -100.0% | 100% | 0/0 | -0.2% | -0.2% | -1.31 | ❌ No edge |
| Blend | strict | 1 | 1 | 0% | -100.0% | -100.0% to -100.0% | 100% | 0/0 | -0.1% | -0.1% | -1.31 | ❌ No edge |
| Raw model | ideal | 2,310 | 2,310 | 39% | -6.4% | -14.7% to +2.0% | 93% | 1/5 | -99.9% | -99.9% | -3.49 | ❌ No edge |
| Raw model | realistic | 2,734 | 2,338 | 39% | -9.2% | -19.1% to +0.7% | 97% | 1/5 | -99.6% | -99.8% | -4.45 | ❌ No edge |
| Raw model | strict | 3,022 | 1,682 | 39% | -10.0% | -20.5% to +1.0% | 96% | 2/5 | -46.1% | -52.5% | -1.56 | ❌ No edge |
| Longshot fade | ideal | 1,165 | 1,165 | 93% | +1.9% | +0.4% to +3.4% | 1% | 4/4 | +58.0% | -10.6% | 2.28 | ✅ Real edge |
| Longshot fade | realistic | 1,216 | 1,043 | 93% | +2.0% | -1.0% to +4.7% | 9% | 4/4 | +13.4% | -5.6% | 1.14 | ⚠️ Inconclusive |
| Longshot fade | strict | 1,288 | 804 | 93% | +2.1% | -3.6% to +6.5% | 20% | 3/4 | +6.3% | -4.0% | 0.78 | ⚠️ Inconclusive |

Brier score minus the market's (negative = more accurate than the market): blend +0.0000 (95% range -0.0000 to +0.0001), stats-only model +0.0369 (95% range +0.0333 to +0.0407).
<!-- RESULTS:END -->

*Brier score = mean squared error of a probability (lower is better; 0.25 = coin flip).
"Market" = Kalshi mid-price at decision time. "Stats-only" = my model before it sees the price.
ROI = P&L / dollars staked, after Kalshi fees and paying the bid/ask spread.*

**What this shows, honestly:**
1. **Kalshi prices are hard to beat with free data.** After an accuracy-first rebuild (every factor
   kept only if it improved out-of-sample accuracy), my stats-only models are still less accurate than
   the market in every category. The market-anchored blend therefore stays close to the price: its
   Brier score equals the market's, and it almost never finds a 5-point edge. That's the correct outcome.
2. **Trusting your own model is ruinous.** Trading the stats model's disagreements outright loses the
   whole paper bankroll under every fill assumption.
3. **The favorite-longshot bias is real, but thin.** Cheap contracts win less often than their price
   implies. Fading that bias was profitable in every quarter, but realistic fills (only ~27% of desired
   contracts were actually available) shrink it to a ~2¢-per-dollar edge whose 95% range still touches
   zero. The verdict is **inconclusive**, so the bot doesn't trade it live yet. It needs more history
   (it accumulates daily) or better execution before it counts as a proven edge.

### How realistic fills and the confidence checks work

- **Fills.** "Ideal" assumes every order fills in full at the quoted ask. "Realistic" checks Kalshi's
  actual trade history: an order fills only up to **25% of the contracts other buyers really bought
  on the same side, at our price or better, in the 2 hours after the decision**. If nobody did, the
  order doesn't fill. "Strict" uses 10% within 1 hour.
- **Confidence.** ROI's 95% range comes from a bootstrap that resamples whole trading *days* (bets
  on the same day aren't independent). A strategy gets **"Real edge"** only with 100+ filled trades,
  a 95% range entirely above zero, and a profit in at least 60% of quarters (with 20+ trades).
  Only "Real edge" strategies paper-trade live.

## What I tested and rejected

Every idea goes through the same walk-forward, no-look-ahead test. These didn't earn a place:

| Idea | Result | Why it was dropped |
|---|---|---|
| **Intraday weather model** (temperatures observed so far + forecast for the remaining hours, at 10am/noon/2pm/4pm) | 33,686 market-hours, all 4 cities: market more accurate at every hour (e.g. 2pm Brier 0.052 vs. 0.106; 95% ranges far from zero); blend learned ~0 weight | Free historical station data is hourly, so it misses peaks between readings. Active traders watch 1–5 minute feeds and the newest model runs, so the market sees the high first. (`scripts/evaluate_intraday_weather.py`) |
| **Gradient boosting, head-to-head, loss quality, schedule strength, home/away splits** (sports) | Made out-of-sample predictions worse | Noise on top of Elo, rest and form. (`scripts/ablation_sports.py`) |
| **Team "choke" factor** (close-game record vs. overall record) | No relationship with market mispricing (NBA r = −0.001, NFL r = 0.02) | Close-game luck is already priced correctly. |
| **Longshot bias measured per category** | Same realistic-fill result as pooling (+13.4% vs. +13.4%) | Extra complexity, no gain. |
| **Bracket arbitrage** (buy/sell every bracket of a weather day) | Profitable after fees and spread in 1 of 3,498 day-hours | Brackets are overpriced by ~4 points in total, but the spread and fees eat it. |
| **Rescaling bracket prices to sum to 100%** | Brier 0.06405 → 0.06398 (consistent but ~0.1%) | Real but too small to justify the extra plumbing. |

## How it works

```mermaid
flowchart LR
    subgraph Sources["Free data sources"]
        K[Kalshi public API<br/>markets · candles · results]
        E[ESPN JSON<br/>schedules · scores · injuries]
        N[Google News RSS<br/>+ VADER sentiment]
        F[FRED<br/>CPI · payrolls · unemployment]
        W[Open-Meteo archive + NWS<br/>temperature forecasts]
    end
    Sources -->|daily, timestamped| DB[(SQLite<br/>data/pmi.db)]
    DB --> FE[Point-in-time features<br/>Elo · form · rest · H2H<br/>macro trend · forecast error]
    FE --> M1[Stats-only models<br/>calibrated LR + GBM<br/>or distribution forecasts]
    M1 --> M2[Market blend<br/>learns trust: me vs. crowd]
    DB --> S[Rules-based signals<br/>momentum · volume · longshot]
    M2 --> T[Edge > 5 pts?<br/>¼ Kelly · caps · fees]
    T --> P[(Paper trades)]
    M2 --> BT[Walk-forward backtest<br/>Brier · calibration · ROI · Sharpe]
    P & BT & S --> D[Streamlit dashboard]
```

**1. Data layer** (`src/data/`): every row is stored with a UTC `fetched_at` timestamp so it's
provable what was known before a market resolved.

| Source | What | Key? |
|---|---|---|
| Kalshi `/markets`, `/historical/markets`, candlesticks | prices, quotes, volume, outcomes | none |
| ESPN `site.api.espn.com` | NBA & NFL schedules, final scores (2022→), injury reports | none |
| Google News RSS | team headlines → VADER sentiment + flags (trade, coaching, injury, discipline, locker room) | none |
| FRED (`fredgraph.csv`, or API with key) | CPI, core CPI, payrolls, unemployment | optional, free |
| Open-Meteo previous-runs API | the temperature forecast **as issued ~24h before**, an honest archive for backtests | none |
| NWS `api.weather.gov` | official forecast, snapshotted daily | none |

**2. Forecasting models** (`src/models/`)
- **Accuracy-first factor selection.** Every candidate factor was tested by *ablation*: retrain
  without it, walk forward out of sample, and keep it only if it improved the Brier score in **both
  halves** of the test period. Factors that added noise were removed. The scripts are in `scripts/`.

  | Model | Kept | Removed (hurt accuracy) | Brier before → after |
  |---|---|---|---|
  | NBA (4,366 games) | Elo, rest/back-to-backs, last-10 form & margin; logistic regression | gradient boosting, head-to-head, loss quality, schedule strength, home/away splits, season record | 0.2137 → **0.2118** |
  | NFL (1,017 games) | Elo only | everything else | 0.2217 → **0.2197** |
  | Weather (8,422 markets) | 30-day station bias correction | 90-day window; no correction (0.1477) | 0.1353 → **0.1327** |
  | Economics (2,336 markets) | 12-month average for monthly changes; "no change" for levels | 3-month/last-value rules, trend-following | 0.1126 → **0.1095** |

- **Sports:** features are built by walking games in time order and reading each team's state
  *before* adding that game's result (`src/features/sports.py`). Elo uses margin of victory, a home
  edge and between-season regression. Calibrated with isotonic or Platt scaling.
- **Economics / weather / politics:** each forecaster outputs a mean and uncertainty for the number
  that will be reported, using only data published before the decision. A probability for every
  strike follows from a normal distribution with the official rounding applied.
  - Economics: trailing 12-month average for CPI MoM, core CPI and payrolls; last value for
    unemployment; seasonal index projection for CPI YoY. Uncertainty = this forecaster's own
    historical error.
  - Weather: Open-Meteo forecast issued the day before, bias-corrected per station from the last
    30 settled days (hourly forecasts miss the true peak, so they run 1–3°F cold).
  - Politics: presidential approval as a random walk from the last settled value.
- **Injuries and news** are collected daily and shown as context, but are **not** used in the
  prediction yet: there's no history to validate them, and an untested factor can only hurt accuracy.
- **Market blend:** `logit(p) = logit(market) + c·(logit(mine) − logit(market))`, with `0 ≤ c ≤ 1`
  fitted (ridge-penalized toward 0) on earlier *settled* markets only. The market is the baseline and
  my model can only pull it toward its own view by as much as history justifies. It's the honest
  answer to "how much should I trust my model over the crowd?" (Two earlier designs, an
  unconstrained blend and one with a free intercept, overfit and lost money out of sample, so
  both were dropped.)
- **Explanations:** top factors per market as signed log-odds contributions.

**3. Rules-based signals** (`src/signals/rules.py`): sharp moves (≥8¢ in 24h), volume spikes
(≥3× trailing hourly), favorite-longshot flags (≤15¢), and model/market divergence (>5 pts).

**4. Edge detection + paper trading** (`src/trading/sizing.py`): trade when |mine − market| > 5 pts
*and* the trade is still +EV after paying the ask (or 1 − bid for NO) plus Kalshi's taker fee
`ceil(0.07 × contracts × P × (1−P))`. Size with 0.25× Kelly, max 2% of bankroll per trade, 20%
open per category, one position per event, skip spreads wider than 6¢ or prices outside 5–95¢.

**5. Walk-forward backtest** (`src/backtest/`): time is cut into 14-day windows. Each window's
models are trained only on games finished 6+ hours before the window starts, and the blend only on
markets that had *settled* before it; prices come from the last hourly candle that closed before
the decision time (sports: 60 min before tip-off; weather: 1am local on the day; economics: 24h
before release). Trades are simulated in time order, settling as markets close. Three strategies
run on the same markets, each with its own $10,000 paper bankroll:

| Strategy | "My probability" is… | Trades when |
|---|---|---|
| **Blend** (main) | market-anchored blend above | edge > 5 pts and +EV after fees |
| **Raw model** | the stats-only model, trusted outright | edge > 5 pts and +EV after fees |
| **Longshot fade** | price adjusted by the favorite-longshot bias measured on *earlier* settled markets (≤15¢ / ≥85¢ only) | edge > 2 pts and +EV after fees |

**6. Dashboard** (`app/streamlit_app.py`): today's flagged mispricings with factors and source
links; performance (Brier vs. market, calibration, P&L curve, per-category table); signals
(momentum, volume, longshot), plus an empirical test of the favorite-longshot bias on Kalshi.

## Repository layout

```
src/
  config.py            all thresholds and settings in one place
  pipeline.py          the daily job: python -m src.pipeline daily | backfill | backtest
  data/                Kalshi, ESPN, news, FRED and weather clients + SQLite storage
  features/            point-in-time sports features, market state at decision time, market↔game matching
  models/              sports models, threshold forecasters, market blend
  signals/             transparent rules-based flags
  trading/             fees, Kelly sizing, settlement
  backtest/            walk-forward engine and metrics
app/streamlit_app.py   dashboard
tests/                 unit tests (fees, Kelly, no-look-ahead, rounding, metrics)
.github/workflows/     daily GitHub Actions job
```

## What each file does (plain English)

| File | In plain English |
|---|---|
| `src/config.py` | The control panel: which Kalshi series to track, edge threshold, Kelly fraction, caps, fees. |
| `src/pipeline.py` | The daily "do everything" script: download → predict → signals → paper trades → backtest. |
| `src/data/db.py` | Creates the SQLite database tables and saves rows with timestamps. |
| `src/data/http.py` | Makes web requests politely (retries, and stays under Kalshi's rate limit). |
| `src/data/kalshi.py` | Downloads Kalshi markets, prices and hourly price history. |
| `src/data/espn.py` | Downloads NBA/NFL schedules, final scores and today's injury reports. |
| `src/data/news.py` | Pulls team headlines from Google News and scores their tone with VADER. |
| `src/data/fred.py` | Downloads CPI, payrolls and unemployment history from FRED. |
| `src/data/weather.py` | Downloads temperature forecasts (as issued a day earlier, plus today's NWS forecast). |
| `src/features/matching.py` | Figures out which real game each Kalshi sports market is about. |
| `src/features/sports.py` | Turns past results into pre-game stats (Elo, form, rest, head-to-head…) with no peeking. |
| `src/features/market.py` | Reads what the market believed at decision time: price, spread, momentum, volume. |
| `src/models/sports.py` | The sports prediction models and the market-anchored blend. |
| `src/models/threshold.py` | Forecasts for "will X be above K?" markets (economics, weather, politics). |
| `src/signals/rules.py` | Simple, transparent flags: big moves, volume spikes, longshots, model disagreement. |
| `src/trading/sizing.py` | Kalshi's fee formula, Kelly bet sizing, caps, and how a trade pays out. |
| `src/backtest/dataset.py` | Builds the sports backtest table: one row per game with features, price and result. |
| `src/backtest/threshold.py` | The same for economics, weather and politics markets. |
| `src/backtest/walkforward.py` | Replays history window by window, simulates the strategies, computes the metrics. |
| `src/backtest/metrics.py` | Brier score, log loss, calibration, drawdown, Sharpe and Sortino. |
| `src/trading/fills.py` | Decides how much of an order could really have filled, using Kalshi's trade history. |
| `src/data/tape.py` | Downloads that trade history around each decision. |
| `src/backtest/confidence.py` | Checks whether an edge is real: bootstrap ranges, profit by quarter, verdict. |
| `scripts/ablation_*.py` | The accuracy tests that decided which factors to keep. |
| `scripts/update_readme_results.py` | Rewrites this README's results tables from the database. |
| `app/streamlit_app.py`, `app/ui.py` | The dashboard website and its card designs. |
| `tests/` | Automatic checks that fees, sizing, rounding and the no-look-ahead rules are correct. |
| `.github/workflows/daily.yml` | Tells GitHub to run the pipeline every morning and publish the updated database. |

## Run it locally

New to GitHub Actions or Streamlit? See **[docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)** for every step
(secrets, the daily job, deploying the dashboard).


```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline backfill     # first run: downloads history (~1-2 hours, rate-limited)
# or skip the backfill: download the latest database the daily job publishes
curl -L https://raw.githubusercontent.com/684nhanguy-debug/prediction-market-intelligence/data/pmi.db.gz | gunzip > data/pmi.db
python -m src.pipeline daily        # afterwards: incremental update + predictions + paper trades
streamlit run app/streamlit_app.py
pytest
```

## Limitations

- **Markets are hard to beat.** With free data, the blend gives my models little or no weight:
  Kalshi prices already contain what Elo, form and naive macro/weather forecasts know.
- **Longshot fade is "picking up nickels".** It wins small amounts often and loses big
  occasionally; a short backtest can understate its tail risk.
- **History is short.** Kalshi's per-game sports markets start in 2025, so the backtest has a
  couple thousand games, not decades.
- **Injuries and news can't be backtested.** ESPN and Google News only expose the *current*
  state, so these are snapshotted daily from launch and shown as context; they'll become
  trainable features once enough history accumulates.
- **Economic data revisions.** FRED's default series are the latest revised values; a stricter
  version would use ALFRED first-release vintages (needs the free API key). No free consensus
  forecasts are used.
- **Fills are estimated, not observed.** The realistic model infers available liquidity from trades
  that actually happened, but it can't see the order book at decision time (Kalshi doesn't publish
  historical order books), and decision times are fixed rules rather than the moment an edge appears.
- **Politics** covers presidential-approval markets only; elections need polling data that
  isn't freely available in a clean form.

## Next steps

- ALFRED vintages and Cleveland Fed inflation nowcasts for economics
- Player-level injury impact (minutes-weighted) once enough snapshots exist
- Order-book depth and limit-order (maker) simulation
- More series: MLB, NHL, college sports, more weather cities, rain/snow markets

---

MIT License · Paper trading only, not financial advice.
