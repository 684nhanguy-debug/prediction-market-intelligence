# Prediction Market Intelligence Engine

**Estimate my own probability for Kalshi event contracts, compare it with the market's implied
probability, flag mispricings, paper-trade them, and prove it with an out-of-sample backtest plus
live tracking.** Sports · economics · weather · politics. Free data only. Paper trading only.

**Live dashboard:** _(deploying to Streamlit Community Cloud)_ · **Updated daily** by GitHub Actions

---

## Results (walk-forward, out-of-sample)

<!-- RESULTS:START -->
Out-of-sample window: **2023-05-09 → 2026-12-17**, **3,444 resolved Kalshi markets**. Run at 2026-12-17T10:06:46Z UTC.

**Forecast accuracy** (Brier score, lower is better)

| Scope | Markets | Mine (blend) | Market | Stats-only model |
|---|---:|---:|---:|---:|
| **All** | 3,444 | 0.1645 | 0.1645 | 0.1941 |
| ECONOMICS | 537 | 0.1000 | 0.1000 | 0.1760 |
| SPORTS | 1,985 | 0.2070 | 0.2071 | 0.2158 |
| WEATHER | 922 | 0.1104 | 0.1103 | 0.1580 |
| KXCPI | 103 | 0.0692 | 0.0692 | 0.1810 |
| KXCPICORE | 64 | 0.1213 | 0.1213 | 0.1460 |
| KXCPIYOY | 150 | 0.0547 | 0.0547 | 0.2078 |
| KXHIGHNY | 922 | 0.1104 | 0.1103 | 0.1580 |
| KXPAYROLLS | 120 | 0.1781 | 0.1779 | 0.2085 |
| KXU3 | 100 | 0.0925 | 0.0925 | 0.1032 |
| NBA | 1,532 | 0.2017 | 0.2017 | 0.2117 |
| NFL | 453 | 0.2249 | 0.2251 | 0.2298 |

**Paper trading** ($10,000 bankroll per strategy, after Kalshi fees and the bid/ask spread)

| Strategy | Trades | Win rate | ROI on stake | Total return | Max drawdown | Sharpe | Sortino |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blend (market-anchored) | 0 | – | – | – | – | – | – |
| Raw model (stats only) | 1,115 | 37% | -6.3% | -88.9% | -95.0% | -1.52 | -2.31 |
| Longshot fade (rules) | 118 | 97% | +4.9% | +11.9% | -2.5% | 2.61 | 2.45 |
<!-- RESULTS:END -->

*Brier score = mean squared error of a probability (lower is better; 0.25 = coin flip).
"Market" = Kalshi mid-price at decision time. "Stats-only" = my model before it sees the price.
ROI = P&L / dollars staked, after Kalshi fees and paying the bid/ask spread.*

**What this shows, honestly:** _(filled in after the full backtest)_

---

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
- **Sports:** features from `src/features/sports.py` are built by walking games in time order and
  reading each team's state *before* adding that game's result: Elo (margin-of-victory, home edge,
  season regression), last-10 form and margin, season record, strength of schedule, home/away splits,
  rest days and back-to-backs, head-to-head, and loss quality (losses to weaker teams, average
  margin of defeat, wins over stronger teams). NBA: calibrated logistic regression + gradient
  boosting averaged. NFL (less data): compact regularized logistic regression.
- **Economics / weather / politics:** each forecaster outputs a mean and uncertainty for the number
  that will be reported, using only data published before the decision. A probability for every
  strike follows from a normal distribution with the official rounding applied.
  - Economics: trend/mean-reversion forecasts of CPI MoM, core CPI, payrolls; seasonal
    index projection for CPI YoY; uncertainty = this forecaster's own historical error.
  - Weather: Open-Meteo forecast issued the day before, bias-corrected per station from earlier
    settled days.
  - Politics: presidential approval as a random walk from the last settled value.
- **Market blend:** `logit(p) = logit(market) + c·(logit(mine) − logit(market))`, with `0 ≤ c ≤ 1`
  fitted (ridge-penalized toward 0) on earlier *settled* markets only. The market is the baseline and
  my model can only pull it toward its own view by as much as history justifies. It's the honest
  answer to "how much should I trust my model over the crowd?" (Two earlier designs, an
  unconstrained blend and one with a free intercept, overfit and lost money out of sample, so
  both were dropped.)
- **Calibration:** isotonic (≥2,000 training rows) or Platt scaling, via `CalibratedClassifierCV`.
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
| `app/streamlit_app.py` | The dashboard website. |
| `tests/` | Automatic checks that fees, sizing, rounding and the no-look-ahead rules are correct. |
| `.github/workflows/daily.yml` | Tells GitHub to run the pipeline every morning and publish the updated database. |

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline backfill     # first run: downloads history (~1-2 hours, rate-limited)
# or skip the backfill: download the latest database the daily job publishes
curl -L -o data/pmi.db https://raw.githubusercontent.com/684nhanguy-debug/prediction-market-intelligence/data/pmi.db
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
- **Execution is idealized.** Fills assume the quoted ask/bid at the decision hour with no
  depth limit, and decision times are fixed rules rather than the moment an edge appears.
- **Politics** covers presidential-approval markets only; elections need polling data that
  isn't freely available in a clean form.

## Next steps

- ALFRED vintages and Cleveland Fed inflation nowcasts for economics
- Player-level injury impact (minutes-weighted) once enough snapshots exist
- Order-book depth and limit-order (maker) simulation
- More series: MLB, NHL, college sports, more weather cities, rain/snow markets

---

MIT License · Paper trading only, not financial advice.
