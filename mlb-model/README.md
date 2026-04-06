# MLB Betting Probability Model

A full-stack MLB betting model system using sabermetrics, Poisson regression, logistic regression, and XGBoost — with a React dashboard for game viewing and bet tracking.

---

## Project Overview

| Component | Purpose |
|---|---|
| `pipeline/` | Fetches games, stats, odds, and weather data |
| `features/` | Bill James sabermetric feature engineering |
| `models/` | Logistic, Poisson, and XGBoost models + ensemble |
| `tracker/` | SQLite bet database with CLV and ROI analytics |
| `api/` | Flask REST API serving model outputs |
| `frontend/` | React/Vite dashboard |

---

## Setup

### 1. Python environment

```bash
cd mlb-model
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Environment variables

Copy `.env` and fill in your API keys:

```bash
# .env
ODDS_API_KEY=your_key_here     # from the-odds-api.com (free tier: 500 req/month)
WEATHER_API_KEY=your_key_here  # not required — Open-Meteo is free with no key
```

The Odds API free tier: https://the-odds-api.com
Weather (Open-Meteo, free, no key needed): https://open-meteo.com

### 3. Initialize database

```bash
python -c "from tracker.db import init_db; init_db()"
```

---

## Running the Pipeline

Train all models end-to-end:

```bash
python run_pipeline.py
```

This will:
1. Fetch all season game results (2019–present, skipping 2020) via pybaseball
2. Fetch team batting, pitching, and individual pitcher stats
3. Build the feature matrix for all historical games
4. Train the logistic regression model with TimeSeriesSplit CV
5. Train the Poisson GLM for run totals
6. Train XGBoost with hyperparameter search
7. Print AUC and Brier scores for each model
8. Run a flat-bet backtest on the most recent season

Expect the first run to take 10–30 minutes depending on network speed (pybaseball pulls from Baseball Reference and FanGraphs).

---

## Starting the API

```bash
python api/server.py
```

API runs at `http://localhost:5001`. Endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/games/today` | Today's games with predictions |
| GET | `/api/games/<YYYY-MM-DD>` | Games for a specific date |
| GET | `/api/game/<id>` | Full report for one game |
| POST | `/api/bets` | Log a bet |
| PUT | `/api/bets/<id>/settle` | Settle a bet with result + closing odds |
| GET | `/api/bets` | Bet history (filters: status, bet_type, dates) |
| GET | `/api/stats/summary` | Overall P&L, ROI, win rate |
| GET | `/api/stats/by-type` | Performance by bet type |
| GET | `/api/stats/by-month` | Monthly P&L |
| GET | `/api/stats/clv` | CLV report and model validity |
| GET | `/api/model/features` | XGBoost feature importances |

---

## Starting the Frontend

```bash
cd frontend
npm install
npm run dev
```

Dashboard runs at `http://localhost:5173`.

Pages:
- **Dashboard** — P&L summary, ROI chart, open bets, recent results
- **Games** — Browse any date's games with model probabilities and value bet flags
- **Bet Tracker** — Full bet history, filters, CLV histogram, performance by type
- **Model Insights** — Feature importances, calibration chart, CLV analysis, model validity

---

## Model Architecture

### Logistic Regression
Predicts P(home win) and P(home covers -1.5). Uses L2 regularization with StandardScaler. Validated with TimeSeriesSplit (no look-ahead bias).

### Poisson Regression (most important for totals)
Models each team's run output as an independent Poisson process using a GLM. The joint distribution matrix gives exact probabilities for any total/run-line outcome. Expected run lambda is driven by opposing pitcher xFIP, team wRC+, park, and weather.

### XGBoost
Gradient boosted classifier with RandomizedSearchCV over hyperparameters. Provides feature importances and serves as a second opinion on moneyline probability.

### Ensemble
Weighted average: **30% logistic + 50% Poisson + 20% XGBoost** for moneylines. Totals use Poisson exclusively. The Poisson model is weighted highest because it has the most theoretically sound structure for run-scoring prediction.

---

## Feature Engineering

All features are derived from Bill James sabermetrics:

| Feature | Description |
|---|---|
| `pyth_diff` | Pythagorean win% differential (30-day rolling) |
| `sp_xfip_diff` | Starter xFIP differential (40% season, 60% last 3 starts) |
| `home_bullpen_xfip` | Home bullpen xFIP (7-day rolling relief appearances) |
| `wrc_matchup_diff` | wRC+ advantage vs pitcher handedness |
| `home_babip_luck` | Team BABIP minus .300 (regression indicator) |
| `wind_out` | Wind blowing out to OF (boosts HR, increases totals) |
| `is_back_to_back` | Playing on zero rest (disadvantage) |

---

## Closing Line Value (CLV)

CLV is the primary long-run validation metric. When you log a bet, you record the odds you got. When you settle it, you enter the closing line. If you consistently get better odds than the closing line, your edge is real — the market hasn't yet priced in what you know.

**CLV > 0** = you beat the closing number = real edge  
**Avg CLV > 0 over 50+ bets** = statistically significant model edge

The Model Insights page shows CLV distribution and runs a z-test to determine if the model's edge is statistically significant at 95% confidence.

---

## Data Sources and Licenses

- **pybaseball** — Scrapes Baseball Reference and FanGraphs. Data is for educational/research use per those sites' terms.
- **The Odds API** — https://the-odds-api.com — Free tier: 500 requests/month.
- **Open-Meteo** — https://open-meteo.com — Free, no API key required. CC BY 4.0 license.

---

## Disclaimer

This tool is for **educational and research purposes only**. Sports betting involves substantial financial risk. Model outputs are probabilistic estimates, not guarantees. Past backtest performance does not predict future results. Always gamble responsibly and within your jurisdiction's laws.
