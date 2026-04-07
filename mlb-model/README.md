# MLB Betting Model v5 FINAL

---

## ⚠️ LEGAL DISCLAIMER

**Sports betting laws vary by jurisdiction.** As of 2025, Alabama does not have legal, regulated sports betting. The nearest legal option for Alabama residents is **Tennessee** — online apps including DraftKings, FanDuel, and BetMGM operate statewide. Geolocation activates when physically in Tennessee; no casino required.

**OFFSHORE BOOKS:** Offshore sportsbooks operate without US state licenses. Risks include:
- Withdrawal delays and limits ($2,000–$3,000/week typical)
- Account closure for consistent winners (no regulatory recourse)
- Complex tax treatment — consult a tax professional
- CLV benchmarks against offshore books have reduced signal quality vs Pinnacle

**PAPER TRADING REQUIREMENT:** Run the system in paper trading mode for a **minimum of 4 weeks** before committing real money. Switch `PAPER_TRADING_MODE = False` only after confirming positive CLV over that period.

**This tool is for research and analytical purposes only. Not financial or legal advice. Users are solely responsible for compliance with all applicable laws.**

---

## Overview

A production-grade MLB betting probability model incorporating all known signals for pregame moneyline, run line, totals (F5, team totals, first inning), and strikeout prop prediction. Features portfolio Kelly correct bet sizing, SHAP explainability, opening line alerts, and a full React dashboard.

---

## Architecture

| Component | Description |
|-----------|-------------|
| `pipeline/` | Data ingestion: games, stats, Statcast, lineups, injuries, umpires, weather, odds |
| `features/` | Feature engineering: 21 modules covering all signal categories |
| `models/` | Logistic + Poisson + XGBoost ensemble with SHAP explainability |
| `market/` | Line shopping, steam detection, CLV, arbitrage, opening line alerts |
| `tracker/` | Bet logging, CLV tracking, portfolio Kelly, bankroll projector |
| `model_health/` | Retrain cadence, overfit monitoring, feature drift |
| `alternate_markets/` | First inning, team totals, live model, K props |
| `api/` | Flask REST API with APScheduler background jobs |
| `frontend/` | React/Vite dashboard with SHAP panels, bankroll projector, paper trading |

---

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Edit .env — set USER_STATE, ODDS_API_KEY, etc.

# 3. Initialize database
python -c "from tracker.db import create_all_tables; create_all_tables()"

# 4. Run the pipeline (paper trading mode, no real bets)
python run_pipeline.py

# 5. Start the API server
python api/server.py
# API runs at http://localhost:5000

# 6. Start the frontend (new terminal)
cd frontend
npm install
npm run dev
# Dashboard at http://localhost:5173
```

---

## Configuration

Key settings in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `PAPER_TRADING_MODE` | `True` | Must be True for 4+ weeks before going live |
| `KELLY_FRACTION` | `0.25` | Quarter Kelly — conservative sizing |
| `MAX_BET_UNITS` | `3.0` | Hard cap per single bet |
| `MAX_SIMULTANEOUS_EXPOSURE` | `0.10` | Max 10% of bankroll open at once |
| `MIN_EDGE` | `0.03` | Minimum juice-adjusted edge to flag as value |
| `DATABASE_URL` | `sqlite:///mlb_model.db` | SQLite (dev) or PostgreSQL (prod) |
| `USER_STATE` | `AL` | Your US state abbreviation |
| `CLV_BENCHMARK_PRIORITY` | Pinnacle first | CLV is measured against sharpest available book |

---

## Paper Trading

**Do not skip this step.**

1. Set `PAPER_TRADING_MODE = True` in `config.py` (default)
2. Run the pipeline daily for at least 4 weeks
3. Track CLV — if average CLV is positive after 50+ bets, the model is beating the closing line
4. Check readiness: `python paper_trading_report.py`
5. When all checks pass, update `PAPER_TRADING_MODE = False` in `config.py` and `.env`

**What to look for:**
- Avg CLV > 0% means you're consistently getting better-than-closing prices
- Win rate alone is noisy — CLV is the primary signal at < 500 bets
- Negative CLV for 3+ consecutive weeks = model issues, investigate before going live

---

## Beat Reporters (Manual Intel)

**Why this matters:** The official MLB injury/lineup feed lags beat reporters by **30–90 minutes**. Sharp books have people monitoring these accounts. You should too.

`data/reference/beat_reporters.csv` lists 2–3 reporters per team. During the **90-minute pre-game window** for games you have bets on, monitor the home/away team reporters on Twitter/X.

**Keywords to watch:** scratch, OUT, not in lineup, day-to-day, IL, won't pitch

**Automation:** The Twitter/X API Basic tier ($100/month) would enable automated monitoring. Without it, this is a manual process. If you have API access, add `fetch_beat_reporters.py` that monitors the handles in the reference file for these keywords.

---

## Tennessee Proximity Note (Alabama Users)

Alabama does not have legal sports betting as of 2025. **If you are physically in Tennessee:**

1. Set `USER_STATE=TN` in your `.env` file
2. Geolocation activates at the Tennessee state line — no casino required
3. **DraftKings, FanDuel, BetMGM** all operate statewide in Tennessee

The model treats Tennessee accounts as regulated US books (not offshore mode).

---

## Offshore Book Risks

If betting from a state where no regulated options exist:

- **Withdrawal limits:** Typically $2,000–$3,000/week. Consistent winners often get reduced to lower limits.
- **Account closure:** Offshore books can and do close accounts of consistent winners with no regulatory recourse.
- **Tax treatment:** Offshore winnings are taxable US income. Track with `tracker/tax_ledger.py`. Consult a tax professional.
- **CLV quality:** Offshore books (Bovada, BetOnline) are softer markets. CLV benchmarked against them is less meaningful than Pinnacle CLV. The model uses `CLV_BENCHMARK_PRIORITY` — Pinnacle first.

---

## Portfolio Kelly

**Why single-bet Kelly is wrong when multiple bets are open simultaneously:**

Single-bet Kelly assumes your entire bankroll is allocated to one bet. When you have 5 bets open at once, the correct adjustment is approximately:

```
portfolio_kelly = single_kelly / sqrt(N_bets)
```

For N=5 simultaneous bets, each bet gets ~45% of its single-bet Kelly stake. This is implemented in `tracker/bankroll.py:portfolio_kelly()`.

**Hard cap:** `MAX_SIMULTANEOUS_EXPOSURE = 0.10` — never more than 10% of bankroll open across all bets simultaneously.

---

## SHAP Explainability

Every game prediction includes a SHAP explanation showing **why** the model assigned that probability.

- Click **"Why this prediction?"** on any game card to expand the SHAP panel
- Green bars = features that pushed probability toward home win / over
- Red bars = features that pushed toward away win / under
- **Feature group attribution** shows which categories (pitching, offense, park/weather, etc.) are driving the model

**Never bet a number you can't explain.** If the top SHAP driver is an unexpected feature, investigate before betting.

---

## Data Sources

| Source | Refresh | Stale After | Consequence If Stale |
|--------|---------|-------------|---------------------|
| Lineups (MLB API) | Every 15 min | 30 min | Predictions skip affected games |
| Odds | Every 60 min | 90 min | Edge calculations unreliable |
| Injuries | Every 30 min | 60 min | CI widened 1.25x |
| Weather (NWS) | Every 30 min within 3h | 45 min | Wind/temp features use fallback |
| Statcast / xFIP | Nightly | 26h | Pitcher features use prior values |
| Park factors | Offseason only | Annual | Cached; very stable |
| Trades | Daily 9am | 25h | Trade instability flag may lag |

---

## Database Migration (SQLite → PostgreSQL)

```bash
# Create PostgreSQL database first
createdb mlb_model

# Run migration
python migrate_to_postgres.py \
    --source sqlite:///mlb_model.db \
    --target postgresql://user:pass@localhost/mlb_model

# Verify row counts are printed, then update .env:
# DATABASE_URL=postgresql://user:pass@localhost/mlb_model
```

---

## Model Health

- **Overfit gate:** Hard stop if `train_AUC - cv_AUC > 0.07`. Model won't save. Increase regularization and retrain.
- **VIF pruning:** Every retrain removes features with VIF > 10.0 (except core features). Removed features logged.
- **Retrain triggers:** CLV erosion over 100 bets, mandatory March 1 retrain, feature drift (PSI > 0.20), group attribution shift.
- **Era segmentation:** Post-2023 rule changes (shift ban, pitch clock) weighted 3x vs pre-2023 data.

---

## Disclaimer

This tool is for research and analytical purposes only. Sports betting involves significant financial risk. Past model performance does not guarantee future results. Users are solely responsible for compliance with all applicable laws and regulations.
