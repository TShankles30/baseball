import os
import sys
import time
import json
import signal
import random
import logging
import pickle
import threading
from datetime import date
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
from scipy.stats import nbinom
from playwright.sync_api import sync_playwright
from dotenv import load_dotenv

# ––––– ENV –––––

load_dotenv()
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]

# ––––– CONFIG –––––

BANKROLL: float = float(os.environ.get("BANKROLL", 10_000.0))
MAX_STAKE_FRAC: float = float(os.environ.get("MAX_STAKE_FRAC", 0.03))
MAX_DAILY_LOSS: float = float(os.environ.get("MAX_DAILY_LOSS", 0.10))
EDGE_THRESHOLD: float = float(os.environ.get("EDGE_THRESHOLD", 0.06))
SLEEP_INTERVAL: float = float(os.environ.get("SLEEP_INTERVAL", 2.0))
SLEEP_JITTER: tuple[float, float] = (0.5, 2.0)
WE_SIM_BLEND: float = float(os.environ.get("WE_SIM_BLEND", 0.6))
APPROVAL_TIMEOUT: int = int(os.environ.get("APPROVAL_TIMEOUT", 60))
BET_RESOLVE_DELAY: int = int(os.environ.get("BET_RESOLVE_DELAY", 10_800))
DRY_RUN: bool = os.environ.get("DRY_RUN", "false").lower() == "true"
HEADLESS: bool = os.environ.get("PLAYWRIGHT_HEADLESS", "true").lower() != "false"

# ––––– LOGGING –––––

Path("logs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("state").mkdir(exist_ok=True)

logging.basicConfig(
    filename="logs/bets.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# ––––– CUSTOM EXCEPTIONS –––––

class DailyLossLimitReached(Exception):
    pass

# =============================================================================
# ODDS UTILITIES
# =============================================================================

def american_to_decimal(american_odds: float) -> float:
    """Convert American odds to decimal (e.g. -150 → 1.667, +110 → 2.10)."""
    if american_odds > 0:
        return (american_odds / 100) + 1
    return (100 / abs(american_odds)) + 1


def implied_prob_no_vig(
    american_odds_home: float, american_odds_away: float
) -> tuple[float, float]:
    """
    Strip the book's margin and return fair implied probabilities.
    Returns (fair_home_prob, fair_away_prob).
    """
    raw_home = 1 / american_to_decimal(american_odds_home)
    raw_away = 1 / american_to_decimal(american_odds_away)
    total = raw_home + raw_away
    return raw_home / total, raw_away / total


def compute_pnl(stake: float, american_odds: float, won: bool) -> float:
    """Return net P&L based on actual decimal odds, not a flat ±stake."""
    decimal_odds = american_to_decimal(american_odds)
    return stake * (decimal_odds - 1) if won else -stake

# =============================================================================
# DATA FUNCTIONS
# =============================================================================

def prepare_bettable_data(
    player_stats: pd.DataFrame,
    game_lineups: pd.DataFrame,
    window: int = 14,
) -> pd.DataFrame:
    """
    Rolling window aggregation of player stats merged with today's lineup.
    Uses groupby + apply to avoid column-duplication bug in some pandas versions.
    NaN rows produced by the rolling window are dropped before merging.
    """
    df = player_stats.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["player", "date"])

    rolling = (
        df.groupby("player", group_keys=False)
        .apply(lambda g: g.set_index("date").rolling(window, min_periods=1).mean().reset_index())
    )
    rolling = rolling.dropna()
    today_lineup = game_lineups[["game_id", "player", "team"]]
    return rolling.merge(today_lineup, on="player", how="inner")

# =============================================================================
# RUN SIMULATION
# =============================================================================

def predict_runs_nb(
    lambda_runs: float, dispersion: float = 1.2, sims: int = 10_000
) -> np.ndarray:
    """
    Negative binomial simulation where E[X] = lambda_runs.

    scipy's nbinom(n, p) has mean = n * (1 - p) / p.
    Solving for p given n=dispersion and mean=lambda_runs:
        p = dispersion / (dispersion + lambda_runs)
    """
    if lambda_runs <= 0:
        return np.zeros(sims, dtype=int)
    p = dispersion / (dispersion + lambda_runs)
    return nbinom.rvs(dispersion, p, size=sims)


def simulate_game(
    home_score: float,
    away_score: float,
    lambda_home: float,
    lambda_away: float,
    innings_left: float = 9,
    sims: int = 10_000,
) -> float:
    """
    Monte-Carlo estimate of home win probability from current game state.
    Ties are split 50/50 to avoid systematic downward bias on home-win prob.
    """
    home_future = predict_runs_nb(lambda_home * innings_left / 9, sims=sims)
    away_future = predict_runs_nb(lambda_away * innings_left / 9, sims=sims)
    home_total = home_score + home_future
    away_total = away_score + away_future
    home_wins = home_total > away_total
    ties = home_total == away_total
    return float(np.mean(home_wins) + 0.5 * np.mean(ties))

# =============================================================================
# LIVE MODEL
# =============================================================================

def encode_state(outs: int, on_1b: bool, on_2b: bool, on_3b: bool) -> str:
    return f"{outs}_{int(on_1b)}{int(on_2b)}{int(on_3b)}"


def get_live_win_prob(
    inning: int,
    score_diff: int,
    base_out: str,
    table: pd.DataFrame,
    home_score: float,
    away_score: float,
    lambda_home_remaining: float,
    lambda_away_remaining: float,
) -> float:
    """
    Blend win-expectancy table lookup with Monte-Carlo simulation.
    WE_SIM_BLEND controls the table weight (1 - WE_SIM_BLEND = simulation weight).
    The fallback WE is clamped to [0, 1] to handle extreme score differences.
    """
    subset = table[
        (table["inning"] == inning)
        & (table["score_diff"] == score_diff)
        & (table["base_out"] == base_out)
    ]
    base_we = (
        float(subset["home_win_prob"].values[0])
        if len(subset) > 0
        else float(np.clip(0.5 + 0.03 * score_diff, 0.0, 1.0))
    )
    sim_prob = simulate_game(
        home_score, away_score, lambda_home_remaining, lambda_away_remaining
    )
    return WE_SIM_BLEND * base_we + (1 - WE_SIM_BLEND) * sim_prob

# =============================================================================
# RL BET SIZER
# =============================================================================

ACTIONS: list[float] = [0.005, 0.01, 0.02, 0.03]


class RLBetSizer:
    def __init__(self) -> None:
        self.q_table: dict[tuple, dict[float, float]] = {}

    def _state_key(self, state: dict) -> tuple:
        return tuple(round(float(v), 2) for v in state.values())

    def choose_action(self, state: dict, epsilon: float = 0.1) -> float:
        key = self._state_key(state)
        if random.random() < epsilon or key not in self.q_table:
            return random.choice(ACTIONS)
        return max(self.q_table[key], key=self.q_table[key].get)

    def update(self, state: dict, action: float, reward: float, alpha: float = 0.1) -> None:
        key = self._state_key(state)
        if key not in self.q_table:
            self.q_table[key] = {a: 0.0 for a in ACTIONS}
        if action not in self.q_table[key]:
            # Guard against spurious actions not in ACTIONS
            logging.warning(f"RL update called with unknown action {action}; skipping.")
            return
        old = self.q_table[key][action]
        self.q_table[key][action] = old + alpha * (reward - old)

    def save(self) -> None:
        with open("models/rl_q_table.pkl", "wb") as f:
            pickle.dump(self.q_table, f)
        logging.info("Q-table saved.")

    def load(self) -> None:
        try:
            with open("models/rl_q_table.pkl", "rb") as f:
                self.q_table = pickle.load(f)
            logging.info("Q-table loaded.")
        except FileNotFoundError:
            logging.info("No existing Q-table found — starting fresh.")
        except (pickle.UnpicklingError, EOFError) as e:
            logging.warning(f"Corrupted Q-table, starting fresh: {e}")

# =============================================================================
# STAKE MANAGEMENT
# =============================================================================

def clamp_stake(fraction: float, max_frac: float = MAX_STAKE_FRAC) -> float:
    """Enforce the maximum stake fraction cap."""
    return min(fraction, max_frac)

# =============================================================================
# FAIL-SAFES
# =============================================================================

def check_fail_safes(current_bankroll: float, initial_bankroll: float) -> None:
    """Raise DailyLossLimitReached instead of calling exit() directly."""
    if current_bankroll <= initial_bankroll * (1 - MAX_DAILY_LOSS):
        logging.critical("Max daily loss limit reached. Halting bot.")
        raise DailyLossLimitReached("Daily loss limit exceeded.")

# =============================================================================
# PERSISTENT DAILY STATE
# =============================================================================

DAILY_STATE_PATH = Path("state/daily_state.json")


def load_daily_state() -> dict:
    """
    Load today's persisted state (initial bankroll, already-bet game IDs).
    Resets automatically when the calendar date changes.
    """
    today = str(date.today())
    if DAILY_STATE_PATH.exists():
        try:
            data = json.loads(DAILY_STATE_PATH.read_text())
            if data.get("date") == today:
                return data
        except (json.JSONDecodeError, KeyError):
            pass
    # Fresh day or corrupted file
    return {"date": today, "initial_bankroll": BANKROLL, "already_bet": []}


def save_daily_state(state: dict) -> None:
    DAILY_STATE_PATH.write_text(json.dumps(state))

# =============================================================================
# BET LEDGER
# =============================================================================

BET_LEDGER_PATH = Path("logs/bet_ledger.csv")
_LEDGER_COLUMNS = [
    "timestamp", "game_id", "matchup", "edge", "fair_prob", "live_prob",
    "american_odds", "stake", "fraction", "won", "pnl", "bankroll_after",
]


def append_bet_ledger(record: dict) -> None:
    """Append a settled bet record to the CSV ledger."""
    row = pd.DataFrame([{col: record.get(col, "") for col in _LEDGER_COLUMNS}])
    write_header = not BET_LEDGER_PATH.exists()
    row.to_csv(BET_LEDGER_PATH, mode="a", header=write_header, index=False)

# =============================================================================
# TELEGRAM
# =============================================================================

def send_telegram_message(text: str, parse_mode: str = "Markdown") -> None:
    """Send a plain Telegram message (no buttons)."""
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": parse_mode},
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        logging.error(f"Telegram message failed: {e}")


def send_bet_alert(
    game: str, edge: float, stake: float, url: str, bet_id: str
) -> None:
    """Send a Telegram alert with Approve / Skip inline buttons."""
    msg = (
        f"🔥 *BET ALERT*\n"
        f"Game: {game}\n"
        f"Edge: {edge:.2%}\n"
        f"Stake: ${stake:,.2f}"
    )
    keyboard = {
        "inline_keyboard": [[
            {"text": "Approve ✅", "callback_data": f"approve|{bet_id}"},
            {"text": "Skip ❌", "callback_data": f"skip|{bet_id}"},
        ]]
    }
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": msg,
                "parse_mode": "Markdown",
                "reply_markup": keyboard,
            },
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        logging.error(f"Telegram send_bet_alert failed: {e}")


def wait_for_telegram_approval(
    bet_id: str, timeout_seconds: int = APPROVAL_TIMEOUT
) -> bool:
    """
    Long-poll Telegram getUpdates for a callback_query matching bet_id.
    Returns True if approved, False if skipped or timed out.
    Uses exponential backoff on API errors (capped at 30 s).
    """
    deadline = time.time() + timeout_seconds
    last_update_id: int | None = None
    backoff = 2.0

    while time.time() < deadline:
        remaining = deadline - time.time()
        poll_timeout = min(10, max(1, int(remaining)))
        params: dict = {
            "timeout": poll_timeout,
            "allowed_updates": ["callback_query"],
        }
        if last_update_id is not None:
            params["offset"] = last_update_id + 1

        try:
            resp = requests.get(
                f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates",
                params=params,
                timeout=poll_timeout + 5,
            )
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", backoff))
                logging.warning(f"Telegram rate-limited; sleeping {retry_after}s")
                time.sleep(retry_after)
                continue
            resp.raise_for_status()
            backoff = 2.0  # reset on success
            updates = resp.json().get("result", [])
            for update in updates:
                last_update_id = update["update_id"]
                cb_data = update.get("callback_query", {}).get("data", "")
                action, _, uid = cb_data.partition("|")
                if uid != bet_id:
                    continue  # stale callback from a previous alert
                if action == "approve":
                    logging.info(f"Bet {bet_id} approved via Telegram.")
                    return True
                if action == "skip":
                    logging.info(f"Bet {bet_id} skipped via Telegram.")
                    return False
        except requests.RequestException as e:
            logging.warning(f"Telegram polling error: {e}")
            time.sleep(min(backoff, 30))
            backoff = min(backoff * 2, 30)

    logging.info(f"Telegram approval timed out for bet {bet_id} — skipping.")
    return False


def send_daily_summary(bankroll: float, initial_bankroll: float) -> None:
    """Send an end-of-session P&L summary via Telegram."""
    pnl = bankroll - initial_bankroll
    pnl_pct = pnl / initial_bankroll * 100
    sign = "+" if pnl >= 0 else ""
    msg = (
        f"📊 *Daily Summary*\n"
        f"Starting bankroll: ${initial_bankroll:,.2f}\n"
        f"Ending bankroll:   ${bankroll:,.2f}\n"
        f"P&L: {sign}${pnl:,.2f} ({sign}{pnl_pct:.2f}%)"
    )
    send_telegram_message(msg)

# =============================================================================
# BET PLACEMENT
# =============================================================================

def place_bet(url: str, team: str, stake: float) -> bool:
    """
    Place bet via Playwright.
    Returns True on success, False on any failure.
    Uses explicit waits instead of fragile implicit timing.
    Browser is always closed, even on exception.
    """
    if DRY_RUN:
        logging.info(f"[DRY RUN] Would place ${stake:.2f} on {team} at {url}")
        return True
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=HEADLESS)
            try:
                context = browser.new_context(storage_state="state.json")
                page = context.new_page()
                page.goto(url, timeout=15_000)
                page.wait_for_selector(f"text={team}", timeout=8_000)
                page.click(f"text={team}")
                page.wait_for_selector("input.stake", timeout=8_000)
                page.fill("input.stake", str(stake))
                page.wait_for_selector("button.place-bet", timeout=5_000)
                page.click("button.place-bet")
                time.sleep(1.5)
            finally:
                browser.close()
        return True
    except Exception as e:
        logging.error(f"place_bet failed for {team} @ {url}: {e}")
        return False

# =============================================================================
# DELAYED RL REWARD QUEUE
# =============================================================================

@dataclass
class PendingBet:
    game_id: str
    matchup: str
    bet_state: dict
    raw_action: float   # pre-clamp RL action — used for Q-table update
    stake: float
    american_odds: float
    fair_prob: float
    live_prob: float
    edge: float
    fraction: float     # post-clamp fraction actually used for stake sizing
    resolve_after: float  # epoch timestamp


_pending_bets: list[PendingBet] = []
_pending_lock = threading.Lock()


def enqueue_pending_bet(
    game_id: str,
    matchup: str,
    bet_state: dict,
    raw_action: float,
    stake: float,
    american_odds: float,
    fair_prob: float,
    live_prob: float,
    edge: float,
    fraction: float,
    resolve_delay: int = BET_RESOLVE_DELAY,
) -> None:
    """Register a placed bet for later RL update once the game resolves."""
    bet = PendingBet(
        game_id=game_id,
        matchup=matchup,
        bet_state=bet_state,
        raw_action=raw_action,
        stake=stake,
        american_odds=american_odds,
        fair_prob=fair_prob,
        live_prob=live_prob,
        edge=edge,
        fraction=fraction,
        resolve_after=time.time() + resolve_delay,
    )
    with _pending_lock:
        _pending_bets.append(bet)
    logging.info(f"Bet {game_id} queued for result check in {resolve_delay}s.")


def process_pending_bets(
    rl: RLBetSizer,
    bankroll_ref: list[float],
    initial_bankroll: float,
) -> None:
    """
    Check all pending bets whose resolve_after timestamp has passed.
    Updates bankroll with real P&L and trains RL from the actual outcome.
    Releases the lock before performing I/O to avoid blocking enqueue_pending_bet.
    """
    now = time.time()

    with _pending_lock:
        snapshot = list(_pending_bets)

    still_pending: list[PendingBet] = []
    for bet in snapshot:
        if now < bet.resolve_after:
            still_pending.append(bet)
            continue

        won = fetch_bet_result(bet.game_id)
        pnl = compute_pnl(bet.stake, bet.american_odds, won=won)
        bankroll_ref[0] += pnl

        # Reward proportional to normalised PnL for better RL credit assignment
        reward = pnl / initial_bankroll
        rl.update(bet.bet_state, bet.raw_action, reward)
        rl.save()

        append_bet_ledger({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "game_id": bet.game_id,
            "matchup": bet.matchup,
            "edge": bet.edge,
            "fair_prob": bet.fair_prob,
            "live_prob": bet.live_prob,
            "american_odds": bet.american_odds,
            "stake": bet.stake,
            "fraction": bet.fraction,
            "won": won,
            "pnl": pnl,
            "bankroll_after": bankroll_ref[0],
        })

        logging.info(
            f"Settled {bet.game_id}: {'WIN' if won else 'LOSS'} | "
            f"PnL={pnl:+.2f} | Bankroll={bankroll_ref[0]:.2f}"
        )

        # Check fail-safes after each settlement, not just once per loop iteration
        check_fail_safes(bankroll_ref[0], initial_bankroll)

    with _pending_lock:
        _pending_bets[:] = still_pending

# =============================================================================
# DATA SOURCES  (replace with real MLB API / Statcast ingestion)
# =============================================================================

MLB_API_BASE = "https://statsapi.mlb.com/api/v1"


def fetch_live_games() -> list[dict]:
    """
    Fetch today's live games from the MLB Stats API.
    Falls back to empty list on any API failure.

    Each returned dict includes:
      game_id, matchup, inning, score_diff, outs, 1b, 2b, 3b,
      home_score, away_score, lambda_home_remaining, lambda_away_remaining,
      american_odds_home, american_odds_away, fav_team, url,
      recent_clv, last_50_win_rate, bankroll_std
    """
    try:
        today = time.strftime("%Y-%m-%d")
        resp = requests.get(
            f"{MLB_API_BASE}/schedule",
            params={"sportId": 1, "date": today, "hydrate": "linescore,team"},
            timeout=10,
        )
        resp.raise_for_status()
        games_raw = resp.json().get("dates", [{}])[0].get("games", [])
    except (requests.RequestException, IndexError, KeyError) as e:
        logging.warning(f"MLB API schedule fetch failed: {e}")
        return []

    games: list[dict] = []
    for g in games_raw:
        try:
            game_pk = g["gamePk"]
            status = g.get("status", {}).get("abstractGameState", "")
            if status != "Live":
                continue

            ls = g.get("linescore", {})
            inning = ls.get("currentInning", 1)
            home_score = ls.get("teams", {}).get("home", {}).get("runs", 0)
            away_score = ls.get("teams", {}).get("away", {}).get("runs", 0)
            outs = ls.get("outs", 0)
            bases = ls.get("offense", {})
            innings_remaining = max(0, 9 - inning)

            home_name = g["teams"]["home"]["team"]["name"]
            away_name = g["teams"]["away"]["team"]["name"]

            games.append({
                "game_id": f"MLB-{game_pk}-{today}",
                "matchup": f"{home_name} vs {away_name}",
                "inning": inning,
                "score_diff": home_score - away_score,
                "outs": outs % 3,
                "1b": bool(bases.get("first")),
                "2b": bool(bases.get("second")),
                "3b": bool(bases.get("third")),
                "home_score": home_score,
                "away_score": away_score,
                # Placeholder lambdas — replace with Statcast-derived values
                "lambda_home_remaining": 4.5 * innings_remaining / 9,
                "lambda_away_remaining": 4.2 * innings_remaining / 9,
                # Placeholder odds — replace with real sportsbook feed
                "american_odds_home": -110,
                "american_odds_away": -110,
                "fav_team": home_name if home_score >= away_score else away_name,
                "url": f"https://example.com/bet/{game_pk}",
                "recent_clv": 0.0,
                "last_50_win_rate": 0.5,
                "bankroll_std": 0.02,
            })
        except (KeyError, TypeError) as e:
            logging.warning(f"Skipping malformed game entry: {e}")

    return games


def fetch_bet_result(game_id: str) -> bool:
    """
    Fetch the actual outcome of a settled game from the MLB Stats API.
    Returns True if the home team won, False otherwise.

    Extracts the game_pk from game_id (format: MLB-{gamePk}-{date}) and
    queries the final linescore. Falls back to random on any API failure.
    """
    try:
        game_pk = game_id.split("-")[1]
        resp = requests.get(
            f"{MLB_API_BASE}/game/{game_pk}/linescore",
            timeout=10,
        )
        resp.raise_for_status()
        ls = resp.json()
        home_runs = ls["teams"]["home"]["runs"]
        away_runs = ls["teams"]["away"]["runs"]
        return home_runs > away_runs
    except (requests.RequestException, KeyError, IndexError, TypeError) as e:
        logging.warning(f"fetch_bet_result failed for {game_id}: {e} — using random fallback")
        return random.choice([True, False])

# =============================================================================
# WIN EXPECTANCY TABLE VALIDATION
# =============================================================================

_REQUIRED_WE_COLUMNS = {"inning", "score_diff", "base_out", "home_win_prob"}


def validate_win_expectancy_table(table: pd.DataFrame) -> None:
    """Raise ValueError at startup if the win expectancy CSV is malformed."""
    missing = _REQUIRED_WE_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"win_expectancy_table.csv missing columns: {missing}")
    if table.empty:
        raise ValueError("win_expectancy_table.csv is empty.")
    out_of_range = table[(table["home_win_prob"] < 0) | (table["home_win_prob"] > 1)]
    if not out_of_range.empty:
        raise ValueError(
            f"win_expectancy_table.csv has {len(out_of_range)} rows with "
            f"home_win_prob outside [0, 1]."
        )

# =============================================================================
# GRACEFUL SHUTDOWN
# =============================================================================

_shutdown_flag = threading.Event()


def _handle_signal(signum, frame) -> None:  # noqa: ANN001
    logging.info(f"Signal {signum} received — requesting graceful shutdown.")
    _shutdown_flag.set()

# =============================================================================
# LIVE LOOP
# =============================================================================

def live_loop(win_expectancy_table: pd.DataFrame) -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    rl = RLBetSizer()
    rl.load()

    daily_state = load_daily_state()
    bankroll_ref: list[float] = [BANKROLL]
    initial_bankroll: float = float(daily_state["initial_bankroll"])
    already_bet: set[str] = set(daily_state["already_bet"])

    if DRY_RUN:
        logging.info("Bot started in DRY RUN mode — no real bets will be placed.")

    logging.info("Live loop started.")

    try:
        while not _shutdown_flag.is_set():
            try:
                # Settle any bets whose games have ended
                process_pending_bets(rl, bankroll_ref, initial_bankroll)

                # Hard stop on daily loss limit
                check_fail_safes(bankroll_ref[0], initial_bankroll)

                live_games = fetch_live_games()
                for game in live_games:
                    if _shutdown_flag.is_set():
                        break

                    game_id = game["game_id"]
                    if game_id in already_bet:
                        continue

                    state_code = encode_state(
                        game["outs"], game["1b"], game["2b"], game["3b"]
                    )
                    live_prob = get_live_win_prob(
                        game["inning"],
                        game["score_diff"],
                        state_code,
                        win_expectancy_table,
                        game["home_score"],
                        game["away_score"],
                        game["lambda_home_remaining"],
                        game["lambda_away_remaining"],
                    )

                    # Strip vig before computing edge
                    fair_market_prob, _ = implied_prob_no_vig(
                        game["american_odds_home"], game["american_odds_away"]
                    )
                    edge = live_prob - fair_market_prob

                    if edge < EDGE_THRESHOLD:
                        continue

                    bet_state = {
                        "edge": edge,
                        "confidence": live_prob,
                        "clv_trend": game["recent_clv"],
                        "win_rate": game["last_50_win_rate"],
                        "volatility": game["bankroll_std"],
                    }

                    # Capture raw action before clamping so RL can update correctly
                    raw_action = rl.choose_action(bet_state)
                    fraction = clamp_stake(raw_action)
                    stake = bankroll_ref[0] * fraction

                    # Unique ID per alert to prevent stale approvals
                    bet_id = f"{game_id}-{int(time.time())}"

                    send_bet_alert(game["matchup"], edge, stake, game["url"], bet_id)
                    approved = wait_for_telegram_approval(bet_id)

                    if not approved:
                        continue

                    success = place_bet(game["url"], game["fav_team"], stake)
                    if success:
                        already_bet.add(game_id)
                        daily_state["already_bet"] = list(already_bet)
                        save_daily_state(daily_state)

                        logging.info(
                            f"Placed: {game['matchup']} | Stake={stake:.2f} | "
                            f"Edge={edge:.2%} | Odds={game['american_odds_home']}"
                        )
                        enqueue_pending_bet(
                            game_id=game_id,
                            matchup=game["matchup"],
                            bet_state=bet_state,
                            raw_action=raw_action,
                            stake=stake,
                            american_odds=game["american_odds_home"],
                            fair_prob=fair_market_prob,
                            live_prob=live_prob,
                            edge=edge,
                            fraction=fraction,
                        )
                    else:
                        logging.warning(
                            f"Placement failed for {game['matchup']} — RL update skipped."
                        )

            except DailyLossLimitReached:
                logging.critical("Daily loss limit reached. Bot exiting cleanly.")
                break
            except Exception as e:
                logging.error(f"Unexpected error in live loop: {e}", exc_info=True)

            jitter = random.uniform(*SLEEP_JITTER)
            _shutdown_flag.wait(timeout=SLEEP_INTERVAL + jitter)

    finally:
        send_daily_summary(bankroll_ref[0], initial_bankroll)
        logging.info(
            f"Bot shut down. Final bankroll: {bankroll_ref[0]:.2f} "
            f"(started: {initial_bankroll:.2f})"
        )

# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    try:
        win_expectancy_table = pd.read_csv("win_expectancy_table.csv")
    except FileNotFoundError:
        logging.critical("win_expectancy_table.csv not found. Exiting.")
        sys.exit(1)

    try:
        validate_win_expectancy_table(win_expectancy_table)
    except ValueError as e:
        logging.critical(f"Invalid win_expectancy_table.csv: {e}")
        sys.exit(1)

    live_loop(win_expectancy_table)


if __name__ == "__main__":
    main()
