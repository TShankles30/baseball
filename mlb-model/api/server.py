"""
server.py — Flask REST API for MLB betting model.
"""
import os
import sys
from pathlib import Path
from datetime import date, datetime

from flask import Flask, request, jsonify
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Initialize DB
from tracker.db import init_db, get_session, upsert_game, get_bankroll_summary
from tracker.bets import (
    log_bet, settle_bet, get_open_bets, get_bet_history,
    performance_by_bet_type, performance_by_month, performance_by_team
)
from tracker.clv import clv_report, is_model_valid
from pipeline.fetch_odds import fetch_current_odds, american_to_decimal, implied_probability
from features.build_features import build_game_features, FEATURE_COLS
from config import MIN_EDGE

# Lazy-load the ensemble (models may not be trained yet on fresh install)
_ensemble = None

def get_ensemble():
    global _ensemble
    if _ensemble is None:
        from models.ensemble import MLBEnsemble
        _ensemble = MLBEnsemble()
        try:
            _ensemble.load_all()
        except Exception as e:
            print(f"  Warning: could not load all models: {e}")
    return _ensemble


app = Flask(__name__)
CORS(app)

init_db()


def _json_safe(obj):
    """Recursively convert non-JSON-serializable objects."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(i) for i in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    if hasattr(obj, "item"):          # numpy scalar
        return obj.item()
    if obj != obj:                    # NaN
        return None
    return obj


def success(data, status=200):
    return jsonify(_json_safe(data)), status


def error(msg, status=400):
    return jsonify({"error": msg}), status


# ── Helpers ──────────────────────────────────────────────────────────────────

def _games_for_date(date_str: str) -> list:
    """
    Return game predictions for a given date.
    Tries DB first, falls back to mock structure for dates without data.
    """
    session = get_session()
    from tracker.db import Game, ModelPrediction
    try:
        games = session.query(Game).filter(Game.game_date == date_str).all()
        results = []
        for g in games:
            pred = session.query(ModelPrediction).filter_by(game_id=g.id).order_by(
                ModelPrediction.created_at.desc()
            ).first()
            game_dict = {
                "game_id":     g.id,
                "game_date":   g.game_date,
                "home_team":   g.home_team,
                "away_team":   g.away_team,
                "home_sp":     g.home_sp,
                "away_sp":     g.away_sp,
                "home_score":  g.home_score,
                "away_score":  g.away_score,
                "weather": {
                    "temperature_f":     g.weather_temp,
                    "wind_speed_mph":    g.weather_wind_speed,
                    "wind_direction_deg": g.weather_wind_dir,
                    "precipitation_prob": g.weather_precip,
                },
                "prediction": None,
            }
            if pred:
                game_dict["prediction"] = {
                    "home_win_prob": pred.home_win_prob,
                    "away_win_prob": pred.away_win_prob,
                    "over_prob":     pred.over_prob,
                    "under_prob":    pred.under_prob,
                    "total_line":    pred.total_line,
                    "f5_over_prob":  pred.f5_over_prob,
                    "f5_under_prob": pred.f5_under_prob,
                    "f5_line":       pred.f5_line,
                    "home_rl_prob":  pred.home_rl_prob,
                    "away_rl_prob":  pred.away_rl_prob,
                }
            results.append(game_dict)
        return results
    finally:
        session.close()


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/api/games/today", methods=["GET"])
def games_today():
    today = date.today().isoformat()
    return success({"date": today, "games": _games_for_date(today)})


@app.route("/api/games/<date_str>", methods=["GET"])
def games_by_date(date_str: str):
    try:
        datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return error("Invalid date format. Use YYYY-MM-DD")
    return success({"date": date_str, "games": _games_for_date(date_str)})


@app.route("/api/game/<int:game_id>", methods=["GET"])
def game_detail(game_id: int):
    session = get_session()
    from tracker.db import Game, ModelPrediction
    try:
        g = session.query(Game).filter_by(id=game_id).first()
        if not g:
            return error("Game not found", 404)

        # Try to build a full report if models are available
        try:
            ens = get_ensemble()
            odds_dict = {
                "total_line": 8.5,
                "f5_line": 4.5,
                "over_odds": -110,
                "under_odds": -110,
            }
            report = ens.full_game_report(
                game_date=g.game_date,
                home_team=g.home_team,
                away_team=g.away_team,
                home_sp=g.home_sp or "",
                away_sp=g.away_sp or "",
                odds_dict=odds_dict,
            )
        except Exception as e:
            report = {"error": str(e)}

        return success({
            "game_id":   g.id,
            "game_date": g.game_date,
            "home_team": g.home_team,
            "away_team": g.away_team,
            "report":    report,
        })
    finally:
        session.close()


@app.route("/api/bets", methods=["POST"])
def create_bet():
    data = request.get_json()
    if not data:
        return error("Request body required")

    required = ["game_id", "bet_type", "odds", "units"]
    for field in required:
        if field not in data:
            return error(f"Missing required field: {field}")

    try:
        bet = log_bet(
            game_id    = int(data["game_id"]),
            bet_type   = str(data["bet_type"]).upper(),
            bet_odds   = int(data["odds"]),
            model_prob = float(data.get("model_prob", 0.5)),
            units      = float(data.get("units", 1.0)),
            open_odds  = int(data.get("open_odds", data["odds"])),
            edge_val   = float(data.get("edge", 0.0)),
            kelly_val  = float(data.get("kelly", 0.0)),
            notes      = str(data.get("notes", "")),
        )
        return success(bet, 201)
    except Exception as e:
        return error(str(e))


@app.route("/api/bets/<int:bet_id>/settle", methods=["PUT"])
def settle_bet_route(bet_id: int):
    data = request.get_json()
    if not data or "result" not in data:
        return error("result required (WIN, LOSS, or PUSH)")

    try:
        bet = settle_bet(
            bet_id       = bet_id,
            result       = data["result"],
            closing_odds = data.get("closing_odds"),
        )
        return success(bet)
    except ValueError as e:
        return error(str(e), 404)
    except Exception as e:
        return error(str(e))


@app.route("/api/bets", methods=["GET"])
def list_bets():
    status    = request.args.get("status")
    bet_type  = request.args.get("bet_type")
    start     = request.args.get("start_date")
    end       = request.args.get("end_date")

    df = get_bet_history(bet_type=bet_type, result=status, start_date=start, end_date=end)
    return success({"bets": df.to_dict("records") if not df.empty else []})


@app.route("/api/stats/summary", methods=["GET"])
def stats_summary():
    session = get_session()
    try:
        summary = get_bankroll_summary(session)
        return success(summary)
    finally:
        session.close()


@app.route("/api/stats/by-type", methods=["GET"])
def stats_by_type():
    df = performance_by_bet_type()
    return success({"by_type": df.to_dict("records") if not df.empty else []})


@app.route("/api/stats/by-month", methods=["GET"])
def stats_by_month():
    df = performance_by_month()
    return success({"by_month": df.to_dict("records") if not df.empty else []})


@app.route("/api/stats/clv", methods=["GET"])
def stats_clv():
    df = get_bet_history()
    if df.empty:
        return success({"report": {}, "validity": {"is_valid": False, "reason": "No bets yet"}})

    report   = clv_report(df)
    validity = is_model_valid(df)
    return success({"report": report, "validity": validity})


@app.route("/api/model/features", methods=["GET"])
def model_features():
    try:
        ens = get_ensemble()
        imp_df = ens.xgboost.feature_importance_df()
        return success({"features": imp_df.to_dict("records") if not imp_df.empty else []})
    except Exception as e:
        return error(str(e))


@app.route("/api/health", methods=["GET"])
def health():
    return success({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


if __name__ == "__main__":
    print("Starting MLB Betting Model API on port 5001...")
    app.run(host="0.0.0.0", port=5001, debug=False)
