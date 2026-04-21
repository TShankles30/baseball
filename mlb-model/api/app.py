"""
Flask API bridge — exposes the Python model to Google Sheets via Apps Script.

Part 8 of the MLB H+R+RBI Edge deployment guide.

Endpoints
---------
POST /predict/pergame
    Body: { playerId, gameId, line, last30Mean, lineupSpot,
            parkFactor, starterAdj, overdispersion }
    Returns: { playerId, gameId, line, modelOver, modelUnder, lambda }

POST /predict/season
    Body: { playerId, hrrToDate, gamesPlayed, gamesRemaining,
            rateProj, line, overdispersion }
    Returns: { playerId, line, expected, sigma, modelOver, modelUnder }

POST /predict/batch
    Body: { requests: [ <pergame or season body>, ... ], scope: "game"|"season" }
    Returns: { results: [ ... ] }

Usage from Apps Script
----------------------
    const resp = UrlFetchApp.fetch('https://your-service.run.app/predict/pergame', {
      method: 'post',
      contentType: 'application/json',
      payload: JSON.stringify({ playerId: 660271, line: 1.5, last30Mean: 1.8,
                                 lineupSpot: 3, parkFactor: 1.02,
                                 starterAdj: 0.97, overdispersion: 1.30 }),
    });
    const { modelOver, modelUnder } = JSON.parse(resp.getContentText());
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

from flask import Flask, jsonify, request
from flask_cors import CORS
from scipy.stats import norm, poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config import MIN_EDGE

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app, origins=os.getenv("ALLOWED_ORIGINS", "*"))

# ---------------------------------------------------------------------------
# Lineup position boost — mirrors Config tab defaults
# ---------------------------------------------------------------------------
_LINEUP_BOOST = {
    range(1, 5): 1.05,   # spots 1-4
    range(5, 7): 1.00,   # spots 5-6
}
_LINEUP_BOOST_BOTTOM = 0.92  # spots 7-9


def _lineup_boost(spot: int) -> float:
    for r, mult in _LINEUP_BOOST.items():
        if spot in r:
            return mult
    return _LINEUP_BOOST_BOTTOM


# ---------------------------------------------------------------------------
# Probability helpers
# ---------------------------------------------------------------------------

def _poisson_over(lam: float, line: float) -> float:
    """P(X > line) for Poisson(lam). Ignores push mass on whole lines."""
    if lam <= 0:
        return 0.0
    k_floor = int(line) if line == int(line) else int(line)
    return float(1.0 - poisson.cdf(k_floor, lam))


def _normal_over(mu: float, sigma: float, line: float) -> float:
    """P(X > line) for Normal(mu, sigma)."""
    if sigma <= 0:
        return float(mu > line)
    return float(1.0 - norm.cdf(line, loc=mu, scale=sigma))


# ---------------------------------------------------------------------------
# Per-game prediction
# ---------------------------------------------------------------------------

def _predict_one_pergame(body: dict[str, Any]) -> dict[str, Any]:
    play_id = body.get("playerId", "")
    game_id = body.get("gameId", "")
    line = float(body.get("line", 1.5))
    last30_mean = float(body.get("last30Mean", 0.0))
    lineup_spot = int(body.get("lineupSpot", 5))
    park_factor = float(body.get("parkFactor", 1.0))
    starter_adj = float(body.get("starterAdj", 1.0))
    # overdispersion is unused for Poisson but kept for future NB model
    _ = float(body.get("overdispersion", 1.30))

    lam = last30_mean * park_factor * starter_adj * _lineup_boost(lineup_spot)
    model_over = _poisson_over(lam, line)
    model_under = 1.0 - model_over

    return {
        "playerId": play_id,
        "gameId": game_id,
        "line": line,
        "lambda": round(lam, 4),
        "modelOver": round(model_over, 4),
        "modelUnder": round(model_under, 4),
    }


# ---------------------------------------------------------------------------
# Season prediction
# ---------------------------------------------------------------------------

def _predict_one_season(body: dict[str, Any]) -> dict[str, Any]:
    play_id = body.get("playerId", "")
    hrr_to_date = float(body.get("hrrToDate", 0.0))
    games_remaining = float(body.get("gamesRemaining", 0.0))
    rate_proj = float(body.get("rateProj", 0.0))
    line = float(body.get("line", 0.0))
    overdispersion = float(body.get("overdispersion", 1.30))

    expected = hrr_to_date + rate_proj * games_remaining
    variance = rate_proj * games_remaining * overdispersion
    sigma = variance ** 0.5 if variance > 0 else 0.0

    model_over = _normal_over(expected, sigma, line)
    model_under = 1.0 - model_over

    return {
        "playerId": play_id,
        "line": line,
        "expected": round(expected, 2),
        "sigma": round(sigma, 4),
        "modelOver": round(model_over, 4),
        "modelUnder": round(model_under, 4),
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict/pergame", methods=["POST"])
def predict_pergame():
    body = request.get_json(force=True, silent=True) or {}
    try:
        result = _predict_one_pergame(body)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


@app.route("/predict/season", methods=["POST"])
def predict_season():
    body = request.get_json(force=True, silent=True) or {}
    try:
        result = _predict_one_season(body)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(result)


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    body = request.get_json(force=True, silent=True) or {}
    scope = body.get("scope", "game")
    requests_list = body.get("requests", [])
    if not isinstance(requests_list, list):
        return jsonify({"error": "'requests' must be an array"}), 400

    predict_fn = _predict_one_pergame if scope == "game" else _predict_one_season
    results = []
    for item in requests_list:
        try:
            results.append(predict_fn(item))
        except (TypeError, ValueError) as exc:
            results.append({"error": str(exc), "input": item})

    return jsonify({"results": results})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8080))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
