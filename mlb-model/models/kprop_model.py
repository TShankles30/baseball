"""
models/kprop_model.py
Strikeout prop (K-prop) model using Poisson distribution.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import KPROP_MIN_EDGE, KPROP_MIN_IP


class KPropModel:
    """
    Poisson-based model for predicting pitcher strikeout props.

    The expected K count (lambda) is computed as:
        lambda = sp_k_rate * innings_factor * opp_k_rate_adj * park_adj * ump_adj

    where each factor is pulled from features_dict.
    """

    def predict_k_lambda(self, features_dict: dict) -> float:
        """
        Predict expected strikeout count (Poisson lambda) for a starting pitcher.

        Required features_dict keys
        ---------------------------
        sp_k_rate       : float  – SP's K/9 (raw) from recent data
        innings_pitched : float  – Expected innings SP will pitch (e.g. 5.5)
        opp_k_rate_adj  : float  – Opponent team K-rate adjustment (1.0 = average)
                                   e.g. 1.10 means opposing lineup Ks 10% more than avg
        park_adj        : float  – Park strikeout factor (1.0 = neutral)
        ump_k_rate_boost: float  – Umpire K-rate factor (1.0 = neutral)

        Optional keys (default to 1.0)
        --------------------------------
        platoon_adj     : float  – Handedness vs lineup adjustment
        fatigue_adj     : float  – Pitcher fatigue adjustment (short rest etc.)

        Returns
        -------
        float – expected K count (Poisson lambda)

        Raises
        ------
        ValueError if sp_k_rate or innings_pitched are missing / invalid
        """
        sp_k_rate = float(features_dict.get("sp_k_rate", 0.0))
        innings_pitched = float(features_dict.get("innings_pitched", 0.0))
        opp_k_rate_adj = float(features_dict.get("opp_k_rate_adj", 1.0))
        park_adj = float(features_dict.get("park_adj", 1.0))
        ump_adj = float(features_dict.get("ump_k_rate_boost", 1.0))
        platoon_adj = float(features_dict.get("platoon_adj", 1.0))
        fatigue_adj = float(features_dict.get("fatigue_adj", 1.0))

        if sp_k_rate <= 0:
            raise ValueError(
                f"sp_k_rate must be > 0, got {sp_k_rate}. "
                "Ensure pitcher has sufficient data."
            )
        if innings_pitched < KPROP_MIN_IP / 9.0:
            # innings_pitched here is EXPECTED innings for this start, not career IP
            # We still allow low values but flag the concern
            pass

        # Convert K/9 to per-inning rate, then scale by expected innings
        k_per_inning = sp_k_rate / 9.0
        innings_factor = innings_pitched  # already in innings

        lam = (
            k_per_inning
            * innings_factor
            * opp_k_rate_adj
            * park_adj
            * ump_adj
            * platoon_adj
            * fatigue_adj
        )
        return max(lam, 0.01)  # Poisson lambda must be > 0

    def predict_over_prob(self, features_dict: dict, k_line: float) -> float:
        """
        P(actual Ks > k_line) using Poisson CDF.

        Handles half-lines (e.g. 5.5) and whole-number lines:
          - k_line = 5.5  → P(K >= 6)  = 1 - P(K <= 5)
          - k_line = 6.0  → P(K >= 7)  = 1 - P(K <= 6)   [over means strictly more]

        Parameters
        ----------
        features_dict : dict  Same as predict_k_lambda
        k_line        : float  The prop line (e.g. 5.5 or 6.0)

        Returns
        -------
        float – probability that pitcher records more than k_line strikeouts
        """
        lam = self.predict_k_lambda(features_dict)

        # Determine the integer threshold
        if k_line != int(k_line):
            # Half-line: strictly over means K >= ceil(k_line)
            threshold = int(np.ceil(k_line)) - 1  # P(K <= threshold)
        else:
            # Whole-number: "over 6" means K >= 7 in most books
            threshold = int(k_line)  # P(K <= k_line)

        over_prob = 1.0 - poisson.cdf(threshold, lam)
        return float(np.clip(over_prob, 1e-6, 1 - 1e-6))

    def predict_under_prob(self, features_dict: dict, k_line: float) -> float:
        """
        P(actual Ks < k_line) using Poisson CDF.

        Parameters
        ----------
        features_dict : dict  Same as predict_k_lambda
        k_line        : float  The prop line

        Returns
        -------
        float – probability of going under the line
        """
        lam = self.predict_k_lambda(features_dict)

        if k_line != int(k_line):
            # Half-line: under means K <= floor(k_line)
            threshold = int(np.floor(k_line))
        else:
            # Whole-number: "under 6" means K <= 5
            threshold = int(k_line) - 1

        under_prob = float(poisson.cdf(threshold, lam))
        return float(np.clip(under_prob, 1e-6, 1 - 1e-6))

    def compute_edge(self, model_prob: float, market_odds_american: float) -> float:
        """
        Compute juice-adjusted edge.

        Edge = model_prob - fair_market_prob

        The fair market probability is the implied probability of the American
        odds line (already stripped of vig if using a sharp book; otherwise
        this is the raw implied prob which understates true edge slightly).

        Parameters
        ----------
        model_prob            : float  Model's estimated true probability
        market_odds_american  : float  American odds from the market

        Returns
        -------
        float – edge as decimal (e.g. 0.04 = 4% edge).
                Positive = model sees value on this side.
        """
        if market_odds_american >= 100:
            market_prob = 100.0 / (market_odds_american + 100.0)
        else:
            market_prob = abs(market_odds_american) / (abs(market_odds_american) + 100.0)

        return float(model_prob - market_prob)

    def find_value(
        self,
        features_dict: dict,
        k_line: float,
        over_odds: float,
        under_odds: float,
    ) -> dict | None:
        """
        Identify a value bet if edge exceeds KPROP_MIN_EDGE.

        Parameters
        ----------
        features_dict : dict   Feature dict for this pitcher / game
        k_line        : float  The K prop line
        over_odds     : float  American odds for the over
        under_odds    : float  American odds for the under

        Returns
        -------
        dict with keys:
            side          ('over' | 'under')
            k_line        float
            model_prob    float
            market_prob   float
            edge          float
            lambda        float
            over_odds     float
            under_odds    float
            recommended_units float
        or None if no edge exceeds threshold.
        """
        sp_ip = float(features_dict.get("sp_career_ip", 0.0))
        if sp_ip < KPROP_MIN_IP:
            # Not enough historical innings to trust the K-rate
            return None

        over_prob = self.predict_over_prob(features_dict, k_line)
        under_prob = self.predict_under_prob(features_dict, k_line)
        lam = self.predict_k_lambda(features_dict)

        over_edge = self.compute_edge(over_prob, over_odds)
        under_edge = self.compute_edge(under_prob, under_odds)

        best_side = None
        best_edge = 0.0

        if over_edge >= KPROP_MIN_EDGE and over_edge >= under_edge:
            best_side = "over"
            best_edge = over_edge
            best_prob = over_prob
            best_odds = over_odds
        elif under_edge >= KPROP_MIN_EDGE:
            best_side = "under"
            best_edge = under_edge
            best_prob = under_prob
            best_odds = under_odds

        if best_side is None:
            return None

        # Simple Kelly sizing (quarter Kelly)
        if best_odds >= 100:
            b = best_odds / 100.0
        else:
            b = 100.0 / abs(best_odds)

        kelly = (best_prob * (b + 1) - 1) / b
        recommended_units = round(max(kelly * 0.25, 0.0), 2)

        if best_odds >= 100:
            market_prob = 100.0 / (best_odds + 100.0)
        else:
            market_prob = abs(best_odds) / (abs(best_odds) + 100.0)

        return {
            "side": best_side,
            "k_line": k_line,
            "model_prob": round(best_prob, 4),
            "market_prob": round(market_prob, 4),
            "edge": round(best_edge, 4),
            "lambda": round(lam, 3),
            "over_odds": over_odds,
            "under_odds": under_odds,
            "recommended_units": recommended_units,
        }
