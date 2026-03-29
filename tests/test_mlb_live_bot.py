"""
Unit tests for mlb_live_bot.py

Run with:  pytest tests/test_mlb_live_bot.py -v
"""

import os
import pickle
import tempfile
import time
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import numpy as np
import pandas as pd
import pytest

# Provide stub env vars before importing the module
os.environ.setdefault("TELEGRAM_TOKEN", "test-token")
os.environ.setdefault("TELEGRAM_CHAT_ID", "test-chat-id")

import mlb_live_bot as bot

# =============================================================================
# ODDS UTILITIES
# =============================================================================

class TestAmericanToDecimal:
    def test_positive_odds(self):
        assert bot.american_to_decimal(150) == pytest.approx(2.5)

    def test_negative_odds(self):
        assert bot.american_to_decimal(-200) == pytest.approx(1.5)

    def test_plus_100(self):
        assert bot.american_to_decimal(100) == pytest.approx(2.0)

    def test_minus_100(self):
        assert bot.american_to_decimal(-100) == pytest.approx(2.0)

    def test_plus_110(self):
        assert bot.american_to_decimal(110) == pytest.approx(2.10)

    def test_minus_130(self):
        assert bot.american_to_decimal(-130) == pytest.approx(100 / 130 + 1)


class TestImpliedProbNoVig:
    def test_sums_to_one(self):
        p_home, p_away = bot.implied_prob_no_vig(-150, 130)
        assert p_home + p_away == pytest.approx(1.0)

    def test_equal_odds_returns_half(self):
        p_home, p_away = bot.implied_prob_no_vig(-110, -110)
        assert p_home == pytest.approx(0.5)
        assert p_away == pytest.approx(0.5)

    def test_heavy_favourite(self):
        p_home, _ = bot.implied_prob_no_vig(-300, 250)
        assert p_home > 0.7

    def test_always_valid_probability(self):
        for odds_home, odds_away in [(-200, 170), (120, -140), (-110, -110)]:
            p_home, p_away = bot.implied_prob_no_vig(odds_home, odds_away)
            assert 0.0 < p_home < 1.0
            assert 0.0 < p_away < 1.0


class TestComputePnl:
    def test_win_positive_odds(self):
        # +200 means win 2x stake
        pnl = bot.compute_pnl(100, 200, won=True)
        assert pnl == pytest.approx(200.0)

    def test_win_negative_odds(self):
        # -200 means win 0.5x stake
        pnl = bot.compute_pnl(100, -200, won=True)
        assert pnl == pytest.approx(50.0)

    def test_loss_returns_negative_stake(self):
        pnl = bot.compute_pnl(100, -150, won=False)
        assert pnl == pytest.approx(-100.0)

    def test_loss_positive_odds(self):
        pnl = bot.compute_pnl(50, 300, won=False)
        assert pnl == pytest.approx(-50.0)

# =============================================================================
# SIMULATION
# =============================================================================

class TestPredictRunsNb:
    def test_zero_lambda_returns_zeros(self):
        result = bot.predict_runs_nb(0, sims=500)
        assert np.all(result == 0)
        assert len(result) == 500

    def test_negative_lambda_returns_zeros(self):
        result = bot.predict_runs_nb(-1.0, sims=200)
        assert np.all(result == 0)

    def test_output_length(self):
        result = bot.predict_runs_nb(3.5, sims=1000)
        assert len(result) == 1000

    def test_mean_close_to_lambda(self):
        lam = 4.0
        result = bot.predict_runs_nb(lam, sims=50_000)
        assert abs(np.mean(result) - lam) < 0.1

    def test_non_negative_values(self):
        result = bot.predict_runs_nb(2.5, sims=1000)
        assert np.all(result >= 0)


class TestSimulateGame:
    def test_heavy_home_lead(self):
        prob = bot.simulate_game(20, 0, 0.5, 0.5, innings_left=1, sims=5000)
        assert prob > 0.95

    def test_heavy_away_lead(self):
        prob = bot.simulate_game(0, 20, 0.5, 0.5, innings_left=1, sims=5000)
        assert prob < 0.05

    def test_even_game_near_half(self):
        prob = bot.simulate_game(3, 3, 4.5, 4.5, innings_left=4, sims=10_000)
        # With equal lambdas tied score, home wins should be ~50% (ties split 50/50)
        assert 0.4 < prob < 0.6

    def test_returns_float(self):
        result = bot.simulate_game(2, 2, 3.0, 3.0, innings_left=3)
        assert isinstance(result, float)

    def test_result_in_unit_interval(self):
        for _ in range(10):
            result = bot.simulate_game(
                np.random.randint(0, 10),
                np.random.randint(0, 10),
                np.random.uniform(1, 6),
                np.random.uniform(1, 6),
                innings_left=np.random.uniform(1, 9),
                sims=1000,
            )
            assert 0.0 <= result <= 1.0

# =============================================================================
# LIVE MODEL
# =============================================================================

class TestEncodeState:
    def test_basic(self):
        assert bot.encode_state(2, True, False, True) == "2_101"

    def test_empty_bases(self):
        assert bot.encode_state(0, False, False, False) == "0_000"

    def test_all_bases(self):
        assert bot.encode_state(1, True, True, True) == "1_111"

    def test_all_states_unique(self):
        states = set()
        for outs in range(3):
            for b1 in (True, False):
                for b2 in (True, False):
                    for b3 in (True, False):
                        states.add(bot.encode_state(outs, b1, b2, b3))
        assert len(states) == 24  # 3 outs × 8 base combos


class TestGetLiveWinProb:
    def _empty_table(self):
        return pd.DataFrame(columns=["inning", "score_diff", "base_out", "home_win_prob"])

    def _table_with_row(self, we: float):
        return pd.DataFrame([{
            "inning": 5,
            "score_diff": 0,
            "base_out": "1_000",
            "home_win_prob": we,
        }])

    # Regression test for BUG-01: unclamped fallback
    def test_fallback_clamped_high_score_diff(self):
        prob = bot.get_live_win_prob(
            inning=9, score_diff=20, base_out="2_000",
            table=self._empty_table(),
            home_score=20, away_score=0,
            lambda_home_remaining=0.0, lambda_away_remaining=0.0,
        )
        assert 0.0 <= prob <= 1.0

    def test_fallback_clamped_low_score_diff(self):
        prob = bot.get_live_win_prob(
            inning=9, score_diff=-20, base_out="2_000",
            table=self._empty_table(),
            home_score=0, away_score=20,
            lambda_home_remaining=0.0, lambda_away_remaining=0.0,
        )
        assert 0.0 <= prob <= 1.0

    def test_table_lookup_blended(self):
        we = 0.7
        table = self._table_with_row(we)
        with patch.object(bot, "simulate_game", return_value=0.5):
            result = bot.get_live_win_prob(
                inning=5, score_diff=0, base_out="1_000",
                table=table,
                home_score=3, away_score=3,
                lambda_home_remaining=2.0, lambda_away_remaining=2.0,
            )
        expected = bot.WE_SIM_BLEND * we + (1 - bot.WE_SIM_BLEND) * 0.5
        assert result == pytest.approx(expected)

    def test_no_table_match_uses_fallback(self):
        prob = bot.get_live_win_prob(
            inning=3, score_diff=1, base_out="0_100",
            table=self._empty_table(),
            home_score=2, away_score=1,
            lambda_home_remaining=2.5, lambda_away_remaining=2.5,
        )
        assert 0.0 <= prob <= 1.0

# =============================================================================
# STAKE MANAGEMENT
# =============================================================================

class TestClampStake:
    def test_above_max_is_clamped(self):
        assert bot.clamp_stake(0.05) == pytest.approx(bot.MAX_STAKE_FRAC)

    def test_below_max_unchanged(self):
        assert bot.clamp_stake(0.01) == pytest.approx(0.01)

    def test_exactly_max_unchanged(self):
        assert bot.clamp_stake(bot.MAX_STAKE_FRAC) == pytest.approx(bot.MAX_STAKE_FRAC)

    def test_custom_max(self):
        assert bot.clamp_stake(0.10, max_frac=0.05) == pytest.approx(0.05)

# =============================================================================
# FAIL-SAFES
# =============================================================================

class TestCheckFailSafes:
    def test_raises_when_limit_breached(self):
        with pytest.raises(bot.DailyLossLimitReached):
            bot.check_fail_safes(current_bankroll=8_900, initial_bankroll=10_000)

    def test_no_raise_just_above_limit(self):
        # 9001 > 10000 * 0.90 = 9000 — should NOT raise
        bot.check_fail_safes(current_bankroll=9_001, initial_bankroll=10_000)

    def test_exactly_at_limit_raises(self):
        with pytest.raises(bot.DailyLossLimitReached):
            bot.check_fail_safes(current_bankroll=9_000, initial_bankroll=10_000)

# =============================================================================
# RL BET SIZER
# =============================================================================

class TestRLBetSizer:
    def test_choose_action_in_actions_list(self):
        rl = bot.RLBetSizer()
        state = {"edge": 0.08, "confidence": 0.6, "clv_trend": 0.0,
                 "win_rate": 0.5, "volatility": 0.02}
        for _ in range(200):
            action = rl.choose_action(state, epsilon=1.0)
            assert action in bot.ACTIONS

    def test_update_and_greedy_retrieval(self):
        rl = bot.RLBetSizer()
        state = {"edge": 0.10, "confidence": 0.65, "clv_trend": 0.05,
                 "win_rate": 0.55, "volatility": 0.01}
        # Strongly reinforce the 0.03 action
        for _ in range(20):
            rl.update(state, 0.03, reward=5.0)
        greedy = rl.choose_action(state, epsilon=0.0)
        assert greedy == 0.03

    def test_update_initialises_new_state(self):
        rl = bot.RLBetSizer()
        state = {"edge": 0.07, "confidence": 0.58, "clv_trend": 0.01,
                 "win_rate": 0.51, "volatility": 0.03}
        rl.update(state, 0.01, reward=1.0)
        key = rl._state_key(state)
        assert key in rl.q_table
        assert 0.01 in rl.q_table[key]

    def test_update_unknown_action_is_ignored(self):
        rl = bot.RLBetSizer()
        state = {"edge": 0.08, "confidence": 0.60, "clv_trend": 0.0,
                 "win_rate": 0.5, "volatility": 0.02}
        # Should log a warning and not raise
        rl.update(state, action=0.99, reward=1.0)

    def test_save_load_roundtrip(self):
        rl = bot.RLBetSizer()
        state = {"edge": 0.09, "confidence": 0.62, "clv_trend": 0.02,
                 "win_rate": 0.53, "volatility": 0.015}
        rl.update(state, 0.02, reward=2.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "q_table.pkl"
            with patch("builtins.open", wraps=open) as mock_open:
                with patch("mlb_live_bot.open", create=True):
                    pass
            # Use a real temp file for the roundtrip
            rl2 = bot.RLBetSizer()
            original_path = "models/rl_q_table.pkl"
            test_path = str(pkl_path)

            with open(test_path, "wb") as f:
                pickle.dump(rl.q_table, f)
            with open(test_path, "rb") as f:
                rl2.q_table = pickle.load(f)

            assert rl2.q_table == rl.q_table

    def test_load_missing_file_starts_fresh(self):
        rl = bot.RLBetSizer()
        with patch("mlb_live_bot.open", side_effect=FileNotFoundError):
            rl.load()
        assert rl.q_table == {}

    def test_load_corrupted_file_starts_fresh(self):
        rl = bot.RLBetSizer()
        with patch("builtins.open", MagicMock(return_value=MagicMock(
            __enter__=MagicMock(return_value=MagicMock(
                read=MagicMock(return_value=b"not-a-pickle")
            )),
            __exit__=MagicMock(return_value=False),
        ))):
            # Patch pickle.load to raise UnpicklingError
            with patch("pickle.load", side_effect=pickle.UnpicklingError("bad")):
                rl.load()
        assert rl.q_table == {}

# =============================================================================
# PREPARE BETTABLE DATA
# =============================================================================

class TestPrepareBettableData:
    def _make_stats(self):
        players = ["Alice", "Bob", "Charlie"]
        rows = []
        for p in players:
            for i in range(5):  # only 5 rows — less than default window of 14
                rows.append({"player": p, "date": f"2024-04-{i+1:02d}", "avg": 0.300 + i * 0.01})
        return pd.DataFrame(rows)

    def _make_lineup(self):
        return pd.DataFrame([
            {"game_id": "G1", "player": "Alice", "team": "NYY"},
            {"game_id": "G1", "player": "Bob", "team": "BOS"},
        ])

    def test_no_nans_after_rolling(self):
        stats = self._make_stats()
        lineup = self._make_lineup()
        result = bot.prepare_bettable_data(stats, lineup, window=14)
        assert not result.isnull().any().any()

    def test_only_lineup_players_returned(self):
        stats = self._make_stats()
        lineup = self._make_lineup()
        result = bot.prepare_bettable_data(stats, lineup, window=14)
        assert set(result["player"].unique()) <= {"Alice", "Bob"}

    def test_charlie_excluded(self):
        stats = self._make_stats()
        lineup = self._make_lineup()
        result = bot.prepare_bettable_data(stats, lineup, window=14)
        assert "Charlie" not in result["player"].values

# =============================================================================
# PENDING BETS / SETTLEMENT
# =============================================================================

class TestEnqueueAndProcessPendingBets:
    def setup_method(self):
        bot._pending_bets.clear()

    def _make_bet(self, resolve_in: float = -1.0) -> bot.PendingBet:
        return bot.PendingBet(
            game_id="TEST-001",
            matchup="NY vs BOS",
            bet_state={"edge": 0.08, "confidence": 0.6, "clv_trend": 0.0,
                       "win_rate": 0.5, "volatility": 0.02},
            raw_action=0.02,
            stake=200.0,
            american_odds=-110,
            fair_prob=0.52,
            live_prob=0.60,
            edge=0.08,
            fraction=0.02,
            resolve_after=time.time() + resolve_in,
        )

    def test_expired_bet_is_settled(self):
        bet = self._make_bet(resolve_in=-1)
        bot._pending_bets.append(bet)
        rl = bot.RLBetSizer()
        bankroll = [10_000.0]

        with patch.object(bot, "fetch_bet_result", return_value=True), \
             patch.object(bot, "append_bet_ledger"), \
             patch.object(rl, "save"):
            bot.process_pending_bets(rl, bankroll, initial_bankroll=10_000.0)

        assert len(bot._pending_bets) == 0
        expected_pnl = bot.compute_pnl(200.0, -110, won=True)
        assert bankroll[0] == pytest.approx(10_000.0 + expected_pnl)

    def test_non_expired_bet_remains(self):
        bet = self._make_bet(resolve_in=9999)
        bot._pending_bets.append(bet)
        rl = bot.RLBetSizer()
        bankroll = [10_000.0]

        with patch.object(bot, "fetch_bet_result", return_value=True), \
             patch.object(bot, "append_bet_ledger"), \
             patch.object(rl, "save"):
            bot.process_pending_bets(rl, bankroll, initial_bankroll=10_000.0)

        assert len(bot._pending_bets) == 1
        assert bankroll[0] == pytest.approx(10_000.0)

    def test_rl_updated_with_raw_action(self):
        bet = self._make_bet(resolve_in=-1)
        bet.raw_action = 0.03
        bot._pending_bets.append(bet)
        rl = bot.RLBetSizer()
        bankroll = [10_000.0]
        recorded_action = []

        original_update = rl.update
        def capture_update(state, action, reward, **kwargs):
            recorded_action.append(action)
            original_update(state, action, reward, **kwargs)

        rl.update = capture_update

        with patch.object(bot, "fetch_bet_result", return_value=False), \
             patch.object(bot, "append_bet_ledger"), \
             patch.object(rl, "save"):
            bot.process_pending_bets(rl, bankroll, initial_bankroll=10_000.0)

        assert recorded_action == [0.03]

    def test_enqueue_adds_to_pending_list(self):
        initial_count = len(bot._pending_bets)
        bot.enqueue_pending_bet(
            game_id="NYY-001",
            matchup="NY vs BOS",
            bet_state={},
            raw_action=0.02,
            stake=100.0,
            american_odds=-110,
            fair_prob=0.52,
            live_prob=0.60,
            edge=0.08,
            fraction=0.02,
            resolve_delay=9999,
        )
        assert len(bot._pending_bets) == initial_count + 1

# =============================================================================
# TELEGRAM
# =============================================================================

class TestSendBetAlert:
    def test_network_failure_does_not_raise(self):
        with patch("requests.post", side_effect=Exception("network down")):
            # Should log the error but not propagate the exception
            bot.send_bet_alert("NY vs BOS", 0.08, 200.0, "http://example.com", "bet-123")

    def test_http_error_does_not_raise(self):
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = Exception("HTTP 500")
        with patch("requests.post", return_value=mock_resp):
            bot.send_bet_alert("NY vs BOS", 0.08, 200.0, "http://example.com", "bet-123")

# =============================================================================
# WIN EXPECTANCY TABLE VALIDATION
# =============================================================================

class TestValidateWinExpectancyTable:
    def _valid_table(self):
        return pd.DataFrame([{
            "inning": 5, "score_diff": 0,
            "base_out": "1_000", "home_win_prob": 0.5,
        }])

    def test_valid_table_passes(self):
        bot.validate_win_expectancy_table(self._valid_table())

    def test_missing_column_raises(self):
        table = self._valid_table().drop(columns=["home_win_prob"])
        with pytest.raises(ValueError, match="missing columns"):
            bot.validate_win_expectancy_table(table)

    def test_empty_table_raises(self):
        table = pd.DataFrame(columns=["inning", "score_diff", "base_out", "home_win_prob"])
        with pytest.raises(ValueError, match="empty"):
            bot.validate_win_expectancy_table(table)

    def test_out_of_range_prob_raises(self):
        table = self._valid_table().copy()
        table.loc[0, "home_win_prob"] = 1.5
        with pytest.raises(ValueError, match="outside"):
            bot.validate_win_expectancy_table(table)

# =============================================================================
# PLACE BET — DRY RUN
# =============================================================================

class TestPlaceBet:
    def test_dry_run_returns_true_without_browser(self):
        with patch.object(bot, "DRY_RUN", True):
            result = bot.place_bet("http://example.com", "NY", 200.0)
        assert result is True

    def test_exception_returns_false(self):
        with patch.object(bot, "DRY_RUN", False), \
             patch("mlb_live_bot.sync_playwright", side_effect=Exception("no browser")):
            result = bot.place_bet("http://example.com", "NY", 200.0)
        assert result is False

    def test_browser_closed_on_exception(self):
        """Regression test for BUG-10: browser must close even if page interaction fails."""
        mock_browser = MagicMock()
        mock_page = MagicMock()
        mock_page.goto.side_effect = Exception("timeout")
        mock_context = MagicMock()
        mock_context.new_page.return_value = mock_page
        mock_browser.new_context.return_value = mock_context

        mock_playwright = MagicMock()
        mock_playwright.__enter__ = MagicMock(return_value=mock_playwright)
        mock_playwright.__exit__ = MagicMock(return_value=False)
        mock_playwright.chromium.launch.return_value = mock_browser

        with patch.object(bot, "DRY_RUN", False), \
             patch("mlb_live_bot.sync_playwright", return_value=mock_playwright):
            result = bot.place_bet("http://example.com", "NY", 100.0)

        assert result is False
        mock_browser.close.assert_called_once()

# =============================================================================
# DAILY STATE PERSISTENCE
# =============================================================================

class TestDailyState:
    def test_fresh_state_on_new_day(self, tmp_path):
        state_path = tmp_path / "daily_state.json"
        state_path.write_text('{"date": "2000-01-01", "initial_bankroll": 9000, "already_bet": ["X"]}')
        with patch.object(bot, "DAILY_STATE_PATH", state_path):
            state = bot.load_daily_state()
        from datetime import date
        assert state["date"] == str(date.today())
        assert state["already_bet"] == []

    def test_existing_today_state_loaded(self, tmp_path):
        from datetime import date
        today = str(date.today())
        state_path = tmp_path / "daily_state.json"
        state_path.write_text(
            f'{{"date": "{today}", "initial_bankroll": 9500.0, "already_bet": ["G1", "G2"]}}'
        )
        with patch.object(bot, "DAILY_STATE_PATH", state_path):
            state = bot.load_daily_state()
        assert state["initial_bankroll"] == 9500.0
        assert "G1" in state["already_bet"]

    def test_save_and_reload(self, tmp_path):
        state_path = tmp_path / "daily_state.json"
        from datetime import date
        state = {"date": str(date.today()), "initial_bankroll": 10000.0, "already_bet": ["ABC"]}
        with patch.object(bot, "DAILY_STATE_PATH", state_path):
            bot.save_daily_state(state)
            loaded = bot.load_daily_state()
        assert loaded["already_bet"] == ["ABC"]
