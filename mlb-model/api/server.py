"""
MLB Model v5 FINAL — Flask API Server
All endpoints + APScheduler background jobs.
"""
import json
import logging
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request
from flask_cors import CORS

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# In-memory caches
predictions_cache: dict = {}   # {game_id: prediction_dict}
alerts_cache: list      = []   # active opening line alerts
shap_cache: dict        = {}   # {game_id: shap_explanation}
freeze_cache: list      = []   # active line freeze alerts


def create_app():
    app = Flask(__name__)
    CORS(app)

    # ── Lazy imports (avoids circular imports at startup) ─────────────────────
    def _cfg():
        import config
        return config

    # =========================================================================
    # Status
    # =========================================================================

    @app.route('/api/status')
    def status():
        try:
            cfg = _cfg()
            from pipeline.data_freshness import get_data_freshness_report
            freshness = get_data_freshness_report(datetime.utcnow().date())
            return jsonify({
                'status': 'ok',
                'paper_trading_mode': cfg.PAPER_TRADING_MODE,
                'database_url': cfg.DATABASE_URL[:30] + '...',
                'user_state': cfg.USER_STATE,
                'is_legal_state': cfg.IS_LEGAL_STATE,
                'offshore_mode': cfg.OFFSHORE_MODE,
                'model_version': cfg.MODEL_VERSION,
                'any_critical_data_stale': freshness.get('any_critical_stale', False),
                'timestamp': datetime.utcnow().isoformat(),
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Games
    # =========================================================================

    @app.route('/api/games/today')
    def games_today():
        try:
            games = list(predictions_cache.values())
            return jsonify({'games': games, 'count': len(games), 'timestamp': datetime.utcnow().isoformat()})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/game/<game_id>')
    def game_detail(game_id):
        try:
            prediction = predictions_cache.get(game_id)
            if not prediction:
                return jsonify({'error': 'Game not found'}), 404
            shap = shap_cache.get(game_id)
            if shap:
                prediction['shap_explanation'] = shap
            from pipeline.data_freshness import get_data_freshness_report
            prediction['data_freshness'] = get_data_freshness_report(datetime.utcnow().date())
            return jsonify(prediction)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/odds/current')
    def odds_current():
        try:
            from pipeline.fetch_odds import load_latest_snapshot
            df = load_latest_snapshot()
            return jsonify({'odds': df.to_dict('records') if not df.empty else [], 'count': len(df)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # SHAP Explainability
    # =========================================================================

    @app.route('/api/game/<game_id>/explain')
    def explain_game(game_id):
        try:
            if game_id in shap_cache:
                return jsonify(shap_cache[game_id])
            prediction = predictions_cache.get(game_id)
            if not prediction:
                return jsonify({'error': 'No prediction found for game'}), 404
            return jsonify({'game_id': game_id, 'message': 'SHAP not yet computed', 'prediction': prediction})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/game/<game_id>/explain/<bet_type>')
    def explain_game_bet_type(game_id, bet_type):
        try:
            shap_data = shap_cache.get(game_id, {})
            return jsonify({'game_id': game_id, 'bet_type': bet_type, 'shap': shap_data})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Alerts
    # =========================================================================

    @app.route('/api/alerts')
    def get_alerts():
        try:
            all_alerts = alerts_cache + [{'type': 'freeze', **f} for f in freeze_cache]
            all_alerts.sort(key=lambda a: abs(a.get('juice_adjusted_edge', 0)), reverse=True)
            return jsonify({'alerts': all_alerts, 'count': len(all_alerts)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/alerts/opening-lines')
    def get_opening_line_alerts():
        try:
            return jsonify({'alerts': alerts_cache, 'count': len(alerts_cache)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/alerts/line-freeze')
    def get_line_freeze_alerts():
        try:
            return jsonify({'alerts': freeze_cache, 'count': len(freeze_cache)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/alerts/<int:alert_id>/act', methods=['POST'])
    def act_on_alert(alert_id):
        try:
            from tracker.db import get_session, OpeningLineAlert
            session = get_session()
            alert = session.query(OpeningLineAlert).filter_by(id=alert_id).first()
            if not alert:
                return jsonify({'error': 'Alert not found'}), 404
            alert.acted_on = True
            session.commit()
            return jsonify({'success': True, 'alert_id': alert_id})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Bankroll
    # =========================================================================

    @app.route('/api/bankroll/portfolio')
    def portfolio():
        try:
            from tracker.bankroll import get_portfolio_recommendation, get_current_bankroll_units
            from tracker.bets import get_open_bets
            open_bets = get_open_bets()
            bankroll_units = get_current_bankroll_units()
            value_bets_today = [p.get('value_bets', []) for p in predictions_cache.values()]
            flat_value_bets = [b for sublist in value_bets_today for b in sublist]
            result = get_portfolio_recommendation(flat_value_bets, open_bets, bankroll_units)
            return jsonify({'portfolio_kelly': result, 'bankroll_units': bankroll_units})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/bankroll/portfolio/calculate', methods=['POST'])
    def portfolio_calculate():
        try:
            data = request.get_json()
            bets = data.get('bets', [])
            from tracker.bankroll import portfolio_kelly
            from config import CORRELATION_MATRIX
            result = portfolio_kelly(bets, CORRELATION_MATRIX)
            return jsonify({'result': result})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/bankroll/projection')
    def bankroll_projection():
        try:
            from tracker.db import get_session, BankrollProjection
            session = get_session()
            proj = session.query(BankrollProjection).order_by(BankrollProjection.run_date.desc()).first()
            if not proj:
                return jsonify({'message': 'No projection run yet. POST to /api/bankroll/projection/run'}), 404
            return jsonify({
                'starting_bankroll': proj.starting_bankroll,
                'win_rate_assumed': proj.win_rate_assumed,
                'avg_edge_assumed': proj.avg_edge_assumed,
                'p50_final': proj.p50_final,
                'p10_final': proj.p10_final,
                'p90_final': proj.p90_final,
                'prob_double': proj.prob_double,
                'prob_ruin': proj.prob_ruin,
                'run_date': proj.run_date.isoformat() if proj.run_date else None,
                'interpretation': proj.interpretation,
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/bankroll/projection/run', methods=['POST'])
    def run_projection():
        try:
            data = request.get_json()
            starting_bankroll = float(data.get('starting_bankroll', 3000))
            win_rate  = float(data.get('win_rate', 0.54))
            avg_edge  = float(data.get('avg_edge', 0.03))
            from tracker.bankroll_projector import project_bankroll
            result = project_bankroll(starting_bankroll, win_rate, avg_edge)
            # Save to DB
            from tracker.db import get_session, BankrollProjection
            session = get_session()
            proj = BankrollProjection(
                starting_bankroll=starting_bankroll,
                win_rate_assumed=win_rate,
                avg_edge_assumed=avg_edge,
                p50_final=result['p50_final'],
                p10_final=result['p10_final'],
                p90_final=result['p90_final'],
                prob_double=result['prob_double'],
                prob_ruin=result['prob_ruin'],
                interpretation=result['interpretation'],
                n_weeks=78,
            )
            session.add(proj)
            session.commit()
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Bets
    # =========================================================================

    @app.route('/api/bets/log', methods=['POST'])
    def log_bet():
        try:
            data = request.get_json()
            from tracker.bets import log_bet as _log_bet
            bet_id = _log_bet(
                game_id=data['game_id'],
                bet_type=data['bet_type'],
                team=data.get('team'),
                odds=int(data['odds']),
                units=float(data['units']),
                model_prob=data.get('model_prob'),
                edge=data.get('edge'),
                book=data.get('book'),
                home_team=data.get('home_team'),
                away_team=data.get('away_team'),
            )
            return jsonify({'success': True, 'bet_id': bet_id})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/bets')
    def get_bets():
        try:
            paper_param = request.args.get('paper')
            paper_only = paper_param == 'true' if paper_param else False
            live_only  = paper_param == 'false' if paper_param else False
            from tracker.bets import get_bets_df
            df = get_bets_df(paper_only=paper_only, live_only=live_only)
            records = df.to_dict('records') if not df.empty else []
            return jsonify({'bets': records, 'count': len(records)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/bets/<int:bet_id>/settle', methods=['POST'])
    def settle_bet(bet_id):
        try:
            data = request.get_json()
            from tracker.bets import settle_bet as _settle
            _settle(bet_id, data['result'], data.get('closing_odds'), is_paper=data.get('is_paper', False))
            return jsonify({'success': True})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/bets/clv-report')
    def clv_report():
        try:
            from tracker.bets import get_bets_df
            from tracker.clv import clv_report as _clv_report
            df = get_bets_df()
            report = _clv_report(df)
            return jsonify(report)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Paper Trading
    # =========================================================================

    @app.route('/api/paper/report')
    def paper_report():
        try:
            from tracker.bets import get_bets_df
            from paper_trading_report import generate_paper_trading_report
            paper_bets = get_bets_df(paper_only=True)
            if paper_bets.empty:
                return jsonify({'message': 'No paper bets logged yet', 'recommendation': 'CONTINUE_PAPER_TRADING'})
            report = generate_paper_trading_report(paper_bets)
            return jsonify(report)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/paper/bets')
    def paper_bets():
        try:
            from tracker.bets import get_bets_df
            df = get_bets_df(paper_only=True)
            return jsonify({'bets': df.to_dict('records') if not df.empty else [], 'count': len(df)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/paper/status')
    def paper_status():
        try:
            cfg = _cfg()
            return jsonify({'paper_trading_mode': cfg.PAPER_TRADING_MODE})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/paper/go-live', methods=['POST'])
    def paper_go_live():
        try:
            from tracker.bets import get_bets_df
            from paper_trading_report import generate_paper_trading_report
            paper_bets_df = get_bets_df(paper_only=True)
            if paper_bets_df.empty:
                return jsonify({'success': False, 'reason': 'No paper bets logged'}), 400
            report = generate_paper_trading_report(paper_bets_df)
            if report.get('recommendation') != 'READY_TO_GO_LIVE':
                failed = [k for k, v in report['checklist'].items() if not v]
                return jsonify({'success': False, 'reason': 'Checklist failed', 'failed_checks': failed}), 400
            # In production: update config/env here
            return jsonify({'success': True, 'message': 'All checks passed. Update PAPER_TRADING_MODE=False in config.py'})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Data Freshness
    # =========================================================================

    @app.route('/api/data/freshness')
    def data_freshness():
        try:
            from pipeline.data_freshness import get_data_freshness_report
            report = get_data_freshness_report(datetime.utcnow().date())
            return jsonify(report)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/data/freshness/<game_id>')
    def data_freshness_game(game_id):
        try:
            from pipeline.data_freshness import get_data_freshness_report
            report = get_data_freshness_report(datetime.utcnow().date())
            pred = predictions_cache.get(game_id, {})
            report['game_data_as_of'] = pred.get('data_as_of', {})
            return jsonify(report)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Model
    # =========================================================================

    @app.route('/api/model/group-attribution')
    def group_attribution():
        try:
            from tracker.db import get_session, ModelHealth
            session = get_session()
            latest = session.query(ModelHealth).order_by(ModelHealth.run_date.desc()).first()
            if not latest or not latest.group_attribution_json:
                return jsonify({'message': 'No attribution data yet — run pipeline first'})
            return jsonify({'group_attribution': json.loads(latest.group_attribution_json),
                            'model_version': latest.version, 'run_date': str(latest.run_date)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/model/group-attribution/history')
    def group_attribution_history():
        try:
            from tracker.db import get_session, GroupAttributionHistory
            session = get_session()
            history = session.query(GroupAttributionHistory).order_by(
                GroupAttributionHistory.run_date.desc()).limit(500).all()
            records = [{'model_version': h.model_version, 'run_date': str(h.run_date),
                        'group_name': h.group_name, 'shap_pct': h.shap_pct} for h in history]
            return jsonify({'history': records})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/model/health')
    def model_health():
        try:
            from tracker.db import get_session, ModelHealth
            session = get_session()
            records = session.query(ModelHealth).order_by(ModelHealth.run_date.desc()).limit(20).all()
            data = [{'model_type': r.model_type, 'version': r.version, 'train_auc': r.train_auc,
                     'cv_auc': r.cv_auc, 'overfit_gap': r.overfit_gap, 'run_date': str(r.run_date)}
                    for r in records]
            return jsonify({'model_health': data})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # K Props
    # =========================================================================

    @app.route('/api/kprops/today')
    def kprops_today():
        try:
            from alternate_markets.kprops import k_prop_report
            all_kprops = []
            for game_id, pred in predictions_cache.items():
                features = pred.get('features', {})
                report = k_prop_report(game_id, features)
                if report['value_bets']:
                    all_kprops.append(report)
            all_kprops.sort(key=lambda x: max((b['edge'] for b in x['value_bets']), default=0), reverse=True)
            return jsonify({'kprops': all_kprops, 'count': len(all_kprops)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/kprops/<game_id>')
    def kprops_game(game_id):
        try:
            from alternate_markets.kprops import k_prop_report
            pred = predictions_cache.get(game_id, {})
            features = pred.get('features', {})
            report = k_prop_report(game_id, features)
            return jsonify(report)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Variance
    # =========================================================================

    @app.route('/api/variance/simulate')
    def variance_simulate():
        try:
            win_rate     = float(request.args.get('win_rate', 0.54))
            n_bets       = int(request.args.get('n_bets', 200))
            units_per_bet = float(request.args.get('units_per_bet', 1.0))
            from tracker.variance_simulator import simulate_variance
            result = simulate_variance(win_rate, n_bets, units_per_bet)
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    # =========================================================================
    # Scheduler setup
    # =========================================================================

    def setup_scheduler():
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            import pytz

            scheduler = BackgroundScheduler(timezone=pytz.utc)

            def _is_operating_hours():
                now = datetime.utcnow()
                # Shut down jobs between 11pm and 7am UTC
                return 7 <= now.hour < 23

            def job_snapshot_odds():
                if not _is_operating_hours():
                    return
                try:
                    from pipeline.fetch_odds import snapshot_odds, load_latest_snapshot, load_previous_snapshot
                    current = snapshot_odds()
                    if not current.empty:
                        prev = load_previous_snapshot()
                        from pipeline.fetch_line_open_times import check_for_opening_lines
                        import pandas as pd
                        new_alerts = check_for_opening_lines(pd.DataFrame(), prev, current)
                        if new_alerts:
                            alerts_cache.extend(new_alerts)
                            # Deduplicate
                            seen = set()
                            deduped = []
                            for a in alerts_cache:
                                key = (a.get('game_id'), a.get('bet_type'), a.get('book'))
                                if key not in seen:
                                    seen.add(key)
                                    deduped.append(a)
                            alerts_cache.clear()
                            alerts_cache.extend(deduped)
                except Exception as e:
                    logger.error(f"job_snapshot_odds error: {e}")

            def job_lineup_refresh():
                if not _is_operating_hours():
                    return
                try:
                    from pipeline.fetch_lineups import fetch_lineups
                    fetch_lineups(None)
                except Exception as e:
                    logger.error(f"job_lineup_refresh error: {e}")

            def job_nws_refresh():
                if not _is_operating_hours():
                    return
                try:
                    from pipeline.fetch_weather import fetch_weather
                    fetch_weather(None)
                except Exception as e:
                    logger.error(f"job_nws_refresh error: {e}")

            def job_trade_refresh():
                try:
                    from pipeline.fetch_trades import fetch_trades
                    fetch_trades()
                except Exception as e:
                    logger.error(f"job_trade_refresh error: {e}")

            def job_retrain_check():
                try:
                    from model_health.refresh_cadence import check_retrain_needed
                    triggers = check_retrain_needed()
                    if triggers:
                        logger.warning(f"Retrain triggers detected: {triggers}")
                except Exception as e:
                    logger.error(f"job_retrain_check error: {e}")

            def job_bankroll_projection():
                try:
                    from tracker.bets import get_bets_df
                    from tracker.bankroll_projector import project_bankroll
                    df = get_bets_df()
                    settled = df[df['result'].isin(['WIN', 'LOSS'])] if not df.empty else df
                    win_rate = float(settled['result'].eq('WIN').mean()) if len(settled) >= 50 else 0.54
                    project_bankroll(3000, win_rate, 0.03)
                except Exception as e:
                    logger.error(f"job_bankroll_projection error: {e}")

            # Register jobs
            scheduler.add_job(job_snapshot_odds,    'interval', minutes=60,   id='snapshot_odds')
            scheduler.add_job(job_lineup_refresh,   'interval', minutes=15,   id='lineup_refresh')
            scheduler.add_job(job_nws_refresh,      'interval', minutes=30,   id='nws_refresh')
            scheduler.add_job(job_trade_refresh,    'cron',     hour=9,       id='trade_refresh')
            scheduler.add_job(job_retrain_check,    'cron',     hour=6,       id='retrain_check')
            scheduler.add_job(job_bankroll_projection, 'cron', day_of_week='mon', hour=8, id='bankroll_proj')

            scheduler.start()
            logger.info("APScheduler started with all jobs")
            return scheduler
        except Exception as e:
            logger.error(f"Scheduler setup failed: {e}")
            return None

    # Start scheduler when app is created
    setup_scheduler()

    return app


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000, host='0.0.0.0')
