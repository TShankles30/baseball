import os
from dotenv import load_dotenv
load_dotenv()

# ── Jurisdiction ──────────────────────────────────────────────────────────────
USER_STATE = os.getenv('USER_STATE', 'AL')
LEGAL_BETTING_STATES = [
    'AZ','CO','CT','DC','IL','IN','IA','KS','KY','LA','MA','MD','MI',
    'NJ','NY','OH','OR','PA','TN','VA','WV','WY','NV','NH','RI','VT',
    'DE','WA','MT','NM','AR'
]
IS_LEGAL_STATE = USER_STATE in LEGAL_BETTING_STATES
OFFSHORE_MODE  = not IS_LEGAL_STATE

PAPER_TRADING_MODE = True
PAPER_TRADING_START_DATE = None
PAPER_TRADING_MIN_WEEKS  = 4

KELLY_FRACTION              = 0.25
MAX_BET_UNITS               = 3.0
DAILY_LOSS_LIMIT_UNITS      = 10.0
MAX_SIMULTANEOUS_EXPOSURE   = 0.10
UNIT_RECALCULATION_DAY      = 'monday'

MIN_PITCHER_IP   = 20
MIN_EDGE         = 0.03
KPROP_MIN_EDGE   = 0.04
KPROP_MIN_IP     = 30
STEAM_MOVE_THRESHOLD = 2.0
ROLLING_DAYS     = 30

DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///mlb_model.db')

PRE_RULE_CHANGE_SEASONS  = [2019, 2021, 2022]
POST_RULE_CHANGE_SEASONS = [2023, 2024, 2025]
RECENCY_WEIGHT_POST = 3.0
RECENCY_WEIGHT_PRE  = 1.0

CLV_BENCHMARK_PRIORITY = [
    'pinnacle','circa','westgate','betonline','bookmaker',
    'draftkings','fanduel','betmgm','caesars','bovada',
]
BOOKS = CLV_BENCHMARK_PRIORITY

BOOTSTRAP_ITERATIONS      = 500
WIDE_CONFIDENCE_THRESHOLD = 0.08

TIMING_BUCKETS_HOURS = [0.5, 1, 2, 4, 8, 12, 24, 48, 999]

CLV_EROSION_TRIGGER       = 100
FEATURE_DRIFT_THRESHOLD   = 0.20
MANDATORY_RETRAIN_DATES   = ['03-01']
VIF_THRESHOLD             = 10.0
OVERFIT_AUC_GAP_THRESHOLD = 0.07

NWS_REFRESH_HOURS_BEFORE_GAME = 3
RAIN_DELAY_PRECIP_THRESHOLD   = 0.50

MIN_BETS_FOR_SIGNIFICANCE = 500
VARIANCE_SIM_ITERATIONS   = 10_000

TRADE_DEADLINE_IMPACT_DAYS  = 15
TRADE_SIGNIFICANT_WRC_FLOOR = 115

DH_INNINGS = 7
CALLUP_UNCERTAINTY_IP_THRESHOLD = 10
SEPTEMBER_RELIABILITY_DISCOUNT = 0.85
ARB_MIN_PROFIT_PCT = 0.5

LINE_OPEN_MONITOR_HOURS_BEFORE = 72
LINE_OPEN_CHECK_INTERVAL_MIN   = 30

SHAP_TOP_N_FEATURES = 10

DATA_SOURCES_REFRESH_SCHEDULE = {
    'fangraphs_xfip':     'nightly',
    'statcast':           'post_game',
    'steamer':            'weekly',
    'park_factors':       'annual',
    'lineups':            'every_15_min',
    'odds':               'every_60_min',
    'injuries':           'every_30_min',
    'weather_forecast':   'every_60_min',
    'weather_nws':        'every_30_min',
    'trades':             'daily_9am',
    'umpire_assignments': 'daily_morning',
}

OPENING_DAY = {
    2023: '2023-03-30',
    2024: '2024-03-20',
    2025: '2025-03-27',
}

MODEL_VERSION = None

CORE_FEATURES = [
    'home_sp_effective_xfip', 'away_sp_effective_xfip',
    'home_wrc_vs_hand', 'away_wrc_vs_hand',
    'park_run_factor', 'is_post_rule_change',
]

CORRELATION_MATRIX = {
    ('ml_home', 'ml_away'): 1.0,
    ('ml_home', 'over'): 0.15,
    ('ml_home', 'under'): -0.15,
    ('ml_away', 'over'): 0.15,
    ('ml_away', 'under'): -0.15,
    ('over', 'under'): -1.0,
    ('f5_home', 'ml_home'): 0.75,
    ('f5_away', 'ml_away'): 0.75,
    ('f5_over', 'over'): 0.60,
}
