"""Real pilot contract: all timestamps UNIX seconds UTC, never elapsed-hour integers.
Coinbase candle times denote interval OPEN. Prices are completed CLOSE prices.
Historical publication times are unknown: assume close+60 seconds availability,
record this latency assumption, and never represent it as observed provenance.
Forecast at origin close+latency; target endpoint origin close+h*3600.
Exact missing endpoints remain invalid; no forward fills. Split on forecast times
and purge labels whose assumed availability is >= partition cutoff.
"""
from dataclasses import dataclass
import numpy as np

ASSETS = ('BTC-USD', 'ETH-USD')
HORIZONS = (3, 24, 168)
SCALES = (3, 24, 168)
START = '2023-01-01T00:00:00Z'
END = '2026-01-01T00:00:00Z'  # exclusive candle-open boundary
TRAIN_CUTOFF = 1735689600  # 2025-01-01 UTC
VALIDATION_CUTOFF = 1751328000  # 2025-07-01 UTC
CALIBRATION_CUTOFF = 1727740800  # 2024-10-01 UTC, within training

@dataclass(frozen=True)
class PilotArrays:
    timestamps: np.ndarray  # [N] candle CLOSE seconds
    forecast_times: np.ndarray  # [N] close + assumed latency
    features: np.ndarray  # [N,A,S,F], explicit mask, unavailable values zero
    missingness: np.ndarray  # same, True means unavailable
    targets: np.ndarray  # [N,A,H], invalid zero
    label_endpoints: np.ndarray  # [N,H] exact CLOSE target times
    label_available: np.ndarray  # [N,H] endpoint + assumed latency
    label_valid: np.ndarray  # [N,A,H]
    origin_valid: np.ndarray  # [N,A]
    trailing_volatility: np.ndarray  # [N,A] causal hourly std; NaN if insufficient
    asset_ids: tuple[str, ...]
    data_version: str
    metadata: dict

# Data APIs in coinbase.py:
# fetch_sample(cache_dir)->dict: at least 24 historical candles per product, verify
# fetch_history(cache_dir,start=START,end=END)->Path manifest; immutable raw JSON
# load_market(cache_dir)->MarketData: legacy hour timestamps denote closes,
# availability <= as_of to permit old builder, NEVER historical latency claim.
# Real API in real_features.py:
# build_pilot_arrays(cache_dir,latency_seconds=60)->PilotArrays (efficient CPU).
# Baselines API in real_baselines.py:
# evaluate_baselines(arrays, ridge_alpha=10.0, interval_alpha=.2)->dict:
# {'config':dict,'metrics':dict,'predictions':list[dict],'metadata':dict,
#  'state':dict}; validation ONLY, common valid mask across models. NO holdout
# labels/features used for fit/calibration/model selection; training fit before
# CALIBRATION_CUTOFF with labels available before it; calibrate on Oct-Dec2024
# with labels available before TRAIN_CUTOFF, never refit after calibration.
# Fixed alpha, no tuning; train-only preprocessing; per-asset,horizon ridge;
# training calibration residual quantiles for linear interval; zero degenerate
# interval; trailing normal-reference volatility interval. Scores original units.
