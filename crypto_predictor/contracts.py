"""Shared contracts. UTC timestamps are integer elapsed hours since Unix epoch.
Features use completed bars available at as_of; endpoints must match exactly.
Array dimensions: A assets, S scales, F features, H horizons, B batches.
"""
from dataclasses import dataclass
import numpy as np

HORIZONS = (3, 24, 168)
SCALES = (3, 24, 168)

@dataclass(frozen=True)
class MarketData:
    timestamps: np.ndarray  # [T] hourly UTC
    prices: np.ndarray  # [T,A], NaN means missing
    volumes: np.ndarray  # [T,A]
    availability: np.ndarray  # [T,A] UTC hours
    asset_ids: tuple[str, ...]
    venue: str = 'synthetic'
    version: str = 'synthetic-v1'

@dataclass(frozen=True)
class Sample:
    sample_id: str
    venue: str
    asset_ids: tuple[str, ...]
    as_of_timestamp: int
    feature_availability_timestamps: np.ndarray
    features: np.ndarray  # [A,S,F]
    missingness: np.ndarray  # [A,S,F], True means missing
    target_log_returns: np.ndarray  # [A,H], masked entries zero
    label_end_timestamps: np.ndarray  # [A,H]
    label_validity: np.ndarray  # [A,H]

@dataclass(frozen=True)
class ForecastRecord:
    asset: str
    venue: str
    forecast_timestamp: int
    horizon: int
    center: float
    lower: float
    upper: float
    model_id: str
    dataset_id: str
    split_id: str
    training_cutoff: int
    latest_training_label_endpoint: int

# Data API: synthetic_data(n_hours=1200,n_assets=3,seed=7)->MarketData;
# build_sample(data,index,horizons=HORIZONS,scales=SCALES)->Sample;
# chronological_split(samples,train_cutoff,validation_cutoff)->dict[str,list[Sample]]
# train includes only origins and all valid endpoints strictly before train_cutoff;
# validation likewise purges endpoints at/after validation_cutoff; test starts there.
# Model API: SmallForecaster(n_scales,n_features,n_horizons,hidden=16),
# forward(features[B,A,S,F])->(center,lower,upper), each [B,A,H].
# interval_loss(center,lower,upper,target,valid,scales=None,alpha=0.2)->scalar.
# Systems API: write_run(path,config,metrics,predictions,metadata)->None.
