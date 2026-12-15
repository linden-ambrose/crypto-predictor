"""Vectorized causal multiscale features with UTC-second forecast/label timing."""
import numpy as np
from .coinbase import load_candles
from .pilot_contracts import PilotArrays, ASSETS, HORIZONS, SCALES

FEATURE_NAMES = ('first_return', 'last_return', 'min_return', 'max_return',
                 'cumulative_return', 'realized_volatility', 'mean_log_volume',
                 'return_coverage', 'available_history_hours', 'relative_high_low')


def _windows(values, width, offset=0, fill=np.nan):
    """Row t contains [t-offset-width+1,...,t-offset], oldest first."""
    n = len(values)
    padded = np.pad(values, ((width-1+offset, 0), (0, 0)), constant_values=fill)
    return np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)[:n]


def build_arrays(open_seconds, candles, asset_ids=ASSETS, data_version='fixture',
                 metadata=None, latency_seconds=60):
    """Pure fixture-friendly builder; candles columns low/high/open/close/volume.

The full dense hourly grid is required, with missing candles represented by
all NaNs. No future arrays participate in feature construction. Volatility
uses the last 24 one-hour log returns (population std, >=12 observed returns).
Latency is an explicit assumption, never measured historical publication.
"""
    opens = np.asarray(open_seconds, dtype=np.int64)
    candles = np.asarray(candles, dtype=np.float64)
    if opens.ndim != 1 or not len(opens) or np.any(np.diff(opens) != 3600) or np.any(opens % 3600):
        raise ValueError('Require dense increasing hourly candle-open UTC seconds')
    if candles.shape != (len(opens),len(asset_ids),5):
        raise ValueError('Candles must have shape [N,A,5]')
    if not isinstance(latency_seconds, int) or latency_seconds < 0:
        raise ValueError('Latency must be nonnegative integer seconds')
    if np.isinf(candles).any():
        raise ValueError('Infinite candle values')
    observed = np.isfinite(candles).all(axis=2)
    if np.any(np.isfinite(candles).any(axis=2) & ~observed):
        raise ValueError('Missing candles must contain all NaNs')
    low, high, opening, price, volume = [candles[:,:,i] for i in range(5)]
    if np.any(observed & ((low <= 0) | (volume < 0) | (high < low) | (opening < low) | (opening > high) | (price < low) | (price > high))):
        raise ValueError('Invalid OHLCV candle')
    n, assets = price.shape
    returns = np.full((n,assets),np.nan)
    return_valid = observed[1:] & observed[:-1]
    np.log(np.divide(price[1:],price[:-1],out=np.ones_like(price[1:]),where=return_valid),out=returns[1:])
    returns[1:][~return_valid] = np.nan
    log_volume = np.log1p(volume)
    relative_range = (high-low)/price
    features = np.zeros((n,assets,len(SCALES),len(FEATURE_NAMES)),dtype=np.float32)
    missingness = np.ones_like(features,dtype=bool)
    previous = 0
    for si, scale in enumerate(SCALES):
        width = scale-previous
        r = _windows(returns,width,previous)
        valid = np.isfinite(r)
        count = valid.sum(axis=2)
        has = count > 0
        safe = np.where(valid,r,0)
        first_index = valid.argmax(axis=2)
        last_index = width-1-valid[:,:,::-1].argmax(axis=2)
        first = np.take_along_axis(safe,first_index[:,:,None],axis=2)[:,:,0]
        last = np.take_along_axis(safe,last_index[:,:,None],axis=2)[:,:,0]
        minimum = np.where(valid,r,np.inf).min(axis=2)
        maximum = np.where(valid,r,-np.inf).max(axis=2)
        values = (first,last,minimum,maximum,safe.sum(axis=2),np.sqrt((safe*safe).sum(axis=2)))
        for fi, value in enumerate(values):
            features[:,:,si,fi] = np.where(has,value,0)
            missingness[:,:,si,fi] = ~has
        for fi, source in ((6,log_volume),(9,relative_range)):
            windows = _windows(source,width,previous)
            valid_source = np.isfinite(windows)
            source_count = valid_source.sum(axis=2)
            total = np.where(valid_source,windows,0).sum(axis=2)
            features[:,:,si,fi] = np.divide(total,source_count,out=np.zeros_like(total),where=source_count>0)
            missingness[:,:,si,fi] = source_count == 0
        features[:,:,si,7] = count/width
        features[:,:,si,8] = np.clip(np.arange(n)+1-previous,0,width)[:,None]
        missingness[:,:,si,7:9] = False
        previous = scale
    trailing = _windows(returns,24)
    finite = np.isfinite(trailing)
    count = finite.sum(axis=2)
    safe = np.where(finite,trailing,0)
    mean = np.divide(safe.sum(axis=2),count,out=np.zeros_like(price),where=count>0)
    variance = np.divide(np.where(finite,(safe-mean[:,:,None])**2,0).sum(axis=2),count,
                         out=np.zeros_like(price),where=count>0)
    volatility = np.where(count>=12,np.sqrt(variance),np.nan)
    closes = opens+3600
    forecast_times = closes+latency_seconds
    ends = closes[:,None]+np.asarray(HORIZONS,dtype=np.int64)[None,:]*3600
    targets = np.zeros((n,assets,len(HORIZONS)),dtype=np.float32)
    label_valid = np.zeros_like(targets,dtype=bool)
    for hi,horizon in enumerate(HORIZONS):
        if horizon >= n:
            continue
        valid = observed[:-horizon] & observed[horizon:]
        label_valid[:-horizon,:,hi] = valid
        output = np.log(np.divide(price[horizon:],price[:-horizon],out=np.ones_like(price[:-horizon]),where=valid))
        targets[:-horizon,:,hi] = np.where(valid,output,0)
    meta = dict(metadata or {})
    meta.update({'feature_names': list(FEATURE_NAMES), 'scales_hours':list(SCALES),
                 'horizons_hours':list(HORIZONS), 'feature_bucket_order':'oldest-to-newest within disjoint newest/intermediate/distant buckets',
                 'timestamp_units':'UTC Unix seconds', 'candle_time':'open',
                 'close_time':'open+3600', 'availability_assumption':f'close+{latency_seconds}s; not observed historical publication',
                 'latency_seconds':latency_seconds, 'missing_policy':'all-NaN missing candles, zero masked features/targets, exact endpoints only',
                 'volatility_window_hours':24,'volatility_minimum_observations':12,
                 'volatility_ddof':0, 'asset_age':'not known; available_history_hours measures cache history only'})
    return PilotArrays(closes,forecast_times,features,missingness,targets,ends,
                       ends+latency_seconds,label_valid,observed,volatility,
                       tuple(asset_ids),data_version,meta)


def build_pilot_arrays(cache_dir,latency_seconds=60, *, assets=ASSETS):
    opens,candles,manifest = load_candles(cache_dir, assets=assets)
    return build_arrays(opens,candles,tuple(manifest['asset_ids']),manifest['data_version'],
                        {'manifest':manifest,'cache_dir':str(cache_dir)},latency_seconds)
