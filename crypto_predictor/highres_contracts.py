"""Independent v1 contract for LTC five-minute, 60-day history inputs."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib,json
import numpy as np
VERSION='ltc-5m-history-60d-v1'
GRANULARITY=300
LATENCY_SECONDS=60
ASSET='LTC-USD'
HORIZONS=(3,24,168)
FEATURE_NAMES=('first_return','last_return','min_return','max_return','cumulative_return','realized_volatility','mean_log_volume','return_coverage','available_history_hours','relative_high_low')
# oldest->newest; (left,right] candle-close intervals relative to origin T.
BLOCKS=(('E',-1440*3600,-720*3600,21600,120),('D',-720*3600,-168*3600,10800,184),('C',-168*3600,-72*3600,3600,96),('B',-72*3600,-24*3600,900,192),('A',-24*3600,0,300,288))
LEFT=np.concatenate([np.arange(a,b,w,dtype=np.int64) for _,a,b,w,n in BLOCKS])
RIGHT=np.concatenate([np.arange(a+w,b+w,w,dtype=np.int64) for _,a,b,w,n in BLOCKS])
assert len(LEFT)==880 and np.array_equal(RIGHT[:-1],LEFT[1:])
START=int(datetime(2023,1,1,tzinfo=timezone.utc).timestamp())
END=int(datetime(2026,1,1,tzinfo=timezone.utc).timestamp())
SOURCE_START=START-1440*3600-300
PARTITIONS=(('fit',START,1719792000),('dev',1719792000,1727740800),('calibration',1727740800,1735689600),('validation',1735689600,1751328000))
MIN_RETURN_COVERAGE=.95
@dataclass
class HighResGrid:
    open_seconds:np.ndarray
    candles:np.ndarray # [G,5]: low,high,open,close,volume; absent rows allNaN
    data_version:str
    metadata:dict
    def __post_init__(self):
        self.open_seconds=np.asarray(self.open_seconds,dtype=np.int64)
        self.candles=np.asarray(self.candles,dtype=np.float64)
        if self.candles.shape!=(len(self.open_seconds),5) or len(self.open_seconds)<2 or np.any(np.diff(self.open_seconds)!=300) or np.any(self.open_seconds%300):raise ValueError('Exact aligned five-minute grid required')
def layout_metadata():
    return dict(version=VERSION,asset=ASSET,source_granularity_seconds=300,publication_latency_seconds=60,availability='assumed close+60s, not measured',blocks=[dict(name=n,left_seconds=a,right_seconds=b,width_seconds=w,buckets=k,interval='(left,right] close times') for n,a,b,w,k in BLOCKS],feature_order=list(FEATURE_NAMES),flattening='bucket-major: 10 standardized values then10 missing flags; oldest->newest E,D,C,B,A',shape=[880,10],vector_size=17600,token_sequence=['history','learned_LTC_query'],minimum_return_coverage=MIN_RETURN_COVERAGE,horizons=list(HORIZONS),units='log returns; sqrt(sum 5m return^2); log1p 5m volume; coveragefraction; cachegrid hours; mean (high-low)/close')
LAYOUT_HASH=hashlib.sha256(json.dumps(layout_metadata(),sort_keys=True).encode()).hexdigest()
