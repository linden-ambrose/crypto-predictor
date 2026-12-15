"""Shared dataset-only contract; registry IDs are not trainable embeddings."""
from datetime import datetime, timezone
import hashlib
import json
from .highres_contracts import (GRANULARITY, LATENCY_SECONDS, HORIZONS, BLOCKS,
                               FEATURE_NAMES, MIN_RETURN_COVERAGE, HighResGrid)
VERSION = 'coinbase-usd-own-history-60d-v1'
VENUE = 'coinbase_exchange'
PRODUCTS = ('LTC-USD','BTC-USD','ETH-USD','BCH-USD','XRP-USD','ADA-USD',
            'DOGE-USD','LINK-USD','SOL-USD','AVAX-USD','DOT-USD','ATOM-USD')
START = int(datetime(2019, 1, 1, tzinfo=timezone.utc).timestamp())
FIT_END = 1719792000
DEV_END = 1727740800
CALIBRATION_END = 1735689600
VALIDATION_END = 1751328000
SOURCE_START = START - 1440 * 3600 - GRANULARITY
SOURCE_END = VALIDATION_END
PARTITIONS = (('fit', START, FIT_END), ('dev', FIT_END, DEV_END),
              ('calibration', DEV_END, CALIBRATION_END),
              ('validation', CALIBRATION_END, VALIDATION_END))
HTTP_ATTEMPT_LIMIT = 35000
SAMPLE_FIELDS = ('product_id','venue','origin','forecast_available_at','data_version',
                 'layout_hash','features','missingness','targets','validlabels',
                 'label_endpoints','label_available_at','partition','eligible',
                 'exclusion_reasons')


def product_identity(product):
    if product not in PRODUCTS:
        raise ValueError('Product outside explicit candidate registry')
    base, quote = product.split('-')
    return dict(product_id=product, base_currency=base, quote_currency=quote,
                venue=VENUE, volume_unit=base)


def layout_metadata():
    return dict(version=VERSION, source_granularity_seconds=GRANULARITY,
                publication_latency_seconds=LATENCY_SECONDS,
                availability='assumed close+60 seconds; not measured historical publication',
                blocks=[dict(name=n,left_seconds=a,right_seconds=b,width_seconds=w,buckets=k,
                             interval='(left,right] five-minute close times')
                        for n,a,b,w,k in BLOCKS],
                feature_order=list(FEATURE_NAMES), shape=[880,10], vector_size=17600,
                flattening='bucket-major: ten standardized values then ten missing flags; E,D,C,B,A oldest first',
                horizons=list(HORIZONS), minimum_return_coverage=MIN_RETURN_COVERAGE,
                origin_spacing_seconds=3600, own_asset_only=True,
                asset_identity='explicit registry metadata only; no model embedding migration',
                volume_unit='base asset units per five-minute source candle',
                scaler='per asset, bucket and feature; eligible fit origins only; missing excluded; population std; <=1e-8 becomes1')


LAYOUT_HASH = hashlib.sha256(json.dumps(layout_metadata(),sort_keys=True).encode()).hexdigest()


def partition(origin):
    for name, begin, end in PARTITIONS:
        if begin <= origin < end:
            return name
    return None  # no holdout samples in this expansion store


def sampler_specification(seed=7):
    return dict(version=VERSION, seed=seed, asset_probabilities='uniform over eligible fit assets',
                within_asset='uniform eligible fit origin, with replacement',
                draws_per_epoch='number of eligible fit assets times largest per-asset eligible fit row count',
                updates_per_epoch='ceil(draws_per_epoch/effective_batch); final partial batch uses actual valid cells',
                deterministic='numpy Generator(PCG64(SeedSequence([seed, epoch]))); draw asset then origin per sample',
                evaluation='each eligible cell once; report per asset/horizon and equal-asset macro means',
                warning='overlapping origins and correlated assets are not independent observations')
