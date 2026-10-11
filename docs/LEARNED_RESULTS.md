# Prespecified learned-model validation results

The cross-asset attention variant did not meet the prespecified evidence gate.
Its mean three-seed training-RMS-normalized uncalibrated quantile-loss difference
versus independent attention is **-0.000461576**, with paired 95% block interval
**[-0.001503418, +0.001099167]**. All three seed differences favor joint attention,
but the interval crosses zero. Do not promote cross-asset complexity from this run.

## Design and alignment

Six actual GPU fits: independent/joint attention at seeds 7, 19, 31; identical
10,857 parameters, numerical width 32, four attention heads, fixed Adam settings,
at most 12 epochs and development-only early stopping. Fit Jan2023–Jun2024,
early-stop Jul–Sep2024, calibrate Oct–Dec2024, score Jan–Jun2025.
Final Jul–Dec2025 is unscored. No hyperparameter search or execution simulation.
Parameter counts are nominally equal; under independent one-key attention,
query/key projections cannot affect predictions. Joint attention activates them,
so effective capacity is not identical (see MODEL_LEARNED.md).

Every model is scored on the same **4,176 UTC hourly origins / 25,056 events**,
requiring both assets and all 3/24/168-hour endpoints. Each original model group
had 25,674 eligible events; 618 shorter-horizon tail events are excluded to keep
all asset/horizon weights identical. Missing endpoints and unmatured labels remain
excluded. Original prior zero/volatility/ridge forecasts are reused byte-for-byte;
their fit extends through Sep2024, whereas learned fit stops Jun2024 to leave
an early-stop fold. This training-window difference limits architecture comparisons
against prior ridge; the primary comparison is the matched learned variants.

Historical availability assumes completed close+60 seconds, not measured publication.
Data digest `40ac82549ca10016347472311f3376b979a7db92d86ff8adfeaa154b251689c6`.

## Primary weighting and dependent uncertainty

For each event, calculate mean pinball loss at .1/.5/.9, average its three seed
LOSSES, divide by the fixed horizon RMS from pre-Jul2024 matured training labels,
then equally average assets, horizons and common origins. Raw means uncalibrated
intervals; it does not mean unnormalized primary weighting. Fixed RMS values are
`[0.00899774373561699, 0.02588919928750893, 0.07167610847289844]`.

The overseer clarified this normalization before the first evaluation output was
inspected. Original-unit pooled differences remain descriptive sensitivity; the
analysis does not choose between weightings based on which looks favorable.

The non-circular moving-block bootstrap draws 336 consecutive UTC hours at a time,
1,000 draws with seed 2026, truncating the final sampled block to the calendar span.
Every draw carries both assets, all cumulative horizons, all model/seed losses
together. Calendar gaps retain their missing slots rather than compressing time.
The actual common span has no calendar gaps and nominally **12.43 two-week blocks**.
These are limited descriptive intervals; dependence can reduce information further.

| Seed | Joint minus independent normalized raw loss |
|---|---:|
| 19 | -0.000412356 |
| 31 | -0.000578340 |
| 7 | -0.000394032 |

Original-unit paired raw quantile-loss differences by asset/horizon follow.
These component intervals are descriptive and unadjusted for multiple
comparisons; they do not replace the primary promotion criterion.

| Asset | Horizon | Difference | 95% paired block interval |
|---|---:|---:|---|
| BTC-USD | 3h | 0.000000248 | [-0.000003166, 0.000004627] |
| BTC-USD | 24h | 0.000003514 | [-0.000012290, 0.000022473] |
| BTC-USD | 168h | 0.000033392 | [-0.000150865, 0.000239675] |
| ETH-USD | 3h | 0.000003135 | [0.000001111, 0.000005476] |
| ETH-USD | 24h | 0.000008734 | [-0.000002420, 0.000023966] |
| ETH-USD | 168h | -0.000292757 | [-0.000751786, 0.000314476] |

## Original-unit metrics by asset and horizon

Learned rows below average METRICS over three seeds; they are not forecasts from
an averaged ensemble. Raw and calibrated intervals are scored separately. MAE,
mean three-quantile loss, width and proper nominal-80% interval score use log-return
units; coverage is a fraction. Each row contains 4,176 common events. Prior ridge
targets a conditional mean, so its .5 pinball is a descriptive reference, not a
claim that its center estimates a conditional median.

| Asset | Horizon | Model/mode | MAE | Quantile loss | Interval score | Coverage | Width |
|---|---:|---|---:|---:|---:|---:|---:|
| BTC-USD | 3h | independent:raw | 0.00603592 | 0.00207937 | 0.03220142 | 0.74250 | 0.01529101 |
| BTC-USD | 3h | joint:raw | 0.00603977 | 0.00207961 | 0.03218957 | 0.75567 | 0.01583375 |
| BTC-USD | 3h | independent:calibrated | 0.00603592 | 0.00206993 | 0.03191829 | 0.81322 | 0.01840135 |
| BTC-USD | 3h | joint:calibrated | 0.00603977 | 0.00207336 | 0.03200196 | 0.81960 | 0.01875817 |
| BTC-USD | 3h | baseline:zero_return | 0.00605945 | 0.00302972 | 0.06059445 | 0.00000 | 0.00000000 |
| BTC-USD | 3h | baseline:trailing_volatility | 0.00605945 | 0.00208997 | 0.03240187 | 0.80172 | 0.02052921 |
| BTC-USD | 3h | baseline:ridge | 0.00608221 | 0.00212481 | 0.03333332 | 0.82807 | 0.01981056 |
| BTC-USD | 24h | independent:raw | 0.01773742 | 0.00593052 | 0.08922841 | 0.76732 | 0.05203219 |
| BTC-USD | 24h | joint:raw | 0.01777638 | 0.00593403 | 0.08913905 | 0.77227 | 0.05285721 |
| BTC-USD | 24h | independent:calibrated | 0.01773742 | 0.00594902 | 0.08978358 | 0.79430 | 0.05656039 |
| BTC-USD | 24h | joint:calibrated | 0.01777638 | 0.00596369 | 0.09002892 | 0.79590 | 0.05722273 |
| BTC-USD | 24h | baseline:zero_return | 0.01779513 | 0.00889756 | 0.17795130 | 0.00000 | 0.00000000 |
| BTC-USD | 24h | baseline:trailing_volatility | 0.01779513 | 0.00606012 | 0.09282790 | 0.77107 | 0.05806538 |
| BTC-USD | 24h | baseline:ridge | 0.01801283 | 0.00609859 | 0.09289369 | 0.81418 | 0.05982031 |
| BTC-USD | 168h | independent:raw | 0.04236522 | 0.01406527 | 0.21013193 | 0.87731 | 0.16868530 |
| BTC-USD | 168h | joint:raw | 0.04234390 | 0.01409866 | 0.21124032 | 0.87436 | 0.16833433 |
| BTC-USD | 168h | independent:calibrated | 0.04236522 | 0.01451198 | 0.22353339 | 0.76892 | 0.14834267 |
| BTC-USD | 168h | joint:calibrated | 0.04234390 | 0.01457312 | 0.22547414 | 0.77251 | 0.15134180 |
| BTC-USD | 168h | baseline:zero_return | 0.04089161 | 0.02044581 | 0.40891610 | 0.00000 | 0.00000000 |
| BTC-USD | 168h | baseline:trailing_volatility | 0.04089161 | 0.01419563 | 0.22141082 | 0.81011 | 0.15362655 |
| BTC-USD | 168h | baseline:ridge | 0.04344847 | 0.01470001 | 0.22375781 | 0.82783 | 0.16428274 |
| ETH-USD | 3h | independent:raw | 0.00984617 | 0.00344986 | 0.05426494 | 0.70011 | 0.02194892 |
| ETH-USD | 3h | joint:raw | 0.00984382 | 0.00345300 | 0.05437076 | 0.69572 | 0.02167501 |
| ETH-USD | 3h | independent:calibrated | 0.00984617 | 0.00339616 | 0.05265406 | 0.76501 | 0.02635389 |
| ETH-USD | 3h | joint:calibrated | 0.00984382 | 0.00339533 | 0.05264078 | 0.76293 | 0.02612868 |
| ETH-USD | 3h | baseline:zero_return | 0.00988373 | 0.00494187 | 0.09883732 | 0.00024 | 0.00000000 |
| ETH-USD | 3h | baseline:trailing_volatility | 0.00988373 | 0.00341687 | 0.05308738 | 0.80699 | 0.03287506 |
| ETH-USD | 3h | baseline:ridge | 0.00981738 | 0.00343138 | 0.05385444 | 0.74665 | 0.02497858 |
| ETH-USD | 24h | independent:raw | 0.03026890 | 0.01058816 | 0.16630043 | 0.68622 | 0.06911828 |
| ETH-USD | 24h | joint:raw | 0.03023279 | 0.01059690 | 0.16674300 | 0.68016 | 0.06797917 |
| ETH-USD | 24h | independent:calibrated | 0.03026890 | 0.01042588 | 0.16143182 | 0.75647 | 0.08292250 |
| ETH-USD | 24h | joint:calibrated | 0.03023279 | 0.01041507 | 0.16128823 | 0.75383 | 0.08223739 |
| ETH-USD | 24h | baseline:zero_return | 0.03022011 | 0.01511006 | 0.30220113 | 0.00024 | 0.00000000 |
| ETH-USD | 24h | baseline:trailing_volatility | 0.03022011 | 0.01053969 | 0.16509021 | 0.75886 | 0.09298470 |
| ETH-USD | 24h | baseline:ridge | 0.03017099 | 0.01039741 | 0.16106729 | 0.75814 | 0.08217005 |
| ETH-USD | 168h | independent:raw | 0.07700007 | 0.02763717 | 0.44411463 | 0.64496 | 0.17152981 |
| ETH-USD | 168h | joint:raw | 0.07649434 | 0.02734441 | 0.43786059 | 0.64647 | 0.16909430 |
| ETH-USD | 168h | independent:calibrated | 0.07700007 | 0.02736039 | 0.43581125 | 0.67289 | 0.19240532 |
| ETH-USD | 168h | joint:calibrated | 0.07649434 | 0.02719056 | 0.43324517 | 0.67409 | 0.19105634 |
| ETH-USD | 168h | baseline:zero_return | 0.07447627 | 0.03723813 | 0.74476266 | 0.00000 | 0.00000000 |
| ETH-USD | 168h | baseline:trailing_volatility | 0.07447627 | 0.02764770 | 0.45704965 | 0.73683 | 0.24601440 |
| ETH-USD | 168h | baseline:ridge | 0.07775344 | 0.02738021 | 0.43263899 | 0.68870 | 0.20217537 |

Full precision per-seed metrics include every .1/.5/.9 pinball separately; all
paired raw/calibrated comparisons to the three preserved baselines, event
exclusions, input hashes and bootstrap configuration are in
`runs/learned-evaluation-normalized/evaluation.json`. Predictions/checkpoints and
RNG/optimizer/preprocessing states remain in ignored `runs/learned-attention/`.

## Reproduce and review

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m crypto_predictor.learned_eval --runs runs/learned-attention --baselines runs/coinbase-pilot-final --output runs/learned-evaluation-reproduced
```

The output directory must not already contain `evaluation.json`; saved results
are exclusive-created. The evaluator rejects mismatched data, duplicate events,
nonfinite/unordered forecasts, unmatured or holdout rows, and differing training
RMS across fits. Implementation-author scoring/constant-bootstrap checks passed.
Independent QA reproduced saved metrics, alignment and bootstrap; the overseer
reran its verifier against the preserved coinbase-pilot-final baseline artifacts. No forecasting superiority, final-test
performance or profitability is established by these development results.
