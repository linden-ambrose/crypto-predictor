# Bounded telemetry correction and remaining run budget

Attempt1 preserved: GPUtask ltc-highres-memory11100-training exited125 after277.174526 seconds duringfirstaccumulation, durableupdates0/noCP/predictions. Noobservedcapexceedance orOOM established. Peakusage, actualsampleage, exactmicrosteps andCPUtransfer timing were notsaved byhardexit andremainunknown. The underlyingactual driver/query/scheduling delay isunproven.

A demonstrable independent contract conflict exists: oldsampler timestamps before a subprocessquery allowed2seconds, but guardrejectsageover1second. Corrected runner-local telemetry retainsfixedNVIDIAreadonlyquery/timeout2s/pacing.1s, records requestandreceipt/duration, uses receipt-age3s (2+.1+.9) withacquisitionuncertainty explicit. Finalpost-GPU telemetry requires QUERY_START aftercompletion, boundedwait5s (twoqueries+.1+.9), notjustreceipt time. Allremainwithinhardrun deadlines. The device consumption limit11100MiB total-minus-ACTUALfree includingreserved isunchanged; stale/missing/errors/invalid/overcap failclosed. This doesnotprovecontinuousdeviceusage orchangeglobalpermissions.

Failure receipts mustpersist lastboundedrows/requestinflight/timing/progress/cachedallocator budget withoutCUDAcallsfrom failedmonitor. Progressisdiagnostic only, not aresumablepartialupdate. OldnativeCPUAdam/math/source/data/target approvals reusedunchanged; independentnarrowfinalreview required. No dependency/driver/permission/routingpolicy changes.

Any deliberate new-evidence retry retains GPUtaskfailedattempt1/max2 andfailed artifacts. No blindretry orbudgetreset. Conservativelydebitceil277.174526=278seconds fromBOTHoriginalcaps: training/development6022s (100m22s), overall8122s (135m22s); hosttimeout8112s +8cleanup+2receipt. Cumulativeactiveexecution<=8400s andtrain/dev<=6300s evenchargingallfirstattempttime againstboth. Development/QA timeoutsideGPUjobs isnotcounted asactiveexperimentalexecution. CLIoverrides onlyreducecaps, neverincrease.

Same seed7/micro1/effective256/all13116fit/onepass52updates/dev13,26,39,52/CPeachupdate; noepochs/seeds/tuning/subset change. FrozenofficialPhi4/FP32encoder/meanvariance/nativeCPUAdam identical. Canonical5mtruth/archivedforecast comparisons andH2untouched. Newrun directory training-retry preservesfirstfailedrun. Scoreonlycompletepass/development-selected CP ifremainingtimepermitscal+val. Noanotherretry aftersecondfailure.

Reproduction (onlyafterfinalreview/sourceguard/freshadmission, systemsrole):
.venv-backbone/bin/python runs/ltc-highres/memory11100/approved_training_retry_once.py

Budgetevidence runs/ltc-highres/memory11100/retry/{attempt1-execution.json,budget.json}. ActualGPUfit withincap remainsunverified; successfulCPUfixtures alone arenotGPUreadiness.
