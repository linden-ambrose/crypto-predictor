# Approved full-data schedule: 11100 MiB memory backend

User confirms the cap is maximum total GPU memory used, not minimum free before loading. The stricter accounting used here is NVIDIA total minus actual free, including driver-reserved memory. Record reported memory.used separately; these fields are not additive. All existing background device usage counts. No process is preempted.

Schedule unchanged: seed7, microbatch1, effective256, all13116 eligiblefit origins/52updates, full development13/26/39/52 pointloss-only selection, atomicresumableCP every completedupdate,6300s training-development and8400s overall caps. Calibration Q4 andvalidation H1 remain separate; H2holdout untouched. Canonical5m targets and archivedprediction replay approved in QA_LTC_FULL_TARGETS.md.

Memory-only change: frozenofficialPhi4 NF4/double/BF16 remains GPU; encoder/head remainFP32GPU and gradients stillpropagate throughfrozenbackbone. Safely transfer each scaledmicrostep densegradient toCPU FP32 accumulation and release GPUgrad; fixedsameorder/actualvalid-cell denominator. NativePyTorchAdam FP32 CPUshadow weights/moments use identicallr.001/coupleddecay.0001/betas/eps/foreachFalse; after each update copycustomweights backinto sameGPUparameters. This is optimizer/gradient placement change, not Phi4offload, lowerprecision, a smallerencoder, newobjective, or subset. Preserve oldGPUbackend selectable and oldartifacts.

Measured originalencoder weights andgrad each383.87MiB, Adam moments767.74MiB; transferring optimizerstate offGPU removes thatpersistent allocation. Accumulation transfer volume is approximately5TB across13116 origins; latency/CPUAdam cost is not yetmeasured. No guaranteed throughput claim; original4.67ex/s estimate is referenceonly, capsunchanged andtimeout may stopincomplete. Log transfer/optimizer/phase timings andhostmemory. No automaticextension.

Newpreload minfree11100MiB is separatefrommaximum deviceconsumption11100MiB. Retain512MiBfree floor. Beforemodel loading apply supported per-processPyTorch allocatorlimit fromobserved nonallocator/reservedoverhead plus128MiB margin; onlytightenafterload. Wholedevice100ms sampling andcooperativechecks enforce stop onobservedcap/telemetryfailure, with committedcheckpoint preservation. This cannot impose a system-wide allocation limit onunrelatedgraphics/processes orprove continuousdevice peaks; report bothsampledpeak andPyTorchallocated/reserved peaks. NoGPUreadinessclaimbeforeactualtrainingupdate. Release unusedallocator blocks atphase/updateboundaries, not everymicrostep.

Current official PyTorch2.7.1 implementation documents the allocatorfraction limit and thatunusedcache release exposes unusedblocks tootherapplications:
https://github.com/pytorch/pytorch/blob/v2.7.1/torch/cuda/memory.py
Installed2.7.1+cu128 has theAPI; inspection initialized no CUDA. No dependency/environment/driver/permission change.

Independent finalscope QA required: nativeAdamtrajectory/actualpartialmaskedaccum/resumeCPUmasters andmoments; encoder/mean/variance/frozen paths; checkpoint/sampler/RNG/devselection; cap accounting/allocatorbudget/allphase telemetry/missingness failure/deadline/OOM. Reuse approved model/loss/data/oracle evidence. User's exact fullrunner scopedstandardreview exception is recordedtruthfully, globalfloors unchanged.

Working config/interfaces under runs/ltc-highres/memory11100/. Fixed host entrypoint supplied after QA: .venv-backbone/bin/python runs/ltc-highres/memory11100/approved_training_once.py. Systems alone launches through canonicalsharedGPUlock/supportedhostapproval/liveGLiDE admission. No secondfullfit or automaticretry. Final forecastingresults remainunmeasured.
