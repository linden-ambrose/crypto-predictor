# Proposal only: finish the interrupted constant-AdamW pass

NOT authorized or launched by this document. The original training/development
budget is exhausted. Ordinary resume retains expired absolute deadlines and must
not silently reset them. The unused1941s overall accounting remainder does not
revive the expired run window. Historical failed evidence/checkpoints remain intact.

Observed result:27/52 completed optimizer updates,6912/13116 committed origins;
best evaluated DEVcheckpoint26; devpoint0.52411318198 vsinitial0.99275597833.
Full-pass selection incomplete; no calibration/validation prediction scores yet.
The saved latest.pt at update27 is the continuation origin, NOT best.pt26. Optimizer,
RNG and fixed sampler offset6912 must be restored exactly, partialupdate28 discarded.
Best.pt26 must remain available so weaker subsequent development checkpoints do not
force replacement. Existing development history0/13/26 remains; no repeatDEV0/13/26.

Preserve same seed7, per-update constantsencoder/mean3e-4 variance1e-4 AdamW,
FP32 CPU shadow optimizer states, all13116 intended origins, effective256/micro1,
canonicaldata/targets/scales/splits, frozenofficialPhi4, cap11100 and all guards.
Remaining updates28–52 process6204 origins; scheduledfullDEV at39 and52 only.
Finalupdate52 has60 origins/178validcells. Same strictpointminimum earliesttie.
After complete-pass selection, calibration-only fitting and H1 matchedcanonical
comparisons; H2 unscored. No extra epochs/seeds/ratechanges/adaptation/tuning.

Measured/extrapolated plan:
- Training4526.6s (~75m27s), extrapolated from last10 realupdates1.37056origins/s.
- Two full DEV evaluations216.1s (~3m36s), extrapolated from observed mean108.0s.
- Regular latest checkpoint I/O~106.8s (~1m47s), extrapolated incompletecounter;
  best/dev checkpoint writes need additional contingency.
- Loading/pre-model-ready152.9s (~2m33s), derived from current run deadlines;
  separate load/fingerprint subphase times were lost at hard exit.
- Calibration/validation inference and final evidence were not measured this run.
  Allocate remaining overall margin; do not imply this guarantees completion.

Requested NEW maximum window for consideration: **95min train/development,
120min overall**, no automatic extension/retry. This includes about14min margin
above training+DEV+regularCP estimate, plus separate overall loading/evaluation/
evidence/cleanup allowance. Caps remain below existing runner maxima105/140min.
This is explicitly NEW authorized runtime, not remaining original time.

Before any launch, implement and independently review the smallest explicit
execution-window transition: immutable parent-checkpoint hashes and original
source/config/budget history, same model/data/scaler/optimizer/sampler/RNG contract,
new approved window documented separately, no arbitrary source/rate override.
Use a new run directory, preserving all original artifacts and copying/linking
immutable latest27 and best26 as explicit parent snapshots; atomic future writes
must never modify original checkpoint inodes. Reuse existing loss/data/telemetry/
repair and code evidence for unchanged scope. CPU-focused transition/resume tests,
then canonical shared GPU lock and supported host approval. No further RAM gate:
user explicitly accepted unresolved historical system-risk, which stays disclosed.

Required user decision: explicitly approve or revise the new continuation budget
and bounded reviewed execution-window transition. No ordinary launcher command can
safely renew the old checkpoint's deadlines by itself. The current manual script
starts fresh and therefore is not the continuation mechanism.
