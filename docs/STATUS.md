# Status
First milestone in progress. Shared contracts defined in crypto_predictor/contracts.py.
Assignments: data owns data.py; model owns model.py; systems owns scripts/, systems.py,
requirements.txt and docs/HARDWARE.md; QA owns tests/ and docs/QA.md.
Overseer owns interfaces, smoke integration, README and this status.
Concurrency: overseer plus three workers; QA starts when a slot is released.
Shared GPU lock: repository root / .gpu.lock, resolved through git common directory.
No GPU jobs planned; NVIDIA driver query currently fails. No performance claims.
