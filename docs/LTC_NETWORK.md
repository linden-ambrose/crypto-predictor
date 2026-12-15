# LTC network diagnostic

On 2026-10-12 at 21:21:03 UTC, one bounded DNS diagnostic ran in the
restricted execution environment. The command used `timeout 10s python3`
and one concurrent `socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)`
call per hostname, with a shared 8.5-second internal deadline.

Both `api.exchange.coinbase.com` and the control `example.com` returned
`socket.gaierror`: `[Errno -2] Name or service not known`.
The diagnostic completed in approximately 0.004 seconds, exit code 0;
that exit code records diagnostic completion, not successful DNS resolution.

Host-side DNS evidence is **unknown**. Host execution is unavailable under
the current approval policy, so these observations do not establish whether
the failure is host-wide or specific to the restricted environment.
No elevated execution, HTTP fetch, DNS retries, network configuration changes,
tests, training, or ingestion retries were attempted.

The main checkout's `data/coinbase-ltc` directory exists, but inspection found
no file with `manifest` in its name. This does not establish a usable LTC cache.
The LTC experiment instructions are in `docs/experiments/LTC_ONLY.md`.

Public machine-readable evidence is in `runs/ltc-network/dns.json` in the main
checkout. The approved routing record is `runs/ltc-network/route.json`.
An initial launcher failed with `timeout: failed to run command ‘python’: No
such file or directory`; it performed no DNS calls. The actual diagnostic used
`python3` and called each resolver endpoint once.

Data retrieval remains blocked in the observed environment. The next
discriminating evidence would be a separately authorized host-side comparison;
no such comparison was available or performed here.
