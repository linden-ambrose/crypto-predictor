# Stop failure: correction and scope

The user requested stop at 2026-10-13 22:43:29.433 UTC. The job started at
22:42:50.230541 and completed at23:22:06.192178. No successful host termination
was established. Training continued after the stop request.

The **overseer**, not the systems worker, ran the sandbox process listing that
could not see the host job. The results report's attribution of that listing to
the worker is incorrect. This note corrects that attribution without rewriting
the preserved report or its reviewed hashes. The systems worker's account-limit
failure prevented its stop handoff; the overseer failed to perform the supported
host stop independently. The responsibility for that failed intervention belongs
to the overseer.

The user subsequently said continue. Current work is review of already saved
artifacts only: no new GPU job, extra epoch, seed, retry or budget reset.
An approved read-only host process check found no Python job still running.

Technical artifact correctness and compliance with execution instructions are
separate. Passing numerical/artifact checks does not establish compliance with
the stop request or retroactively authorize the work after it. The execution
control failure remains unresolved; no operational-success claim follows.

Evidence: `runs/phi4-bounded/stop-incident.json`, `training-execution.json` and
the bounded genuine parent-session timestamp records identified in the incident.
