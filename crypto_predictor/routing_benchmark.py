"""Strict stdlib telemetry and accounting for offline task-router benchmarks.

Costs are evidence-backed amounts in one declared currency. Missing values stay
unknown; this module never supplies prices or converts subscription allocation
into API-equivalent spend.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import date
import json
import math
import time
from typing import Callable, Iterable

METRICS = ('overseer_turns','subagent_turns','input_tokens','output_tokens',
           'cached_input_tokens','tool_output_bytes','provider_retries','failure_count','qa_corrections')
STAGES = ("coordination", "routing", "execution", "retry", "qa")
_EVENT_FIELDS = {"task_id", "attempt_id", "stage", "status", "duration_seconds",
                 "cost_amount", "cost_currency", "cost_source", "cost_source_date",
                 "model_identity", "model_identity_evidence", "reasoning_effort",
                 "reasoning_effort_evidence", "provider_call", "verified_success", "quality_failure"}


class TelemetryError(ValueError):
    pass


def _finite_nonnegative(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise TelemetryError(f"{label} must be a finite nonnegative number")
    return float(value)


def validate_event(event):
    """Validate and normalize one measured stage/attempt event.

    All keys are required so absent evidence cannot be confused with omitted
    instrumentation. Unknown values are represented with JSON null.
    """
    if not isinstance(event, dict) or not _EVENT_FIELDS.issubset(event) or set(event)-_EVENT_FIELDS-set(METRICS):
        raise TelemetryError("event has missing or unknown fields")
    for key in ("task_id", "attempt_id", "stage", "status"):
        if not isinstance(event[key], str) or not event[key].strip():
            raise TelemetryError(f"{key} must be nonempty text")
    if event["stage"] not in STAGES:
        raise TelemetryError("unknown stage")
    duration = None if event["duration_seconds"] is None else _finite_nonnegative(event["duration_seconds"], "duration")
    amount = None if event["cost_amount"] is None else _finite_nonnegative(event["cost_amount"], "cost")
    currency = event["cost_currency"]
    source = event["cost_source"]
    source_date = event["cost_source_date"]
    if amount is None:
        if any(v is not None for v in (currency, source, source_date)):
            raise TelemetryError("unknown cost must have null currency, source and date")
    else:
        if not all(isinstance(v, str) and v.strip() for v in (currency, source, source_date)):
            raise TelemetryError("known cost requires currency, source and source date")
        try:
            date.fromisoformat(source_date)
        except ValueError as exc:
            raise TelemetryError("cost source date must be YYYY-MM-DD") from exc
    for name in ("model_identity", "model_identity_evidence", "reasoning_effort", "reasoning_effort_evidence"):
        v = event[name]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            raise TelemetryError(f"{name} must be nonempty text or null")
    if event["model_identity"] is not None and event["model_identity_evidence"] is None:
        raise TelemetryError("model identity requires recorded runtime evidence")
    if event["reasoning_effort"] is not None and event["reasoning_effort_evidence"] is None:
        raise TelemetryError("reasoning effort requires invocation/runtime evidence")
    for key in ("verified_success", "quality_failure"):
        if type(event[key]) is not bool:
            raise TelemetryError(f"{key} must be boolean")
    if event["verified_success"] and event["quality_failure"]:
        raise TelemetryError("a verified success cannot also be a quality failure")
    if event["stage"] == "qa":
        if event["verified_success"] != (event["status"] == "passed"):
            raise TelemetryError("QA success must match passed status")
        if event["quality_failure"] != (event["status"] == "failed"):
            raise TelemetryError("QA quality failure must match failed status")
    elif event["verified_success"] or event["quality_failure"]:
        raise TelemetryError("only QA events may establish success or quality failure")
    if type(event["provider_call"]) is not bool or (event["provider_call"] and event["stage"] != "routing"):
        raise TelemetryError("provider calls must be individually recorded routing events")
    metrics={name:event.get(name) for name in METRICS}
    for name,value in metrics.items():
        if value is not None and (type(value) is not int or value<0):raise TelemetryError('Invalid telemetry counter')
    if metrics['input_tokens'] is not None and metrics['cached_input_tokens'] is not None and metrics['cached_input_tokens']>metrics['input_tokens']:
        raise TelemetryError('Cached input exceeds total input')
    return dict(event, duration_seconds=duration, cost_amount=amount, **metrics)


def summarize(events: Iterable[dict]):
    """Account every attempt and stage; only independent QA earns success."""
    rows = [validate_event(e) for e in events]
    if not rows:
        raise TelemetryError("at least one event is required")
    # One task may have many events, but a stage/attempt pair is unique.
    keys = [(e["task_id"], e["attempt_id"], e["stage"]) for e in rows]
    if len(keys) != len(set(keys)):
        raise TelemetryError("duplicate task/attempt/stage event")
    tasks = {e["task_id"] for e in rows}
    latest_qa = {}
    for event in rows:
        if event["stage"] == "qa":
            latest_qa[event["task_id"]] = event
    verified = {task for task, event in latest_qa.items() if event["verified_success"]}
    quality_failed = {task for task, event in latest_qa.items() if event["quality_failure"]}
    currencies = {e["cost_currency"] for e in rows if e["cost_amount"] is not None}
    if len(currencies) > 1:
        raise TelemetryError("cannot sum mixed cost currencies")
    known_amounts=[e["cost_amount"] for e in rows if e["cost_amount"] is not None]
    known_cost = sum(known_amounts) if known_amounts else None
    unknown_cost_events = sum(e["cost_amount"] is None for e in rows)
    known_duration = sum(e["duration_seconds"] for e in rows if e["duration_seconds"] is not None)
    unknown_duration_events = sum(e["duration_seconds"] is None for e in rows)
    return {
        "attempted_tasks": len(tasks), "verified_successes": len(verified),
        "quality_failures": len(quality_failed),
        "completion_rate": len(verified) / len(tasks),
        "quality_failure_rate": len(quality_failed) / len(tasks),
        "stage_event_count": len(rows), "known_cost_sum": known_cost,
        "provider_call_count": sum(e["provider_call"] for e in rows),
        "unknown_cost_event_count": unknown_cost_events,
        "full_cost_known": unknown_cost_events == 0,
        "cost_currency": next(iter(currencies), None),
        "cost_per_verified_task_known_component": (known_cost / len(verified) if verified and known_cost is not None else None),
        "cost_per_verified_task_is_full": unknown_cost_events == 0 and bool(verified),
        "known_duration_seconds_sum": known_duration,
        "unknown_duration_event_count": unknown_duration_events,
        "duration_is_full": unknown_duration_events == 0,
    }


def run_arm(task_cases, run_case: Callable, independent_qa: Callable, *, arm, revision, cache_condition, author_id):
    """Run an offline arm, preserving attempts and separately recording QA.

    run_case(case, attempt_number) returns event dictionaries and an output.
    independent_qa(case, output) returns (passed, evidence, reviewer_id).
    A case can request retries through ``max_attempts`` (default 1). Timing is
    measured locally with perf_counter; caller events remain responsible for
    stage-specific invocation and spend evidence.
    """
    if not isinstance(author_id, str) or not author_id.strip():
        raise TelemetryError("implementation author identity is required")
    result = []
    for case in task_cases:
        original_case=deepcopy(case)
        if not isinstance(case, dict) or not isinstance(case.get("task_id"), str):
            raise TelemetryError("each benchmark case needs task_id")
        attempt_cap = case.get("max_attempts", 1)
        if type(attempt_cap) is not int or not 1 <= attempt_cap <= 20:
            raise TelemetryError("max_attempts must be 1..20")
        all_events, output, attempt_wall = [], None, []
        for attempt in range(1, attempt_cap + 1):
            started = time.perf_counter()
            try:
                emitted, output = run_case(case, attempt)
                status = "completed"
                all_events.extend(emitted)
            except Exception:
                # Preserve the failed attempt even when the adapter cannot
                # return its partial stage log. Any such missing costs remain
                # unknown in the ledger.
                output, status = None, "failed"
            elapsed = time.perf_counter() - started
            if case!=original_case:raise TelemetryError('Adapter altered prespecified task metadata')
            attempt_wall.append(elapsed)
            all_events.append(_event(case["task_id"], f"harness-attempt-{attempt}", "execution", status,
                                     None, None, None, None, None, None, None, None, None, False, False, False))
            if isinstance(output, dict) and output.get("accepted", False):
                break
        passed, qa_evidence, reviewer_id = independent_qa(case, output)
        if type(passed) is not bool or not isinstance(qa_evidence, str) or not qa_evidence.strip():
            raise TelemetryError("independent QA must return a verdict and evidence")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip() or reviewer_id == author_id:
            raise TelemetryError("QA reviewer must be identified and independent of the author")
        all_events.append(_event(case["task_id"], "independent-qa", "qa", "passed" if passed else "failed",
                                 None, None, None, None, None, None, None, None, None, False, bool(passed), not passed))
        result.append({"task_id": case["task_id"], "arm": arm, "start_revision": revision,
                       "cache_condition": cache_condition, "acceptance": deepcopy(case["acceptance"]),
                       "author_id": author_id, "qa_reviewer_id": reviewer_id,
                       "qa_evidence": qa_evidence, "task_description": {k:original_case.get(k) for k in ("objective","task_type","risk")},
                       "runner_wall_seconds_by_attempt": attempt_wall,
                       "runner_wall_seconds_sum": sum(attempt_wall), "events": all_events})
    return result


def _event(task, attempt, stage, status, duration, amount, currency, source, source_date,
           model, model_evidence, effort, effort_evidence, provider_call, success, quality_failure):
    return {"task_id": task, "attempt_id": attempt, "stage": stage, "status": status,
            "duration_seconds": duration, "cost_amount": amount, "cost_currency": currency,
            "cost_source": source, "cost_source_date": source_date, "model_identity": model,
            "model_identity_evidence": model_evidence, "reasoning_effort": effort,
            "reasoning_effort_evidence": effort_evidence, "provider_call": provider_call,
            "verified_success": success,
            "quality_failure": quality_failure}


def compare_arms(before, after):
    """Require paired identical cases, revision, acceptance and QA evidence."""
    def index(rows):
        out = {}
        for row in rows:
            tid = row["task_id"]
            if tid in out:
                raise TelemetryError("duplicate task in arm")
            out[tid] = row
        return out
    b, a = index(before), index(after)
    if not b or b.keys() != a.keys():
        raise TelemetryError("arms must contain the same nonempty task set")
    for task in b:
        if b[task]["start_revision"] != a[task]["start_revision"] or b[task]["acceptance"] != a[task]["acceptance"]:
            raise TelemetryError("paired arms must share starting revision and acceptance")
        if b[task].get("task_description") != a[task].get("task_description"):
            raise TelemetryError("paired task descriptions differ")
        if b[task]["cache_condition"] != a[task]["cache_condition"]:
            raise TelemetryError("paired arms must share cache conditions")
        if (not b[task]["qa_evidence"] or not a[task]["qa_evidence"] or
                b[task]["author_id"] == b[task]["qa_reviewer_id"] or
                a[task]["author_id"] == a[task]["qa_reviewer_id"]):
            raise TelemetryError("independent QA evidence is required for both arms")
        for row in (b[task], a[task]):
            if any(e.get("task_id") != task for e in row["events"]):
                raise TelemetryError("event task_id must match its paired task record")
            qa_rows = [validate_event(e) for e in row["events"] if e.get("stage") == "qa"]
            if not qa_rows or qa_rows[-1]["verified_success"] != (row["qa_evidence"] is not None and
                                                                    qa_rows[-1]["status"] == "passed"):
                raise TelemetryError("arm requires a final QA event consistent with its evidence")
    be = [e for r in before for e in r["events"]]
    ae = [e for r in after for e in r["events"]]
    identities_before = {e["model_identity"] for e in be if e["model_identity"] is not None}
    identities_after = {e["model_identity"] for e in ae if e["model_identity"] is not None}
    identity_match = (identities_before == identities_after) if identities_before and identities_after else None
    return {"before": summarize(be), "after": summarize(ae),
            "paired_task_count": len(b), "same_start_revision": True,
            "same_acceptance": True, "same_cache_condition": True,
            "recorded_model_identity_sets_match": identity_match,
            "interpretation": "offline routing/integration behavior only; no GLiDE or model-effectiveness claim"}


def run_paired_benchmark(task_cases, *, before_runner, after_runner, before_qa,
                         after_qa, start_revision, cache_condition,
                         before_author, after_author):
    """Execute a matched local fixture sample and return its paired accounting.

    Runners and QA callbacks are injected so deployments can bind isolated
    fresh-context/worktree adapters. This helper runs CPU-only Python fixtures;
    it never launches agents, contacts a provider, or infers external spend.
    Each task case is copied before each arm to avoid one arm mutating the
    other's input. Adapters must record their actual invocation evidence.
    """
    if not isinstance(start_revision, str) or not start_revision.strip():
        raise TelemetryError("recorded common starting revision is required")
    if not isinstance(cache_condition, str) or not cache_condition.strip():
        raise TelemetryError("common cache condition is required")
    cases = deepcopy(list(task_cases))
    if not cases:
        raise TelemetryError("at least one paired task is required")
    before = run_arm(deepcopy(cases), before_runner, before_qa,
                     arm="before", revision=start_revision,
                     cache_condition=cache_condition, author_id=before_author)
    after = run_arm(deepcopy(cases), after_runner, after_qa,
                    arm="after", revision=start_revision,
                    cache_condition=cache_condition, author_id=after_author)
    comparison = compare_arms(before, after)
    return {"start_revision": start_revision, "task_order": [c["task_id"] for c in cases],
            "cache_condition": cache_condition, "before_records": before,
            "after_records": after, "comparison": comparison}


def write_json(path, value):
    """Convenience serializer for a caller-owned benchmark artifact path."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
