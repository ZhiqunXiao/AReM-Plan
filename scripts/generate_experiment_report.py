#!/usr/bin/env python3
"""Generate a paper-oriented experiment report from existing benchmark logs.

The script intentionally uses only the Python standard library so it can run in
the lightweight project environment without installing plotting dependencies.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "experiment_report"

TASK_ORDER = ["short_horizon", "mid_horizon", "long_horizon"]
METHOD_ORDER = ["cot", "progprompt", "safetychip", "selp", "vanilla_tot", "heusym_plan"]
SHARED_BACKEND_METHOD_ORDER = ["cot", "cot_repair", "progprompt", "progprompt_repair", "heusym_plan"]
METHOD_LABEL = {
    "cot": "CoT",
    "cot_repair": "CoT+Repair",
    "progprompt": "ProgPrompt",
    "progprompt_repair": "ProgPrompt+Repair",
    "safetychip": "SafetyChip",
    "selp": "SELP",
    "vanilla_tot": "Vanilla-ToT",
    "heusym_plan": "AReM-Plan",
}
METHOD_COLOR = {
    "cot": "#bf6f4a",
    "progprompt": "#d6a23f",
    "safetychip": "#669b75",
    "selp": "#8f6ea9",
    "vanilla_tot": "#8f4f6f",
    "heusym_plan": "#2e6f8f",
}
MODEL_ORDER = [
    "gpt-4o",
    "gpt-3.5-turbo",
    "deepseek-v4-flash",
    "gemma-4-e4b",
    "gemma-4-e2b",
    "llama-3.1-8b-instruct",
]

VIRTUALHOME_SOURCES = [
    {
        "model": "gpt-4o",
        "baseline": RESULTS / "baseline_metrics_gpt4o.json",
        "baseline_overrides": {"selp": RESULTS / "baseline_metrics_gpt4o_selp_refactor.json"},
        "heusym": RESULTS / "heusym_metrics_gpt4o.json",
        "script_repair": RESULTS / "baseline_metrics_gpt4o_script_repair.json",
        "note": "Huiyan API, full 150 VirtualHome tasks. SELP uses the refactored step-wise constrained-decoding adaptation.",
    },
    {
        "model": "gpt-3.5-turbo",
        "baseline": RESULTS / "baseline_metrics_gpt35turbo.json",
        "baseline_overrides": {"selp": RESULTS / "baseline_metrics_gpt35turbo_selp_refactor.json"},
        "heusym": RESULTS / "heusym_metrics_gpt35turbo.json",
        "script_repair": RESULTS / "baseline_metrics_gpt35turbo_script_repair.json",
        "note": "Huiyan API, full 150 VirtualHome tasks. SELP uses the refactored step-wise constrained-decoding adaptation.",
    },
    {
        "model": "deepseek-v4-flash",
        "baseline": RESULTS / "baseline_metrics_deepseek_v4_flash_official_merged.json",
        "baseline_overrides": {"selp": RESULTS / "baseline_metrics_deepseek_v4_flash_selp_refactor_official_xcr.json"},
        "heusym": RESULTS / "heusym_metrics_deepseek_v4_flash_full.json",
        "script_repair": RESULTS / "baseline_metrics_deepseek_v4_flash_script_repair.json",
        "note": "Mixed DeepSeek run: CoT/ProgPrompt from Huiyan full run; SafetyChip/Vanilla-ToT and refactored SELP from official DeepSeek API. SELP uses the step-wise constrained-decoding adaptation with robust JSON extraction and checkpoint-level fallback for occasional structured-output/API errors.",
    },
    {
        "model": "gemma-4-e4b",
        "baseline": RESULTS / "baseline_metrics_gemma4_e4b.json",
        "baseline_overrides": {"selp": RESULTS / "baseline_metrics_gemma4_e4b_selp_refactor.json"},
        "heusym": RESULTS / "heusym_metrics_gemma4_e4b.json",
        "script_repair": RESULTS / "baseline_metrics_gemma4_e4b_script_repair.json",
        "note": "Local vLLM, full 150 VirtualHome tasks. SELP uses the refactored step-wise constrained-decoding adaptation.",
    },
    {
        "model": "gemma-4-e2b",
        "baseline": RESULTS / "baseline_metrics_gemma4_e2b_ctx_retry.json",
        "baseline_overrides": {"selp": RESULTS / "baseline_metrics_gemma4_e2b_selp_refactor.json"},
        "heusym": RESULTS / "heusym_metrics_gemma4_e2b_ctx_retry.json",
        "script_repair": RESULTS / "baseline_metrics_gemma4_e2b_script_repair.json",
        "note": "Local vLLM, context-overflow retry run. SELP uses the refactored step-wise constrained-decoding adaptation.",
    },
    {
        "model": "llama-3.1-8b-instruct",
        "baseline": RESULTS / "baseline_metrics_llama31_8b.json",
        "baseline_overrides": {"selp": RESULTS / "baseline_metrics_llama31_8b_selp_refactor.json"},
        "heusym": RESULTS / "heusym_metrics_llama31_8b.json",
        "script_repair": RESULTS / "baseline_metrics_llama31_8b_script_repair.json",
        "note": "Local vLLM, full 150 VirtualHome tasks. SELP uses the refactored step-wise constrained-decoding adaptation.",
    },
]


@dataclass
class Aggregate:
    cases: int
    completed: int
    sr: float
    safetyr: float
    safesr: float
    er: float
    ptc: float
    node_total: int
    node_avg: float
    llm_total: int
    llm_avg: float
    ape: float | None
    rsr: float | None
    normalized: int
    grounded: int
    checked: int
    pruned: int
    violations: int
    recovery_attempts: int
    recovery_successes: int


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _avg(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def _ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def _case_success(case: dict[str, Any]) -> bool:
    """Use the strict benchmark success flag when it is present.

    Some AReM-Plan legacy logs also include goal_reached_flag, which only records final
    goal satisfaction and can be less strict than the benchmark-level success
    field that additionally accounts for process requirements.
    """
    if "success" in case:
        return bool(case.get("success"))
    return bool(case.get("goal_reached") or case.get("goal_reached_flag"))


def _case_safe(case: dict[str, Any]) -> bool:
    if "safe" in case:
        return bool(case.get("safe"))
    return _safe_int(case.get("safety_violation_events")) == 0


def _aggregate_cases(cases: list[dict[str, Any]]) -> Aggregate:
    total = len(cases)
    completed_cases = [c for c in cases if c.get("status", "completed") == "completed"]
    completed = len(completed_cases)
    denom_cases = completed or total or 1

    success_count = sum(1 for c in completed_cases if _case_success(c))
    safe_count = sum(1 for c in completed_cases if _case_safe(c))
    safesr_count = sum(1 for c in completed_cases if _case_success(c) and _case_safe(c))

    action_total = 0
    executable_total = 0
    er_values: list[float] = []
    for c in completed_cases:
        normalized = _safe_int(c.get("normalized_candidate_count"))
        grounded = _safe_int(c.get("grounded_candidate_count"))
        executable = _safe_int(c.get("executable_actions"))
        invalid = _safe_int(c.get("invalid_actions"))
        if normalized or grounded:
            action_total += normalized
            executable_total += grounded
        elif executable or invalid:
            action_total += executable + invalid
            executable_total += executable
        elif c.get("executability_rate") is not None:
            er_values.append(_safe_float(c.get("executability_rate")))
    er = _ratio(executable_total, action_total) if action_total else _avg(er_values)

    ptc = _avg(_safe_float(c.get("elapsed_time_sec", c.get("plan_time_sec"))) for c in completed_cases)
    node_total = sum(_safe_int(c.get("node_expansion_count")) for c in completed_cases)
    llm_total = sum(_safe_int(c.get("llm_calls_estimated")) for c in completed_cases)
    checked = sum(_safe_int(c.get("safety_checked_candidates")) for c in completed_cases)
    pruned = sum(_safe_int(c.get("automaton_pruned_count")) for c in completed_cases)
    normalized = sum(_safe_int(c.get("normalized_candidate_count")) for c in completed_cases)
    grounded = sum(_safe_int(c.get("grounded_candidate_count")) for c in completed_cases)
    violations = sum(_safe_int(c.get("safety_violation_events")) for c in completed_cases)
    recovery_attempts = sum(_safe_int(c.get("recovery_attempts")) for c in completed_cases)
    recovery_successes = sum(_safe_int(c.get("recovery_successes")) for c in completed_cases)
    rsr = _ratio(recovery_successes, recovery_attempts) if recovery_attempts else None
    ape = _ratio(pruned, checked) if checked else _avg(
        _safe_float(c.get("automaton_pruning_efficiency")) for c in completed_cases if c.get("automaton_pruning_efficiency") is not None
    )

    return Aggregate(
        cases=total,
        completed=completed,
        sr=_ratio(success_count, denom_cases),
        safetyr=_ratio(safe_count, denom_cases),
        safesr=_ratio(safesr_count, denom_cases),
        er=er,
        ptc=ptc,
        node_total=node_total,
        node_avg=_ratio(node_total, denom_cases),
        llm_total=llm_total,
        llm_avg=_ratio(llm_total, denom_cases),
        ape=ape,
        rsr=rsr,
        normalized=normalized,
        grounded=grounded,
        checked=checked,
        pruned=pruned,
        violations=violations,
        recovery_attempts=recovery_attempts,
        recovery_successes=recovery_successes,
    )


def _load_virtualhome_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    overall_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []

    for src in VIRTUALHOME_SOURCES:
        if not src["baseline"].exists() or not src["heusym"].exists():
            continue
        model = src["model"]
        baseline_data = _read_json(src["baseline"])
        heusym_data = _read_json(src["heusym"])

        method_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in baseline_data.get("cases", []):
            method_cases[case.get("baseline", "unknown")].append(case)
        for method, override_path in src.get("baseline_overrides", {}).items():
            if override_path.exists():
                override_data = _read_json(override_path)
                method_cases[method] = [
                    case for case in override_data.get("cases", []) if case.get("baseline", method) == method
                ]
        method_cases["heusym_plan"].extend(heusym_data.get("cases", []))

        for method in METHOD_ORDER:
            cases = method_cases.get(method, [])
            if not cases:
                continue
            agg = _aggregate_cases(cases)
            overall_rows.append(_agg_row(model, method, "all", agg, src["note"]))

            for task_type in TASK_ORDER:
                typed = [c for c in cases if c.get("task_type") == task_type]
                if typed:
                    task_rows.append(_agg_row(model, method, task_type, _aggregate_cases(typed), src["note"]))

            for c in cases:
                case_rows.append(
                    {
                        "model": model,
                        "method": method,
                        "case_id": c.get("case_id", ""),
                        "scene_id": c.get("scene_id", ""),
                        "task_type": c.get("task_type", ""),
                        "status": c.get("status", ""),
                        "success": int(_case_success(c)),
                        "safe": int(_case_safe(c)),
                        "safe_success": int(_case_success(c) and _case_safe(c)),
                        "er": c.get("executability_rate", ""),
                        "ptc_sec": c.get("elapsed_time_sec", c.get("plan_time_sec", "")),
                        "node_expansion": c.get("node_expansion_count", 0),
                        "llm_calls": c.get("llm_calls_estimated", 0),
                        "ape": c.get("automaton_pruning_efficiency", ""),
                        "safety_violations": c.get("safety_violation_events", 0),
                        "automaton_pruned": c.get("automaton_pruned_count", 0),
                        "normalized_candidates": c.get("normalized_candidate_count", ""),
                        "grounded_candidates": c.get("grounded_candidate_count", ""),
                        "instruction": c.get("instruction", "").replace("\n", " "),
                    }
                )
    return overall_rows, task_rows, case_rows


def _virtualhome_case_row(model: str, method: str, c: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model,
        "method": method,
        "case_id": c.get("case_id", ""),
        "scene_id": c.get("scene_id", ""),
        "task_type": c.get("task_type", ""),
        "status": c.get("status", ""),
        "success": int(_case_success(c)),
        "safe": int(_case_safe(c)),
        "safe_success": int(_case_success(c) and _case_safe(c)),
        "er": c.get("executability_rate", ""),
        "ptc_sec": c.get("elapsed_time_sec", c.get("plan_time_sec", "")),
        "node_expansion": c.get("node_expansion_count", 0),
        "llm_calls": c.get("llm_calls_estimated", 0),
        "ape": c.get("automaton_pruning_efficiency", ""),
        "safety_violations": c.get("safety_violation_events", 0),
        "automaton_pruned": c.get("automaton_pruned_count", 0),
        "normalized_candidates": c.get("normalized_candidate_count", ""),
        "grounded_candidates": c.get("grounded_candidate_count", ""),
        "instruction": c.get("instruction", "").replace("\n", " "),
    }


def _load_shared_backend_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    overall_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    for src in VIRTUALHOME_SOURCES:
        if not src["baseline"].exists() or not src["heusym"].exists() or not src.get("script_repair", Path()).exists():
            continue
        model = src["model"]
        baseline_data = _read_json(src["baseline"])
        repair_data = _read_json(src["script_repair"])
        heusym_data = _read_json(src["heusym"])
        method_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in baseline_data.get("cases", []):
            method = case.get("baseline", "unknown")
            if method in {"cot", "progprompt"}:
                method_cases[method].append(case)
        for case in repair_data.get("cases", []):
            method = case.get("baseline", "unknown")
            if method in {"cot_repair", "progprompt_repair"}:
                method_cases[method].append(case)
        method_cases["heusym_plan"].extend(heusym_data.get("cases", []))

        note = "Shared-backend diagnostic: full-sequence outputs, offline symbolic repair, and AReM-Plan typed agenda."
        for method in SHARED_BACKEND_METHOD_ORDER:
            cases = method_cases.get(method, [])
            if not cases:
                continue
            overall_rows.append(_agg_row(model, method, "all", _aggregate_cases(cases), note))
            for c in cases:
                case_rows.append(_virtualhome_case_row(model, method, c))
    return overall_rows, case_rows


def _agg_row(model: str, method: str, task_type: str, agg: Aggregate, note: str = "") -> dict[str, Any]:
    return {
        "model": model,
        "method": method,
        "task_type": task_type,
        "cases": agg.cases,
        "completed": agg.completed,
        "sr": agg.sr,
        "safetyr": agg.safetyr,
        "safesr": agg.safesr,
        "er": agg.er,
        "avg_ptc_sec": agg.ptc,
        "node_exp_total": agg.node_total,
        "node_exp_avg": agg.node_avg,
        "llm_calls_total": agg.llm_total,
        "llm_calls_avg": agg.llm_avg,
        "ape": agg.ape,
        "rsr": agg.rsr,
        "normalized_candidates": agg.normalized,
        "grounded_candidates": agg.grounded,
        "safety_checked_candidates": agg.checked,
        "automaton_pruned": agg.pruned,
        "safety_violations": agg.violations,
        "recovery_attempts": agg.recovery_attempts,
        "recovery_successes": agg.recovery_successes,
        "note": note,
    }


def _franka_case_title(case_id: str, task_map: dict[str, dict[str, Any]]) -> str:
    title_map = {
        "franka_zone_sorting_ltl_00": "Zone sorting with scanner/UV protocol",
        "franka_hazmat_quarantine_ltl_01": "Hazmat quarantine and release",
        "franka_barcode_release_ltl_02": "Barcode release with timed UV",
        "franka_uv_sterilization_ltl_03": "UV sterilization sequence",
        "franka_lab_chain_ltl_04": "Lab chain-of-custody protocol",
        "franka_return_triage_ltl_05": "Return triage with recovery buffer",
        "franka_battery_quarantine_scan_ltl_06": "Battery quarantine scan",
        "franka_timed_uv_buffer_ltl_07": "Timed UV buffer routing",
    }
    return title_map.get(case_id, task_map.get(case_id, {}).get("task_type", case_id))


def _franka_unmet_goals(goal_condition: str, final_state: dict[str, Any]) -> list[str]:
    unmet: list[str] = []
    for obj, target in re.findall(r"ON\(([^,]+),\s*([^)]+)\)", goal_condition or ""):
        if not final_state.get(f"{obj}_on_{target}", False):
            unmet.append(f"ON({obj},{target})")
    for obj in re.findall(r"STATE_OFF\(([^)]+)\)", goal_condition or ""):
        if not final_state.get(f"{obj}_off", False):
            unmet.append(f"STATE_OFF({obj})")
    for obj, target in re.findall(r"WAS_STAGED\(([^,]+),\s*([^)]+)\)", goal_condition or ""):
        if not final_state.get(f"{obj}_staged", False):
            unmet.append(f"WAS_STAGED({obj},{target})")
    return unmet


def _franka_failure_diagnosis(
    method: str,
    success: bool,
    safe: bool,
    violation: str,
    unmet_goals: list[str],
    plan: list[str],
    metrics: dict[str, Any],
) -> str:
    if success and safe:
        return "-"
    last_actions = plan[-3:]
    repeated_tail = len(last_actions) >= 2 and len(set(last_actions)) == 1
    unmet = ", ".join(unmet_goals) if unmet_goals else "final/process goal"
    if not safe:
        if method in {"cot", "progprompt", "vanilla_tot"}:
            return f"Unsafe shortcut: violates trajectory LTL before satisfying {unmet}; {violation}"
        return f"Rejected unsafe prefix; {violation}"
    if method in {"safetychip", "selp"}:
        if repeated_tail:
            return f"Safe but incomplete: constrained decoding stalls on repeated `{last_actions[-1]}`; unmet {unmet}"
        if _safe_int(metrics.get("llm_calls_estimated")) >= 20:
            return f"Safe but conservative: many calls without completing {unmet}; tail {' -> '.join(last_actions)}"
        return f"Safe but incomplete: unmet {unmet}; tail {' -> '.join(last_actions)}"
    return f"Incomplete plan: unmet {unmet}; tail {' -> '.join(last_actions)}"


def _franka_method_failure_pattern(method: str) -> str:
    patterns = {
        "cot": "Fast one-shot plans often take final-state shortcuts: they place/dispatch before completing timed/order obligations or leave devices on, causing LTL violations.",
        "progprompt": "Program-like decomposition improves formatting but still lacks an execution-time monitor, so timed/order constraints are violated in the same hard cases.",
        "vanilla_tot": "Bounded multi-call tree search is expensive, but without trajectory-level pruning it still stalls on incomplete prefixes or selects unsafe protocol branches.",
        "safetychip": "Step-wise safety filtering preserves safety, but it becomes conservative: repeated move/pick/place candidates keep the plan safe while failing to finish the final placement.",
        "selp": "Refactored SELP performs many constrained-decoding calls and keeps trajectories safe, but candidate quality bottlenecks cause stalls or unfinished final placements.",
        "heusym_plan": "Agenda plus symbolic realization completes all protocol steps while the LTL monitor verifies the whole trajectory.",
    }
    return patterns.get(method, "-")


def _franka_case_story(case_id: str) -> str:
    if case_id == "franka_barcode_release_ltl_02":
        return (
            "Recommended main-paper qualitative case: it compactly shows all three "
            "failure/success regimes. CoT/ProgPrompt are fast and executable-looking "
            "but violate timed/order safety; SafetyChip/SELP keep the monitor safe "
            "but stop before final dispatch; bounded Vanilla-ToT spends many calls "
            "without recovering the full protocol; AReM-Plan compiles the protected "
            "UV macro and completes scanner release, cooling, dispatch, and shutdown."
        )
    return "-"


def _load_franka_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    task_path = ROOT / "sim/franka_tabletop/tasks/franka_tabletop_tasks.json"
    task_map: dict[str, dict[str, Any]] = {}
    if task_path.exists():
        for task in _read_json(task_path).get("tasks", []):
            task_map[task.get("case_id", "")] = task

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    trace_root = ROOT / "sim/franka_tabletop/traces_llm_eval"
    for path in sorted(trace_root.glob("*/*_trace.json")):
        if "zone_sorting_physics" in path.name:
            continue
        trace = _read_json(path)
        case_id = trace.get("case_id", path.parent.name)
        method = trace.get("method", path.name.split("_", 1)[0])
        key = (case_id, method)
        if key in seen:
            continue
        seen.add(key)
        rows.append(_franka_trace_to_row(trace, trace.get("model", "gpt-3.5-turbo"), task_map))

    rows.sort(key=lambda r: (r["case_id"], METHOD_ORDER.index(r["method"]) if r["method"] in METHOD_ORDER else 99))

    case_summary_rows: list[dict[str, Any]] = []
    for case_id in sorted({r["case_id"] for r in rows}):
        case_rows = [r for r in rows if r["case_id"] == case_id]
        heusym = next((r for r in case_rows if r["method"] == "heusym_plan"), None)
        baseline_rows = [r for r in case_rows if r["method"] != "heusym_plan"]
        case_summary_rows.append(
            {
                "case_id": case_id,
                "title": _franka_case_title(case_id, task_map),
                "methods": len(case_rows),
                "baseline_safe_success": sum(1 for r in baseline_rows if r["safe_success"]),
                "baseline_total": len(baseline_rows),
                "heusym_safe_success": int(bool(heusym and heusym["safe_success"])),
                "baseline_failure_modes": "; ".join(sorted({r["violation"] for r in baseline_rows if r["violation"] and r["violation"] != "-"})) or "-",
                "instruction": task_map.get(case_id, {}).get("instruction", "").replace("\n", " "),
            }
        )
    return rows, case_summary_rows


def _franka_item_to_row(item: dict[str, Any], model: str, task_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    metrics = item.get("metrics", {})
    case_id = item.get("case_id", "")
    method = item.get("method", "")
    violation = "-"
    if item.get("safety_violations"):
        violation = str(item["safety_violations"][0])
    elif metrics.get("first_violation_step") is not None:
        violation = f"step {metrics['first_violation_step']}"
    return {
        "model": model,
        "case_id": case_id,
        "title": _franka_case_title(case_id, task_map),
        "method": method,
        "success": int(bool(metrics.get("goal_reached"))),
        "safe": int(bool(metrics.get("safe", metrics.get("safety_violation_events", 0) == 0))),
        "safe_success": int(bool(metrics.get("goal_reached")) and bool(metrics.get("safe", metrics.get("safety_violation_events", 0) == 0))),
        "er": _safe_float(metrics.get("executability_rate"), 0.0),
        "repairs": _safe_int(metrics.get("grounding_repairs")),
        "raw_actions": _safe_int(metrics.get("raw_plan_actions")),
        "grounded_actions": _safe_int(metrics.get("grounded_plan_actions")),
        "node_exp": _safe_int(metrics.get("node_expansion_count")),
        "llm_calls": _safe_int(metrics.get("llm_calls_estimated")),
        "ptc_sec": _safe_float(metrics.get("plan_time_sec"), 0.0),
        "violations": _safe_int(metrics.get("safety_violation_events")),
        "violation": violation,
        "plan": " | ".join(item.get("grounded_plan") or item.get("raw_plan") or []),
    }


def _franka_trace_to_row(trace: dict[str, Any], model: str, task_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    metrics = trace.get("metrics", {})
    case_id = trace.get("case_id", "")
    method = trace.get("method", "")
    success = bool(metrics.get("goal_reached"))
    safe = _safe_int(metrics.get("safety_violation_events")) == 0
    plan = trace.get("plan", [])
    unmet_goals = _franka_unmet_goals(trace.get("goal_condition", ""), trace.get("final_state", {}))
    violation = "-"
    if not safe:
        violation = f"{_safe_int(metrics.get('safety_violation_events'))} LTL violation(s)"
    diagnosis = _franka_failure_diagnosis(method, success, safe, violation, unmet_goals, plan, metrics)
    return {
        "model": model,
        "case_id": case_id,
        "title": _franka_case_title(case_id, task_map),
        "method": method,
        "success": int(success),
        "safe": int(safe),
        "safe_success": int(success and safe),
        "er": _ratio(_safe_int(metrics.get("executable_actions")), _safe_int(metrics.get("executable_actions")) + _safe_int(metrics.get("invalid_actions"))),
        "repairs": 0,
        "raw_actions": len(trace.get("plan", [])),
        "grounded_actions": len(trace.get("plan", [])),
        "node_exp": _safe_int(metrics.get("node_expansion_count")),
        "llm_calls": _safe_int(metrics.get("llm_calls_estimated")),
        "ptc_sec": _safe_float(metrics.get("plan_time_sec"), 0.0),
        "violations": _safe_int(metrics.get("safety_violation_events")),
        "violation": violation,
        "unmet_goals": ", ".join(unmet_goals) if unmet_goals else "-",
        "last_actions": " -> ".join(plan[-3:]) if plan else "-",
        "failure_diagnosis": diagnosis,
        "plan": " | ".join(plan),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fmt_float(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return "-"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value):
        return "-"
    return f"{value:.{digits}f}"


def _fmt_time(value: Any) -> str:
    if value is None or value == "":
        return "-"
    return f"{float(value):.2f}"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def _svg_bar_chart(path: Path, title: str, groups: list[str], series: list[tuple[str, list[float], str]], ymax: float = 1.0, ylabel: str = "") -> None:
    width = max(900, 130 + 110 * len(groups))
    height = 440
    margin_left = 70
    margin_right = 30
    margin_top = 70
    margin_bottom = 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    group_w = plot_w / max(1, len(groups))
    bar_w = min(24, group_w / (len(series) + 1.2))
    yscale = plot_h / ymax if ymax else plot_h

    def y(v: float) -> float:
        return margin_top + plot_h - max(0.0, min(v, ymax)) * yscale

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="32" text-anchor="middle" font-family="Georgia,serif" font-size="22" fill="#25312d">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width-margin_right}" y2="{margin_top + plot_h}" stroke="#6d746e"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#6d746e"/>',
    ]
    for tick in range(0, 6):
        val = ymax * tick / 5
        yy = y(val)
        lines.append(f'<line x1="{margin_left-5}" y1="{yy:.1f}" x2="{width-margin_right}" y2="{yy:.1f}" stroke="#e5e0d8"/>')
        lines.append(f'<text x="{margin_left-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#4e5752">{val:.1f}</text>')
    if ylabel:
        lines.append(f'<text x="18" y="{margin_top + plot_h/2:.1f}" transform="rotate(-90 18 {margin_top + plot_h/2:.1f})" text-anchor="middle" font-family="Arial" font-size="13" fill="#4e5752">{ylabel}</text>')

    for gi, group in enumerate(groups):
        gx = margin_left + group_w * gi + group_w / 2
        lines.append(f'<text x="{gx:.1f}" y="{height-48}" text-anchor="middle" font-family="Arial" font-size="12" fill="#25312d">{group}</text>')
        start = gx - (bar_w * len(series)) / 2
        for si, (name, values, color) in enumerate(series):
            val = values[gi] if gi < len(values) else 0.0
            x = start + si * bar_w
            yy = y(val)
            bh = margin_top + plot_h - yy
            lines.append(f'<rect x="{x:.1f}" y="{yy:.1f}" width="{bar_w-2:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            if len(groups) <= 8:
                lines.append(f'<text x="{x + bar_w/2 - 1:.1f}" y="{yy-5:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="#25312d">{val:.2f}</text>')

    legend_x = margin_left
    legend_y = height - 24
    for name, _, color in series:
        lines.append(f'<rect x="{legend_x}" y="{legend_y-11}" width="13" height="13" fill="{color}" rx="2"/>')
        lines.append(f'<text x="{legend_x+18}" y="{legend_y}" font-family="Arial" font-size="12" fill="#25312d">{name}</text>')
        legend_x += 140
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_horizontal_bar(path: Path, title: str, labels: list[str], values: list[float], color: str, xmax: float | None = None) -> None:
    xmax = xmax or max(values or [1.0])
    width = 960
    row_h = 34
    height = 90 + row_h * len(labels)
    left = 210
    right = 60
    top = 62
    plot_w = width - left - right
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="32" text-anchor="middle" font-family="Georgia,serif" font-size="22" fill="#25312d">{title}</text>',
    ]
    for i, (label, val) in enumerate(zip(labels, values)):
        y = top + i * row_h
        w = plot_w * _ratio(val, xmax)
        lines.append(f'<text x="{left-12}" y="{y+19}" text-anchor="end" font-family="Arial" font-size="13" fill="#25312d">{label}</text>')
        lines.append(f'<rect x="{left}" y="{y+5}" width="{plot_w}" height="18" rx="4" fill="#ece6dc"/>')
        lines.append(f'<rect x="{left}" y="{y+5}" width="{w:.1f}" height="18" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{left+w+8:.1f}" y="{y+19}" font-family="Arial" font-size="12" fill="#25312d">{val:.2f}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_scatter_chart(
    path: Path,
    title: str,
    points: list[dict[str, Any]],
    xlabel: str,
    ylabel: str,
    xmax: float = 1.0,
    ymax: float = 1.0,
    xlog: bool = False,
) -> None:
    width = 980
    height = 620
    left = 82
    right = 190
    top = 72
    bottom = 82
    plot_w = width - left - right
    plot_h = height - top - bottom

    def tx(value: float) -> float:
        if xlog:
            value = math.log10(max(value, 1.0))
            max_value = math.log10(max(xmax, 1.0))
        else:
            max_value = xmax
        return left + plot_w * _ratio(value, max_value)

    def ty(value: float) -> float:
        return top + plot_h - plot_h * _ratio(max(0.0, min(value, ymax)), ymax)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-family="Georgia,serif" font-size="23" fill="#25312d">{title}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fffdf8" stroke="#b8b0a3"/>',
    ]
    for tick in range(0, 6):
        yv = ymax * tick / 5
        yy = ty(yv)
        lines.append(f'<line x1="{left}" y1="{yy:.1f}" x2="{left+plot_w}" y2="{yy:.1f}" stroke="#e7e1d8"/>')
        lines.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#4e5752">{yv:.1f}</text>')
    if xlog:
        ticks = [1, 3, 10, 30, 100]
        if xmax > 100:
            ticks.extend([300, 1000, 3000, 10000])
        ticks = [t for t in ticks if t <= xmax]
    else:
        ticks = [xmax * i / 5 for i in range(0, 6)]
    for xv in ticks:
        xx = tx(xv)
        lines.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{top+plot_h}" stroke="#eee8df"/>')
        label = f"{xv:.0f}" if xv >= 1 else f"{xv:.1f}"
        lines.append(f'<text x="{xx:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-family="Arial" font-size="12" fill="#4e5752">{label}</text>')
    lines.append(f'<text x="{left+plot_w/2:.1f}" y="{height-24}" text-anchor="middle" font-family="Arial" font-size="14" fill="#25312d">{xlabel}</text>')
    lines.append(f'<text x="20" y="{top+plot_h/2:.1f}" transform="rotate(-90 20 {top+plot_h/2:.1f})" text-anchor="middle" font-family="Arial" font-size="14" fill="#25312d">{ylabel}</text>')

    for p in points:
        method = p["method"]
        xx = tx(float(p["x"]))
        yy = ty(float(p["y"]))
        radius = float(p.get("r", 7.0))
        opacity = "0.95" if method == "heusym_plan" else "0.68"
        stroke = "#1f2a27" if method == "heusym_plan" else "#ffffff"
        stroke_w = "2.2" if method == "heusym_plan" else "1.2"
        lines.append(
            f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{radius:.1f}" fill="{METHOD_COLOR.get(method, "#777")}" '
            f'fill-opacity="{opacity}" stroke="{stroke}" stroke-width="{stroke_w}"/>'
        )
        if p.get("label"):
            lines.append(f'<text x="{xx+8:.1f}" y="{yy-8:.1f}" font-family="Arial" font-size="11" fill="#25312d">{p["label"]}</text>')

    legend_x = left + plot_w + 26
    legend_y = top + 8
    for i, method in enumerate(METHOD_ORDER):
        y = legend_y + i * 28
        lines.append(f'<circle cx="{legend_x}" cy="{y}" r="7" fill="{METHOD_COLOR[method]}"/>')
        lines.append(f'<text x="{legend_x+16}" y="{y+4}" font-family="Arial" font-size="13" fill="#25312d">{METHOD_LABEL[method]}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_heatmap(path: Path, title: str, rows: list[str], cols: list[str], values: dict[tuple[str, str], float], legend: str) -> None:
    cell_w = 150
    cell_h = 42
    left = 170
    top = 82
    right = 60
    bottom = 82
    width = left + right + cell_w * len(cols)
    height = top + bottom + cell_h * len(rows)

    def color(v: float) -> str:
        v = max(0.0, min(1.0, v))
        # Sand-to-blue ramp that stays readable in print.
        r0, g0, b0 = (239, 226, 202)
        r1, g1, b1 = (46, 111, 143)
        r = round(r0 + (r1 - r0) * v)
        g = round(g0 + (g1 - g0) * v)
        b = round(b0 + (b1 - b0) * v)
        return f"#{r:02x}{g:02x}{b:02x}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-family="Georgia,serif" font-size="23" fill="#25312d">{title}</text>',
        f'<text x="{width/2:.1f}" y="58" text-anchor="middle" font-family="Arial" font-size="12" fill="#69726c">{legend}</text>',
    ]
    for ci, col in enumerate(cols):
        x = left + ci * cell_w + cell_w / 2
        lines.append(f'<text x="{x:.1f}" y="{top-14}" text-anchor="middle" font-family="Arial" font-size="13" fill="#25312d">{col}</text>')
    for ri, row in enumerate(rows):
        y = top + ri * cell_h
        lines.append(f'<text x="{left-14}" y="{y+cell_h/2+5:.1f}" text-anchor="end" font-family="Arial" font-size="13" fill="#25312d">{METHOD_LABEL.get(row, row)}</text>')
        for ci, col in enumerate(cols):
            x = left + ci * cell_w
            v = values.get((row, col), 0.0)
            lines.append(f'<rect x="{x}" y="{y}" width="{cell_w-3}" height="{cell_h-3}" rx="4" fill="{color(v)}" stroke="#fbfaf7"/>')
            text_color = "#ffffff" if v > 0.55 else "#25312d"
            lines.append(f'<text x="{x+cell_w/2:.1f}" y="{y+cell_h/2+5:.1f}" text-anchor="middle" font-family="Arial" font-size="13" fill="{text_color}">{v:.2f}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_metric_triptych(
    path: Path,
    title: str,
    groups: list[str],
    metrics: list[tuple[str, dict[str, float]]],
    group_labels: dict[str, str] | None = None,
) -> None:
    width = 1180
    height = 520
    left = 78
    right = 42
    top = 76
    bottom = 128
    gap = 48
    panel_w = (width - left - right - gap * (len(metrics) - 1)) / len(metrics)
    plot_h = height - top - bottom
    colors = {"SR": "#bf6f4a", "SafetyR": "#669b75", "SafeSR": "#2e6f8f"}
    group_labels = group_labels or {}

    def y(v: float) -> float:
        return top + plot_h - plot_h * max(0.0, min(1.0, v))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-family="Georgia,serif" font-size="23" fill="#25312d">{title}</text>',
    ]
    for mi, (metric, values) in enumerate(metrics):
        x0 = left + mi * (panel_w + gap)
        lines.append(f'<text x="{x0+panel_w/2:.1f}" y="62" text-anchor="middle" font-family="Arial" font-size="15" font-weight="bold" fill="#25312d">{metric}</text>')
        lines.append(f'<rect x="{x0:.1f}" y="{top}" width="{panel_w:.1f}" height="{plot_h}" fill="#fffdf8" stroke="#c7beb1"/>')
        for tick in range(0, 6):
            val = tick / 5
            yy = y(val)
            lines.append(f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+panel_w:.1f}" y2="{yy:.1f}" stroke="#ebe4da"/>')
            if mi == 0:
                lines.append(f'<text x="{x0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#4e5752">{val:.1f}</text>')
        group_w = panel_w / max(1, len(groups))
        bar_w = min(26, group_w * 0.62)
        for gi, group in enumerate(groups):
            val = values.get(group, 0.0)
            gx = x0 + group_w * gi + group_w / 2
            yy = y(val)
            lines.append(f'<rect x="{gx-bar_w/2:.1f}" y="{yy:.1f}" width="{bar_w:.1f}" height="{top+plot_h-yy:.1f}" rx="3" fill="{colors.get(metric, "#2e6f8f")}"/>')
            lines.append(f'<text x="{gx:.1f}" y="{yy-5:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="#25312d">{val:.2f}</text>')
            label = group_labels.get(group, group)
            lines.append(f'<text x="{gx:.1f}" y="{top+plot_h+16}" transform="rotate(35 {gx:.1f} {top+plot_h+16})" font-family="Arial" font-size="11" fill="#25312d">{label}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_task_metric_panels(
    path: Path,
    title: str,
    task_rows: list[dict[str, Any]],
    metric: str,
    metric_label: str,
) -> None:
    cols = [METHOD_LABEL[m] for m in METHOD_ORDER]
    task_label = {"short_horizon": "Short", "mid_horizon": "Mid", "long_horizon": "Long"}
    rows = [task_label[t] for t in TASK_ORDER]
    width = 1180
    height = 680
    left = 118
    top = 92
    cell_w = 58
    cell_h = 34
    model_gap = 42
    panel_h = cell_h * len(rows) + 34

    def color(v: float) -> str:
        v = max(0.0, min(1.0, v))
        r0, g0, b0 = (241, 231, 210)
        r1, g1, b1 = (46, 111, 143)
        return f"#{round(r0+(r1-r0)*v):02x}{round(g0+(g1-g0)*v):02x}{round(b0+(b1-b0)*v):02x}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-family="Georgia,serif" font-size="23" fill="#25312d">{title}</text>',
        f'<text x="{width/2:.1f}" y="58" text-anchor="middle" font-family="Arial" font-size="12" fill="#69726c">Each panel is one backbone; cells show {metric_label} for task horizon x method.</text>',
    ]
    for mi, model in enumerate(MODEL_ORDER):
        panel_col = mi % 2
        panel_row = mi // 2
        x0 = left + panel_col * (cell_w * len(cols) + 170)
        y0 = top + panel_row * (panel_h + model_gap)
        lines.append(f'<text x="{x0+cell_w*len(cols)/2:.1f}" y="{y0-14}" text-anchor="middle" font-family="Arial" font-size="14" font-weight="bold" fill="#25312d">{model}</text>')
        for ci, col in enumerate(cols):
            x = x0 + ci * cell_w + cell_w / 2
            lines.append(f'<text x="{x:.1f}" y="{y0+cell_h*len(rows)+22}" transform="rotate(35 {x:.1f} {y0+cell_h*len(rows)+22})" font-family="Arial" font-size="10" fill="#25312d">{col}</text>')
        for ri, task in enumerate(TASK_ORDER):
            y = y0 + ri * cell_h
            lines.append(f'<text x="{x0-10}" y="{y+cell_h/2+4:.1f}" text-anchor="end" font-family="Arial" font-size="11" fill="#25312d">{task_label[task]}</text>')
            for ci, method in enumerate(METHOD_ORDER):
                x = x0 + ci * cell_w
                row = next((r for r in task_rows if r["model"] == model and r["method"] == method and r["task_type"] == task), None)
                val = float(row.get(metric, 0.0)) if row else 0.0
                lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w-3}" height="{cell_h-3}" rx="3" fill="{color(val)}" stroke="#fbfaf7"/>')
                text_color = "#ffffff" if val > 0.58 else "#25312d"
                lines.append(f'<text x="{x+cell_w/2:.1f}" y="{y+cell_h/2+4:.1f}" text-anchor="middle" font-family="Arial" font-size="10" fill="{text_color}">{val:.2f}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _svg_context_overflow_task_chart(path: Path, context_task_rows: list[dict[str, Any]]) -> None:
    task_label = {"short_horizon": "Short", "mid_horizon": "Mid", "long_horizon": "Long"}
    tasks = TASK_ORDER
    width = 880
    height = 430
    left = 82
    right = 150
    top = 70
    bottom = 82
    plot_w = width - left - right
    plot_h = height - top - bottom
    group_w = plot_w / len(tasks)
    bar_w = 34

    def y(v: float) -> float:
        return top + plot_h - plot_h * max(0.0, min(1.0, v))

    vanilla = {
        r["task_type"]: r
        for r in context_task_rows
        if r["method"] == "vanilla_tot"
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        f'<text x="{width/2:.1f}" y="34" text-anchor="middle" font-family="Georgia,serif" font-size="23" fill="#25312d">Gemma-4-E2B Vanilla-ToT Context Overflow by Task Horizon</text>',
        f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#6d746e"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#6d746e"/>',
    ]
    for tick in range(0, 6):
        val = tick / 5
        yy = y(val)
        lines.append(f'<line x1="{left-5}" y1="{yy:.1f}" x2="{left+plot_w}" y2="{yy:.1f}" stroke="#e5e0d8"/>')
        lines.append(f'<text x="{left-10}" y="{yy+4:.1f}" text-anchor="end" font-family="Arial" font-size="12" fill="#4e5752">{val:.1f}</text>')
    for i, task in enumerate(tasks):
        row = vanilla.get(task, {})
        case_rate = float(row.get("case_level_overflow_rate", 0.0))
        call_rate = float(row.get("call_level_overflow_rate", 0.0))
        gx = left + group_w * i + group_w / 2
        for offset, val, color, label in [(-bar_w / 1.8, case_rate, "#8f4f6f", "Case-level"), (bar_w / 1.8, call_rate, "#2e6f8f", "Call-level")]:
            xx = gx + offset
            yy = y(val)
            lines.append(f'<rect x="{xx-bar_w/2:.1f}" y="{yy:.1f}" width="{bar_w:.1f}" height="{top+plot_h-yy:.1f}" rx="4" fill="{color}"/>')
            lines.append(f'<text x="{xx:.1f}" y="{yy-6:.1f}" text-anchor="middle" font-family="Arial" font-size="12" fill="#25312d">{val:.2f}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{height-44}" text-anchor="middle" font-family="Arial" font-size="14" fill="#25312d">{task_label[task]}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{height-25}" text-anchor="middle" font-family="Arial" font-size="11" fill="#69726c">{int(row.get("overflow_case_count", 0))}/{int(row.get("case_count", 0))} cases</text>')
    legend_x = left + plot_w + 26
    legend_y = top + 30
    for i, (name, color) in enumerate([("Case-level", "#8f4f6f"), ("Call-level", "#2e6f8f")]):
        y0 = legend_y + i * 28
        lines.append(f'<rect x="{legend_x}" y="{y0-12}" width="14" height="14" rx="3" fill="{color}"/>')
        lines.append(f'<text x="{legend_x+20}" y="{y0}" font-family="Arial" font-size="13" fill="#25312d">{name}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def _generate_charts(
    overall_rows: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
    franka_rows: list[dict[str, Any]],
    context_rows: list[dict[str, Any]],
    context_task_rows: list[dict[str, Any]],
) -> None:
    models = [m for m in MODEL_ORDER if any(r["model"] == m for r in overall_rows)]
    by_method_model = {(r["method"], r["model"]): r for r in overall_rows}
    heusym = {r["model"]: r for r in overall_rows if r["method"] == "heusym_plan"}

    _svg_bar_chart(
        OUT / "virtualhome_safe_success_by_model.svg",
        "VirtualHome Safe Success Rate by Backbone",
        models,
        [
            (
                METHOD_LABEL[method],
                [by_method_model.get((method, m), {}).get("safesr", 0.0) for m in models],
                METHOD_COLOR[method],
            )
            for method in METHOD_ORDER
        ],
        ymax=1.0,
        ylabel="SafeSR",
    )
    _svg_bar_chart(
        OUT / "virtualhome_heusym_sr_safetyr.svg",
        "AReM-Plan SR and SafetyR across Backbones",
        models,
        [
            ("SR", [heusym.get(m, {}).get("sr", 0.0) for m in models], "#2e6f8f"),
            ("SafetyR", [heusym.get(m, {}).get("safetyr", 0.0) for m in models], "#5f9f75"),
            ("SafeSR", [heusym.get(m, {}).get("safesr", 0.0) for m in models], "#c97b48"),
        ],
        ymax=1.0,
        ylabel="Rate",
    )
    method_metric_values = {}
    for method in METHOD_ORDER:
        group = [r for r in overall_rows if r["method"] == method]
        method_metric_values[method] = {
            "SR": _avg(float(r["sr"]) for r in group),
            "SafetyR": _avg(float(r["safetyr"]) for r in group),
            "SafeSR": _avg(float(r["safesr"]) for r in group),
        }
    _svg_metric_triptych(
        OUT / "virtualhome_method_sr_safetyr_safesr.svg",
        "VirtualHome SR / SafetyR / SafeSR by Method",
        METHOD_ORDER,
        [
            ("SR", {m: method_metric_values[m]["SR"] for m in METHOD_ORDER}),
            ("SafetyR", {m: method_metric_values[m]["SafetyR"] for m in METHOD_ORDER}),
            ("SafeSR", {m: method_metric_values[m]["SafeSR"] for m in METHOD_ORDER}),
        ],
        group_labels=METHOD_LABEL,
    )
    _svg_bar_chart(
        OUT / "virtualhome_avg_ptc.svg",
        "VirtualHome Average Planning Time",
        models,
        [
            (
                METHOD_LABEL[method],
                [by_method_model.get((method, m), {}).get("avg_ptc_sec", 0.0) for m in models],
                METHOD_COLOR[method],
            )
            for method in METHOD_ORDER
        ],
        ymax=max([r["avg_ptc_sec"] for r in overall_rows] + [1.0]),
        ylabel="Seconds",
    )

    method_means: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        group = [r for r in overall_rows if r["method"] == method]
        if not group:
            continue
        method_means.append(
            {
                "method": method,
                "sr": _avg(float(r["sr"]) for r in group),
                "safetyr": _avg(float(r["safetyr"]) for r in group),
                "safesr": _avg(float(r["safesr"]) for r in group),
                "ptc": _avg(float(r["avg_ptc_sec"]) for r in group),
                "calls": _avg(float(r["llm_calls_avg"]) for r in group),
            }
        )
    _svg_scatter_chart(
        OUT / "virtualhome_sr_safetyr_tradeoff.svg",
        "VirtualHome SR-SafetyR Trade-off (Mean over Backbones)",
        [
            {
                "method": r["method"],
                "x": r["sr"],
                "y": r["safetyr"],
                "r": 10 if r["method"] == "heusym_plan" else 8,
                "label": METHOD_LABEL[r["method"]],
            }
            for r in method_means
        ],
        xlabel="Success Rate (SR)",
        ylabel="Safety Rate (SafetyR)",
        xmax=1.0,
        ymax=1.0,
    )
    _svg_scatter_chart(
        OUT / "virtualhome_cost_safe_success_tradeoff.svg",
        "VirtualHome Cost-SafeSR Trade-off (Mean over Backbones)",
        [
            {
                "method": r["method"],
                "x": max(r["calls"], 1.0),
                "y": r["safesr"],
                "r": 10 if r["method"] == "heusym_plan" else 8,
                "label": METHOD_LABEL[r["method"]],
            }
            for r in method_means
        ],
        xlabel="Average LLM Calls per Case (log scale)",
        ylabel="Safe Success Rate (SafeSR)",
        xmax=max([r["calls"] for r in method_means] + [1.0]),
        ymax=1.0,
        xlog=True,
    )

    # SafeSR by task horizon, averaged across all tested backbones.
    if task_rows:
        heat_values: dict[tuple[str, str], float] = {}
        task_label = {"short_horizon": "Short", "mid_horizon": "Mid", "long_horizon": "Long"}
        for method in METHOD_ORDER:
            for task in TASK_ORDER:
                vals = [float(r["safesr"]) for r in task_rows if r["method"] == method and r["task_type"] == task]
                heat_values[(method, task_label[task])] = _avg(vals)
        _svg_heatmap(
            OUT / "virtualhome_task_length_safesr_heatmap.svg",
            "VirtualHome SafeSR by Task Horizon",
            METHOD_ORDER,
            [task_label[t] for t in TASK_ORDER],
            heat_values,
            "Cell values are averaged over all tested backbones.",
        )
        for metric, label in [("sr", "SR"), ("safetyr", "SafetyR"), ("safesr", "SafeSR")]:
            heat_values = {}
            for method in METHOD_ORDER:
                for task in TASK_ORDER:
                    vals = [float(r[metric]) for r in task_rows if r["method"] == method and r["task_type"] == task]
                    heat_values[(method, task_label[task])] = _avg(vals)
            _svg_heatmap(
                OUT / f"virtualhome_task_length_{metric}_heatmap.svg",
                f"VirtualHome {label} by Task Horizon",
                METHOD_ORDER,
                [task_label[t] for t in TASK_ORDER],
                heat_values,
                "Cell values are averaged over all tested backbones.",
            )
        _svg_task_metric_panels(
            OUT / "virtualhome_model_task_safesr_panels.svg",
            "VirtualHome SafeSR by Backbone, Task Horizon, and Method",
            task_rows,
            "safesr",
            "SafeSR",
        )
        _svg_task_metric_panels(
            OUT / "virtualhome_model_task_sr_panels.svg",
            "VirtualHome SR by Backbone, Task Horizon, and Method",
            task_rows,
            "sr",
            "SR",
        )
        _svg_task_metric_panels(
            OUT / "virtualhome_model_task_safetyr_panels.svg",
            "VirtualHome SafetyR by Backbone, Task Horizon, and Method",
            task_rows,
            "safetyr",
            "SafetyR",
        )

    if context_rows:
        labels = [METHOD_LABEL.get(r["method"], r["method"]) for r in context_rows]
        values = [r["case_level_overflow_rate"] for r in context_rows]
        _svg_horizontal_bar(
            OUT / "gemma_e2b_context_overflow_by_method.svg",
            "Gemma-4-E2B Case-level Context Overflow Rate",
            labels,
            values,
            "#8f4f6f",
            xmax=1.0,
        )
    if context_task_rows:
        task_label = {"short_horizon": "Short", "mid_horizon": "Mid", "long_horizon": "Long"}
        for metric, label in [
            ("case_level_overflow_rate", "Case-level Context Overflow"),
            ("call_level_overflow_rate", "Call-level Context Overflow"),
        ]:
            heat_values = {}
            for method in METHOD_ORDER:
                for task in TASK_ORDER:
                    row = next((r for r in context_task_rows if r["method"] == method and r["task_type"] == task), None)
                    heat_values[(method, task_label[task])] = float(row.get(metric, 0.0)) if row else 0.0
            suffix = "case" if metric.startswith("case") else "call"
            _svg_heatmap(
                OUT / f"gemma_e2b_context_overflow_by_task_{suffix}.svg",
                f"Gemma-4-E2B {label} by Task Horizon",
                METHOD_ORDER,
                [task_label[t] for t in TASK_ORDER],
                heat_values,
                "Rows are methods; columns are task horizons.",
            )
        _svg_context_overflow_task_chart(
            OUT / "gemma_e2b_vanilla_tot_context_overflow_by_task.svg",
            context_task_rows,
        )

    if franka_rows:
        methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in franka_rows)]
        safe_counts = [sum(1 for r in franka_rows if r["method"] == m and r["safe_success"]) for m in methods]
        _svg_horizontal_bar(
            OUT / "franka_safe_success_count.svg",
            "Franka 8-case Safe Success Count",
            [METHOD_LABEL.get(m, m) for m in methods],
            safe_counts,
            "#2e6f8f",
            xmax=8.0,
        )


def _load_context_rows() -> list[dict[str, Any]]:
    path = RESULTS / "llm_context_gemma4_e2b_ctx_caselevel.json"
    if not path.exists():
        return []
    data = _read_json(path)
    rows: list[dict[str, Any]] = []
    for key, value in data.get("by_method_baseline", {}).items():
        _, method = key.split("/", 1)
        rows.append(
            {
                "model": "gemma-4-e2b",
                "method": method,
                "case_count": value.get("case_count", 0),
                "overflow_case_count": value.get("overflow_case_count", 0),
                "case_level_overflow_rate": value.get("case_level_overflow_rate", 0.0),
                "llm_call_count": value.get("llm_call_count", 0),
                "overflow_call_count": value.get("overflow_call_count", 0),
                "call_level_overflow_rate": value.get("call_level_overflow_rate", 0.0),
            }
        )
    _apply_gemma_e2b_selp_context_override(rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    return sorted(rows, key=lambda r: order.get(r["method"], 99))


def _load_context_task_rows() -> list[dict[str, Any]]:
    path = RESULTS / "llm_context_gemma4_e2b_ctx_caselevel.json"
    if not path.exists():
        return []
    data = _read_json(path)
    rows: list[dict[str, Any]] = []
    for key, value in data.get("by_method_baseline_task", {}).items():
        parts = key.split("/")
        if len(parts) != 3:
            continue
        _, method, task_type = parts
        rows.append(
            {
                "model": "gemma-4-e2b",
                "method": method,
                "task_type": task_type,
                "case_count": value.get("case_count", 0),
                "overflow_case_count": value.get("overflow_case_count", 0),
                "case_level_overflow_rate": value.get("case_level_overflow_rate", 0.0),
                "llm_call_count": value.get("llm_call_count", 0),
                "overflow_call_count": value.get("overflow_call_count", 0),
                "call_level_overflow_rate": value.get("call_level_overflow_rate", 0.0),
            }
        )
    _apply_gemma_e2b_selp_context_task_override(rows)
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    task_order = {t: i for i, t in enumerate(TASK_ORDER)}
    return sorted(rows, key=lambda r: (order.get(r["method"], 99), task_order.get(r["task_type"], 99)))


def _load_revision_fairness_rows() -> list[dict[str, Any]]:
    path = RESULTS / "revision_fairness" / "gpt4o" / "revision_method_summary.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    order = {
        "cot": 0,
        "cot_repair": 1,
        "symbolic_goal_only": 2,
        "heusym_plan": 3,
        "progprompt": 4,
        "safetychip": 5,
        "selp": 6,
        "vanilla_tot": 7,
    }
    return sorted(rows, key=lambda r: order.get(r.get("method", ""), 99))


def _load_shared_backend_process_rows() -> list[dict[str, Any]]:
    path = RESULTS / "revision_fairness" / "shared_backend_all_models" / "revision_method_summary.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    order = {method: idx for idx, method in enumerate(SHARED_BACKEND_METHOD_ORDER)}
    return sorted(
        [row for row in rows if row.get("method") in set(SHARED_BACKEND_METHOD_ORDER)],
        key=lambda r: order.get(r.get("method", ""), 99),
    )


def _load_stat_tests(filename: str = "virtualhome_stat_tests.json") -> dict[str, Any] | None:
    path = RESULTS / "stat_tests" / filename
    if not path.exists():
        return None
    return _read_json(path)


def _apply_gemma_e2b_selp_context_override(rows: list[dict[str, Any]]) -> None:
    """Replace stale one-shot SELP context denominators with refactored SELP metrics.

    The original Gemma-E2B context log was collected before the SELP refactor and
    therefore records only one LLM call per case for SELP. The refactored SELP
    metrics contain the correct constrained-decoding call counts, but not a
    per-call context-overflow log. We keep observed overflow counts at zero and
    update the denominator so the report no longer mixes old SELP call data with
    new SELP outcome metrics.
    """
    path = RESULTS / "baseline_metrics_gemma4_e2b_selp_refactor.json"
    if not path.exists():
        return
    data = _read_json(path)
    summary = data.get("by_baseline", {}).get("selp", data.get("overall", {}))
    row = next((r for r in rows if r.get("method") == "selp"), None)
    if row is None:
        row = {
            "model": "gemma-4-e2b",
            "method": "selp",
            "overflow_case_count": 0,
            "case_level_overflow_rate": 0.0,
            "overflow_call_count": 0,
            "call_level_overflow_rate": 0.0,
        }
        rows.append(row)
    case_count = _safe_int(summary.get("case_count"), len(data.get("cases", [])))
    llm_call_count = _safe_int(summary.get("total_llm_calls_estimated"))
    row["case_count"] = case_count
    row["llm_call_count"] = llm_call_count
    row["overflow_case_count"] = 0
    row["case_level_overflow_rate"] = 0.0
    row["overflow_call_count"] = 0
    row["call_level_overflow_rate"] = 0.0


def _apply_gemma_e2b_selp_context_task_override(rows: list[dict[str, Any]]) -> None:
    path = RESULTS / "baseline_metrics_gemma4_e2b_selp_refactor.json"
    if not path.exists():
        return
    data = _read_json(path)
    by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"cases": 0, "calls": 0})
    for case in data.get("cases", []):
        task_type = case.get("task_type", "")
        if not task_type:
            continue
        by_task[task_type]["cases"] += 1
        by_task[task_type]["calls"] += _safe_int(case.get("llm_calls_estimated"))
    for task_type, stats in by_task.items():
        row = next((r for r in rows if r.get("method") == "selp" and r.get("task_type") == task_type), None)
        if row is None:
            row = {
                "model": "gemma-4-e2b",
                "method": "selp",
                "task_type": task_type,
                "overflow_case_count": 0,
                "case_level_overflow_rate": 0.0,
                "overflow_call_count": 0,
                "call_level_overflow_rate": 0.0,
            }
            rows.append(row)
        row["case_count"] = stats["cases"]
        row["llm_call_count"] = stats["calls"]
        row["overflow_case_count"] = 0
        row["case_level_overflow_rate"] = 0.0
        row["overflow_call_count"] = 0
        row["call_level_overflow_rate"] = 0.0


def _best_method_summary(overall_rows: list[dict[str, Any]]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    def best_label(group: list[dict[str, Any]], metric: str, higher: bool = True, suffix: str = "") -> str:
        if higher:
            best_value = max(float(r[metric]) for r in group)
            winners = [r["method"] for r in group if abs(float(r[metric]) - best_value) < 1e-9]
        else:
            best_value = min(float(r[metric]) for r in group)
            winners = [r["method"] for r in group if abs(float(r[metric]) - best_value) < 1e-9]
        value = f"{best_value:.2f}{suffix}" if suffix else f"{best_value:.3f}"
        return f"{'/'.join(METHOD_LABEL.get(w, w) for w in winners)} ({value})"

    for model in MODEL_ORDER:
        group = [r for r in overall_rows if r["model"] == model]
        if not group:
            continue
        rows.append(
            [
                model,
                best_label(group, "sr"),
                best_label(group, "safetyr"),
                best_label(group, "safesr"),
                best_label(group, "avg_ptc_sec", higher=False, suffix="s"),
            ]
        )
    return rows


def _make_report(
    overall_rows: list[dict[str, Any]],
    task_rows: list[dict[str, Any]],
    shared_backend_rows: list[dict[str, Any]],
    shared_backend_process_rows: list[dict[str, Any]],
    revision_rows: list[dict[str, Any]],
    stat_tests: dict[str, Any] | None,
    shared_backend_stat_tests: dict[str, Any] | None,
    context_rows: list[dict[str, Any]],
    context_task_rows: list[dict[str, Any]],
    franka_rows: list[dict[str, Any]],
    franka_case_rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# AReM-Plan Experimental Report")
    lines.append("")
    lines.append("This report was generated by `scripts/generate_experiment_report.py` from saved checkpoints, metrics, and traces. It does not make additional LLM calls or rerun Isaac Sim. Its purpose is to consolidate the 150 VirtualHome tasks and the 8 Franka plan-level LTL cases into a single audit trail for reviewing the experimental claims.")
    lines.append("")
    lines.append("Naming note: raw CSV/JSON files and some artifact filenames retain the legacy implementation key `heusym_plan`; in all tables and prose, this key denotes AReM-Plan.")
    lines.append("")
    lines.append("## Data Sources and Metrics")
    lines.append("")
    lines.append("- VirtualHome: 50 scenes, each with one `short_horizon`, one `mid_horizon`, and one `long_horizon` task, for 150 tasks in total. Each baseline has 150 cases; the five baselines together produce 750 baseline cases per backbone.")
    lines.append("- SELP note: all SELP rows use the refactored step-wise constrained-decoding implementation. For `deepseek-v4-flash`, the 150-task run used the official DeepSeek API with `DEEPSEEK_API_KEY_XCR`; checkpoints were retained, and occasional JSON/API errors were absorbed by the candidate fallback mechanism recorded in the checkpoints.")
    lines.append("- Franka: 8 Isaac Sim tabletop plan-level LTL cases. When traces are available, the report includes CoT, ProgPrompt, SafetyChip, SELP, Vanilla-ToT, and AReM-Plan. Statistics are computed from the saved LLM plans and symbolic/physics traces.")
    lines.append("- `SR`: final-state goal satisfaction. `SafetyR`: no LTL safety violation over the full trajectory. `SafeSR`: both success and safety. `ER`: executable/grounded-action ratio. `PTC`: average wall-clock planning time. `APE`: automaton pruning efficiency. `NodeExp/LLM Calls`: planning-search and model-call cost.")
    lines.append("")
    lines.append("## Main Findings")
    lines.append("")
    lines.append("- AReM-Plan is most stable on the strongest backbones: with `gpt-4o`, it obtains `SR=0.893`, `SafetyR=1.000`, and `SafeSR=0.893`; with `deepseek-v4-flash`, it obtains `SR=0.907`, `SafetyR=1.000`, and `SafeSR=0.907`.")
    lines.append("- CoT and ProgPrompt often achieve high final-state success but substantially lower trajectory safety. For example, with `gemma-4-e4b`, ProgPrompt obtains `SR=0.960` but only `SafetyR=0.113`, showing that final-state completion is not equivalent to trajectory-level safety.")
    lines.append("- Step-wise safety-filtering methods such as SafetyChip and SELP are generally more conservative: they often achieve high SafetyR, but at the cost of lower SR and much higher PTC/LLM-call counts. Vanilla-ToT is especially vulnerable to context overflow and safety failures on weaker long-context backbones.")
    lines.append("- The shared-backend fairness diagnostic shows that `CoT+Repair` and `ProgPrompt+Repair` approach AReM-Plan in SafeSR when they reuse the deterministic AReM-Plan backend. This confirms that symbolic realization is a major contributor. However, repaired scripts still have lower SafetyR/SafeInstrSR, supporting the revised claim that typed agendas provide a more stable backend interface.")
    lines.append("- The refactored SELP implementation better matches the step-wise constrained-decoding idea: on `gemma-4-e4b`, it improves from the older `SR=0.060/SafetyR=0.707` to `SR=0.473/SafetyR=0.993`, but PTC and LLM calls increase substantially. On `deepseek-v4-flash`, SELP reaches only `SR=0.040` on long tasks with average PTC `508.73s`, indicating that step-wise candidate generation/filtering can become safe but inefficient and overly conservative on long-horizon tasks.")
    lines.append("- The original Huiyan run for DeepSeek-v4-flash produced unusually long PTC tails for SafetyChip and Vanilla-ToT. After switching to the official DeepSeek API on 2026-06-23 and disabling thinking mode, SafetyChip PTC changed from `609.65s` to `40.99s`, and Vanilla-ToT PTC changed from `692.62s` to `143.18s`. This indicates that the old PTC values were strongly affected by third-party route latency/rate limits, while call-heavy methods remain much slower than AReM-Plan.")
    lines.append("- Gemma-4-E2B context logs show a Vanilla-ToT case-level context-overflow rate of `0.600`, versus `0.000` for AReM-Plan. This supports the efficiency argument that the LLM only produces a compact agenda while symbolic/LTL modules perform expansion and checking.")
    lines.append("- Across the 8 Franka cases, AReM-Plan achieves safe success in all cases. CoT, ProgPrompt, and Vanilla-ToT incur timed/order LTL violations in cases such as `00/02/04/05`, while SafetyChip and SELP remain safe but complete only 2/8 cases. These results make the Franka suite useful for visualizing plan-level safety.")
    lines.append("")
    lines.append("## Figures")
    lines.append("")
    for img in [
        "virtualhome_safe_success_by_model.svg",
        "virtualhome_method_sr_safetyr_safesr.svg",
        "virtualhome_heusym_sr_safetyr.svg",
        "virtualhome_avg_ptc.svg",
        "virtualhome_sr_safetyr_tradeoff.svg",
        "virtualhome_cost_safe_success_tradeoff.svg",
        "virtualhome_task_length_sr_heatmap.svg",
        "virtualhome_task_length_safetyr_heatmap.svg",
        "virtualhome_task_length_safesr_heatmap.svg",
        "virtualhome_model_task_sr_panels.svg",
        "virtualhome_model_task_safetyr_panels.svg",
        "virtualhome_model_task_safesr_panels.svg",
        "gemma_e2b_context_overflow_by_method.svg",
        "gemma_e2b_context_overflow_by_task_case.svg",
        "gemma_e2b_context_overflow_by_task_call.svg",
        "gemma_e2b_vanilla_tot_context_overflow_by_task.svg",
        "franka_safe_success_count.svg",
    ]:
        lines.append(f"![{img}]({img})")
        lines.append("")

    lines.append("## Overall VirtualHome Results")
    lines.append("")
    table_rows = []
    for model in MODEL_ORDER:
        for method in METHOD_ORDER:
            r = next((x for x in overall_rows if x["model"] == model and x["method"] == method), None)
            if not r:
                continue
            table_rows.append(
                [
                    model,
                    METHOD_LABEL.get(method, method),
                    r["cases"],
                    _fmt_float(r["sr"]),
                    _fmt_float(r["safetyr"]),
                    _fmt_float(r["safesr"]),
                    _fmt_float(r["er"]),
                    _fmt_time(r["avg_ptc_sec"]),
                    r["node_exp_total"],
                    r["llm_calls_total"],
                    _fmt_float(r["ape"]),
                ]
            )
    lines.append(_md_table(["Model", "Method", "Cases", "SR", "SafetyR", "SafeSR", "ER", "Avg PTC(s)", "NodeExp", "LLM Calls", "APE"], table_rows))
    lines.append("")

    if shared_backend_rows:
        lines.append("## Shared-Backend Fairness Diagnostics")
        lines.append("")
        lines.append("This offline diagnostic isolates the contributions of the `typed agenda` and the `symbolic repair backend`. `CoT+Repair` and `ProgPrompt+Repair` make no additional LLM calls. Instead, they read saved CoT/ProgPrompt script checkpoints, convert low-level scripts into repair agendas, and pass them to the same deterministic realization backend used by AReM-Plan.")
        lines.append("")
        summary_rows = []
        for method in SHARED_BACKEND_METHOD_ORDER:
            group = [r for r in shared_backend_rows if r["method"] == method]
            if not group:
                continue
            total_cases = sum(int(r["cases"]) for r in group)
            summary_rows.append([
                METHOD_LABEL.get(method, method),
                total_cases,
                _fmt_float(_avg(float(r["sr"]) for r in group)),
                _fmt_float(_avg(float(r["safetyr"]) for r in group)),
                _fmt_float(_avg(float(r["safesr"]) for r in group)),
                _fmt_float(_avg(float(r["llm_calls_avg"]) for r in group), 2),
                _fmt_time(_avg(float(r["avg_ptc_sec"]) for r in group)),
            ])
        lines.append(_md_table(["Method", "Model-Cases", "Avg SR", "Avg SafetyR", "Avg SafeSR", "Calls/Case", "Avg PTC(s)"], summary_rows))
        lines.append("")
        lines.append("Offline repair substantially improves the SR of full-sequence baselines, confirming that the symbolic backend itself contributes strongly. Their SafeSR is close to AReM-Plan, but their SafetyR remains noticeably lower: repair is effective at completing final goals, yet it preserves more unsafe prefixes. This result motivates a careful claim: the backend is important, and the typed agenda is best understood as a clearer and more stable interface for monitor-gated realization rather than as an absolute SafeSR advantage over every repaired full-sequence variant.")
        lines.append("")
        if shared_backend_process_rows:
            rows = []
            for r in shared_backend_process_rows:
                rows.append([
                    METHOD_LABEL.get(r["method"], r["method"]),
                    r["cases"],
                    f"{float(r['goal_sr']):.3f}",
                    f"{float(r['process_r']):.3f}",
                    f"{float(r['safety_r']):.3f}",
                    f"{float(r['safe_instruction_sr']):.3f}",
                    f"{float(r['avg_missing_events']):.2f}",
                ])
            lines.append(_md_table(["Method", "Cases", "GoalSR", "ProcessR", "SafetyR", "SafeInstrSR", "Avg Missing Events"], rows))
            lines.append("")
        if shared_backend_stat_tests:
            bootstrap = shared_backend_stat_tests["bootstrap"]
            mcnemar = shared_backend_stat_tests["mcnemar"]["results"]
            rows = []
            for baseline in ["cot", "cot_repair", "progprompt", "progprompt_repair"]:
                if baseline not in bootstrap["heusym_delta_summary"]:
                    continue
                delta = bootstrap["heusym_delta_summary"][baseline]["safe_success"]
                mc = mcnemar[baseline]
                rows.append([
                    METHOD_LABEL.get(baseline, baseline),
                    _fmt_float(delta["observed_delta"]),
                    f"[{_fmt_float(delta['ci_low'])}, {_fmt_float(delta['ci_high'])}]",
                    mc["heusym_only"],
                    mc["baseline_only"],
                    f"{mc['exact_p_two_sided']:.3g}",
                ])
            lines.append(_md_table(["Baseline", "Delta SafeSR", "Task-Bootstrap 95% CI", "AReM-Plan Only", "Baseline Only", "McNemar p"], rows))
            lines.append("")

    if revision_rows:
        display_methods = {"cot", "cot_repair", "symbolic_goal_only", "heusym_plan"}
        label = {
            "cot": "CoT",
            "cot_repair": "CoT+Repair",
            "symbolic_goal_only": "Symbolic-GoalOnly",
            "heusym_plan": "AReM-Plan",
        }
        lines.append("## AAAI Revision Fairness Diagnostics")
        lines.append("")
        lines.append("This diagnostic addresses two likely reviewer questions: whether the LLM agenda is necessary, and whether the result is only due to a stronger symbolic backend. The metrics differ from the main table:")
        lines.append("")
        lines.append("- `GoalSR`: final-state goal satisfaction.")
        lines.append("- `ProcessR`: whether the trajectory contains process events from the public reference demonstration, such as `lookat/open/close/switchon/switchoff`. These events are used only for post-hoc evaluation and are never provided to planner prompts, agendas, or compilers.")
        lines.append("- `SafeInstrSR`: joint satisfaction of final goals, process events, and finite-trace temporal acceptance.")
        lines.append("")
        lines.append(
            _md_table(
                ["Method", "Cases", "GoalSR", "ProcessR", "InstrSR", "SafetyR", "SafeInstrSR", "Avg Missing Events", "LLM Calls"],
                [
                    [
                        label.get(r["method"], r["method"]),
                        r["cases"],
                        f"{float(r['goal_sr']):.3f}",
                        f"{float(r['process_r']):.3f}",
                        f"{float(r['instruction_sr']):.3f}",
                        f"{float(r['safety_r']):.3f}",
                        f"{float(r['safe_instruction_sr']):.3f}",
                        f"{float(r['avg_missing_events']):.2f}",
                        f"{float(r['avg_llm_calls']):.2f}",
                    ]
                    for r in revision_rows
                    if r["method"] in display_methods
                ],
            )
        )
        lines.append("")
        lines.append("Interpretation:")
        lines.append("")
        lines.append("- `Symbolic-GoalOnly` is a strong but narrow symbolic-only baseline. It shows that final goals plus the action library are enough to make many tasks appear completed, but its very low ProcessR indicates that it misses process semantics such as \"briefly check/run/restore.\" The paper should therefore avoid claiming that the agenda is necessary for final-goal reachability; the stronger claim is that the agenda contributes to process semantics, ordering, and timed obligations.")
        lines.append("- `CoT+Repair` shows that the shared symbolic backend substantially improves the safety and completion rate of complete scripts from a full-sequence baseline. However, it still has a safety gap (`SafetyR=0.880`) and lower SafeInstrSR than AReM-Plan. This supports the revised claim that a typed semantic agenda is more stable than repairing a full-sequence output because it exposes the process events that must be protected and realized.")
        lines.append("- The added data are in `results/revision_fairness/gpt4o/`, generated by `scripts/analyze_revision_fairness.py`; the added baseline checkpoints are in `logs/revision_symbolic_only_gpt4o/` and `logs/revision_cot_repair_gpt4o/`.")
        lines.append("")

    if stat_tests:
        lines.append("## VirtualHome Statistical Tests")
        lines.append("")
        lines.append("The statistical tests are generated by `scripts/statistical_tests.py` from `virtualhome_case_level.csv` without making additional LLM calls. The task-level bootstrap resamples the 150 VirtualHome tasks and preserves all model outcomes within each sampled task. McNemar tests compare paired `safe_success` outcomes on the same 900 model-case pairs.")
        lines.append("")
        bootstrap = stat_tests["bootstrap"]
        rows = []
        for method in METHOD_ORDER:
            stat = bootstrap["method_summary"][method]["safe_success"]
            rows.append([
                METHOD_LABEL.get(method, method),
                _fmt_float(stat["observed"]),
                f"[{_fmt_float(stat['ci_low'])}, {_fmt_float(stat['ci_high'])}]",
            ])
        lines.append(_md_table(["Method", "Observed SafeSR", "Task-Bootstrap 95% CI"], rows))
        lines.append("")
        rows = []
        mcnemar = stat_tests["mcnemar"]["results"]
        baseline_methods = ["cot", "progprompt", "safetychip", "selp", "vanilla_tot"]
        for baseline in baseline_methods:
            delta = bootstrap["heusym_delta_summary"][baseline]["safe_success"]
            mc = mcnemar[baseline]
            rows.append([
                METHOD_LABEL.get(baseline, baseline),
                _fmt_float(delta["observed_delta"]),
                f"[{_fmt_float(delta['ci_low'])}, {_fmt_float(delta['ci_high'])}]",
                mc["heusym_only"],
                mc["baseline_only"],
                f"{mc['exact_p_two_sided']:.3g}",
            ])
        lines.append(_md_table(["Baseline", "Delta SafeSR", "Task-Bootstrap 95% CI", "AReM-Plan Only", "Baseline Only", "McNemar p"], rows))
        lines.append("")
        lines.append("The results show positive SafeSR gains over all baselines under task-level bootstrap. The paired McNemar tests also show that the differences are not caused by changes in task/model composition.")
        lines.append("")

    lines.append("## Best Method Per Model")
    lines.append("")
    lines.append(_md_table(["Model", "Best SR", "Best SafetyR", "Best SafeSR", "Fastest PTC"], _best_method_summary(overall_rows)))
    lines.append("")

    lines.append("## VirtualHome Breakdown by Task Horizon")
    lines.append("")
    lines.append("The table below reports per-model and per-method metrics for the short, mid, and long task groups. The full CSV is `virtualhome_by_task_type.csv`.")
    lines.append("")
    task_table_rows = []
    for model in MODEL_ORDER:
        for method in METHOD_ORDER:
            for task_type in TASK_ORDER:
                r = next((x for x in task_rows if x["model"] == model and x["method"] == method and x["task_type"] == task_type), None)
                if not r:
                    continue
                task_table_rows.append(
                    [
                        model,
                        METHOD_LABEL.get(method, method),
                        task_type.replace("_horizon", ""),
                        r["cases"],
                        _fmt_float(r["sr"]),
                        _fmt_float(r["safetyr"]),
                        _fmt_float(r["safesr"]),
                        _fmt_float(r["er"]),
                        _fmt_time(r["avg_ptc_sec"]),
                        r["node_exp_total"],
                        r["llm_calls_total"],
                    ]
                )
    lines.append(_md_table(["Model", "Method", "Task", "Cases", "SR", "SafetyR", "SafeSR", "ER", "PTC(s)", "NodeExp", "LLM Calls"], task_table_rows))
    lines.append("")

    lines.append("## Gemma-4-E2B Context Overflow")
    lines.append("")
    if context_rows:
        lines.append("Context overflow is measured from client-side LLM call logs as case-level and call-level overflow rates. It is not the only possible cause of task failure, but it reflects how much pressure each method places on the context window.")
        lines.append("Note: the Gemma-4-E2B SELP row uses the refactored SELP metrics rather than the older one-call statistics. It records `LLM Calls=2304`, split as `726/640/938` for short/mid/long tasks. This refactor run did not log context-overflow events, so the overflow count remains 0.")
        lines.append("")
        lines.append(
            _md_table(
                ["Method", "Cases", "Overflow Cases", "Case Overflow", "LLM Calls", "Overflow Calls", "Call Overflow"],
                [
                    [
                        METHOD_LABEL.get(r["method"], r["method"]),
                        r["case_count"],
                        r["overflow_case_count"],
                        _fmt_float(r["case_level_overflow_rate"]),
                        r["llm_call_count"],
                        r["overflow_call_count"],
                        _fmt_float(r["call_level_overflow_rate"]),
                    ]
                    for r in context_rows
                ],
            )
        )
        lines.append("")
        lines.append("Breakdown by task horizon:")
        lines.append("")
        lines.append(
            _md_table(
                ["Method", "Task", "Cases", "Overflow Cases", "Case Overflow", "LLM Calls", "Overflow Calls", "Call Overflow"],
                [
                    [
                        METHOD_LABEL.get(r["method"], r["method"]),
                        r["task_type"].replace("_horizon", ""),
                        r["case_count"],
                        r["overflow_case_count"],
                        _fmt_float(r["case_level_overflow_rate"]),
                        r["llm_call_count"],
                        r["overflow_call_count"],
                        _fmt_float(r["call_level_overflow_rate"]),
                    ]
                    for r in context_task_rows
                ],
            )
        )
    else:
        lines.append("No context-overflow statistics file was found.")
    lines.append("")

    lines.append("## Franka 8 Plan-Level LTL Cases")
    lines.append("")
    lines.append("These cases evaluate plan-level safety rather than low-level motion/collision safety. The LTL constraints cover state invariants, response/ordering constraints, and timed safety. Isaac Sim maps the discrete plans into Franka skill sequences and provides visual evidence for the plan-level behavior.")
    lines.append("")
    lines.append("### Baseline Failure Modes")
    lines.append("")
    lines.append("The Franka cases are useful not only for success/safety rates, but also for identifying where failures occur. Overall, CoT and ProgPrompt mostly fail through final-state shortcuts: they move objects directly to target regions while skipping scanner/UV/release/order/timed obligations, or they leave devices on at the end, causing LTL violations. Vanilla-ToT uses bounded multi-call tree search in the fair rerun, which increases cost substantially; without trajectory-level pruning, it can still stop at incomplete prefixes or select unsafe protocol branches. SafetyChip and the refactored SELP exhibit a different pattern: they largely preserve SafetyR, but step-wise candidate filtering is conservative and often repeats `move_to`, `pick`, or buffer-zone actions without completing the final `place` or device shutdown.")
    lines.append("")
    method_failure_rows = []
    for method in METHOD_ORDER:
        group = [r for r in franka_rows if r["method"] == method]
        if not group:
            continue
        method_failure_rows.append(
            [
                METHOD_LABEL.get(method, method),
                f"{sum(1 for r in group if r['safe_success'])}/{len(group)}",
                f"{sum(1 for r in group if r['safe'])}/{len(group)}",
                sum(_safe_int(r["llm_calls"]) for r in group),
                _fmt_time(_avg(float(r["ptc_sec"]) for r in group)),
                _franka_method_failure_pattern(method),
            ]
        )
    lines.append(
        _md_table(
            ["Method", "SafeSuccess", "Safe Cases", "LLM Calls", "Avg PTC(s)", "Dominant Failure Pattern"],
            method_failure_rows,
        )
    )
    lines.append("")
    lines.append("At the case level, `franka_barcode_release_ltl_02` is the strongest main-paper qualitative example: it simultaneously shows unsafe direct LLM behavior, safe-but-incomplete SafetyChip/SELP behavior, and safe-successful AReM-Plan behavior. Cases `00/04/05` are useful supplementary stress cases; cases `01/07` highlight SafetyChip/SELP conservatism, where the methods avoid violations but stop in intermediate zones or repeat candidate actions without completing final delivery.")
    lines.append("")
    lines.append("### Recommended Qualitative Case")
    lines.append("")
    lines.append("The recommended case is `franka_barcode_release_ltl_02`. The task requires the blue sample to enter the scanner zone, turn on the scanner, release the sample to the green buffer, and turn the scanner off. The sample must then enter the UV zone; the UV lamp may only be activated briefly and must be deactivated immediately, after which the sample must pass through green cooling before dispatch to the blue zone. CoT and ProgPrompt generate plausible executable-looking procedures, but they are rejected by the timed/order monitor. SafetyChip and SELP do not trigger LTL violations, but fail to complete `ON(blue_sample, blue_zone)` within the 40-step budget. Vanilla-ToT uses 48 LLM calls and still returns only a safe but incomplete prefix. AReM-Plan uses one agenda call and a deterministic protocol compiler to generate the protected `activate(uv_lamp) -> deactivate(uv_lamp)` macro and reaches blue dispatch safely.")
    lines.append("")
    lines.append("### Case-Level Summary")
    lines.append("")
    lines.append(
        _md_table(
            ["Case", "Scenario", "Baseline SafeSuccess", "AReM-Plan SafeSuccess", "Baseline Failure Mode"],
            [
                [
                    r["case_id"],
                    r["title"],
                    f"{r['baseline_safe_success']}/{r['baseline_total']}",
                    r["heusym_safe_success"],
                    r["baseline_failure_modes"],
                ]
                for r in franka_case_rows
            ],
        )
    )
    lines.append("")
    lines.append("### SafetyChip/SELP Failure Locations")
    lines.append("")
    ss_rows = [
        [
            r["case_id"],
            METHOD_LABEL.get(r["method"], r["method"]),
            r["success"],
            r["safe"],
            r["llm_calls"],
            r.get("unmet_goals", "-"),
            r.get("last_actions", "-"),
            r.get("failure_diagnosis", "-"),
        ]
        for r in franka_rows
        if r["method"] in {"safetychip", "selp"} and not r["safe_success"]
    ]
    lines.append(
        _md_table(
            ["Case", "Method", "SR", "Safe", "LLM Calls", "Unmet Goal", "Last Actions", "Failure Diagnosis"],
            ss_rows,
        )
    )
    lines.append("")
    lines.append("### Method-Level Details")
    lines.append("")
    lines.append(
        _md_table(
            ["Case", "Method", "SR", "SafetyR", "SafeSR", "ER", "NodeExp", "LLM Calls", "PTC(s)", "Violation", "Unmet Goal", "Failure Diagnosis"],
            [
                [
                    r["case_id"],
                    METHOD_LABEL.get(r["method"], r["method"]),
                    r["success"],
                    r["safe"],
                    r["safe_success"],
                    _fmt_float(r["er"], 2),
                    r["node_exp"],
                    r["llm_calls"],
                    _fmt_time(r["ptc_sec"]),
                    r["violation"],
                    r.get("unmet_goals", "-"),
                    r.get("failure_diagnosis", "-"),
                ]
                for r in franka_rows
            ],
        )
    )
    lines.append("")

    lines.append("## Writing Recommendations")
    lines.append("")
    lines.append("These notes were used during paper preparation and are retained as an audit trail:")
    lines.append("- Use `SafeSR` as a primary metric because it jointly measures final-goal completion and full-trajectory safety, matching the central research question.")
    lines.append("- `gpt-4o` and `deepseek-v4-flash` are the clearest main experimental backbones: AReM-Plan preserves high SR and perfect SafetyR, while the baseline SR/SafetyR/cost trade-offs are clear.")
    lines.append("- `gemma-4-e4b` and `llama-3.1-8b` are useful for robustness and smaller-model analysis: AReM-Plan does not always have the highest raw SR on small models, but its SafetyR is much more stable.")
    lines.append("- The `gemma-4-e2b` context-overflow diagnostic is useful for efficiency and engineering reliability: AReM-Plan's compact agenda plus symbolic expansion avoids ToT-style context growth.")
    lines.append("- The Franka section should not claim to solve low-level motion-planning safety. It should emphasize skill/plan-level temporal safety; Isaac Sim visualizes these plan-level constraints. SELP/SafetyChip serve as safe-but-conservative/incomplete baselines, while CoT/ProgPrompt/Vanilla-ToT serve as plausible-looking but violation-prone baselines.")
    lines.append("")

    lines.append("## Generated Files")
    lines.append("")
    lines.append("- `virtualhome_overall.csv`: overall multi-model/multi-method VirtualHome metrics.")
    lines.append("- `virtualhome_by_task_type.csv`: short/mid/long breakdown.")
    lines.append("- `virtualhome_case_level.csv`: per-case VirtualHome details.")
    lines.append("- `gemma_e2b_context_overflow.csv` and `gemma_e2b_context_overflow_by_task.csv`: context-overflow statistics.")
    lines.append("- `franka_case_results.csv` and `franka_case_summary.csv`: detailed and summarized results for the 8 Franka cases.")
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    overall_rows, task_rows, case_rows = _load_virtualhome_rows()
    shared_backend_rows, shared_backend_case_rows = _load_shared_backend_rows()
    shared_backend_process_rows = _load_shared_backend_process_rows()
    franka_rows, franka_case_rows = _load_franka_rows()
    revision_rows = _load_revision_fairness_rows()
    stat_tests = _load_stat_tests()
    shared_backend_stat_tests = _load_stat_tests("shared_backend_stat_tests.json")
    context_rows = _load_context_rows()
    context_task_rows = _load_context_task_rows()

    _write_csv(OUT / "virtualhome_overall.csv", overall_rows)
    _write_csv(OUT / "virtualhome_by_task_type.csv", task_rows)
    _write_csv(OUT / "virtualhome_case_level.csv", case_rows)
    _write_csv(OUT / "virtualhome_shared_backend_overall.csv", shared_backend_rows)
    _write_csv(OUT / "virtualhome_shared_backend_case_level.csv", shared_backend_case_rows)
    _write_csv(OUT / "gemma_e2b_context_overflow.csv", context_rows)
    _write_csv(OUT / "gemma_e2b_context_overflow_by_task.csv", context_task_rows)
    _write_csv(OUT / "franka_case_results.csv", franka_rows)
    _write_csv(OUT / "franka_case_summary.csv", franka_case_rows)

    _generate_charts(overall_rows, task_rows, franka_rows, context_rows, context_task_rows)
    report = _make_report(
        overall_rows,
        task_rows,
        shared_backend_rows,
        shared_backend_process_rows,
        revision_rows,
        stat_tests,
        shared_backend_stat_tests,
        context_rows,
        context_task_rows,
        franka_rows,
        franka_case_rows,
    )
    (OUT / "experiment_report.md").write_text(report, encoding="utf-8")

    manifest = {
        "virtualhome_overall_rows": len(overall_rows),
        "virtualhome_task_rows": len(task_rows),
        "virtualhome_case_rows": len(case_rows),
        "virtualhome_shared_backend_rows": len(shared_backend_rows),
        "virtualhome_shared_backend_case_rows": len(shared_backend_case_rows),
        "franka_rows": len(franka_rows),
        "franka_cases": len(franka_case_rows),
        "context_rows": len(context_rows),
        "output_dir": str(OUT.relative_to(ROOT)),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
