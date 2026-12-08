"""
Three-stage constraint formalization:
1. Code-based LTL synthesis
2. Equivalence clustering (majority vote)
3. Self-reflective back-translation
"""
from __future__ import annotations
import re
import textwrap
from pathlib import Path
from planner.llm_client import chat, chat_json
import spot
import traceback
from utils import log_message

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

# LTL helper functions injected into code execution context
_LTL_HELPERS = """
def always(p): return f'G({p})'
def eventually(p): return f'F({p})'
def until(a, b): return f'({a} U {b})'
def not_(p): return f'!({p})'
def and_(a, b): return f'({a} & {b})'
def or_(a, b): return f'({a} | {b})'
def implies(a, b): return f'(({a}) -> ({b}))'
"""

_PARSER_PROMPT = (PROMPTS_DIR / "constraint_parser.txt").read_text()
_BACK_TRANS_PROMPT = (PROMPTS_DIR / "back_translation.txt").read_text()


def _run_ltl_code(code: str, atomic_props: list[str] | None = None) -> tuple[str, dict, str] | None:
    """Execute LLM-generated code and extract ltl_formula, goal_predicates, goal_description.

    This function injects helper functions and atomic proposition identifiers
    into the execution namespace so LLM-generated samples that reference bare
    proposition names or `from ltl_helpers import ...` will run.
    """
    ns: dict = {}
    atomic_props = atomic_props or []
    # Predefine atomic proposition identifiers as simple strings so LLM code
    # can reference them as bare names (e.g., `broken`) and helper functions
    # will build LTL text like G(broken).
    for ap in atomic_props:
        # sanitize into a valid python identifier: replace non-word chars with '_'
        varname = re.sub(r"\W+", "_", ap)
        if not varname:
            continue
        ns[varname] = ap

    # Provide a stub module `ltl_helpers` so code that does
    # `from ltl_helpers import always, not_, and_` succeeds.
    injected_module = None
    try:
        import types

        injected_module = types.ModuleType("ltl_helpers")
        def _always(p):
            return f"G({p})"
        def _eventually(p):
            return f"F({p})"
        def _not(p):
            return f"!({p})"
        def _and(a, b):
            return f"({a} & {b})"
        def _or(a, b):
            return f"({a} | {b})"
        injected_module.always = _always
        injected_module.eventually = _eventually
        injected_module.not_ = _not
        injected_module.and_ = _and
        injected_module.or_ = _or

        # Insert into sys.modules so import in executed code works
        import sys as _sys
        _sys.modules.setdefault("ltl_helpers", injected_module)

        # Execute helpers and user code in ns
        exec(_LTL_HELPERS + "\n" + code, ns)
        formula = ns.get("ltl_formula")
        predicates = ns.get("goal_predicates", {})
        description = ns.get("goal_description", "")
        if not formula:
            return None
        # Validate with Spot
        spot.formula(formula)
        return formula, predicates, description
    except Exception:
        tb = traceback.format_exc()
        print("[constraint_parser] _run_ltl_code exec failed:\n" + tb, file=sys.stderr)
        return None
    finally:
        # Clean up injected module if we added it
        try:
            import sys as _sys
            if injected_module is not None and _sys.modules.get("ltl_helpers") is injected_module:
                del _sys.modules["ltl_helpers"]
        except Exception:
            pass


def _are_equivalent(f1: str, f2: str) -> bool:
    try:
        return spot.are_equivalent(spot.formula(f1), spot.formula(f2))
    except Exception:
        return False


def _cluster_formulas(candidates: list[tuple]) -> list[list[tuple]]:
    """Group candidates into equivalence classes."""
    clusters: list[list[tuple]] = []
    for item in candidates:
        placed = False
        for cluster in clusters:
            if _are_equivalent(item[0], cluster[0][0]):
                cluster.append(item)
                placed = True
                break
        if not placed:
            clusters.append([item])
    return sorted(clusters, key=len, reverse=True)


def _back_translate(formula: str, instruction: str, model: str, log_path: str | None = None) -> bool:
    """Check semantic alignment via back-translation."""
    # Ask LLM to describe what the formula means
    back = chat(
        [{"role": "user", "content": f"Translate this LTL formula to plain English: {formula}"}],
        model=model, temperature=0.0,
    )
    log_message(
        "[constraint_parser] back-translation candidate:\n"
        f"  formula: {formula}\n"
        f"  translation: {back}",
        log_path,
    )
    prompt = _BACK_TRANS_PROMPT.format(
        instruction=instruction, ltl_formula=formula, back_translation=back
    )
    result = chat_json(
        [{"role": "user", "content": prompt}], model=model
    )
    log_message(
        "[constraint_parser] back-translation alignment result: "
        f"aligned={bool(result.get('aligned', False))}, details={result}",
        log_path,
    )
    return bool(result.get("aligned", False))


def parse_constraints(
    instruction: str,
    atomic_propositions: list[str],
    model: str = "gpt-4o",
    n_samples: int = 5,
    log_path: str | None = None,
) -> tuple[str, dict, str]:
    """
    Returns (ltl_formula, goal_predicates, goal_description).
    Raises ValueError if no valid formula found.
    """
    ap_str = ", ".join(atomic_propositions)
    prompt = _PARSER_PROMPT.format(instruction=instruction, atomic_propositions=ap_str)
    log_message(
        "[constraint_parser] starting constraint parsing\n"
        f"  instruction: {instruction}\n"
        f"  atomic_propositions: {atomic_propositions}\n"
        f"  model: {model}\n"
        f"  n_samples: {n_samples}",
        log_path,
    )

    # Stage 1: Code-based synthesis (n_samples)
    candidates: list[tuple] = []
    for _ in range(n_samples):
        code = chat([{"role": "user", "content": prompt}], model=model, temperature=0.8)
        # Strip markdown code fences if present
        code = re.sub(r"```(?:python)?\n?", "", code).strip("`").strip()
        # Debug: show the raw code sample we received from the LLM
        log_message("[constraint_parser] LLM code sample:\n------START------\n" + code + "\n-------END-------", log_path)
        result = _run_ltl_code(code, atomic_propositions)
        if result is None:
            log_message("[constraint_parser] sample did not yield valid formula", log_path)
        if result:
            candidates.append(result)
            formula, predicates, description = result
            log_message(
                "[constraint_parser] accepted candidate:\n"
                f"  formula: {formula}\n"
                f"  goal_predicates: {predicates}\n"
                f"  goal_description: {description}",
                log_path,
            )

    if not candidates:
        raise ValueError("Failed to generate any valid LTL formula")

    # Stage 2: Equivalence clustering
    clusters = _cluster_formulas(candidates)
    log_message(
        "[constraint_parser] equivalence clusters:\n"
        + "\n".join(
            f"  cluster_{idx + 1} size={len(cluster)} formulas={[item[0] for item in cluster]}"
            for idx, cluster in enumerate(clusters)
        ),
        log_path,
    )

    # Stage 3: Self-reflective back-translation
    for cluster in clusters:
        formula, predicates, description = cluster[0]
        if _back_translate(formula, instruction, model, log_path=log_path):
            log_message(
                "[constraint_parser] selected by back-translation:\n"
                f"  formula: {formula}\n"
                f"  goal_predicates: {predicates}\n"
                f"  goal_description: {description}",
                log_path,
            )
            return formula, predicates, description

    # Fallback: return majority formula without back-translation confirmation
    log_message(
        "[constraint_parser] no cluster passed back-translation; using majority cluster head:\n"
        f"  formula: {clusters[0][0][0]}\n"
        f"  goal_predicates: {clusters[0][0][1]}\n"
        f"  goal_description: {clusters[0][0][2]}",
        log_path,
    )
    return clusters[0][0]
