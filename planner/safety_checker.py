"""
Formal safety checker using Spot (LTL automaton-based dead-state detection).
"""
from __future__ import annotations
import spot
from buddy import bdd_ithvar, bdd_nithvar, bddfalse


class SafetyChecker:
    """Translates LTL constraints to DBA and checks state transitions."""

    def __init__(self, ltl_formula: str):
        self.formula_str = ltl_formula
        self._aut = spot.translate(ltl_formula, "BA", "deterministic", "complete")
        self._bdd_dict = self._aut.get_dict()
        self._ap_vars: dict[str, int] = {
            str(ap): self._bdd_dict.varnum(spot.formula(str(ap)))
            for ap in self._aut.ap()
        }
        self._dead_states = self._compute_dead_states()
        self._state: int = self._aut.get_init_state_number()

    def _compute_dead_states(self) -> frozenset[int]:
        dead = set()
        for s in range(self._aut.num_states()):
            outgoing = list(self._aut.out(s))
            try:
                accepting = self._aut.state_is_accepting(s)
            except RuntimeError:
                accepting = any(bool(t.acc) for t in outgoing)
            if accepting:
                continue
            if outgoing and all(t.dst == s for t in outgoing):
                dead.add(s)
        return frozenset(dead)

    def _build_letter(self, true_props: set[str]):
        from buddy import bddtrue
        letter = bddtrue
        for ap_name, var_num in self._ap_vars.items():
            if ap_name in true_props:
                letter = letter & bdd_ithvar(var_num)
            else:
                letter = letter & bdd_nithvar(var_num)
        return letter

    def _next_state(self, true_props: set[str]) -> int | None:
        letter = self._build_letter(true_props)
        for t in self._aut.out(self._state):
            if (letter & t.cond).id() != bddfalse.id():
                return t.dst
        return None

    def is_safe(self, true_props: set[str]) -> bool:
        """Check if advancing with true_props stays safe (non-destructive)."""
        next_s = self._next_state(true_props)
        return next_s is not None and next_s not in self._dead_states

    @property
    def current_state(self) -> int:
        return self._state

    def next_state(self, true_props: set[str]) -> int | None:
        return self._next_state(true_props)

    def state_is_dead(self, state_number: int) -> bool:
        return state_number in self._dead_states

    def advance(self, true_props: set[str]) -> "SafetyChecker":
        """Return a new checker advanced by one step."""
        c = SafetyChecker.__new__(SafetyChecker)
        c.formula_str = self.formula_str
        c._aut = self._aut
        c._bdd_dict = self._bdd_dict
        c._ap_vars = self._ap_vars
        c._dead_states = self._dead_states
        next_s = self._next_state(true_props)
        c._state = next_s if next_s is not None else self._state
        return c

    def reset(self):
        self._state = self._aut.get_init_state_number()

    @property
    def known_aps(self) -> set[str]:
        return set(self._ap_vars.keys())
