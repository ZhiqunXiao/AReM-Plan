"""
Main LangGraph pipeline for AReM-Plan.
"""
from __future__ import annotations
from typing import Literal
from langgraph.graph import StateGraph, END
from planner.tot_search import (
    PlannerState,
    node_extract_frontier,
    node_llm_expand,
    node_verify_safety,
    node_heuristic_evaluate,
)


def _should_continue(state: PlannerState) -> Literal["expand", "done"]:
    if state.get("goal_reached"):
        return "done"
    if state.get("current_node") is None:
        return "done"
    if state.get("iteration", 0) >= state.get("max_iterations", 50):
        return "done"
    return "expand"


def _increment_iteration(state: PlannerState) -> dict:
    return {"iteration": state.get("iteration", 0) + 1}


def build_graph() -> StateGraph:
    g = StateGraph(PlannerState)
    g.add_node("extract_frontier", node_extract_frontier)
    g.add_node("llm_expand", node_llm_expand)
    g.add_node("verify_safety", node_verify_safety)
    g.add_node("heuristic_evaluate", node_heuristic_evaluate)
    g.add_node("increment", _increment_iteration)

    g.set_entry_point("extract_frontier")
    g.add_conditional_edges("extract_frontier", _should_continue, {
        "expand": "llm_expand",
        "done": END,
    })
    g.add_edge("llm_expand", "verify_safety")
    g.add_edge("verify_safety", "heuristic_evaluate")
    g.add_conditional_edges("heuristic_evaluate", _should_continue, {
        "expand": "increment",
        "done": END,
    })
    g.add_edge("increment", "extract_frontier")
    return g


def run_planner(initial_state: PlannerState) -> PlannerState:
    graph = build_graph().compile()
    return graph.invoke(initial_state)
