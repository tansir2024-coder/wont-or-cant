"""Boltzmann-rational (Naive Utility Calculus) stochastic planner."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping

from woc.sim.world import (
    Layout,
    Pos,
    WorldState,
    apply_action,
    compute_distance_matrix,
    legal_actions,
)


@dataclass(frozen=True)
class PlannerConfig:
    """Parameters trading off preference rewards against movement and lifting costs."""

    beta: float = 5.5
    move_cost: float = 0.50
    bare_lift_cost_low: float = 9.0
    bare_lift_cost_high: float = 0.8
    cart_lift_cost: float = 0.8
    light_lift_cost: float = 0.4
    preferred_reward: float = 9.5
    other_reward: float = 3.0
    pick_cart_cost: float = 0.5

    def __post_init__(self) -> None:
        if self.beta <= 0.0:
            raise ValueError(f"beta must be positive, got {self.beta}")
        if self.move_cost < 0.0:
            raise ValueError(f"move_cost must be non-negative, got {self.move_cost}")
        if self.preferred_reward <= self.other_reward:
            raise ValueError(
                f"preferred_reward ({self.preferred_reward}) must exceed other_reward ({self.other_reward})"
            )

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, float]) -> "PlannerConfig":
        return cls(
            beta=float(cfg.get("beta", cls.beta)),
            move_cost=float(cfg.get("move_cost", cls.move_cost)),
            bare_lift_cost_low=float(cfg.get("bare_lift_cost_low", cls.bare_lift_cost_low)),
            bare_lift_cost_high=float(cfg.get("bare_lift_cost_high", cls.bare_lift_cost_high)),
            cart_lift_cost=float(cfg.get("cart_lift_cost", cls.cart_lift_cost)),
            light_lift_cost=float(cfg.get("light_lift_cost", cls.light_lift_cost)),
            preferred_reward=float(cfg.get("preferred_reward", cls.preferred_reward)),
            other_reward=float(cfg.get("other_reward", cls.other_reward)),
            pick_cart_cost=float(cfg.get("pick_cart_cost", cls.pick_cart_cost)),
        )


def _goal_reward(box: str, hypothesis: str, cfg: PlannerConfig) -> float:
    preferred = hypothesis[0]  # "A" or "B"
    return cfg.preferred_reward if box == preferred else cfg.other_reward


def _lift_cost(box: str, hypothesis: str, has_cart: bool, cfg: PlannerConfig) -> float:
    if box == "B":
        return cfg.light_lift_cost
    # Heavy box A
    if has_cart:
        return cfg.cart_lift_cost
    capability = hypothesis[1]  # "L" or "H"
    return cfg.bare_lift_cost_low if capability == "L" else cfg.bare_lift_cost_high


def optimal_value(
    layout: Layout,
    state: WorldState,
    hypothesis: str,
    cfg: PlannerConfig,
    dist_map: dict[Pos, dict[Pos, int]],
) -> float:
    """Exact optimal continuation utility V*(s; h) under deterministic shortest-path costs."""
    if state.picked_box is not None:
        return 0.0

    d_from_agent = dist_map[state.agent_pos]
    d_a = d_from_agent[layout.box_a]
    d_b = d_from_agent[layout.box_b]

    # Direct paths to A or B with current cart status
    v_direct_a = (
        _goal_reward("A", hypothesis, cfg)
        - cfg.move_cost * d_a
        - _lift_cost("A", hypothesis, state.has_cart, cfg)
    )
    v_direct_b = (
        _goal_reward("B", hypothesis, cfg)
        - cfg.move_cost * d_b
        - _lift_cost("B", hypothesis, state.has_cart, cfg)
    )
    best = max(v_direct_a, v_direct_b)

    # If a cart is on the floor and agent doesn't hold it yet, consider fetching cart first
    if state.cart_present and not state.has_cart and state.cart_pos is not None:
        d_to_cart = d_from_agent[state.cart_pos]
        d_cart_to_a = dist_map[state.cart_pos][layout.box_a]
        d_cart_to_b = dist_map[state.cart_pos][layout.box_b]
        v_via_cart_a = (
            _goal_reward("A", hypothesis, cfg)
            - cfg.move_cost * (d_to_cart + d_cart_to_a)
            - cfg.pick_cart_cost
            - _lift_cost("A", hypothesis, True, cfg)
        )
        v_via_cart_b = (
            _goal_reward("B", hypothesis, cfg)
            - cfg.move_cost * (d_to_cart + d_cart_to_b)
            - cfg.pick_cart_cost
            - _lift_cost("B", hypothesis, True, cfg)
        )
        best = max(best, v_via_cart_a, v_via_cart_b)

    return best


def action_q_values(
    layout: Layout,
    state: WorldState,
    hypothesis: str,
    cfg: PlannerConfig,
    dist_map: dict[Pos, dict[Pos, int]],
) -> dict[str, float]:
    """Compute exact Q*(s, a; h) for all legal actions."""
    q_vals: dict[str, float] = {}
    for act in legal_actions(layout, state):
        if act == "PICK_A":
            q_vals[act] = _goal_reward("A", hypothesis, cfg) - _lift_cost(
                "A", hypothesis, state.has_cart, cfg
            )
        elif act == "PICK_B":
            q_vals[act] = _goal_reward("B", hypothesis, cfg) - _lift_cost(
                "B", hypothesis, state.has_cart, cfg
            )
        elif act == "PICK_CART":
            nxt = apply_action(layout, state, act)
            q_vals[act] = -cfg.pick_cart_cost + optimal_value(layout, nxt, hypothesis, cfg, dist_map)
        else:
            nxt = apply_action(layout, state, act)
            q_vals[act] = -cfg.move_cost + optimal_value(layout, nxt, hypothesis, cfg, dist_map)
    return q_vals


def action_distribution(
    layout: Layout,
    state: WorldState,
    hypothesis: str,
    cfg: PlannerConfig,
    dist_map: dict[Pos, dict[Pos, int]] | None = None,
) -> dict[str, float]:
    """Softmax policy pi(a | s, h) over legal actions."""
    if dist_map is None:
        dist_map = compute_distance_matrix(layout)
    q_vals = action_q_values(layout, state, hypothesis, cfg, dist_map)
    max_q = max(q_vals.values())
    exps = {a: math.exp(cfg.beta * (q - max_q)) for a, q in q_vals.items()}
    total = sum(exps.values())
    return {a: v / total for a, v in exps.items()}


def sample_action(
    layout: Layout,
    state: WorldState,
    hypothesis: str,
    cfg: PlannerConfig,
    rng: random.Random,
    dist_map: dict[Pos, dict[Pos, int]] | None = None,
) -> tuple[str, dict[str, float]]:
    """Sample an action from pi(a | s, h) using deterministic RNG."""
    dist = action_distribution(layout, state, hypothesis, cfg, dist_map=dist_map)
    actions = list(dist.keys())
    probs = [dist[a] for a in actions]
    r = rng.random()
    acc = 0.0
    chosen = actions[-1]
    for act, p in zip(actions, probs):
        acc += p
        if r <= acc:
            chosen = act
            break
    return chosen, dist
