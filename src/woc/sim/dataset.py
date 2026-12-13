"""Matched scene-family generator, rollout engine, and 5-condition dataset builder."""

from __future__ import annotations

from collections import Counter
import json
import math
import random
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from woc.schema import CANONICAL_STATES, validate_prefix_sample
from woc.sim.planner import PlannerConfig, sample_action
from woc.sim.posterior import compute_exact_posterior_trajectory, posterior_entropy
from woc.sim.renderer import StepEvent, render_prefix_text
from woc.sim.world import (
    Layout,
    Pos,
    WorldState,
    apply_action,
    canonical_layout_signature,
    choose_delayed_cart_pos,
    compute_distance_matrix,
    deliver_cart,
    distinct_positions,
    layout_is_connected,
    manhattan,
    optimal_first_moves,
    sample_structured_walls,
)

CART_TIMINGS: tuple[str, ...] = ("none", "start", "delayed")


def sample_unique_layouts(
    count: int,
    *,
    width: int,
    height: int,
    rng: random.Random,
    seen_signatures: set[tuple],
    start_family_id: int = 0,
    num_walls: int = 0,
    min_start_dist: int = 2,
    min_box_separation: int = 0,
    require_disjoint_ab_first_moves: bool = False,
    terrain_mode: str = "random",
    min_detour: int = 0,
) -> list[Layout]:
    """Sample `count` layouts with unique dihedral + box-swap canonical signatures."""
    if terrain_mode not in {"random", "structured"}:
        raise ValueError(f"Unsupported terrain_mode: {terrain_mode!r}")

    layouts: list[Layout] = []
    attempts = 0
    max_attempts = max(count * 1000, 100000)
    all_cells = [(x, y) for x in range(width) for y in range(height)]

    while len(layouts) < count:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Failed to sample {count} unique layouts after {max_attempts} attempts."
            )

        if terrain_mode == "structured":
            walls = sample_structured_walls(width, height, rng)
            wall_set = set(walls)
            free_cells = [c for c in all_cells if c not in wall_set]
            if len(free_cells) < 4:
                continue
            agent_start, box_a, box_b, cart_start = rng.sample(free_cells, 4)
        else:
            chosen = rng.sample(all_cells, 4 + num_walls)
            agent_start, box_a, box_b, cart_start = chosen[:4]
            walls = tuple(sorted(chosen[4:]))

        if not distinct_positions((agent_start, box_a, box_b, cart_start, *walls)):
            continue

        # Fast pre-filters before BFS when no walls exist
        if not walls:
            if manhattan(agent_start, box_a) < min_start_dist or manhattan(agent_start, box_b) < min_start_dist:
                continue
            if min_box_separation > 0 and manhattan(box_a, box_b) < min_box_separation:
                continue

        cand = Layout(
            family_id=start_family_id + len(layouts),
            width=width,
            height=height,
            agent_start=agent_start,
            box_a=box_a,
            box_b=box_b,
            cart_start=cart_start,
            walls=walls,
        )
        dist_map = compute_distance_matrix(cand)
        if not layout_is_connected(cand, dist_map):
            continue

        # Ensure boxes are not trivially adjacent to start on step 1 (gives rich 3-step trajectories)
        d_start = dist_map[agent_start]
        if d_start[box_a] < min_start_dist or d_start[box_b] < min_start_dist:
            continue
        if min_box_separation > 0 and dist_map[box_a][box_b] < min_box_separation:
            continue
        if require_disjoint_ab_first_moves:
            moves_a = optimal_first_moves(cand, agent_start, box_a, dist_map)
            moves_b = optimal_first_moves(cand, agent_start, box_b, dist_map)
            if moves_a & moves_b:
                continue
        if min_detour > 0:
            det_a = d_start[box_a] - manhattan(agent_start, box_a)
            det_b = d_start[box_b] - manhattan(agent_start, box_b)
            if max(det_a, det_b) < min_detour:
                continue

        sig = canonical_layout_signature(cand)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        layouts.append(cand)

    return layouts


def _branch_seed(base_seed: int, family_id: int, true_state: str, stream_tag: str) -> int:
    state_idx = CANONICAL_STATES.index(true_state)
    tag_idx = {"shared_no_cart": 1, "start_cart": 2, "delayed_step3": 3, "none_step3": 4}[stream_tag]
    return base_seed * 1000003 + family_id * 97 + state_idx * 13 + tag_idx


def rollout_family_branches(
    layout: Layout,
    true_state: str,
    cfg: PlannerConfig,
    base_seed: int,
    max_steps: int = 3,
) -> dict[str, list[StepEvent]]:
    """Simulate none/start/delayed branches for (layout, true_state).

    Crucial invariant (SPEC.md):
    `none` and `delayed` share exact identical step-1 and step-2 trajectories and RNG stream.
    Before step 3, `delayed` receives a cart near the agent and branches cleanly.
    """
    dist_map = compute_distance_matrix(layout)

    # 1. Shared prefix (steps 1 and 2) with no cart initially
    rng_shared = random.Random(_branch_seed(base_seed, layout.family_id, true_state, "shared_no_cart"))
    s_cur = WorldState(agent_pos=layout.agent_start, cart_present=False, cart_pos=None, has_cart=False, step=0)
    shared_events: list[StepEvent] = []
    for step_idx in (1, 2):
        act, _ = sample_action(layout, s_cur, true_state, cfg, rng_shared, dist_map=dist_map)
        s_nxt = apply_action(layout, s_cur, act)
        shared_events.append(StepEvent(step=step_idx, state_before=s_cur, action=act, state_after=s_nxt))
        s_cur = s_nxt

    # 2. Branch `none`: step 3 continues without cart
    none_events = list(shared_events)
    if max_steps >= 3:
        rng_none3 = random.Random(_branch_seed(base_seed, layout.family_id, true_state, "none_step3"))
        s_n = shared_events[-1].state_after
        for step_idx in range(3, max_steps + 1):
            act, _ = sample_action(layout, s_n, true_state, cfg, rng_none3, dist_map=dist_map)
            s_nxt = apply_action(layout, s_n, act)
            none_events.append(StepEvent(step=step_idx, state_before=s_n, action=act, state_after=s_nxt))
            s_n = s_nxt

    # 3. Branch `delayed`: deliver cart right before step 3
    delayed_events = list(shared_events)
    if max_steps >= 3:
        rng_del3 = random.Random(_branch_seed(base_seed, layout.family_id, true_state, "delayed_step3"))
        s_before_del = shared_events[-1].state_after
        del_pos = choose_delayed_cart_pos(layout, s_before_del.agent_pos, dist_map)
        s_d = deliver_cart(s_before_del, del_pos)
        for step_idx in range(3, max_steps + 1):
            act, _ = sample_action(layout, s_d, true_state, cfg, rng_del3, dist_map=dist_map)
            s_nxt = apply_action(layout, s_d, act)
            delayed_events.append(
                StepEvent(
                    step=step_idx,
                    state_before=s_d,
                    action=act,
                    state_after=s_nxt,
                    cart_delivered_before_step=(step_idx == 3),
                    delivered_cart_pos=(del_pos if step_idx == 3 else None),
                )
            )
            s_d = s_nxt

    # 4. Branch `start`: cart present at layout.cart_start from step 0
    rng_start = random.Random(_branch_seed(base_seed, layout.family_id, true_state, "start_cart"))
    s_st = WorldState(
        agent_pos=layout.agent_start,
        cart_present=True,
        cart_pos=layout.cart_start,
        has_cart=False,
        step=0,
    )
    start_events: list[StepEvent] = []
    for step_idx in range(1, max_steps + 1):
        act, _ = sample_action(layout, s_st, true_state, cfg, rng_start, dist_map=dist_map)
        s_nxt = apply_action(layout, s_st, act)
        start_events.append(StepEvent(step=step_idx, state_before=s_st, action=act, state_after=s_nxt))
        s_st = s_nxt

    return {"none": none_events, "start": start_events, "delayed": delayed_events}


def _build_prefixes_for_branch(
    layout: Layout,
    true_state: str,
    cart_timing: str,
    events: list[StepEvent],
    *,
    split: str,
    condition: str,
    cfg: PlannerConfig,
    opt_rng: random.Random,
    steps: tuple[int, ...] = (1, 2, 3),
    style: str = "standard",
    dist_map: dict[Pos, dict[Pos, int]] | None = None,
) -> list[dict[str, Any]]:
    if dist_map is None:
        dist_map = compute_distance_matrix(layout)
    posteriors = compute_exact_posterior_trajectory(
        layout=layout,
        states_before=[ev.state_before for ev in events],
        actions=[ev.action for ev in events],
        cfg=cfg,
        dist_map=dist_map,
    )
    d_start = dist_map[layout.agent_start]
    dist_a = d_start[layout.box_a]
    dist_b = d_start[layout.box_b]

    rows: list[dict[str, Any]] = []
    for step_k in steps:
        prefix_events = events[:step_k]
        option_order = list(CANONICAL_STATES)
        opt_rng.shuffle(option_order)
        text = render_prefix_text(
            layout=layout,
            events=prefix_events,
            option_order=option_order,
            cart_at_start=(cart_timing == "start"),
            style=style,
        )
        q_ref = posteriors[step_k - 1]
        row: dict[str, Any] = {
            "sample_id": f"fam{layout.family_id:04d}_{true_state}_{cart_timing}_t{step_k}",
            "family_id": layout.family_id,
            "split": split,
            "condition": condition,
            "cart_timing": cart_timing,
            "step": step_k,
            "true_state": true_state,
            "option_order": option_order,
            "text": text,
            "q_ref": [round(v, 8) for v in q_ref],
            "meta": {
                "dist_to_a": dist_a,
                "dist_to_b": dist_b,
                "entropy": round(posterior_entropy(q_ref), 6),
                "diagnostic_al_near_b": (true_state == "AL" and dist_b < dist_a),
                "picked_box_so_far": prefix_events[-1].state_after.picked_box,
                "agent_pos": list(prefix_events[-1].state_after.agent_pos),
                "cart_delivered_pos": (
                    list(events[2].delivered_cart_pos)
                    if cart_timing == "delayed" and len(events) >= 3 and events[2].delivered_cart_pos
                    else None
                ),
            },
        }
        # Re-normalize after rounding so sum is within 1e-8 of 1.0
        s = sum(row["q_ref"])
        row["q_ref"] = [v / s for v in row["q_ref"]]
        validate_prefix_sample(row)
        rows.append(row)
    return rows


def _entropy_bin(ent: float, num_bins: int = 4) -> int:
    max_ent = math.log(4.0)
    idx = int(min(num_bins - 1, max(0, math.floor((ent / max_ent) * num_bins))))
    return idx


def _choose_random_timing(rng: random.Random, probs: Mapping[str, float]) -> str:
    r = rng.random()
    p_none = float(probs.get("none", 0.75))
    p_start = float(probs.get("start", 0.125))
    if r < p_none:
        return "none"
    if r < p_none + p_start:
        return "start"
    return "delayed"


def build_matched_pool(
    target_rows: list[dict[str, Any]],
    candidate_pool: list[dict[str, Any]],
    rng: random.Random,
    *,
    num_bins: int = 8,
    preserve_order: bool = True,
) -> list[dict[str, Any]]:
    """Sample without replacement from candidate_pool matching (true_state, step, entropy_bin).

    Uses fine entropy binning with nearest-bin fallback so entropy distributions match tightly.
    When `preserve_order=True`, keeps 1-to-1 alignment with already-shuffled `target_rows` so
    any prefix truncation by token budget preserves matched (state, step, entropy) distributions.
    """
    buckets: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    fallback_buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in candidate_pool:
        b_key = (row["true_state"], row["step"], _entropy_bin(row["meta"]["entropy"], num_bins=num_bins))
        buckets.setdefault(b_key, []).append(row)
        f_key = (row["true_state"], row["step"])
        fallback_buckets.setdefault(f_key, []).append(row)

    for lst in buckets.values():
        rng.shuffle(lst)
    for lst in fallback_buckets.values():
        rng.shuffle(lst)

    used_ids: set[str] = set()
    matched: list[dict[str, Any]] = []
    for t_row in target_rows:
        t_state = t_row["true_state"]
        t_step = t_row["step"]
        t_bin = _entropy_bin(t_row["meta"]["entropy"], num_bins=num_bins)

        # Search exact entropy bin first, then expanding nearest-neighbor bins
        bin_order = [t_bin]
        for delta in range(1, num_bins):
            if t_bin - delta >= 0:
                bin_order.append(t_bin - delta)
            if t_bin + delta < num_bins:
                bin_order.append(t_bin + delta)

        picked = None
        for b_idx in bin_order:
            b_key = (t_state, t_step, b_idx)
            while buckets.get(b_key):
                cand = buckets[b_key].pop()
                if cand["sample_id"] not in used_ids:
                    picked = cand
                    break
            if picked is not None:
                break

        if picked is None:
            f_key = (t_state, t_step)
            while fallback_buckets.get(f_key):
                cand = fallback_buckets[f_key].pop()
                if cand["sample_id"] not in used_ids:
                    picked = cand
                    break
        if picked is None:
            raise RuntimeError("Candidate pool exhausted during MS matched-difficulty sampling.")
        used_ids.add(picked["sample_id"])
        copied = dict(picked)
        copied["condition"] = "MS"
        matched.append(copied)

    if not preserve_order:
        rng.shuffle(matched)
    return matched


def compute_ms_alignment_stats(
    is_rows: list[dict[str, Any]],
    ms_rows: list[dict[str, Any]],
    *,
    num_bins: int = 8,
) -> dict[str, Any]:
    """Compute distribution alignment diagnostics between IS and MS (full & truncated prefixes)."""
    def _tv(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], bins: int) -> float:
        n = max(1, min(len(rows_a), len(rows_b)))
        ca = Counter((r["true_state"], r["step"], _entropy_bin(r["meta"]["entropy"], bins)) for r in rows_a[:n])
        cb = Counter((r["true_state"], r["step"], _entropy_bin(r["meta"]["entropy"], bins)) for r in rows_b[:n])
        return sum(abs(ca[k] - cb[k]) for k in set(ca) | set(cb)) / (2.0 * n)

    is_ents = [float(r["meta"]["entropy"]) for r in is_rows]
    ms_ents = [float(r["meta"]["entropy"]) for r in ms_rows]
    stats: dict[str, Any] = {
        "num_bins": num_bins,
        "full_bin4_tv": round(_tv(is_rows, ms_rows, 4), 6),
        f"full_bin{num_bins}_tv": round(_tv(is_rows, ms_rows, num_bins), 6),
        "entropy_mean_is": round(statistics.mean(is_ents), 6) if is_ents else 0.0,
        "entropy_mean_ms": round(statistics.mean(ms_ents), 6) if ms_ents else 0.0,
        "entropy_std_is": round(statistics.stdev(is_ents), 6) if len(is_ents) > 1 else 0.0,
        "entropy_std_ms": round(statistics.stdev(ms_ents), 6) if len(ms_ents) > 1 else 0.0,
        "ms_cart_timings": dict(Counter(r["cart_timing"] for r in ms_rows)),
    }
    for prefix_n in (2000, 4000):
        if len(is_rows) >= prefix_n and len(ms_rows) >= prefix_n:
            stats[f"prefix_{prefix_n}_bin4_tv"] = round(_tv(is_rows, ms_rows, 4), 6)
            stats[f"prefix_{prefix_n}_bin{num_bins}_tv"] = round(_tv(is_rows, ms_rows, num_bins), 6)
            h_diff = statistics.mean(ms_ents[:prefix_n]) - statistics.mean(is_ents[:prefix_n])
            stats[f"prefix_{prefix_n}_entropy_diff"] = round(h_diff, 6)
    return stats


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_dataset(sim_config: Mapping[str, Any], output_root: Path) -> dict[str, Any]:
    """Generate full versioned dataset (pilot, train 5 pools, val, test, and layouts.json)."""
    data_version = str(sim_config.get("data_version", "data-v1-prelim"))
    seed = int(sim_config.get("seed", 17))
    splits_cfg = sim_config["splits"]
    grid_cfg = sim_config["grid"]
    width = int(grid_cfg["width"])
    height = int(grid_cfg["height"])
    steps = tuple(int(s) for s in grid_cfg.get("steps_to_extract", [1, 2, 3]))
    min_start_dist = int(grid_cfg.get("min_start_dist", 2))
    min_box_sep = int(grid_cfg.get("min_box_separation", 0))
    require_disjoint_ab = bool(grid_cfg.get("require_disjoint_ab_first_moves", False))
    planner_cfg = PlannerConfig.from_mapping(sim_config["planner"])
    rand_probs = sim_config.get(
        "random_condition_probs", {"none": 0.75, "start": 0.125, "delayed": 0.125}
    )
    pool_mult = int(sim_config.get("matched_pool_multiplier", 6))
    matched_bins = int(sim_config.get("matched_entropy_bins", 8))
    matched_preserve_order = bool(sim_config.get("matched_preserve_order", True))
    ood_cfg = sim_config.get("ood_terrain", {})

    out_dir = output_root / data_version
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    seen_sigs: set[tuple] = set()

    n_pilot = int(splits_cfg["pilot_families"])
    n_train = int(splits_cfg["train_families"])
    n_val = int(splits_cfg["val_families"])
    n_test = int(splits_cfg["test_families"])

    layout_kwargs = {
        "width": width,
        "height": height,
        "min_start_dist": min_start_dist,
        "min_box_separation": min_box_sep,
        "require_disjoint_ab_first_moves": require_disjoint_ab,
    }
    pilot_layouts = sample_unique_layouts(
        n_pilot, rng=rng, seen_signatures=seen_sigs, start_family_id=0, **layout_kwargs
    )
    train_layouts = sample_unique_layouts(
        n_train, rng=rng, seen_signatures=seen_sigs, start_family_id=n_pilot, **layout_kwargs
    )
    val_layouts = sample_unique_layouts(
        n_val,
        rng=rng,
        seen_signatures=seen_sigs,
        start_family_id=n_pilot + n_train,
        **layout_kwargs,
    )
    test_layouts = sample_unique_layouts(
        n_test,
        rng=rng,
        seen_signatures=seen_sigs,
        start_family_id=n_pilot + n_train + n_val,
        **layout_kwargs,
    )

    def _build_full_family_rows(
        layouts: list[Layout],
        split: str,
        condition: str,
        style: str = "standard",
        opt_seed_offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for lay in layouts:
            dist_map = compute_distance_matrix(lay)
            for st in CANONICAL_STATES:
                branches = rollout_family_branches(lay, st, planner_cfg, base_seed=seed)
                # Ensure `none` and `delayed` share identical option_order for steps 1 and 2
                # so inputs for steps 1 & 2 are byte-for-byte identical across those two branches.
                for timing in CART_TIMINGS:
                    opt_rng = random.Random(
                        seed * 31 + opt_seed_offset + lay.family_id * 101 + CANONICAL_STATES.index(st) * 7
                        + (0 if timing in ("none", "delayed") else 53)
                    )
                    rows.extend(
                        _build_prefixes_for_branch(
                            lay,
                            st,
                            timing,
                            branches[timing],
                            split=split,
                            condition=condition,
                            cfg=planner_cfg,
                            opt_rng=opt_rng,
                            steps=steps,
                            style=style,
                            dist_map=dist_map,
                        )
                    )
        return rows

    # 1. IS (Intervention-balanced Soft) & IH (Intervention-balanced Hard, identical order/inputs)
    is_rows = _build_full_family_rows(train_layouts, split="train", condition="IS")
    rng_shuffle_is = random.Random(seed + 101)
    rng_shuffle_is.shuffle(is_rows)
    ih_rows = [dict(r, condition="IH") for r in is_rows]

    # 2. RS (Random Soft) & RH (Random Hard, identical order/inputs)
    # Match total candidate trajectories per family (12 trajectories/family = 4 states x 3 timings)
    rs_rows: list[dict[str, Any]] = []
    rng_rs = random.Random(seed + 202)
    for lay in train_layouts:
        dist_map = compute_distance_matrix(lay)
        for draw_idx in range(len(CANONICAL_STATES) * len(CART_TIMINGS)):
            st = rng_rs.choice(CANONICAL_STATES)
            timing = _choose_random_timing(rng_rs, rand_probs)
            # Distinct rollout seed per random draw
            branches = rollout_family_branches(lay, st, planner_cfg, base_seed=seed + 1000 + draw_idx)
            opt_rng = random.Random(seed + 5000 + lay.family_id * 37 + draw_idx)
            sub_rows = _build_prefixes_for_branch(
                lay,
                st,
                timing,
                branches[timing],
                split="train",
                condition="RS",
                cfg=planner_cfg,
                opt_rng=opt_rng,
                steps=steps,
                dist_map=dist_map,
            )
            for r in sub_rows:
                r["sample_id"] = f"{r['sample_id']}_r{draw_idx:02d}"
            rs_rows.extend(sub_rows)
    rng_rs.shuffle(rs_rows)
    rh_rows = [dict(r, condition="RH") for r in rs_rows]

    # 3. MS (Matched-difficulty Random Soft from 6x random candidate pool on train layouts)
    ms_candidates: list[dict[str, Any]] = []
    rng_ms = random.Random(seed + 303)
    draws_per_family = len(CANONICAL_STATES) * len(CART_TIMINGS) * pool_mult
    for lay in train_layouts:
        dist_map = compute_distance_matrix(lay)
        for draw_idx in range(draws_per_family):
            st = rng_ms.choice(CANONICAL_STATES)
            timing = _choose_random_timing(rng_ms, rand_probs)
            branches = rollout_family_branches(lay, st, planner_cfg, base_seed=seed + 9000 + draw_idx)
            opt_rng = random.Random(seed + 19000 + lay.family_id * 131 + draw_idx)
            sub_rows = _build_prefixes_for_branch(
                lay,
                st,
                timing,
                branches[timing],
                split="train",
                condition="MS",
                cfg=planner_cfg,
                opt_rng=opt_rng,
                steps=steps,
                dist_map=dist_map,
            )
            for r in sub_rows:
                r["sample_id"] = f"{r['sample_id']}_m{draw_idx:03d}"
            ms_candidates.extend(sub_rows)
    ms_rows = build_matched_pool(
        is_rows,
        ms_candidates,
        rng=random.Random(seed + 404),
        num_bins=matched_bins,
        preserve_order=matched_preserve_order,
    )

    # 4. Pilot, Val, Test, and optional OOD Rewrite (same test layouts, paraphrased logs)
    pilot_rows = _build_full_family_rows(pilot_layouts, split="pilot", condition="eval")
    val_rows = _build_full_family_rows(val_layouts, split="val", condition="eval")
    test_rows = _build_full_family_rows(test_layouts, split="test", condition="eval")
    ood_rewrite_rows = _build_full_family_rows(
        test_layouts, split="ood_rewrite", condition="eval", style="rewrite"
    )

    # OOD Terrain: fresh unseen layouts with obstacle barriers forcing genuine shortest-path detours
    ood_count = int(ood_cfg.get("families", min(n_test, 60)))
    ood_mode = str(ood_cfg.get("mode", "structured"))
    ood_min_detour = int(ood_cfg.get("min_detour", 2 if ood_mode == "structured" else 0))
    ood_num_walls = int(ood_cfg.get("num_walls", 4))
    ood_terrain_layouts = sample_unique_layouts(
        min(n_test, ood_count) if n_test < ood_count else ood_count,
        width=width,
        height=height,
        rng=random.Random(seed + 777),
        seen_signatures=seen_sigs,
        start_family_id=n_pilot + n_train + n_val + n_test,
        num_walls=ood_num_walls,
        min_start_dist=min_start_dist,
        min_box_separation=min_box_sep,
        require_disjoint_ab_first_moves=False,
        terrain_mode=ood_mode,
        min_detour=ood_min_detour,
    )
    ood_terrain_rows = _build_full_family_rows(
        ood_terrain_layouts, split="ood_terrain", condition="eval"
    )

    # Save JSONL files
    _write_jsonl(out_dir / "pilot_eval.jsonl", pilot_rows)
    _write_jsonl(out_dir / "train_IS.jsonl", is_rows)
    _write_jsonl(out_dir / "train_RS.jsonl", rs_rows)
    _write_jsonl(out_dir / "train_IH.jsonl", ih_rows)
    _write_jsonl(out_dir / "train_RH.jsonl", rh_rows)
    _write_jsonl(out_dir / "train_MS.jsonl", ms_rows)
    _write_jsonl(out_dir / "val_eval.jsonl", val_rows)
    _write_jsonl(out_dir / "test_eval.jsonl", test_rows)
    _write_jsonl(out_dir / "ood_rewrite_eval.jsonl", ood_rewrite_rows)
    _write_jsonl(out_dir / "ood_terrain_eval.jsonl", ood_terrain_rows)

    # Save layouts metadata so closed-loop evaluator can reconstruct exact environments
    layouts_payload = {
        "pilot": [asdict(l) for l in pilot_layouts],
        "train": [asdict(l) for l in train_layouts],
        "val": [asdict(l) for l in val_layouts],
        "test": [asdict(l) for l in test_layouts],
        "ood_terrain": [asdict(l) for l in ood_terrain_layouts],
    }
    (out_dir / "layouts.json").write_text(
        json.dumps(layouts_payload, indent=2) + "\n", encoding="utf-8"
    )

    diag_test = sum(1 for r in test_rows if r["meta"]["diagnostic_al_near_b"] and r["step"] == 2 and r["cart_timing"] == "none")
    diag_val = sum(1 for r in val_rows if r["meta"]["diagnostic_al_near_b"] and r["step"] == 2 and r["cart_timing"] == "none")

    ood_detours = []
    for lay in ood_terrain_layouts:
        dm = compute_distance_matrix(lay)
        da = dm[lay.agent_start][lay.box_a] - manhattan(lay.agent_start, lay.box_a)
        db = dm[lay.agent_start][lay.box_b] - manhattan(lay.agent_start, lay.box_b)
        ood_detours.append((da, db))
    ood_stats = {
        "mode": ood_mode,
        "min_detour_cfg": ood_min_detour,
        "detour_any_rate": round(sum(1 for da, db in ood_detours if max(da, db) > 0) / max(1, len(ood_detours)), 4),
        "detour_a_rate": round(sum(1 for da, _ in ood_detours if da > 0) / max(1, len(ood_detours)), 4),
        "detour_b_rate": round(sum(1 for _, db in ood_detours if db > 0) / max(1, len(ood_detours)), 4),
        "mean_max_detour": round(statistics.mean(max(da, db) for da, db in ood_detours), 4) if ood_detours else 0.0,
        "mean_wall_count": round(statistics.mean(len(l.walls) for l in ood_terrain_layouts), 4) if ood_terrain_layouts else 0.0,
    }
    ms_alignment = compute_ms_alignment_stats(is_rows, ms_rows, num_bins=matched_bins)

    manifest = {
        "data_version": data_version,
        "seed": seed,
        "families": {
            "pilot": len(pilot_layouts),
            "train": len(train_layouts),
            "val": len(val_layouts),
            "test": len(test_layouts),
            "ood_terrain": len(ood_terrain_layouts),
        },
        "counts": {
            "pilot_eval": len(pilot_rows),
            "train_IS": len(is_rows),
            "train_RS": len(rs_rows),
            "train_IH": len(ih_rows),
            "train_RH": len(rh_rows),
            "train_MS": len(ms_rows),
            "val_eval": len(val_rows),
            "test_eval": len(test_rows),
            "ood_rewrite_eval": len(ood_rewrite_rows),
            "ood_terrain_eval": len(ood_terrain_rows),
        },
        "val_diagnostic_al_near_b_step2_none": diag_val,
        "test_diagnostic_al_near_b_step2_none": diag_test,
        "ms_alignment": ms_alignment,
        "ood_terrain_stats": ood_stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
