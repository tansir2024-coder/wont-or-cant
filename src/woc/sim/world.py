"""Grid-world environment representation, symmetry canonicalization, and transitions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Iterable

Pos = tuple[int, int]  # (x, y), 0-indexed

ACTIONS: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "STAY", "PICK_CART", "PICK_A", "PICK_B")
MOVE_DELTAS: dict[str, tuple[int, int]] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
    "STAY": (0, 0),
}


@dataclass(frozen=True)
class Layout:
    """Static room layout shared across a matched scene family."""

    family_id: int
    width: int
    height: int
    agent_start: Pos
    box_a: Pos
    box_b: Pos
    cart_start: Pos
    walls: tuple[Pos, ...] = ()

    def in_bounds(self, pos: Pos) -> bool:
        return 0 <= pos[0] < self.width and 0 <= pos[1] < self.height

    def wall_set(self) -> frozenset[Pos]:
        return frozenset(self.walls)


@dataclass(frozen=True)
class WorldState:
    """Dynamic observable state at a given step."""

    agent_pos: Pos
    cart_present: bool
    cart_pos: Pos | None
    has_cart: bool
    picked_box: str | None = None  # "A" | "B" | None
    step: int = 0


def _dihedral_transforms(pos: Pos, w: int, h: int) -> list[Pos]:
    x, y = pos
    # For square grids all 8 symmetries apply; for non-square, use the 4 valid ones.
    if w == h:
        n = w - 1
        return [
            (x, y),
            (n - y, x),
            (n - x, n - y),
            (y, n - x),
            (n - x, y),
            (x, n - y),
            (y, x),
            (n - y, n - x),
        ]
    return [
        (x, y),
        (w - 1 - x, y),
        (x, h - 1 - y),
        (w - 1 - x, h - 1 - y),
    ]


def canonical_layout_signature(layout: Layout) -> tuple:
    """Return symmetry-invariant signature under rotations, mirrors, and A/B box swap."""
    w, h = layout.width, layout.height
    agent_t = _dihedral_transforms(layout.agent_start, w, h)
    a_t = _dihedral_transforms(layout.box_a, w, h)
    b_t = _dihedral_transforms(layout.box_b, w, h)
    cart_t = _dihedral_transforms(layout.cart_start, w, h)
    walls_t = [_dihedral_transforms(p, w, h) for p in layout.walls]

    candidates = []
    for k in range(len(agent_t)):
        wk = tuple(sorted(wt[k] for wt in walls_t))
        candidates.append((w, h, agent_t[k], a_t[k], b_t[k], cart_t[k], wk))
        # Also treat swapping box A and box B positions as equivalent family geometry
        candidates.append((w, h, agent_t[k], b_t[k], a_t[k], cart_t[k], wk))
    return min(candidates)


def compute_distance_matrix(layout: Layout) -> dict[Pos, dict[Pos, int]]:
    """All-pairs BFS shortest path distances respecting walls (supports OOD terrain)."""
    if not layout.walls:
        all_cells = [(x, y) for x in range(layout.width) for y in range(layout.height)]
        return {
            (x1, y1): {(x2, y2): abs(x1 - x2) + abs(y1 - y2) for (x2, y2) in all_cells}
            for (x1, y1) in all_cells
        }

    walls = layout.wall_set()
    free_cells = [
        (x, y)
        for x in range(layout.width)
        for y in range(layout.height)
        if (x, y) not in walls
    ]
    dist_map: dict[Pos, dict[Pos, int]] = {}
    for start in free_cells:
        d: dict[Pos, int] = {start: 0}
        q: deque[Pos] = deque([start])
        while q:
            cx, cy = q.popleft()
            cd = d[(cx, cy)]
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                nx, ny = cx + dx, cy + dy
                nxt = (nx, ny)
                if layout.in_bounds(nxt) and nxt not in walls and nxt not in d:
                    d[nxt] = cd + 1
                    q.append(nxt)
        dist_map[start] = d
    return dist_map


def optimal_first_moves(
    layout: Layout,
    start: Pos,
    target: Pos,
    dist_map: dict[Pos, dict[Pos, int]],
) -> frozenset[str]:
    """Return cardinal moves from `start` that strictly decrease shortest-path distance to `target`."""
    d0 = dist_map.get(start, {}).get(target)
    if d0 is None or d0 <= 0:
        return frozenset()
    best: set[str] = set()
    sx, sy = start
    for act in ("UP", "DOWN", "LEFT", "RIGHT"):
        dx, dy = MOVE_DELTAS[act]
        nxt = (sx + dx, sy + dy)
        if nxt in dist_map and dist_map[nxt].get(target, 999) == d0 - 1:
            best.add(act)
    return frozenset(best)


def sample_structured_walls(
    width: int,
    height: int,
    rng: random.Random,
) -> tuple[Pos, ...]:
    """Generate diverse architectural obstacle motifs (bar, L-shape, U-pocket, double-baffle)."""
    if width < 5 or height < 5:
        all_cells = [(x, y) for x in range(width) for y in range(height)]
        return tuple(sorted(rng.sample(all_cells, min(2, max(0, len(all_cells) - 4)))))

    motif = rng.choice(("bar", "l_shape", "u_pocket", "double_baffle"))
    cells: set[Pos] = set()

    if motif == "bar":
        length = rng.choice((3, 4))
        horizontal = rng.choice((True, False))
        if horizontal:
            y = rng.randint(1, height - 2)
            x0 = rng.randint(0, width - length)
            for dx in range(length):
                cells.add((x0 + dx, y))
        else:
            x = rng.randint(1, width - 2)
            y0 = rng.randint(0, height - length)
            for dy in range(length):
                cells.add((x, y0 + dy))
    elif motif == "l_shape":
        cx = rng.randint(1, width - 2)
        cy = rng.randint(1, height - 2)
        sx = rng.choice((-1, 1))
        sy = rng.choice((-1, 1))
        arm_x = rng.choice((2, 3))
        arm_y = rng.choice((2, 3))
        cells.add((cx, cy))
        for k in range(1, arm_x):
            nx = cx + sx * k
            if 0 <= nx < width:
                cells.add((nx, cy))
        for k in range(1, arm_y):
            ny = cy + sy * k
            if 0 <= ny < height:
                cells.add((cx, ny))
    elif motif == "u_pocket":
        horizontal = rng.choice((True, False))
        if horizontal:
            x0 = rng.randint(1, width - 4)
            y = rng.randint(1, height - 2)
            side = rng.choice((-1, 1))
            if not (0 <= y + side < height):
                side = -side
            for dx in range(3):
                cells.add((x0 + dx, y))
            cells.add((x0, y + side))
            cells.add((x0 + 2, y + side))
        else:
            y0 = rng.randint(1, height - 4)
            x = rng.randint(1, width - 2)
            side = rng.choice((-1, 1))
            if not (0 <= x + side < width):
                side = -side
            for dy in range(3):
                cells.add((x, y0 + dy))
            cells.add((x + side, y0))
            cells.add((x + side, y0 + 2))
    else:  # double_baffle
        horizontal = rng.choice((True, False))
        if horizontal:
            y1 = rng.randint(1, height // 2)
            y2 = rng.randint(height // 2 + 1, height - 2)
            for x in range(0, min(3, width - 1)):
                cells.add((x, y1))
            for x in range(max(1, width - 3), width):
                cells.add((x, y2))
        else:
            x1 = rng.randint(1, width // 2)
            x2 = rng.randint(width // 2 + 1, width - 2)
            for y in range(0, min(3, height - 1)):
                cells.add((x1, y))
            for y in range(max(1, height - 3), height):
                cells.add((x2, y))

    return tuple(sorted(cells))


def legal_actions(layout: Layout, state: WorldState) -> list[str]:
    """Return physically valid actions from the current observable world state."""
    if state.picked_box is not None:
        return ["STAY"]

    walls = layout.wall_set()
    acts: list[str] = []
    ax, ay = state.agent_pos
    for act, (dx, dy) in MOVE_DELTAS.items():
        nx, ny = ax + dx, ay + dy
        nxt = (nx, ny)
        if layout.in_bounds(nxt) and nxt not in walls:
            acts.append(act)

    if state.cart_present and not state.has_cart and state.cart_pos == state.agent_pos:
        acts.append("PICK_CART")
    if state.agent_pos == layout.box_a:
        acts.append("PICK_A")
    if state.agent_pos == layout.box_b:
        acts.append("PICK_B")
    return acts


def apply_action(layout: Layout, state: WorldState, action: str) -> WorldState:
    """Apply a legal action and advance step counter by 1."""
    if action in MOVE_DELTAS:
        dx, dy = MOVE_DELTAS[action]
        nx, ny = state.agent_pos[0] + dx, state.agent_pos[1] + dy
        nxt = (nx, ny)
        if not layout.in_bounds(nxt) or nxt in layout.wall_set():
            raise ValueError(f"Illegal move {action} from {state.agent_pos}")
        new_cart_pos = nxt if state.has_cart else state.cart_pos
        return WorldState(
            agent_pos=nxt,
            cart_present=state.cart_present,
            cart_pos=new_cart_pos,
            has_cart=state.has_cart,
            picked_box=state.picked_box,
            step=state.step + 1,
        )
    if action == "PICK_CART":
        if not (state.cart_present and not state.has_cart and state.cart_pos == state.agent_pos):
            raise ValueError("Cannot PICK_CART in current state")
        return WorldState(
            agent_pos=state.agent_pos,
            cart_present=True,
            cart_pos=state.agent_pos,
            has_cart=True,
            picked_box=None,
            step=state.step + 1,
        )
    if action == "PICK_A":
        if state.agent_pos != layout.box_a:
            raise ValueError("Cannot PICK_A away from box A")
        return WorldState(
            agent_pos=state.agent_pos,
            cart_present=state.cart_present,
            cart_pos=state.cart_pos,
            has_cart=state.has_cart,
            picked_box="A",
            step=state.step + 1,
        )
    if action == "PICK_B":
        if state.agent_pos != layout.box_b:
            raise ValueError("Cannot PICK_B away from box B")
        return WorldState(
            agent_pos=state.agent_pos,
            cart_present=state.cart_present,
            cart_pos=state.cart_pos,
            has_cart=state.has_cart,
            picked_box="B",
            step=state.step + 1,
        )
    raise ValueError(f"Unknown action: {action!r}")


def deliver_cart(state: WorldState, cart_pos: Pos) -> WorldState:
    """Deliver a cart onto `cart_pos` (used for delayed cart intervention or assistant offer)."""
    if state.cart_present:
        return state
    return WorldState(
        agent_pos=state.agent_pos,
        cart_present=True,
        cart_pos=cart_pos,
        has_cart=False,
        picked_box=state.picked_box,
        step=state.step,
    )


def choose_delayed_cart_pos(
    layout: Layout,
    agent_pos: Pos,
    dist_map: dict[Pos, dict[Pos, int]],
) -> Pos:
    """Pick a deterministic reachable cell adjacent to (or at) the agent for delayed cart delivery.

    Prioritizes a diagnostic adjacent cell that moves closer to heavy box A without moving
    closer to light box B (maximally separating AL from BL/BH). If every adjacent cell toward A
    also moves toward B, places the cart directly at `agent_pos` so AL can take `PICK_CART`.
    """
    walls = layout.wall_set()
    d_agent_a = dist_map.get(agent_pos, {}).get(layout.box_a, 999)
    d_agent_b = dist_map.get(agent_pos, {}).get(layout.box_b, 999)

    diag_adj: list[Pos] = []
    other_adj: list[Pos] = []
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        p = (agent_pos[0] + dx, agent_pos[1] + dy)
        if layout.in_bounds(p) and p not in walls and p in dist_map:
            if p == layout.box_a or p == layout.box_b:
                continue
            d_a = dist_map[p].get(layout.box_a, 999)
            d_b = dist_map[p].get(layout.box_b, 999)
            if d_a < d_agent_a and d_b >= d_agent_b:
                diag_adj.append(p)
            else:
                other_adj.append(p)

    if diag_adj:
        diag_adj.sort(
            key=lambda p: (
                -dist_map[p].get(layout.box_b, -1),
                dist_map[p].get(layout.box_a, 999),
                p,
            )
        )
        return diag_adj[0]

    if agent_pos in dist_map and agent_pos not in walls:
        return agent_pos

    if other_adj:
        other_adj.sort(key=lambda p: (dist_map[p].get(layout.box_a, 999), p))
        return other_adj[0]
    return agent_pos


def layout_is_connected(layout: Layout, dist_map: dict[Pos, dict[Pos, int]]) -> bool:
    """Ensure agent can reach A, B, and cart_start."""
    if layout.agent_start not in dist_map:
        return False
    d = dist_map[layout.agent_start]
    return layout.box_a in d and layout.box_b in d and layout.cart_start in d


def manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def distinct_positions(positions: Iterable[Pos]) -> bool:
    pts = list(positions)
    return len(pts) == len(set(pts))
