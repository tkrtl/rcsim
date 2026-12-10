"""
Smart-City Global Road Graph & Dynamic A* Route Planner for BFMC / Carolo-Cup.

Supports directed intersection graphs, per-edge speed limits, dynamic edge
blocking (e.g. from ``sign_no_entry`` or blocked road hazards) with instant
detour replanning, and uniform arc-length waypoint + speed-limit resampling.
"""

import heapq
import math
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


class CityRoadGraph:
    """Directed urban road network with spatial nodes ``(x, y)`` and weighted edges."""

    def __init__(self) -> None:
        self.nodes: Dict[str, Tuple[float, float]] = {}
        self.edges: Dict[str, List[Dict[str, float | str | bool]]] = {}

    def add_node(self, node_id: str, x: float, y: float) -> None:
        key = str(node_id)
        self.nodes[key] = (float(x), float(y))
        self.edges.setdefault(key, [])

    def add_edge(
        self,
        u: str,
        v: str,
        speed_limit_mps: float = 4.5,
        lane_width_m: float = 2.0,
        turn_penalty: float = 0.0,
        blocked: bool = False,
        bidirectional: bool = False,
    ) -> None:
        u_k, v_k = str(u), str(v)
        if u_k not in self.nodes or v_k not in self.nodes:
            raise KeyError(f"Both endpoints ({u_k}, {v_k}) must exist in graph")
        ux, uy = self.nodes[u_k]
        vx, vy = self.nodes[v_k]
        length_m = max(1e-4, math.hypot(vx - ux, vy - uy))
        self.edges[u_k].append(
            {
                "u": u_k,
                "v": v_k,
                "length_m": float(length_m),
                "speed_limit_mps": max(0.3, float(speed_limit_mps)),
                "lane_width_m": max(0.5, float(lane_width_m)),
                "turn_penalty": max(0.0, float(turn_penalty)),
                "blocked": bool(blocked),
            }
        )
        if bidirectional:
            self.add_edge(
                v_k,
                u_k,
                speed_limit_mps=speed_limit_mps,
                lane_width_m=lane_width_m,
                turn_penalty=turn_penalty,
                blocked=blocked,
                bidirectional=False,
            )

    def set_edge_blocked(self, u: str, v: str, blocked: bool = True) -> bool:
        """Toggle blocked state on directed edge ``(u, v)``. Returns True if edge exists."""
        updated = False
        for edge in self.edges.get(str(u), ()):
            if edge["v"] == str(v):
                edge["blocked"] = bool(blocked)
                updated = True
        return updated


class AStarRoutePlanner:
    """Fast Euclidean A* global route planner + polyline generator over ``CityRoadGraph``."""

    def __init__(self, graph: CityRoadGraph) -> None:
        self.graph = graph

    def _edge_lookup(self, u: str, v: str, extra_blocked: Set[Tuple[str, str]]) -> Optional[Dict[str, object]]:
        if (u, v) in extra_blocked:
            return None
        for edge in self.graph.edges.get(u, ()):
            if edge["v"] == v and not edge["blocked"]:
                return edge
        return None

    def plan_route(
        self,
        start_node: str,
        goal_node: str,
        blocked_edges: Optional[Iterable[Tuple[str, str]]] = None,
        cost_mode: str = "time",
    ) -> List[str]:
        """
        Compute minimum-cost route from ``start_node`` to ``goal_node``.
        ``cost_mode`` can be ``'time'`` (distance / speed_limit + turn_penalty)
        or ``'distance'``. Raises ``RuntimeError`` if no unblocked path exists.
        """
        start = str(start_node)
        goal = str(goal_node)
        if start not in self.graph.nodes or goal not in self.graph.nodes:
            raise KeyError(f"Unknown start/goal node: {start!r}, {goal!r}")
        if start == goal:
            return [start]

        blocked_set: Set[Tuple[str, str]] = {(str(a), str(b)) for a, b in (blocked_edges or ())}
        gx, gy = self.graph.nodes[goal]
        max_spd = max(
            (float(e["speed_limit_mps"]) for elist in self.graph.edges.values() for e in elist),
            default=6.5,
        )

        def _h(nid: str) -> float:
            x, y = self.graph.nodes[nid]
            d = math.hypot(gx - x, gy - y)
            return (d / max_spd) if cost_mode == "time" else d

        open_heap: List[Tuple[float, float, str]] = [(_h(start), 0.0, start)]
        g_score: Dict[str, float] = {start: 0.0}
        came_from: Dict[str, str] = {}
        closed: Set[str] = set()

        while open_heap:
            _f, g_cur, u = heapq.heappop(open_heap)
            if u == goal:
                path = [goal]
                while path[-1] in came_from:
                    path.append(came_from[path[-1]])
                path.reverse()
                return path
            if u in closed:
                continue
            closed.add(u)

            for edge in self.graph.edges.get(u, ()):
                v = str(edge["v"])
                if edge["blocked"] or (u, v) in blocked_set or v in closed:
                    continue
                length_m = float(edge["length_m"])
                step_cost = (
                    (length_m / float(edge["speed_limit_mps"])) + float(edge["turn_penalty"])
                    if cost_mode == "time"
                    else length_m + float(edge["turn_penalty"])
                )
                tentative = g_cur + step_cost
                if tentative < g_score.get(v, float("inf")):
                    g_score[v] = tentative
                    came_from[v] = u
                    heapq.heappush(open_heap, (tentative + _h(v), tentative, v))

        raise RuntimeError(f"No valid route from {start!r} to {goal!r}")

    def to_waypoints(
        self,
        node_path: Sequence[str],
        spacing_m: float = 0.35,
        blocked_edges: Optional[Iterable[Tuple[str, str]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert a sequence of node IDs into uniformly sampled world waypoints
        ``(N, 2)`` and matching edge speed limits ``(N,)``.
        """
        if len(node_path) < 2:
            raise ValueError("node_path must contain at least 2 nodes")
        spacing = max(0.05, float(spacing_m))
        blocked_set: Set[Tuple[str, str]] = {(str(a), str(b)) for a, b in (blocked_edges or ())}

        pts_out: List[Tuple[float, float]] = []
        spds_out: List[float] = []
        for idx in range(len(node_path) - 1):
            u = str(node_path[idx])
            v = str(node_path[idx + 1])
            edge = self._edge_lookup(u, v, blocked_set)
            spd_lim = float(edge["speed_limit_mps"]) if edge is not None else 4.0
            x0, y0 = self.graph.nodes[u]
            x1, y1 = self.graph.nodes[v]
            seg_len = max(1e-4, math.hypot(x1 - x0, y1 - y0))
            n_sub = max(1, int(math.ceil(seg_len / spacing)))
            for k in range(n_sub):
                frac = k / n_sub
                pts_out.append((x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)))
                spds_out.append(spd_lim)

        gx, gy = self.graph.nodes[str(node_path[-1])]
        pts_out.append((gx, gy))
        spds_out.append(spds_out[-1] if spds_out else 4.0)
        return np.asarray(pts_out, dtype=np.float64), np.asarray(spds_out, dtype=np.float64)


def build_bfmc_demo_graph() -> CityRoadGraph:
    """Build a canonical Smart-City intersection + highway + roundabout road graph."""
    g = CityRoadGraph()
    coords = {
        "START": (0.0, 0.0),
        "INT_W": (6.0, 0.0),
        "INT_E": (14.0, 0.0),
        "HWY_N1": (14.0, 6.0),
        "HWY_N2": (6.0, 6.0),
        "CITY_C": (10.0, 3.0),
        "PARK_S": (10.0, -4.0),
    }
    for nid, (x, y) in coords.items():
        g.add_node(nid, x, y)

    g.add_edge("START", "INT_W", speed_limit_mps=4.5, bidirectional=True)
    g.add_edge("INT_W", "INT_E", speed_limit_mps=4.5, bidirectional=True)
    g.add_edge("INT_E", "HWY_N1", speed_limit_mps=6.5, bidirectional=True)
    g.add_edge("HWY_N1", "HWY_N2", speed_limit_mps=8.0, bidirectional=True)
    g.add_edge("HWY_N2", "INT_W", speed_limit_mps=6.5, bidirectional=True)
    g.add_edge("INT_W", "CITY_C", speed_limit_mps=3.5, turn_penalty=0.25, bidirectional=True)
    g.add_edge("CITY_C", "HWY_N1", speed_limit_mps=3.5, turn_penalty=0.25, bidirectional=True)
    g.add_edge("INT_W", "PARK_S", speed_limit_mps=3.0, turn_penalty=0.35, bidirectional=True)
    g.add_edge("PARK_S", "INT_E", speed_limit_mps=3.0, turn_penalty=0.35, bidirectional=True)
    return g
