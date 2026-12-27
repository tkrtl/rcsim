"""
Smart-City Global Road Graph & Dynamic A* Route Planner for BFMC / Carolo-Cup.

Supports directed intersection graphs, per-edge speed limits, dynamic edge
blocking (e.g. from ``sign_no_entry`` or blocked road hazards) with instant
detour replanning, and uniform arc-length waypoint + speed-limit resampling.
"""

import heapq
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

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


def build_bfmc_track_graph(track: Any) -> CityRoadGraph:
    """
    Build a dynamic urban road graph directly from a ``RaceTrack`` centerline:
    8 evenly spaced main-loop nodes (``N0``..``N7``) plus 2 inner bypass shortcut
    nodes (``BYPASS_A``, ``BYPASS_B``) so blocking any forward main-loop edge on
    ``sign_no_entry`` yields a valid A* detour.
    """
    g = CityRoadGraph()
    cl_raw = getattr(track, "cl_arr", None)
    if cl_raw is None:
        return build_bfmc_demo_graph()
    cl = np.asarray(cl_raw, dtype=np.float64)
    if cl.ndim != 2 or len(cl) < 8 or cl.shape[1] != 2:
        return build_bfmc_demo_graph()

    n_loop = 8
    idx = np.linspace(0, len(cl) - 1, n_loop, endpoint=False, dtype=np.int32)
    loop_ids = [f"N{i}" for i in range(n_loop)]
    for nid, ci in zip(loop_ids, idx):
        g.add_node(nid, float(cl[ci, 0]), float(cl[ci, 1]))

    # Estimate curvature at each node to classify straightaway vs urban curve speed limits
    for i in range(n_loop):
        u = loop_ids[i]
        v = loop_ids[(i + 1) % n_loop]
        ci = int(idx[i])
        p_prev = cl[(ci - 2) % len(cl)]
        p_curr = cl[ci]
        p_next = cl[(ci + 2) % len(cl)]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        n1 = max(1e-6, float(np.linalg.norm(v1)))
        n2 = max(1e-6, float(np.linalg.norm(v2)))
        cos_ang = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
        spd_lim = 6.5 if cos_ang > 0.96 else 4.0
        g.add_edge(u, v, speed_limit_mps=spd_lim, bidirectional=True)

    # Inner bypass shortcut nodes so blocking forward loop edges still yields valid A* detours
    center = np.mean(cl[idx], axis=0)
    bp_a = 0.65 * cl[idx[2]] + 0.35 * center
    bp_b = 0.65 * cl[idx[5]] + 0.35 * center
    g.add_node("BYPASS_A", float(bp_a[0]), float(bp_a[1]))
    g.add_node("BYPASS_B", float(bp_b[0]), float(bp_b[1]))
    for a_end in ("N1", "N2", "N3"):
        g.add_edge(a_end, "BYPASS_A", speed_limit_mps=3.5, turn_penalty=0.30, bidirectional=True)
    for b_end in ("N4", "N5", "N6"):
        g.add_edge(b_end, "BYPASS_B", speed_limit_mps=3.5, turn_penalty=0.30, bidirectional=True)
    g.add_edge("BYPASS_A", "BYPASS_B", speed_limit_mps=3.5, turn_penalty=0.35, bidirectional=True)
    g.add_edge("N0", "BYPASS_A", speed_limit_mps=3.2, turn_penalty=0.45, bidirectional=True)
    g.add_edge("BYPASS_B", "N7", speed_limit_mps=3.2, turn_penalty=0.45, bidirectional=True)
    return g


class LiveCityRouteTracker:
    """Stateful A* route tracker supporting live ``sign_no_entry`` hazard detour replanning."""

    def __init__(
        self,
        graph: CityRoadGraph,
        start_node: str,
        goal_node: str,
        cost_mode: str = "time",
        spacing_m: float = 0.40,
    ) -> None:
        self.graph = graph
        self.planner = AStarRoutePlanner(graph)
        self.start_node = str(start_node)
        self.goal_node = str(goal_node)
        self.cost_mode = str(cost_mode)
        self.spacing_m = max(0.10, float(spacing_m))

        self.blocked_edges: Set[Tuple[str, str]] = set()
        self.node_path: List[str] = self.planner.plan_route(
            self.start_node, self.goal_node, blocked_edges=self.blocked_edges, cost_mode=self.cost_mode
        )
        self.waypoints, self.speed_limits = self.planner.to_waypoints(
            self.node_path, spacing_m=self.spacing_m, blocked_edges=self.blocked_edges
        )
        self.replan_count: int = 0
        self.active_detour: bool = False
        self.last_blocked_edge: Optional[Tuple[str, str]] = None

    @classmethod
    def for_track(cls, track: Any, cost_mode: str = "time") -> "LiveCityRouteTracker":
        graph = build_bfmc_track_graph(track)
        if "N0" in graph.nodes and "N7" in graph.nodes:
            return cls(graph, "N0", "N7", cost_mode=cost_mode)
        keys = list(graph.nodes.keys())
        return cls(graph, keys[0], keys[-1], cost_mode=cost_mode)

    def report_hazard_ahead(
        self,
        x: float,
        y: float,
        heading: float,
        hazard_type: str = "sign_no_entry",
    ) -> bool:
        """
        Block the next directed edge ahead along the active route and replan
        via A*. Returns True if a new detour route was activated.
        """
        _ = hazard_type
        if len(self.node_path) < 2:
            return False

        best_i = 0
        best_d = float("inf")
        for i in range(len(self.node_path) - 1):
            nx, ny = self.graph.nodes[self.node_path[i]]
            d = math.hypot(float(x) - nx, float(y) - ny)
            if d < best_d:
                best_d = d
                best_i = i

        u = self.node_path[best_i]
        v = self.node_path[best_i + 1]
        # Prefer the edge whose endpoint lies in front of the current heading
        vx, vy = self.graph.nodes[v]
        ux, uy = self.graph.nodes[u]
        fwd = math.cos(float(heading)) * (vx - ux) + math.sin(float(heading)) * (vy - uy)
        if fwd < -0.5 and best_i + 2 < len(self.node_path):
            u = self.node_path[best_i + 1]
            v = self.node_path[best_i + 2]

        edge_key = (u, v)
        if edge_key in self.blocked_edges:
            return False

        trial_blocked = set(self.blocked_edges)
        trial_blocked.add(edge_key)
        try:
            new_path = self.planner.plan_route(
                u, self.goal_node, blocked_edges=trial_blocked, cost_mode=self.cost_mode
            )
            if len(new_path) < 2:
                return False
            new_wpts, new_spds = self.planner.to_waypoints(
                new_path, spacing_m=self.spacing_m, blocked_edges=trial_blocked
            )
        except (RuntimeError, ValueError, KeyError):
            return False

        self.blocked_edges = trial_blocked
        self.last_blocked_edge = edge_key
        self.node_path = new_path
        self.waypoints = new_wpts
        self.speed_limits = new_spds
        self.replan_count += 1
        self.active_detour = True
        return True

    def get_guidance(
        self,
        x: float,
        y: float,
        heading: float,
        lookahead_m: float = 2.2,
    ) -> Dict[str, Any]:
        """Compute bounded lookahead heading bias and edge speed limit along active route."""
        if len(self.waypoints) == 0:
            return {
                "steer_bias_rad": 0.0,
                "speed_limit_mps": 4.5,
                "target_xy": (float(x), float(y)),
                "route_nodes": list(self.node_path),
                "replan_count": int(self.replan_count),
                "active_detour": bool(self.active_detour),
            }

        dx = self.waypoints[:, 0] - float(x)
        dy = self.waypoints[:, 1] - float(y)
        idx = int(np.argmin(dx * dx + dy * dy))
        step_ahead = max(1, int(round(max(0.4, float(lookahead_m)) / self.spacing_m)))
        tgt_idx = min(len(self.waypoints) - 1, idx + step_ahead)
        tx, ty = float(self.waypoints[tgt_idx, 0]), float(self.waypoints[tgt_idx, 1])
        spd_lim = float(self.speed_limits[idx]) if idx < len(self.speed_limits) else 4.5

        desired_hdg = math.atan2(ty - float(y), tx - float(x))
        err_rad = (desired_hdg - float(heading) + math.pi) % (2.0 * math.pi) - math.pi
        steer_bias = max(-0.25, min(0.25, 0.35 * err_rad))

        return {
            "steer_bias_rad": float(steer_bias),
            "speed_limit_mps": float(spd_lim),
            "target_xy": (tx, ty),
            "route_nodes": list(self.node_path),
            "replan_count": int(self.replan_count),
            "active_detour": bool(self.active_detour),
        }

    def snapshot(self) -> Dict[str, Any]:
        """Return JSON-serializable routing telemetry summary."""
        return {
            "route_nodes": list(self.node_path),
            "waypoints_count": int(len(self.waypoints)),
            "replan_count": int(self.replan_count),
            "blocked_edges": [[u, v] for u, v in sorted(self.blocked_edges)],
            "active_detour": bool(self.active_detour),
        }
