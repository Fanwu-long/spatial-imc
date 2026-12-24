"""Short-cycle (L<=4) rotation loop enumeration and geodesic residual computation."""
from __future__ import annotations

import numpy as np

from spatial_imc.diagnostics._fold.constants import rot_angle_deg

def enumerate_rotation_loops(
    nodes: list[str],
    adj: dict[str, set[str]],
    r_map: dict[tuple[str, str], np.ndarray],
    *,
    max_len: int = 4,
    max_l4_cycles: int = 2500,
    seed: int = 42,
) -> tuple[float, int, int, dict[tuple[str, str], list[int]]]:
    """Compute exact L=3 triangle residuals and sampled L=4 4-cycle residuals (Zach CVPR 2010)."""
    edge_votes: dict[tuple[str, str], list[int]] = {}
    max_res = 0.0
    n_tot = 0
    n_bad90 = 0

    def _record(cyc: tuple[str, ...], res: float) -> None:
        nonlocal max_res, n_tot, n_bad90
        n_tot += 1
        if res > max_res:
            max_res = res
        b90 = 1 if res > 90.0 else 0
        b140 = 1 if res > 140.0 else 0
        n_bad90 += b90
        k = len(cyc)
        for idx in range(k):
            a, b = cyc[idx], cyc[(idx + 1) % k]
            ek = (a, b) if a < b else (b, a)
            v = edge_votes.setdefault(ek, [0, 0, 0])
            v[0] += 1
            v[1] += b90
            v[2] += b140

    eye = np.eye(3, dtype=np.float64)
    for a in sorted(nodes):
        na = adj.get(a, set())
        for b in sorted(na):
            if b <= a:
                continue
            common = na & adj.get(b, set())
            for c in sorted(common):
                if c <= b:
                    continue
                res = rot_angle_deg(r_map[(a, b)] @ r_map[(b, c)] @ r_map[(c, a)], eye)
                _record((a, b, c), res)

    if max_len >= 4:
        rng = np.random.default_rng(seed)
        edge_list = sorted((u, v) for u in adj for v in adj[u] if u < v)
        seen_l4: set[tuple[str, str, str, str]] = set()
        if edge_list:
            rng.shuffle(edge_list)
            for a, b in edge_list:
                if len(seen_l4) >= max_l4_cycles:
                    break
                nb = adj[b] - {a}
                na = adj[a] - {b}
                if not nb or not na:
                    continue
                nb_l = sorted(nb)
                rng.shuffle(nb_l)
                for c in nb_l[:8]:
                    shared = sorted((adj[c] & na) - {b})
                    for d in shared[:4]:
                        cyc = (a, b, c, d)
                        rots = [cyc[i:] + cyc[:i] for i in range(4)]
                        rev = tuple(reversed(cyc))
                        rots.extend(rev[i:] + rev[:i] for i in range(4))
                        ck = min(rots)
                        if ck in seen_l4:
                            continue
                        seen_l4.add(ck)
                        res = rot_angle_deg(
                            r_map[(a, b)] @ r_map[(b, c)] @ r_map[(c, d)] @ r_map[(d, a)],
                            eye,
                        )
                        _record(cyc, res)
                        if len(seen_l4) >= max_l4_cycles:
                            break
                    if len(seen_l4) >= max_l4_cycles:
                        break

    return round(max_res, 3), n_tot, n_bad90, edge_votes
