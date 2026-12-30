"""DIMPLOT and Antibody split-interface 2D layouts with sequence ordering and multi-row splitting."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pyligplot.layout_ligplot import (
    _ResidueDrawing,
    _ring_centers_for_bonds,
    compute_scene_metrics,
    flatten_residues_2d,
)
from pyligplot.models import (
    Atom2D,
    Bond2D,
    CDRAnnotation,
    CDRBracket2D,
    CDRLoop,
    ContactSummary,
    DividerLine2D,
    HydrophobicArc2D,
    InteractionLine2D,
    InteractionRecord,
    ResidueKey,
    SASAHalo2D,
    Scene2D,
    TextLabel2D,
)
from pyligplot.structure import LoadedStructure


@dataclass
class _InterfaceSlot:
    """One residue positioned along the top or bottom side of a DIMPLOT/Antibody strip."""

    residue: ResidueKey
    is_explicit: bool  # True -> drawn atom-by-atom; False -> spoked hydrophobic arc
    cdr_loop: CDRLoop | None = None
    drawing: _ResidueDrawing | None = None
    contact_atoms: list[int] | None = None
    width: float = 2.4
    x_center: float = 0.0
    y_anchor: float = 0.0


def _orient_interface_residue(
    drawing: _ResidueDrawing,
    contact_atoms: list[int],
    *,
    side: str,
) -> tuple[float, float, float]:
    """Orient a residue for top (extending +Y upward) or bottom (extending -Y downward).

    Returns (min_x, max_x, height) of the oriented local coordinates relative to anchor (0, 0).
    """
    n = len(drawing.atom_indices)
    if n == 0:
        return -0.5, 0.5, 1.0
    struct_to_local = {s: i for i, s in enumerate(drawing.atom_indices)}
    c_locals = [struct_to_local[s] for s in contact_atoms if s in struct_to_local]
    anchor = c_locals[0] if c_locals else 0
    drawing.anchor_local = anchor

    pts = drawing.local_coords - drawing.local_coords[anchor]
    if n == 1:
        drawing.local_coords = pts
        return -0.45, 0.45, 0.9

    target_ang = math.pi / 2.0 if side == "top" else -math.pi / 2.0
    centroid = pts.mean(axis=0)
    if float(np.linalg.norm(centroid)) < 1e-4:
        centroid = pts[int(np.argmax(np.linalg.norm(pts, axis=1)))]
    cur_ang = math.atan2(centroid[1], centroid[0])
    rot = target_ang - cur_ang
    ca, sa = math.cos(rot), math.sin(rot)
    rmat = np.array([[ca, sa], [-sa, ca]], dtype=float)
    oriented = pts @ rmat

    # Shift slightly so NO atom crosses past the interface divider side
    if side == "top":
        min_y = float(np.min(oriented[:, 1]))
        if min_y < 0.0:
            oriented[:, 1] -= min_y
        height = float(np.max(oriented[:, 1]))
    else:
        max_y = float(np.max(oriented[:, 1]))
        if max_y > 0.0:
            oriented[:, 1] -= max_y
        height = float(-np.min(oriented[:, 1]))

    drawing.local_coords = oriented
    return float(np.min(oriented[:, 0])), float(np.max(oriented[:, 0])), max(height, 1.0)


def _barycenter_order(
    top_res: list[ResidueKey],
    bot_res: list[ResidueKey],
    pair_weights: dict[tuple[ResidueKey, ResidueKey], float],
    *,
    fix_bottom: bool,
    n_sweeps: int = 4,
) -> tuple[list[ResidueKey], list[ResidueKey]]:
    """Order top and bottom residues to minimize cross-interface edge crossings."""
    top = list(top_res)
    bot = list(bot_res)
    if not top or not bot:
        return top, bot

    top_base = {r: i for i, r in enumerate(top)}
    bot_base = {r: i for i, r in enumerate(bot)}

    def _sort_side(
        moving: list[ResidueKey],
        fixed: list[ResidueKey],
        base_idx: dict[ResidueKey, int],
        moving_is_top: bool,
    ) -> list[ResidueKey]:
        f_pos = {r: float(i) for i, r in enumerate(fixed)}
        scored: list[tuple[float, int, ResidueKey]] = []
        for r in moving:
            w_sum = 0.0
            p_sum = 0.0
            for fr, fp in f_pos.items():
                key = (r, fr) if moving_is_top else (fr, r)
                w = pair_weights.get(key, 0.0)
                if w > 0.0:
                    w_sum += w
                    p_sum += w * fp
            bary = (p_sum / w_sum) if w_sum > 0.0 else float(base_idx[r])
            scored.append((bary, base_idx[r], r))
        scored.sort(key=lambda t: (t[0], t[1]))
        return [t[2] for t in scored]

    sweeps = 1 if fix_bottom else n_sweeps
    for _ in range(sweeps):
        top = _sort_side(top, bot, top_base, moving_is_top=True)
        if not fix_bottom:
            bot = _sort_side(bot, top, bot_base, moving_is_top=False)
    return top, bot


def _open_atom_label(
    pos: np.ndarray, bond_angles: list[float], radius: float = 0.23
) -> tuple[float, float]:
    """Place an atom name in the widest open angular sector around the atom sphere."""
    if not bond_angles:
        return float(pos[0] + radius + 0.28), float(pos[1] + radius + 0.20)
    best_ang = 0.0
    best_gap = -1.0
    for k in range(16):
        cand = k * (2 * math.pi / 16)
        gap = min(abs(math.atan2(math.sin(cand - u), math.cos(cand - u))) for u in bond_angles)
        if gap > best_gap:
            best_gap = gap
            best_ang = cand
    return float(pos[0] + math.cos(best_ang) * (radius + 0.30)), float(
        pos[1] + math.sin(best_ang) * (radius + 0.26)
    )


def _minimize_row_crossings(
    top_res: list[ResidueKey],
    bot_res: list[ResidueKey],
    explicit_edges: list[tuple[ResidueKey, ResidueKey]],
    pair_weights: dict[tuple[ResidueKey, ResidueKey], float] | None = None,
) -> list[ResidueKey]:
    """Within-row barycenter sort + 2-opt adjacent swaps to minimize cross-interface H-bond crossings."""
    if len(top_res) <= 1 or len(bot_res) <= 1:
        return list(top_res)
    bot_pos = {r: i for i, r in enumerate(bot_res)}
    top_base = {r: i for i, r in enumerate(top_res)}

    # First sort top_res directly above their within-row bottom partners (explicit edges weighted 10x)
    scored: list[tuple[float, int, ResidueKey]] = []
    for r in top_res:
        w_sum = 0.0
        p_sum = 0.0
        for tr, br in explicit_edges:
            if tr == r and br in bot_pos:
                w_sum += 10.0
                p_sum += 10.0 * bot_pos[br]
        if pair_weights is not None:
            for br, bp in bot_pos.items():
                w = pair_weights.get((r, br), 0.0)
                if w > 0.0:
                    w_sum += w
                    p_sum += w * bp
        bary = (p_sum / w_sum) if w_sum > 0.0 else float(top_base[r])
        scored.append((bary, top_base[r], r))
    scored.sort(key=lambda t: (t[0], t[1]))
    top = [t[2] for t in scored]

    top_set = set(top)
    row_edges = [(tr, br) for tr, br in explicit_edges if tr in top_set and br in bot_pos]
    if len(row_edges) <= 1:
        return top

    def _count_crossings(order: list[ResidueKey]) -> int:
        tp = {r: i for i, r in enumerate(order)}
        c = 0
        for i in range(len(row_edges)):
            t1, b1 = tp[row_edges[i][0]], bot_pos[row_edges[i][1]]
            for j in range(i + 1, len(row_edges)):
                t2, b2 = tp[row_edges[j][0]], bot_pos[row_edges[j][1]]
                if (t1 - t2) * (b1 - b2) < 0:
                    c += 1
        return c

    cur_c = _count_crossings(top)
    if cur_c == 0:
        return top
    for _pass in range(len(top)):
        improved = False
        for i in range(len(top) - 1):
            top[i], top[i + 1] = top[i + 1], top[i]
            nc = _count_crossings(top)
            if nc < cur_c:
                cur_c = nc
                improved = True
            else:
                top[i], top[i + 1] = top[i + 1], top[i]
        if not improved or cur_c == 0:
            break
    return top


def _choose_row_splits(
    bot_ordered: list[ResidueKey],
    top_ordered: list[ResidueKey],
    explicit_edges: list[tuple[ResidueKey, ResidueKey]],
    all_pair_weights: dict[tuple[ResidueKey, ResidueKey], float],
    max_per_row: int,
    cdr_map: dict[ResidueKey, CDRLoop] | None = None,
) -> list[tuple[list[ResidueKey], list[ResidueKey]]]:
    """Split a long interface into balanced rows while preventing cross-row H-bond slashes."""
    if max_per_row < 1:
        raise ValueError(f"max_per_row must be >= 1, got {max_per_row}")

    n_bot = len(bot_ordered)
    n_top = len(top_ordered)
    if n_bot == 0 and n_top == 0:
        return []
    if max(n_bot, n_top) <= max_per_row:
        return [
            (
                _minimize_row_crossings(top_ordered, bot_ordered, explicit_edges, all_pair_weights),
                list(bot_ordered),
            )
        ]

    n_rows = max(2, math.ceil(max(n_bot, n_top) / max_per_row))

    # Handle asymmetric interfaces where n_bot < n_rows by splitting top_ordered directly
    # and placing contacting bottom residues in each row (no empty bottom rows)
    if n_bot < n_rows:
        chunks: list[tuple[list[ResidueKey], list[ResidueKey]]] = []
        step = math.ceil(n_top / n_rows)
        for r in range(n_rows):
            t_slice = top_ordered[r * step : (r + 1) * step]
            if not t_slice:
                continue
            t_set = set(t_slice)
            b_slice = [
                br
                for br in bot_ordered
                if any((tr, br) in all_pair_weights or (tr, br) in explicit_edges for tr in t_set)
            ]
            if not b_slice and r == 0:
                b_slice = list(bot_ordered)
            chunks.append(
                (
                    _minimize_row_crossings(t_slice, b_slice, explicit_edges, all_pair_weights),
                    b_slice,
                )
            )
        return chunks

    # Choose cut indices on bot_ordered that avoid breaking CDR loops or explicit H-bond groups
    bot_idx = {r: i for i, r in enumerate(bot_ordered)}
    top_to_bot_explicit: dict[ResidueKey, list[int]] = {}
    for tr, br in explicit_edges:
        if br in bot_idx:
            top_to_bot_explicit.setdefault(tr, []).append(bot_idx[br])

    cuts = [0]
    for k in range(1, n_rows):
        ideal = round(k * n_bot / n_rows)
        lo = max(cuts[-1] + 1, ideal - 2)
        hi = min(n_bot - (n_rows - k), ideal + 2)
        if lo > hi:
            best_c = min(n_bot - (n_rows - k), cuts[-1] + 1)
        else:
            best_c = ideal
            best_pen = float("inf")
            for c in range(lo, hi + 1):
                pen = 0.25 * abs(c - ideal)
                if cdr_map is not None:
                    l_prev = cdr_map.get(bot_ordered[c - 1], "FR")
                    l_next = cdr_map.get(bot_ordered[c], "FR")
                    if l_prev == l_next and l_prev != "FR":
                        pen += 6.0
                for _tr, b_list in top_to_bot_explicit.items():
                    if any(b < c for b in b_list) and any(b >= c for b in b_list):
                        pen += 10.0
                if pen < best_pen:
                    best_pen = pen
                    best_c = c
        cuts.append(best_c)
    cuts.append(n_bot)

    bot_rows = [bot_ordered[cuts[k] : cuts[k + 1]] for k in range(len(cuts) - 1)]
    bot_row_of: dict[ResidueKey, int] = {}
    for r_i, brs in enumerate(bot_rows):
        for br in brs:
            bot_row_of[br] = r_i

    # Assign each top residue to EVERY row where it has an explicit interaction (prevents cross-row slashes!),
    # or to the single row of its strongest hydrophobic contact if hydrophobic-only.
    top_rows: list[list[ResidueKey]] = [[] for _ in range(len(bot_rows))]
    top_explicit_rows: dict[ResidueKey, set[int]] = {}
    for tr, br in explicit_edges:
        if br in bot_row_of:
            top_explicit_rows.setdefault(tr, set()).add(bot_row_of[br])

    for tr in top_ordered:
        exp_rs = top_explicit_rows.get(tr)
        if exp_rs:
            for r_i in sorted(exp_rs):
                if tr not in top_rows[r_i]:
                    top_rows[r_i].append(tr)
            continue

        row_scores = [0.0] * len(bot_rows)
        for br, r_i in bot_row_of.items():
            w = all_pair_weights.get((tr, br), 0.0)
            if w > 0.0:
                row_scores[r_i] += w
        if max(row_scores) > 0.0:
            best_r = int(np.argmax(row_scores))
        else:
            t_pos = top_ordered.index(tr)
            best_r = min(len(bot_rows) - 1, int(t_pos * len(bot_rows) / max(n_top, 1)))
        top_rows[best_r].append(tr)

    # Re-balance hydrophobic-only top residues if any row significantly exceeds max_per_row
    explicit_top_set = set(top_explicit_rows.keys())
    for r_i in range(len(top_rows)):
        while len(top_rows[r_i]) > max_per_row + 2 and len(top_rows) > 1:
            neighbors = [n_i for n_i in (r_i - 1, r_i + 1) if 0 <= n_i < len(top_rows)]
            tgt = min(neighbors, key=lambda n_i: len(top_rows[n_i]))
            if len(top_rows[tgt]) >= len(top_rows[r_i]) - 1:
                break
            movable = [tr for tr in top_rows[r_i] if tr not in explicit_top_set]
            if not movable:
                break
            chosen = movable[-1] if tgt > r_i else movable[0]
            top_rows[r_i].remove(chosen)
            if tgt > r_i:
                top_rows[tgt].insert(0, chosen)
            else:
                top_rows[tgt].append(chosen)

    return [
        (_minimize_row_crossings(t_r, b_r, explicit_edges, all_pair_weights), b_r)
        for t_r, b_r in zip(top_rows, bot_rows, strict=True)
        if t_r or b_r
    ]


def _rotate_scene_portrait(scene: Scene2D) -> None:
    """Rotate a horizontal split-interface scene 90 degrees into portrait (vertical divider) mode.

    Mapping ``(x, y) -> (-y, x)`` puts Domain 1 / Antigen on the LEFT of the vertical divider
    and Domain 2 / Antibody on the RIGHT. Residue labels are aligned outward (``right`` on left
    side, ``left`` on right side) so horizontal text never overlaps atoms or arcs, and vertical
    CDR brackets sit cleanly to the right of the Antibody residue labels.
    """

    def _rot(x: float, y: float) -> tuple[float, float]:
        return (-y, x)

    scene.sasa_halos = [SASAHalo2D(*_rot(h.x, h.y), h.radius, h.rsa) for h in scene.sasa_halos]
    scene.dividers = [DividerLine2D(*_rot(d.x1, d.y1), *_rot(d.x2, d.y2)) for d in scene.dividers]
    scene.bonds = [
        Bond2D(
            *_rot(b.x1, b.y1),
            *_rot(b.x2, b.y2),
            order=b.order,
            role=b.role,
            width=b.width,
            ring_center=_rot(*b.ring_center) if b.ring_center is not None else None,
        )
        for b in scene.bonds
    ]
    scene.interaction_lines = [
        InteractionLine2D(
            *_rot(ln.x1, ln.y1),
            *_rot(ln.x2, ln.y2),
            kind=ln.kind,
            distance=ln.distance,
            label_pos=_rot(*ln.label_pos) if ln.label_pos is not None else None,
        )
        for ln in scene.interaction_lines
    ]
    scene.hydrophobic_arcs = [
        HydrophobicArc2D(
            *_rot(a.cx, a.cy),
            radius=a.radius,
            angle_deg=(a.angle_deg + 90.0) % 360.0,
            span_deg=a.span_deg,
            n_spokes=a.n_spokes,
            spoke_length=a.spoke_length,
            label=a.label,
            label_x=_rot(a.label_x, a.label_y)[0],
            label_y=_rot(a.label_x, a.label_y)[1],
            role=a.role,
        )
        for a in scene.hydrophobic_arcs
    ]
    scene.atoms = [
        Atom2D(
            *_rot(at.x, at.y),
            radius=at.radius,
            element=at.element,
            atom_name=at.atom_name,
            role=at.role,
            hydrophobic_angles=tuple((ang + 90.0) % 360.0 for ang in at.hydrophobic_angles),
            label_pos=_rot(*at.label_pos) if at.label_pos is not None else None,
        )
        for at in scene.atoms
    ]

    # Track rightmost extent of right-side residue labels per vertical strip for clean CDR bracket clearance
    rotated_labels: list[TextLabel2D] = []
    right_label_max_x: list[tuple[float, float]] = []  # (y, x_right)
    deferred_water_labels: list[tuple[TextLabel2D, float, float, float]] = []  # (lb, rx, ry, w_est)
    for lb in scene.labels:
        rx, ry = _rot(lb.x, lb.y)
        w_est = max(lb.box_w, len(lb.text) * lb.font_size * 0.036)
        if lb.role == "domain1_res":
            new_x = rx - 0.18
            rotated_labels.append(
                TextLabel2D(
                    new_x,
                    ry,
                    text=lb.text,
                    font_size=lb.font_size,
                    role=lb.role,
                    bold=lb.bold,
                    align="right",
                    box_w=w_est,
                    box_h=lb.box_h,
                )
            )
        elif lb.role == "domain2_res" or lb.role.startswith("cdr_"):
            new_x = rx + 0.18
            right_label_max_x.append((ry, new_x + w_est))
            rotated_labels.append(
                TextLabel2D(
                    new_x,
                    ry,
                    text=lb.text,
                    font_size=lb.font_size,
                    role=lb.role,
                    bold=lb.bold,
                    align="left",
                    box_w=w_est,
                    box_h=lb.box_h,
                )
            )
        elif lb.role == "water_res":
            deferred_water_labels.append((lb, rx, ry, w_est))
        else:
            rotated_labels.append(
                TextLabel2D(
                    rx,
                    ry,
                    text=lb.text,
                    font_size=lb.font_size,
                    role=lb.role,
                    bold=lb.bold,
                    align=lb.align,
                    box_w=w_est,
                    box_h=lb.box_h,
                )
            )

    # Re-place portrait water labels directly against ALL rotated atoms, arcs, and labels so zero collisions occur
    if deferred_water_labels:
        port_boxes: list[tuple[float, float, float, float]] = []
        for lb in rotated_labels:
            bw_i = max(lb.box_w, len(lb.text) * lb.font_size * 0.034)
            bh_i = max(lb.box_h, lb.font_size * 0.064)
            if lb.align == "left":
                port_boxes.append((lb.x, lb.y - bh_i * 0.5, lb.x + bw_i, lb.y + bh_i * 0.5))
            elif lb.align == "right":
                port_boxes.append((lb.x - bw_i, lb.y - bh_i * 0.5, lb.x, lb.y + bh_i * 0.5))
            else:
                port_boxes.append(
                    (lb.x - bw_i * 0.5, lb.y - bh_i * 0.5, lb.x + bw_i * 0.5, lb.y + bh_i * 0.5)
                )
        port_arc_mids = [
            (
                a.cx + a.radius * math.cos(math.radians(a.angle_deg)),
                a.cy + a.radius * math.sin(math.radians(a.angle_deg)),
            )
            for a in scene.hydrophobic_arcs
        ]
        water_atoms = [at for at in scene.atoms if at.role == "water"]
        for lb, rx, ry, w_est in deferred_water_labels:
            # Find nearest rotated water sphere as anchor
            if water_atoms:
                wa = min(water_atoms, key=lambda a: math.hypot(a.x - rx, a.y - ry))
                wx_p, wy_p = wa.x, wa.y
            else:
                wx_p, wy_p = rx, ry
            bh = max(lb.box_h, lb.font_size * 0.065)
            cands_p: list[tuple[float, float, str]] = [
                (wx_p, wy_p + 0.58, "center"),
                (wx_p, wy_p - 0.58, "center"),
                (wx_p + 0.42, wy_p + 0.46, "left"),
                (wx_p - 0.42, wy_p + 0.46, "right"),
                (wx_p + 0.42, wy_p - 0.46, "left"),
                (wx_p - 0.42, wy_p - 0.46, "right"),
                (wx_p + 0.46, wy_p, "left"),
                (wx_p - 0.46, wy_p, "right"),
                (wx_p, wy_p + 0.98, "center"),
                (wx_p, wy_p - 0.98, "center"),
            ]
            best_c = cands_p[0]
            best_pen = float("inf")
            for idx_c, (cx, cy, al) in enumerate(cands_p):
                if al == "left":
                    x0, x1 = cx, cx + w_est
                elif al == "right":
                    x0, x1 = cx - w_est, cx
                else:
                    x0, x1 = cx - w_est * 0.5, cx + w_est * 0.5
                y0, y1 = cy - bh * 0.5, cy + bh * 0.5
                pen = 0.05 * idx_c
                for bx0, by0, bx1, by1 in port_boxes:
                    if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
                        pen += 30.0
                for at in scene.atoms:
                    px_c = float(np.clip(at.x, x0, x1))
                    py_c = float(np.clip(at.y, y0, y1))
                    if math.hypot(at.x - px_c, at.y - py_c) < at.radius + 0.08:
                        pen += 45.0
                for amx, amy in port_arc_mids:
                    px_c = float(np.clip(amx, x0, x1))
                    py_c = float(np.clip(amy, y0, y1))
                    if math.hypot(amx - px_c, amy - py_c) < 0.34:
                        pen += 35.0
                if pen < best_pen:
                    best_pen = pen
                    best_c = (cx, cy, al)
                    if pen < 0.2:
                        break
            cx, cy, al = best_c
            if al == "left":
                port_boxes.append((cx, cy - bh * 0.5, cx + w_est, cy + bh * 0.5))
            elif al == "right":
                port_boxes.append((cx - w_est, cy - bh * 0.5, cx, cy + bh * 0.5))
            else:
                port_boxes.append(
                    (cx - w_est * 0.5, cy - bh * 0.5, cx + w_est * 0.5, cy + bh * 0.5)
                )
            rotated_labels.append(
                TextLabel2D(
                    cx,
                    cy,
                    text=lb.text,
                    font_size=lb.font_size,
                    role="water_res",
                    bold=lb.bold,
                    align=al,  # type: ignore[arg-type]
                    box_w=w_est,
                    box_h=bh,
                )
            )
    scene.labels = rotated_labels

    new_brackets: list[CDRBracket2D] = []
    for br in scene.cdr_brackets:
        rx, ry1 = _rot(br.x1, br.y1)
        _, ry2 = _rot(br.x2, br.y1)
        y_lo, y_hi = min(ry1, ry2), max(ry1, ry2)
        # Ensure vertical bracket clears all right-extending Antibody labels in its Y band
        band_max = max(
            (
                xr
                for ly, xr in right_label_max_x
                if y_lo - 0.8 <= ly <= y_hi + 0.8 and rx - 5.0 <= xr <= rx + 4.5
            ),
            default=rx,
        )
        bx = max(rx, band_max + 0.45)
        new_brackets.append(
            CDRBracket2D(
                x1=bx,
                y1=y_lo,
                x2=bx,
                y2=y_hi,
                loop=br.loop,
                label=br.label,
                orientation="vertical",
            )
        )
    scene.cdr_brackets = new_brackets


def build_dimplot_scene(
    structure: LoadedStructure,
    domain1_residues: list[ResidueKey],
    domain2_residues: list[ResidueKey],
    contacts: ContactSummary,
    *,
    mode: str = "dimplot",
    title: str | None = None,
    domain1_label: str = "Domain 1",
    domain2_label: str = "Domain 2",
    sequence_order: bool = False,
    max_per_row: int = 10,
    orientation: str = "landscape",
    cdr_annotations: list[CDRAnnotation] | None = None,
    show_sasa: bool = False,
    show_atom_names: bool = True,
    show_legend: bool = True,
) -> Scene2D:
    """Build a DIMPLOT or Antibody split-interface 2D diagram with multi-row splitting.

    Domain 1 (or Antigen in Antibody mode) is drawn above the horizontal dashed interface;
    Domain 2 (or Antibody H/L in Antibody mode) is drawn below it.
    """
    is_antibody = mode == "antibody"
    cdr_map: dict[ResidueKey, CDRLoop] = {}
    if cdr_annotations:
        for ann in cdr_annotations:
            cdr_map.update(ann.residue_to_loop)

    d1_order = {rk: i for i, rk in enumerate(domain1_residues)}
    d2_order = {rk: i for i, rk in enumerate(domain2_residues)}

    explicit_recs = contacts.explicit_residue_bonds()
    explicit_top: set[ResidueKey] = set()
    explicit_bot: set[ResidueKey] = set()
    explicit_edges: list[tuple[ResidueKey, ResidueKey]] = []
    pair_weights: dict[tuple[ResidueKey, ResidueKey], float] = {}
    top_contact_atoms: dict[ResidueKey, list[int]] = {}
    bot_contact_atoms: dict[ResidueKey, list[int]] = {}

    for rec in explicit_recs:
        explicit_top.add(rec.residue_a)
        explicit_bot.add(rec.residue_b)
        explicit_edges.append((rec.residue_a, rec.residue_b))
        pair_weights[(rec.residue_a, rec.residue_b)] = (
            pair_weights.get((rec.residue_a, rec.residue_b), 0.0) + 10.0
        )
        top_contact_atoms.setdefault(rec.residue_a, []).append(rec.atom_a)
        bot_contact_atoms.setdefault(rec.residue_b, []).append(rec.atom_b)

    # Capture bridging water-linked residues as explicit on both sides and add water-bridge edges
    water_set = set(contacts.waters)
    w_top_links: dict[ResidueKey, list[InteractionRecord]] = {}
    w_bot_links: dict[ResidueKey, list[InteractionRecord]] = {}
    for wrec in contacts.water_hbonds:
        if wrec.residue_b in water_set and wrec.residue_a in d1_order:
            w_top_links.setdefault(wrec.residue_b, []).append(wrec)
            explicit_top.add(wrec.residue_a)
            top_contact_atoms.setdefault(wrec.residue_a, []).append(wrec.atom_a)
        elif wrec.residue_a in water_set and wrec.residue_b in d2_order:
            w_bot_links.setdefault(wrec.residue_a, []).append(wrec)
            explicit_bot.add(wrec.residue_b)
            bot_contact_atoms.setdefault(wrec.residue_b, []).append(wrec.atom_b)
    for w_rk in water_set:
        for tl in w_top_links.get(w_rk, []):
            for bl in w_bot_links.get(w_rk, []):
                explicit_edges.append((tl.residue_a, bl.residue_b))
                pair_weights[(tl.residue_a, bl.residue_b)] = (
                    pair_weights.get((tl.residue_a, bl.residue_b), 0.0) + 6.0
                )

    # Hydrophobic contacts across the interface
    hydro_top: set[ResidueKey] = set()
    hydro_bot: set[ResidueKey] = set()
    top_atom_hydro: set[int] = set()
    bot_atom_hydro: set[int] = set()
    for hrec in contacts.hydrophobic:
        hydro_top.add(hrec.residue_a)
        hydro_bot.add(hrec.residue_b)
        top_atom_hydro.add(hrec.atom_a)
        bot_atom_hydro.add(hrec.atom_b)
        pair_weights[(hrec.residue_a, hrec.residue_b)] = (
            pair_weights.get((hrec.residue_a, hrec.residue_b), 0.0) + 1.0
        )

    all_top = sorted(explicit_top | hydro_top, key=lambda r: d1_order.get(r, 10**9))
    all_bot = sorted(explicit_bot | hydro_bot, key=lambda r: d2_order.get(r, 10**9))

    fix_bottom = is_antibody or sequence_order
    top_ordered, bot_ordered = _barycenter_order(
        all_top, all_bot, pair_weights, fix_bottom=fix_bottom
    )

    rows = _choose_row_splits(
        bot_ordered,
        top_ordered,
        explicit_edges,
        pair_weights,
        max_per_row=max_per_row,
        cdr_map=cdr_map if is_antibody else None,
    )

    scene = Scene2D(
        mode="antibody" if is_antibody else "dimplot",
        title=title or f"{structure.name} : {domain1_label} vs {domain2_label}",
        show_legend=show_legend,
        show_sasa_legend=show_sasa and structure.sasa_rsa is not None,
        warnings=list(structure.warnings),
    )

    if not rows:
        scene.warnings.append("No interface contacts found between the selected domains.")
        scene.metrics = compute_scene_metrics(scene, contacts, n_rows=0)
        scene.normalize_bounds(margin=1.4, legend_height=2.2 if show_legend else 0.0)
        return scene

    elems = np.char.upper(structure.atoms.element.astype(str))
    atom_names = np.char.strip(structure.atoms.atom_name.astype(str))
    # Key drawn atom coordinates by (row_idx, struct_atom_idx) so repeated residues never cross rows
    row_atom_pos_2d: dict[tuple[int, int], np.ndarray] = {}
    top_row_sets: list[set[ResidueKey]] = [set(t_list) for t_list, _ in rows]
    bot_row_sets: list[set[ResidueKey]] = [set(b_list) for _, b_list in rows]

    # Count occurrences across rows to append '*' on repeated multi-row bridging residues
    top_occ_count: dict[ResidueKey, int] = {}
    bot_occ_count: dict[ResidueKey, int] = {}
    for t_list, b_list in rows:
        for rk in t_list:
            top_occ_count[rk] = top_occ_count.get(rk, 0) + 1
        for rk in b_list:
            bot_occ_count[rk] = bot_occ_count.get(rk, 0) + 1

    def _slot_role(side: str, cdr_loop: CDRLoop | None) -> str:
        if side == "bottom" and is_antibody:
            return f"cdr_{cdr_loop or 'FR'}"
        return "domain1" if side == "top" else "domain2"

    def _label_role(side: str, cdr_loop: CDRLoop | None) -> str:
        if side == "bottom" and is_antibody:
            return f"cdr_{cdr_loop or 'FR'}"
        return "domain1_res" if side == "top" else "domain2_res"

    row_top_slots: list[list[_InterfaceSlot]] = []
    row_bot_slots: list[list[_InterfaceSlot]] = []
    row_top_heights: list[float] = []
    row_bot_heights: list[float] = []

    for _r_idx, (t_res_list, b_res_list) in enumerate(rows):
        t_slots: list[_InterfaceSlot] = []
        b_slots: list[_InterfaceSlot] = []
        max_th = 2.6
        max_bh = 2.6

        for rk in t_res_list:
            lbl_len = len(rk.label()) + (1 if top_occ_count.get(rk, 1) > 1 else 0)
            is_exp = rk in explicit_top
            if is_exp:
                draw, _, _ = flatten_residues_2d(
                    structure,
                    [rk],
                    target_bond_len=1.08,
                    max_atoms=26,
                    anchor_struct_atoms=set(top_contact_atoms.get(rk, [])),
                    preserve_3d_orientation=False,
                )
                mn_x, mx_x, h = _orient_interface_residue(
                    draw, top_contact_atoms.get(rk, []), side="top"
                )
                w = max(2.6, (mx_x - mn_x) + 1.45, lbl_len * 0.26 + 0.9)
                max_th = max(max_th, h + 2.0)
                t_slots.append(
                    _InterfaceSlot(rk, True, None, draw, top_contact_atoms.get(rk, []), width=w)
                )
            else:
                w = max(2.35, lbl_len * 0.26 + 0.9)
                t_slots.append(_InterfaceSlot(rk, False, None, None, None, width=w))

        for rk in b_res_list:
            lbl_len = len(rk.label()) + (1 if bot_occ_count.get(rk, 1) > 1 else 0)
            is_exp = rk in explicit_bot
            loop = cdr_map.get(rk, "FR") if is_antibody else None
            if is_exp:
                draw, _, _ = flatten_residues_2d(
                    structure,
                    [rk],
                    target_bond_len=1.08,
                    max_atoms=26,
                    anchor_struct_atoms=set(bot_contact_atoms.get(rk, [])),
                    preserve_3d_orientation=False,
                )
                mn_x, mx_x, h = _orient_interface_residue(
                    draw, bot_contact_atoms.get(rk, []), side="bottom"
                )
                w = max(2.6, (mx_x - mn_x) + 1.45, lbl_len * 0.26 + 0.9)
                max_bh = max(max_bh, h + 2.2)
                b_slots.append(
                    _InterfaceSlot(rk, True, loop, draw, bot_contact_atoms.get(rk, []), width=w)
                )
            else:
                w = max(2.35, lbl_len * 0.26 + 0.9)
                b_slots.append(_InterfaceSlot(rk, False, loop, None, None, width=w))

        row_top_slots.append(t_slots)
        row_bot_slots.append(b_slots)
        row_top_heights.append(max_th)
        row_bot_heights.append(max_bh + (1.2 if is_antibody else 0.0))

    cursor_y = 0.0
    # Portrait mode rotates rows into side-by-side columns where horizontal residue + CDR labels need wider gutters
    row_gutter = (7.4 if is_antibody else 5.2) if orientation == "portrait" else 1.8

    for r_idx in range(len(rows)):
        th = row_top_heights[r_idx]
        bh = row_bot_heights[r_idx]
        if r_idx > 0:
            cursor_y -= th + row_gutter
        div_y = cursor_y
        cursor_y -= bh

        t_slots = row_top_slots[r_idx]
        b_slots = row_bot_slots[r_idx]

        def _assign_x(slots: list[_InterfaceSlot], total_target_w: float) -> tuple[float, float]:
            if not slots:
                return 0.0, 0.0
            raw_w = sum(s.width for s in slots)
            extra = max(0.0, total_target_w - raw_w) / max(len(slots), 1)
            x = -0.5 * (raw_w + extra * len(slots))
            for s in slots:
                sw = s.width + extra
                s.x_center = x + 0.5 * sw
                x += sw
            return slots[0].x_center - slots[0].width * 0.5, slots[-1].x_center + slots[
                -1
            ].width * 0.5

        w_top = sum(s.width for s in t_slots)
        w_bot = sum(s.width for s in b_slots)
        row_w = max(w_top, w_bot, 6.0)
        tx0, tx1 = _assign_x(t_slots, row_w)
        bx0, bx1 = _assign_x(b_slots, row_w)
        rx0 = min(tx0, bx0) - 0.6
        rx1 = max(tx1, bx1) + 0.6

        scene.dividers.append(DividerLine2D(rx0, div_y, rx1, div_y))

        # Place top residues (above div_y)
        for s in t_slots:
            lbl = s.residue.label() + ("*" if top_occ_count.get(s.residue, 1) > 1 else "")
            if s.is_explicit and s.drawing is not None:
                mid_x = 0.5 * (
                    float(np.min(s.drawing.local_coords[:, 0]))
                    + float(np.max(s.drawing.local_coords[:, 0]))
                )
                s.drawing.world_offset = np.array([s.x_center - mid_x, div_y + 1.15], dtype=float)
                wc = s.drawing.world_coords()
                for li, s_idx in enumerate(s.drawing.atom_indices):
                    row_atom_pos_2d[(r_idx, s_idx)] = wc[li]
                rings = _ring_centers_for_bonds(wc, s.drawing.bonds)
                b_role = _slot_role("top", None)
                b_dirs: dict[int, list[float]] = {}
                for li, lj, order, _k in s.drawing.bonds:
                    p1, p2 = wc[li], wc[lj]
                    b_dirs.setdefault(li, []).append(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
                    b_dirs.setdefault(lj, []).append(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                    scene.bonds.append(
                        Bond2D(
                            float(p1[0]),
                            float(p1[1]),
                            float(p2[0]),
                            float(p2[1]),
                            order=order,
                            role=b_role,  # type: ignore[arg-type]
                            width=1.25,
                            ring_center=rings.get((min(li, lj), max(li, lj))),
                        )
                    )
                for li, s_idx in enumerate(s.drawing.atom_indices):
                    pos = wc[li]
                    if show_sasa and structure.sasa_rsa is not None:
                        rsa = float(structure.sasa_rsa[s_idx])
                        if rsa > 0.05:
                            scene.sasa_halos.append(
                                SASAHalo2D(float(pos[0]), float(pos[1]), 0.34 + 0.28 * rsa, rsa)
                            )
                    spokes = (270.0,) if s_idx in top_atom_hydro else ()
                    lpos = (
                        _open_atom_label(pos, b_dirs.get(li, []), 0.23) if show_atom_names else None
                    )
                    scene.atoms.append(
                        Atom2D(
                            float(pos[0]),
                            float(pos[1]),
                            0.23,
                            str(elems[s_idx]),
                            str(atom_names[s_idx]),
                            role="nonligand",
                            hydrophobic_angles=spokes,
                            label_pos=lpos,
                        )
                    )
                top_y = float(np.max(wc[:, 1])) + 0.72
                scene.labels.append(
                    TextLabel2D(
                        s.x_center,
                        top_y,
                        lbl,
                        font_size=8.8,
                        role=_label_role("top", None),  # type: ignore[arg-type]
                        bold=True,
                        box_w=len(lbl) * 0.26,
                        box_h=0.46,
                    )
                )
            else:
                ay = div_y + 1.48
                scene.hydrophobic_arcs.append(
                    HydrophobicArc2D(
                        cx=s.x_center,
                        cy=ay,
                        radius=0.72,
                        angle_deg=270.0,
                        span_deg=116.0,
                        n_spokes=11,
                        spoke_length=0.34,
                        label=lbl,
                        label_x=s.x_center,
                        label_y=ay + 0.56,
                        role=_slot_role("top", None),  # type: ignore[arg-type]
                    )
                )
                scene.labels.append(
                    TextLabel2D(
                        s.x_center,
                        ay + 0.56,
                        lbl,
                        font_size=8.6,
                        role=_label_role("top", None),  # type: ignore[arg-type]
                        bold=True,
                        box_w=len(lbl) * 0.25,
                        box_h=0.45,
                    )
                )

        # Place bottom residues (below div_y)
        for s in b_slots:
            lbl = s.residue.label() + ("*" if bot_occ_count.get(s.residue, 1) > 1 else "")
            if s.is_explicit and s.drawing is not None:
                mid_x = 0.5 * (
                    float(np.min(s.drawing.local_coords[:, 0]))
                    + float(np.max(s.drawing.local_coords[:, 0]))
                )
                s.drawing.world_offset = np.array([s.x_center - mid_x, div_y - 1.15], dtype=float)
                wc = s.drawing.world_coords()
                for li, s_idx in enumerate(s.drawing.atom_indices):
                    row_atom_pos_2d[(r_idx, s_idx)] = wc[li]
                rings = _ring_centers_for_bonds(wc, s.drawing.bonds)
                b_role = _slot_role("bottom", s.cdr_loop)
                b_dirs_b: dict[int, list[float]] = {}
                for li, lj, order, _k in s.drawing.bonds:
                    p1, p2 = wc[li], wc[lj]
                    b_dirs_b.setdefault(li, []).append(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
                    b_dirs_b.setdefault(lj, []).append(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
                    scene.bonds.append(
                        Bond2D(
                            float(p1[0]),
                            float(p1[1]),
                            float(p2[0]),
                            float(p2[1]),
                            order=order,
                            role=b_role,  # type: ignore[arg-type]
                            width=1.25,
                            ring_center=rings.get((min(li, lj), max(li, lj))),
                        )
                    )
                for li, s_idx in enumerate(s.drawing.atom_indices):
                    pos = wc[li]
                    if show_sasa and structure.sasa_rsa is not None:
                        rsa = float(structure.sasa_rsa[s_idx])
                        if rsa > 0.05:
                            scene.sasa_halos.append(
                                SASAHalo2D(float(pos[0]), float(pos[1]), 0.34 + 0.28 * rsa, rsa)
                            )
                    spokes = (90.0,) if s_idx in bot_atom_hydro else ()
                    lpos = (
                        _open_atom_label(pos, b_dirs_b.get(li, []), 0.23)
                        if show_atom_names
                        else None
                    )
                    scene.atoms.append(
                        Atom2D(
                            float(pos[0]),
                            float(pos[1]),
                            0.23,
                            str(elems[s_idx]),
                            str(atom_names[s_idx]),
                            role="nonligand",
                            hydrophobic_angles=spokes,
                            label_pos=lpos,
                        )
                    )
                bot_y = float(np.min(wc[:, 1])) - 0.72
                scene.labels.append(
                    TextLabel2D(
                        s.x_center,
                        bot_y,
                        lbl,
                        font_size=8.8,
                        role=_label_role("bottom", s.cdr_loop),  # type: ignore[arg-type]
                        bold=True,
                        box_w=len(lbl) * 0.26,
                        box_h=0.46,
                    )
                )
            else:
                ay = div_y - 1.48
                scene.hydrophobic_arcs.append(
                    HydrophobicArc2D(
                        cx=s.x_center,
                        cy=ay,
                        radius=0.72,
                        angle_deg=90.0,
                        span_deg=116.0,
                        n_spokes=11,
                        spoke_length=0.34,
                        label=lbl,
                        label_x=s.x_center,
                        label_y=ay - 0.56,
                        role=_slot_role("bottom", s.cdr_loop),  # type: ignore[arg-type]
                    )
                )
                scene.labels.append(
                    TextLabel2D(
                        s.x_center,
                        ay - 0.56,
                        lbl,
                        font_size=8.6,
                        role=_label_role("bottom", s.cdr_loop),  # type: ignore[arg-type]
                        bold=True,
                        box_w=len(lbl) * 0.25,
                        box_h=0.45,
                    )
                )

        # In Antibody mode, add CDR loop brackets & labels underneath each contiguous CDR group in this row
        if is_antibody and b_slots:
            row_bot_min_y = div_y - bh + 0.85
            run_start = 0
            while run_start < len(b_slots):
                lp = b_slots[run_start].cdr_loop
                run_end = run_start
                while run_end + 1 < len(b_slots) and b_slots[run_end + 1].cdr_loop == lp:
                    run_end += 1
                if lp is not None and lp != "FR":
                    bx_l = b_slots[run_start].x_center - b_slots[run_start].width * 0.40
                    bx_r = b_slots[run_end].x_center + b_slots[run_end].width * 0.40
                    scene.cdr_brackets.append(
                        CDRBracket2D(
                            x1=bx_l,
                            y1=row_bot_min_y,
                            x2=bx_r,
                            y2=row_bot_min_y,
                            loop=lp,
                            label=f"Loop {lp}",
                            orientation="horizontal",
                        )
                    )
                run_start = run_end + 1

        # Add bridging waters belonging to this row right on the interface divider line
        row_waters = [
            w
            for w in sorted(water_set)
            if any(tl.residue_a in top_row_sets[r_idx] for tl in w_top_links.get(w, []))
            and any(bl.residue_b in bot_row_sets[r_idx] for bl in w_bot_links.get(w, []))
        ]
        # Count total rows each water appears in (so repeated bridging waters carry '*' like repeated residues)
        water_row_counts: dict[ResidueKey, int] = {}
        for w in row_waters:
            water_row_counts[w] = sum(
                1
                for r_check in range(len(rows))
                if any(tl.residue_a in top_row_sets[r_check] for tl in w_top_links.get(w, []))
                and any(bl.residue_b in bot_row_sets[r_check] for bl in w_bot_links.get(w, []))
            )

        water_targets: list[tuple[float, ResidueKey]] = []
        for wi_local, w_rk in enumerate(row_waters):
            linked_xs: list[float] = []
            for tl in w_top_links.get(w_rk, []):
                if (r_idx, tl.atom_a) in row_atom_pos_2d:
                    linked_xs.append(float(row_atom_pos_2d[(r_idx, tl.atom_a)][0]))
            for bl in w_bot_links.get(w_rk, []):
                if (r_idx, bl.atom_b) in row_atom_pos_2d:
                    linked_xs.append(float(row_atom_pos_2d[(r_idx, bl.atom_b)][0]))
            wx = float(np.mean(linked_xs)) if linked_xs else (rx0 + 1.5 + wi_local * 1.8)
            water_targets.append((wx, w_rk))
        water_targets.sort(key=lambda t: t[0])

        # Build existing label boxes & arc midpoints for full collision avoidance of water labels
        row_label_boxes: list[tuple[float, float, float, float]] = []
        for lb in scene.labels:
            bw_i = max(lb.box_w, len(lb.text) * lb.font_size * 0.034)
            bh_i = max(lb.box_h, lb.font_size * 0.064)
            row_label_boxes.append(
                (lb.x - bw_i * 0.5, lb.y - bh_i * 0.5, lb.x + bw_i * 0.5, lb.y + bh_i * 0.5)
            )
        row_arc_mids = [
            (
                a.cx + a.radius * math.cos(math.radians(a.angle_deg)),
                a.cy + a.radius * math.sin(math.radians(a.angle_deg)),
            )
            for a in scene.hydrophobic_arcs
        ]

        placed_water_xs: list[float] = []
        min_w_sep = 1.65
        for wi_local, (wx_pref, w_rk) in enumerate(water_targets):
            wx = wx_pref
            if placed_water_xs and wx < placed_water_xs[-1] + min_w_sep:
                wx = placed_water_xs[-1] + min_w_sep
            placed_water_xs.append(wx)
            wy = div_y
            w_idx = structure.heavy_indices([w_rk])
            if len(w_idx) > 0:
                row_atom_pos_2d[(r_idx, int(w_idx[0]))] = np.array([wx, wy], dtype=float)
            scene.atoms.append(Atom2D(wx, wy, 0.26, "O", "HOH", role="water"))

            w_lbl = w_rk.label() + ("*" if water_row_counts.get(w_rk, 1) > 1 else "")
            bw = max(1.1, len(w_lbl) * 7.2 * 0.036)
            bh = 0.45
            candidates_w = [
                (wx + 0.42, wy + (0.48 if wi_local % 2 == 0 else -0.48), "left"),
                (wx - 0.42, wy + (0.48 if wi_local % 2 == 0 else -0.48), "right"),
                (wx + 0.42, wy + (-0.48 if wi_local % 2 == 0 else 0.48), "left"),
                (wx - 0.42, wy + (-0.48 if wi_local % 2 == 0 else 0.48), "right"),
                (wx, wy + (0.54 if wi_local % 2 == 0 else -0.54), "center"),
                (wx, wy + (-0.54 if wi_local % 2 == 0 else 0.54), "center"),
                (wx, wy + 0.94, "center"),
                (wx, wy - 0.94, "center"),
            ]
            best_cw = candidates_w[0]
            best_pen = float("inf")
            for idx_c, (clx, cly, cal) in enumerate(candidates_w):
                if cal == "left":
                    x0, x1 = clx, clx + bw
                elif cal == "right":
                    x0, x1 = clx - bw, clx
                else:
                    x0, x1 = clx - bw * 0.5, clx + bw * 0.5
                y0, y1 = cly - bh * 0.5, cly + bh * 0.5
                pen = 0.05 * idx_c
                for bx0, by0, bx1, by1 in row_label_boxes:
                    if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
                        pen += 30.0
                for at in scene.atoms:
                    px_c = float(np.clip(at.x, x0, x1))
                    py_c = float(np.clip(at.y, y0, y1))
                    if math.hypot(at.x - px_c, at.y - py_c) < at.radius + 0.08:
                        pen += 45.0
                for amx, amy in row_arc_mids:
                    px_c = float(np.clip(amx, x0, x1))
                    py_c = float(np.clip(amy, y0, y1))
                    if math.hypot(amx - px_c, amy - py_c) < 0.34:
                        pen += 35.0
                if pen < best_pen:
                    best_pen = pen
                    best_cw = (clx, cly, cal)
                    if pen < 0.2:
                        break
            chosen_lx, chosen_ly, chosen_al = best_cw
            if chosen_al == "left":
                row_label_boxes.append(
                    (chosen_lx, chosen_ly - bh * 0.5, chosen_lx + bw, chosen_ly + bh * 0.5)
                )
            elif chosen_al == "right":
                row_label_boxes.append(
                    (chosen_lx - bw, chosen_ly - bh * 0.5, chosen_lx, chosen_ly + bh * 0.5)
                )
            else:
                row_label_boxes.append(
                    (
                        chosen_lx - bw * 0.5,
                        chosen_ly - bh * 0.5,
                        chosen_lx + bw * 0.5,
                        chosen_ly + bh * 0.5,
                    )
                )
            scene.labels.append(
                TextLabel2D(
                    chosen_lx,
                    chosen_ly,
                    w_lbl,
                    font_size=7.2,
                    role="water_res",
                    bold=False,
                    align=chosen_al,  # type: ignore[arg-type]
                    box_w=bw,
                    box_h=bh,
                )
            )

    # Emit cross-interface explicit interaction lines STRICTLY within their own row (zero cross-row slashes!)
    used_lps: list[tuple[float, float]] = [
        (lb.x, lb.y) for lb in scene.labels if lb.role == "water_res"
    ]
    for rec in explicit_recs:
        target_row: int | None = None
        for r_idx in range(len(rows)):
            if (r_idx, rec.atom_a) in row_atom_pos_2d and (r_idx, rec.atom_b) in row_atom_pos_2d:
                target_row = r_idx
                break
        if target_row is None:
            continue
        p1 = row_atom_pos_2d[(target_row, rec.atom_a)]
        p2 = row_atom_pos_2d[(target_row, rec.atom_b)]
        best_lp = (float(0.5 * (p1[0] + p2[0])), float(0.5 * (p1[1] + p2[1])))
        for frac in (0.50, 0.42, 0.58, 0.34, 0.66):
            cand = (float(p1[0] + frac * (p2[0] - p1[0])), float(p1[1] + frac * (p2[1] - p1[1])))
            if all(math.hypot(cand[0] - ux, cand[1] - uy) > 0.65 for ux, uy in used_lps):
                best_lp = cand
                break
        used_lps.append(best_lp)
        scene.interaction_lines.append(
            InteractionLine2D(
                float(p1[0]),
                float(p1[1]),
                float(p2[0]),
                float(p2[1]),
                kind=rec.kind,  # type: ignore[arg-type]
                distance=rec.distance,
                label_pos=best_lp,
            )
        )

    for wrec in contacts.water_hbonds:
        for r_idx in range(len(rows)):
            if (r_idx, wrec.atom_a) in row_atom_pos_2d and (r_idx, wrec.atom_b) in row_atom_pos_2d:
                p1 = row_atom_pos_2d[(r_idx, wrec.atom_a)]
                p2 = row_atom_pos_2d[(r_idx, wrec.atom_b)]
                seg_vec = p2 - p1
                seg_len = max(float(np.linalg.norm(seg_vec)), 1e-4)
                nrm = np.array([-seg_vec[1], seg_vec[0]]) / seg_len
                best_lp = (float(0.5 * (p1[0] + p2[0])), float(0.5 * (p1[1] + p2[1])))
                for frac in (0.50, 0.38, 0.62):
                    for off in (0.0, 0.35, -0.35):
                        cand = (
                            float(p1[0] + frac * seg_vec[0] + off * nrm[0]),
                            float(p1[1] + frac * seg_vec[1] + off * nrm[1]),
                        )
                        if all(
                            math.hypot(cand[0] - ux, cand[1] - uy) > 0.55 for ux, uy in used_lps
                        ):
                            best_lp = cand
                            break
                    else:
                        continue
                    break
                used_lps.append(best_lp)
                scene.interaction_lines.append(
                    InteractionLine2D(
                        float(p1[0]),
                        float(p1[1]),
                        float(p2[0]),
                        float(p2[1]),
                        kind="water_hbond",
                        distance=wrec.distance,
                        label_pos=best_lp,
                    )
                )

    if orientation == "portrait":
        _rotate_scene_portrait(scene)

    scene.metrics = compute_scene_metrics(scene, contacts, n_rows=len(rows))
    scene.normalize_bounds(margin=1.35, legend_height=2.8 if show_legend else 0.0)
    return scene
