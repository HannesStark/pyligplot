"""LIGPLOT 2D unrolling, crossing-minimizing perimeter layout, and collision-free placement."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdCoordGen, rdDepictor
from rdkit.rdBase import BlockLogs

from pyligplot.models import (
    Atom2D,
    Bond2D,
    ContactSummary,
    HydrophobicArc2D,
    InteractionLine2D,
    InteractionRecord,
    LayoutMetrics,
    ResidueKey,
    SASAHalo2D,
    Scene2D,
    TextLabel2D,
)
from pyligplot.structure import LoadedStructure, build_rdkit_mol_for_residues


@dataclass
class _ResidueDrawing:
    """Flattened 2D atomic coordinates and bonds for a single partner residue or ligand."""

    residue_keys: tuple[ResidueKey, ...]
    atom_indices: list[int]  # global structure atom indices
    local_coords: np.ndarray  # shape (N, 2)
    bonds: list[tuple[int, int, int, str]]  # (local_i, local_j, order, kind)
    anchor_local: int = 0
    world_offset: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))

    def world_coords(self) -> np.ndarray:
        return self.local_coords + self.world_offset


@dataclass
class _PlacedPartner:
    """A rigid-body partner entity placed around the ligand perimeter."""

    kind: str  # "residue", "metal", "water", "hydrophobic"
    residue: ResidueKey
    angle: float  # polar angle around ligand centroid (radians)
    radius_offset: float = 0.0
    drawing: _ResidueDrawing | None = None
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    arc_angle_deg: float = 0.0
    target_ligand_atoms: list[int] = field(default_factory=list)
    linked_interactions: list[InteractionRecord] = field(default_factory=list)


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, eps: float = 1e-4
) -> bool:
    """Proper segment intersection test (excludes shared endpoints)."""
    if (
        np.linalg.norm(p1 - p3) < eps
        or np.linalg.norm(p1 - p4) < eps
        or np.linalg.norm(p2 - p3) < eps
        or np.linalg.norm(p2 - p4) < eps
    ):
        return False

    def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    return (o1 * o2 < -eps) and (o3 * o4 < -eps)


def _point_to_segment_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(pt - (a + t * ab)))


def _pca_3d_to_2d_frame(coords_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (center_3d, basis_3x2) projecting 3D coordinates onto their top-2 variance plane."""
    center = coords_3d.mean(axis=0)
    if len(coords_3d) < 2:
        return center, np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=float)
    centered = coords_3d - center
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] >= 2:
        basis = vt[:2].T  # (3, 2)
    else:
        v0 = vt[0]
        ref = np.array([1.0, 0.0, 0.0]) if abs(v0[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v1 = np.cross(v0, ref)
        v1 /= max(float(np.linalg.norm(v1)), 1e-9)
        basis = np.column_stack([v0, v1])
    return center, basis


def _align_2d_to_reference(pts_2d: np.ndarray, ref_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Align 2D points to a 2D reference using the best orthogonal 2D transform (rotation + mirror).

    Returns (aligned_pts_2d, orthogonal_matrix_2x2) where aligned = (pts - mean) @ R.
    """
    if len(pts_2d) < 2:
        return pts_2d - pts_2d.mean(axis=0), np.eye(2, dtype=float)
    p = pts_2d - pts_2d.mean(axis=0)
    q = ref_2d - ref_2d.mean(axis=0)
    best_err = float("inf")
    best_r = np.eye(2, dtype=float)
    for mirror in (1.0, -1.0):
        pm = p.copy()
        pm[:, 0] *= mirror
        h = pm.T @ q
        u, _s, vt = np.linalg.svd(h)
        r = u @ vt
        # Keep proper rotation on pm (overall mirror handled by outer loop)
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = u @ vt
        cand = pm @ r
        err = float(np.sum((cand - q) ** 2))
        if err < best_err:
            best_err = err
            m_mat = np.diag([mirror, 1.0])
            best_r = m_mat @ r
    return p @ best_r, best_r


def _spring_unroll_2d(
    coords_3d: np.ndarray,
    bonds: list[tuple[int, int, int, str]],
    target_bond_len: float = 1.45,
) -> np.ndarray:
    """Fallback 3D-to-2D spring/Kamada-Kawai unrolling when RDKit 2D depiction is unavailable."""
    n = len(coords_3d)
    if n == 0:
        return np.zeros((0, 2), dtype=float)
    if n == 1:
        return np.zeros((1, 2), dtype=float)
    center, basis = _pca_3d_to_2d_frame(coords_3d)
    pts = (coords_3d - center) @ basis
    # Normalize initial scale
    if bonds:
        blens = [float(np.linalg.norm(pts[i] - pts[j])) for i, j, _, _ in bonds]
        med = (
            float(np.median([b for b in blens if b > 1e-4]))
            if any(b > 1e-4 for b in blens)
            else 1.0
        )
        pts *= target_bond_len / max(med, 0.2)
    else:
        span = float(np.max(np.linalg.norm(pts, axis=1)))
        if span > 1e-4:
            pts *= (target_bond_len * 1.5) / span

    # Deterministic small jitter for exact 3D collinear overlaps
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(pts[i] - pts[j]) < 1e-3:
                ang = (i * 2.39996 + j * 0.7) % (2 * math.pi)
                pts[j] += np.array([math.cos(ang), math.sin(ang)]) * 0.25

    bond_set = {(min(i, j), max(i, j)) for i, j, _, _ in bonds}
    for _step in range(90):
        disp = np.zeros_like(pts)
        # Bond spring forces
        for i, j, _, _ in bonds:
            d = pts[j] - pts[i]
            dist = max(float(np.linalg.norm(d)), 1e-4)
            f = 0.22 * (dist - target_bond_len) * (d / dist)
            disp[i] += f
            disp[j] -= f
        # Non-bonded atom repulsion to prevent atom collapse
        for i in range(n):
            for j in range(i + 1, n):
                if (i, j) in bond_set:
                    continue
                d = pts[i] - pts[j]
                dist = max(float(np.linalg.norm(d)), 1e-4)
                min_sep = target_bond_len * 0.92
                if dist < min_sep:
                    push = 0.28 * (min_sep - dist) * (d / dist)
                    disp[i] += push
                    disp[j] -= push
        pts += np.clip(disp, -0.45, 0.45)
    pts -= pts.mean(axis=0)
    return pts


def flatten_residues_2d(
    structure: LoadedStructure,
    residues: list[ResidueKey],
    *,
    target_bond_len: float = 1.48,
    smiles: str | None = None,
    max_atoms: int | None = None,
    anchor_struct_atoms: set[int] | None = None,
    preserve_3d_orientation: bool = True,
) -> tuple[_ResidueDrawing, np.ndarray, np.ndarray]:
    """Flatten a ligand or partner residue into clean 2D coordinates.

    Uses RDKit CoordGen/2D depiction aligned orthogonally to the 3D PCA plane (preserving
    binding-pocket orientation) with automatic spring-unroll fallback and cyclic-peptide
    elastic bond tagging.

    Returns (drawing, pca_center_3d, pca_basis_3x2_aligned).
    """
    heavy_idx = structure.heavy_indices(residues)
    if len(heavy_idx) == 0:
        return (
            _ResidueDrawing(tuple(residues), [], np.zeros((0, 2)), []),
            np.zeros(3),
            np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        )

    # Optionally truncate huge adjacent cofactors (e.g., >18 heavy atoms) to atoms within 3 bonds of contact
    if max_atoms is not None and len(heavy_idx) > max_atoms and anchor_struct_atoms:
        heavy_set = set(int(i) for i in heavy_idx)
        adj: dict[int, list[int]] = {i: [] for i in heavy_set}
        for b in structure.bond_records:
            if b.atom_i in heavy_set and b.atom_j in heavy_set:
                adj[b.atom_i].append(b.atom_j)
                adj[b.atom_j].append(b.atom_i)
        seeds = [a for a in anchor_struct_atoms if a in heavy_set]
        if seeds:
            keep: set[int] = set(seeds)
            frontier = list(seeds)
            for _depth in range(3):
                nxt: list[int] = []
                for u in frontier:
                    for v in adj.get(u, []):
                        if v not in keep and len(keep) < max_atoms:
                            keep.add(v)
                            nxt.append(v)
                frontier = nxt
            heavy_idx = np.array(sorted(keep), dtype=np.int64)

    coords_3d = structure.atoms.coord[heavy_idx]
    center_3d, basis_3d = _pca_3d_to_2d_frame(coords_3d)
    ref_2d = (coords_3d - center_3d) @ basis_3d

    struct_to_local = {int(s): i for i, s in enumerate(heavy_idx)}
    bonds: list[tuple[int, int, int, str]] = []
    intra_metal_bonds: list[tuple[int, int]] = []
    seen_b: set[tuple[int, int]] = set()
    for b in structure.bond_records:
        li = struct_to_local.get(b.atom_i)
        lj = struct_to_local.get(b.atom_j)
        if li is None or lj is None or li == lj:
            continue
        lo, hi = (li, lj) if li < lj else (lj, li)
        if b.kind == "metal":
            if (lo, hi) not in seen_b:
                seen_b.add((lo, hi))
                intra_metal_bonds.append((lo, hi))
            continue
        if (lo, hi) not in seen_b:
            seen_b.add((lo, hi))
            bonds.append((lo, hi, b.order, b.kind))

    # Also infer intra-residue metal coordination for metalloporphyrins/Fe-S clusters (HEM, CLA, SF4, B12)
    elems_local = [str(structure.atoms.element[int(s)]).strip().upper() for s in heavy_idx]
    from pyligplot.structure import METAL_ELEMENTS

    local_metals = {i for i, el in enumerate(elems_local) if el in METAL_ELEMENTS}
    if local_metals and len(heavy_idx) > 1:
        for mi in local_metals:
            for j in range(len(heavy_idx)):
                if j == mi:
                    continue
                d3 = float(np.linalg.norm(coords_3d[mi] - coords_3d[j]))
                if d3 <= 2.65 and elems_local[j] in ("N", "O", "S", "C"):
                    lo, hi = (mi, j) if mi < j else (j, mi)
                    if (lo, hi) not in seen_b:
                        seen_b.add((lo, hi))
                        intra_metal_bonds.append((lo, hi))

    pts_2d: np.ndarray | None = None
    if len(heavy_idx) == 1:
        pts_2d = np.zeros((1, 2), dtype=float)
    elif len(heavy_idx) <= 120 and (len(bonds) > 0 or not intra_metal_bonds):
        mol, rd_to_struct = build_rdkit_mol_for_residues(
            structure,
            residues,
            smiles=smiles,
            heavy_idx_override=heavy_idx,
        )
        if mol is not None and mol.GetNumAtoms() == len(heavy_idx):
            try:
                # Thread-safe direct CoordGen invocation (never mutates global rdDepictor state!)
                with BlockLogs():
                    try:
                        rdCoordGen.AddCoords(mol)
                    except Exception:
                        rdDepictor.Compute2DCoords(mol, clearConfs=True)
                conf = mol.GetConformer()
                raw = np.zeros((len(heavy_idx), 2), dtype=float)
                for r_idx, s_idx in rd_to_struct.items():
                    li = struct_to_local[s_idx]
                    pos = conf.GetAtomPosition(r_idx)
                    raw[li] = [pos.x, pos.y]
                if np.all(np.isfinite(raw)):
                    if mol.GetNumBonds() > 0:
                        kmol = Chem.Mol(mol)
                        arom_flags = [rb.GetIsAromatic() for rb in mol.GetBonds()]
                        with BlockLogs():
                            try:
                                Chem.Kekulize(kmol, clearAromaticFlags=True)
                            except Exception:
                                kmol = mol
                        refreshed: list[tuple[int, int, int, str]] = []
                        seen_rb: set[tuple[int, int]] = set()
                        for b_idx, rb in enumerate(kmol.GetBonds()):
                            li = struct_to_local[rd_to_struct[rb.GetBeginAtomIdx()]]
                            lj = struct_to_local[rd_to_struct[rb.GetEndAtomIdx()]]
                            lo, hi = (li, lj) if li < lj else (lj, li)
                            if (lo, hi) in seen_rb:
                                continue
                            seen_rb.add((lo, hi))
                            bt = rb.GetBondType()
                            order = (
                                2
                                if bt == Chem.BondType.DOUBLE
                                else (3 if bt == Chem.BondType.TRIPLE else 1)
                            )
                            kind = "aromatic" if arom_flags[b_idx] else "covalent"
                            refreshed.append((lo, hi, order, kind))
                        if refreshed:
                            bonds = refreshed

                    blens = [float(np.linalg.norm(raw[i] - raw[j])) for i, j, _, _ in bonds]
                    pos_blens = [x for x in blens if x > 1e-4]
                    if pos_blens:
                        med = float(np.median(pos_blens))
                        raw *= target_bond_len / max(med, 0.2)
                    if len(heavy_idx) <= 2 or float(np.ptp(raw)) > 0.2:
                        pts_2d = raw
            except Exception:
                pts_2d = None

    if pts_2d is None:
        spring_bonds = bonds + [(lo, hi, 1, "metal") for lo, hi in intra_metal_bonds]
        pts_2d = _spring_unroll_2d(coords_3d, spring_bonds, target_bond_len=target_bond_len)

    # Seat intra-residue metals (e.g. Heme FE, Chlorophyll MG) at the 2D centroid of their coordinated ring atoms
    if intra_metal_bonds and local_metals:
        metal_nbs: dict[int, list[int]] = {}
        for lo, hi in intra_metal_bonds:
            if lo in local_metals and hi not in local_metals:
                metal_nbs.setdefault(lo, []).append(hi)
            elif hi in local_metals and lo not in local_metals:
                metal_nbs.setdefault(hi, []).append(lo)
        for mi, nbs in metal_nbs.items():
            if len(nbs) >= 2:
                pts_2d[mi] = pts_2d[nbs].mean(axis=0)
            elif len(nbs) == 1:
                pts_2d[mi] = pts_2d[nbs[0]] + np.array([target_bond_len, 0.0])

    # Align 2D coordinates to 3D PCA plane so binding-pocket directions match 3D reality
    if preserve_3d_orientation and len(heavy_idx) >= 2:
        pts_2d, rot_2d = _align_2d_to_reference(pts_2d, ref_2d)
        _ = rot_2d
    else:
        pts_2d = pts_2d - pts_2d.mean(axis=0)

    # Tag stretched closing bonds (e.g. cyclic peptide macrocycles) as 'elastic' like LigPlot+,
    # and include intra-residue metal coordination bonds so HEM/CLA/SF4 render connected.
    cleaned_bonds: list[tuple[int, int, int, str]] = []
    for li, lj, order, kind in bonds:
        d = float(np.linalg.norm(pts_2d[li] - pts_2d[lj]))
        if d > target_bond_len * 2.8:
            cleaned_bonds.append((li, lj, 1, "elastic"))
        else:
            cleaned_bonds.append((li, lj, order, kind))
    for lo, hi in intra_metal_bonds:
        cleaned_bonds.append((lo, hi, 1, "metal"))

    drawing = _ResidueDrawing(
        residue_keys=tuple(residues),
        atom_indices=[int(i) for i in heavy_idx],
        local_coords=pts_2d,
        bonds=cleaned_bonds,
    )
    return drawing, center_3d, basis_3d


def _orient_partner_residue(
    drawing: _ResidueDrawing,
    contact_struct_atoms: list[int],
    outward_angle: float,
    ligand_target_pts: list[np.ndarray],
) -> None:
    """Orient a flattened partner residue so its contacting atom(s) face inward toward the ligand
    and its backbone/sidechain extends outward along outward_angle.
    """
    n = len(drawing.atom_indices)
    if n == 0:
        return
    struct_to_local = {s: i for i, s in enumerate(drawing.atom_indices)}
    c_locals = [struct_to_local[s] for s in contact_struct_atoms if s in struct_to_local]
    anchor = c_locals[0] if c_locals else 0
    drawing.anchor_local = anchor

    # Orient so the contacting atom(s) face INWARD toward the ligand and non-contacting atoms
    # extend outward away from the ligand (prevents Arg/Thr/Lys H-bonds cutting across own sidechain).
    pts = drawing.local_coords - drawing.local_coords[anchor]
    if n == 1:
        drawing.local_coords = pts
        return

    c_set = set(c_locals)
    non_contact = [i for i in range(n) if i not in c_set]

    best_pts = pts
    best_cost = float("inf")
    out_vec = np.array([math.cos(outward_angle), math.sin(outward_angle)])

    for mirror in (1.0, -1.0):
        pm = pts.copy()
        pm[:, 1] *= mirror
        c_m = pm[c_locals].mean(axis=0) if c_locals else np.zeros(2)
        body_dir = pm[non_contact].mean(axis=0) - c_m if non_contact else pm.mean(axis=0) - c_m
        if float(np.linalg.norm(body_dir)) < 1e-4:
            body_dir = pm[int(np.argmax(np.linalg.norm(pm, axis=1)))]
        base_rot = outward_angle - math.atan2(float(body_dir[1]), float(body_dir[0]))

        # Fine angle scan around base_rot to minimize multi-H-bond distortion & self-crossing
        for d_rot in (0.0, 0.35, -0.35, 0.75, -0.75):
            rot = base_rot + d_rot
            ca, sa = math.cos(rot), math.sin(rot)
            rmat = np.array([[ca, sa], [-sa, ca]], dtype=float)
            cand = pm @ rmat
            # Re-center so the contact centroid sits near local origin
            if c_locals:
                cand = cand - cand[c_locals].mean(axis=0)

            cost = 0.2 * abs(d_rot)
            # Penalize non-contacting atoms protruding inward toward the ligand
            if non_contact:
                inward_pen = float(np.sum(np.maximum(0.0, -(cand[non_contact] @ out_vec) - 0.15)))
                cost += 4.5 * inward_pen
            if len(c_locals) >= 2 and len(ligand_target_pts) >= 2:
                hyp_origin = np.mean(ligand_target_pts, axis=0) + out_vec * 2.85
                for k in range(min(len(c_locals), len(ligand_target_pts))):
                    p_at = hyp_origin + cand[c_locals[k]]
                    t_pt = ligand_target_pts[k]
                    cost += 1.4 * float(np.linalg.norm(p_at - t_pt))
                    # Penalize H-bond cutting across own residue bonds
                    for bi, bj, _, _ in drawing.bonds:
                        if c_locals[k] in (bi, bj):
                            continue
                        if _segments_intersect(
                            t_pt, p_at, hyp_origin + cand[bi], hyp_origin + cand[bj], eps=0.05
                        ):
                            cost += 12.0
            if cost < best_cost:
                best_cost = cost
                best_pts = cand

    drawing.local_coords = best_pts


def _ring_centers_for_bonds(
    coords_2d: np.ndarray,
    bonds: list[tuple[int, int, int, str]],
) -> dict[tuple[int, int], tuple[float, float]]:
    """Find small-ring centers (3..7 atoms) so double/aromatic bonds offset neatly inside rings."""
    n = len(coords_2d)
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for i, j, _, _ in bonds:
        adj[i].add(j)
        adj[j].add(i)

    edge_ring_center: dict[tuple[int, int], tuple[float, float]] = {}
    for i, j, order, kind in bonds:
        if order < 2 and kind != "aromatic":
            continue
        # Shortest path between i and j without direct edge (i, j) up to length 6
        queue: list[tuple[int, list[int]]] = [(i, [i])]
        visited = {i}
        found_cycle: list[int] | None = None
        while queue:
            u, path = queue.pop(0)
            if len(path) > 7:
                break
            for v in adj[u]:
                if u == i and v == j:
                    continue
                if v == j:
                    found_cycle = path + [j]
                    break
                if v not in visited and len(path) < 7:
                    visited.add(v)
                    queue.append((v, path + [v]))
            if found_cycle is not None:
                break
        if found_cycle is not None:
            c = coords_2d[found_cycle].mean(axis=0)
            edge_ring_center[(min(i, j), max(i, j))] = (float(c[0]), float(c[1]))
    return edge_ring_center


def _place_non_overlapping_label(
    text: str,
    font_size: float,
    anchor: np.ndarray,
    preferred_dir: np.ndarray,
    occupied_circles: list[tuple[float, float, float]],
    occupied_boxes: list[tuple[float, float, float, float]],
    occupied_segments: list[tuple[np.ndarray, np.ndarray]],
    radii: tuple[float, ...] = (0.95, 1.35, 1.85, 2.40, 3.00),
    hemisphere_only: bool = False,
) -> tuple[float, float, float, float]:
    """Search candidate positions around anchor to place a text label with minimal collisions.

    Returns (x, y, box_w, box_h).
    """
    box_w = max(1.0, len(text) * font_size * 0.038)
    box_h = max(0.50, font_size * 0.072)
    base_ang = (
        math.atan2(preferred_dir[1], preferred_dir[0])
        if np.linalg.norm(preferred_dir) > 1e-4
        else 0.0
    )
    ang_offsets = (
        [0.0, 0.25, -0.25, 0.55, -0.55, 0.90, -0.90, 1.25, -1.25]
        if hemisphere_only
        else [
            0.0,
            0.30,
            -0.30,
            0.65,
            -0.65,
            1.05,
            -1.05,
            1.50,
            -1.50,
            2.0,
            -2.0,
            2.55,
            -2.55,
            math.pi,
        ]
    )
    all_radii = tuple(radii) + (2.40, 2.95, 3.55)

    best_xy = (
        float(anchor[0] + math.cos(base_ang) * all_radii[0]),
        float(anchor[1] + math.sin(base_ang) * all_radii[0]),
    )
    best_pen = float("inf")

    for r_idx, rad in enumerate(all_radii):
        for d_ang in ang_offsets:
            ang = base_ang + d_ang
            cx = float(anchor[0] + math.cos(ang) * (rad + 0.48 * box_w * abs(math.cos(ang))))
            cy = float(anchor[1] + math.sin(ang) * (rad + 0.48 * box_h * abs(math.sin(ang))))
            x0, x1 = cx - box_w * 0.5, cx + box_w * 0.5
            y0, y1 = cy - box_h * 0.5, cy + box_h * 0.5

            pen = 0.35 * r_idx + 0.08 * abs(d_ang)
            # Check box-vs-box overlap
            for bx0, by0, bx1, by1 in occupied_boxes:
                if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
                    ox = min(x1, bx1) - max(x0, bx0)
                    oy = min(y1, by1) - max(y0, by0)
                    pen += 35.0 + 12.0 * ox * oy
            # Strongly forbid overlapping any atom sphere or hydrophobic arc
            for ox, oy, cr in occupied_circles:
                px = float(np.clip(ox, x0, x1))
                py = float(np.clip(oy, y0, y1))
                dist = math.hypot(ox - px, oy - py)
                if dist < cr + 0.22:
                    pen += 55.0 * (cr + 0.22 - dist + 0.28)
            # Penalize sitting on top of a bond or H-bond line
            pt = np.array([cx, cy])
            for sa, sb in occupied_segments:
                d_seg = _point_to_segment_dist(pt, sa, sb)
                if d_seg < 0.36:
                    pen += 8.0 * (0.36 - d_seg)

            if pen < best_pen:
                best_pen = pen
                best_xy = (cx, cy)
                if pen < 0.15:
                    break
        if best_pen < 0.15:
            break

    cx, cy = best_xy
    occupied_boxes.append((cx - box_w * 0.5, cy - box_h * 0.5, cx + box_w * 0.5, cy + box_h * 0.5))
    return cx, cy, box_w, box_h


def compute_scene_metrics(
    scene: Scene2D, contacts: ContactSummary, n_rows: int = 1
) -> LayoutMetrics:
    """Measure exact hard overlaps, label overlaps, H-bond crossings, and bond cuts."""
    hard_atom_overlaps = 0
    atoms = scene.atoms
    for i in range(len(atoms)):
        ai = atoms[i]
        for j in range(i + 1, len(atoms)):
            aj = atoms[j]
            d = math.hypot(ai.x - aj.x, ai.y - aj.y)
            # Two atoms overlap if their drawn spheres penetrate significantly
            if d < (ai.radius + aj.radius) * 0.85:
                hard_atom_overlaps += 1

    arc_atom_overlaps = 0
    for arc in scene.hydrophobic_arcs:
        for at in atoms:
            d = math.hypot(arc.cx - at.x, arc.cy - at.y)
            if d < arc.radius * 0.72 + at.radius:
                arc_atom_overlaps += 1

    # Check non-trivial overlaps among major text labels AND label-vs-atom/arc collisions
    major_boxes: list[tuple[float, float, float, float]] = []
    for lb in scene.labels:
        if lb.role in ("title", "caption"):
            continue
        bw = max(lb.box_w, len(lb.text) * lb.font_size * 0.032)
        bh = max(lb.box_h, lb.font_size * 0.062)
        if lb.align == "left":
            x0, x1 = lb.x, lb.x + bw
        elif lb.align == "right":
            x0, x1 = lb.x - bw, lb.x
        else:
            x0, x1 = lb.x - bw * 0.5, lb.x + bw * 0.5
        y0, y1 = lb.y - bh * 0.5, lb.y + bh * 0.5
        major_boxes.append((x0, y0, x1, y1))

    label_overlaps = 0
    for i in range(len(major_boxes)):
        ax0, ay0, ax1, ay1 = major_boxes[i]
        for j in range(i + 1, len(major_boxes)):
            bx0, by0, bx1, by1 = major_boxes[j]
            if ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0:
                label_overlaps += 1
        # Check collision with atom spheres (excluding tiny margin)
        for at in atoms:
            px = float(np.clip(at.x, ax0, ax1))
            py = float(np.clip(at.y, ay0, ay1))
            if math.hypot(at.x - px, at.y - py) < at.radius * 0.85:
                label_overlaps += 1
                break
        # Check collision with hydrophobic arc bodies
        for arc in scene.hydrophobic_arcs:
            # Test distance to arc midpoint on concave side (not the empty convex side)
            mid_rad = math.radians(arc.angle_deg)
            amx = arc.cx + arc.radius * math.cos(mid_rad)
            amy = arc.cy + arc.radius * math.sin(mid_rad)
            px = float(np.clip(amx, ax0, ax1))
            py = float(np.clip(amy, ay0, ay1))
            if math.hypot(amx - px, amy - py) < 0.25:
                label_overlaps += 1
                break

    hb_lines = [ln for ln in scene.interaction_lines if ln.kind in ("hbond", "water_hbond")]
    hbond_crossings = 0
    for i in range(len(hb_lines)):
        p1 = np.array([hb_lines[i].x1, hb_lines[i].y1])
        p2 = np.array([hb_lines[i].x2, hb_lines[i].y2])
        for j in range(i + 1, len(hb_lines)):
            p3 = np.array([hb_lines[j].x1, hb_lines[j].y1])
            p4 = np.array([hb_lines[j].x2, hb_lines[j].y2])
            if _segments_intersect(p1, p2, p3, p4):
                hbond_crossings += 1

    hbond_bond_cuts = 0
    for ln in hb_lines:
        p1 = np.array([ln.x1, ln.y1])
        p2 = np.array([ln.x2, ln.y2])
        for b in scene.bonds:
            p3 = np.array([b.x1, b.y1])
            p4 = np.array([b.x2, b.y2])
            if _segments_intersect(p1, p2, p3, p4, eps=0.05):
                hbond_bond_cuts += 1

    return LayoutMetrics(
        hard_atom_overlaps=hard_atom_overlaps,
        arc_atom_overlaps=arc_atom_overlaps,
        label_overlaps=label_overlaps,
        hbond_crossings=hbond_crossings,
        hbond_bond_cuts=hbond_bond_cuts,
        n_hbonds=len(contacts.hbonds),
        n_salt_bridges=len(contacts.salt_bridges),
        n_metal_bonds=len(contacts.metal_bonds),
        n_covalent_bonds=len(contacts.covalent_bonds),
        n_disulfide_bonds=len(contacts.disulfide_bonds),
        n_hydrophobic_residues=len(scene.hydrophobic_arcs),
        n_waters=len(contacts.waters),
        n_rows=n_rows,
    )


def build_ligplot_scene(
    structure: LoadedStructure,
    ligand_residues: list[ResidueKey],
    contacts: ContactSummary,
    *,
    smiles: str | None = None,
    title: str | None = None,
    show_sasa: bool = False,
    show_atom_names: bool = True,
    show_legend: bool = True,
    truncate_cofactors: bool = True,
) -> Scene2D:
    """Build a complete LIGPLOT 2D interaction scene with overlap-free radial placement."""
    lig_drawing, pca_center, pca_basis = flatten_residues_2d(
        structure,
        ligand_residues,
        target_bond_len=1.50,
        smiles=smiles,
        preserve_3d_orientation=True,
    )
    lig_pts = lig_drawing.local_coords
    lig_struct_to_local = {s: i for i, s in enumerate(lig_drawing.atom_indices)}
    lig_centroid = lig_pts.mean(axis=0) if len(lig_pts) > 0 else np.zeros(2)

    def _project_3d_dir(pos_3d: np.ndarray, ref_2d: np.ndarray) -> float:
        p2 = (pos_3d - pca_center) @ pca_basis
        v = p2 - ref_2d
        if float(np.linalg.norm(v)) < 1e-4:
            v = p2 - lig_centroid
        if float(np.linalg.norm(v)) < 1e-4:
            return 0.0
        return math.atan2(float(v[1]), float(v[0]))

    # Group explicit interactions by partner residue (side B), routing coordinating waters to water_to_lig
    water_set = set(contacts.waters)
    partner_interactions: dict[ResidueKey, list[InteractionRecord]] = {}
    water_to_lig: dict[ResidueKey, list[InteractionRecord]] = {}
    water_to_prot: dict[ResidueKey, list[InteractionRecord]] = {}
    for rec in contacts.explicit_residue_bonds():
        if rec.residue_b in water_set:
            water_to_lig.setdefault(rec.residue_b, []).append(rec)
        else:
            partner_interactions.setdefault(rec.residue_b, []).append(rec)

    for wrec in contacts.water_hbonds:
        if wrec.residue_b in water_set:
            water_to_lig.setdefault(wrec.residue_b, []).append(wrec)
        elif wrec.residue_a in water_set:
            water_to_prot.setdefault(wrec.residue_a, []).append(wrec)
            partner_interactions.setdefault(wrec.residue_b, [])

    # Hydrophobic contacts per partner residue and per atom
    hydro_by_partner: dict[ResidueKey, list[InteractionRecord]] = {}
    lig_hydro_partners: dict[int, list[np.ndarray]] = {}
    partner_hydro_targets: dict[int, list[int]] = {}
    for hrec in contacts.hydrophobic:
        hydro_by_partner.setdefault(hrec.residue_b, []).append(hrec)
        partner_hydro_targets.setdefault(hrec.atom_b, []).append(hrec.atom_a)

    # Build rigid-body partner objects
    partners: list[_PlacedPartner] = []
    coords_3d = structure.atoms.coord

    # 1. Explicit atom-level partners (H-bond / salt / covalent / metal / water-bridged residues)
    for rk, recs in sorted(partner_interactions.items()):
        lig_atoms = [r.atom_a for r in recs if r.atom_a in lig_struct_to_local]
        # For water-bridged-only residues, anchor toward the bridging water's ligand atoms
        if not lig_atoms:
            for w_rk, w_precs in water_to_prot.items():
                if any(wp.residue_b == rk for wp in w_precs):
                    lig_atoms.extend(
                        wl.atom_a
                        for wl in water_to_lig.get(w_rk, [])
                        if wl.atom_a in lig_struct_to_local
                    )
        if not lig_atoms and len(lig_drawing.atom_indices) > 0:
            lig_atoms = [lig_drawing.atom_indices[0]]

        target_pts = [lig_pts[lig_struct_to_local[a]] for a in lig_atoms]
        target_mean = np.mean(target_pts, axis=0) if target_pts else lig_centroid

        r_idx = structure.heavy_indices([rk])
        res_center_3d = coords_3d[r_idx].mean(axis=0) if len(r_idx) > 0 else pca_center
        angle = _project_3d_dir(res_center_3d, target_mean)

        if structure.is_metal(rk):
            p = _PlacedPartner(
                kind="metal",
                residue=rk,
                angle=angle,
                pos=target_mean + np.array([math.cos(angle), math.sin(angle)]) * 2.15,
                target_ligand_atoms=lig_atoms,
                linked_interactions=recs,
            )
            partners.append(p)
            continue

        contact_b_atoms = [r.atom_b for r in recs]
        for w_precs in water_to_prot.values():
            for wp in w_precs:
                if wp.residue_b == rk:
                    contact_b_atoms.append(wp.atom_b)

        res_draw, _, _ = flatten_residues_2d(
            structure,
            [rk],
            target_bond_len=1.18,
            max_atoms=(18 if truncate_cofactors else None),
            anchor_struct_atoms=set(contact_b_atoms),
            preserve_3d_orientation=False,
        )
        _orient_partner_residue(res_draw, contact_b_atoms, angle, target_pts)

        # Initial radial placement just outside the ligand envelope along `angle`
        out_vec = np.array([math.cos(angle), math.sin(angle)])
        base_dist = 2.45 if any(r.kind == "covalent" for r in recs) else 2.85
        anchor_pos = target_mean + out_vec * base_dist
        # Ensure anchor is outside ligand bounding projection along out_vec
        if len(lig_pts) > 0:
            lig_proj = float(np.max((lig_pts - target_mean) @ out_vec))
            min_clearance = max(base_dist, lig_proj + 1.85)
            anchor_pos = target_mean + out_vec * min_clearance
        res_draw.world_offset = anchor_pos

        partners.append(
            _PlacedPartner(
                kind="residue",
                residue=rk,
                angle=angle,
                drawing=res_draw,
                pos=anchor_pos.copy(),
                target_ligand_atoms=lig_atoms,
                linked_interactions=recs,
            )
        )

    # 2. Bridging waters: place between contacted ligand atom(s) and bridged protein residue(s)
    res_partner_by_rk = {p.residue: p for p in partners if p.kind == "residue"}
    for w_rk in sorted(water_set):
        w_l_recs = water_to_lig.get(w_rk, [])
        w_p_recs = water_to_prot.get(w_rk, [])
        lig_atoms = [r.atom_a for r in w_l_recs if r.atom_a in lig_struct_to_local]
        target_pts = [lig_pts[lig_struct_to_local[a]] for a in lig_atoms]
        target_mean = np.mean(target_pts, axis=0) if target_pts else lig_centroid

        prot_pts = [
            res_partner_by_rk[wp.residue_b].pos
            for wp in w_p_recs
            if wp.residue_b in res_partner_by_rk
        ]
        if prot_pts:
            p_mean = np.mean(prot_pts, axis=0)
            w_pos = 0.52 * target_mean + 0.48 * p_mean
            v = w_pos - target_mean
            angle = math.atan2(float(v[1]), float(v[0])) if float(np.linalg.norm(v)) > 1e-4 else 0.0
        else:
            w_idx = structure.heavy_indices([w_rk])
            w_3d = coords_3d[w_idx[0]] if len(w_idx) > 0 else pca_center
            angle = _project_3d_dir(w_3d, target_mean)
            out_vec = np.array([math.cos(angle), math.sin(angle)])
            lig_proj = float(np.max((lig_pts - target_mean) @ out_vec)) if len(lig_pts) > 0 else 0.0
            w_pos = target_mean + out_vec * max(2.15, lig_proj + 1.35)
        partners.append(
            _PlacedPartner(
                kind="water",
                residue=w_rk,
                angle=angle,
                pos=w_pos,
                target_ligand_atoms=lig_atoms,
                linked_interactions=w_l_recs,
            )
        )

    # 3. Hydrophobic-only partner residues (drawn as spoked eyelash arcs)
    explicit_res_set = set(partner_interactions.keys()) | water_set
    for rk, hrecs in sorted(hydro_by_partner.items()):
        if rk in explicit_res_set:
            continue
        lig_atoms = sorted({r.atom_a for r in hrecs if r.atom_a in lig_struct_to_local})
        if not lig_atoms:
            continue
        target_pts = [lig_pts[lig_struct_to_local[a]] for a in lig_atoms]
        target_mean = np.mean(target_pts, axis=0)
        r_idx = structure.heavy_indices([rk])
        res_center_3d = coords_3d[r_idx].mean(axis=0) if len(r_idx) > 0 else pca_center
        angle = _project_3d_dir(res_center_3d, target_mean)
        out_vec = np.array([math.cos(angle), math.sin(angle)])
        lig_proj = float(np.max((lig_pts - target_mean) @ out_vec)) if len(lig_pts) > 0 else 0.0
        arc_pos = target_mean + out_vec * max(2.65, lig_proj + 2.05)
        partners.append(
            _PlacedPartner(
                kind="hydrophobic",
                residue=rk,
                angle=angle,
                pos=arc_pos,
                arc_angle_deg=math.degrees(angle + math.pi),
                target_ligand_atoms=lig_atoms,
                linked_interactions=hrecs,
            )
        )

    # 4. Iterative deterministic rigid-body collision & crossing resolution
    def _body_circles(p: _PlacedPartner) -> list[tuple[float, float, float]]:
        if p.kind == "residue" and p.drawing is not None:
            wc = p.drawing.world_coords()
            return [(float(wc[k, 0]), float(wc[k, 1]), 0.44) for k in range(len(wc))]
        if p.kind == "hydrophobic":
            return [(float(p.pos[0]), float(p.pos[1]), 1.38)]
        if p.kind == "metal":
            return [(float(p.pos[0]), float(p.pos[1]), 0.52)]
        return [(float(p.pos[0]), float(p.pos[1]), 0.48)]  # water

    def _shift_partner(p: _PlacedPartner, delta: np.ndarray) -> None:
        p.pos = p.pos + delta
        if p.drawing is not None:
            p.drawing.world_offset = p.drawing.world_offset + delta

    lig_circles = [(float(lig_pts[k, 0]), float(lig_pts[k, 1]), 0.52) for k in range(len(lig_pts))]

    # Two-opt angular swap pass among explicit residue partners to reduce H-bond crossings
    res_partners = [
        p
        for p in partners
        if p.kind == "residue" and p.drawing is not None and p.linked_interactions
    ]
    if len(res_partners) >= 2:
        for _pass in range(3):
            improved = False
            for i in range(len(res_partners)):
                for j in range(i + 1, len(res_partners)):
                    pi, pj = res_partners[i], res_partners[j]
                    # Check if primary H-bond segments cross
                    ri = pi.linked_interactions[0]
                    rj = pj.linked_interactions[0]
                    if ri.atom_a not in lig_struct_to_local or rj.atom_a not in lig_struct_to_local:
                        continue
                    la_i = lig_pts[lig_struct_to_local[ri.atom_a]]
                    la_j = lig_pts[lig_struct_to_local[rj.atom_a]]
                    if _segments_intersect(la_i, pi.pos, la_j, pj.pos):
                        # Swap world offsets and re-orient cleanly
                        old_i, old_j = pi.pos.copy(), pj.pos.copy()
                        ang_i = math.atan2(old_j[1] - la_i[1], old_j[0] - la_i[0])
                        ang_j = math.atan2(old_i[1] - la_j[1], old_i[0] - la_j[0])
                        # Accept only if swapped distance is not drastically longer
                        cur_d = float(np.linalg.norm(la_i - old_i) + np.linalg.norm(la_j - old_j))
                        new_d = float(np.linalg.norm(la_i - old_j) + np.linalg.norm(la_j - old_i))
                        if new_d <= cur_d * 1.45:
                            pi.angle, pj.angle = ang_i, ang_j
                            pi.pos, pj.pos = old_j, old_i
                            assert pi.drawing is not None and pj.drawing is not None
                            _orient_partner_residue(
                                pi.drawing,
                                [r.atom_b for r in pi.linked_interactions],
                                pi.angle,
                                [
                                    lig_pts[lig_struct_to_local[r.atom_a]]
                                    for r in pi.linked_interactions
                                    if r.atom_a in lig_struct_to_local
                                ],
                            )
                            _orient_partner_residue(
                                pj.drawing,
                                [r.atom_b for r in pj.linked_interactions],
                                pj.angle,
                                [
                                    lig_pts[lig_struct_to_local[r.atom_a]]
                                    for r in pj.linked_interactions
                                    if r.atom_a in lig_struct_to_local
                                ],
                            )
                            pi.drawing.world_offset = pi.pos.copy()
                            pj.drawing.world_offset = pj.pos.copy()
                            improved = True
            if not improved:
                break

    # Rigid-body collision resolution (ligand clearance + partner-partner clearance + tether pull)
    # Phase 1 (step < 160): includes gentle tether and H-bond segment clearance for hydrophobic arcs.
    # Phase 2 (step >= 160): strict hard separation guarantee so zero atom/arc overlaps survive.
    for step in range(280):
        moved = False
        polish = step >= 160

        # Early/mid phase: repel hydrophobic arcs away from H-bond/salt-bridge/metal line segments FIRST
        if not polish:
            active_segs: list[tuple[np.ndarray, np.ndarray]] = []
            for p_ex in partners:
                if p_ex.kind in ("residue", "metal"):
                    for rec in p_ex.linked_interactions:
                        if rec.atom_a not in lig_struct_to_local:
                            continue
                        p_start = lig_pts[lig_struct_to_local[rec.atom_a]]
                        if (
                            p_ex.kind == "residue"
                            and p_ex.drawing is not None
                            and rec.atom_b in p_ex.drawing.atom_indices
                        ):
                            loc_b = p_ex.drawing.atom_indices.index(rec.atom_b)
                            p_end = p_ex.drawing.world_coords()[loc_b]
                        else:
                            p_end = p_ex.pos
                        active_segs.append((p_start, p_end))

            for p in partners:
                if p.kind != "hydrophobic":
                    continue
                seg_push = np.zeros(2, dtype=float)
                for sa, sb in active_segs:
                    ab = sb - sa
                    denom = max(float(np.dot(ab, ab)), 1e-6)
                    t = float(np.clip(np.dot(p.pos - sa, ab) / denom, 0.0, 1.0))
                    closest = sa + t * ab
                    diff = p.pos - closest
                    d_seg = float(np.linalg.norm(diff))
                    min_clear = 1.48
                    if d_seg < min_clear:
                        if d_seg < 1e-4:
                            nrm = np.array([-ab[1], ab[0]]) / math.sqrt(denom)
                        else:
                            nrm = diff / d_seg
                        seg_push += nrm * (min_clear - d_seg) * 0.48
                if float(np.linalg.norm(seg_push)) > 1e-3:
                    _shift_partner(p, np.clip(seg_push, -0.70, 0.70))
                    moved = True

        body_cache = [_body_circles(p) for p in partners]

        # Push any partner overlapping ligand atoms outward
        for idx_p, p in enumerate(partners):
            push = np.zeros(2, dtype=float)
            for cx, cy, cr in body_cache[idx_p]:
                for lx, ly, lr in lig_circles:
                    dx, dy = cx - lx, cy - ly
                    dist = math.hypot(dx, dy)
                    min_d = cr + lr + (0.35 if polish else 0.55)
                    if dist < min_d:
                        if dist < 1e-4:
                            ux, uy = math.cos(p.angle), math.sin(p.angle)
                        else:
                            ux, uy = dx / dist, dy / dist
                        push += np.array([ux, uy]) * (min_d - dist) * (0.65 if polish else 0.55)
            if float(np.linalg.norm(push)) > 1e-3:
                _shift_partner(p, np.clip(push, -1.1, 1.1))
                moved = True

        # Separate overlapping partner bodies (accumulates all colliding atom pairs so dense clusters resolve cleanly)
        body_cache = [_body_circles(p) for p in partners]
        for i in range(len(partners)):
            for j in range(i + 1, len(partners)):
                total_vec = np.zeros(2, dtype=float)
                max_ov = 0.0
                for cx1, cy1, r1 in body_cache[i]:
                    for cx2, cy2, r2 in body_cache[j]:
                        dx, dy = cx1 - cx2, cy1 - cy2
                        dist = math.hypot(dx, dy)
                        min_d = r1 + r2 + (0.28 if polish else 0.42)
                        if dist < min_d:
                            ov = min_d - dist
                            if ov > max_ov:
                                max_ov = ov
                            if dist < 1e-4:
                                ang = (i * 1.7 + j * 2.3 + step * 0.13) % (2 * math.pi)
                                total_vec += np.array([math.cos(ang), math.sin(ang)]) * ov
                            else:
                                total_vec += np.array([dx / dist, dy / dist]) * ov
                if max_ov > 1e-3:
                    vnorm = float(np.linalg.norm(total_vec))
                    if vnorm < 1e-5:
                        ang = (i * 1.7 + j * 2.3) % (2 * math.pi)
                        sep_dir = np.array([math.cos(ang), math.sin(ang)])
                    else:
                        sep_dir = total_vec / vnorm
                    shift = sep_dir * min(max_ov * (0.72 if polish else 0.58), 1.15)
                    wi = 0.65 if partners[i].kind == "hydrophobic" else 0.50
                    if partners[j].kind == "hydrophobic" and partners[i].kind != "hydrophobic":
                        wi = 0.35
                    wj = 1.0 - wi
                    _shift_partner(partners[i], shift * wi)
                    _shift_partner(partners[j], -shift * wj)
                    moved = True

        # Gentle elastic tether toward ideal radial distance during early iterations only
        if step < 70:
            for p in partners:
                if not p.target_ligand_atoms:
                    continue
                t_pts = [
                    lig_pts[lig_struct_to_local[a]]
                    for a in p.target_ligand_atoms
                    if a in lig_struct_to_local
                ]
                if not t_pts:
                    continue
                t_mean = np.mean(t_pts, axis=0)
                diff = p.pos - t_mean
                dist = float(np.linalg.norm(diff))
                ideal = 2.65 if p.kind != "hydrophobic" else 2.85
                if dist > ideal + 1.8:
                    _shift_partner(p, -0.06 * (diff / max(dist, 1e-4)))

        if not moved and step > 20:
            break

    # Final orientation polish for hydrophobic arcs so every arc faces its contacted ligand atoms
    for p in partners:
        if p.kind == "hydrophobic" and p.target_ligand_atoms:
            t_pts = [
                lig_pts[lig_struct_to_local[a]]
                for a in p.target_ligand_atoms
                if a in lig_struct_to_local
            ]
            t_mean = np.mean(t_pts, axis=0)
            v = t_mean - p.pos
            p.arc_angle_deg = math.degrees(math.atan2(float(v[1]), float(v[0])))

    # Build global map of every drawn atom's 2D coordinate
    atom_pos_2d: dict[int, np.ndarray] = {}
    for li, s_idx in enumerate(lig_drawing.atom_indices):
        atom_pos_2d[s_idx] = lig_pts[li]
    for p in partners:
        if p.kind == "residue" and p.drawing is not None:
            wc = p.drawing.world_coords()
            for li, s_idx in enumerate(p.drawing.atom_indices):
                atom_pos_2d[s_idx] = wc[li]
        elif p.kind in ("metal", "water"):
            r_idx = structure.heavy_indices([p.residue])
            if len(r_idx) > 0:
                atom_pos_2d[int(r_idx[0])] = p.pos

    # Record hydrophobic spoke angles on ligand atoms AND H-bonded partner atoms
    for hrec in contacts.hydrophobic:
        if hrec.atom_a in atom_pos_2d:
            if hrec.atom_b in atom_pos_2d:
                lig_hydro_partners.setdefault(hrec.atom_a, []).append(atom_pos_2d[hrec.atom_b])
            else:
                # Contact with hydrophobic-only arc
                for p in partners:
                    if p.kind == "hydrophobic" and p.residue == hrec.residue_b:
                        lig_hydro_partners.setdefault(hrec.atom_a, []).append(p.pos)
                        break

    # 5. Assemble Scene2D primitives
    scene = Scene2D(
        mode="ligplot",
        title=title or f"{structure.name} : {'-'.join(r.label() for r in ligand_residues)}",
        show_legend=show_legend,
        show_sasa_legend=show_sasa and structure.sasa_rsa is not None,
        warnings=list(structure.warnings),
    )

    elems = np.char.upper(structure.atoms.element.astype(str))
    atom_names = np.char.strip(structure.atoms.atom_name.astype(str))
    occupied_circles: list[tuple[float, float, float]] = []
    occupied_boxes: list[tuple[float, float, float, float]] = []
    occupied_segments: list[tuple[np.ndarray, np.ndarray]] = []

    # Optional NACCESS-style SASA shading halos behind ligand and partner atoms
    if show_sasa and structure.sasa_rsa is not None:
        for s_idx, pos in atom_pos_2d.items():
            rsa = float(structure.sasa_rsa[s_idx])
            if rsa > 0.05:
                scene.sasa_halos.append(
                    SASAHalo2D(float(pos[0]), float(pos[1]), 0.42 + 0.36 * rsa, rsa)
                )

    # Ligand bonds (intra-residue metal coordination bonds drawn as dashed metal lines)
    lig_rings = _ring_centers_for_bonds(lig_pts, lig_drawing.bonds)
    lig_bond_dirs: dict[int, list[float]] = {}
    for li, lj, order, kind in lig_drawing.bonds:
        p1, p2 = lig_pts[li], lig_pts[lj]
        if kind == "metal":
            scene.interaction_lines.append(
                InteractionLine2D(
                    float(p1[0]),
                    float(p1[1]),
                    float(p2[0]),
                    float(p2[1]),
                    kind="metal",
                    distance=None,
                    label_pos=None,
                )
            )
        else:
            b_role = "elastic" if kind == "elastic" else "ligand"
            rc = lig_rings.get((min(li, lj), max(li, lj)))
            scene.bonds.append(
                Bond2D(
                    float(p1[0]),
                    float(p1[1]),
                    float(p2[0]),
                    float(p2[1]),
                    order=order,
                    role=b_role,
                    width=1.9,
                    ring_center=rc,
                )
            )
        occupied_segments.append((p1, p2))
        lig_bond_dirs.setdefault(li, []).append(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
        lig_bond_dirs.setdefault(lj, []).append(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))

    # Partner residue bonds
    partner_bond_dirs: dict[int, list[float]] = {}
    for p in partners:
        if p.kind != "residue" or p.drawing is None:
            continue
        wc = p.drawing.world_coords()
        p_rings = _ring_centers_for_bonds(wc, p.drawing.bonds)
        for li, lj, order, kind in p.drawing.bonds:
            p1, p2 = wc[li], wc[lj]
            if kind == "metal":
                scene.interaction_lines.append(
                    InteractionLine2D(
                        float(p1[0]),
                        float(p1[1]),
                        float(p2[0]),
                        float(p2[1]),
                        kind="metal",
                        distance=None,
                        label_pos=None,
                    )
                )
            else:
                rc = p_rings.get((min(li, lj), max(li, lj)))
                scene.bonds.append(
                    Bond2D(
                        float(p1[0]),
                        float(p1[1]),
                        float(p2[0]),
                        float(p2[1]),
                        order=order,
                        role="nonligand",
                        width=1.25,
                        ring_center=rc,
                    )
                )
            occupied_segments.append((p1, p2))
            si, sj = p.drawing.atom_indices[li], p.drawing.atom_indices[lj]
            partner_bond_dirs.setdefault(si, []).append(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
            partner_bond_dirs.setdefault(sj, []).append(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))

    # Helper to compute best open angle for an atom name label
    def _open_atom_label_pos(
        pos: np.ndarray, used_angles: list[float], radius: float
    ) -> tuple[float, float]:
        if not used_angles:
            return float(pos[0] + radius + 0.28), float(pos[1] + radius + 0.22)
        best_ang = 0.0
        best_gap = -1.0
        for k in range(16):
            cand = k * (2 * math.pi / 16)
            gap = min(abs(math.atan2(math.sin(cand - u), math.cos(cand - u))) for u in used_angles)
            if gap > best_gap:
                best_gap = gap
                best_ang = cand
        return float(pos[0] + math.cos(best_ang) * (radius + 0.26)), float(
            pos[1] + math.sin(best_ang) * (radius + 0.24)
        )

    # Populate atoms and occupied_circles FIRST so distance pills & residue labels both avoid atoms cleanly
    for li, s_idx in enumerate(lig_drawing.atom_indices):
        pos = lig_pts[li]
        spokes: list[float] = []
        if s_idx in lig_hydro_partners:
            vecs = [pt - pos for pt in lig_hydro_partners[s_idx]]
            v_sum = np.sum([v / max(float(np.linalg.norm(v)), 1e-4) for v in vecs], axis=0)
            if float(np.linalg.norm(v_sum)) > 1e-4:
                spokes.append(math.degrees(math.atan2(float(v_sum[1]), float(v_sum[0]))))
        lpos = (
            _open_atom_label_pos(pos, lig_bond_dirs.get(li, []), 0.30) if show_atom_names else None
        )
        scene.atoms.append(
            Atom2D(
                x=float(pos[0]),
                y=float(pos[1]),
                radius=0.30,
                element=str(elems[s_idx]),
                atom_name=str(atom_names[s_idx]),
                role="ligand",
                hydrophobic_angles=tuple(spokes),
                label_pos=lpos,
            )
        )
        occupied_circles.append((float(pos[0]), float(pos[1]), 0.34))

    for p in partners:
        if p.kind == "residue" and p.drawing is not None:
            wc = p.drawing.world_coords()
            for li, s_idx in enumerate(p.drawing.atom_indices):
                pos = wc[li]
                spokes_p: list[float] = []
                if s_idx in partner_hydro_targets:
                    t_coords = [
                        atom_pos_2d[a] for a in partner_hydro_targets[s_idx] if a in atom_pos_2d
                    ]
                    if t_coords:
                        v = np.mean(t_coords, axis=0) - pos
                        if float(np.linalg.norm(v)) > 1e-4:
                            spokes_p.append(math.degrees(math.atan2(float(v[1]), float(v[0]))))
                lpos = (
                    _open_atom_label_pos(pos, partner_bond_dirs.get(s_idx, []), 0.25)
                    if show_atom_names
                    else None
                )
                scene.atoms.append(
                    Atom2D(
                        x=float(pos[0]),
                        y=float(pos[1]),
                        radius=0.25,
                        element=str(elems[s_idx]),
                        atom_name=str(atom_names[s_idx]),
                        role="nonligand",
                        hydrophobic_angles=tuple(spokes_p),
                        label_pos=lpos,
                    )
                )
                occupied_circles.append((float(pos[0]), float(pos[1]), 0.30))
        elif p.kind == "metal":
            r_idx = structure.heavy_indices([p.residue])
            el = str(elems[r_idx[0]]) if len(r_idx) > 0 else p.residue.res_name.upper()
            an = str(atom_names[r_idx[0]]) if len(r_idx) > 0 else el
            scene.atoms.append(Atom2D(float(p.pos[0]), float(p.pos[1]), 0.34, el, an, role="metal"))
            occupied_circles.append((float(p.pos[0]), float(p.pos[1]), 0.42))
        elif p.kind == "water":
            scene.atoms.append(
                Atom2D(float(p.pos[0]), float(p.pos[1]), 0.30, "O", "HOH", role="water")
            )
            occupied_circles.append((float(p.pos[0]), float(p.pos[1]), 0.38))
        elif p.kind == "hydrophobic":
            # Block the concave arc curve & spokes (leaving the empty convex back side open for the residue label!)
            mid_rad = math.radians(p.arc_angle_deg)
            for d_deg in (-42.0, 0.0, 42.0):
                ar = math.radians(p.arc_angle_deg + d_deg)
                occupied_circles.append(
                    (
                        float(p.pos[0] + 0.85 * math.cos(ar)),
                        float(p.pos[1] + 0.85 * math.sin(ar)),
                        0.42,
                    )
                )
            occupied_circles.append(
                (
                    float(p.pos[0] + 0.35 * math.cos(mid_rad)),
                    float(p.pos[1] + 0.35 * math.sin(mid_rad)),
                    0.45,
                )
            )

    # Interaction lines & collision-checked distance pills (avoiding BOTH other pills AND drawn atom spheres!)
    all_lines: list[tuple[int, int, str, float]] = []
    for rec in contacts.explicit_residue_bonds():
        all_lines.append((rec.atom_a, rec.atom_b, rec.kind, rec.distance))
    for wrec in contacts.water_hbonds:
        line_kind = "metal" if wrec.kind == "metal" else "water_hbond"
        all_lines.append((wrec.atom_a, wrec.atom_b, line_kind, wrec.distance))

    for ai, aj, kind, dist in all_lines:
        if ai not in atom_pos_2d or aj not in atom_pos_2d:
            continue
        p1, p2 = atom_pos_2d[ai], atom_pos_2d[aj]
        seg_vec = p2 - p1
        seg_len = max(float(np.linalg.norm(seg_vec)), 1e-4)
        normal = np.array([-seg_vec[1], seg_vec[0]]) / seg_len
        best_lp = (float((p1[0] + p2[0]) * 0.5), float((p1[1] + p2[1]) * 0.5))
        best_pen = float("inf")
        for frac in (0.50, 0.42, 0.58, 0.34, 0.66):
            for off in (0.0, 0.32, -0.32, 0.62, -0.62):
                cand = p1 + frac * seg_vec + off * normal
                pen = abs(frac - 0.5) + 0.55 * abs(off)
                cx0, cy0, cx1, cy1 = cand[0] - 0.38, cand[1] - 0.18, cand[0] + 0.38, cand[1] + 0.18
                for bx0, by0, bx1, by1 in occupied_boxes:
                    if cx0 < bx1 and cx1 > bx0 and cy0 < by1 and cy1 > by0:
                        pen += 12.0
                for ox, oy, cr in occupied_circles:
                    px_c = float(np.clip(ox, cx0, cx1))
                    py_c = float(np.clip(oy, cy0, cy1))
                    if math.hypot(ox - px_c, oy - py_c) < cr + 0.14:
                        pen += 25.0
                if pen < best_pen:
                    best_pen = pen
                    best_lp = (float(cand[0]), float(cand[1]))
        occupied_boxes.append(
            (best_lp[0] - 0.38, best_lp[1] - 0.18, best_lp[0] + 0.38, best_lp[1] + 0.18)
        )
        scene.interaction_lines.append(
            InteractionLine2D(
                float(p1[0]),
                float(p1[1]),
                float(p2[0]),
                float(p2[1]),
                kind=kind,  # type: ignore[arg-type]
                distance=dist,
                label_pos=best_lp,
            )
        )
        occupied_segments.append((p1, p2))

    # Place hydrophobic arcs + non-overlapping residue labels
    for p in partners:
        if p.kind == "hydrophobic":
            lbl = p.residue.label()
            # Label sits on the back/convex side of the arc (strictly away from the ligand)
            back_rad = math.radians(p.arc_angle_deg + 180.0)
            pref_dir = np.array([math.cos(back_rad), math.sin(back_rad)])
            lx, ly, bw, bh = _place_non_overlapping_label(
                lbl,
                9.0,
                p.pos,
                pref_dir,
                occupied_circles,
                occupied_boxes,
                occupied_segments,
                radii=(0.75, 1.15, 1.60, 2.10),
                hemisphere_only=True,
            )
            scene.hydrophobic_arcs.append(
                HydrophobicArc2D(
                    cx=float(p.pos[0]),
                    cy=float(p.pos[1]),
                    radius=0.82,
                    angle_deg=p.arc_angle_deg,
                    span_deg=116.0,
                    n_spokes=11,
                    spoke_length=0.36,
                    label=lbl,
                    label_x=lx,
                    label_y=ly,
                    role="nonligand",
                )
            )
            scene.labels.append(
                TextLabel2D(
                    lx, ly, lbl, font_size=9.0, role="nonligand_res", bold=True, box_w=bw, box_h=bh
                )
            )
        elif p.kind == "residue" and p.drawing is not None:
            wc = p.drawing.world_coords()
            res_c = wc.mean(axis=0)
            pref = res_c - lig_centroid
            lbl = p.residue.label()
            lx, ly, bw, bh = _place_non_overlapping_label(
                lbl,
                9.5,
                res_c,
                pref,
                occupied_circles,
                occupied_boxes,
                occupied_segments,
                radii=(1.15, 1.55, 2.05),
            )
            scene.labels.append(
                TextLabel2D(
                    lx, ly, lbl, font_size=9.5, role="nonligand_res", bold=True, box_w=bw, box_h=bh
                )
            )
        elif p.kind == "metal":
            pref = p.pos - lig_centroid
            lbl = p.residue.label()
            lx, ly, bw, bh = _place_non_overlapping_label(
                lbl,
                8.8,
                p.pos,
                pref,
                occupied_circles,
                occupied_boxes,
                occupied_segments,
                radii=(0.68, 1.05, 1.45),
            )
            scene.labels.append(
                TextLabel2D(
                    lx, ly, lbl, font_size=8.8, role="metal_res", bold=True, box_w=bw, box_h=bh
                )
            )
        elif p.kind == "water":
            pref = p.pos - lig_centroid
            lbl = p.residue.label()
            lx, ly, bw, bh = _place_non_overlapping_label(
                lbl,
                8.2,
                p.pos,
                pref,
                occupied_circles,
                occupied_boxes,
                occupied_segments,
                radii=(0.62, 0.95, 1.35),
            )
            scene.labels.append(
                TextLabel2D(
                    lx, ly, lbl, font_size=8.2, role="water_res", bold=False, box_w=bw, box_h=bh
                )
            )

    # Ligand residue name label(s)
    for rk in ligand_residues:
        rk_idxs = [
            li
            for li, s_idx in enumerate(lig_drawing.atom_indices)
            if structure.atom_to_residue[s_idx] == rk
        ]
        if not rk_idxs:
            continue
        c_lig = lig_pts[rk_idxs].mean(axis=0)
        lbl = rk.label()
        lx, ly, bw, bh = _place_non_overlapping_label(
            lbl,
            11.0,
            c_lig,
            np.array([0.0, -1.0]),
            occupied_circles,
            occupied_boxes,
            occupied_segments,
            radii=(0.95, 1.45, 2.05),
        )
        scene.labels.append(
            TextLabel2D(
                lx, ly, lbl, font_size=11.0, role="ligand_res", bold=True, box_w=bw, box_h=bh
            )
        )

    scene.metrics = compute_scene_metrics(scene, contacts, n_rows=1)
    scene.normalize_bounds(margin=1.4, legend_height=2.8 if show_legend else 0.0)
    return scene
