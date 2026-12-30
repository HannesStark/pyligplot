"""Themes and vector renderers for PostScript (.ps/.eps), SVG (.svg), PDF (.pdf), and PNG (.png)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from html import escape as xml_escape
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch

from pyligplot.models import Bond2D, ContactSummary, Scene2D

ThemeName = Literal["modern", "classic"]


@dataclass(frozen=True)
class Theme:
    """Color and typography theme for 2D diagrams."""

    name: str
    background: str
    font_svg: str
    font_ps: str
    font_ps_bold: str
    font_mpl: str
    # Bonds
    ligand_bond: str
    nonligand_bond: str
    domain1_bond: str
    domain2_bond: str
    covalent_bond: str
    elastic_bond: str
    # Interactions
    hbond: str
    salt_bridge: str
    metal_bond: str
    disulfide_bond: str
    water_hbond: str
    # Hydrophobic arcs & atom spokes
    hydrophobic_arc: str
    hydrophobic_domain1: str
    hydrophobic_domain2: str
    # Text roles
    ligand_res_text: str
    nonligand_res_text: str
    domain1_res_text: str
    domain2_res_text: str
    water_text: str
    metal_text: str
    atom_name_text: str
    title_text: str
    divider_color: str
    # SASA shading
    sasa_color: str
    # Element sphere colors
    element_colors: dict[str, str]
    # CDR loop colors (H1, H2, H3, L1, L2, L3, FR)
    cdr_colors: dict[str, str]


CLASSIC_THEME = Theme(
    name="classic",
    background="#FFFFFF",
    font_svg="Times New Roman, Times, Georgia, serif",
    font_ps="Times-Roman",
    font_ps_bold="Times-Bold",
    font_mpl="serif",
    ligand_bond="#8A1CE0",
    nonligand_bond="#D97B0C",
    domain1_bond="#D91EE0",
    domain2_bond="#D97B0C",
    covalent_bond="#7A1FA2",
    elastic_bond="#9A4AE2",
    hbond="#1E8B1E",
    salt_bridge="#D62828",
    metal_bond="#1E8B1E",
    disulfide_bond="#D4A017",
    water_hbond="#008B8B",
    hydrophobic_arc="#CC1F1F",
    hydrophobic_domain1="#E573D8",
    hydrophobic_domain2="#CC1F1F",
    ligand_res_text="#1D3BD6",
    nonligand_res_text="#0B6E3B",
    domain1_res_text="#CC1F1F",
    domain2_res_text="#1D3BD6",
    water_text="#6A1B9A",
    metal_text="#1E8B1E",
    atom_name_text="#1A1A1A",
    title_text="#1D3BD6",
    divider_color="#222222",
    sasa_color="#89C4F4",
    element_colors={
        "C": "#141414",
        "N": "#1E56F0",
        "O": "#E02424",
        "S": "#E0B810",
        "P": "#9C27B0",
        "F": "#2E9E47",
        "CL": "#2E9E47",
        "BR": "#A52A2A",
        "I": "#7E22CE",
        "B": "#EA7C3C",
        "SE": "#D97706",
        "WATER": "#2EC4C4",
        "METAL": "#66D12A",
    },
    cdr_colors={
        "H1": "#18B024",
        "H2": "#1A6B1A",
        "H3": "#00A86B",
        "L1": "#2563EB",
        "L2": "#0284C7",
        "L3": "#1D4ED8",
        "FR": "#4B5563",
    },
)

MODERN_THEME = Theme(
    name="modern",
    background="#FFFFFF",
    font_svg="Helvetica Neue, Arial, DejaVu Sans, sans-serif",
    font_ps="Helvetica",
    font_ps_bold="Helvetica-Bold",
    font_mpl="sans-serif",
    ligand_bond="#4F46E5",
    nonligand_bond="#D97706",
    domain1_bond="#9333EA",
    domain2_bond="#D97706",
    covalent_bond="#7C3AED",
    elastic_bond="#818CF8",
    hbond="#15803D",
    salt_bridge="#DC2626",
    metal_bond="#0D9488",
    disulfide_bond="#CA8A04",
    water_hbond="#0284C7",
    hydrophobic_arc="#DC2626",
    hydrophobic_domain1="#C026D3",
    hydrophobic_domain2="#DC2626",
    ligand_res_text="#312E81",
    nonligand_res_text="#115E59",
    domain1_res_text="#9F1239",
    domain2_res_text="#1E3A8A",
    water_text="#0369A1",
    metal_text="#0F766E",
    atom_name_text="#1E293B",
    title_text="#0F172A",
    divider_color="#334155",
    sasa_color="#38BDF8",
    element_colors={
        "C": "#1E293B",
        "N": "#2563EB",
        "O": "#DC2626",
        "S": "#CA8A04",
        "P": "#9333EA",
        "F": "#16A34A",
        "CL": "#16A34A",
        "BR": "#9A3412",
        "I": "#7E22CE",
        "B": "#EA580C",
        "SE": "#D97706",
        "WATER": "#06B6D4",
        "METAL": "#10B981",
    },
    cdr_colors={
        "H1": "#16A34A",
        "H2": "#0F766E",
        "H3": "#059669",
        "L1": "#2563EB",
        "L2": "#0284C7",
        "L3": "#4338CA",
        "FR": "#475569",
    },
)

THEMES: dict[str, Theme] = {"classic": CLASSIC_THEME, "modern": MODERN_THEME}


def get_theme(theme: ThemeName | Theme = "modern") -> Theme:
    if isinstance(theme, Theme):
        return theme
    if theme not in THEMES:
        raise ValueError(f"Unknown theme {theme!r}; expected one of {sorted(THEMES)}")
    return THEMES[theme]


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0


def _bond_color(role: str, th: Theme) -> str:
    if role.startswith("cdr_"):
        return th.cdr_colors.get(role[4:], th.nonligand_bond)
    return {
        "ligand": th.ligand_bond,
        "nonligand": th.nonligand_bond,
        "domain1": th.domain1_bond,
        "domain2": th.domain2_bond,
        "covalent": th.covalent_bond,
        "elastic": th.elastic_bond,
    }.get(role, th.nonligand_bond)


def _arc_color(role: str, th: Theme) -> str:
    if role.startswith("cdr_"):
        return th.cdr_colors.get(role[4:], th.hydrophobic_arc)
    return {
        "nonligand": th.hydrophobic_arc,
        "domain1": th.hydrophobic_domain1,
        "domain2": th.hydrophobic_domain2,
    }.get(role, th.hydrophobic_arc)


def _label_color(role: str, th: Theme) -> str:
    if role.startswith("cdr_"):
        return th.cdr_colors.get(role[4:], th.nonligand_res_text)
    return {
        "ligand_res": th.ligand_res_text,
        "nonligand_res": th.nonligand_res_text,
        "domain1_res": th.domain1_res_text,
        "domain2_res": th.domain2_res_text,
        "water_res": th.water_text,
        "metal_res": th.metal_text,
        "title": th.title_text,
        "caption": "#475569",
        "domain_header": th.title_text,
    }.get(role, th.title_text)


def _interaction_color(kind: str, th: Theme) -> str:
    return {
        "hbond": th.hbond,
        "salt_bridge": th.salt_bridge,
        "metal": th.metal_bond,
        "covalent": th.covalent_bond,
        "disulfide": th.disulfide_bond,
        "water_hbond": th.water_hbond,
    }.get(kind, th.hbond)


def _atom_color(element: str, role: str, th: Theme) -> str:
    if role == "water":
        return th.element_colors["WATER"]
    if role == "metal":
        return th.element_colors["METAL"]
    return th.element_colors.get(element.upper(), th.element_colors["METAL"])


def _bond_parallel_segments(b: Bond2D) -> list[tuple[float, float, float, float, float]]:
    """Expand a single, double, or triple bond into drawable line segments (x1, y1, x2, y2, width_scale)."""
    dx = b.x2 - b.x1
    dy = b.y2 - b.y1
    length = math.hypot(dx, dy)
    if length < 1e-6 or b.order <= 1:
        return [(b.x1, b.y1, b.x2, b.y2, 1.0)]

    nx, ny = -dy / length, dx / length
    if b.order == 2:
        if b.ring_center is not None:
            mx, my = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
            vx, vy = b.ring_center[0] - mx, b.ring_center[1] - my
            if nx * vx + ny * vy < 0:
                nx, ny = -nx, -ny
            off = 0.14
            trim = 0.14
            return [
                (b.x1, b.y1, b.x2, b.y2, 1.0),
                (
                    b.x1 + trim * dx + off * nx,
                    b.y1 + trim * dy + off * ny,
                    b.x2 - trim * dx + off * nx,
                    b.y2 - trim * dy + off * ny,
                    0.65,
                ),
            ]
        off = 0.085
        return [
            (b.x1 + off * nx, b.y1 + off * ny, b.x2 + off * nx, b.y2 + off * ny, 0.72),
            (b.x1 - off * nx, b.y1 - off * ny, b.x2 - off * nx, b.y2 - off * ny, 0.72),
        ]

    # Triple bond
    off = 0.12
    return [
        (b.x1, b.y1, b.x2, b.y2, 0.65),
        (b.x1 + off * nx, b.y1 + off * ny, b.x2 + off * nx, b.y2 + off * ny, 0.58),
        (b.x1 - off * nx, b.y1 - off * ny, b.x2 - off * nx, b.y2 - off * ny, 0.58),
    ]


def _spoked_arc_geometry(
    cx: float,
    cy: float,
    radius: float,
    angle_deg: float,
    span_deg: float,
    n_spokes: int,
    spoke_length: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float, float, float]]]:
    """Compute polyline points along a hydrophobic eyelash arc and its radiating spoke lines.

    Matches LigPlot+: the arc is concave toward `angle_deg` (facing the contacted ligand atoms),
    with spokes pointing outward along `angle_deg` toward the contacted atoms.
    """
    half = span_deg * 0.5
    # Center the arc curve so its midpoint sits toward `angle_deg` from (cx, cy)
    start = angle_deg - half
    end = angle_deg + half
    n_pts = 28
    arc_pts: list[tuple[float, float]] = []
    for k in range(n_pts + 1):
        a = math.radians(start + (end - start) * k / n_pts)
        arc_pts.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))

    spokes: list[tuple[float, float, float, float]] = []
    for k in range(n_spokes):
        frac = k / max(n_spokes - 1, 1)
        a = math.radians(start + (end - start) * frac)
        x0 = cx + radius * math.cos(a)
        y0 = cy + radius * math.sin(a)
        x1 = cx + (radius + spoke_length) * math.cos(a)
        y1 = cy + (radius + spoke_length) * math.sin(a)
        spokes.append((x0, y0, x1, y1))
    return arc_pts, spokes


def _atom_rim_spokes(
    x: float, y: float, radius: float, direction_deg: float, n_spokes: int = 7, length: float = 0.22
) -> list[tuple[float, float, float, float]]:
    """Short radiating hydrophobic spoke ticks on the rim of a contacted atom sphere."""
    span = 110.0
    start = direction_deg - span * 0.5
    spokes: list[tuple[float, float, float, float]] = []
    for k in range(n_spokes):
        a = math.radians(start + span * k / max(n_spokes - 1, 1))
        r0 = radius + 0.04
        r1 = r0 + length
        spokes.append((x + r0 * math.cos(a), y + r0 * math.sin(a), x + r1 * math.cos(a), y + r1 * math.sin(a)))
    return spokes


# ---------------------------------------------------------------------------
# Native Editable SVG Writer (zero external dependencies)
# ---------------------------------------------------------------------------


def render_svg(scene: Scene2D, *, theme: ThemeName | Theme = "modern", scale: float = 30.0) -> str:
    """Render a Scene2D to clean, semantically grouped, editable SVG."""
    th = get_theme(theme)
    w_px = scene.width * scale
    h_px = scene.height * scale

    def sx(x: float) -> float:
        return (x - scene.xmin) * scale

    def sy(y: float) -> float:
        return (scene.ymax - y) * scale

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_px:.1f}" height="{h_px:.1f}" viewBox="0 0 {w_px:.1f} {h_px:.1f}">',
        f'  <rect width="100%" height="100%" fill="{th.background}"/>',
    ]

    # 1. Optional SASA shading halos
    if scene.sasa_halos:
        lines.append('  <g id="sasa-halos">')
        for h in scene.sasa_halos:
            op = 0.14 + 0.42 * h.rsa
            lines.append(
                f'    <circle cx="{sx(h.x):.2f}" cy="{sy(h.y):.2f}" r="{h.radius * scale:.2f}" '
                f'fill="{th.sasa_color}" fill-opacity="{op:.2f}"/>'
            )
        lines.append("  </g>")

    # 2. Interface dividers
    if scene.dividers:
        lines.append('  <g id="dividers">')
        for d in scene.dividers:
            lines.append(
                f'    <line x1="{sx(d.x1):.2f}" y1="{sy(d.y1):.2f}" x2="{sx(d.x2):.2f}" y2="{sy(d.y2):.2f}" '
                f'stroke="{th.divider_color}" stroke-width="1.8" stroke-dasharray="6,4"/>'
            )
        lines.append("  </g>")

    # 3. Chemical bonds
    lines.append('  <g id="bonds" stroke-linecap="round">')
    for b in scene.bonds:
        col = _bond_color(b.role, th)
        dash = ' stroke-dasharray="4,3"' if b.role == "elastic" else ""
        for x1, y1, x2, y2, w_sc in _bond_parallel_segments(b):
            sw = max(1.4, b.width * w_sc * (scale / 11.5))
            lines.append(
                f'    <line x1="{sx(x1):.2f}" y1="{sy(y1):.2f}" x2="{sx(x2):.2f}" y2="{sy(y2):.2f}" '
                f'stroke="{col}" stroke-width="{sw:.2f}"{dash}/>'
            )
    lines.append("  </g>")

    # 4. Intermolecular interaction lines & distance labels
    lines.append('  <g id="interactions">')
    for il in scene.interaction_lines:
        col = _interaction_color(il.kind, th)
        dash = "" if il.kind == "covalent" else (' stroke-dasharray="2,3"' if il.kind == "metal" else ' stroke-dasharray="5,4"')
        sw = 2.6 if il.kind == "covalent" else 1.8
        lines.append(
            f'    <line x1="{sx(il.x1):.2f}" y1="{sy(il.y1):.2f}" x2="{sx(il.x2):.2f}" y2="{sy(il.y2):.2f}" '
            f'stroke="{col}" stroke-width="{sw:.1f}"{dash}/>'
        )
        if il.distance is not None and il.label_pos is not None:
            lx, ly = sx(il.label_pos[0]), sy(il.label_pos[1])
            dtxt = f"{il.distance:.2f}"
            lines.append(
                f'    <rect x="{lx - 14:.2f}" y="{ly - 7:.2f}" width="28" height="14" rx="3" fill="{th.background}" fill-opacity="0.88"/>'
            )
            lines.append(
                f'    <text x="{lx:.2f}" y="{ly + 3.5:.2f}" text-anchor="middle" '
                f'font-family="{th.font_svg}" font-size="9.5" font-weight="600" fill="{col}">{dtxt}</text>'
            )
    lines.append("  </g>")

    # 5. Hydrophobic spoked eyelash arcs
    if scene.hydrophobic_arcs:
        lines.append('  <g id="hydrophobic-arcs" fill="none" stroke-linecap="round">')
        for arc in scene.hydrophobic_arcs:
            col = _arc_color(arc.role, th)
            pts, spokes = _spoked_arc_geometry(
                arc.cx, arc.cy, arc.radius, arc.angle_deg, arc.span_deg, arc.n_spokes, arc.spoke_length
            )
            path_d = "M " + " L ".join(f"{sx(px):.2f},{sy(py):.2f}" for px, py in pts)
            lines.append(f'    <path d="{path_d}" stroke="{col}" stroke-width="1.8"/>')
            for x0, y0, x1, y1 in spokes:
                lines.append(
                    f'    <line x1="{sx(x0):.2f}" y1="{sy(y0):.2f}" x2="{sx(x1):.2f}" y2="{sy(y1):.2f}" '
                    f'stroke="{col}" stroke-width="1.4"/>'
                )
        lines.append("  </g>")

    # 6. Atom spheres, hydrophobic rim spokes, and atom name labels
    lines.append('  <g id="atoms">')
    for at in scene.atoms:
        # Rim hydrophobic ticks first (behind atom sphere edge)
        for ang in at.hydrophobic_angles:
            for x0, y0, x1, y1 in _atom_rim_spokes(at.x, at.y, at.radius, ang):
                lines.append(
                    f'    <line x1="{sx(x0):.2f}" y1="{sy(y0):.2f}" x2="{sx(x1):.2f}" y2="{sy(y1):.2f}" '
                    f'stroke="{th.hydrophobic_arc}" stroke-width="1.15" stroke-linecap="round"/>'
                )
        col = _atom_color(at.element, at.role, th)
        r_px = at.radius * scale
        lines.append(
            f'    <circle cx="{sx(at.x):.2f}" cy="{sy(at.y):.2f}" r="{r_px:.2f}" '
            f'fill="{col}" stroke="#111111" stroke-width="0.9"/>'
        )
        # Subtle specular highlight matching LigPlot+ spheres
        lines.append(
            f'    <circle cx="{sx(at.x) - r_px * 0.28:.2f}" cy="{sy(at.y) - r_px * 0.28:.2f}" '
            f'r="{max(1.2, r_px * 0.22):.2f}" fill="#FFFFFF" fill-opacity="0.35"/>'
        )
        if at.label_pos is not None and at.atom_name:
            lx, ly = sx(at.label_pos[0]), sy(at.label_pos[1])
            lines.append(
                f'    <text x="{lx:.2f}" y="{ly + 2.8:.2f}" text-anchor="middle" '
                f'font-family="{th.font_svg}" font-size="8.0" fill="{th.atom_name_text}">{xml_escape(at.atom_name)}</text>'
            )
    lines.append("  </g>")

    # 7. CDR brackets (Antibody mode)
    if scene.cdr_brackets:
        lines.append('  <g id="cdr-brackets">')
        for br in scene.cdr_brackets:
            col = th.cdr_colors.get(br.loop, "#334155")
            if br.orientation == "horizontal":
                x1p, x2p, yp = sx(br.x1), sx(br.x2), sy(br.y)
                lines.append(
                    f'    <path d="M {x1p:.2f},{yp - 6:.2f} L {x1p:.2f},{yp:.2f} L {x2p:.2f},{yp:.2f} L {x2p:.2f},{yp - 6:.2f}" '
                    f'fill="none" stroke="{col}" stroke-width="1.6"/>'
                )
                lines.append(
                    f'    <text x="{0.5 * (x1p + x2p):.2f}" y="{yp + 15:.2f}" text-anchor="middle" '
                    f'font-family="{th.font_svg}" font-size="11.5" font-weight="700" fill="{col}">{xml_escape(br.label)}</text>'
                )
            else:
                xp, y1p, y2p = sx(br.x1), sy(br.y), sy(br.x2)
                lines.append(
                    f'    <path d="M {xp + 6:.2f},{y1p:.2f} L {xp:.2f},{y1p:.2f} L {xp:.2f},{y2p:.2f} L {xp + 6:.2f},{y2p:.2f}" '
                    f'fill="none" stroke="{col}" stroke-width="1.6"/>'
                )
                lines.append(
                    f'    <text x="{xp - 10:.2f}" y="{0.5 * (y1p + y2p):.2f}" text-anchor="end" '
                    f'font-family="{th.font_svg}" font-size="11.0" font-weight="700" fill="{col}">{xml_escape(br.label)}</text>'
                )
        lines.append("  </g>")

    # 8. Residue labels & diagram title
    lines.append('  <g id="labels">')
    for lb in scene.labels:
        col = _label_color(lb.role, th)
        fw = "700" if lb.bold else "400"
        anchor = {"center": "middle", "left": "start", "right": "end"}[lb.align]
        fs = lb.font_size * (scale / 25.0)
        lines.append(
            f'    <text x="{sx(lb.x):.2f}" y="{sy(lb.y) + fs * 0.35:.2f}" text-anchor="{anchor}" '
            f'font-family="{th.font_svg}" font-size="{fs:.1f}" font-weight="{fw}" fill="{col}">{xml_escape(lb.text)}</text>'
        )
    if scene.title:
        lines.append(
            f'    <text x="{w_px * 0.5:.2f}" y="{22.0:.2f}" text-anchor="middle" '
            f'font-family="{th.font_svg}" font-size="14.5" font-weight="700" fill="{th.title_text}">{xml_escape(scene.title)}</text>'
        )
    lines.append("  </g>")

    # 9. Symbol legend / key (matching LigPlot+ key.gif)
    if scene.show_legend:
        ly_base = h_px - 54.0
        lines.append('  <g id="legend">')
        lines.append(
            f'    <line x1="18" y1="{ly_base - 14:.1f}" x2="{w_px - 18:.1f}" y2="{ly_base - 14:.1f}" '
            f'stroke="#CBD5E1" stroke-width="1.0"/>'
        )
        items: list[tuple[str, str, str]] = []
        if scene.mode == "ligplot":
            items.append(("bond", th.ligand_bond, "Ligand bond"))
            items.append(("bond", th.nonligand_bond, "Non-ligand bond"))
        else:
            items.append(("bond", th.domain1_bond, "Domain 1 / Antigen"))
            items.append(("bond", th.domain2_bond, "Domain 2 / Antibody"))
        items.append(("hbond", th.hbond, "Hydrogen bond (A)"))
        if scene.metrics.n_salt_bridges > 0:
            items.append(("hbond", th.salt_bridge, "Salt bridge"))
        if scene.metrics.n_metal_bonds > 0:
            items.append(("metal", th.metal_bond, "Metal coordination"))
        if scene.metrics.n_covalent_bonds > 0:
            items.append(("bond", th.covalent_bond, "Covalent link"))
        if scene.metrics.n_disulfide_bonds > 0:
            items.append(("hbond", th.disulfide_bond, "Disulfide bridge"))
        items.append(("arc", th.hydrophobic_arc, "Hydrophobic contact"))
        if scene.show_sasa_legend:
            items.append(("sasa", th.sasa_color, "Solvent accessibility"))

        cols = min(len(items), max(3, int((w_px - 36) // 145)))
        col_w = max(130.0, (w_px - 36.0) / max(cols, 1))
        for idx, (sym, col, caption) in enumerate(items):
            r_i, c_i = divmod(idx, cols)
            x0 = 24.0 + c_i * col_w
            y0 = ly_base + 4.0 + r_i * 22.0
            if sym == "bond":
                lines.append(f'    <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0 + 22:.1f}" y2="{y0:.1f}" stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>')
                lines.append(f'    <circle cx="{x0:.1f}" cy="{y0:.1f}" r="3.6" fill="{th.element_colors["N"]}" stroke="#111" stroke-width="0.6"/>')
                lines.append(f'    <circle cx="{x0 + 22:.1f}" cy="{y0:.1f}" r="3.6" fill="{th.element_colors["C"]}" stroke="#111" stroke-width="0.6"/>')
            elif sym == "hbond":
                lines.append(f'    <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0 + 22:.1f}" y2="{y0:.1f}" stroke="{col}" stroke-width="2.0" stroke-dasharray="4,3"/>')
                lines.append(f'    <circle cx="{x0:.1f}" cy="{y0:.1f}" r="3.4" fill="{th.element_colors["N"]}" stroke="#111" stroke-width="0.6"/>')
                lines.append(f'    <circle cx="{x0 + 22:.1f}" cy="{y0:.1f}" r="3.4" fill="{th.element_colors["O"]}" stroke="#111" stroke-width="0.6"/>')
            elif sym == "metal":
                lines.append(f'    <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0 + 22:.1f}" y2="{y0:.1f}" stroke="{col}" stroke-width="2.0" stroke-dasharray="2,3"/>')
                lines.append(f'    <circle cx="{x0 + 11:.1f}" cy="{y0:.1f}" r="4.0" fill="{th.element_colors["METAL"]}" stroke="#111" stroke-width="0.6"/>')
            elif sym == "arc":
                lines.append(f'    <path d="M {x0 + 2:.1f},{y0 + 3:.1f} Q {x0 + 11:.1f},{y0 - 6:.1f} {x0 + 20:.1f},{y0 + 3:.1f}" fill="none" stroke="{col}" stroke-width="1.8"/>')
                for k in range(5):
                    ax = x0 + 4 + k * 3.5
                    lines.append(f'    <line x1="{ax:.1f}" y1="{y0 - 1:.1f}" x2="{ax:.1f}" y2="{y0 - 6:.1f}" stroke="{col}" stroke-width="1.1"/>')
            elif sym == "sasa":
                lines.append(f'    <circle cx="{x0 + 11:.1f}" cy="{y0:.1f}" r="6.5" fill="{col}" fill-opacity="0.45"/>')
                lines.append(f'    <circle cx="{x0 + 11:.1f}" cy="{y0:.1f}" r="3.2" fill="{th.element_colors["C"]}"/>')
            lines.append(
                f'    <text x="{x0 + 30:.1f}" y="{y0 + 3.2:.1f}" font-family="{th.font_svg}" font-size="9.5" fill="#1E293B">{xml_escape(caption)}</text>'
            )
        lines.append("  </g>")

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Native PostScript Level-2 Writer (authentic LigPlot+ .ps output, zero deps)
# ---------------------------------------------------------------------------


def _ps_escape(text: str) -> str:
    # Restrict PostScript strings to clean ASCII with escaped parens/backslashes
    clean = text.encode("ascii", errors="replace").decode("ascii")
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_postscript(scene: Scene2D, *, theme: ThemeName | Theme = "modern", scale: float = 24.0) -> str:
    """Render a Scene2D directly to DSC-compliant Level-2 PostScript (.ps)."""
    th = get_theme(theme)
    w_pt = max(120.0, scene.width * scale)
    h_pt = max(120.0, scene.height * scale)

    def px(x: float) -> float:
        return (x - scene.xmin) * scale

    def py(y: float) -> float:
        return (y - scene.ymin) * scale

    def rgb_cmd(hex_col: str) -> str:
        r, g, b = _hex_to_rgb01(hex_col)
        return f"{r:.3f} {g:.3f} {b:.3f} setrgbcolor"

    out: list[str] = [
        "%!PS-Adobe-3.0",
        "%%Creator: pyligplot",
        f"%%Title: {scene.title.encode('ascii', errors='replace').decode('ascii')}",
        f"%%BoundingBox: 0 0 {int(math.ceil(w_pt))} {int(math.ceil(h_pt))}",
        "%%Pages: 1",
        "%%EndComments",
        "%%BeginProlog",
        "/L { newpath moveto lineto stroke } bind def",
        "/C { newpath 0 360 arc fill } bind def",
        "/CS { newpath 0 360 arc stroke } bind def",
        "/CT { dup stringwidth pop -2 div 0 rmoveto show } bind def",
        "/RT { dup stringwidth pop neg 0 rmoveto show } bind def",
        "%%EndProlog",
        "%%Page: 1 1",
        "1 setlinecap 1 setlinejoin",
        f"{rgb_cmd(th.background)} 0 0 {w_pt:.2f} {h_pt:.2f} rectfill",
    ]

    # 1. Optional SASA shading halos (blended onto white background for PostScript compatibility)
    if scene.sasa_halos:
        sr, sg, sb = _hex_to_rgb01(th.sasa_color)
        for h in scene.sasa_halos:
            alpha = 0.14 + 0.40 * h.rsa
            r = 1.0 - alpha * (1.0 - sr)
            g = 1.0 - alpha * (1.0 - sg)
            b = 1.0 - alpha * (1.0 - sb)
            out.append(f"{r:.3f} {g:.3f} {b:.3f} setrgbcolor {px(h.x):.2f} {py(h.y):.2f} {h.radius * scale:.2f} C")

    # 2. Dividers
    if scene.dividers:
        out.append(f"gsave {rgb_cmd(th.divider_color)} 1.5 setlinewidth [5 3] 0 setdash")
        for d in scene.dividers:
            out.append(f"{px(d.x2):.2f} {py(d.y2):.2f} {px(d.x1):.2f} {py(d.y1):.2f} L")
        out.append("grestore")

    # 3. Bonds
    for b in scene.bonds:
        col = _bond_color(b.role, th)
        out.append("gsave")
        out.append(rgb_cmd(col))
        if b.role == "elastic":
            out.append("[4 3] 0 setdash")
        for x1, y1, x2, y2, w_sc in _bond_parallel_segments(b):
            sw = max(1.2, b.width * w_sc * (scale / 11.5))
            out.append(f"{sw:.2f} setlinewidth {px(x2):.2f} {py(y2):.2f} {px(x1):.2f} {py(y1):.2f} L")
        out.append("grestore")

    # 4. Interaction lines & distance labels
    for il in scene.interaction_lines:
        col = _interaction_color(il.kind, th)
        out.append("gsave")
        out.append(rgb_cmd(col))
        if il.kind == "covalent":
            out.append("2.2 setlinewidth")
        elif il.kind == "metal":
            out.append("1.5 setlinewidth [2 3] 0 setdash")
        else:
            out.append("1.5 setlinewidth [4 3] 0 setdash")
        out.append(f"{px(il.x2):.2f} {py(il.y2):.2f} {px(il.x1):.2f} {py(il.y1):.2f} L")
        out.append("grestore")
        if il.distance is not None and il.label_pos is not None:
            lx, ly = px(il.label_pos[0]), py(il.label_pos[1])
            out.append(f"{rgb_cmd(th.background)} {lx - 11:.2f} {ly - 5:.2f} 22 10 rectfill")
            out.append(f"{rgb_cmd(col)} /{th.font_ps_bold} findfont 8 scalefont setfont {lx:.2f} {ly - 2.6:.2f} moveto ({il.distance:.2f}) CT")

    # 5. Hydrophobic spoked arcs
    for arc in scene.hydrophobic_arcs:
        col = _arc_color(arc.role, th)
        pts, spokes = _spoked_arc_geometry(
            arc.cx, arc.cy, arc.radius, arc.angle_deg, arc.span_deg, arc.n_spokes, arc.spoke_length
        )
        out.append(f"gsave {rgb_cmd(col)} 1.5 setlinewidth newpath")
        out.append(f"{px(pts[0][0]):.2f} {py(pts[0][1]):.2f} moveto")
        for ptx, pty in pts[1:]:
            out.append(f"{px(ptx):.2f} {py(pty):.2f} lineto")
        out.append("stroke 1.1 setlinewidth")
        for x0, y0, x1, y1 in spokes:
            out.append(f"{px(x1):.2f} {py(y1):.2f} {px(x0):.2f} {py(y0):.2f} L")
        out.append("grestore")

    # 6. Atom spheres + hydrophobic rim ticks + atom names
    for at in scene.atoms:
        if at.hydrophobic_angles:
            out.append(f"gsave {rgb_cmd(th.hydrophobic_arc)} 0.9 setlinewidth")
            for ang in at.hydrophobic_angles:
                for x0, y0, x1, y1 in _atom_rim_spokes(at.x, at.y, at.radius, ang):
                    out.append(f"{px(x1):.2f} {py(y1):.2f} {px(x0):.2f} {py(y0):.2f} L")
            out.append("grestore")
        col = _atom_color(at.element, at.role, th)
        ax, ay, ar = px(at.x), py(at.y), at.radius * scale
        out.append(f"{rgb_cmd(col)} {ax:.2f} {ay:.2f} {ar:.2f} C")
        out.append(f"0.08 0.08 0.08 setrgbcolor 0.7 setlinewidth {ax:.2f} {ay:.2f} {ar:.2f} CS")
        if at.label_pos is not None and at.atom_name:
            lx, ly = px(at.label_pos[0]), py(at.label_pos[1])
            out.append(
                f"{rgb_cmd(th.atom_name_text)} /{th.font_ps} findfont 6.8 scalefont setfont "
                f"{lx:.2f} {ly - 2.0:.2f} moveto ({_ps_escape(at.atom_name)}) CT"
            )

    # 7. CDR brackets
    for br in scene.cdr_brackets:
        col = th.cdr_colors.get(br.loop, "#334155")
        out.append(f"gsave {rgb_cmd(col)} 1.4 setlinewidth")
        if br.orientation == "horizontal":
            x1p, x2p, yp = px(br.x1), px(br.x2), py(br.y)
            out.append(f"newpath {x1p:.2f} {yp + 5:.2f} moveto {x1p:.2f} {yp:.2f} lineto {x2p:.2f} {yp:.2f} lineto {x2p:.2f} {yp + 5:.2f} lineto stroke")
            out.append(f"/{th.font_ps_bold} findfont 9.5 scalefont setfont {0.5 * (x1p + x2p):.2f} {yp - 12:.2f} moveto ({_ps_escape(br.label)}) CT")
        else:
            xp, y1p, y2p = px(br.x1), py(br.y), py(br.x2)
            out.append(f"newpath {xp + 5:.2f} {y1p:.2f} moveto {xp:.2f} {y1p:.2f} lineto {xp:.2f} {y2p:.2f} lineto {xp + 5:.2f} {y2p:.2f} lineto stroke")
            out.append(f"/{th.font_ps_bold} findfont 9.0 scalefont setfont {xp - 8:.2f} {0.5 * (y1p + y2p):.2f} moveto ({_ps_escape(br.label)}) RT")
        out.append("grestore")

    # 8. Text labels & title
    for lb in scene.labels:
        col = _label_color(lb.role, th)
        font = th.font_ps_bold if lb.bold else th.font_ps
        fs = lb.font_size * (scale / 25.0)
        align_op = {"center": "CT", "left": "show", "right": "RT"}[lb.align]
        out.append(
            f"{rgb_cmd(col)} /{font} findfont {fs:.1f} scalefont setfont "
            f"{px(lb.x):.2f} {py(lb.y) - fs * 0.32:.2f} moveto ({_ps_escape(lb.text)}) {align_op}"
        )
    if scene.title:
        out.append(
            f"{rgb_cmd(th.title_text)} /{th.font_ps_bold} findfont 12 scalefont setfont "
            f"{w_pt * 0.5:.2f} {h_pt - 18:.2f} moveto ({_ps_escape(scene.title)}) CT"
        )

    # 9. Legend
    if scene.show_legend:
        out.append(f"0.80 0.84 0.88 setrgbcolor 0.8 setlinewidth {w_pt - 14:.1f} 48 14 48 L")
        items_ps = [
            (th.ligand_bond if scene.mode == "ligplot" else th.domain1_bond, "Ligand / Domain 1", False),
            (th.nonligand_bond if scene.mode == "ligplot" else th.domain2_bond, "Protein / Domain 2", False),
            (th.hbond, "H-bond (A)", True),
            (th.hydrophobic_arc, "Hydrophobic arc", False),
        ]
        col_w = max(95.0, (w_pt - 28.0) / len(items_ps))
        for idx, (col, cap, dashed) in enumerate(items_ps):
            x0 = 18.0 + idx * col_w
            y0 = 26.0
            out.append(f"gsave {rgb_cmd(col)} 2.0 setlinewidth")
            if dashed:
                out.append("[3 2] 0 setdash")
            out.append(f"{x0 + 18:.1f} {y0:.1f} {x0:.1f} {y0:.1f} L grestore")
            out.append(
                f"0.12 0.16 0.23 setrgbcolor /{th.font_ps} findfont 8 scalefont setfont "
                f"{x0 + 23:.1f} {y0 - 2.6:.1f} moveto ({_ps_escape(cap)}) show"
            )

    out.append("showpage")
    out.append("%%EOF")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Matplotlib PNG / PDF Renderer (PSF/BSD permissive, zero LGPL Cairo)
# ---------------------------------------------------------------------------


def render_matplotlib(
    scene: Scene2D,
    out_path: Path,
    *,
    theme: ThemeName | Theme = "modern",
    dpi: int = 250,
) -> None:
    """Render a Scene2D via Matplotlib Agg to PNG or vector PDF."""
    th = get_theme(theme)
    fig_w = float(np.clip(scene.width * 0.42, 4.5, 22.0))
    fig_h = float(np.clip(scene.height * 0.42, 4.0, 22.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor(th.background)
    ax.set_facecolor(th.background)
    ax.set_xlim(scene.xmin, scene.xmax)
    ax.set_ylim(scene.ymin, scene.ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # 1. SASA halos
    for h in scene.sasa_halos:
        ax.add_patch(
            Circle((h.x, h.y), h.radius, facecolor=th.sasa_color, edgecolor="none", alpha=0.14 + 0.42 * h.rsa, zorder=1)
        )

    # 2. Dividers
    for d in scene.dividers:
        ax.plot([d.x1, d.x2], [d.y1, d.y2], color=th.divider_color, lw=1.4, ls=(0, (5, 3)), zorder=2)

    # 3. Bonds
    for b in scene.bonds:
        col = _bond_color(b.role, th)
        ls = (0, (4, 3)) if b.role == "elastic" else "-"
        for x1, y1, x2, y2, w_sc in _bond_parallel_segments(b):
            ax.plot([x1, x2], [y1, y2], color=col, lw=max(1.2, b.width * w_sc * 1.9), ls=ls, solid_capstyle="round", zorder=3)

    # 4. Interaction lines & distance pills
    for il in scene.interaction_lines:
        col = _interaction_color(il.kind, th)
        ls = "-" if il.kind == "covalent" else ((0, (2, 2.5)) if il.kind == "metal" else (0, (4, 3)))
        lw = 2.1 if il.kind == "covalent" else 1.4
        ax.plot([il.x1, il.x2], [il.y1, il.y2], color=col, lw=lw, ls=ls, zorder=4)
        if il.distance is not None and il.label_pos is not None:
            ax.text(
                il.label_pos[0],
                il.label_pos[1],
                f"{il.distance:.2f}",
                color=col,
                fontsize=7.2,
                fontfamily=th.font_mpl,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": th.background, "edgecolor": "none", "alpha": 0.88},
                zorder=8,
            )

    # 5. Hydrophobic spoked arcs
    for arc in scene.hydrophobic_arcs:
        col = _arc_color(arc.role, th)
        pts, spokes = _spoked_arc_geometry(
            arc.cx, arc.cy, arc.radius, arc.angle_deg, arc.span_deg, arc.n_spokes, arc.spoke_length
        )
        xs_a, ys_a = zip(*pts, strict=True)
        ax.plot(xs_a, ys_a, color=col, lw=1.45, solid_capstyle="round", zorder=4)
        for x0, y0, x1, y1 in spokes:
            ax.plot([x0, x1], [y0, y1], color=col, lw=1.05, solid_capstyle="round", zorder=4)

    # 6. Atom spheres + hydrophobic rim ticks + atom names
    for at in scene.atoms:
        for ang in at.hydrophobic_angles:
            for x0, y0, x1, y1 in _atom_rim_spokes(at.x, at.y, at.radius, ang):
                ax.plot([x0, x1], [y0, y1], color=th.hydrophobic_arc, lw=0.85, solid_capstyle="round", zorder=5)
        col = _atom_color(at.element, at.role, th)
        ax.add_patch(Circle((at.x, at.y), at.radius, facecolor=col, edgecolor="#111111", lw=0.75, zorder=6))
        ax.add_patch(
            Circle(
                (at.x - at.radius * 0.28, at.y + at.radius * 0.28),
                at.radius * 0.22,
                facecolor="#FFFFFF",
                edgecolor="none",
                alpha=0.35,
                zorder=7,
            )
        )
        if at.label_pos is not None and at.atom_name:
            ax.text(
                at.label_pos[0],
                at.label_pos[1],
                at.atom_name,
                color=th.atom_name_text,
                fontsize=5.8,
                fontfamily=th.font_mpl,
                ha="center",
                va="center",
                zorder=8,
            )

    # 7. CDR brackets
    for br in scene.cdr_brackets:
        col = th.cdr_colors.get(br.loop, "#334155")
        if br.orientation == "horizontal":
            ax.plot([br.x1, br.x1, br.x2, br.x2], [br.y + 0.22, br.y, br.y, br.y + 0.22], color=col, lw=1.4, zorder=7)
            ax.text(
                0.5 * (br.x1 + br.x2),
                br.y - 0.42,
                br.label,
                color=col,
                fontsize=9.2,
                fontfamily=th.font_mpl,
                fontweight="bold",
                ha="center",
                va="top",
                zorder=8,
            )
        else:
            ax.plot([br.x1 + 0.22, br.x1, br.x1, br.x1 + 0.22], [br.y, br.y, br.x2, br.x2], color=col, lw=1.4, zorder=7)
            ax.text(
                br.x1 - 0.32,
                0.5 * (br.y + br.x2),
                br.label,
                color=col,
                fontsize=8.8,
                fontfamily=th.font_mpl,
                fontweight="bold",
                ha="right",
                va="center",
                zorder=8,
            )

    # 8. Labels & title
    for lb in scene.labels:
        ax.text(
            lb.x,
            lb.y,
            lb.text,
            color=_label_color(lb.role, th),
            fontsize=lb.font_size * 0.88,
            fontfamily=th.font_mpl,
            fontweight="bold" if lb.bold else "normal",
            ha=lb.align,
            va="center",
            zorder=9,
        )
    if scene.title:
        ax.text(
            0.5 * (scene.xmin + scene.xmax),
            scene.ymax - 0.45,
            scene.title,
            color=th.title_text,
            fontsize=11.5,
            fontfamily=th.font_mpl,
            fontweight="bold",
            ha="center",
            va="top",
            zorder=9,
        )

    # 9. Legend bar at bottom
    if scene.show_legend:
        ly = scene.ymin + 1.55
        ax.plot([scene.xmin + 0.6, scene.xmax - 0.6], [ly + 0.55, ly + 0.55], color="#CBD5E1", lw=0.8, zorder=2)
        leg_items = [
            ("bond", th.ligand_bond if scene.mode == "ligplot" else th.domain1_bond, "Ligand bond" if scene.mode == "ligplot" else "Domain 1 / Antigen"),
            ("bond", th.nonligand_bond if scene.mode == "ligplot" else th.domain2_bond, "Non-ligand bond" if scene.mode == "ligplot" else "Domain 2 / Antibody"),
            ("hbond", th.hbond, "H-bond (A)"),
            ("arc", th.hydrophobic_arc, "Hydrophobic"),
        ]
        if scene.metrics.n_metal_bonds > 0:
            leg_items.append(("metal", th.metal_bond, "Metal"))
        if scene.metrics.n_salt_bridges > 0:
            leg_items.append(("hbond", th.salt_bridge, "Salt bridge"))
        if scene.show_sasa_legend:
            leg_items.append(("sasa", th.sasa_color, "SASA"))

        span_x = (scene.xmax - scene.xmin) - 1.4
        step_x = span_x / max(len(leg_items), 1)
        for idx, (sym, col, cap) in enumerate(leg_items):
            x0 = scene.xmin + 0.8 + idx * step_x
            if sym == "bond":
                ax.plot([x0, x0 + 0.75], [ly, ly], color=col, lw=2.6, solid_capstyle="round", zorder=5)
                ax.add_patch(Circle((x0, ly), 0.14, facecolor=th.element_colors["N"], edgecolor="#111", lw=0.5, zorder=6))
                ax.add_patch(Circle((x0 + 0.75, ly), 0.14, facecolor=th.element_colors["C"], edgecolor="#111", lw=0.5, zorder=6))
            elif sym == "hbond":
                ax.plot([x0, x0 + 0.75], [ly, ly], color=col, lw=1.6, ls=(0, (4, 3)), zorder=5)
                ax.add_patch(Circle((x0, ly), 0.13, facecolor=th.element_colors["N"], edgecolor="#111", lw=0.5, zorder=6))
                ax.add_patch(Circle((x0 + 0.75, ly), 0.13, facecolor=th.element_colors["O"], edgecolor="#111", lw=0.5, zorder=6))
            elif sym == "metal":
                ax.plot([x0, x0 + 0.75], [ly, ly], color=col, lw=1.5, ls=(0, (2, 2.5)), zorder=5)
                ax.add_patch(Circle((x0 + 0.37, ly), 0.15, facecolor=th.element_colors["METAL"], edgecolor="#111", lw=0.5, zorder=6))
            elif sym == "arc":
                pts_lg, spokes_lg = _spoked_arc_geometry(x0 + 0.38, ly - 0.12, 0.26, 90.0, 120.0, 6, 0.14)
                lxs, lys = zip(*pts_lg, strict=True)
                ax.plot(lxs, lys, color=col, lw=1.4, solid_capstyle="round", zorder=5)
                for sx0, sy0, sx1, sy1 in spokes_lg:
                    ax.plot([sx0, sx1], [sy0, sy1], color=col, lw=0.9, solid_capstyle="round", zorder=5)
            elif sym == "sasa":
                ax.add_patch(Circle((x0 + 0.37, ly), 0.24, facecolor=col, edgecolor="none", alpha=0.45, zorder=5))
                ax.add_patch(Circle((x0 + 0.37, ly), 0.12, facecolor=th.element_colors["C"], edgecolor="none", zorder=6))
            ax.text(x0 + 0.98, ly, cap, color="#1E293B", fontsize=7.4, fontfamily=th.font_mpl, ha="left", va="center", zorder=8)

    # Suppress unused import warning on FancyBboxPatch
    _ = FancyBboxPatch
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08, facecolor=th.background)
    plt.close(fig)


def save_scene(
    scene: Scene2D,
    output: str | Path,
    *,
    theme: ThemeName | Theme = "modern",
    dpi: int = 250,
) -> Path:
    """Save a Scene2D to .ps, .eps, .svg, .pdf, or .png based on file extension."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()
    if ext == ".svg":
        out.write_text(render_svg(scene, theme=theme), encoding="utf-8")
    elif ext in (".ps", ".eps"):
        out.write_text(render_postscript(scene, theme=theme), encoding="utf-8")
    elif ext in (".png", ".pdf"):
        render_matplotlib(scene, out, theme=theme, dpi=dpi)
    else:
        raise ValueError(f"Unsupported output extension {ext!r}; use .ps, .eps, .svg, .pdf, or .png")
    return out


def write_contacts_tsv(contacts: ContactSummary, output: str | Path) -> Path:
    """Write all detected interactions to a clean machine-readable TSV table."""
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "kind\tresidue_a\tatom_a\tresidue_b\tatom_b\tdistance_A\th_distance_A\tdha_angle_deg\tdonor_side"
    ]
    all_recs = (
        contacts.covalent_bonds
        + contacts.disulfide_bonds
        + contacts.metal_bonds
        + contacts.hbonds
        + contacts.salt_bridges
        + contacts.water_hbonds
        + contacts.hydrophobic
    )
    for r in all_recs:
        hd = f"{r.h_distance:.3f}" if r.h_distance is not None else ""
        ang = f"{r.dha_angle:.1f}" if r.dha_angle is not None else ""
        rows.append(
            f"{r.kind}\t{r.residue_a.short_id()}\t{r.atom_name_a}\t"
            f"{r.residue_b.short_id()}\t{r.atom_name_b}\t{r.distance:.3f}\t{hd}\t{ang}\t{r.donor_side}"
        )
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out
