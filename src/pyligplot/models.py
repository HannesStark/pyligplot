"""Core data structures for pyligplot structures, interactions, CDRs, and 2D vector scenes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True, order=True)
class ResidueKey:
    """Unique identifier for a residue in a macromolecular structure.

    Preserves multi-character mmCIF chain IDs, negative residue numbers, and PDB
    insertion codes so residues such as antibody ``100A`` never collide.
    """

    chain_id: str
    res_id: int
    ins_code: str = ""
    res_name: str = ""

    def label(self, *, include_chain: bool = True, title_case: bool = True) -> str:
        """Format a LigPlot+-style residue label such as ``Arg37(B)`` or ``Trp100A(H)``."""
        name = self.res_name.strip()
        if title_case and len(name) == 3 and name.isalpha():
            name = name[0].upper() + name[1:].lower()
        num = f"{self.res_id}{self.ins_code.strip()}"
        if include_chain and self.chain_id.strip():
            return f"{name}{num}({self.chain_id.strip()})"
        return f"{name}{num}"

    def short_id(self) -> str:
        """Compact unambiguous identifier ``CHAIN:RESNAME:RESID[ICODE]``."""
        return f"{self.chain_id}:{self.res_name}:{self.res_id}{self.ins_code}"


@dataclass(frozen=True)
class BondRecord:
    """An intramolecular or intermolecular chemical/coordination bond."""

    atom_i: int
    atom_j: int
    order: int = 1
    kind: Literal["covalent", "aromatic", "elastic", "metal", "disulfide"] = "covalent"


@dataclass(frozen=True)
class LigandCandidate:
    """A discovered ligand/cofactor/metal/glycan unit in a structure."""

    residues: tuple[ResidueKey, ...]
    category: Literal[
        "organic_ligand",
        "cofactor",
        "glycan",
        "peptide_ligand",
        "catalytic_metal",
        "buffer_salt",
        "water",
    ]
    n_heavy_atoms: int
    covalent_to_polymer: bool = False

    @property
    def primary(self) -> ResidueKey:
        return self.residues[0]

    @property
    def display_name(self) -> str:
        if len(self.residues) == 1:
            return self.residues[0].label()
        names = "-".join(r.label() for r in self.residues[:3])
        if len(self.residues) > 3:
            names += f"+{len(self.residues) - 3}"
        return names


InteractionKind = Literal[
    "hbond",
    "salt_bridge",
    "metal",
    "covalent",
    "disulfide",
    "hydrophobic",
    "water_bridge",
]


@dataclass(frozen=True)
class InteractionRecord:
    """A detected atomic contact between two sides of a complex."""

    kind: InteractionKind
    atom_a: int
    atom_b: int
    residue_a: ResidueKey
    residue_b: ResidueKey
    atom_name_a: str
    atom_name_b: str
    distance: float
    h_distance: float | None = None
    dha_angle: float | None = None
    haa_angle: float | None = None
    donor_side: Literal["a", "b", "none"] = "none"
    water_residue: ResidueKey | None = None


@dataclass(frozen=True)
class ContactDiagnostic:
    """Record for a rejected polar pair or near-miss H-bond for transparency."""

    residue_a: ResidueKey
    residue_b: ResidueKey
    atom_name_a: str
    atom_name_b: str
    distance: float
    reason: str


@dataclass
class ContactSummary:
    """Complete set of detected interactions for LIGPLOT, DIMPLOT, or Antibody mode."""

    hbonds: list[InteractionRecord] = field(default_factory=list)
    salt_bridges: list[InteractionRecord] = field(default_factory=list)
    metal_bonds: list[InteractionRecord] = field(default_factory=list)
    covalent_bonds: list[InteractionRecord] = field(default_factory=list)
    disulfide_bonds: list[InteractionRecord] = field(default_factory=list)
    hydrophobic: list[InteractionRecord] = field(default_factory=list)
    waters: list[ResidueKey] = field(default_factory=list)
    water_hbonds: list[InteractionRecord] = field(default_factory=list)
    rejected: list[ContactDiagnostic] = field(default_factory=list)
    near_misses: list[ContactDiagnostic] = field(default_factory=list)

    def explicit_residue_bonds(self) -> list[InteractionRecord]:
        """All directed non-hydrophobic residue-linking interactions drawn with lines."""
        return (
            self.hbonds
            + self.salt_bridges
            + self.metal_bonds
            + self.covalent_bonds
            + self.disulfide_bonds
        )


CDRScheme = Literal["kabat", "chothia", "imgt", "north"]
CDRLoop = Literal["H1", "H2", "H3", "L1", "L2", "L3", "FR"]


@dataclass
class CDRAnnotation:
    """CDR loop and scheme numbering assignment for an antibody chain or scFv domain."""

    chain_id: str
    chain_type: Literal["H", "L", "VHH", "scFv"]
    scheme: CDRScheme
    residue_to_loop: dict[ResidueKey, CDRLoop] = field(default_factory=dict)
    residue_to_scheme_num: dict[ResidueKey, str] = field(default_factory=dict)
    ordered_residues: list[ResidueKey] = field(default_factory=list)
    method: Literal["sequence", "pre_numbered"] = "sequence"


# ---------------------------------------------------------------------------
# Renderer-agnostic 2D vector scene primitives (shared by PS, SVG, PDF, PNG)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SASAHalo2D:
    """Optional NACCESS-style solvent-accessibility shading disc behind an atom."""

    x: float
    y: float
    radius: float
    rsa: float  # 0.0 (buried) to 1.0 (fully solvent-exposed)


@dataclass(frozen=True)
class Bond2D:
    """A 2D covalent, double, triple, aromatic, or elastic bond segment."""

    x1: float
    y1: float
    x2: float
    y2: float
    order: int = 1
    role: Literal[
        "ligand",
        "nonligand",
        "domain1",
        "domain2",
        "covalent",
        "elastic",
        "cdr_H1",
        "cdr_H2",
        "cdr_H3",
        "cdr_L1",
        "cdr_L2",
        "cdr_L3",
        "cdr_FR",
    ] = "ligand"
    width: float = 1.0
    ring_center: tuple[float, float] | None = None


@dataclass(frozen=True)
class InteractionLine2D:
    """A dashed or solid intermolecular interaction line with optional distance pill."""

    x1: float
    y1: float
    x2: float
    y2: float
    kind: Literal["hbond", "salt_bridge", "metal", "covalent", "disulfide", "water_hbond"]
    distance: float | None = None
    label_pos: tuple[float, float] | None = None


@dataclass(frozen=True)
class Atom2D:
    """A drawn 2D atom sphere with optional element label and hydrophobic spoke ticks."""

    x: float
    y: float
    radius: float
    element: str
    atom_name: str
    role: Literal["ligand", "nonligand", "water", "metal"] = "ligand"
    hydrophobic_angles: tuple[float, ...] = ()
    label_pos: tuple[float, float] | None = None


@dataclass(frozen=True)
class HydrophobicArc2D:
    """Classic LigPlot+ spoked eyelash arc representing a hydrophobic-only residue."""

    cx: float
    cy: float
    radius: float
    angle_deg: float  # direction the concave side / spokes face (toward contacted atoms)
    span_deg: float = 110.0
    n_spokes: int = 11
    spoke_length: float = 0.42
    label: str = ""
    label_x: float = 0.0
    label_y: float = 0.0
    role: Literal[
        "nonligand",
        "domain1",
        "domain2",
        "cdr_H1",
        "cdr_H2",
        "cdr_H3",
        "cdr_L1",
        "cdr_L2",
        "cdr_L3",
        "cdr_FR",
    ] = "nonligand"


@dataclass(frozen=True)
class DividerLine2D:
    """Horizontal or vertical dashed interface line used in DIMPLOT and Antibody plots."""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class TextLabel2D:
    """A positioned text label (residue title, CDR loop header, diagram title, or caption)."""

    x: float
    y: float
    text: str
    font_size: float
    role: Literal[
        "ligand_res",
        "nonligand_res",
        "domain1_res",
        "domain2_res",
        "water_res",
        "metal_res",
        "title",
        "caption",
        "cdr_H1",
        "cdr_H2",
        "cdr_H3",
        "cdr_L1",
        "cdr_L2",
        "cdr_L3",
        "cdr_FR",
        "domain_header",
    ] = "nonligand_res"
    bold: bool = True
    align: Literal["center", "left", "right"] = "center"
    box_w: float = 0.0
    box_h: float = 0.0


@dataclass(frozen=True)
class CDRBracket2D:
    """Clean bracket and loop label underneath a contiguous Antibody CDR loop group."""

    x1: float
    x2: float
    y: float
    loop: CDRLoop
    label: str
    orientation: Literal["horizontal", "vertical"] = "horizontal"


@dataclass(frozen=True)
class LayoutMetrics:
    """Quantitative layout quality diagnostics computed on every generated 2D diagram."""

    hard_atom_overlaps: int = 0
    arc_atom_overlaps: int = 0
    label_overlaps: int = 0
    hbond_crossings: int = 0
    hbond_bond_cuts: int = 0
    n_hbonds: int = 0
    n_salt_bridges: int = 0
    n_metal_bonds: int = 0
    n_covalent_bonds: int = 0
    n_disulfide_bonds: int = 0
    n_hydrophobic_residues: int = 0
    n_waters: int = 0
    n_rows: int = 1


@dataclass
class Scene2D:
    """Complete renderer-agnostic 2D diagram scene."""

    mode: Literal["ligplot", "dimplot", "antibody"]
    title: str
    subtitle: str = ""
    width: float = 20.0
    height: float = 20.0
    xmin: float = -10.0
    xmax: float = 10.0
    ymin: float = -10.0
    ymax: float = 10.0
    sasa_halos: list[SASAHalo2D] = field(default_factory=list)
    dividers: list[DividerLine2D] = field(default_factory=list)
    bonds: list[Bond2D] = field(default_factory=list)
    interaction_lines: list[InteractionLine2D] = field(default_factory=list)
    hydrophobic_arcs: list[HydrophobicArc2D] = field(default_factory=list)
    atoms: list[Atom2D] = field(default_factory=list)
    labels: list[TextLabel2D] = field(default_factory=list)
    cdr_brackets: list[CDRBracket2D] = field(default_factory=list)
    show_legend: bool = True
    show_sasa_legend: bool = False
    metrics: LayoutMetrics = field(default_factory=LayoutMetrics)
    warnings: list[str] = field(default_factory=list)

    def normalize_bounds(self, margin: float = 1.6, legend_height: float = 2.6) -> None:
        """Compute tight bounding box across all visual primitives plus margin and legend."""
        xs: list[float] = []
        ys: list[float] = []
        for a in self.atoms:
            r = a.radius + (0.35 if a.hydrophobic_angles else 0.0)
            xs.extend((a.x - r, a.x + r))
            ys.extend((a.y - r, a.y + r))
        for b in self.bonds:
            xs.extend((b.x1, b.x2))
            ys.extend((b.y1, b.y2))
        for h in self.hydrophobic_arcs:
            r = h.radius + h.spoke_length
            xs.extend((h.cx - r, h.cx + r, h.label_x - 1.2, h.label_x + 1.2))
            ys.extend((h.cy - r, h.cy + r, h.label_y - 0.5, h.label_y + 0.5))
        for d in self.dividers:
            xs.extend((d.x1, d.x2))
            ys.extend((d.y1, d.y2))
        for lb in self.labels:
            hw = max(lb.box_w * 0.5, len(lb.text) * lb.font_size * 0.032)
            hh = max(lb.box_h * 0.5, lb.font_size * 0.055)
            xs.extend((lb.x - hw, lb.x + hw))
            ys.extend((lb.y - hh, lb.y + hh))
        for br in self.cdr_brackets:
            if br.orientation == "horizontal":
                xs.extend((br.x1, br.x2))
                ys.extend((br.y - 0.9, br.y + 0.3))
            else:
                xs.extend((br.x1 - 1.2, br.x1 + 0.6))
                ys.extend((br.y - 0.5, br.x2 + 0.5))
        if not xs:
            xs, ys = [-5.0, 5.0], [-5.0, 5.0]
        self.xmin = float(np.min(xs)) - margin
        self.xmax = float(np.max(xs)) + margin
        extra_bottom = legend_height if self.show_legend else 0.0
        self.ymin = float(np.min(ys)) - margin - extra_bottom
        self.ymax = float(np.max(ys)) + margin + (1.4 if self.title else 0.0)
        self.width = max(self.xmax - self.xmin, 6.0)
        self.height = max(self.ymax - self.ymin, 6.0)
