"""HBPLUS-compatible contact detection with Hydride H-placement and RDKit chemistry."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import biotite.structure as struc
import hydride
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from pyligplot.models import ContactDiagnostic, ContactSummary, InteractionRecord, ResidueKey
from pyligplot.structure import (
    METAL_ELEMENTS,
    MODIFIED_AA_PARENT,
    SALT_AND_BUFFER_NAMES,
    WATER_NAMES,
    LoadedStructure,
    build_rdkit_mol_for_residues,
)

logger = logging.getLogger(__name__)

# Heavy-atom donor / acceptor / charge tables for standard amino acids (heavy atom names)
_AA_DONORS: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2"},
    "ASN": {"ND2"},
    "CYS": {"SG"},
    "GLN": {"NE2"},
    "HIS": {"ND1", "NE2"},
    "LYS": {"NZ"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TRP": {"NE1"},
    "TYR": {"OH"},
}

_AA_ACCEPTORS: dict[str, set[str]] = {
    "ASN": {"OD1"},
    "ASP": {"OD1", "OD2"},
    "CYS": {"SG"},
    "GLN": {"OE1"},
    "GLU": {"OE1", "OE2"},
    "HIS": {"ND1", "NE2"},
    "MET": {"SD"},
    "SER": {"OG"},
    "THR": {"OG1"},
    "TYR": {"OH"},
}

_AA_POS_ATOMS: dict[str, set[str]] = {
    "ARG": {"NE", "NH1", "NH2", "CZ"},
    "LYS": {"NZ"},
    "HIS": {"ND1", "NE2"},
}

_AA_NEG_ATOMS: dict[str, set[str]] = {
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}

# Nucleic acid polar donor / acceptor atoms (bases + sugar + phosphate)
_NA_DONORS: dict[str, set[str]] = {
    "A": {"N6", "O2'", "O3'", "O5'"},
    "DA": {"N6", "O3'", "O5'"},
    "G": {"N1", "N2", "O2'", "O3'", "O5'"},
    "DG": {"N1", "N2", "O3'", "O5'"},
    "C": {"N4", "O2'", "O3'", "O5'"},
    "DC": {"N4", "O3'", "O5'"},
    "U": {"N3", "O2'", "O3'", "O5'"},
    "DT": {"N3", "O3'", "O5'"},
}

_NA_ACCEPTORS: dict[str, set[str]] = {
    "A": {"N1", "N3", "N7", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "DA": {"N1", "N3", "N7", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "G": {"N3", "N7", "O6", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "DG": {"N3", "N7", "O6", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "C": {"N3", "O2", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "DC": {"N3", "O2", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "U": {"O2", "O4", "O2'", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
    "DT": {"O2", "O4", "O3'", "O4'", "O5'", "OP1", "OP2", "O1P", "O2P"},
}

_NA_NEG_ATOMS: frozenset[str] = frozenset({"OP1", "OP2", "O1P", "O2P"})

_POLAR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S", "F"})
_HYDROPHOBIC_ELEMENTS: frozenset[str] = frozenset({"C", "S"})
_LIGAND_HYDROPHOBIC_ELEMENTS: frozenset[str] = frozenset({"C", "S", "CL", "BR", "I"})
_METAL_DONOR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S", "CL", "F"})

# Element-specific metal coordination distance cutoffs (Angstroms)
_METAL_CUTOFFS: dict[str, float] = {
    "MG": 2.60,
    "ZN": 2.65,
    "FE": 2.65,
    "MN": 2.70,
    "CU": 2.65,
    "CO": 2.65,
    "NI": 2.65,
    "CA": 2.85,
    "NA": 2.85,
    "K": 3.10,
    "CD": 2.80,
    "HG": 2.80,
    "SR": 2.95,
    "BA": 3.05,
}


@dataclass(frozen=True)
class ContactParams:
    """Geometric thresholds matching LigPlot+ / HBPLUS defaults (`defaults.par`)."""

    hb_da_max: float = 3.35  # HBPLUS_DPARAM
    hb_ha_max: float = 2.70  # HBPLUS_HPARAM
    hb_min_angle: float = 90.0  # D-H...A, H...A-AA, D...A-AA minimum angle (deg)
    nb_min: float = 2.90  # HBPLUS_NB_HPARAM (used as soft floor for non-bonded contacts)
    nb_max: float = 3.90  # HBPLUS_NB_DPARAM
    salt_bridge_max: float = 4.00
    metal_max: float = 2.80
    covalent_max: float = 1.95
    disulfide_max: float = 2.35
    include_waters: bool = True
    filter_waters: bool = True  # LigPlot+ rule: >= 2 H-bonds to ligand or bridging both sides
    include_salts: bool = False  # Ignore bystander crystallization buffers/salts in pocket
    nonbonded_mode: str = "hbplus"  # "hbplus" (all non-H-bonded heavy <= nb_max) or "apolar" (C/S/halogens only)
    use_hydride: bool = True
    near_miss_margin: float = 0.25


@dataclass
class _AtomChemistry:
    """Per-atom polar/charge/hydrophobic roles and attached H/antecedent coordinates."""

    donors: set[int]
    acceptors: set[int]
    positive: set[int]
    negative: set[int]
    hydrophobic: set[int]
    antecedents: dict[int, list[np.ndarray]]
    donor_hydrogens: dict[int, list[np.ndarray]]


def _angle_deg(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
    """Return angle p1-vertex-p2 in degrees."""
    v1 = p1 - vertex
    v2 = p2 - vertex
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))


def _add_local_hydrogens(
    structure: LoadedStructure,
    relevant_residues: set[ResidueKey],
) -> dict[int, list[np.ndarray]]:
    """Run Hydride on the local interaction neighborhood to place optimal polar hydrogens.

    Scoping Hydride to contacting residues keeps runtime fast even on >100k-atom cryo-EM
    complexes and isolates any exotic CCD fragment warnings without failing the pipeline.
    """
    donor_h: dict[int, list[np.ndarray]] = {}
    if not relevant_residues:
        return donor_h

    # First harvest any explicit hydrogens already present in the input structure
    atoms = structure.atoms
    elems = np.char.upper(atoms.element.astype(str))
    is_h = np.isin(elems, ["H", "D", "T"])

    sub_indices_list = [structure.residue_to_indices[r] for r in relevant_residues if r in structure.residue_to_indices]
    if not sub_indices_list:
        return donor_h
    sub_indices = np.sort(np.concatenate(sub_indices_list))
    sub_set = set(sub_indices.tolist())

    if np.any(is_h[sub_indices]) and atoms.bonds is not None:
        raw = atoms.bonds.as_array()
        for row in raw:
            i, j = int(row[0]), int(row[1])
            if i not in sub_set or j not in sub_set:
                continue
            if is_h[i] and not is_h[j]:
                donor_h.setdefault(j, []).append(atoms.coord[i].copy())
            elif is_h[j] and not is_h[i]:
                donor_h.setdefault(i, []).append(atoms.coord[j].copy())

    # If most heavy polar atoms in neighborhood lack explicit H, run Hydride on heavy atoms
    heavy_sub = sub_indices[~is_h[sub_indices]]
    if len(heavy_sub) == 0:
        return donor_h

    polar_heavy = [i for i in heavy_sub if str(elems[i]) in _POLAR_ELEMENTS and not structure.is_water(structure.atom_to_residue[i])]
    if polar_heavy and sum(1 for i in polar_heavy if i in donor_h) >= 0.7 * len(polar_heavy):
        return donor_h

    # Build a clean non-water, non-metal heavy-atom subset for Hydride
    hydride_idx = np.array(
        [
            i
            for i in heavy_sub
            if not structure.is_water(structure.atom_to_residue[i])
            and not structure.is_metal(structure.atom_to_residue[i])
            and str(elems[i]) not in METAL_ELEMENTS
        ],
        dtype=np.int64,
    )
    if len(hydride_idx) == 0:
        return donor_h

    sub_arr = atoms[hydride_idx].copy()
    if "charge" not in sub_arr.get_annotation_categories():
        sub_arr.set_annotation("charge", np.zeros(len(sub_arr), dtype=int))
    if sub_arr.bonds is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sub_arr.bonds = struc.connect_via_residue_names(sub_arr, inter_residue=True)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            protonated, mask = hydride.add_hydrogen(sub_arr)
            # Relax rotatable polar hydrogens (-OH, -NH3+, -SH) to optimize H-bond orientations
            try:
                protonated.coord = hydride.relax_hydrogen(protonated, iterations=50)
            except Exception as relax_exc:
                logger.debug("Hydride relax_hydrogen skipped: %s", relax_exc)
        # Map heavy-atom positions in protonated array back to global structure indices
        orig_in_prot = np.flatnonzero(mask)
        if len(orig_in_prot) == len(hydride_idx) and protonated.bonds is not None:
            prot_to_global = {int(p_i): int(hydride_idx[k]) for k, p_i in enumerate(orig_in_prot)}
            prot_elems = np.char.upper(protonated.element.astype(str))
            raw_b = protonated.bonds.as_array()
            for row in raw_b:
                i, j = int(row[0]), int(row[1])
                if prot_elems[i] == "H" and j in prot_to_global:
                    g_j = prot_to_global[j]
                    if g_j not in donor_h:
                        donor_h.setdefault(g_j, []).append(protonated.coord[i].copy())
                elif prot_elems[j] == "H" and i in prot_to_global:
                    g_i = prot_to_global[i]
                    if g_i not in donor_h:
                        donor_h.setdefault(g_i, []).append(protonated.coord[j].copy())
    except Exception as exc:
        logger.debug("Hydride local protonation fallback triggered: %s", exc)

    return donor_h


def _perceive_chemistry(
    structure: LoadedStructure,
    relevant_residues: set[ResidueKey],
    ligand_residues: set[ResidueKey],
    *,
    smiles: str | None = None,
    use_hydride: bool = True,
) -> _AtomChemistry:
    """Assign donor, acceptor, formal/ionizable charge, hydrophobic, and antecedent roles."""
    donors: set[int] = set()
    acceptors: set[int] = set()
    positive: set[int] = set()
    negative: set[int] = set()
    hydrophobic: set[int] = set()
    antecedents: dict[int, list[np.ndarray]] = {}

    atoms = structure.atoms
    elems = np.char.upper(atoms.element.astype(str))
    is_h = np.isin(elems, ["H", "D", "T"])

    # Heavy-atom neighbor map (for antecedents and hydrophobic C/S typing)
    heavy_adj: dict[int, list[int]] = {}
    for b in structure.bond_records:
        if b.kind == "metal":
            continue
        if is_h[b.atom_i] or is_h[b.atom_j]:
            continue
        heavy_adj.setdefault(b.atom_i, []).append(b.atom_j)
        heavy_adj.setdefault(b.atom_j, []).append(b.atom_i)

    donor_h = _add_local_hydrogens(structure, relevant_residues) if use_hydride else {}

    # Track polymer termini for N-term (+) / C-term (-) classification
    chain_first_last: dict[str, tuple[ResidueKey, ResidueKey]] = {}
    for ch in structure.protein_chains:
        cres = structure.chain_residues(ch, polymer_only=True)
        if cres:
            chain_first_last[ch] = (cres[0], cres[-1])

    # Pre-build RDKit mol for non-polymer ligand residues for exact donor/acceptor/charge typing
    rdkit_typed: set[int] = set()
    non_poly_ligs = [r for r in ligand_residues if not structure.is_polymer_residue(r) and not structure.is_metal(r)]
    if non_poly_ligs:
        mol, rd_to_struct = build_rdkit_mol_for_residues(structure, non_poly_ligs, smiles=smiles)
        if mol is not None:
            # SMARTS-based ionizable group typing for ligands (carboxylates, phosphates, sulfonates, amines, guanidiniums)
            neg_smarts = [
                Chem.MolFromSmarts("[CX3](=O)[O-,OH]"),
                Chem.MolFromSmarts("[PX4](=O)([O-,OH])"),
                Chem.MolFromSmarts("[SX4](=O)(=O)[O-,OH]"),
            ]
            pos_smarts = [
                Chem.MolFromSmarts("[NX3,NX4+;!$(NC=O);!$(NS=O);!$(Nc)]"),
                Chem.MolFromSmarts("[NX3][CX3](=[NX3,NX4+])[NX3]"),
            ]
            neg_rd: set[int] = set()
            pos_rd: set[int] = set()
            for pat in neg_smarts:
                if pat is not None:
                    for match in mol.GetSubstructMatches(pat):
                        for r_idx in match:
                            if mol.GetAtomWithIdx(r_idx).GetAtomicNum() == 8:
                                neg_rd.add(r_idx)
            for pat in pos_smarts:
                if pat is not None:
                    for match in mol.GetSubstructMatches(pat):
                        for r_idx in match:
                            if mol.GetAtomWithIdx(r_idx).GetAtomicNum() == 7:
                                pos_rd.add(r_idx)

            for r_idx, s_idx in rd_to_struct.items():
                atom = mol.GetAtomWithIdx(r_idx)
                z = atom.GetAtomicNum()
                chg = atom.GetFormalCharge()
                tot_h = atom.GetTotalNumHs(includeNeighbors=True)
                rdkit_typed.add(s_idx)

                if z in (7, 8, 16):  # N, O, S
                    if tot_h > 0 or s_idx in donor_h:
                        donors.add(s_idx)
                    # Acceptor unless positively charged quaternary N or pyrrole/amide-like without lone pair
                    if z == 8:
                        acceptors.add(s_idx)
                    elif z == 7:
                        is_quat = chg > 0 and atom.GetTotalDegree() >= 4
                        is_pyrrole = atom.GetIsAromatic() and tot_h > 0 and chg == 0
                        if not is_quat and not is_pyrrole:
                            acceptors.add(s_idx)
                    elif z == 16 and chg <= 0:
                        acceptors.add(s_idx)
                elif z == 9:  # Organic F weak acceptor
                    acceptors.add(s_idx)

                if chg > 0 or r_idx in pos_rd:
                    positive.add(s_idx)
                if chg < 0 or r_idx in neg_rd:
                    negative.add(s_idx)
                if z in (6, 16, 17, 35, 53):  # C, S, Cl, Br, I
                    # Exclude carbonyl/carboxylate/guanidinium carbons bonded exclusively to >=2 polar atoms?
                    # Classic HBPLUS counts C/S non-bonded contacts inclusively; keep C bonded to <=2 polar atoms
                    polar_nbs = sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() in (7, 8, 9))
                    if z != 6 or polar_nbs <= 2:
                        hydrophobic.add(s_idx)

    for rk in relevant_residues:
        idxs = structure.residue_to_indices.get(rk)
        if idxs is None:
            continue
        rn = rk.res_name.upper()
        parent_aa = MODIFIED_AA_PARENT.get(rn, rn)
        is_water = rn in WATER_NAMES
        is_prot = structure.is_protein_residue(rk)
        is_na = structure.is_nucleic_residue(rk)
        is_lig = rk in ligand_residues
        first_last = chain_first_last.get(rk.chain_id)

        for idx in idxs:
            idx = int(idx)
            if is_h[idx]:
                continue
            el = str(elems[idx])
            an = str(atoms.atom_name[idx]).strip()

            # Antecedent coordinates from heavy-atom covalent neighbors
            nbs = heavy_adj.get(idx, [])
            if nbs:
                antecedents[idx] = [atoms.coord[nb] for nb in nbs]

            if is_water:
                if el == "O":
                    donors.add(idx)
                    acceptors.add(idx)
                continue

            if structure.is_metal(rk) or el in METAL_ELEMENTS:
                continue

            if idx in rdkit_typed:
                continue

            if is_prot:
                # Backbone polar atoms
                if an == "N":
                    if parent_aa != "PRO" or (first_last is not None and rk == first_last[0]):
                        donors.add(idx)
                    if first_last is not None and rk == first_last[0]:
                        positive.add(idx)
                elif an in ("O", "OXT"):
                    acceptors.add(idx)
                    if an == "OXT" or (first_last is not None and rk == first_last[1] and an == "O"):
                        negative.add(idx)
                # Sidechain polar & charged atoms
                if an in _AA_DONORS.get(parent_aa, set()):
                    donors.add(idx)
                if an in _AA_ACCEPTORS.get(parent_aa, set()):
                    acceptors.add(idx)
                if an in _AA_POS_ATOMS.get(parent_aa, set()):
                    positive.add(idx)
                if an in _AA_NEG_ATOMS.get(parent_aa, set()):
                    negative.add(idx)
                # Handle PTM phosphorylated/sulfated oxygens on SEP/TPO/PTR/KCX
                if rn in ("SEP", "TPO", "PTR", "TYS") and el == "O" and an not in ("O", "OXT"):
                    acceptors.add(idx)
                    negative.add(idx)
                if el in _HYDROPHOBIC_ELEMENTS:
                    hydrophobic.add(idx)
            elif is_na:
                if an in _NA_DONORS.get(rn, set()):
                    donors.add(idx)
                if an in _NA_ACCEPTORS.get(rn, set()):
                    acceptors.add(idx)
                if an in _NA_NEG_ATOMS:
                    negative.add(idx)
                if el in _HYDROPHOBIC_ELEMENTS:
                    hydrophobic.add(idx)
            else:
                # Fallback for un-sanitized non-polymer residue / cofactor
                if el in ("N", "O", "S"):
                    if idx in donor_h or el in ("N", "O"):
                        donors.add(idx)
                    acceptors.add(idx)
                if el in (_LIGAND_HYDROPHOBIC_ELEMENTS if is_lig else _HYDROPHOBIC_ELEMENTS):
                    hydrophobic.add(idx)

    return _AtomChemistry(
        donors=donors,
        acceptors=acceptors,
        positive=positive,
        negative=negative,
        hydrophobic=hydrophobic,
        antecedents=antecedents,
        donor_hydrogens=donor_h,
    )


def _rotatable_cone_h(
    d_pos: np.ndarray,
    da_pos: np.ndarray,
    a_pos: np.ndarray,
    bond_len: float = 0.99,
    cone_angle_deg: float = 109.5,
) -> np.ndarray | None:
    """Analytical HBPLUS optimal hydrogen position on a terminal sp3 rotatable cone (DA-D-H)."""
    axis = d_pos - da_pos
    n_axis = float(np.linalg.norm(axis))
    if n_axis < 1e-6:
        return None
    u = axis / n_axis
    to_a = a_pos - d_pos
    perp = to_a - float(np.dot(to_a, u)) * u
    n_perp = float(np.linalg.norm(perp))
    if n_perp < 1e-6:
        # Pick any perpendicular unit vector when DA-D...A is collinear
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(u, ref)
        n_perp = float(np.linalg.norm(perp))
    v = perp / n_perp
    # Angle between (D - DA) and (H - D) is (180 - cone_angle_deg)
    theta = np.radians(180.0 - cone_angle_deg)
    return d_pos + bond_len * (np.cos(theta) * u + np.sin(theta) * v)


def _check_hbond_geometry(
    d_idx: int,
    a_idx: int,
    coords: np.ndarray,
    chem: _AtomChemistry,
    params: ContactParams,
) -> tuple[bool, float | None, float | None, float | None, str]:
    """Check HBPLUS-compatible H-bond geometry for donor d_idx -> acceptor a_idx.

    Supports both fixed explicit hydrogens (from input or Hydride) and HBPLUS-style
    analytical cone rotation for freely rotatable terminal donors (-OH, -SH, -NH3+).
    Returns (passed, h_distance, dha_angle, haa_angle, fail_reason).
    """
    d_pos = coords[d_idx]
    a_pos = coords[a_idx]
    da_dist = float(np.linalg.norm(d_pos - a_pos))
    if da_dist > params.hb_da_max:
        return False, None, None, None, f"D-A distance {da_dist:.2f} > {params.hb_da_max:.2f}"

    a_ants = chem.antecedents.get(a_idx, [])
    d_ants = chem.antecedents.get(d_idx, [])
    d_hs = list(chem.donor_hydrogens.get(d_idx, []))

    # For freely rotatable terminal sp3 donors (single heavy antecedent, e.g. Ser/Thr/Tyr -OH,
    # Lys -NH3+, sugar/ribose -OH), also test the analytical optimal cone H position like HBPLUS
    if len(d_ants) == 1 and d_hs:
        opt_h = _rotatable_cone_h(d_pos, d_ants[0], a_pos)
        if opt_h is not None:
            d_hs.append(opt_h)

    if d_hs:
        # Evaluate best explicit/cone H on donor
        best_pass: tuple[float, float, float] | None = None
        best_reason = "no H satisfied H...A/angle criteria"
        for h_pos in d_hs:
            ha_dist = float(np.linalg.norm(h_pos - a_pos))
            if ha_dist > params.hb_ha_max:
                best_reason = f"H-A distance {ha_dist:.2f} > {params.hb_ha_max:.2f}"
                continue
            dha = _angle_deg(d_pos, h_pos, a_pos)
            if dha < params.hb_min_angle:
                best_reason = f"D-H...A angle {dha:.1f} < {params.hb_min_angle:.1f}"
                continue
            haa_min = min((_angle_deg(h_pos, a_pos, aa) for aa in a_ants), default=180.0)
            daa_min = min((_angle_deg(d_pos, a_pos, aa) for aa in a_ants), default=180.0)
            if haa_min < params.hb_min_angle or daa_min < params.hb_min_angle:
                best_reason = f"H/D...A-AA angle {min(haa_min, daa_min):.1f} < {params.hb_min_angle:.1f}"
                continue
            if best_pass is None or ha_dist < best_pass[0]:
                best_pass = (ha_dist, dha, haa_min)
        if best_pass is not None:
            return True, best_pass[0], best_pass[1], best_pass[2], ""
        return False, None, None, None, best_reason

    # Heavy-atom geometric fallback (used for waters and any non-protonated ligand/exotic atom)
    if d_ants:
        ada_min = min(_angle_deg(da, d_pos, a_pos) for da in d_ants)
        if ada_min < params.hb_min_angle:
            return False, None, None, None, f"DA-D...A angle {ada_min:.1f} < {params.hb_min_angle:.1f}"
    if a_ants:
        daa_min = min(_angle_deg(d_pos, a_pos, aa) for aa in a_ants)
        if daa_min < params.hb_min_angle:
            return False, None, None, None, f"D...A-AA angle {daa_min:.1f} < {params.hb_min_angle:.1f}"
    return True, None, None, None, ""


def _evaluate_pair_hbond(
    i: int,
    j: int,
    coords: np.ndarray,
    chem: _AtomChemistry,
    params: ContactParams,
) -> tuple[bool, str, float | None, float | None, float | None, str]:
    """Evaluate H-bond in either direction (i->j or j->i).

    Returns (passed, donor_side, h_dist, dha_angle, haa_angle, fail_reason).
    """
    cand_a = i in chem.donors and j in chem.acceptors
    cand_b = j in chem.donors and i in chem.acceptors
    if not cand_a and not cand_b:
        return False, "none", None, None, None, "not a donor/acceptor pair"

    res_a = _check_hbond_geometry(i, j, coords, chem, params) if cand_a else None
    res_b = _check_hbond_geometry(j, i, coords, chem, params) if cand_b else None

    if res_a and res_a[0] and (not res_b or not res_b[0]):
        return True, "a", res_a[1], res_a[2], res_a[3], ""
    if res_b and res_b[0] and (not res_a or not res_a[0]):
        return True, "b", res_b[1], res_b[2], res_b[3], ""
    if res_a and res_a[0] and res_b and res_b[0]:
        # Prefer explicit-H direction with shorter H-A distance
        ha_a = res_a[1] if res_a[1] is not None else 9.9
        ha_b = res_b[1] if res_b[1] is not None else 9.9
        if ha_a <= ha_b:
            return True, "a", res_a[1], res_a[2], res_a[3], ""
        return True, "b", res_b[1], res_b[2], res_b[3], ""

    reasons = [r[4] for r in (res_a, res_b) if r is not None and r[4]]
    return False, "none", None, None, None, "; ".join(reasons) or "geometry failed"


def detect_interactions(
    structure: LoadedStructure,
    side_a_residues: list[ResidueKey],
    side_b_residues: list[ResidueKey] | None = None,
    *,
    mode: str = "ligplot",
    smiles: str | None = None,
    params: ContactParams | None = None,
) -> ContactSummary:
    """Detect all HBPLUS-compatible non-covalent, covalent, metal, and water interactions.

    In ``ligplot`` mode (``side_b_residues is None``), ``side_a_residues`` is the ligand
    and ``side_b`` is automatically ALL surrounding residues across ALL chains (fixing the
    classic single-chain pocket bug), excluding waters (handled separately for bridging)
    and optional bystander crystallization salts.

    In ``dimplot`` or ``antibody`` mode, ``side_a_residues`` is Domain 1 and
    ``side_b_residues`` is Domain 2.
    """
    cfg = params or ContactParams()
    summary = ContactSummary()

    side_a_set = set(side_a_residues)
    if not side_a_set:
        return summary

    if side_b_residues is None:
        side_b_set = {
            rk
            for rk in structure.residue_keys
            if rk not in side_a_set
            and not structure.is_water(rk)
            and (
                cfg.include_salts
                or rk.res_name.upper() not in SALT_AND_BUFFER_NAMES
                or structure.is_polymer_residue(rk)
            )
        }
    else:
        side_b_set = set(side_b_residues) - side_a_set

    idx_a = structure.heavy_indices(side_a_set)
    idx_b = structure.heavy_indices(side_b_set)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return summary

    coords = structure.atoms.coord
    elems = np.char.upper(structure.atoms.element.astype(str))
    atom_names = np.char.strip(structure.atoms.atom_name.astype(str))

    # Fast spatial pre-filter to locate contacting residues and nearby waters
    search_cutoff = max(cfg.nb_max, cfg.salt_bridge_max, cfg.hb_da_max + cfg.near_miss_margin, cfg.metal_max) + 0.2
    tree_a = cKDTree(coords[idx_a])
    tree_b = cKDTree(coords[idx_b])
    pair_lists = tree_a.query_ball_tree(tree_b, r=search_cutoff)

    candidate_pairs: list[tuple[int, int, float]] = []
    contacting_b_res: set[ResidueKey] = set()
    for local_i, b_hits in enumerate(pair_lists):
        if not b_hits:
            continue
        gi = int(idx_a[local_i])
        for local_j in b_hits:
            gj = int(idx_b[local_j])
            dist = float(np.linalg.norm(coords[gi] - coords[gj]))
            candidate_pairs.append((gi, gj, dist))
            contacting_b_res.add(structure.atom_to_residue[gj])

    # Identify candidate waters near side_a (and near contacting side_b for bridge detection)
    water_res_candidates: set[ResidueKey] = set()
    water_oxygens: np.ndarray = np.empty(0, dtype=np.int64)
    if cfg.include_waters:
        all_waters = [rk for rk in structure.residue_keys if structure.is_water(rk)]
        if all_waters:
            w_idx = structure.heavy_indices(all_waters)
            if len(w_idx) > 0:
                w_tree = cKDTree(coords[w_idx])
                w_hits_a = set(i for sub in tree_a.query_ball_tree(w_tree, r=cfg.hb_da_max) for i in sub)
                if w_hits_a:
                    water_oxygens = w_idx[sorted(w_hits_a)]
                    for wi in water_oxygens:
                        water_res_candidates.add(structure.atom_to_residue[int(wi)])
                    # Also pull side_b residues within H-bond distance of candidate waters
                    wb_hits = cKDTree(coords[water_oxygens]).query_ball_tree(tree_b, r=cfg.hb_da_max)
                    for hits in wb_hits:
                        for local_j in hits:
                            contacting_b_res.add(structure.atom_to_residue[int(idx_b[local_j])])

    # Also include any explicit _struct_conn links between side_a and side_b
    explicit_cov_pairs: set[tuple[int, int]] = set()
    explicit_disulf_pairs: set[tuple[int, int]] = set()
    explicit_metal_pairs: set[tuple[int, int]] = set()
    for link in structure.explicit_links:
        ra = structure.atom_to_residue[link.atom_i]
        rb = structure.atom_to_residue[link.atom_j]
        if (ra in side_a_set and rb in side_b_set) or (rb in side_a_set and ra in side_b_set):
            pair = (link.atom_i, link.atom_j) if ra in side_a_set else (link.atom_j, link.atom_i)
            contacting_b_res.add(structure.atom_to_residue[pair[1]])
            if link.conn_type == "covale":
                explicit_cov_pairs.add(pair)
            elif link.conn_type == "disulf":
                explicit_disulf_pairs.add(pair)
            elif link.conn_type == "metalc":
                explicit_metal_pairs.add(pair)

    relevant_residues = side_a_set | contacting_b_res | water_res_candidates
    chem = _perceive_chemistry(
        structure,
        relevant_residues,
        side_a_set if mode == "ligplot" else set(),
        smiles=smiles,
        use_hydride=cfg.use_hydride,
    )

    # Track direct covalent/metal/disulfide pairs so we don't also emit them as H-bonds/hydrophobic
    bonded_pairs: set[tuple[int, int]] = set()
    metal_res_pairs: set[tuple[ResidueKey, ResidueKey]] = set()

    # 1. Covalent, disulfide, and metal coordination bonds
    for gi, gj, dist in candidate_pairs:
        ra = structure.atom_to_residue[gi]
        rb = structure.atom_to_residue[gj]
        ea = str(elems[gi])
        eb = str(elems[gj])
        ana = str(atom_names[gi])
        anb = str(atom_names[gj])

        is_metal_pair = (ea in METAL_ELEMENTS and eb in _METAL_DONOR_ELEMENTS) or (
            eb in METAL_ELEMENTS and ea in _METAL_DONOR_ELEMENTS
        )
        if is_metal_pair or (gi, gj) in explicit_metal_pairs:
            m_el = ea if ea in METAL_ELEMENTS else eb
            cutoff = max(cfg.metal_max, _METAL_CUTOFFS.get(m_el, cfg.metal_max))
            if dist <= cutoff or (gi, gj) in explicit_metal_pairs:
                summary.metal_bonds.append(
                    InteractionRecord("metal", gi, gj, ra, rb, ana, anb, dist)
                )
                bonded_pairs.add((gi, gj))
                metal_res_pairs.add((ra, rb))
                continue

        if (gi, gj) in explicit_disulf_pairs or (
            ea == "S"
            and eb == "S"
            and ana == "SG"
            and anb == "SG"
            and dist <= cfg.disulfide_max
        ):
            summary.disulfide_bonds.append(
                InteractionRecord("disulfide", gi, gj, ra, rb, ana, anb, dist)
            )
            bonded_pairs.add((gi, gj))
            continue

        if (gi, gj) in explicit_cov_pairs or (
            dist <= cfg.covalent_max and ea not in METAL_ELEMENTS and eb not in METAL_ELEMENTS
        ):
            summary.covalent_bonds.append(
                InteractionRecord("covalent", gi, gj, ra, rb, ana, anb, dist)
            )
            bonded_pairs.add((gi, gj))

    # Include any explicit links that might have slightly stretched crystal distances
    for gi, gj in explicit_cov_pairs - bonded_pairs:
        dist = float(np.linalg.norm(coords[gi] - coords[gj]))
        summary.covalent_bonds.append(
            InteractionRecord(
                "covalent",
                gi,
                gj,
                structure.atom_to_residue[gi],
                structure.atom_to_residue[gj],
                str(atom_names[gi]),
                str(atom_names[gj]),
                dist,
            )
        )
        bonded_pairs.add((gi, gj))

    # 2. Hydrogen bonds, salt bridges, and hydrophobic contacts
    hbond_atom_pairs: set[tuple[int, int]] = set()
    salt_res_pairs: set[tuple[ResidueKey, ResidueKey]] = set()

    # Sort pairs by distance so closest salt-bridge atom pair per residue pair wins cleanly
    candidate_pairs.sort(key=lambda t: t[2])

    for gi, gj, dist in candidate_pairs:
        if (gi, gj) in bonded_pairs:
            continue
        ra = structure.atom_to_residue[gi]
        rb = structure.atom_to_residue[gj]
        ea = str(elems[gi])
        eb = str(elems[gj])
        ana = str(atom_names[gi])
        anb = str(atom_names[gj])

        # Skip metal atoms from organic H-bond / hydrophobic detection
        if ea in METAL_ELEMENTS or eb in METAL_ELEMENTS:
            continue

        # Check H-bond (and record rejected / near-misses transparently)
        if ea in _POLAR_ELEMENTS and eb in _POLAR_ELEMENTS:
            if dist <= cfg.hb_da_max:
                ok, d_side, h_dist, dha, haa, reason = _evaluate_pair_hbond(gi, gj, coords, chem, cfg)
                if ok:
                    summary.hbonds.append(
                        InteractionRecord(
                            "hbond",
                            gi,
                            gj,
                            ra,
                            rb,
                            ana,
                            anb,
                            dist,
                            h_distance=h_dist,
                            dha_angle=dha,
                            haa_angle=haa,
                            donor_side=d_side,  # type: ignore[arg-type]
                        )
                    )
                    hbond_atom_pairs.add((gi, gj))
                else:
                    summary.rejected.append(ContactDiagnostic(ra, rb, ana, anb, dist, reason))
            elif dist <= cfg.hb_da_max + cfg.near_miss_margin:
                if (gi in chem.donors and gj in chem.acceptors) or (gj in chem.donors and gi in chem.acceptors):
                    summary.near_misses.append(
                        ContactDiagnostic(ra, rb, ana, anb, dist, f"D-A near miss ({dist:.2f} A)")
                    )

        # Check electrostatic salt bridge (closest oppositely charged pair per residue pair, if not already an H-bond)
        if dist <= cfg.salt_bridge_max and (gi, gj) not in hbond_atom_pairs:
            is_opp_charge = (gi in chem.positive and gj in chem.negative) or (
                gi in chem.negative and gj in chem.positive
            )
            if is_opp_charge and (ra, rb) not in salt_res_pairs:
                summary.salt_bridges.append(
                    InteractionRecord("salt_bridge", gi, gj, ra, rb, ana, anb, dist)
                )
                salt_res_pairs.add((ra, rb))

        # Check hydrophobic / non-bonded contacts (HBPLUS CONTACT_TYPE=1: all heavy <= 3.90 A
        # excluding H-bonds/salt bridges/covalent/metal, or strict C/S/halogen apolar mode)
        if dist <= cfg.nb_max and (gi, gj) not in hbond_atom_pairs:
            if cfg.nonbonded_mode == "hbplus":
                is_nb = True
            else:
                is_nb = gi in chem.hydrophobic and gj in chem.hydrophobic
            if is_nb:
                summary.hydrophobic.append(
                    InteractionRecord("hydrophobic", gi, gj, ra, rb, ana, anb, dist)
                )

    # 3. Bridging waters (LigPlot+ filter: >= 2 H-bonds to side_a, or bridges side_a and side_b)
    if cfg.include_waters and len(water_oxygens) > 0:
        w_tree = cKDTree(coords[water_oxygens])
        w_to_a = w_tree.query_ball_tree(tree_a, r=cfg.hb_da_max)
        w_to_b = w_tree.query_ball_tree(tree_b, r=cfg.hb_da_max)

        for local_w, wi_np in enumerate(water_oxygens):
            wi = int(wi_np)
            w_rk = structure.atom_to_residue[wi]
            w_an = str(atom_names[wi])

            a_links: list[InteractionRecord] = []
            for local_i in w_to_a[local_w]:
                gi = int(idx_a[local_i])
                if str(elems[gi]) not in _POLAR_ELEMENTS:
                    continue
                dist = float(np.linalg.norm(coords[gi] - coords[wi]))
                ok, d_side, h_dist, dha, haa, _ = _evaluate_pair_hbond(gi, wi, coords, chem, cfg)
                if ok:
                    a_links.append(
                        InteractionRecord(
                            "water_bridge",
                            gi,
                            wi,
                            structure.atom_to_residue[gi],
                            w_rk,
                            str(atom_names[gi]),
                            w_an,
                            dist,
                            h_distance=h_dist,
                            dha_angle=dha,
                            haa_angle=haa,
                            donor_side=d_side,  # type: ignore[arg-type]
                            water_residue=w_rk,
                        )
                    )

            if not a_links:
                continue

            b_links: list[InteractionRecord] = []
            for local_j in w_to_b[local_w]:
                gj = int(idx_b[local_j])
                if str(elems[gj]) not in _POLAR_ELEMENTS:
                    continue
                dist = float(np.linalg.norm(coords[wi] - coords[gj]))
                ok, d_side, h_dist, dha, haa, _ = _evaluate_pair_hbond(wi, gj, coords, chem, cfg)
                if ok:
                    b_links.append(
                        InteractionRecord(
                            "water_bridge",
                            wi,
                            gj,
                            w_rk,
                            structure.atom_to_residue[gj],
                            w_an,
                            str(atom_names[gj]),
                            dist,
                            h_distance=h_dist,
                            dha_angle=dha,
                            haa_angle=haa,
                            donor_side=d_side,  # type: ignore[arg-type]
                            water_residue=w_rk,
                        )
                    )

            keep_water = (not cfg.filter_waters) or (len(a_links) >= 2) or (len(a_links) >= 1 and len(b_links) >= 1)
            if keep_water:
                summary.waters.append(w_rk)
                summary.water_hbonds.extend(a_links)
                summary.water_hbonds.extend(b_links)

    return summary
