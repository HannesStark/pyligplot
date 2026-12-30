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

# Only true freely-rotatable sp3 terminal AA sidechain donors (never planar sp2 ASN/GLN/ARG!)
_AA_ROTATABLE_DONORS: dict[str, set[str]] = {
    "CYS": {"SG"},
    "LYS": {"NZ"},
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

_NA_ROTATABLE_DONORS: frozenset[str] = frozenset({"O2'", "O3'", "O5'"})
_NA_NEG_ATOMS: frozenset[str] = frozenset({"OP1", "OP2", "O1P", "O2P"})

_POLAR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S", "F"})
_HYDROPHOBIC_ELEMENTS: frozenset[str] = frozenset({"C", "S"})
_LIGAND_HYDROPHOBIC_ELEMENTS: frozenset[str] = frozenset({"C", "S", "CL", "BR", "I"})
_METAL_DONOR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S", "CL", "F"})

# Element-specific metal coordination distance cutoffs (Angstroms) at default metal_max=2.80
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

    hb_da_max: float = 3.35
    hb_ha_max: float = 2.70
    hb_min_angle: float = 90.0
    nb_min: float = 2.90
    nb_max: float = 3.90
    salt_bridge_max: float = 4.00
    metal_max: float = 2.80
    covalent_max: float = 1.95
    disulfide_max: float = 2.35
    include_waters: bool = True
    filter_waters: bool = True
    include_salts: bool = False
    nonbonded_mode: str = "hbplus"  # "hbplus" (all non-H-bonded heavy <= nb_max) or "apolar"
    use_hydride: bool = True
    near_miss_margin: float = 0.25


@dataclass
class _AtomChemistry:
    """Per-atom polar/charge/hydrophobic roles and attached H/antecedent coordinates."""

    donors: set[int]
    acceptors: set[int]
    rotatable_donors: set[int]
    positive: set[int]
    negative: set[int]
    hydrophobic: set[int]
    antecedents: dict[int, list[np.ndarray]]
    donor_hydrogens: dict[int, list[np.ndarray]]


def _metal_cutoff(metal_el: str, cfg: ContactParams) -> float:
    base = _METAL_CUTOFFS.get(metal_el.upper(), 2.80)
    return base * (cfg.metal_max / 2.80)


def _angle_deg(p1: np.ndarray, vertex: np.ndarray, p2: np.ndarray) -> float:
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
    """Harvest explicit H/D/T atoms and run Hydride on the local neighborhood (with ±1 polymer context).

    Fixes:
    - Preserves ALL 2nd/3rd hydrogens on -NH2 / -NH3+ / R2NH2+ (pre_existing snapshot).
    - Includes ±1 covalently flanking polymer neighbors so backbone amide C(i-1)-N(i) stays planar.
    - Geometrically attaches unbonded neutron deuterium (D) / tritium (T) atoms within 1.25 A.
    """
    donor_h: dict[int, list[np.ndarray]] = {}
    if not relevant_residues:
        return donor_h

    atoms = structure.atoms
    elems = np.char.upper(atoms.element.astype(str))
    is_h = np.isin(elems, ["H", "D", "T"])

    # Expand relevant_residues by ±1 covalently bonded polymer neighbor for intact peptide planes
    hydride_residues = set(relevant_residues)
    for b in structure.bond_records:
        if b.kind == "metal":
            continue
        ra, rb = structure.atom_to_residue[b.atom_i], structure.atom_to_residue[b.atom_j]
        if ra != rb:
            if ra in relevant_residues and structure.is_polymer_residue(rb):
                hydride_residues.add(rb)
            elif rb in relevant_residues and structure.is_polymer_residue(ra):
                hydride_residues.add(ra)

    sub_parts = [structure.residue_to_indices[r] for r in hydride_residues if r in structure.residue_to_indices]
    if not sub_parts:
        return donor_h
    sub_indices = np.sort(np.concatenate(sub_parts))
    sub_set = set(sub_indices.tolist())

    # 1. Harvest explicit H/D/T via existing bonds
    attached_h: set[int] = set()
    if np.any(is_h[sub_indices]) and atoms.bonds is not None:
        raw = atoms.bonds.as_array()
        for row in raw:
            i, j = int(row[0]), int(row[1])
            if i not in sub_set or j not in sub_set:
                continue
            if is_h[i] and not is_h[j]:
                donor_h.setdefault(j, []).append(atoms.coord[i].copy())
                attached_h.add(i)
            elif is_h[j] and not is_h[i]:
                donor_h.setdefault(i, []).append(atoms.coord[j].copy())
                attached_h.add(j)

    # 2. Geometric attachment for explicit neutron D/T/H atoms missing from CCD bond lookup
    for rk in hydride_residues:
        r_idx = structure.residue_to_indices.get(rk)
        if r_idx is None:
            continue
        unbonded_h = [int(i) for i in r_idx if is_h[int(i)] and int(i) not in attached_h]
        if not unbonded_h:
            continue
        heavy_r = [int(i) for i in r_idx if not is_h[int(i)]]
        if not heavy_r:
            continue
        h_coords = atoms.coord[heavy_r]
        for hi in unbonded_h:
            dists = np.linalg.norm(h_coords - atoms.coord[hi], axis=1)
            k_min = int(np.argmin(dists))
            if float(dists[k_min]) <= 1.25:
                donor_h.setdefault(heavy_r[k_min], []).append(atoms.coord[hi].copy())
                attached_h.add(hi)

    # Snapshot atoms that ALREADY have explicit input H/D/T so we never overwrite them,
    # while allowing Hydride to append ALL 1st, 2nd, and 3rd hydrogens onto unprotonated atoms.
    pre_existing = set(donor_h.keys())

    heavy_sub = sub_indices[~is_h[sub_indices]]
    if len(heavy_sub) == 0:
        return donor_h

    polar_heavy = [
        int(i)
        for i in heavy_sub
        if str(elems[int(i)]) in _POLAR_ELEMENTS
        and not structure.is_water(structure.atom_to_residue[int(i)])
        and structure.atom_to_residue[int(i)] in relevant_residues
    ]
    if polar_heavy and sum(1 for i in polar_heavy if i in pre_existing) >= 0.85 * len(polar_heavy):
        return donor_h

    hydride_idx = np.array(
        [
            int(i)
            for i in heavy_sub
            if not structure.is_water(structure.atom_to_residue[int(i)])
            and not structure.is_metal(structure.atom_to_residue[int(i)])
            and str(elems[int(i)]) not in METAL_ELEMENTS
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
        orig_in_prot = np.flatnonzero(mask)
        if len(orig_in_prot) == len(hydride_idx) and protonated.bonds is not None:
            prot_to_global = {int(p_i): int(hydride_idx[k]) for k, p_i in enumerate(orig_in_prot)}
            prot_elems = np.char.upper(protonated.element.astype(str))
            for row in protonated.bonds.as_array():
                i, j = int(row[0]), int(row[1])
                if prot_elems[i] == "H" and j in prot_to_global:
                    g_j = prot_to_global[j]
                    if g_j not in pre_existing:
                        donor_h.setdefault(g_j, []).append(protonated.coord[i].copy())
                elif prot_elems[j] == "H" and i in prot_to_global:
                    g_i = prot_to_global[i]
                    if g_i not in pre_existing:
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
    """Assign donor, acceptor, rotatable-donor, charge, hydrophobic, and antecedent roles."""
    donors: set[int] = set()
    acceptors: set[int] = set()
    rotatable_donors: set[int] = set()
    positive: set[int] = set()
    negative: set[int] = set()
    hydrophobic: set[int] = set()
    antecedents: dict[int, list[np.ndarray]] = {}

    atoms = structure.atoms
    elems = np.char.upper(atoms.element.astype(str))
    is_h = np.isin(elems, ["H", "D", "T"])

    heavy_adj: dict[int, list[int]] = {}
    inter_res_bonded_atoms: set[int] = set()
    for b in structure.bond_records:
        if b.kind == "metal":
            continue
        if is_h[b.atom_i] or is_h[b.atom_j]:
            continue
        heavy_adj.setdefault(b.atom_i, []).append(b.atom_j)
        heavy_adj.setdefault(b.atom_j, []).append(b.atom_i)
        if structure.atom_to_residue[b.atom_i] != structure.atom_to_residue[b.atom_j]:
            inter_res_bonded_atoms.add(b.atom_i)
            inter_res_bonded_atoms.add(b.atom_j)

    donor_h = _add_local_hydrogens(structure, relevant_residues) if use_hydride else {}

    # Run RDKit perception on ALL non-polymer, non-water, non-metal residues (both Side A and Side B cofactors!)
    rdkit_typed: set[int] = set()
    non_poly_groups: list[tuple[list[ResidueKey], str | None]] = []
    if ligand_residues:
        non_poly_a = [
            r
            for r in sorted(ligand_residues)
            if not structure.is_polymer_residue(r) and not structure.is_metal(r) and not structure.is_water(r)
        ]
        if non_poly_a:
            non_poly_groups.append((non_poly_a, smiles))
    for rk in sorted(relevant_residues - ligand_residues):
        if not structure.is_polymer_residue(rk) and not structure.is_metal(rk) and not structure.is_water(rk):
            non_poly_groups.append(([rk], None))

    neg_smarts = [
        Chem.MolFromSmarts("[CX3](=O)[O-,OH]"),
        Chem.MolFromSmarts("[PX4](=O)([O-,OH])"),
        Chem.MolFromSmarts("[SX4](=O)(=O)[O-,OH]"),
    ]
    pos_smarts = [
        Chem.MolFromSmarts("[NX3,NX4+;!$(NC=O);!$(NS=O);!$(Nc);!$(N=O);!$([N+][O-])]"),
        Chem.MolFromSmarts("[NX3][CX3](=[NX3,NX4+])[NX3]"),
    ]
    dipole_smarts = [
        Chem.MolFromSmarts("[$([N+](=O)[O-]),$([O-][N+]=O)]"),
        Chem.MolFromSmarts("[$([N-][N+]#N),$([N+](#N)[N-])]"),
        Chem.MolFromSmarts("[$([n+][O-]),$([O-][n+])]"),
    ]
    amide_n_smarts = Chem.MolFromSmarts("[NX3;$(NC=O),$(NS=O),$(NC=S)]")

    for group_res, group_smiles in non_poly_groups:
        mol, rd_to_struct = build_rdkit_mol_for_residues(structure, group_res, smiles=group_smiles)
        if mol is None:
            continue
        # Only trust RDKit's implicit-H valence count if sanitization succeeded cleanly
        sanitized_ok = True
        try:
            mol.UpdatePropertyCache(strict=True)
        except Exception:
            sanitized_ok = False

        neg_rd: set[int] = set()
        pos_rd: set[int] = set()
        dipole_rd: set[int] = set()
        amide_n_rd: set[int] = set()

        for pat in dipole_smarts:
            if pat is not None:
                for match in mol.GetSubstructMatches(pat):
                    dipole_rd.update(match)
        if amide_n_smarts is not None:
            for match in mol.GetSubstructMatches(amide_n_smarts):
                amide_n_rd.add(match[0])
        for pat in neg_smarts:
            if pat is not None:
                for match in mol.GetSubstructMatches(pat):
                    for r_idx in match:
                        if mol.GetAtomWithIdx(r_idx).GetAtomicNum() == 8 and r_idx not in dipole_rd:
                            neg_rd.add(r_idx)
        for pat in pos_smarts:
            if pat is not None:
                for match in mol.GetSubstructMatches(pat):
                    for r_idx in match:
                        if mol.GetAtomWithIdx(r_idx).GetAtomicNum() == 7 and r_idx not in dipole_rd:
                            pos_rd.add(r_idx)

        for r_idx, s_idx in rd_to_struct.items():
            atom = mol.GetAtomWithIdx(r_idx)
            z = atom.GetAtomicNum()
            chg = atom.GetFormalCharge()
            tot_h = atom.GetTotalNumHs(includeNeighbors=True) if sanitized_ok else 0
            hyb = atom.GetHybridization()
            rdkit_typed.add(s_idx)

            if z in (7, 8, 16):
                has_donor_h = (tot_h > 0) if sanitized_ok else (s_idx in donor_h)
                if has_donor_h:
                    donors.add(s_idx)
                    # Only terminal sp3 -OH, -SH, -NH2/-NH3+ (not planar amide/aniline/guanidinium sp2) can cone-rotate
                    if (
                        atom.GetDegree() == 1
                        and hyb == Chem.HybridizationType.SP3
                        and r_idx not in amide_n_rd
                    ):
                        # Confirm single bond to heavy antecedent
                        b0 = atom.GetBonds()[0]
                        if b0.GetBondType() == Chem.BondType.SINGLE and not b0.GetIsConjugated():
                            rotatable_donors.add(s_idx)

                if z == 8:
                    acceptors.add(s_idx)
                elif z == 7:
                    is_quat = chg > 0 and atom.GetTotalDegree() >= 4
                    is_pyrrole = atom.GetIsAromatic() and tot_h > 0 and chg == 0
                    if not is_quat and not is_pyrrole and r_idx not in amide_n_rd:
                        acceptors.add(s_idx)
                elif z == 16 and chg <= 0:
                    acceptors.add(s_idx)
            elif z == 9:
                acceptors.add(s_idx)

            if r_idx not in dipole_rd:
                if chg > 0 or r_idx in pos_rd:
                    positive.add(s_idx)
                if chg < 0 or r_idx in neg_rd:
                    negative.add(s_idx)
            if z in (6, 16, 17, 35, 53):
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

        for idx in idxs:
            idx = int(idx)
            if is_h[idx]:
                continue
            el = str(elems[idx])
            an = str(atoms.atom_name[idx]).strip()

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
                # Free N-terminus has no inter-residue covalent bond on N (excludes ACE-capped and cyclic peptides!)
                is_free_nterm = an == "N" and idx not in inter_res_bonded_atoms
                is_free_cterm = (an == "OXT") or (an == "O" and any(
                    str(atoms.atom_name[nb]).strip() == "C" and nb not in inter_res_bonded_atoms
                    for nb in nbs
                ))
                if an == "N":
                    if parent_aa != "PRO" or is_free_nterm:
                        donors.add(idx)
                    if is_free_nterm:
                        positive.add(idx)
                        if parent_aa != "PRO":
                            rotatable_donors.add(idx)
                elif an in ("O", "OXT"):
                    acceptors.add(idx)
                    if is_free_cterm:
                        negative.add(idx)

                # Respect explicit protonation state residue names (HID, HIE, HIP, CYX, ASH, GLH, LYN)
                if rn in ("HID", "HSD"):
                    if an == "ND1":
                        donors.add(idx)
                    elif an == "NE2":
                        acceptors.add(idx)
                elif rn in ("HIE", "HSE"):
                    if an == "NE2":
                        donors.add(idx)
                    elif an == "ND1":
                        acceptors.add(idx)
                elif rn in ("HIP", "HSP"):
                    if an in ("ND1", "NE2"):
                        donors.add(idx)
                        positive.add(idx)
                elif rn in ("ASH", "GLH"):
                    if an in ("OD1", "OD2", "OE1", "OE2"):
                        donors.add(idx)
                        acceptors.add(idx)
                        rotatable_donors.add(idx)
                elif rn == "LYN":
                    if an == "NZ":
                        donors.add(idx)
                        acceptors.add(idx)
                        rotatable_donors.add(idx)
                else:
                    if an in _AA_DONORS.get(parent_aa, set()):
                        # Disulfide-bonded Cys SG (2 heavy neighbors: CB + partner SG) cannot donate H-bonds!
                        if not (parent_aa == "CYS" and an == "SG" and len(nbs) >= 2):
                            donors.add(idx)
                    if an in _AA_ACCEPTORS.get(parent_aa, set()):
                        acceptors.add(idx)
                    if an in _AA_ROTATABLE_DONORS.get(parent_aa, set()):
                        if not (parent_aa == "CYS" and an == "SG" and len(nbs) >= 2):
                            rotatable_donors.add(idx)
                    if an in _AA_POS_ATOMS.get(parent_aa, set()):
                        positive.add(idx)
                    if an in _AA_NEG_ATOMS.get(parent_aa, set()):
                        negative.add(idx)

                if rn in ("SEP", "TPO", "PTR", "TYS") and el == "O" and an not in ("O", "OXT"):
                    acceptors.add(idx)
                    negative.add(idx)
                if el in _HYDROPHOBIC_ELEMENTS:
                    hydrophobic.add(idx)
            elif is_na:
                if an in _NA_DONORS.get(rn, set()):
                    # Only terminal O3'/O5' (not phosphodiester-linked to another nucleotide) can donate
                    if an not in ("O3'", "O5'") or idx not in inter_res_bonded_atoms:
                        donors.add(idx)
                        if an in _NA_ROTATABLE_DONORS:
                            rotatable_donors.add(idx)
                if an in _NA_ACCEPTORS.get(rn, set()):
                    acceptors.add(idx)
                if an in _NA_NEG_ATOMS:
                    negative.add(idx)
                if el in _HYDROPHOBIC_ELEMENTS:
                    hydrophobic.add(idx)
            else:
                if el in ("N", "O", "S"):
                    if idx in donor_h or el in ("N", "O"):
                        donors.add(idx)
                    acceptors.add(idx)
                if el in (_LIGAND_HYDROPHOBIC_ELEMENTS if is_lig else _HYDROPHOBIC_ELEMENTS):
                    hydrophobic.add(idx)

    return _AtomChemistry(
        donors=donors,
        acceptors=acceptors,
        rotatable_donors=rotatable_donors,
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
        ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        perp = np.cross(u, ref)
        n_perp = float(np.linalg.norm(perp))
    v = perp / n_perp
    theta = np.radians(180.0 - cone_angle_deg)
    return d_pos + bond_len * (np.cos(theta) * u + np.sin(theta) * v)


def _check_hbond_geometry(
    d_idx: int,
    a_idx: int,
    coords: np.ndarray,
    chem: _AtomChemistry,
    params: ContactParams,
) -> tuple[bool, float | None, float | None, float | None, str]:
    """Check HBPLUS-compatible H-bond geometry for donor d_idx -> acceptor a_idx."""
    d_pos = coords[d_idx]
    a_pos = coords[a_idx]
    da_dist = float(np.linalg.norm(d_pos - a_pos))
    if da_dist > params.hb_da_max:
        return False, None, None, None, f"D-A distance {da_dist:.2f} > {params.hb_da_max:.2f}"

    a_ants = chem.antecedents.get(a_idx, [])
    d_ants = chem.antecedents.get(d_idx, [])
    d_hs = list(chem.donor_hydrogens.get(d_idx, []))

    # Strictly restrict analytical sp3 cone rotation to verified freely-rotatable terminal sp3 donors
    # when H-placement is active (never planar sp2 ASN ND2, GLN NE2, ARG NH1/NH2, or nucleobase amines).
    if d_hs and d_idx in chem.rotatable_donors and len(d_ants) == 1:
        opt_h = _rotatable_cone_h(d_pos, d_ants[0], a_pos)
        if opt_h is not None:
            d_hs.append(opt_h)

    if d_hs:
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

    # Heavy-atom geometric fallback (waters and unprotonated moieties)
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
    """Detect all HBPLUS-compatible non-covalent, covalent, metal, and water interactions."""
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

    search_cutoff = max(cfg.nb_max, cfg.salt_bridge_max, cfg.hb_da_max + cfg.near_miss_margin, cfg.metal_max + 0.4) + 0.2
    tree_a = cKDTree(coords[idx_a])
    tree_b = cKDTree(coords[idx_b])
    pair_lists = tree_a.query_ball_tree(tree_b, r=search_cutoff)

    candidate_pairs: list[tuple[int, int, float]] = []
    contacting_a_res: set[ResidueKey] = set()
    contacting_b_res: set[ResidueKey] = set()
    for local_i, b_hits in enumerate(pair_lists):
        if not b_hits:
            continue
        gi = int(idx_a[local_i])
        contacting_a_res.add(structure.atom_to_residue[gi])
        for local_j in b_hits:
            gj = int(idx_b[local_j])
            dist = float(np.linalg.norm(coords[gi] - coords[gj]))
            candidate_pairs.append((gi, gj, dist))
            contacting_b_res.add(structure.atom_to_residue[gj])

    # Identify candidate waters cleanly per mode:
    # - ligplot: waters within hb_da_max (or metal cutoff if focal metal) of side_a
    # - dimplot/antibody: ONLY waters within hb_da_max of BOTH side_a AND side_b!
    water_res_candidates: set[ResidueKey] = set()
    water_oxygens: np.ndarray = np.empty(0, dtype=np.int64)
    has_focal_metal = mode == "ligplot" and any(structure.is_metal(rk) for rk in side_a_set)
    if cfg.include_waters:
        all_waters = [rk for rk in structure.residue_keys if structure.is_water(rk)]
        if all_waters:
            w_idx = structure.heavy_indices(all_waters)
            if len(w_idx) > 0:
                w_tree = cKDTree(coords[w_idx])
                w_cut = max(cfg.hb_da_max, cfg.metal_max + 0.35) if has_focal_metal else cfg.hb_da_max
                w_hits_a = {i for sub in tree_a.query_ball_tree(w_tree, r=w_cut) for i in sub}
                if w_hits_a:
                    if mode != "ligplot":
                        w_hits_b = {i for sub in tree_b.query_ball_tree(w_tree, r=cfg.hb_da_max) for i in sub}
                        w_hits_keep = sorted(w_hits_a & w_hits_b)
                    else:
                        w_hits_keep = sorted(w_hits_a)
                    if w_hits_keep:
                        water_oxygens = w_idx[w_hits_keep]
                        for wi in water_oxygens:
                            water_res_candidates.add(structure.atom_to_residue[int(wi)])
                        w_sub_tree = cKDTree(coords[water_oxygens])
                        for hits in w_sub_tree.query_ball_tree(tree_a, r=w_cut):
                            for local_i in hits:
                                contacting_a_res.add(structure.atom_to_residue[int(idx_a[local_i])])
                        for hits in w_sub_tree.query_ball_tree(tree_b, r=cfg.hb_da_max):
                            for local_j in hits:
                                contacting_b_res.add(structure.atom_to_residue[int(idx_b[local_j])])

    explicit_cov_pairs: set[tuple[int, int]] = set()
    explicit_disulf_pairs: set[tuple[int, int]] = set()
    explicit_metal_pairs: set[tuple[int, int]] = set()
    for link in structure.explicit_links:
        ra = structure.atom_to_residue[link.atom_i]
        rb = structure.atom_to_residue[link.atom_j]
        if (ra in side_a_set and rb in side_b_set) or (rb in side_a_set and ra in side_b_set):
            pair = (link.atom_i, link.atom_j) if ra in side_a_set else (link.atom_j, link.atom_i)
            contacting_a_res.add(structure.atom_to_residue[pair[0]])
            contacting_b_res.add(structure.atom_to_residue[pair[1]])
            if link.conn_type == "covale":
                explicit_cov_pairs.add(pair)
            elif link.conn_type == "disulf":
                explicit_disulf_pairs.add(pair)
            elif link.conn_type == "metalc":
                explicit_metal_pairs.add(pair)

    # Scope chemistry/Hydride strictly to contacting residues (keeps large DIMPLOT/cryo-EM complexes fast!)
    relevant_residues = (side_a_set if mode == "ligplot" else contacting_a_res) | contacting_b_res | water_res_candidates
    chem = _perceive_chemistry(
        structure,
        relevant_residues,
        side_a_set if mode == "ligplot" else set(),
        smiles=smiles,
        use_hydride=cfg.use_hydride,
    )

    bonded_pairs: set[tuple[int, int]] = set()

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
            cutoff = _metal_cutoff(m_el, cfg)
            if dist <= cutoff or (gi, gj) in explicit_metal_pairs:
                summary.metal_bonds.append(
                    InteractionRecord("metal", gi, gj, ra, rb, ana, anb, dist)
                )
                bonded_pairs.add((gi, gj))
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
    salt_atom_pairs: set[tuple[int, int]] = set()
    salt_res_pairs: set[tuple[ResidueKey, ResidueKey]] = set()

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

        if ea in METAL_ELEMENTS or eb in METAL_ELEMENTS:
            continue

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

        if dist <= cfg.salt_bridge_max and (gi, gj) not in hbond_atom_pairs:
            is_opp_charge = (gi in chem.positive and gj in chem.negative) or (
                gi in chem.negative and gj in chem.positive
            )
            if is_opp_charge and (ra, rb) not in salt_res_pairs:
                summary.salt_bridges.append(
                    InteractionRecord("salt_bridge", gi, gj, ra, rb, ana, anb, dist)
                )
                salt_res_pairs.add((ra, rb))
                salt_atom_pairs.add((gi, gj))

        if dist <= cfg.nb_max and (gi, gj) not in hbond_atom_pairs and (gi, gj) not in salt_atom_pairs:
            is_nb = True if cfg.nonbonded_mode == "hbplus" else (gi in chem.hydrophobic and gj in chem.hydrophobic)
            if is_nb:
                summary.hydrophobic.append(
                    InteractionRecord("hydrophobic", gi, gj, ra, rb, ana, anb, dist)
                )

    # 3. Bridging waters (and direct metal-coordinating waters when a catalytic metal is focal)
    if cfg.include_waters and len(water_oxygens) > 0:
        w_tree = cKDTree(coords[water_oxygens])
        w_cut = max(cfg.hb_da_max, cfg.metal_max + 0.35) if has_focal_metal else cfg.hb_da_max
        w_to_a = w_tree.query_ball_tree(tree_a, r=w_cut)
        w_to_b = w_tree.query_ball_tree(tree_b, r=cfg.hb_da_max)

        for local_w, wi_np in enumerate(water_oxygens):
            wi = int(wi_np)
            w_rk = structure.atom_to_residue[wi]
            w_an = str(atom_names[wi])

            a_links: list[InteractionRecord] = []
            direct_metal_water = False
            for local_i in w_to_a[local_w]:
                gi = int(idx_a[local_i])
                el_i = str(elems[gi])
                dist = float(np.linalg.norm(coords[gi] - coords[wi]))
                if el_i in METAL_ELEMENTS:
                    if dist <= _metal_cutoff(el_i, cfg):
                        a_links.append(
                            InteractionRecord(
                                "metal",
                                gi,
                                wi,
                                structure.atom_to_residue[gi],
                                w_rk,
                                str(atom_names[gi]),
                                w_an,
                                dist,
                                water_residue=w_rk,
                            )
                        )
                        direct_metal_water = True
                    continue
                if el_i not in _POLAR_ELEMENTS or dist > cfg.hb_da_max:
                    continue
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
                if dist > cfg.hb_da_max:
                    continue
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

            if mode == "ligplot":
                keep_water = (
                    (not cfg.filter_waters)
                    or direct_metal_water
                    or (len(a_links) >= 2)
                    or (len(a_links) >= 1 and len(b_links) >= 1)
                )
            else:
                # In DIMPLOT / Antibody mode, ONLY true cross-interface bridging waters belong!
                keep_water = len(a_links) >= 1 and len(b_links) >= 1

            if keep_water:
                summary.waters.append(w_rk)
                summary.water_hbonds.extend(a_links)
                summary.water_hbonds.extend(b_links)

    return summary
