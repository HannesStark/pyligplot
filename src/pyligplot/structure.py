"""Structure loading, altloc hygiene, bond perception, ligand discovery, and SASA."""

from __future__ import annotations

import gzip
import io
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import biotite.structure as struc
import biotite.structure.info as info
import biotite.structure.io.pdb as pdb_io
import biotite.structure.io.pdbx as pdbx_io
import numpy as np
from rdkit import Chem
from rdkit.rdBase import BlockLogs
from scipy.spatial import cKDTree

from pyligplot.models import BondRecord, LigandCandidate, ResidueKey

logger = logging.getLogger(__name__)

STANDARD_AA: frozenset[str] = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "SEC",
        "PYL",
    }
)

MODIFIED_AA_PARENT: dict[str, str] = {
    "MSE": "MET",
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
    "CSO": "CYS",
    "CSD": "CYS",
    "OCS": "CYS",
    "CME": "CYS",
    "CAS": "CYS",
    "KCX": "LYS",
    "MLY": "LYS",
    "M3L": "LYS",
    "ALY": "LYS",
    "LLP": "LYS",
    "PCA": "GLU",
    "HYP": "PRO",
    "NEP": "HIS",
    "TYS": "TYR",
    "SNC": "CYS",
    "CSS": "CYS",
    "FME": "MET",
    "MLE": "LEU",
    "MVA": "VAL",
    "BMT": "THR",
    "ABA": "ALA",
    "DAL": "ALA",
    "SAR": "GLY",
}

POLYMER_CAP_NAMES: frozenset[str] = frozenset({"ACE", "NME", "NH2", "FOR", "NMA"})

STANDARD_NA: frozenset[str] = frozenset(
    {
        "A",
        "C",
        "G",
        "U",
        "I",
        "DA",
        "DC",
        "DG",
        "DT",
        "DI",
        "DU",
        "ADE",
        "CYT",
        "GUA",
        "URA",
        "THY",
        "PSU",
        "5MC",
        "5MU",
        "7MG",
        "M2G",
        "OMG",
        "OMC",
        "A2M",
        "2MG",
        "1MA",
        "H2U",
        "4SU",
        "MIA",
        "YG",
        "Y",
    }
)

WATER_NAMES: frozenset[str] = frozenset({"HOH", "DOD", "WAT", "H2O", "SOL", "TIP", "TIP3"})

CATALYTIC_METALS: frozenset[str] = frozenset(
    {
        "ZN",
        "MG",
        "FE",
        "FE2",
        "CA",
        "MN",
        "CU",
        "CU1",
        "CO",
        "3CO",
        "NI",
        "3NI",
        "MO",
        "W",
        "V",
        "CD",
        "PT",
        "PD",
        "AU",
        "AG",
        "SR",
        "BA",
        "GD",
        "TB",
        "EU",
        "SM",
        "YB",
        "LA",
        "RU",
        "RH",
        "OS",
        "IR",
        "AL",
        "GA",
        "IN",
        "TL",
        "PB",
        "CR",
        "TI",
    }
)

METAL_ELEMENTS: frozenset[str] = frozenset(
    {
        "LI",
        "NA",
        "K",
        "RB",
        "CS",
        "BE",
        "MG",
        "CA",
        "SR",
        "BA",
        "SC",
        "TI",
        "V",
        "CR",
        "MN",
        "FE",
        "CO",
        "NI",
        "CU",
        "ZN",
        "GA",
        "Y",
        "ZR",
        "NB",
        "MO",
        "TC",
        "RU",
        "RH",
        "PD",
        "AG",
        "CD",
        "IN",
        "SN",
        "LA",
        "CE",
        "PR",
        "ND",
        "SM",
        "EU",
        "GD",
        "TB",
        "DY",
        "HO",
        "ER",
        "TM",
        "YB",
        "LU",
        "HF",
        "TA",
        "W",
        "RE",
        "OS",
        "IR",
        "PT",
        "AU",
        "HG",
        "TL",
        "PB",
        "BI",
        "AL",
        "U",
    }
)

SALT_AND_BUFFER_NAMES: frozenset[str] = frozenset(
    {
        "CL",
        "NA",
        "K",
        "BR",
        "I",
        "IOD",
        "F",
        "LI",
        "RB",
        "CS",
        "HG",
        "XE",
        "KR",
        "AR",
        "SO4",
        "SUL",
        "PO4",
        "GOL",
        "EDO",
        "PEG",
        "PGE",
        "PG4",
        "1PE",
        "P6G",
        "PE4",
        "PE8",
        "DMS",
        "DMSO",
        "ACT",
        "ACY",
        "MPD",
        "MRD",
        "TRS",
        "MES",
        "EPE",
        "HEP",
        "CIT",
        "FLC",
        "FMT",
        "NO3",
        "SCN",
        "AZI",
        "BME",
        "DTT",
        "IPA",
        "EOH",
        "MOH",
        "TLA",
        "TAR",
        "MLA",
        "BU1",
        "12P",
        "PG0",
        "UNX",
        "UNL",
        "NH4",
        "CO3",
        "CAC",
        "ARS",
        "SE4",
        "BO4",
        "BO3",
    }
)

COFACTOR_NAMES: frozenset[str] = frozenset(
    {
        "ATP",
        "ADP",
        "AMP",
        "ANP",
        "ACP",
        "GTP",
        "GDP",
        "GMP",
        "GNP",
        "GCP",
        "CTP",
        "CDP",
        "CMP",
        "UTP",
        "UDP",
        "UMP",
        "NAD",
        "NAI",
        "NAP",
        "NDP",
        "FAD",
        "FMN",
        "HEM",
        "HEC",
        "HEA",
        "HEB",
        "HEG",
        "COA",
        "ACO",
        "SAM",
        "SAH",
        "PLP",
        "PMP",
        "TPP",
        "THF",
        "THG",
        "BTN",
        "GSH",
        "GSS",
        "B12",
        "CNC",
        "SF4",
        "FES",
        "F3S",
        "MGD",
        "PCP",
        "GUN",
        "PQQ",
        "H4B",
        "RET",
        "CLA",
        "BCL",
    }
)

GLYCAN_MONOMERS: frozenset[str] = frozenset(
    {
        "NAG",
        "NDG",
        "BMA",
        "MAN",
        "GAL",
        "GLC",
        "FUC",
        "FUL",
        "SIA",
        "SLB",
        "XYS",
        "XYP",
        "A2G",
        "NGA",
        "BGC",
        "GLA",
        "RAM",
        "LAT",
        "SUC",
        "TRE",
        "MAL",
        "FRU",
        "RIB",
        "ARA",
        "IDR",
        "GCU",
        "BDP",
    }
)

AA3_TO_AA1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "C",
    "PYL": "K",
}

_HYDROGEN_ELEMENTS: frozenset[str] = frozenset({"H", "D", "T"})

_ELEMENT_MAX_SASA: dict[str, float] = {
    "C": 48.0,
    "N": 42.0,
    "O": 40.0,
    "S": 56.0,
    "P": 54.0,
    "F": 36.0,
    "CL": 55.0,
    "BR": 62.0,
    "I": 70.0,
    "B": 50.0,
    "SE": 60.0,
}

# Sentinel residue name for external docked ligands that does NOT collide with PDB CCD entry 'LIG'
_EXTERNAL_LIG_CCD_AVOID = "LIG"


@dataclass(frozen=True)
class ExplicitLink:
    """An explicit inter-residue covalent, disulfide, or metal link from CIF/PDB records."""

    conn_type: Literal["covale", "disulf", "metalc"]
    atom_i: int
    atom_j: int


@dataclass
class LoadedStructure:
    """Clean, altloc-resolved Biotite structure with bond graph, residue index, and links."""

    name: str
    atoms: struc.AtomArray
    residue_keys: list[ResidueKey]
    residue_to_indices: dict[ResidueKey, np.ndarray]
    atom_to_residue: list[ResidueKey]
    polymer_chains: set[str]
    protein_chains: set[str]
    nucleic_chains: set[str]
    protein_residues: set[ResidueKey] = field(default_factory=set)
    nucleic_residues: set[ResidueKey] = field(default_factory=set)
    capping_residues: set[ResidueKey] = field(default_factory=set)
    explicit_links: list[ExplicitLink] = field(default_factory=list)
    bond_records: list[BondRecord] = field(default_factory=list)
    rdkit_mols: dict[ResidueKey, Chem.Mol] = field(default_factory=dict)
    external_ligand_key: ResidueKey | None = None
    sasa_bound: np.ndarray | None = None
    sasa_rsa: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
    source_path: Path | None = None

    def heavy_indices(self, residues: set[ResidueKey] | list[ResidueKey] | tuple[ResidueKey, ...]) -> np.ndarray:
        """Return heavy-atom indices belonging to the given residues."""
        parts = [self.residue_to_indices[r] for r in residues if r in self.residue_to_indices]
        if not parts:
            return np.empty(0, dtype=np.int64)
        idx = np.concatenate(parts)
        elems = np.char.upper(self.atoms.element[idx].astype(str))
        mask = ~np.isin(elems, list(_HYDROGEN_ELEMENTS))
        return idx[mask]

    def chain_residues(self, chain_id: str, *, polymer_only: bool = True) -> list[ResidueKey]:
        """Return ordered residues for a chain, optionally excluding waters and HETATM ligands."""
        out: list[ResidueKey] = []
        for rk in self.residue_keys:
            if rk.chain_id != chain_id:
                continue
            if polymer_only and not self.is_polymer_residue(rk):
                continue
            out.append(rk)
        return out

    def is_water(self, rk: ResidueKey) -> bool:
        return rk.res_name.upper() in WATER_NAMES

    def is_metal(self, rk: ResidueKey) -> bool:
        """Return True iff rk is a monatomic metal ion (never multi-atom RNA uridine 'U'!)."""
        idx = self.residue_to_indices.get(rk)
        if idx is None:
            return False
        heavy = self.heavy_indices([rk])
        if len(heavy) != 1:
            return False
        rn = rk.res_name.upper()
        el = str(self.atoms.element[heavy[0]]).strip().upper()
        if rn in STANDARD_NA and not bool(self.atoms.hetero[heavy[0]]):
            return False
        return el in METAL_ELEMENTS or rn in CATALYTIC_METALS

    def is_protein_residue(self, rk: ResidueKey) -> bool:
        return rk in self.protein_residues

    def is_nucleic_residue(self, rk: ResidueKey) -> bool:
        return rk in self.nucleic_residues

    def is_polymer_residue(self, rk: ResidueKey) -> bool:
        return rk in self.protein_residues or rk in self.nucleic_residues

    def residue_one_letter(self, rk: ResidueKey) -> str:
        rn = rk.res_name.upper()
        if rn in AA3_TO_AA1:
            return AA3_TO_AA1[rn]
        parent = MODIFIED_AA_PARENT.get(rn)
        if parent and parent in AA3_TO_AA1:
            return AA3_TO_AA1[parent]
        try:
            one = info.one_letter_code(rn)
            if one and len(one) == 1:
                return one
        except Exception:
            pass
        return "X"


def _open_text(path: Path) -> io.StringIO:
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return io.StringIO(fh.read())
    return io.StringIO(path.read_text(encoding="utf-8", errors="replace"))


def _infer_element_from_atom_name(atom_name: str, res_name: str, is_hetero: bool) -> str:
    """Safely infer element symbol from PDB atom name without turning protein CA into Calcium."""
    an = atom_name.strip().upper()
    rn = res_name.strip().upper()
    if not an:
        return "C"
    # If HETATM residue name itself is a known 2-letter metal/halide matching atom name (e.g. CA, ZN, MG, CL, BR, FE, NA, SE)
    if is_hetero and rn in (METAL_ELEMENTS | {"CL", "BR", "SE"}) and an.startswith(rn):
        return rn
    if is_hetero and an in ("CL", "BR", "ZN", "MG", "FE", "MN", "CU", "CO", "NI", "NA", "SE", "SI"):
        return an
    an_nodigit = an.lstrip("0123456789")
    if is_hetero and len(an_nodigit) >= 2 and an_nodigit[:2] in ("CL", "BR", "SE", "FE", "ZN", "MG", "MN", "CU", "NA"):
        # Avoid turning organic carbon names like C1/C2 or CB/CG into metals
        return an_nodigit[:2]
    if an_nodigit:
        c0 = an_nodigit[0]
        if c0 in ("C", "N", "O", "S", "P", "F", "H", "D", "B", "I", "K", "V", "W"):
            return c0
    return "C"


def _ensure_pdb_elements(pdb_text: str) -> str:
    """Fill missing PDB element columns (77-78) before Biotite 2.0 parsing to avoid NumPy 2.6 read-only error."""
    out_lines: list[str] = []
    changed = False
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            el_col = line[76:78].strip()
            if not el_col:
                changed = True
                is_het = line.startswith("HETATM")
                an = line[12:16] if len(line) >= 16 else "C"
                rn = line[17:20] if len(line) >= 20 else ""
                el = _infer_element_from_atom_name(an, rn, is_het)
                padded = line[:76].ljust(76)
                tail = line[78:] if len(line) > 78 else ""
                line = f"{padded}{el:>2s}{tail}"
        out_lines.append(line)
    return "\n".join(out_lines) + "\n" if changed else pdb_text


def _disambiguate_assembly_copies(atoms: struc.AtomArray) -> tuple[struc.AtomArray, dict[str, list[str]]]:
    """Give repeated symmetry copies from get_assembly() distinct chain IDs (e.g. A, A_2, A_3).

    Returns (updated_atoms, orig_chain_to_copy_chains).
    """
    chains = atoms.chain_id.astype(str)
    res_ids = atoms.res_id.astype(int)
    ins_codes = np.char.strip(atoms.ins_code.astype(str))
    heteros = atoms.hetero.astype(bool)
    atom_names = np.char.strip(atoms.atom_name.astype(str))
    altlocs = (
        np.char.strip(atoms.altloc_id.astype(str))
        if "altloc_id" in atoms.get_annotation_categories()
        else np.full(len(atoms), "", dtype=object)
    )

    seen_counts: dict[tuple[str, int, str, bool, str, str], int] = {}
    new_chains: list[str] = []
    orig_to_copies: dict[str, list[str]] = {}

    for i in range(len(atoms)):
        ch = str(chains[i]).strip()
        sig = (ch, int(res_ids[i]), str(ins_codes[i]), bool(heteros[i]), str(atom_names[i]), str(altlocs[i]))
        copy_idx = seen_counts.get(sig, 0)
        seen_counts[sig] = copy_idx + 1
        new_ch = ch if copy_idx == 0 else f"{ch}_{copy_idx + 1}"
        new_chains.append(new_ch)
        copies = orig_to_copies.setdefault(ch, [])
        if new_ch not in copies:
            copies.append(new_ch)

    if any(len(v) > 1 for v in orig_to_copies.values()):
        atoms = atoms.copy()
        atoms.chain_id = np.array(new_chains, dtype=f"U{max(len(c) for c in new_chains)}")
    return atoms, orig_to_copies


def _resolve_consistent_altlocs(
    atoms: struc.AtomArray,
    preferred_altloc: str | None = None,
) -> tuple[struc.AtomArray, list[str]]:
    """Select one consistent alternate conformer per (chain, res_id, ins_code, hetero).

    Unifies blank-altloc backbone res_name with the chosen altloc's res_name so point-mutation
    microheterogeneity residues never split into two partial residues.
    """
    notes: list[str] = []
    if "altloc_id" not in atoms.get_annotation_categories():
        return atoms, notes

    altlocs = np.char.strip(atoms.altloc_id.astype(str))
    blank_vals = {"", ".", "?"}
    if not any(a not in blank_vals for a in set(altlocs.tolist())):
        return atoms, notes

    occs = (
        atoms.occupancy.astype(float)
        if "occupancy" in atoms.get_annotation_categories()
        else np.ones(len(atoms), dtype=float)
    )
    chains = np.char.strip(atoms.chain_id.astype(str))
    res_ids = atoms.res_id.astype(int)
    ins_codes = np.char.strip(atoms.ins_code.astype(str))
    heteros = atoms.hetero.astype(bool)
    atom_names = np.char.strip(atoms.atom_name.astype(str))
    res_names = np.char.strip(atoms.res_name.astype(str))

    slot_to_indices: dict[tuple[str, int, str, bool], list[int]] = {}
    for idx in range(len(atoms)):
        slot = (str(chains[idx]), int(res_ids[idx]), str(ins_codes[idx]), bool(heteros[idx]))
        slot_to_indices.setdefault(slot, []).append(idx)

    keep_indices: list[int] = []
    rename_overrides: dict[int, str] = {}
    n_mixed_slots = 0

    for _slot, idxs in slot_to_indices.items():
        slot_alts = {str(altlocs[i]) for i in idxs if str(altlocs[i]) not in blank_vals}
        if not slot_alts:
            keep_indices.extend(idxs)
            continue

        n_mixed_slots += 1
        if preferred_altloc and preferred_altloc in slot_alts:
            chosen = preferred_altloc
        else:
            best_score: tuple[float, int, int] | None = None
            chosen = sorted(slot_alts)[0]
            for alt in sorted(slot_alts):
                alt_idxs = [i for i in idxs if str(altlocs[i]) == alt]
                mean_occ = float(np.mean([occs[i] for i in alt_idxs]))
                score = (round(mean_occ, 4), len(alt_idxs), 1 if alt == "A" else 0)
                if best_score is None or score > best_score:
                    best_score = score
                    chosen = alt

        chosen_res_names = [str(res_names[i]) for i in idxs if str(altlocs[i]) == chosen]
        chosen_rn = chosen_res_names[0] if chosen_res_names else str(res_names[idxs[0]])

        seen_names: set[str] = set()
        for i in idxs:
            if str(altlocs[i]) == chosen:
                an = str(atom_names[i])
                if an not in seen_names:
                    seen_names.add(an)
                    keep_indices.append(i)
        for i in idxs:
            if str(altlocs[i]) in blank_vals:
                an = str(atom_names[i])
                if an not in seen_names:
                    seen_names.add(an)
                    keep_indices.append(i)
                    if str(res_names[i]) != chosen_rn:
                        rename_overrides[i] = chosen_rn

    keep_indices.sort()
    out = atoms[np.asarray(keep_indices, dtype=np.int64)].copy()
    if rename_overrides:
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        rn_arr = out.res_name.astype(str)
        max_len = max(len(x) for x in list(rn_arr) + list(rename_overrides.values()))
        rn_arr = rn_arr.astype(f"U{max_len}")
        for old_i, new_rn in rename_overrides.items():
            rn_arr[old_to_new[old_i]] = new_rn
        out.res_name = rn_arr
    if n_mixed_slots:
        notes.append(f"Resolved alternate conformers consistently across {n_mixed_slots} residue slot(s).")
    return out, notes


def _parse_cif_struct_conn(
    cif_block: pdbx_io.CIFBlock,
    atoms: struc.AtomArray,
    atom_lookup: dict[tuple[str, int, str, str], int],
    *,
    use_author_fields: bool = True,
    orig_to_copies: dict[str, list[str]] | None = None,
) -> list[ExplicitLink]:
    """Parse covalent, disulfide, and metal links from mmCIF _struct_conn (including assembly copies)."""
    if "struct_conn" not in cif_block:
        return []
    cat = cif_block["struct_conn"]
    if "conn_type_id" not in cat:
        return []

    conn_types = cat["conn_type_id"].as_array(str)
    n = len(conn_types)

    def _col(name: str, fallback: str | None = None) -> np.ndarray:
        if name in cat:
            return cat[name].as_array(str)
        if fallback and fallback in cat:
            return cat[fallback].as_array(str)
        return np.full(n, "", dtype=object)

    if use_author_fields:
        c1 = _col("ptnr1_auth_asym_id", "ptnr1_label_asym_id")
        r1 = _col("ptnr1_auth_seq_id", "ptnr1_label_seq_id")
        c2 = _col("ptnr2_auth_asym_id", "ptnr2_label_asym_id")
        r2 = _col("ptnr2_auth_seq_id", "ptnr2_label_seq_id")
    else:
        c1 = _col("ptnr1_label_asym_id")
        r1 = _col("ptnr1_label_seq_id")
        c2 = _col("ptnr2_label_asym_id")
        r2 = _col("ptnr2_label_seq_id")

    a1 = _col("ptnr1_label_atom_id", "ptnr1_auth_atom_id")
    a2 = _col("ptnr2_label_atom_id", "ptnr2_auth_atom_id")
    comp1 = _col("ptnr1_auth_comp_id", "ptnr1_label_comp_id")
    comp2 = _col("ptnr2_auth_comp_id", "ptnr2_label_comp_id")
    alt1 = _col("pdbx_ptnr1_label_alt_id")
    alt2 = _col("pdbx_ptnr2_label_alt_id")
    i1 = _col("pdbx_ptnr1_PDB_ins_code")
    i2 = _col("pdbx_ptnr2_PDB_ins_code")
    s1 = _col("ptnr1_symmetry")
    s2 = _col("ptnr2_symmetry")

    has_alt = "altloc_id" in atoms.get_annotation_categories()
    atom_alts = np.char.strip(atoms.altloc_id.astype(str)) if has_alt else np.full(len(atoms), "", dtype=object)
    atom_rns = np.char.strip(atoms.res_name.astype(str))
    coords = atoms.coord

    links: list[ExplicitLink] = []
    seen: set[tuple[str, int, int]] = set()
    for idx in range(n):
        ct = str(conn_types[idx]).strip().lower()
        if ct not in ("covale", "disulf", "metalc"):
            continue
        sym1 = str(s1[idx]).strip()
        sym2 = str(s2[idx]).strip()
        if sym1 not in ("", ".", "?", "1_555") or sym2 not in ("", ".", "?", "1_555"):
            if sym1 != sym2:
                continue
        try:
            res1 = int(str(r1[idx]).strip())
            res2 = int(str(r2[idx]).strip())
        except ValueError:
            continue
        ic1 = "" if str(i1[idx]).strip() in ("", ".", "?") else str(i1[idx]).strip()
        ic2 = "" if str(i2[idx]).strip() in ("", ".", "?") else str(i2[idx]).strip()
        ch1_orig = str(c1[idx]).strip()
        ch2_orig = str(c2[idx]).strip()
        an1 = str(a1[idx]).strip()
        an2 = str(a2[idx]).strip()
        rn1 = str(comp1[idx]).strip().upper()
        rn2 = str(comp2[idx]).strip().upper()
        al1 = "" if str(alt1[idx]).strip() in ("", ".", "?") else str(alt1[idx]).strip()
        al2 = "" if str(alt2[idx]).strip() in ("", ".", "?") else str(alt2[idx]).strip()

        c1_copies = (orig_to_copies or {}).get(ch1_orig, [ch1_orig])
        c2_copies = (orig_to_copies or {}).get(ch2_orig, [ch2_orig])
        # Match corresponding copy indices (0 with 0, 1 with 1, ...)
        for copy_i in range(min(len(c1_copies), len(c2_copies))):
            idx1 = atom_lookup.get((c1_copies[copy_i], res1, ic1, an1))
            idx2 = atom_lookup.get((c2_copies[copy_i], res2, ic2, an2))
            if idx1 is None or idx2 is None or idx1 == idx2:
                continue
            # Validate residue name & altloc identity (never transfer discarded altloc A link to B!)
            if rn1 and rn1 not in (".", "?") and str(atom_rns[idx1]).upper() != rn1:
                continue
            if rn2 and rn2 not in (".", "?") and str(atom_rns[idx2]).upper() != rn2:
                continue
            if al1 and str(atom_alts[idx1]) not in ("", ".", "?", al1):
                continue
            if al2 and str(atom_alts[idx2]) not in ("", ".", "?", al2):
                continue
            dist = float(np.linalg.norm(coords[idx1] - coords[idx2]))
            max_d = 3.4 if ct == "metalc" else 2.65
            if dist > max_d:
                continue
            lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
            sig = (ct, lo, hi)
            if sig not in seen:
                seen.add(sig)
                links.append(ExplicitLink(conn_type=ct, atom_i=lo, atom_j=hi))  # type: ignore[arg-type]
    return links


def _parse_pdb_links_and_conect(
    pdb_text: str,
    atoms: struc.AtomArray,
    atom_lookup: dict[tuple[str, int, str, str], int],
    orig_to_copies: dict[str, list[str]] | None = None,
) -> tuple[list[ExplicitLink], list[tuple[int, int]]]:
    """Parse PDB LINK, SSBOND, and CONECT records with metal, altloc, and distance validation."""
    has_alt = "altloc_id" in atoms.get_annotation_categories()
    atom_alts = np.char.strip(atoms.altloc_id.astype(str)) if has_alt else np.full(len(atoms), "", dtype=object)
    atom_rns = np.char.strip(atoms.res_name.astype(str))
    elems = np.char.upper(atoms.element.astype(str))
    coords = atoms.coord

    # Map PDB atom serial numbers (only unambiguous when assembly did not duplicate serials)
    serial_to_idx: dict[int, int] = {}
    if "atom_id" in atoms.get_annotation_categories() and not any(
        len(v) > 1 for v in (orig_to_copies or {}).values()
    ):
        for i, sid in enumerate(atoms.atom_id):
            serial_to_idx.setdefault(int(sid), i)

    links: list[ExplicitLink] = []
    conect_pairs: list[tuple[int, int]] = []
    seen_links: set[tuple[str, int, int]] = set()
    seen_conect: set[tuple[int, int]] = set()

    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec == "SSBOND" and len(line) >= 35:
            sym1 = line[59:65].strip() if len(line) >= 65 else ""
            sym2 = line[66:72].strip() if len(line) >= 72 else ""
            if sym1 and sym2 and sym1 != sym2:
                continue
            try:
                c1 = line[15].strip()
                r1 = int(line[17:21].strip())
                ic1 = line[21].strip()
                c2 = line[29].strip()
                r2 = int(line[31:35].strip())
                ic2 = line[35].strip() if len(line) > 35 else ""
            except ValueError:
                continue
            c1_copies = (orig_to_copies or {}).get(c1, [c1])
            c2_copies = (orig_to_copies or {}).get(c2, [c2])
            for copy_i in range(min(len(c1_copies), len(c2_copies))):
                idx1 = atom_lookup.get((c1_copies[copy_i], r1, ic1, "SG"))
                idx2 = atom_lookup.get((c2_copies[copy_i], r2, ic2, "SG"))
                if idx1 is not None and idx2 is not None and idx1 != idx2:
                    if float(np.linalg.norm(coords[idx1] - coords[idx2])) <= 2.65:
                        lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
                        if ("disulf", lo, hi) not in seen_links:
                            seen_links.add(("disulf", lo, hi))
                            links.append(ExplicitLink("disulf", lo, hi))
        elif rec == "LINK" and len(line) >= 57:
            sym1 = line[59:65].strip() if len(line) >= 65 else ""
            sym2 = line[66:72].strip() if len(line) >= 72 else ""
            if sym1 and sym2 and sym1 != sym2:
                continue
            try:
                a1 = line[12:16].strip()
                al1 = line[16].strip()
                rn1 = line[17:20].strip().upper()
                c1 = line[21].strip()
                r1 = int(line[22:26].strip())
                ic1 = line[26].strip()
                a2 = line[42:46].strip()
                al2 = line[46].strip()
                rn2 = line[47:50].strip().upper()
                c2 = line[51].strip()
                r2 = int(line[52:56].strip())
                ic2 = line[56].strip()
            except ValueError:
                continue
            c1_copies = (orig_to_copies or {}).get(c1, [c1])
            c2_copies = (orig_to_copies or {}).get(c2, [c2])
            for copy_i in range(min(len(c1_copies), len(c2_copies))):
                idx1 = atom_lookup.get((c1_copies[copy_i], r1, ic1, a1))
                idx2 = atom_lookup.get((c2_copies[copy_i], r2, ic2, a2))
                if idx1 is None or idx2 is None or idx1 == idx2:
                    continue
                if rn1 and str(atom_rns[idx1]).upper() != rn1:
                    continue
                if rn2 and str(atom_rns[idx2]).upper() != rn2:
                    continue
                if al1 and str(atom_alts[idx1]) not in ("", ".", "?", al1):
                    continue
                if al2 and str(atom_alts[idx2]) not in ("", ".", "?", al2):
                    continue
                el1, el2 = str(elems[idx1]), str(elems[idx2])
                if el1 in METAL_ELEMENTS or el2 in METAL_ELEMENTS:
                    ct: Literal["covale", "disulf", "metalc"] = "metalc"
                    max_d = 3.4
                elif el1 == "S" and el2 == "S":
                    ct = "disulf"
                    max_d = 2.65
                else:
                    ct = "covale"
                    max_d = 2.65
                if float(np.linalg.norm(coords[idx1] - coords[idx2])) > max_d:
                    continue
                lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
                if (ct, lo, hi) not in seen_links:
                    seen_links.add((ct, lo, hi))
                    links.append(ExplicitLink(ct, lo, hi))
        elif rec == "CONECT" and serial_to_idx:
            fields = [line[6:11], line[11:16], line[16:21], line[21:26], line[26:31]]
            nums = []
            for f in fields:
                f = f.strip()
                if f:
                    try:
                        nums.append(int(f))
                    except ValueError:
                        pass
            if len(nums) >= 2 and nums[0] in serial_to_idx:
                i0 = serial_to_idx[nums[0]]
                for nb_s in nums[1:]:
                    if nb_s in serial_to_idx:
                        j0 = serial_to_idx[nb_s]
                        if i0 != j0:
                            lo, hi = (i0, j0) if i0 < j0 else (j0, i0)
                            if (lo, hi) not in seen_conect:
                                seen_conect.add((lo, hi))
                                conect_pairs.append((lo, hi))
    return links, conect_pairs


def _sanitize_elements(atoms: struc.AtomArray) -> None:
    """Normalize element symbols without turning polymer alpha-carbons ('CA') into Calcium."""
    elems = [str(e).strip().upper() for e in atoms.element]
    for i, el in enumerate(elems):
        if el in ("", ".", "?"):
            elems[i] = _infer_element_from_atom_name(
                str(atoms.atom_name[i]), str(atoms.res_name[i]), bool(atoms.hetero[i])
            )
    max_len = max((len(e) for e in elems), default=2)
    atoms.element = np.array(elems, dtype=f"U{max(max_len, 2)}")


def _load_external_ligand_atoms(
    ligand_file: Path,
    *,
    chain_id: str = "Z",
    res_name: str = "EXT",
    res_id: int = 1,
) -> tuple[struc.AtomArray, Chem.Mol | None]:
    """Load an external SDF/MOL/MOL2/PDB ligand file into a Biotite AtomArray + Kekulized RDKit Mol."""
    suffix = ligand_file.suffix.lower()
    mol: Chem.Mol | None = None
    if suffix in (".sdf", ".mol"):
        supplier = Chem.SDMolSupplier(str(ligand_file), removeHs=False, sanitize=True)
        mol = next((m for m in supplier if m is not None), None)
        if mol is None:
            supplier = Chem.SDMolSupplier(str(ligand_file), removeHs=False, sanitize=False)
            mol = next((m for m in supplier if m is not None), None)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(ligand_file), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMol2File(str(ligand_file), removeHs=False, sanitize=False)
    elif suffix in (".pdb", ".ent", ".cif", ".mmcif"):
        loaded = load_structure(ligand_file, compute_sasa=False)
        arr = loaded.atoms.copy()
        arr.chain_id[:] = chain_id
        arr.res_name[:] = res_name
        arr.res_id[:] = res_id
        arr.hetero[:] = True
        return arr, None

    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Could not read 3D ligand coordinates from {ligand_file}")

    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    arr = struc.AtomArray(n)
    elem_counts: dict[str, int] = {}
    charges = np.zeros(n, dtype=int)
    for i in range(n):
        atom = mol.GetAtomWithIdx(i)
        sym = atom.GetSymbol().upper()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        pos = conf.GetAtomPosition(i)
        arr.coord[i] = [pos.x, pos.y, pos.z]
        arr.chain_id[i] = chain_id
        arr.res_id[i] = res_id
        arr.ins_code[i] = ""
        arr.res_name[i] = res_name
        arr.hetero[i] = True
        arr.element[i] = sym
        arr.atom_name[i] = f"{sym}{elem_counts[sym]}"
        charges[i] = int(atom.GetFormalCharge())

    arr.set_annotation("occupancy", np.ones(n, dtype=float))
    arr.set_annotation("b_factor", np.zeros(n, dtype=float))
    arr.set_annotation("charge", charges)
    arr.set_annotation("atom_id", np.arange(1, n + 1, dtype=int))

    # Kekulize a copy so aromatic rings keep alternating DOUBLE/SINGLE bond orders
    kek_mol = Chem.Mol(mol)
    try:
        Chem.Kekulize(kek_mol, clearAromaticFlags=False)
    except Exception:
        pass

    bond_list = struc.BondList(n)
    for bond, kbond in zip(mol.GetBonds(), kek_mol.GetBonds(), strict=True):
        is_arom = bond.GetIsAromatic()
        kbt = kbond.GetBondType()
        if is_arom:
            btype = struc.BondType.AROMATIC_DOUBLE if kbt == Chem.BondType.DOUBLE else struc.BondType.AROMATIC_SINGLE
        elif kbt == Chem.BondType.DOUBLE:
            btype = struc.BondType.DOUBLE
        elif kbt == Chem.BondType.TRIPLE:
            btype = struc.BondType.TRIPLE
        else:
            btype = struc.BondType.SINGLE
        bond_list.add_bond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), btype)
    arr.bonds = bond_list
    return arr, mol


def _build_bond_records(atoms: struc.AtomArray, explicit_links: list[ExplicitLink]) -> list[BondRecord]:
    """Convert Biotite BondList + explicit links into normalized BondRecord list."""
    records: list[BondRecord] = []
    seen: set[tuple[int, int]] = set()

    # Record explicit links first so explicit metal/disulfide classification takes precedence
    for link in explicit_links:
        lo, hi = (link.atom_i, link.atom_j) if link.atom_i < link.atom_j else (link.atom_j, link.atom_i)
        if (lo, hi) in seen:
            continue
        seen.add((lo, hi))
        if link.conn_type == "metalc":
            records.append(BondRecord(lo, hi, order=1, kind="metal"))
        elif link.conn_type == "disulf":
            records.append(BondRecord(lo, hi, order=1, kind="disulfide"))
        else:
            records.append(BondRecord(lo, hi, order=1, kind="covalent"))

    if atoms.bonds is not None:
        raw = atoms.bonds.as_array()
        for row in raw:
            i, j, btype = int(row[0]), int(row[1]), int(row[2])
            if i == j:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            if (lo, hi) in seen:
                continue
            seen.add((lo, hi))
            bt = struc.BondType(btype)
            if bt in (
                struc.BondType.AROMATIC_SINGLE,
                struc.BondType.AROMATIC_DOUBLE,
                struc.BondType.AROMATIC_TRIPLE,
                struc.BondType.AROMATIC,
            ):
                order = 2 if bt == struc.BondType.AROMATIC_DOUBLE else 1
                kind: Literal["covalent", "aromatic", "elastic", "metal", "disulfide"] = "aromatic"
            elif bt == struc.BondType.DOUBLE:
                order, kind = 2, "covalent"
            elif bt == struc.BondType.TRIPLE:
                order, kind = 3, "covalent"
            elif bt == struc.BondType.COORDINATION:
                order, kind = 1, "metal"
            else:
                order, kind = 1, "covalent"
            records.append(BondRecord(lo, hi, order=order, kind=kind))

    return records


def _infer_missing_nonpoly_bonds(
    atoms: struc.AtomArray,
    residue_keys: list[ResidueKey],
    residue_to_indices: dict[ResidueKey, np.ndarray],
    atom_to_residue: list[ResidueKey],
    explicit_metal_pairs: set[tuple[int, int]],
    external_key: ResidueKey | None,
) -> list[tuple[int, int]]:
    """Infer missing intra-residue bonds for non-CCD ligands and inter-residue non-polymer bonds
    (e.g., glycans/hetero-peptides lacking LINK records), strictly excluding metal coordination.
    """
    existing: set[tuple[int, int]] = set()
    bonded_atoms: set[int] = set()
    if atoms.bonds is not None:
        for row in atoms.bonds.as_array():
            i, j = int(row[0]), int(row[1])
            lo, hi = (i, j) if i < j else (j, i)
            existing.add((lo, hi))
            bonded_atoms.add(i)
            bonded_atoms.add(j)

    elems = np.char.upper(atoms.element.astype(str))
    coords = atoms.coord
    new_edges: list[tuple[int, int]] = []

    # 1. Intra-residue fallback for unbonded non-CCD or partially-matched HETATM residues (excluding external SDF)
    for rk in residue_keys:
        if rk == external_key or rk.res_name.upper() in WATER_NAMES:
            continue
        idxs = residue_to_indices[rk]
        heavy = [int(i) for i in idxs if str(elems[i]) not in _HYDROGEN_ELEMENTS]
        if len(heavy) <= 1:
            continue
        unbonded = {i for i in heavy if i not in bonded_atoms}
        if not unbonded:
            continue
        # Only infer intra-residue bonds on HETATM / non-standard residues (avoid gluing mangled polymer stubs)
        if not bool(np.all(atoms.hetero[idxs])) and rk.res_name.upper() in (STANDARD_AA | STANDARD_NA):
            continue
        h_arr = np.asarray(heavy, dtype=np.int64)
        tree = cKDTree(coords[h_arr])
        for pi, pj in tree.query_pairs(r=2.15):
            ai, aj = int(h_arr[pi]), int(h_arr[pj])
            if ai not in unbonded and aj not in unbonded:
                continue
            ei, ej = str(elems[ai]), str(elems[aj])
            if ei in METAL_ELEMENTS or ej in METAL_ELEMENTS:
                continue
            cutoff = 2.15 if (ei == "S" and ej == "S") else (1.92 if ("S" in (ei, ej) or "P" in (ei, ej) or "CL" in (ei, ej) or "BR" in (ei, ej)) else 1.72)
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= cutoff:
                lo, hi = (ai, aj) if ai < aj else (aj, ai)
                if (lo, hi) not in existing:
                    existing.add((lo, hi))
                    new_edges.append((lo, hi))

    # 2. Inter-residue covalent links between non-polymer non-water non-metal residues (glycans/hetero-peptides)
    het_heavy: list[int] = []
    for rk in residue_keys:
        if rk == external_key or rk.res_name.upper() in WATER_NAMES:
            continue
        idxs = residue_to_indices[rk]
        if not bool(np.all(atoms.hetero[idxs])):
            continue
        for i in idxs:
            el = str(elems[int(i)])
            if el not in _HYDROGEN_ELEMENTS and el not in METAL_ELEMENTS:
                het_heavy.append(int(i))

    if len(het_heavy) > 1:
        h_arr = np.asarray(het_heavy, dtype=np.int64)
        tree = cKDTree(coords[h_arr])
        for pi, pj in tree.query_pairs(r=2.20):
            ai, aj = int(h_arr[pi]), int(h_arr[pj])
            ra, rb = atom_to_residue[ai], atom_to_residue[aj]
            if ra == rb:
                continue
            lo, hi = (ai, aj) if ai < aj else (aj, ai)
            if (lo, hi) in existing or (lo, hi) in explicit_metal_pairs:
                continue
            # Never fuse a ligand containing a metal (e.g. HEM) to a coordinated O2/CO/water via geometry
            if any(str(elems[k]) in METAL_ELEMENTS for k in residue_to_indices[ra]) or any(
                str(elems[k]) in METAL_ELEMENTS for k in residue_to_indices[rb]
            ):
                continue
            ei, ej = str(elems[ai]), str(elems[aj])
            cutoff = 2.20 if (ei == "S" and ej == "S") else 1.80
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= cutoff:
                existing.add((lo, hi))
                new_edges.append((lo, hi))

    return new_edges


def _classify_polymers(
    atoms: struc.AtomArray,
    residue_keys: list[ResidueKey],
    residue_to_indices: dict[ResidueKey, np.ndarray],
    atom_to_residue: list[ResidueKey],
    bond_records: list[BondRecord],
    external_key: ResidueKey | None,
) -> tuple[set[ResidueKey], set[ResidueKey], set[ResidueKey]]:
    """Classify protein polymer residues, nucleic polymer residues, and terminal caps cleanly.

    Uses both standard polymer annotations and covalent backbone connectivity so:
    - Modified HETATM nucleotides (PSU, 5MC, 7MG, ...) linked into an RNA/DNA chain are included.
    - Modified HETATM amino acids (MSE, SEP, TPO, ...) linked into a protein chain are included.
    - Free monomeric HETATM PTR/SEP/TPO ligands (not bonded to a polymer chain) stay ligands.
    - Terminal caps (ACE, NME, NH2) covalently attached to a polymer chain are flagged as caps.
    """
    prot_res: set[ResidueKey] = set()
    na_res: set[ResidueKey] = set()
    cap_res: set[ResidueKey] = set()

    # Build inter-residue covalent adjacency (excluding metal coordination)
    res_adj: dict[ResidueKey, set[ResidueKey]] = {rk: set() for rk in residue_keys}
    for b in bond_records:
        if b.kind == "metal":
            continue
        ra, rb = atom_to_residue[b.atom_i], atom_to_residue[b.atom_j]
        if ra != rb:
            res_adj[ra].add(rb)
            res_adj[rb].add(ra)

    # Pass 1: seed clear ATOM polymer residues (standard AA / NA or backbone-bearing non-hetero)
    for rk in residue_keys:
        if rk == external_key or rk.res_name.upper() in WATER_NAMES:
            continue
        idxs = residue_to_indices[rk]
        is_het = bool(np.all(atoms.hetero[idxs]))
        rn = rk.res_name.upper()
        names = {str(x).strip() for x in atoms.atom_name[idxs]}
        if not is_het:
            if rn in STANDARD_AA or rn in MODIFIED_AA_PARENT or {"N", "CA", "C"}.issubset(names):
                prot_res.add(rk)
            elif rn in STANDARD_NA or {"C4'", "C1'"}.issubset(names) or {"P", "O5'"}.issubset(names):
                na_res.add(rk)

    # Pass 2: propagate along same-chain covalent backbone bonds to absorb HETATM modified residues (PSU, MSE, SEP...)
    changed = True
    while changed:
        changed = False
        for rk in residue_keys:
            if rk == external_key or rk in prot_res or rk in na_res or rk.res_name.upper() in WATER_NAMES:
                continue
            rn = rk.res_name.upper()
            nbs_same_chain = [nb for nb in res_adj.get(rk, set()) if nb.chain_id == rk.chain_id]
            if not nbs_same_chain:
                continue
            idxs = residue_to_indices[rk]
            names = {str(x).strip() for x in atoms.atom_name[idxs]}
            if rn in POLYMER_CAP_NAMES and any(nb in prot_res for nb in nbs_same_chain):
                cap_res.add(rk)
                continue
            if any(nb in prot_res for nb in nbs_same_chain) and (
                rn in STANDARD_AA or rn in MODIFIED_AA_PARENT or {"N", "CA", "C"}.issubset(names)
            ):
                prot_res.add(rk)
                changed = True
            elif any(nb in na_res for nb in nbs_same_chain) and (
                rn in STANDARD_NA or {"C4'", "C1'"}.issubset(names) or {"C3'", "O3'"}.issubset(names)
            ):
                na_res.add(rk)
                changed = True

    return prot_res, na_res, cap_res


def _compute_sasa_arrays(atoms: struc.AtomArray) -> tuple[np.ndarray, np.ndarray]:
    """Compute NACCESS-style Shrake-Rupley SASA and relative solvent accessibility (0..1)."""
    n = len(atoms)
    sasa_bound = np.zeros(n, dtype=float)
    sasa_rsa = np.zeros(n, dtype=float)

    elems = np.char.upper(atoms.element.astype(str))
    is_water = np.isin(np.char.upper(atoms.res_name.astype(str)), list(WATER_NAMES))
    is_heavy = ~np.isin(elems, list(_HYDROGEN_ELEMENTS))
    active_idx = np.flatnonzero((~is_water) & is_heavy)
    if len(active_idx) == 0:
        return sasa_bound, sasa_rsa

    sub = atoms[active_idx]
    raw_sasa = struc.sasa(sub, probe_radius=1.4, point_number=200, vdw_radii="Single", ignore_ions=False)
    raw_sasa = np.nan_to_num(raw_sasa, nan=0.0, posinf=0.0, neginf=0.0)
    sasa_bound[active_idx] = raw_sasa

    for idx in active_idx:
        denom = _ELEMENT_MAX_SASA.get(str(elems[idx]), 50.0)
        sasa_rsa[idx] = float(np.clip(sasa_bound[idx] / denom, 0.0, 1.0))

    return sasa_bound, sasa_rsa


def load_structure(
    path: str | Path,
    *,
    model: int = 1,
    assembly_id: str | None = None,
    altloc: str | None = None,
    ligand_file: str | Path | None = None,
    ligand_resname: str = "EXT",
    ligand_chain: str = "Z",
    use_author_fields: bool = True,
    compute_sasa: bool = False,
) -> LoadedStructure:
    """Load a PDB, mmCIF, or BinaryCIF structure cleanly with Biotite."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Structure file not found: {p}")

    load_warnings: list[str] = []
    suffixes = [s.lower() for s in p.suffixes]
    is_cif = any(s in (".cif", ".mmcif") for s in suffixes)
    is_bcif = any(s == ".bcif" for s in suffixes)

    cif_block: pdbx_io.CIFBlock | None = None
    pdb_text: str | None = None
    extra = ["occupancy", "b_factor", "charge", "atom_id"]

    if is_bcif:
        raw_bytes = gzip.open(p, "rb").read() if p.suffix.lower() == ".gz" else p.read_bytes()
        bf = pdbx_io.BinaryCIFFile.read(io.BytesIO(raw_bytes))
        cif_block = bf.block  # type: ignore[assignment]
        if assembly_id is not None:
            atoms = pdbx_io.get_assembly(
                bf,
                assembly_id=assembly_id,
                model=model,
                altloc="all",
                extra_fields=extra,
                use_author_fields=use_author_fields,
                include_bonds=False,
            )
        else:
            atoms = pdbx_io.get_structure(
                bf,
                model=model,
                altloc="all",
                extra_fields=extra,
                use_author_fields=use_author_fields,
                include_bonds=False,
            )
    elif is_cif:
        buf = _open_text(p)
        cf = pdbx_io.CIFFile.read(buf)
        cif_block = cf.block
        if assembly_id is not None:
            atoms = pdbx_io.get_assembly(
                cf,
                assembly_id=assembly_id,
                model=model,
                altloc="all",
                extra_fields=extra,
                use_author_fields=use_author_fields,
                include_bonds=False,
            )
        else:
            atoms = pdbx_io.get_structure(
                cf,
                model=model,
                altloc="all",
                extra_fields=extra,
                use_author_fields=use_author_fields,
                include_bonds=False,
            )
    else:
        buf = _open_text(p)
        pdb_text = _ensure_pdb_elements(buf.getvalue())
        pf = pdb_io.PDBFile.read(io.StringIO(pdb_text))
        if assembly_id is not None:
            atoms = pdb_io.get_assembly(
                pf,
                assembly_id=assembly_id,
                model=model,
                altloc="all",
                extra_fields=extra,
                include_bonds=False,
            )
        else:
            atoms = pdb_io.get_structure(
                pf,
                model=model,
                altloc="all",
                extra_fields=extra,
                include_bonds=False,
            )

    if isinstance(atoms, struc.AtomArrayStack):
        atoms = atoms[0]
    if len(atoms) == 0:
        raise ValueError(f"Structure {p} contains zero atoms in model {model}")

    finite_mask = np.all(np.isfinite(atoms.coord), axis=1)
    if not np.all(finite_mask):
        load_warnings.append(f"Dropped {int((~finite_mask).sum())} atom(s) with non-finite coordinates.")
        atoms = atoms[finite_mask]

    orig_to_copies: dict[str, list[str]] | None = None
    if assembly_id is not None:
        atoms, orig_to_copies = _disambiguate_assembly_copies(atoms)

    atoms, alt_notes = _resolve_consistent_altlocs(atoms, preferred_altloc=altloc)
    load_warnings.extend(alt_notes)
    _sanitize_elements(atoms)

    if "occupancy" in atoms.get_annotation_categories():
        zero_occ = int((atoms.occupancy <= 0.0).sum())
        if zero_occ > 0:
            load_warnings.append(f"Structure contains {zero_occ} zero-occupancy atom(s).")

    # Compute receptor CCD + polymer bonds BEFORE concatenating any external SDF/MOL ligand
    # so PDB CCD entry 'LIG' can never inject phantom bonds into docked ligands.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ccd_bonds = struc.connect_via_residue_names(atoms, inter_residue=True)

    raw_ccd = ccd_bonds.as_array()
    if len(raw_ccd) > 0:
        same_res = (
            (atoms.chain_id[raw_ccd[:, 0]] == atoms.chain_id[raw_ccd[:, 1]])
            & (atoms.res_id[raw_ccd[:, 0]] == atoms.res_id[raw_ccd[:, 1]])
            & (atoms.ins_code[raw_ccd[:, 0]] == atoms.ins_code[raw_ccd[:, 1]])
            & (atoms.hetero[raw_ccd[:, 0]] == atoms.hetero[raw_ccd[:, 1]])
        )
        dists = np.linalg.norm(atoms.coord[raw_ccd[:, 0]] - atoms.coord[raw_ccd[:, 1]], axis=1)
        atoms.bonds = struc.BondList(len(atoms), raw_ccd[same_res | (dists <= 2.25)])
    else:
        atoms.bonds = ccd_bonds

    rdkit_mols: dict[ResidueKey, Chem.Mol] = {}
    external_ligand_key: ResidueKey | None = None
    if ligand_file is not None:
        ext_path = Path(ligand_file)
        existing_chains = {str(c).strip() for c in atoms.chain_id}
        chosen_chain = ligand_chain
        if chosen_chain in existing_chains:
            for cand in ("Z", "L", "X", "Y", "EXT", "LG1", "LG2"):
                if cand not in existing_chains:
                    chosen_chain = cand
                    break
        eff_resname = "EXT" if ligand_resname.upper() == _EXTERNAL_LIG_CCD_AVOID else ligand_resname
        lig_atoms, lig_mol = _load_external_ligand_atoms(
            ext_path, chain_id=chosen_chain, res_name=eff_resname, res_id=1
        )
        common_cats = set(atoms.get_annotation_categories()) & set(lig_atoms.get_annotation_categories())
        for cat in list(atoms.get_annotation_categories()):
            if cat not in common_cats:
                atoms.del_annotation(cat)
        for cat in list(lig_atoms.get_annotation_categories()):
            if cat not in common_cats:
                lig_atoms.del_annotation(cat)
        atoms = atoms + lig_atoms
        external_ligand_key = ResidueKey(chosen_chain, 1, "", eff_resname)
        if lig_mol is not None:
            rdkit_mols[external_ligand_key] = lig_mol

    # Index residues and atoms cleanly
    residue_keys: list[ResidueKey] = []
    residue_to_list: dict[ResidueKey, list[int]] = {}
    atom_to_residue: list[ResidueKey] = []
    atom_lookup: dict[tuple[str, int, str, str], int] = {}

    for i in range(len(atoms)):
        ch = str(atoms.chain_id[i]).strip()
        rid = int(atoms.res_id[i])
        ic = str(atoms.ins_code[i]).strip()
        rn = str(atoms.res_name[i]).strip()
        an = str(atoms.atom_name[i]).strip()
        rk = ResidueKey(ch, rid, ic, rn)
        if rk not in residue_to_list:
            residue_keys.append(rk)
            residue_to_list[rk] = []
        residue_to_list[rk].append(i)
        atom_to_residue.append(rk)
        atom_lookup.setdefault((ch, rid, ic, an), i)

    residue_to_indices = {rk: np.asarray(idxs, dtype=np.int64) for rk, idxs in residue_to_list.items()}

    explicit_links: list[ExplicitLink] = []
    conect_pairs: list[tuple[int, int]] = []
    if cif_block is not None:
        explicit_links = _parse_cif_struct_conn(
            cif_block,
            atoms,
            atom_lookup,
            use_author_fields=use_author_fields,
            orig_to_copies=orig_to_copies,
        )
    elif pdb_text is not None:
        explicit_links, conect_pairs = _parse_pdb_links_and_conect(
            pdb_text, atoms, atom_lookup, orig_to_copies=orig_to_copies
        )

    explicit_metal_pairs: set[tuple[int, int]] = set()
    for link in explicit_links:
        lo, hi = (link.atom_i, link.atom_j) if link.atom_i < link.atom_j else (link.atom_j, link.atom_i)
        if link.conn_type in ("covale", "disulf"):
            atoms.bonds.add_bond(lo, hi, struc.BondType.SINGLE)
        elif link.conn_type == "metalc":
            explicit_metal_pairs.add((lo, hi))

    elems = np.char.upper(atoms.element.astype(str))
    for lo, hi in conect_pairs:
        if str(elems[lo]) in METAL_ELEMENTS or str(elems[hi]) in METAL_ELEMENTS:
            explicit_metal_pairs.add((lo, hi))
            explicit_links.append(ExplicitLink("metalc", lo, hi))
        else:
            atoms.bonds.add_bond(lo, hi, struc.BondType.SINGLE)

    # Infer missing intra-residue bonds (non-CCD ligands) and inter-residue non-polymer bonds (glycans/peptides)
    inferred_edges = _infer_missing_nonpoly_bonds(
        atoms, residue_keys, residue_to_indices, atom_to_residue, explicit_metal_pairs, external_ligand_key
    )
    for lo, hi in inferred_edges:
        atoms.bonds.add_bond(lo, hi, struc.BondType.SINGLE)

    bond_records = _build_bond_records(atoms, explicit_links)
    prot_res, na_res, cap_res = _classify_polymers(
        atoms, residue_keys, residue_to_indices, atom_to_residue, bond_records, external_ligand_key
    )

    stem = p.name
    for suf in (".gz", ".cif", ".mmcif", ".bcif", ".pdb", ".ent"):
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]

    loaded = LoadedStructure(
        name=stem,
        atoms=atoms,
        residue_keys=residue_keys,
        residue_to_indices=residue_to_indices,
        atom_to_residue=atom_to_residue,
        polymer_chains={rk.chain_id for rk in (prot_res | na_res)},
        protein_chains={rk.chain_id for rk in prot_res},
        nucleic_chains={rk.chain_id for rk in na_res},
        protein_residues=prot_res,
        nucleic_residues=na_res,
        capping_residues=cap_res,
        explicit_links=explicit_links,
        bond_records=bond_records,
        rdkit_mols=rdkit_mols,
        external_ligand_key=external_ligand_key,
        warnings=load_warnings,
        source_path=p,
    )

    if compute_sasa:
        loaded.sasa_bound, loaded.sasa_rsa = _compute_sasa_arrays(atoms)

    return loaded


def discover_ligands(
    structure: LoadedStructure,
    *,
    include_buffers: bool = False,
    include_metals: bool = True,
) -> list[LigandCandidate]:
    """Discover and classify all candidate ligands, cofactors, glycans, and catalytic metals."""
    non_poly: list[ResidueKey] = [
        rk
        for rk in structure.residue_keys
        if not structure.is_polymer_residue(rk)
        and rk not in structure.capping_residues
        and not structure.is_water(rk)
    ]
    if not non_poly:
        return []

    non_poly_set = set(non_poly)
    adj: dict[ResidueKey, set[ResidueKey]] = {rk: set() for rk in non_poly}
    covalent_to_poly: set[ResidueKey] = set()

    for b in structure.bond_records:
        if b.kind == "metal":
            continue
        ra = structure.atom_to_residue[b.atom_i]
        rb = structure.atom_to_residue[b.atom_j]
        if ra == rb:
            continue
        if ra in non_poly_set and rb in non_poly_set:
            if not structure.is_metal(ra) and not structure.is_metal(rb):
                adj[ra].add(rb)
                adj[rb].add(ra)
        elif ra in non_poly_set and structure.is_polymer_residue(rb):
            if not structure.is_metal(ra):
                covalent_to_poly.add(ra)
        elif rb in non_poly_set and structure.is_polymer_residue(ra):
            if not structure.is_metal(rb):
                covalent_to_poly.add(rb)

    visited: set[ResidueKey] = set()
    candidates: list[LigandCandidate] = []

    for rk in non_poly:
        if rk in visited:
            continue
        if structure.is_metal(rk):
            visited.add(rk)
            rn = rk.res_name.upper()
            is_salt = rn in SALT_AND_BUFFER_NAMES and rn not in CATALYTIC_METALS
            if is_salt and not include_buffers:
                continue
            if not is_salt and not include_metals:
                continue
            cat: Literal[
                "organic_ligand",
                "cofactor",
                "glycan",
                "peptide_ligand",
                "catalytic_metal",
                "buffer_salt",
                "water",
            ] = "buffer_salt" if is_salt else "catalytic_metal"
            candidates.append(LigandCandidate((rk,), cat, len(structure.heavy_indices([rk])), False))
            continue

        comp: list[ResidueKey] = []
        queue = [rk]
        visited.add(rk)
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)
        comp.sort()
        n_heavy = len(structure.heavy_indices(comp))
        if n_heavy == 0:
            continue
        res_names = {r.res_name.upper() for r in comp}
        cov_poly = any(r in covalent_to_poly for r in comp)

        if len(comp) == 1 and next(iter(res_names)) in SALT_AND_BUFFER_NAMES:
            cat = "buffer_salt"
            if not include_buffers:
                continue
        elif res_names.issubset(GLYCAN_MONOMERS):
            cat = "glycan"
        elif res_names.issubset(STANDARD_AA | set(MODIFIED_AA_PARENT)):
            cat = "peptide_ligand"
        elif res_names & COFACTOR_NAMES:
            cat = "cofactor"
        else:
            cat = "organic_ligand"

        candidates.append(LigandCandidate(tuple(comp), cat, n_heavy, cov_poly))

    def _rank_key(c: LigandCandidate) -> tuple[int, int, ResidueKey]:
        if c.category in ("organic_ligand", "peptide_ligand", "cofactor") and c.n_heavy_atoms >= 5:
            tier = 0
        elif c.category == "glycan":
            tier = 1
        elif c.category in ("organic_ligand", "peptide_ligand", "cofactor"):
            tier = 2
        elif c.category == "catalytic_metal":
            tier = 3
        else:
            tier = 4
        return (tier, -c.n_heavy_atoms, c.primary)

    candidates.sort(key=_rank_key)
    return candidates


def select_ligand_residues(
    structure: LoadedStructure,
    *,
    ligand: str | None = None,
    chain: str | None = None,
    res_id: int | None = None,
    ligand_residues: list[str] | None = None,
    expand_covalent: bool = True,
) -> list[ResidueKey]:
    """Resolve user ligand selection (name, chain/resid, explicit list, or auto-detect)."""
    if ligand_residues:
        chosen: list[ResidueKey] = []
        for spec in ligand_residues:
            parts = [p.strip() for p in spec.split(":")]
            if len(parts) == 2:
                c_spec, r_spec = parts
                rn_spec = None
            elif len(parts) == 3:
                c_spec, rn_spec, r_spec = parts
            else:
                raise ValueError(f"Invalid residue spec {spec!r}; expected CHAIN:RESID or CHAIN:RESNAME:RESID")
            r_num_str = r_spec
            ins_spec = ""
            if r_spec and r_spec[-1].isalpha():
                r_num_str, ins_spec = r_spec[:-1], r_spec[-1]
            r_num = int(r_num_str)
            matches = [
                rk
                for rk in structure.residue_keys
                if rk.chain_id == c_spec
                and rk.res_id == r_num
                and rk.ins_code == ins_spec
                and (rn_spec is None or rk.res_name.upper() == rn_spec.upper())
            ]
            if not matches:
                raise ValueError(f"Residue spec {spec!r} not found in {structure.name}")
            chosen.extend(matches)
        return list(dict.fromkeys(chosen))

    if ligand is not None or res_id is not None:
        lig_up = ligand.strip().upper() if ligand is not None else None
        matches = [
            rk
            for rk in structure.residue_keys
            if (lig_up is None or rk.res_name.upper() == lig_up)
            and (chain is None or rk.chain_id == chain)
            and (res_id is None or rk.res_id == res_id)
        ]
        if not matches:
            raise ValueError(f"Ligand {ligand!r} (chain={chain}, res_id={res_id}) not found in {structure.name}")
        # Prefer non-polymer matches over polymer matches (e.g. VAL 317 over polymer VAL 7 in 3TMN)
        non_poly_matches = [rk for rk in matches if not structure.is_polymer_residue(rk)]
        seed = non_poly_matches[0] if non_poly_matches else matches[0]
        if not expand_covalent or structure.is_polymer_residue(seed) or structure.is_metal(seed):
            return [seed]
        for cand in discover_ligands(structure, include_buffers=True, include_metals=True):
            if seed in cand.residues:
                return list(cand.residues)
        return [seed]

    # Auto-select external ligand first if one was attached via --ligand-file
    if structure.external_ligand_key is not None and chain is None:
        return [structure.external_ligand_key]

    cands = discover_ligands(structure, include_buffers=False, include_metals=True)
    if chain is not None:
        cands = [c for c in cands if any(r.chain_id == chain for r in c.residues)]
        if not cands:
            cands = [
                c
                for c in discover_ligands(structure, include_buffers=True, include_metals=True)
                if any(r.chain_id == chain for r in c.residues)
            ]
    if not cands and chain is None:
        cands = discover_ligands(structure, include_buffers=True, include_metals=True)
    if not cands:
        raise ValueError(f"No ligand candidates found in {structure.name} (chain={chain})")
    return list(cands[0].residues)


def _parse_resnum_with_icode(tok: str) -> tuple[int, str]:
    tok = tok.strip()
    if tok and tok[-1].isalpha():
        return int(tok[:-1]), tok[-1]
    return int(tok), ""


def parse_domain_spec(structure: LoadedStructure, spec: str) -> list[ResidueKey]:
    """Parse a DIMPLOT domain specification into ordered polymer residues.

    Supports single chains (``A`` or ``*A``), multi-chain domains (``A,B`` or ``A & B``),
    single negative residues (``-5:A``), insertion codes (``1-100A:H``), and multi-range
    domains (``1-136:A,338-371:A`` or ``1-136 A & 338-371 A``).
    """
    tokens = [t.strip() for chunk in spec.replace("&", ",").split(",") for t in [chunk] if t.strip()]
    if not tokens:
        raise ValueError(f"Empty domain specification: {spec!r}")

    selected: list[ResidueKey] = []
    seen: set[ResidueKey] = set()

    for tok in tokens:
        tok_clean = tok.lstrip("*").strip()
        if ":" in tok_clean:
            range_part, chain_part = tok_clean.rsplit(":", 1)
            chain_part = chain_part.strip()
            range_part = range_part.strip()
        elif " " in tok_clean:
            range_part, chain_part = tok_clean.rsplit(" ", 1)
            chain_part = chain_part.strip()
            range_part = range_part.strip()
        else:
            for rk in structure.chain_residues(tok_clean, polymer_only=True):
                if rk not in seen:
                    seen.add(rk)
                    selected.append(rk)
            continue

        # Split range only on a dash AFTER index 0 so single negative numbers like '-5' work
        dash_pos = range_part.find("-", 1)
        if dash_pos > 0:
            lo_num, lo_ic = _parse_resnum_with_icode(range_part[:dash_pos])
            hi_num, hi_ic = _parse_resnum_with_icode(range_part[dash_pos + 1 :])
        else:
            lo_num, lo_ic = _parse_resnum_with_icode(range_part)
            hi_num, hi_ic = lo_num, lo_ic

        lo_key = (lo_num, lo_ic)
        hi_key = (hi_num, hi_ic)
        for rk in structure.chain_residues(chain_part, polymer_only=True):
            rk_ord = (rk.res_id, rk.ins_code)
            if lo_key <= rk_ord <= hi_key and rk not in seen:
                seen.add(rk)
                selected.append(rk)

    if not selected:
        raise ValueError(f"Domain spec {spec!r} matched zero polymer residues in {structure.name}")
    return selected


def build_rdkit_mol_for_residues(
    structure: LoadedStructure,
    residues: list[ResidueKey],
    *,
    smiles: str | None = None,
    heavy_idx_override: np.ndarray | None = None,
) -> tuple[Chem.Mol | None, dict[int, int]]:
    """Construct an RDKit Mol for a set of residues (or truncated heavy-atom subset)."""
    heavy_idx = heavy_idx_override if heavy_idx_override is not None else structure.heavy_indices(residues)
    if len(heavy_idx) == 0:
        return None, {}

    # Reuse external SDF RDKit mol if exact heavy-atom match (stripping isotopes like [2H] too)
    if heavy_idx_override is None and len(residues) == 1 and residues[0] in structure.rdkit_mols:
        mol = Chem.RemoveAllHs(structure.rdkit_mols[residues[0]], sanitize=False)
        if mol.GetNumAtoms() == len(heavy_idx):
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                pass
            return mol, {i: int(heavy_idx[i]) for i in range(len(heavy_idx))}

    rw = Chem.RWMol()
    struct_to_rd: dict[int, int] = {}
    rd_to_struct: dict[int, int] = {}
    for s_idx in heavy_idx:
        el = str(structure.atoms.element[s_idx]).strip().capitalize()
        try:
            atom = Chem.Atom(el)
        except Exception:
            atom = Chem.Atom(6)
        if "charge" in structure.atoms.get_annotation_categories():
            chg = int(structure.atoms.charge[s_idx])
            if -4 <= chg <= 4:
                atom.SetFormalCharge(chg)
        r_idx = rw.AddAtom(atom)
        struct_to_rd[int(s_idx)] = r_idx
        rd_to_struct[r_idx] = int(s_idx)

    added_pairs: set[tuple[int, int]] = set()
    for b in structure.bond_records:
        if b.kind == "metal":
            continue
        ri = struct_to_rd.get(b.atom_i)
        rj = struct_to_rd.get(b.atom_j)
        if ri is None or rj is None or ri == rj:
            continue
        lo, hi = (ri, rj) if ri < rj else (rj, ri)
        if (lo, hi) in added_pairs:
            continue
        added_pairs.add((lo, hi))
        if b.order == 2:
            bt = Chem.BondType.DOUBLE
        elif b.order == 3:
            bt = Chem.BondType.TRIPLE
        else:
            bt = Chem.BondType.SINGLE
        rw.AddBond(lo, hi, bt)

    mol = rw.GetMol()
    conf = Chem.Conformer(len(heavy_idx))
    for r_idx, s_idx in rd_to_struct.items():
        x, y, z = structure.atoms.coord[s_idx]
        conf.SetAtomPosition(r_idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)

    if smiles:
        tmpl = Chem.MolFromSmiles(smiles)
        if tmpl is not None:
            try:
                from rdkit.Chem import AllChem

                with BlockLogs():
                    mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
            except Exception as exc:
                logger.debug("AssignBondOrdersFromTemplate failed for %s: %s", smiles, exc)

    with BlockLogs():
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            try:
                Chem.SanitizeMol(
                    mol,
                    sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                    ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
                )
                Chem.GetSymmSSSR(mol)
            except Exception:
                try:
                    mol.UpdatePropertyCache(strict=False)
                    Chem.GetSymmSSSR(mol)
                except Exception:
                    pass

    return mol, rd_to_struct
