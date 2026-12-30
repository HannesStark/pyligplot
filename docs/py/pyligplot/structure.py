"""Structure loading, altloc hygiene, bond perception, ligand discovery, and SASA."""

from __future__ import annotations

import contextlib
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

    def heavy_indices(
        self, residues: set[ResidueKey] | list[ResidueKey] | tuple[ResidueKey, ...]
    ) -> np.ndarray:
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


_CCD_ELEM_CACHE: dict[str, dict[str, str]] = {}

_COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "D": 0.31,
    "T": 0.31,
    "B": 0.84,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "SI": 1.11,
    "P": 1.07,
    "S": 1.05,
    "CL": 1.02,
    "AS": 1.19,
    "SE": 1.20,
    "BR": 1.20,
    "I": 1.39,
}


def _ccd_atom_element(res_name: str, atom_name: str) -> str | None:
    """Look up the authoritative element for (res_name, atom_name) from Biotite's CCD."""
    rn = res_name.strip().upper()
    an = atom_name.strip().upper()
    if not rn or not an:
        return None
    tbl = _CCD_ELEM_CACHE.get(rn)
    if tbl is None:
        tbl = {}
        try:
            ccd = info.residue(rn)
            for a_n, el in zip(ccd.atom_name, ccd.element, strict=True):
                tbl[str(a_n).strip().upper()] = str(el).strip().upper()
        except Exception:
            pass
        _CCD_ELEM_CACHE[rn] = tbl
    return tbl.get(an)


def _infer_element_from_atom_name(
    atom_name: str,
    res_name: str,
    is_hetero: bool,
    *,
    raw_pdb_name: str | None = None,
) -> str:
    """Safely infer element symbol using CCD lookup, PDB column alignment, and safe heuristics."""
    an = atom_name.strip().upper()
    rn = res_name.strip().upper()
    if not an:
        return "C"

    # 1. Exact CCD lookup prevents turning Heme 'NA' -> Sodium or Glutathione 'CO' -> Cobalt
    ccd_el = _ccd_atom_element(rn, an)
    if ccd_el:
        return ccd_el

    # 2. Monoatomic / matching HETATM metal or halide residue name (e.g. CA, ZN, MG, NA, CL, BR, FE)
    if is_hetero and rn in (METAL_ELEMENTS | {"CL", "BR", "SE"}) and an.startswith(rn):
        return rn

    # 3. Respect standard PDB 4-char column alignment when available:
    #    Cols 13-14 (raw[:2]): 2-letter elements are left-justified ('FE  ', 'NA  ', 'CL  '),
    #    while 1-letter elements start at col 14 with a leading space (' CA ', ' NA ', ' CO ').
    if raw_pdb_name is not None and len(raw_pdb_name) >= 2:
        c13, c14 = raw_pdb_name[0], raw_pdb_name[1]
        if c13 == " " and c14.isalpha():
            c14u = c14.upper()
            if c14u in ("C", "N", "O", "S", "P", "F", "H", "D", "B", "I", "K", "V", "W"):
                return c14u
        elif c13.isalpha() and c14.isalpha():
            pair = (c13 + c14).upper()
            if is_hetero and pair in (METAL_ELEMENTS | {"CL", "BR", "SE", "SI"}):
                return pair

    an_nodigit = an.lstrip("0123456789")
    if is_hetero and an in ("CL", "BR", "ZN", "MG", "FE", "MN", "CU", "NI", "SE", "SI"):
        return an
    if (
        is_hetero
        and len(an_nodigit) >= 2
        and an_nodigit[:2] in ("CL", "BR", "SE", "FE", "ZN", "MG", "MN", "CU")
    ):
        return an_nodigit[:2]
    if an_nodigit:
        c0 = an_nodigit[0]
        if c0 in ("C", "N", "O", "S", "P", "F", "H", "D", "B", "I", "K", "V", "W"):
            return c0
    return "C"


def _ensure_pdb_elements(pdb_text: str) -> str:
    """Fill missing PDB element columns (77-78) and optional occ/B columns before Biotite 2.0 parsing."""
    out_lines: list[str] = []
    changed = False
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            need_occ = len(line) < 60 or not line[54:60].strip()
            need_bf = len(line) < 66 or not line[60:66].strip()
            el_col = line[76:78].strip()
            if need_occ or need_bf or not el_col:
                changed = True
                is_het = line.startswith("HETATM")
                raw_an = line[12:16] if len(line) >= 16 else " C  "
                rn = line[17:20] if len(line) >= 20 else ""
                base = line.ljust(78)
                occ_s = "  1.00" if need_occ else base[54:60]
                bf_s = "  0.00" if need_bf else base[60:66]
                el_s = (
                    f"{_infer_element_from_atom_name(raw_an, rn, is_het, raw_pdb_name=raw_an):>2s}"
                    if not el_col
                    else base[76:78]
                )
                tail = line[78:] if len(line) > 78 else ""
                line = f"{base[:54]}{occ_s}{bf_s}{base[66:76]}{el_s}{tail}"
        out_lines.append(line)
    return "\n".join(out_lines) + "\n" if changed else pdb_text


def _disambiguate_assembly_copies(
    atoms: struc.AtomArray,
) -> tuple[struc.AtomArray, dict[str, list[str]]]:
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
        sig = (
            ch,
            int(res_ids[i]),
            str(ins_codes[i]),
            bool(heteros[i]),
            str(atom_names[i]),
            str(altlocs[i]),
        )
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

    # First detect which (chain, res_id, ins_code) sites carry ANY non-blank altloc_id so mixed
    # ATOM/HETATM microheterogeneity (e.g. ATOM SER A + HETATM SEP B, or MET A + MSE B) is resolved together,
    # while non-altloc HETATM ligands sharing a res_id with a polymer residue remain separate.
    pos_has_alt: set[tuple[str, int, str]] = set()
    for idx in range(len(atoms)):
        if str(altlocs[idx]) not in blank_vals:
            pos_has_alt.add((str(chains[idx]), int(res_ids[idx]), str(ins_codes[idx])))

    slot_to_indices: dict[tuple[str, int, str, bool], list[int]] = {}
    for idx in range(len(atoms)):
        pos_key = (str(chains[idx]), int(res_ids[idx]), str(ins_codes[idx]))
        slot = (*pos_key, False if pos_key in pos_has_alt else bool(heteros[idx]))
        slot_to_indices.setdefault(slot, []).append(idx)

    keep_indices: list[int] = []
    rename_overrides: dict[int, str] = {}
    hetero_overrides: dict[int, bool] = {}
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

        chosen_idxs = [i for i in idxs if str(altlocs[i]) == chosen]
        chosen_rn = str(res_names[chosen_idxs[0]]) if chosen_idxs else str(res_names[idxs[0]])
        chosen_het = bool(heteros[chosen_idxs[0]]) if chosen_idxs else bool(heteros[idxs[0]])

        seen_names: set[str] = set()
        for i in chosen_idxs:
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
                    if bool(heteros[i]) != chosen_het:
                        hetero_overrides[i] = chosen_het

    keep_indices.sort()
    out = atoms[np.asarray(keep_indices, dtype=np.int64)].copy()
    if rename_overrides or hetero_overrides:
        old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}
        if rename_overrides:
            rn_arr = out.res_name.astype(str)
            max_len = max(len(x) for x in list(rn_arr) + list(rename_overrides.values()))
            rn_arr = rn_arr.astype(f"U{max_len}")
            for old_i, new_rn in rename_overrides.items():
                rn_arr[old_to_new[old_i]] = new_rn
            out.res_name = rn_arr
        if hetero_overrides:
            het_arr = out.hetero.copy()
            for old_i, new_h in hetero_overrides.items():
                het_arr[old_to_new[old_i]] = new_h
            out.hetero = het_arr
    if n_mixed_slots:
        notes.append(
            f"Resolved alternate conformers consistently across {n_mixed_slots} residue slot(s)."
        )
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
    atom_alts = (
        np.char.strip(atoms.altloc_id.astype(str))
        if has_alt
        else np.full(len(atoms), "", dtype=object)
    )
    atom_rns = np.char.strip(atoms.res_name.astype(str))
    coords = atoms.coord

    is_assembly = orig_to_copies is not None and any(len(v) > 1 for v in orig_to_copies.values())
    links: list[ExplicitLink] = []
    seen: set[tuple[str, int, int]] = set()
    for idx in range(n):
        ct = str(conn_types[idx]).strip().lower()
        if ct not in ("covale", "disulf", "metalc"):
            continue
        sym1 = str(s1[idx]).strip()
        sym2 = str(s2[idx]).strip()
        if (
            not is_assembly
            and (sym1 not in ("", ".", "?", "1_555") or sym2 not in ("", ".", "?", "1_555"))
            and sym1 != sym2
        ):
            continue
        r1_s = str(r1[idx]).strip()
        r2_s = str(r2[idx]).strip()
        # In label-field mode (use_author_fields=False), Biotite assigns nonpolymer res_id=1 where label_seq_id is '.'/'?'
        try:
            res1 = 1 if (not use_author_fields and r1_s in ("", ".", "?")) else int(r1_s)
            res2 = 1 if (not use_author_fields and r2_s in ("", ".", "?")) else int(r2_s)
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
        # Check all copy combinations (handles reordered assembly operators, symmetry-axis metals, and inter-copy disulfides);
        # physical distance cutoff dist <= max_d filters strictly to genuine bonded copy pairs.
        for c1_copy in c1_copies:
            idx1 = atom_lookup.get((c1_copy, res1, ic1, an1))
            if idx1 is None:
                continue
            if rn1 and rn1 not in (".", "?") and str(atom_rns[idx1]).upper() != rn1:
                continue
            if al1 and str(atom_alts[idx1]) not in ("", ".", "?", al1):
                continue
            for c2_copy in c2_copies:
                idx2 = atom_lookup.get((c2_copy, res2, ic2, an2))
                if idx2 is None or idx1 == idx2:
                    continue
                if rn2 and rn2 not in (".", "?") and str(atom_rns[idx2]).upper() != rn2:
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
    """Parse PDB LINK, SSBOND, and CONECT records with metal, altloc, assembly, and distance validation."""
    has_alt = "altloc_id" in atoms.get_annotation_categories()
    atom_alts = (
        np.char.strip(atoms.altloc_id.astype(str))
        if has_alt
        else np.full(len(atoms), "", dtype=object)
    )
    atom_rns = np.char.strip(atoms.res_name.astype(str))
    elems = np.char.upper(atoms.element.astype(str))
    coords = atoms.coord
    is_assembly = orig_to_copies is not None and any(len(v) > 1 for v in orig_to_copies.values())

    # Map PDB atom serial numbers to all copy atom indices (works cleanly for both ASU and expanded assemblies!)
    serial_to_indices: dict[int, list[int]] = {}
    if "atom_id" in atoms.get_annotation_categories():
        for i, sid in enumerate(atoms.atom_id):
            serial_to_indices.setdefault(int(sid), []).append(i)

    links: list[ExplicitLink] = []
    conect_pairs: list[tuple[int, int]] = []
    seen_links: set[tuple[str, int, int]] = set()
    seen_conect: set[tuple[int, int]] = set()

    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec == "SSBOND" and len(line) >= 35:
            sym1 = line[59:65].strip() if len(line) >= 65 else ""
            sym2 = line[66:72].strip() if len(line) >= 72 else ""
            if not is_assembly and sym1 and sym2 and sym1 != sym2:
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
            for c1_copy in c1_copies:
                idx1 = atom_lookup.get((c1_copy, r1, ic1, "SG"))
                if idx1 is None:
                    continue
                for c2_copy in c2_copies:
                    idx2 = atom_lookup.get((c2_copy, r2, ic2, "SG"))
                    if (
                        idx2 is not None
                        and idx1 != idx2
                        and float(np.linalg.norm(coords[idx1] - coords[idx2])) <= 2.65
                    ):
                        lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
                        if ("disulf", lo, hi) not in seen_links:
                            seen_links.add(("disulf", lo, hi))
                            links.append(ExplicitLink("disulf", lo, hi))
        elif rec == "LINK" and len(line) >= 56:
            sym1 = line[59:65].strip() if len(line) >= 65 else ""
            sym2 = line[66:72].strip() if len(line) >= 72 else ""
            if not is_assembly and sym1 and sym2 and sym1 != sym2:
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
                ic2 = line[56].strip() if len(line) > 56 else ""
            except ValueError:
                continue
            c1_copies = (orig_to_copies or {}).get(c1, [c1])
            c2_copies = (orig_to_copies or {}).get(c2, [c2])
            for c1_copy in c1_copies:
                idx1 = atom_lookup.get((c1_copy, r1, ic1, a1))
                if idx1 is None:
                    continue
                if rn1 and str(atom_rns[idx1]).upper() != rn1:
                    continue
                if al1 and str(atom_alts[idx1]) not in ("", ".", "?", al1):
                    continue
                for c2_copy in c2_copies:
                    idx2 = atom_lookup.get((c2_copy, r2, ic2, a2))
                    if idx2 is None or idx1 == idx2:
                        continue
                    if rn2 and str(atom_rns[idx2]).upper() != rn2:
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
        elif rec == "CONECT" and serial_to_indices:
            fields = [line[6:11], line[11:16], line[16:21], line[21:26], line[26:31]]
            nums = []
            for f in fields:
                f = f.strip()
                if f:
                    with contextlib.suppress(ValueError):
                        nums.append(int(f))
            if len(nums) >= 2 and nums[0] in serial_to_indices:
                for i0 in serial_to_indices[nums[0]]:
                    for nb_s in nums[1:]:
                        for j0 in serial_to_indices.get(nb_s, ()):
                            if i0 == j0:
                                continue
                            el1, el2 = str(elems[i0]), str(elems[j0])
                            max_d = (
                                3.4 if (el1 in METAL_ELEMENTS or el2 in METAL_ELEMENTS) else 2.65
                            )
                            if float(np.linalg.norm(coords[i0] - coords[j0])) > max_d:
                                continue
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
    arr.set_annotation("altloc_id", np.full(n, "", dtype="U1"))

    # Kekulize a copy so aromatic rings keep alternating DOUBLE/SINGLE bond orders
    kek_mol = Chem.Mol(mol)
    with contextlib.suppress(Exception):
        Chem.Kekulize(kek_mol, clearAromaticFlags=False)

    bond_list = struc.BondList(n)
    for bond, kbond in zip(mol.GetBonds(), kek_mol.GetBonds(), strict=True):
        is_arom = bond.GetIsAromatic()
        kbt = kbond.GetBondType()
        if is_arom:
            btype = (
                struc.BondType.AROMATIC_DOUBLE
                if kbt == Chem.BondType.DOUBLE
                else struc.BondType.AROMATIC_SINGLE
            )
        elif kbt == Chem.BondType.DOUBLE:
            btype = struc.BondType.DOUBLE
        elif kbt == Chem.BondType.TRIPLE:
            btype = struc.BondType.TRIPLE
        else:
            btype = struc.BondType.SINGLE
        bond_list.add_bond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), btype)
    arr.bonds = bond_list
    return arr, mol


def _build_bond_records(
    atoms: struc.AtomArray, explicit_links: list[ExplicitLink]
) -> list[BondRecord]:
    """Convert Biotite BondList + explicit links into normalized BondRecord list."""
    records: list[BondRecord] = []
    seen: set[tuple[int, int]] = set()

    # Record explicit links first so explicit metal/disulfide classification takes precedence
    for link in explicit_links:
        lo, hi = (
            (link.atom_i, link.atom_j) if link.atom_i < link.atom_j else (link.atom_j, link.atom_i)
        )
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
    atom_names = np.char.strip(atoms.atom_name.astype(str))
    coords = atoms.coord
    new_edges: list[tuple[int, int]] = []

    def _cov_cutoff(ei: str, ej: str) -> float:
        ri = _COVALENT_RADII.get(ei, 0.77)
        rj = _COVALENT_RADII.get(ej, 0.77)
        return ri + rj + 0.35

    # 1. Intra-residue fallback for unbonded or partially-connected HETATM/non-CCD residues (excluding external SDF)
    for rk in residue_keys:
        if rk == external_key or rk.res_name.upper() in WATER_NAMES:
            continue
        idxs = residue_to_indices[rk]
        heavy = [int(i) for i in idxs if str(elems[i]) not in _HYDROGEN_ELEMENTS]
        if len(heavy) <= 1:
            continue
        if not bool(np.all(atoms.hetero[idxs])) and rk.res_name.upper() in (
            STANDARD_AA | STANDARD_NA
        ):
            continue
        heavy_set = set(heavy)
        # Find connected components among heavy atoms inside this residue
        local_adj: dict[int, list[int]] = {i: [] for i in heavy}
        for lo, hi in existing:
            if lo in heavy_set and hi in heavy_set:
                local_adj[lo].append(hi)
                local_adj[hi].append(lo)
        comp_id: dict[int, int] = {}
        cid = 0
        for h in heavy:
            if h in comp_id:
                continue
            q = [h]
            comp_id[h] = cid
            while q:
                u = q.pop()
                for v in local_adj[u]:
                    if v not in comp_id:
                        comp_id[v] = cid
                        q.append(v)
            cid += 1
        if cid <= 1:
            continue  # Already a single connected heavy-atom component

        h_arr = np.asarray(heavy, dtype=np.int64)
        tree = cKDTree(coords[h_arr])
        for pi, pj in tree.query_pairs(r=2.55):
            ai, aj = int(h_arr[pi]), int(h_arr[pj])
            # Connect unbonded atoms or disconnected intra-residue fragments within covalent cutoff
            if ai in bonded_atoms and aj in bonded_atoms and comp_id[ai] == comp_id[aj]:
                continue
            ei, ej = str(elems[ai]), str(elems[aj])
            if ei in METAL_ELEMENTS or ej in METAL_ELEMENTS:
                continue
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= _cov_cutoff(ei, ej):
                lo, hi = (ai, aj) if ai < aj else (aj, ai)
                if (lo, hi) not in existing:
                    existing.add((lo, hi))
                    new_edges.append((lo, hi))

    # 2. Inter-residue covalent links between non-polymer non-water non-metal residues (glycans/hetero-peptides)
    het_heavy: list[int] = []
    cap_candidates: list[ResidueKey] = []
    for rk in residue_keys:
        if rk == external_key or rk.res_name.upper() in WATER_NAMES:
            continue
        idxs = residue_to_indices[rk]
        if rk.res_name.upper() in POLYMER_CAP_NAMES:
            cap_candidates.append(rk)
        if not bool(np.all(atoms.hetero[idxs])):
            continue
        for i in idxs:
            el = str(elems[int(i)])
            if el not in _HYDROGEN_ELEMENTS and el not in METAL_ELEMENTS:
                het_heavy.append(int(i))

    if len(het_heavy) > 1:
        h_arr = np.asarray(het_heavy, dtype=np.int64)
        tree = cKDTree(coords[h_arr])
        for pi, pj in tree.query_pairs(r=2.25):
            ai, aj = int(h_arr[pi]), int(h_arr[pj])
            ra, rb = atom_to_residue[ai], atom_to_residue[aj]
            if ra == rb:
                continue
            lo, hi = (ai, aj) if ai < aj else (aj, ai)
            if (lo, hi) in existing or (lo, hi) in explicit_metal_pairs:
                continue
            if any(str(elems[k]) in METAL_ELEMENTS for k in residue_to_indices[ra]) or any(
                str(elems[k]) in METAL_ELEMENTS for k in residue_to_indices[rb]
            ):
                continue
            ei, ej = str(elems[ai]), str(elems[aj])
            cutoff = 2.20 if (ei == "S" and ej == "S") else 1.80
            if float(np.linalg.norm(coords[ai] - coords[aj])) <= cutoff:
                existing.add((lo, hi))
                new_edges.append((lo, hi))

    # 3. Same-chain polymer terminal cap peptide bonds (ACE/FOR C -- polymer N, or polymer C -- NME/NH2/NMA N)
    if cap_candidates:
        poly_c_n_by_chain: dict[str, list[tuple[int, str, ResidueKey]]] = {}
        for rk in residue_keys:
            if (
                rk == external_key
                or rk.res_name.upper() in WATER_NAMES
                or rk.res_name.upper() in POLYMER_CAP_NAMES
            ):
                continue
            idxs = residue_to_indices[rk]
            if bool(np.all(atoms.hetero[idxs])) and rk.res_name.upper() not in (
                STANDARD_AA | set(MODIFIED_AA_PARENT)
            ):
                continue
            for i in idxs:
                an = str(atom_names[int(i)])
                if an in ("N", "C"):
                    poly_c_n_by_chain.setdefault(rk.chain_id, []).append((int(i), an, rk))
        for cap_rk in cap_candidates:
            cap_idxs = residue_to_indices[cap_rk]
            targets = poly_c_n_by_chain.get(cap_rk.chain_id, [])
            if not targets:
                continue
            for ci in cap_idxs:
                ci = int(ci)
                c_an = str(atom_names[ci])
                if c_an not in ("C", "N"):
                    continue
                want_an = "N" if c_an == "C" else "C"
                for pi, p_an, _prk in targets:
                    if p_an != want_an:
                        continue
                    if float(np.linalg.norm(coords[ci] - coords[pi])) <= 1.65:
                        lo, hi = (ci, pi) if ci < pi else (pi, ci)
                        if (lo, hi) not in existing:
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

    Propagates strictly along peptide (C-N) and phosphodiester (O3'-P) backbone bonds so
    side-chain-attached covalent AA/peptide inhibitors and inter-chain disulfides stay ligands.
    """
    prot_res: set[ResidueKey] = set()
    na_res: set[ResidueKey] = set()
    cap_res: set[ResidueKey] = set()

    atom_names = np.char.strip(atoms.atom_name.astype(str))
    pep_adj: dict[ResidueKey, set[ResidueKey]] = {rk: set() for rk in residue_keys}
    na_adj: dict[ResidueKey, set[ResidueKey]] = {rk: set() for rk in residue_keys}
    for b in bond_records:
        if b.kind == "metal":
            continue
        ra, rb = atom_to_residue[b.atom_i], atom_to_residue[b.atom_j]
        if ra == rb:
            continue
        an_pair = {str(atom_names[b.atom_i]), str(atom_names[b.atom_j])}
        if an_pair == {"C", "N"}:
            pep_adj[ra].add(rb)
            pep_adj[rb].add(ra)
        elif an_pair in ({"O3'", "P"}, {"O3*", "P"}):
            na_adj[ra].add(rb)
            na_adj[rb].add(ra)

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
            elif (
                rn in STANDARD_NA or {"C4'", "C1'"}.issubset(names) or {"P", "O5'"}.issubset(names)
            ):
                na_res.add(rk)

    # Pass 2: propagate along same-chain backbone bonds to absorb HETATM modified residues (PSU, MSE, SEP...) and caps
    changed = True
    while changed:
        changed = False
        for rk in residue_keys:
            if (
                rk == external_key
                or rk in prot_res
                or rk in na_res
                or rk.res_name.upper() in WATER_NAMES
            ):
                continue
            rn = rk.res_name.upper()
            pep_nbs = [nb for nb in pep_adj.get(rk, set()) if nb.chain_id == rk.chain_id]
            na_nbs = [nb for nb in na_adj.get(rk, set()) if nb.chain_id == rk.chain_id]
            idxs = residue_to_indices[rk]
            names = {str(x).strip() for x in atoms.atom_name[idxs]}
            if rn in POLYMER_CAP_NAMES and any(nb in prot_res for nb in pep_nbs):
                cap_res.add(rk)
                continue
            if any(nb in prot_res for nb in pep_nbs) and (
                rn in STANDARD_AA or rn in MODIFIED_AA_PARENT or {"N", "CA", "C"}.issubset(names)
            ):
                prot_res.add(rk)
                changed = True
            elif any(nb in na_res for nb in na_nbs) and (
                rn in STANDARD_NA
                or {"C4'", "C1'"}.issubset(names)
                or {"C3'", "O3'"}.issubset(names)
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
    raw_sasa = struc.sasa(
        sub, probe_radius=1.4, point_number=200, vdw_radii="Single", ignore_ions=False
    )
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
        if p.suffix.lower() == ".gz":
            with gzip.open(p, "rb") as fh:
                raw_bytes = fh.read()
        else:
            raw_bytes = p.read_bytes()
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
        load_warnings.append(
            f"Dropped {int((~finite_mask).sum())} atom(s) with non-finite coordinates."
        )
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
        # Validate HETATM intra-residue CCD bonds too: if a custom PDB ligand collides with an unrelated CCD entry
        # (e.g. Boltz/AF3/Vina ligand named 'LIG'), reject all CCD bonds for that mismatched HETATM residue!
        bad_het_res: set[tuple[str, int, str]] = set()
        for row_i in range(len(raw_ccd)):
            if (
                same_res[row_i]
                and bool(atoms.hetero[raw_ccd[row_i, 0]])
                and float(dists[row_i]) > 2.35
            ):
                i0 = int(raw_ccd[row_i, 0])
                bad_het_res.add(
                    (
                        str(atoms.chain_id[i0]).strip(),
                        int(atoms.res_id[i0]),
                        str(atoms.ins_code[i0]).strip(),
                    )
                )
        keep_mask = (same_res & (dists <= 2.35)) | ((~same_res) & (dists <= 2.25))
        if bad_het_res:
            for row_i in range(len(raw_ccd)):
                if keep_mask[row_i] and same_res[row_i] and bool(atoms.hetero[raw_ccd[row_i, 0]]):
                    i0 = int(raw_ccd[row_i, 0])
                    rkey = (
                        str(atoms.chain_id[i0]).strip(),
                        int(atoms.res_id[i0]),
                        str(atoms.ins_code[i0]).strip(),
                    )
                    if rkey in bad_het_res:
                        keep_mask[row_i] = False
        atoms.bonds = struc.BondList(len(atoms), raw_ccd[keep_mask])
    else:
        atoms.bonds = ccd_bonds

    # Resolve receptor LINK/SSBOND/CONECT/struct_conn BEFORE concatenating external ligand_file
    # so receptor atom serials and altloc metadata stay scoped strictly to the receptor!
    rec_atom_lookup: dict[tuple[str, int, str, str], int] = {}
    for i in range(len(atoms)):
        rec_atom_lookup.setdefault(
            (
                str(atoms.chain_id[i]).strip(),
                int(atoms.res_id[i]),
                str(atoms.ins_code[i]).strip(),
                str(atoms.atom_name[i]).strip(),
            ),
            i,
        )

    explicit_links: list[ExplicitLink] = []
    conect_pairs: list[tuple[int, int]] = []
    if cif_block is not None:
        explicit_links = _parse_cif_struct_conn(
            cif_block,
            atoms,
            rec_atom_lookup,
            use_author_fields=use_author_fields,
            orig_to_copies=orig_to_copies,
        )
    elif pdb_text is not None:
        explicit_links, conect_pairs = _parse_pdb_links_and_conect(
            pdb_text, atoms, rec_atom_lookup, orig_to_copies=orig_to_copies
        )

    # Track existing typed edges so CONECT/LINK never overwrite CCD double/aromatic bond orders with SINGLE
    existing_bond_pairs: set[tuple[int, int]] = set()
    if atoms.bonds is not None:
        for row in atoms.bonds.as_array():
            a0, b0 = int(row[0]), int(row[1])
            existing_bond_pairs.add((a0, b0) if a0 < b0 else (b0, a0))

    rec_elems = np.char.upper(atoms.element.astype(str))
    # Deduplicate explicit_links by (lo, hi) with precedence metalc > disulf > covale
    link_prio = {"metalc": 3, "disulf": 2, "covale": 1}
    best_link_by_pair: dict[tuple[int, int], ExplicitLink] = {}
    for link in explicit_links:
        lo, hi = (
            (link.atom_i, link.atom_j) if link.atom_i < link.atom_j else (link.atom_j, link.atom_i)
        )
        prev = best_link_by_pair.get((lo, hi))
        if prev is None or link_prio[link.conn_type] > link_prio[prev.conn_type]:
            best_link_by_pair[(lo, hi)] = ExplicitLink(link.conn_type, lo, hi)

    for lo, hi in conect_pairs:
        if str(rec_elems[lo]) in METAL_ELEMENTS or str(rec_elems[hi]) in METAL_ELEMENTS:
            prev = best_link_by_pair.get((lo, hi))
            if prev is None or link_prio["metalc"] > link_prio[prev.conn_type]:
                best_link_by_pair[(lo, hi)] = ExplicitLink("metalc", lo, hi)
        elif (lo, hi) not in existing_bond_pairs:
            atoms.bonds.add_bond(lo, hi, struc.BondType.SINGLE)
            existing_bond_pairs.add((lo, hi))

    explicit_links = list(best_link_by_pair.values())
    explicit_metal_pairs: set[tuple[int, int]] = set()
    for link in explicit_links:
        lo, hi = link.atom_i, link.atom_j
        if link.conn_type in ("covale", "disulf"):
            if (lo, hi) not in existing_bond_pairs:
                atoms.bonds.add_bond(lo, hi, struc.BondType.SINGLE)
                existing_bond_pairs.add((lo, hi))
        elif link.conn_type == "metalc":
            explicit_metal_pairs.add((lo, hi))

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
        common_cats = set(atoms.get_annotation_categories()) & set(
            lig_atoms.get_annotation_categories()
        )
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

    for i in range(len(atoms)):
        ch = str(atoms.chain_id[i]).strip()
        rid = int(atoms.res_id[i])
        ic = str(atoms.ins_code[i]).strip()
        rn = str(atoms.res_name[i]).strip()
        rk = ResidueKey(ch, rid, ic, rn)
        if rk not in residue_to_list:
            residue_keys.append(rk)
            residue_to_list[rk] = []
        residue_to_list[rk].append(i)
        atom_to_residue.append(rk)

    residue_to_indices = {
        rk: np.asarray(idxs, dtype=np.int64) for rk, idxs in residue_to_list.items()
    }

    # Infer missing intra-residue bonds (non-CCD ligands), inter-residue non-polymer bonds, and cap bonds
    inferred_edges = _infer_missing_nonpoly_bonds(
        atoms,
        residue_keys,
        residue_to_indices,
        atom_to_residue,
        explicit_metal_pairs,
        external_ligand_key,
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
        elif rb in non_poly_set and structure.is_polymer_residue(ra) and not structure.is_metal(rb):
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
            candidates.append(
                LigandCandidate((rk,), cat, len(structure.heavy_indices([rk])), False)
            )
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
                raise ValueError(
                    f"Invalid residue spec {spec!r}; expected CHAIN:RESID or CHAIN:RESNAME:RESID"
                )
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
            raise ValueError(
                f"Ligand {ligand!r} (chain={chain}, res_id={res_id}) not found in {structure.name}"
            )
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
    tokens = [
        t.strip() for chunk in spec.replace("&", ",").split(",") for t in [chunk] if t.strip()
    ]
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
        # When upper bound omits an insertion code (e.g. '99-100:A'), include 100, 100A, 100B
        hi_key = (hi_num, hi_ic if hi_ic else "\uffff")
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
    heavy_idx = (
        heavy_idx_override if heavy_idx_override is not None else structure.heavy_indices(residues)
    )
    if len(heavy_idx) == 0:
        return None, {}

    # Reuse external SDF RDKit mol if exact heavy-atom match (still applying --smiles template if provided!)
    if heavy_idx_override is None and len(residues) == 1 and residues[0] in structure.rdkit_mols:
        mol = Chem.RemoveAllHs(structure.rdkit_mols[residues[0]], sanitize=False)
        if mol.GetNumAtoms() == len(heavy_idx):
            if smiles:
                tmpl = Chem.MolFromSmiles(smiles)
                if tmpl is not None:
                    try:
                        from rdkit.Chem import AllChem

                        with BlockLogs():
                            mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
                    except Exception as exc:
                        logger.debug(
                            "AssignBondOrdersFromTemplate failed on external mol for %s: %s",
                            smiles,
                            exc,
                        )
            with BlockLogs(), contextlib.suppress(Exception):
                Chem.SanitizeMol(mol)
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
