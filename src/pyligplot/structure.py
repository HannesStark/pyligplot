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
from scipy.spatial import cKDTree

from pyligplot.models import BondRecord, LigandCandidate, ResidueKey

logger = logging.getLogger(__name__)

# Standard amino acids + common protonation/PTM aliases treated as polymer protein residues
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
    "ACE": "ALA",
}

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
    }
)

WATER_NAMES: frozenset[str] = frozenset({"HOH", "DOD", "WAT", "H2O", "SOL", "TIP", "TIP3"})

# Biological / catalytic metals vs monovalent/halide/crystallization salts (from Boltz clustering audits)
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
        # Monovalent, halide, noble-gas salts (explicitly dropped as focal anchors in Boltz clustering)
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
        # Crystallization buffers, cryoprotectants, detergents, solvents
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
        "FAD",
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

# Standard reference max exposed SASA per element (A^2) for single-atom RSA normalization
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
    explicit_links: list[ExplicitLink] = field(default_factory=list)
    bond_records: list[BondRecord] = field(default_factory=list)
    rdkit_mols: dict[ResidueKey, Chem.Mol] = field(default_factory=dict)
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
        rn = rk.res_name.upper()
        if rn in CATALYTIC_METALS or rn in METAL_ELEMENTS:
            return True
        idx = self.residue_to_indices.get(rk)
        if idx is None or len(idx) != 1:
            return False
        el = str(self.atoms.element[idx[0]]).strip().upper()
        return el in METAL_ELEMENTS

    def is_protein_residue(self, rk: ResidueKey) -> bool:
        rn = rk.res_name.upper()
        idx = self.residue_to_indices.get(rk)
        if idx is None or len(idx) == 0:
            return False
        # Require non-hetero OR known modified AA with peptide backbone atoms (N, CA, C)
        is_het = bool(np.all(self.atoms.hetero[idx]))
        if not is_het and (rn in STANDARD_AA or rn in MODIFIED_AA_PARENT):
            return True
        if rn in MODIFIED_AA_PARENT:
            names = {str(x).strip() for x in self.atoms.atom_name[idx]}
            return {"N", "CA", "C"}.issubset(names)
        if not is_het:
            names = {str(x).strip() for x in self.atoms.atom_name[idx]}
            if {"N", "CA", "C"}.issubset(names):
                return True
        return False

    def is_nucleic_residue(self, rk: ResidueKey) -> bool:
        rn = rk.res_name.upper()
        idx = self.residue_to_indices.get(rk)
        if idx is None or len(idx) == 0:
            return False
        is_het = bool(np.all(self.atoms.hetero[idx]))
        if not is_het and rn in STANDARD_NA:
            return True
        names = {str(x).strip() for x in self.atoms.atom_name[idx]}
        if not is_het and ({"P", "C4'", "C1'"}.issubset(names) or {"O5'", "C4'", "C3'"}.issubset(names)):
            return True
        return False

    def is_polymer_residue(self, rk: ResidueKey) -> bool:
        return self.is_protein_residue(rk) or self.is_nucleic_residue(rk)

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


def _resolve_consistent_altlocs(
    atoms: struc.AtomArray,
    preferred_altloc: str | None = None,
) -> tuple[struc.AtomArray, list[str]]:
    """Select one consistent alternate conformer per (chain, res_id, ins_code).

    Fixes a classic LigPlot+ and per-atom-occupancy bug where conformers A and B can mix
    within the same residue or where point-mutation dual-occupancy residues keep both
    chemical identities.
    """
    notes: list[str] = []
    if "altloc_id" not in atoms.get_annotation_categories():
        return atoms, notes

    altlocs = np.char.strip(atoms.altloc_id.astype(str))
    blank_vals = {"", ".", "?"}
    has_any_alt = any(a not in blank_vals for a in set(altlocs.tolist()))
    if not has_any_alt:
        return atoms, notes

    occs = (
        atoms.occupancy.astype(float)
        if "occupancy" in atoms.get_annotation_categories()
        else np.ones(len(atoms), dtype=float)
    )
    chains = atoms.chain_id.astype(str)
    res_ids = atoms.res_id.astype(int)
    ins_codes = np.char.strip(atoms.ins_code.astype(str))
    atom_names = np.char.strip(atoms.atom_name.astype(str))

    # Group atom indices by spatial residue slot (chain, res_id, ins_code)
    slot_to_indices: dict[tuple[str, int, str], list[int]] = {}
    for idx in range(len(atoms)):
        slot = (str(chains[idx]), int(res_ids[idx]), str(ins_codes[idx]))
        slot_to_indices.setdefault(slot, []).append(idx)

    keep_indices: list[int] = []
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
            # Score each conformer by (mean occupancy, atom count, alphabetical preference)
            best_score: tuple[float, int, int, str] | None = None
            chosen = sorted(slot_alts)[0]
            for alt in sorted(slot_alts):
                alt_idxs = [i for i in idxs if str(altlocs[i]) == alt]
                mean_occ = float(np.mean([occs[i] for i in alt_idxs]))
                score = (round(mean_occ, 4), len(alt_idxs), 1 if alt == "A" else 0, "")
                if best_score is None or score > best_score:
                    best_score = score
                    chosen = alt

        seen_names: set[str] = set()
        # Keep chosen-altloc atoms first, then blank-altloc backbone atoms without duplicating names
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

    keep_indices.sort()
    if n_mixed_slots:
        notes.append(f"Resolved alternate conformers consistently across {n_mixed_slots} residue slot(s).")
    return atoms[np.asarray(keep_indices, dtype=np.int64)], notes


def _parse_cif_struct_conn(
    cif_block: pdbx_io.CIFBlock,
    atom_lookup: dict[tuple[str, int, str, str], int],
    *,
    use_author_fields: bool = True,
) -> list[ExplicitLink]:
    """Parse non-symmetry-mate covalent, disulfide, and metal links from mmCIF _struct_conn."""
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
    i1 = _col("pdbx_ptnr1_PDB_ins_code")
    i2 = _col("pdbx_ptnr2_PDB_ins_code")
    s1 = _col("ptnr1_symmetry")
    s2 = _col("ptnr2_symmetry")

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
        k1 = (str(c1[idx]).strip(), res1, ic1, str(a1[idx]).strip())
        k2 = (str(c2[idx]).strip(), res2, ic2, str(a2[idx]).strip())
        idx1 = atom_lookup.get(k1)
        idx2 = atom_lookup.get(k2)
        if idx1 is None or idx2 is None or idx1 == idx2:
            continue
        lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
        sig = (ct, lo, hi)
        if sig not in seen:
            seen.add(sig)
            links.append(ExplicitLink(conn_type=ct, atom_i=lo, atom_j=hi))  # type: ignore[arg-type]
    return links


def _parse_pdb_links(
    pdb_text: str,
    atom_lookup: dict[tuple[str, int, str, str], int],
) -> list[ExplicitLink]:
    """Parse PDB LINK and SSBOND records (ignoring crystal-symmetry mate links)."""
    links: list[ExplicitLink] = []
    seen: set[tuple[str, int, int]] = set()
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
            idx1 = atom_lookup.get((c1, r1, ic1, "SG"))
            idx2 = atom_lookup.get((c2, r2, ic2, "SG"))
            if idx1 is not None and idx2 is not None and idx1 != idx2:
                lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
                if ("disulf", lo, hi) not in seen:
                    seen.add(("disulf", lo, hi))
                    links.append(ExplicitLink("disulf", lo, hi))
        elif rec == "LINK" and len(line) >= 57:
            sym1 = line[59:65].strip() if len(line) >= 65 else ""
            sym2 = line[66:72].strip() if len(line) >= 72 else ""
            if sym1 and sym2 and sym1 != sym2:
                continue
            try:
                a1 = line[12:16].strip()
                c1 = line[21].strip()
                r1 = int(line[22:26].strip())
                ic1 = line[26].strip()
                a2 = line[42:46].strip()
                c2 = line[51].strip()
                r2 = int(line[52:56].strip())
                ic2 = line[56].strip()
            except ValueError:
                continue
            idx1 = atom_lookup.get((c1, r1, ic1, a1))
            idx2 = atom_lookup.get((c2, r2, ic2, a2))
            if idx1 is not None and idx2 is not None and idx1 != idx2:
                lo, hi = (idx1, idx2) if idx1 < idx2 else (idx2, idx1)
                if ("covale", lo, hi) not in seen:
                    seen.add(("covale", lo, hi))
                    links.append(ExplicitLink("covale", lo, hi))
    return links


def _sanitize_elements(atoms: struc.AtomArray) -> None:
    """Normalize element symbols (e.g. D/T deuterium -> H kept recognizable, uppercase)."""
    elems = np.array([str(e).strip().upper() for e in atoms.element], dtype=atoms.element.dtype)
    # Infer missing elements from atom names when coordinate-only PDB files omit columns 77-78
    for i, el in enumerate(elems):
        if el in ("", ".", "?"):
            an = str(atoms.atom_name[i]).strip().upper().lstrip("0123456789")
            if an.startswith(("CL", "BR", "ZN", "MG", "FE", "CA", "MN", "CU", "NA", "SE")):
                elems[i] = an[:2]
            elif an:
                elems[i] = an[0]
            else:
                elems[i] = "C"
    atoms.element = elems


def _load_external_ligand_atoms(
    ligand_file: Path,
    *,
    chain_id: str = "Z",
    res_name: str = "LIG",
    res_id: int = 1,
) -> tuple[struc.AtomArray, Chem.Mol | None]:
    """Load an external SDF/MOL/MOL2/PDB ligand file into a Biotite AtomArray + RDKit Mol."""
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

    bond_list = struc.BondList(n)
    for bond in mol.GetBonds():
        bt = bond.GetBondType()
        if bond.GetIsAromatic():
            btype = struc.BondType.AROMATIC_SINGLE
        elif bt == Chem.BondType.DOUBLE:
            btype = struc.BondType.DOUBLE
        elif bt == Chem.BondType.TRIPLE:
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
            if bt in (struc.BondType.AROMATIC_SINGLE, struc.BondType.AROMATIC_DOUBLE, struc.BondType.AROMATIC_TRIPLE, struc.BondType.AROMATIC):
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

    return records


def _compute_sasa_arrays(atoms: struc.AtomArray, residue_to_indices: dict[ResidueKey, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Compute NACCESS-style Shrake-Rupley SASA and relative solvent accessibility (0..1).

    Uses Biotite's ProtOr/Single radii with ignore_ions=False so metals and heteroatoms
    never produce NaN values.
    """
    n = len(atoms)
    sasa_bound = np.zeros(n, dtype=float)
    sasa_rsa = np.zeros(n, dtype=float)

    elems = np.char.upper(atoms.element.astype(str))
    is_water = np.isin(np.char.upper(atoms.res_name.astype(str)), list(WATER_NAMES))
    is_heavy = ~np.isin(elems, list(_HYDROGEN_ELEMENTS))
    active_mask = (~is_water) & is_heavy
    active_idx = np.flatnonzero(active_mask)
    if len(active_idx) == 0:
        return sasa_bound, sasa_rsa

    sub = atoms[active_idx]
    raw_sasa = struc.sasa(sub, probe_radius=1.4, point_number=200, vdw_radii="Single", ignore_ions=False)
    raw_sasa = np.nan_to_num(raw_sasa, nan=0.0, posinf=0.0, neginf=0.0)
    sasa_bound[active_idx] = raw_sasa

    # Normalize each atom's SASA by element reference max exposed SASA (clamped 0..1)
    for idx in active_idx:
        el = str(elems[idx])
        denom = _ELEMENT_MAX_SASA.get(el, 50.0)
        sasa_rsa[idx] = float(np.clip(sasa_bound[idx] / denom, 0.0, 1.0))

    return sasa_bound, sasa_rsa


def load_structure(
    path: str | Path,
    *,
    model: int = 1,
    assembly_id: str | None = None,
    altloc: str | None = None,
    ligand_file: str | Path | None = None,
    ligand_resname: str = "LIG",
    ligand_chain: str = "Z",
    use_author_fields: bool = True,
    compute_sasa: bool = False,
) -> LoadedStructure:
    """Load a PDB, mmCIF, or BinaryCIF structure cleanly with Biotite.

    Resolves alternate conformers consistently per residue, preserves insertion codes and
    multi-character mmCIF chain IDs, builds CCD + explicit link bond graphs, and optionally
    computes NACCESS-style Shrake-Rupley SASA.
    """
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
                bf = pdbx_io.BinaryCIFFile.read(io.BytesIO(fh.read()))
        else:
            bf = pdbx_io.BinaryCIFFile.read(p)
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
        pdb_text = buf.getvalue()
        pf = pdb_io.PDBFile.read(io.StringIO(pdb_text))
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

    # Filter out non-finite coordinates before downstream distance queries
    finite_mask = np.all(np.isfinite(atoms.coord), axis=1)
    if not np.all(finite_mask):
        dropped = int((~finite_mask).sum())
        load_warnings.append(f"Dropped {dropped} atom(s) with non-finite coordinates.")
        atoms = atoms[finite_mask]

    atoms, alt_notes = _resolve_consistent_altlocs(atoms, preferred_altloc=altloc)
    load_warnings.extend(alt_notes)
    _sanitize_elements(atoms)

    # Check zero-occupancy atoms (warn cleanly, do not silently hide)
    if "occupancy" in atoms.get_annotation_categories():
        zero_occ = int((atoms.occupancy <= 0.0).sum())
        if zero_occ > 0:
            load_warnings.append(f"Structure contains {zero_occ} zero-occupancy atom(s).")

    # Merge optional external docked ligand file
    rdkit_mols: dict[ResidueKey, Chem.Mol] = {}
    if ligand_file is not None:
        ext_path = Path(ligand_file)
        existing_chains = {str(c).strip() for c in atoms.chain_id}
        chosen_chain = ligand_chain
        if chosen_chain in existing_chains:
            for cand in ("Z", "L", "X", "Y", "LIG"):
                if cand not in existing_chains:
                    chosen_chain = cand
                    break
        lig_atoms, lig_mol = _load_external_ligand_atoms(
            ext_path, chain_id=chosen_chain, res_name=ligand_resname, res_id=1
        )
        # Ensure matching annotation categories before concatenation
        common_cats = set(atoms.get_annotation_categories()) & set(lig_atoms.get_annotation_categories())
        for cat in list(atoms.get_annotation_categories()):
            if cat not in common_cats:
                atoms.del_annotation(cat)
        for cat in list(lig_atoms.get_annotation_categories()):
            if cat not in common_cats:
                lig_atoms.del_annotation(cat)
        atoms = atoms + lig_atoms
        if lig_mol is not None:
            rk_ext = ResidueKey(chosen_chain, 1, "", ligand_resname)
            rdkit_mols[rk_ext] = lig_mol

    # Ensure Biotite bond list includes CCD residue bonds + inter-residue polymer bonds,
    # pruning any unphysical inter-residue bonds (> 2.25 A, e.g. across missing loops or
    # between a polymer C-terminus and a sequentially numbered hetero-peptide on the same chain).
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
        valid_mask = same_res | (dists <= 2.25)
        filtered = struc.BondList(len(atoms), raw_ccd[valid_mask])
    else:
        filtered = ccd_bonds

    if atoms.bonds is None:
        atoms.bonds = filtered
    else:
        atoms.bonds = atoms.bonds.merge(filtered)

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
    if cif_block is not None and assembly_id is None:
        explicit_links = _parse_cif_struct_conn(cif_block, atom_lookup, use_author_fields=use_author_fields)
    elif pdb_text is not None:
        explicit_links = _parse_pdb_links(pdb_text, atom_lookup)

    # Add covalent/disulfide links back into atoms.bonds so downstream layout & hydride see them
    for link in explicit_links:
        if link.conn_type in ("covale", "disulf"):
            atoms.bonds.add_bond(link.atom_i, link.atom_j, struc.BondType.SINGLE)

    bond_records = _build_bond_records(atoms, explicit_links)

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
        polymer_chains=set(),
        protein_chains=set(),
        nucleic_chains=set(),
        explicit_links=explicit_links,
        bond_records=bond_records,
        rdkit_mols=rdkit_mols,
        warnings=load_warnings,
        source_path=p,
    )

    for rk in residue_keys:
        if loaded.is_protein_residue(rk):
            loaded.protein_chains.add(rk.chain_id)
            loaded.polymer_chains.add(rk.chain_id)
        elif loaded.is_nucleic_residue(rk):
            loaded.nucleic_chains.add(rk.chain_id)
            loaded.polymer_chains.add(rk.chain_id)

    if compute_sasa:
        loaded.sasa_bound, loaded.sasa_rsa = _compute_sasa_arrays(atoms, residue_to_indices)

    return loaded


def discover_ligands(
    structure: LoadedStructure,
    *,
    include_buffers: bool = False,
    include_metals: bool = True,
) -> list[LigandCandidate]:
    """Discover and classify all candidate ligands, cofactors, glycans, and catalytic metals.

    Automatically groups covalently connected multi-residue non-polymer units (such as
    branched N-glycans or hetero dipeptides like Val-Trp in 3TMN) into single ligand
    candidates while flagging covalent attachment to polymer chains.
    """
    non_poly: list[ResidueKey] = [
        rk for rk in structure.residue_keys if not structure.is_polymer_residue(rk) and not structure.is_water(rk)
    ]
    if not non_poly:
        return []

    non_poly_set = set(non_poly)
    adj: dict[ResidueKey, set[ResidueKey]] = {rk: set() for rk in non_poly}
    covalent_to_poly: set[ResidueKey] = set()

    # Build inter-residue covalent graph among non-polymer residues (excluding metal coordination)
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

    # Geometric backup for covalently linked non-polymer monomers (e.g. Val-Trp hetero dipeptide or glycans)
    non_metal_non_poly = [rk for rk in non_poly if not structure.is_metal(rk)]
    if len(non_metal_non_poly) > 1:
        heavy_idx = structure.heavy_indices(non_metal_non_poly)
        if len(heavy_idx) > 1:
            tree = cKDTree(structure.atoms.coord[heavy_idx])
            for pi, pj in tree.query_pairs(r=1.85):
                ai, aj = int(heavy_idx[pi]), int(heavy_idx[pj])
                ra, rb = structure.atom_to_residue[ai], structure.atom_to_residue[aj]
                if ra != rb:
                    adj[ra].add(rb)
                    adj[rb].add(ra)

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

        # BFS connected component of covalently joined non-polymer residues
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

    # Rank biologically interesting ligands first: organic (>=5 heavy), peptide, cofactor, glycan, tiny organic, metal, buffer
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
            # Split optional insertion code from r_spec (e.g. '100A' or '-5')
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

    if ligand is not None:
        lig_up = ligand.strip().upper()
        matches = [
            rk
            for rk in structure.residue_keys
            if rk.res_name.upper() == lig_up
            and (chain is None or rk.chain_id == chain)
            and (res_id is None or rk.res_id == res_id)
        ]
        if not matches:
            raise ValueError(f"Ligand {ligand!r} (chain={chain}, res_id={res_id}) not found in {structure.name}")
        seed = matches[0]
        if not expand_covalent or structure.is_polymer_residue(seed) or structure.is_metal(seed):
            return [seed]
        # Expand to the full covalently linked non-polymer component containing seed
        for cand in discover_ligands(structure, include_buffers=True, include_metals=True):
            if seed in cand.residues:
                return list(cand.residues)
        return [seed]

    # Auto-select the highest-priority biological ligand
    cands = discover_ligands(structure, include_buffers=False, include_metals=True)
    if chain is not None:
        chain_cands = [c for c in cands if any(r.chain_id == chain for r in c.residues)]
        if chain_cands:
            cands = chain_cands
    if not cands:
        # Fall back to buffers only if nothing else exists
        cands = discover_ligands(structure, include_buffers=True, include_metals=True)
    if not cands:
        raise ValueError(f"No ligand candidates found in {structure.name}")
    return list(cands[0].residues)


def parse_domain_spec(structure: LoadedStructure, spec: str) -> list[ResidueKey]:
    """Parse a DIMPLOT domain specification into ordered polymer/ligand residues.

    Supports:
    - Single chain: ``A`` or ``*A``
    - Multiple chains: ``A,B`` or ``A & B`` (e.g. unified dsDNA/dsRNA duplex or Fab H+L)
    - Residue ranges: ``1-136:A,338-371:A`` or LigPlot+ syntax ``1-136 A & 338-371 A``
    """
    tokens = [t.strip() for chunk in spec.replace("&", ",").split(",") for t in [chunk] if t.strip()]
    if not tokens:
        raise ValueError(f"Empty domain specification: {spec!r}")

    selected: list[ResidueKey] = []
    seen: set[ResidueKey] = set()

    for tok in tokens:
        tok_clean = tok.lstrip("*").strip()
        # Check for range syntax 'start-end:chain' or 'start-end chain'
        if ":" in tok_clean:
            range_part, chain_part = tok_clean.rsplit(":", 1)
            chain_part = chain_part.strip()
            range_part = range_part.strip()
        elif " " in tok_clean:
            range_part, chain_part = tok_clean.rsplit(" ", 1)
            chain_part = chain_part.strip()
            range_part = range_part.strip()
        else:
            # Whole chain ID
            for rk in structure.chain_residues(tok_clean, polymer_only=True):
                if rk not in seen:
                    seen.add(rk)
                    selected.append(rk)
            continue

        if "-" in range_part:
            # Handle negative start residue numbers cleanly (e.g. '-10-50')
            dash_pos = range_part.find("-", 1)
            if dash_pos < 0:
                raise ValueError(f"Invalid residue range {tok!r}")
            lo = int(range_part[:dash_pos])
            hi = int(range_part[dash_pos + 1 :])
        else:
            lo = hi = int(range_part)

        for rk in structure.chain_residues(chain_part, polymer_only=True):
            if lo <= rk.res_id <= hi and rk not in seen:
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
) -> tuple[Chem.Mol | None, dict[int, int]]:
    """Construct an RDKit Mol for a set of residues and return (mol, rdkit_idx -> struct_atom_idx).

    Prefers pre-loaded SDF mols or SMILES template matching for exact bond orders, then falls
    back cleanly to Biotite CCD bonds + RDKit sanitization with metal-dative protection.
    """
    heavy_idx = structure.heavy_indices(residues)
    if len(heavy_idx) == 0:
        return None, {}

    # Reuse external SDF RDKit mol if exact match on single residue
    if len(residues) == 1 and residues[0] in structure.rdkit_mols:
        mol = Chem.RemoveHs(structure.rdkit_mols[residues[0]], sanitize=False)
        if mol.GetNumAtoms() == len(heavy_idx):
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

    # Add intra-selection covalent/aromatic bonds (skip metal coordination bonds to keep valence valid)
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

    # Geometric fallback for ligands missing CCD bond records
    if not added_pairs and len(heavy_idx) > 1:
        coords = structure.atoms.coord[heavy_idx]
        tree = cKDTree(coords)
        for pi, pj in tree.query_pairs(r=1.92):
            el_i = str(structure.atoms.element[heavy_idx[pi]]).upper()
            el_j = str(structure.atoms.element[heavy_idx[pj]]).upper()
            if el_i in METAL_ELEMENTS or el_j in METAL_ELEMENTS:
                continue
            cutoff = 1.92 if ("S" in (el_i, el_j) or "P" in (el_i, el_j) or "CL" in (el_i, el_j)) else 1.72
            if float(np.linalg.norm(coords[pi] - coords[pj])) <= cutoff:
                rw.AddBond(int(pi), int(pj), Chem.BondType.SINGLE)

    mol = rw.GetMol()
    conf = Chem.Conformer(len(heavy_idx))
    for r_idx, s_idx in rd_to_struct.items():
        x, y, z = structure.atoms.coord[s_idx]
        conf.SetAtomPosition(r_idx, (float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)

    # Apply explicit SMILES template bond orders if provided
    if smiles:
        tmpl = Chem.MolFromSmiles(smiles)
        if tmpl is not None:
            try:
                from rdkit.Chem import AllChem

                mol = AllChem.AssignBondOrdersFromTemplate(tmpl, mol)
            except Exception as exc:
                logger.debug("AssignBondOrdersFromTemplate failed for %s: %s", smiles, exc)

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # Partial sanitization keeping ring info & chemistry without failing on exotic valences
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
