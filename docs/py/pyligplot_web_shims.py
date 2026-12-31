"""Browser/Pyodide compatibility shims for biotite, hydride, and rdkit (backed by RDKit.js WASM).

Installed into ``sys.modules`` ONLY inside the Pyodide Web Worker before importing ``pyligplot``.
Desktop ``pyligplot`` continues using native ``biotite``, ``hydride``, and ``rdkit`` untouched.
"""

from __future__ import annotations

import json
import math
import re
import sys
import types
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Global runtime hooks (populated by worker.js before calling pyligplot)
# ---------------------------------------------------------------------------

_RDKIT_JS: Any = None
_CCD_CACHE: dict[str, dict[str, Any]] = {}
_CCD_FETCH_HOOK: Any = None  # Optional callable(res_name: str) -> str | None (CIF text)

_ATOMIC_NUM_TO_SYM: dict[int, str] = {
    1: "H",
    2: "He",
    3: "Li",
    4: "Be",
    5: "B",
    6: "C",
    7: "N",
    8: "O",
    9: "F",
    10: "Ne",
    11: "Na",
    12: "Mg",
    13: "Al",
    14: "Si",
    15: "P",
    16: "S",
    17: "Cl",
    18: "Ar",
    19: "K",
    20: "Ca",
    21: "Sc",
    22: "Ti",
    23: "V",
    24: "Cr",
    25: "Mn",
    26: "Fe",
    27: "Co",
    28: "Ni",
    29: "Cu",
    30: "Zn",
    31: "Ga",
    32: "Ge",
    33: "As",
    34: "Se",
    35: "Br",
    36: "Kr",
    37: "Rb",
    38: "Sr",
    39: "Y",
    40: "Zr",
    41: "Nb",
    42: "Mo",
    44: "Ru",
    45: "Rh",
    46: "Pd",
    47: "Ag",
    48: "Cd",
    49: "In",
    50: "Sn",
    51: "Sb",
    52: "Te",
    53: "I",
    55: "Cs",
    56: "Ba",
    57: "La",
    74: "W",
    75: "Re",
    76: "Os",
    77: "Ir",
    78: "Pt",
    79: "Au",
    80: "Hg",
    81: "Tl",
    82: "Pb",
    83: "Bi",
    92: "U",
}
_SYM_TO_ATOMIC_NUM: dict[str, int] = {v.upper(): k for k, v in _ATOMIC_NUM_TO_SYM.items()}
_SYM_TO_ATOMIC_NUM["D"] = 1
_SYM_TO_ATOMIC_NUM["T"] = 1

_VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "D": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "SE": 1.90,
    "B": 1.92,
    "SI": 2.10,
    "MG": 1.73,
    "CA": 2.31,
    "ZN": 1.39,
    "FE": 1.40,
    "MN": 1.39,
    "CU": 1.40,
    "NI": 1.63,
    "CO": 1.40,
    "NA": 2.27,
    "K": 2.75,
}

_AA3_TO_1: dict[str, str] = {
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
    "SEC": "U",
    "PYL": "O",
    "MSE": "M",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "KCX": "K",
    "CSO": "C",
    "HYP": "P",
    "MLY": "K",
    "ALY": "K",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "ASH": "D",
    "GLH": "E",
    "LYN": "K",
    "DA": "A",
    "DC": "C",
    "DG": "G",
    "DT": "T",
    "A": "A",
    "C": "C",
    "G": "G",
    "U": "U",
}


def _is_js_empty(obj: Any) -> bool:
    """Return True for Python None, Pyodide JsNull / JsUndefined, or falsy JS nullish proxies."""
    if obj is None:
        return True
    if type(obj).__name__ in ("JsNull", "JsUndefined"):
        return True
    try:
        return not bool(obj)
    except Exception:
        return False


def _js_get_mol(text: str, opts: str | None = None) -> Any | None:
    """Safely call RDKit.js get_mol(), normalizing JsNull/JsUndefined/invalid handles to None."""
    if _is_js_empty(_RDKIT_JS) or not text:
        return None
    try:
        jm = _RDKIT_JS.get_mol(text, opts) if opts is not None else _RDKIT_JS.get_mol(text)
    except Exception:
        return None
    if _is_js_empty(jm):
        return None
    try:
        if not jm.is_valid():
            jm.delete()
            return None
    except Exception:
        return None
    return jm


def _js_get_qmol(smarts: str) -> Any | None:
    """Safely call RDKit.js get_qmol(), normalizing JsNull/JsUndefined to None."""
    if _is_js_empty(_RDKIT_JS) or not smarts:
        return None
    try:
        qm = _RDKIT_JS.get_qmol(smarts)
    except Exception:
        return None
    if _is_js_empty(qm):
        return None
    try:
        if not qm.is_valid():
            qm.delete()
            return None
    except Exception:
        return None
    return qm


def configure_web_runtime(
    *,
    rdkit_js: Any = None,
    ccd_builtin: dict[str, dict[str, Any]] | None = None,
    ccd_fetch_hook: Any = None,
) -> None:
    """Configure JS RDKit.js module handle, built-in CCD dictionary, and optional CCD fetcher."""
    global _RDKIT_JS, _CCD_FETCH_HOOK
    if not _is_js_empty(rdkit_js):
        _RDKIT_JS = rdkit_js
    if ccd_builtin:
        for k, v in ccd_builtin.items():
            _CCD_CACHE[k.upper()] = v
    if not _is_js_empty(ccd_fetch_hook):
        _CCD_FETCH_HOOK = ccd_fetch_hook


# ---------------------------------------------------------------------------
# 1. Biotite Shim (AtomArray, BondList, mmCIF, PDB, CCD, SASA)
# ---------------------------------------------------------------------------


class BondType(IntEnum):
    ANY = 0
    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    QUADRUPLE = 4
    AROMATIC_SINGLE = 5
    AROMATIC_DOUBLE = 6
    AROMATIC_TRIPLE = 7
    COORDINATION = 8
    AROMATIC = 9


_CIF_BOND_ORDER_MAP: dict[tuple[str, bool], BondType] = {
    ("SING", False): BondType.SINGLE,
    ("DOUB", False): BondType.DOUBLE,
    ("TRIP", False): BondType.TRIPLE,
    ("QUAD", False): BondType.QUADRUPLE,
    ("AROM", False): BondType.AROMATIC_SINGLE,
    ("SING", True): BondType.AROMATIC_SINGLE,
    ("DOUB", True): BondType.AROMATIC_DOUBLE,
    ("TRIP", True): BondType.AROMATIC_TRIPLE,
    ("AROM", True): BondType.AROMATIC_SINGLE,
}


class BondList:
    """Biotite-compatible BondList storing unique undirected (i, j, bond_type) edges."""

    def __init__(
        self, atom_count: int, bonds: np.ndarray | list[tuple[int, int, int]] | None = None
    ) -> None:
        self._atom_count = int(atom_count)
        self._edges: dict[tuple[int, int], int] = {}
        if bonds is not None and len(bonds) > 0:
            arr = np.asarray(bonds, dtype=np.int64)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                has_bt = arr.shape[1] >= 3
                for row in arr:
                    i, j = int(row[0]), int(row[1])
                    if i == j or i < 0 or j < 0 or i >= self._atom_count or j >= self._atom_count:
                        continue
                    lo, hi = (i, j) if i < j else (j, i)
                    self._edges[(lo, hi)] = int(row[2]) if has_bt else int(BondType.SINGLE)

    def add_bond(self, i: int, j: int, bond_type: int | BondType = BondType.SINGLE) -> None:
        i, j = int(i), int(j)
        if i == j:
            return
        lo, hi = (i, j) if i < j else (j, i)
        self._edges[(lo, hi)] = int(bond_type)

    def as_array(self) -> np.ndarray:
        if not self._edges:
            return np.zeros((0, 3), dtype=np.int64)
        rows = [(i, j, bt) for (i, j), bt in self._edges.items()]
        return np.asarray(rows, dtype=np.int64)

    def copy(self) -> BondList:
        bl = BondList(self._atom_count)
        bl._edges = dict(self._edges)
        return bl

    def subset(self, keep_indices: np.ndarray) -> BondList:
        keep_indices = np.asarray(keep_indices, dtype=np.int64)
        old_to_new = {int(old): new for new, old in enumerate(keep_indices)}
        bl = BondList(len(keep_indices))
        for (i, j), bt in self._edges.items():
            ni = old_to_new.get(i)
            nj = old_to_new.get(j)
            if ni is not None and nj is not None:
                lo, hi = (ni, nj) if ni < nj else (nj, ni)
                bl._edges[(lo, hi)] = bt
        return bl

    def __len__(self) -> int:
        return len(self._edges)


_CORE_ANNOTS = ("chain_id", "res_id", "ins_code", "res_name", "hetero", "atom_name", "element")


class AtomArray:
    """Lightweight Biotite-compatible AtomArray backed by NumPy arrays."""

    def __init__(self, length: int) -> None:
        n = int(length)
        object.__setattr__(self, "_length", n)
        object.__setattr__(self, "coord", np.zeros((n, 3), dtype=np.float64))
        object.__setattr__(self, "bonds", None)
        annots: dict[str, np.ndarray] = {
            "chain_id": np.full(n, "", dtype="U8"),
            "res_id": np.zeros(n, dtype=np.int64),
            "ins_code": np.full(n, "", dtype="U4"),
            "res_name": np.full(n, "", dtype="U8"),
            "hetero": np.zeros(n, dtype=bool),
            "atom_name": np.full(n, "", dtype="U8"),
            "element": np.full(n, "", dtype="U4"),
        }
        object.__setattr__(self, "_annots", annots)

    def __len__(self) -> int:
        return self._length

    def __getattr__(self, name: str) -> Any:
        annots = object.__getattribute__(self, "_annots")
        if name in annots:
            return annots[name]
        raise AttributeError(f"'AtomArray' object has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("coord", "bonds", "_length", "_annots"):
            object.__setattr__(self, name, value)
            return
        annots = object.__getattribute__(self, "_annots")
        if name in annots:
            annots[name] = np.asarray(value)
            return
        object.__setattr__(self, name, value)

    def get_annotation_categories(self) -> list[str]:
        return list(self._annots.keys())

    def get_annotation(self, category: str) -> np.ndarray:
        return self._annots[category]

    def set_annotation(self, category: str, array: np.ndarray | list[Any]) -> None:
        arr = np.asarray(array)
        if len(arr) != self._length:
            raise ValueError(f"Annotation {category!r} length {len(arr)} != {self._length}")
        self._annots[category] = arr

    def del_annotation(self, category: str) -> None:
        if category in self._annots and category not in _CORE_ANNOTS:
            del self._annots[category]

    def copy(self) -> AtomArray:
        out = AtomArray(self._length)
        out.coord = self.coord.copy()
        out._annots = {k: v.copy() for k, v in self._annots.items()}
        out.bonds = self.bonds.copy() if self.bonds is not None else None
        return out

    def __getitem__(self, index: Any) -> AtomArray:
        if isinstance(index, (int, np.integer)):
            idxs = np.array([int(index)], dtype=np.int64)
        elif isinstance(index, slice):
            idxs = np.arange(*index.indices(self._length), dtype=np.int64)
        else:
            arr = np.asarray(index)
            idxs = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(np.int64)
        out = AtomArray(len(idxs))
        out.coord = self.coord[idxs].copy()
        out._annots = {k: v[idxs].copy() for k, v in self._annots.items()}
        if self.bonds is not None:
            out.bonds = self.bonds.subset(idxs)
        return out

    def __add__(self, other: AtomArray) -> AtomArray:
        n1, n2 = len(self), len(other)
        out = AtomArray(n1 + n2)
        out.coord = np.concatenate([self.coord, other.coord], axis=0)
        common = [k for k in self._annots if k in other._annots]
        out._annots = {}
        for k in common:
            a1, a2 = self._annots[k], other._annots[k]
            if a1.dtype.kind in ("U", "S") or a2.dtype.kind in ("U", "S"):
                s1 = a1.astype(str)
                s2 = a2.astype(str)
                ml = max(int(s1.dtype.itemsize // 4), int(s2.dtype.itemsize // 4), 1)
                out._annots[k] = np.concatenate([s1.astype(f"U{ml}"), s2.astype(f"U{ml}")])
            else:
                out._annots[k] = np.concatenate([a1, a2])
        if self.bonds is not None or other.bonds is not None:
            bl = BondList(n1 + n2)
            if self.bonds is not None:
                for (i, j), bt in self.bonds._edges.items():
                    bl._edges[(i, j)] = bt
            if other.bonds is not None:
                for (i, j), bt in other.bonds._edges.items():
                    bl._edges[(i + n1, j + n1)] = bt
            out.bonds = bl
        return out


class AtomArrayStack:
    def __init__(self, models: list[AtomArray]) -> None:
        self._models = models

    def __len__(self) -> int:
        return len(self._models)

    def __getitem__(self, idx: int) -> AtomArray:
        return self._models[idx]


# ---------------------------------------------------------------------------
# Fast mmCIF tokenizer & parser
# ---------------------------------------------------------------------------


def _tokenize_cif(text: str) -> list[str]:
    """Tokenize an mmCIF file handling comments, quoted strings, and semicolon text blocks."""
    tokens: list[str] = []
    lines = text.splitlines()
    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        if not ln:
            i += 1
            continue
        if ln[0] == ";":
            # Semicolon-delimited multiline value
            buf = [ln[1:]]
            i += 1
            while i < n and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            tokens.append("\n".join(buf))
            i += 1
            continue
        j = 0
        m = len(ln)
        while j < m:
            ch = ln[j]
            if ch in (" ", "\t", "\r"):
                j += 1
                continue
            if ch == "#":
                break
            if ch in ("'", '"'):
                q = ch
                j += 1
                start = j
                while j < m:
                    if ln[j] == q and (j + 1 == m or ln[j + 1] in (" ", "\t", "\r")):
                        break
                    j += 1
                tokens.append(ln[start:j])
                j += 1
            else:
                start = j
                while j < m and ln[j] not in (" ", "\t", "\r"):
                    j += 1
                tokens.append(ln[start:j])
        i += 1
    return tokens


class _CIFColumn:
    def __init__(self, values: list[str]) -> None:
        self._values = values

    def as_array(self, dtype: Any = str) -> np.ndarray:
        if dtype is str:
            return np.asarray(self._values, dtype=object)
        return np.asarray(self._values, dtype=dtype)

    def __len__(self) -> int:
        return len(self._values)


class _CIFCategory:
    def __init__(self, cols: dict[str, list[str]]) -> None:
        self._cols = cols

    def __contains__(self, key: str) -> bool:
        return key in self._cols

    def __getitem__(self, key: str) -> _CIFColumn:
        return _CIFColumn(self._cols[key])

    def keys(self) -> list[str]:
        return list(self._cols.keys())


class CIFBlock:
    def __init__(self, categories: dict[str, dict[str, list[str]]]) -> None:
        self._cats = categories

    def __contains__(self, key: str) -> bool:
        return key in self._cats

    def __getitem__(self, key: str) -> _CIFCategory:
        return _CIFCategory(self._cats[key])


class CIFFile:
    def __init__(self, block: CIFBlock) -> None:
        self.block = block

    @classmethod
    def read(cls, fh: Any) -> CIFFile:
        text = (
            fh.read()
            if hasattr(fh, "read")
            else Path(fh).read_text(encoding="utf-8", errors="replace")
        )
        tokens = _tokenize_cif(text)
        cats: dict[str, dict[str, list[str]]] = {}
        i = 0
        nt = len(tokens)
        in_first_block = False
        while i < nt:
            tok = tokens[i]
            low = tok.lower()
            if low.startswith("data_"):
                if in_first_block:
                    break
                in_first_block = True
                i += 1
                continue
            if low == "loop_":
                i += 1
                headers: list[tuple[str, str]] = []
                while i < nt and tokens[i].startswith("_") and "." in tokens[i]:
                    cat_name, col_name = tokens[i][1:].split(".", 1)
                    headers.append((cat_name, col_name))
                    i += 1
                if not headers:
                    continue
                ncols = len(headers)
                cat_name = headers[0][0]
                col_lists: list[list[str]] = [[] for _ in range(ncols)]
                while i < nt:
                    t = tokens[i]
                    tl = t.lower()
                    if (
                        tl == "loop_"
                        or tl.startswith("data_")
                        or tl.startswith("save_")
                        or (t.startswith("_") and "." in t)
                    ):
                        break
                    if i + ncols > nt:
                        break
                    for c_i in range(ncols):
                        col_lists[c_i].append(tokens[i + c_i])
                    i += ncols
                cat_dict = cats.setdefault(cat_name, {})
                for (_, col_name), vals in zip(headers, col_lists, strict=True):
                    cat_dict[col_name] = vals
                continue
            if tok.startswith("_") and "." in tok:
                cat_name, col_name = tok[1:].split(".", 1)
                i += 1
                if i < nt:
                    cats.setdefault(cat_name, {})[col_name] = [tokens[i]]
                    i += 1
                continue
            i += 1
        return cls(CIFBlock(cats))


class BinaryCIFFile:
    @classmethod
    def read(cls, _fh: Any) -> BinaryCIFFile:
        raise ValueError(
            "BinaryCIF (.bcif) is not supported in the browser build; please upload .cif, .cif.gz, .pdb, or .pdb.gz."
        )


def _register_cif_chem_comp_bonds(block: CIFBlock) -> None:
    """Register any embedded _chem_comp_atom / _chem_comp_bond records into _CCD_CACHE."""
    if "chem_comp_bond" not in block:
        return
    cb = block["chem_comp_bond"]
    if "comp_id" not in cb or "atom_id_1" not in cb or "atom_id_2" not in cb:
        return
    comps = cb["comp_id"].as_array(str)
    a1s = cb["atom_id_1"].as_array(str)
    a2s = cb["atom_id_2"].as_array(str)
    ords = (
        cb["value_order"].as_array(str)
        if "value_order" in cb
        else np.full(len(comps), "SING", dtype=object)
    )
    aroms = (
        cb["pdbx_aromatic_flag"].as_array(str)
        if "pdbx_aromatic_flag" in cb
        else np.full(len(comps), "N", dtype=object)
    )

    by_comp_atoms: dict[str, dict[str, str]] = {}
    if "chem_comp_atom" in block:
        ca = block["chem_comp_atom"]
        if "comp_id" in ca and "atom_id" in ca and "type_symbol" in ca:
            for c, an, el in zip(
                ca["comp_id"].as_array(str),
                ca["atom_id"].as_array(str),
                ca["type_symbol"].as_array(str),
                strict=True,
            ):
                by_comp_atoms.setdefault(str(c).strip().upper(), {})[str(an).strip()] = (
                    str(el).strip().upper()
                )

    by_comp_bonds: dict[str, list[list[Any]]] = {}
    for c, u, v, o, ar in zip(comps, a1s, a2s, ords, aroms, strict=True):
        cu = str(c).strip().upper()
        o_s = str(o).strip().upper()[:4]
        is_ar = str(ar).strip().upper() == "Y"
        bt = int(_CIF_BOND_ORDER_MAP.get((o_s, is_ar), BondType.SINGLE))
        by_comp_bonds.setdefault(cu, []).append([str(u).strip(), str(v).strip(), bt])

    for cu, blist in by_comp_bonds.items():
        if cu not in _CCD_CACHE:
            _CCD_CACHE[cu] = {"atoms": by_comp_atoms.get(cu, {}), "bonds": blist}


def register_ccd_cif(res_name: str, cif_text: str) -> None:
    """Parse an RCSB ligand CCD .cif text and cache its atoms and bonds."""
    rn = res_name.strip().upper()
    if not cif_text or rn in _CCD_CACHE:
        return
    try:
        cf = CIFFile.read(types.SimpleNamespace(read=lambda: cif_text))
        _register_cif_chem_comp_bonds(cf.block)
        if rn not in _CCD_CACHE and "chem_comp_atom" in cf.block:
            ca = cf.block["chem_comp_atom"]
            if "atom_id" in ca and "type_symbol" in ca:
                amap = {
                    str(an).strip(): str(el).strip().upper()
                    for an, el in zip(
                        ca["atom_id"].as_array(str), ca["type_symbol"].as_array(str), strict=True
                    )
                }
                _CCD_CACHE[rn] = {"atoms": amap, "bonds": []}
    except Exception:
        pass


def _parse_int_charge(val: str) -> int:
    s = val.strip()
    if not s or s in (".", "?"):
        return 0
    try:
        return int(s)
    except ValueError:
        if len(s) == 2 and s[0].isdigit() and s[1] in ("+", "-"):
            return int(s[0]) if s[1] == "+" else -int(s[0])
        if len(s) == 2 and s[1].isdigit() and s[0] in ("+", "-"):
            return int(s[1]) if s[0] == "+" else -int(s[1])
        return 0


def _cif_get_structure(
    cif_file: CIFFile,
    *,
    model: int | None = 1,
    altloc: str = "first",
    extra_fields: list[str] | None = None,
    use_author_fields: bool = True,
    include_bonds: bool = False,
) -> AtomArray:
    block = cif_file.block
    _register_cif_chem_comp_bonds(block)
    if "atom_site" not in block:
        return AtomArray(0)
    cat = block["atom_site"]
    n_all = len(cat["Cartn_x"])
    if n_all == 0:
        return AtomArray(0)

    def _col(primary: str, fallback: str | None = None, default: str = "") -> list[str]:
        if primary in cat:
            return cat._cols[primary]
        if fallback and fallback in cat:
            return cat._cols[fallback]
        return [default] * n_all

    models = _col("pdbx_PDB_model_num", default="1")
    target_model = str(model) if model is not None else models[0]
    keep = [i for i, m in enumerate(models) if m == target_model]
    if not keep and model == 1:
        first_m = models[0]
        keep = [i for i, m in enumerate(models) if m == first_m]

    groups = _col("group_PDB", default="ATOM")
    xs = _col("Cartn_x")
    ys = _col("Cartn_y")
    zs = _col("Cartn_z")
    elems = _col("type_symbol")
    anames = (
        _col("auth_atom_id", "label_atom_id")
        if use_author_fields
        else _col("label_atom_id", "auth_atom_id")
    )
    rnames = (
        _col("auth_comp_id", "label_comp_id")
        if use_author_fields
        else _col("label_comp_id", "auth_comp_id")
    )
    chains = (
        _col("auth_asym_id", "label_asym_id")
        if use_author_fields
        else _col("label_asym_id", "auth_asym_id")
    )
    seq_ids = (
        _col("auth_seq_id", "label_seq_id")
        if use_author_fields
        else _col("label_seq_id", "auth_seq_id")
    )
    ins_codes = _col("pdbx_PDB_ins_code", default="")
    alt_ids = _col("label_alt_id", default="")
    occs = _col("occupancy", default="1.0")
    bfacs = _col("B_iso_or_equiv", default="0.0")
    chgs = _col("pdbx_formal_charge", default="0")
    aids = _col("id", default="0")
    label_asyms = _col("label_asym_id", "auth_asym_id")

    # Apply altloc filter if not "all"
    if altloc != "all":
        keep = [
            i for i in keep if alt_ids[i] in ("", ".", "?", "A" if altloc == "first" else altloc)
        ]

    n = len(keep)
    arr = AtomArray(n)
    coords = np.zeros((n, 3), dtype=np.float64)
    ch_out: list[str] = []
    rid_out = np.zeros(n, dtype=np.int64)
    ic_out: list[str] = []
    rn_out: list[str] = []
    het_out = np.zeros(n, dtype=bool)
    an_out: list[str] = []
    el_out: list[str] = []
    alt_out: list[str] = []
    occ_out = np.ones(n, dtype=np.float64)
    bf_out = np.zeros(n, dtype=np.float64)
    chg_out = np.zeros(n, dtype=np.int64)
    aid_out = np.zeros(n, dtype=np.int64)
    lasym_out: list[str] = []

    for out_i, src_i in enumerate(keep):
        try:
            coords[out_i] = (float(xs[src_i]), float(ys[src_i]), float(zs[src_i]))
        except ValueError:
            coords[out_i] = (math.nan, math.nan, math.nan)
        ch_out.append(chains[src_i])
        lasym_out.append(label_asyms[src_i])
        rs = seq_ids[src_i]
        try:
            rid_out[out_i] = 1 if rs in ("", ".", "?") else int(rs)
        except ValueError:
            rid_out[out_i] = 1
        ic = ins_codes[src_i]
        ic_out.append("" if ic in (".", "?") else ic)
        rn_out.append(rnames[src_i])
        het_out[out_i] = groups[src_i].upper() == "HETATM"
        an_out.append(anames[src_i])
        el_out.append(elems[src_i].upper())
        al = alt_ids[src_i]
        alt_out.append("" if al in (".", "?") else al)
        try:
            occ_out[out_i] = float(occs[src_i]) if occs[src_i] not in ("", ".", "?") else 1.0
        except ValueError:
            occ_out[out_i] = 1.0
        try:
            bf_out[out_i] = float(bfacs[src_i]) if bfacs[src_i] not in ("", ".", "?") else 0.0
        except ValueError:
            bf_out[out_i] = 0.0
        chg_out[out_i] = _parse_int_charge(chgs[src_i])
        try:
            aid_out[out_i] = int(aids[src_i])
        except ValueError:
            aid_out[out_i] = out_i + 1

    arr.coord = coords
    arr.chain_id = np.asarray(ch_out, dtype=f"U{max((len(s) for s in ch_out), default=1)}")
    arr.res_id = rid_out
    arr.ins_code = np.asarray(ic_out, dtype=f"U{max((len(s) for s in ic_out), default=1)}")
    arr.res_name = np.asarray(rn_out, dtype=f"U{max((len(s) for s in rn_out), default=1)}")
    arr.hetero = het_out
    arr.atom_name = np.asarray(an_out, dtype=f"U{max((len(s) for s in an_out), default=1)}")
    arr.element = np.asarray(el_out, dtype=f"U{max((len(s) for s in el_out), default=2)}")
    arr.set_annotation(
        "altloc_id", np.asarray(alt_out, dtype=f"U{max((len(s) for s in alt_out), default=1)}")
    )
    arr.set_annotation(
        "_label_asym_id",
        np.asarray(lasym_out, dtype=f"U{max((len(s) for s in lasym_out), default=1)}"),
    )

    ef = set(extra_fields or [])
    if "occupancy" in ef:
        arr.set_annotation("occupancy", occ_out)
    if "b_factor" in ef:
        arr.set_annotation("b_factor", bf_out)
    if "charge" in ef:
        arr.set_annotation("charge", chg_out)
    if "atom_id" in ef:
        arr.set_annotation("atom_id", aid_out)

    if include_bonds:
        arr.bonds = connect_via_residue_names(arr, inter_residue=True)
    return arr


def _expand_oper_expr(expr: str) -> list[list[str]]:
    """Expand mmCIF _pdbx_struct_assembly_gen.oper_expression into ordered operator ID chains."""
    s = expr.strip()
    groups = re.findall(r"\(([^)]+)\)", s) if "(" in s else [s]
    expanded_groups: list[list[str]] = []
    for g in groups:
        ops: list[str] = []
        for part in g.split(","):
            part = part.strip()
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                if lo_s.isdigit() and hi_s.isdigit():
                    ops.extend(str(k) for k in range(int(lo_s), int(hi_s) + 1))
                else:
                    ops.append(part)
            elif part:
                ops.append(part)
        expanded_groups.append(ops)
    chains: list[list[str]] = [[]]
    for grp in expanded_groups:
        chains = [c + [op] for c in chains for op in grp]
    return chains


def _cif_get_assembly(
    cif_file: CIFFile,
    *,
    assembly_id: str | None = "1",
    model: int | None = 1,
    altloc: str = "first",
    extra_fields: list[str] | None = None,
    use_author_fields: bool = True,
    include_bonds: bool = False,
) -> AtomArray:
    base = _cif_get_structure(
        cif_file,
        model=model,
        altloc=altloc,
        extra_fields=extra_fields,
        use_author_fields=use_author_fields,
        include_bonds=False,
    )
    block = cif_file.block
    if "pdbx_struct_assembly_gen" not in block or "pdbx_struct_oper_list" not in block:
        return base
    gen = block["pdbx_struct_assembly_gen"]
    opl = block["pdbx_struct_oper_list"]

    # Build operator lookup: id -> (3x3 R, 3 t)
    op_mats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    op_ids = opl["id"].as_array(str)
    for k, oid in enumerate(op_ids):
        R = np.eye(3, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        for r in range(3):
            for c in range(3):
                col = f"matrix[{r + 1}][{c + 1}]"
                if col in opl:
                    R[r, c] = float(opl._cols[col][k])
            vcol = f"vector[{r + 1}]"
            if vcol in opl:
                t[r] = float(opl._cols[vcol][k])
        op_mats[str(oid).strip()] = (R, t)

    asm_ids = gen["assembly_id"].as_array(str)
    target_asm = str(assembly_id) if assembly_id is not None else str(asm_ids[0])
    oper_exprs = gen["oper_expression"].as_array(str)
    asym_lists = gen["asym_id_list"].as_array(str)
    lasym = base._annots.get("_label_asym_id", base.chain_id)

    pieces: list[AtomArray] = []
    for aid, expr, al_s in zip(asm_ids, oper_exprs, asym_lists, strict=True):
        if str(aid).strip() != target_asm:
            continue
        wanted = {x.strip() for x in str(al_s).split(",") if x.strip()}
        mask = np.isin(lasym.astype(str), list(wanted))
        if not np.any(mask):
            continue
        sub = base[mask]
        for op_chain in _expand_oper_expr(str(expr)):
            R_tot = np.eye(3, dtype=np.float64)
            t_tot = np.zeros(3, dtype=np.float64)
            for oid in reversed(op_chain):
                if oid in op_mats:
                    R, t = op_mats[oid]
                    t_tot = R @ t_tot + t
                    R_tot = R @ R_tot
            cp = sub.copy()
            cp.coord = (cp.coord @ R_tot.T) + t_tot
            pieces.append(cp)

    if not pieces:
        return base
    out = pieces[0]
    for p in pieces[1:]:
        out = out + p
    if include_bonds:
        out.bonds = connect_via_residue_names(out, inter_residue=True)
    return out


class PDBFile:
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    @classmethod
    def read(cls, fh: Any) -> PDBFile:
        text = (
            fh.read()
            if hasattr(fh, "read")
            else Path(fh).read_text(encoding="utf-8", errors="replace")
        )
        return cls(text.splitlines())


def _pdb_get_structure(
    pdb_file: PDBFile,
    *,
    model: int | None = 1,
    altloc: str = "first",
    extra_fields: list[str] | None = None,
    include_bonds: bool = False,
) -> AtomArray:
    cur_model = 0
    saw_model = False
    target = model if model is not None else 1
    rows: list[tuple[Any, ...]] = []
    for ln in pdb_file.lines:
        rec = ln[:6].strip()
        if rec == "MODEL":
            saw_model = True
            try:
                cur_model = int(ln[6:].strip())
            except ValueError:
                cur_model += 1
            continue
        if rec == "ENDMDL":
            if saw_model and cur_model == target:
                break
            continue
        if rec not in ("ATOM", "HETATM"):
            continue
        if saw_model and cur_model != target:
            continue
        if len(ln) < 54:
            continue
        alt = ln[16].strip()
        if altloc != "all" and alt not in ("", "A" if altloc == "first" else altloc):
            continue
        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            x, y, z = math.nan, math.nan, math.nan
        try:
            aid = int(ln[6:11].strip())
        except ValueError:
            aid = len(rows) + 1
        an = ln[12:16].strip()
        rn = ln[17:20].strip()
        ch = ln[21].strip() or "A"
        try:
            rid = int(ln[22:26].strip())
        except ValueError:
            rid = 1
        ic = ln[26].strip() if len(ln) > 26 else ""
        try:
            occ = float(ln[54:60].strip()) if len(ln) >= 60 and ln[54:60].strip() else 1.0
        except ValueError:
            occ = 1.0
        try:
            bf = float(ln[60:66].strip()) if len(ln) >= 66 and ln[60:66].strip() else 0.0
        except ValueError:
            bf = 0.0
        el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        chg = _parse_int_charge(ln[78:80]) if len(ln) >= 80 else 0
        rows.append((x, y, z, ch, rid, ic, rn, rec == "HETATM", an, el, alt, occ, bf, chg, aid))

    n = len(rows)
    arr = AtomArray(n)
    if n == 0:
        return arr
    arr.coord = np.asarray([(r[0], r[1], r[2]) for r in rows], dtype=np.float64)
    arr.chain_id = np.asarray([r[3] for r in rows], dtype="U8")
    arr.res_id = np.asarray([r[4] for r in rows], dtype=np.int64)
    arr.ins_code = np.asarray([r[5] for r in rows], dtype="U4")
    arr.res_name = np.asarray([r[6] for r in rows], dtype="U8")
    arr.hetero = np.asarray([r[7] for r in rows], dtype=bool)
    arr.atom_name = np.asarray([r[8] for r in rows], dtype="U8")
    arr.element = np.asarray([r[9] for r in rows], dtype="U4")
    arr.set_annotation("altloc_id", np.asarray([r[10] for r in rows], dtype="U2"))
    ef = set(extra_fields or [])
    if "occupancy" in ef:
        arr.set_annotation("occupancy", np.asarray([r[11] for r in rows], dtype=np.float64))
    if "b_factor" in ef:
        arr.set_annotation("b_factor", np.asarray([r[12] for r in rows], dtype=np.float64))
    if "charge" in ef:
        arr.set_annotation("charge", np.asarray([r[13] for r in rows], dtype=np.int64))
    if "atom_id" in ef:
        arr.set_annotation("atom_id", np.asarray([r[14] for r in rows], dtype=np.int64))
    if include_bonds:
        arr.bonds = connect_via_residue_names(arr, inter_residue=True)
    return arr


def _pdb_get_assembly(
    pdb_file: PDBFile,
    *,
    assembly_id: str | None = "1",
    model: int | None = 1,
    altloc: str = "first",
    extra_fields: list[str] | None = None,
    include_bonds: bool = False,
) -> AtomArray:
    base = _pdb_get_structure(
        pdb_file, model=model, altloc=altloc, extra_fields=extra_fields, include_bonds=False
    )
    target = str(assembly_id or "1").strip()
    in_bm = False
    cur_chains: set[str] = set()
    cur_mats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    groups: list[tuple[set[str], list[tuple[np.ndarray, np.ndarray]]]] = []

    for ln in pdb_file.lines:
        if not ln.startswith("REMARK 350"):
            continue
        body = ln[10:].strip()
        if body.startswith("BIOMOLECULE:"):
            if in_bm and cur_chains and cur_mats:
                groups.append((set(cur_chains), [cur_mats[k] for k in sorted(cur_mats)]))
            bm_id = body.split(":", 1)[1].strip()
            in_bm = bm_id == target
            cur_chains = set()
            cur_mats = {}
        elif in_bm and ("APPLY THE FOLLOWING TO CHAINS:" in body or "AND CHAINS:" in body):
            if "APPLY THE FOLLOWING" in body and cur_chains and cur_mats:
                groups.append((set(cur_chains), [cur_mats[k] for k in sorted(cur_mats)]))
                cur_chains = set()
                cur_mats = {}
            part = body.split(":", 1)[1]
            cur_chains.update(c.strip() for c in part.split(",") if c.strip())
        elif in_bm and body.startswith("BIOMT"):
            parts = body.split()
            if len(parts) >= 6:
                row_i = int(parts[0][-1]) - 1
                m_id = int(parts[1])
                if m_id not in cur_mats:
                    cur_mats[m_id] = (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
                R, t = cur_mats[m_id]
                R[row_i, 0] = float(parts[2])
                R[row_i, 1] = float(parts[3])
                R[row_i, 2] = float(parts[4])
                t[row_i] = float(parts[5])
    if in_bm and cur_chains and cur_mats:
        groups.append((set(cur_chains), [cur_mats[k] for k in sorted(cur_mats)]))

    if not groups:
        return base
    pieces: list[AtomArray] = []
    ch_arr = base.chain_id.astype(str)
    for chains_g, mats in groups:
        mask = np.isin(ch_arr, list(chains_g))
        if not np.any(mask):
            continue
        sub = base[mask]
        for R, t in mats:
            cp = sub.copy()
            cp.coord = (cp.coord @ R.T) + t
            pieces.append(cp)
    if not pieces:
        return base
    out = pieces[0]
    for p in pieces[1:]:
        out = out + p
    if include_bonds:
        out.bonds = connect_via_residue_names(out, inter_residue=True)
    return out


# ---------------------------------------------------------------------------
# CCD lookup & bond builder
# ---------------------------------------------------------------------------


def _get_ccd_entry(res_name: str) -> dict[str, Any] | None:
    rn = res_name.strip().upper()
    if rn in _CCD_CACHE:
        return _CCD_CACHE[rn]
    if _CCD_FETCH_HOOK is not None:
        try:
            cif_txt = _CCD_FETCH_HOOK(rn)
            if not _is_js_empty(cif_txt):
                register_ccd_cif(rn, str(cif_txt))
                if rn in _CCD_CACHE:
                    return _CCD_CACHE[rn]
        except Exception:
            pass
    return None


def _info_residue(res_name: str) -> AtomArray:
    entry = _get_ccd_entry(res_name)
    if entry is None:
        raise KeyError(f"Unknown CCD residue {res_name!r}")
    atoms_map: dict[str, str] = entry.get("atoms", {})
    names = list(atoms_map.keys())
    arr = AtomArray(len(names))
    if names:
        arr.atom_name = np.asarray(names, dtype="U8")
        arr.element = np.asarray([atoms_map[a] for a in names], dtype="U4")
        arr.res_name = np.full(len(names), res_name.upper(), dtype="U8")
    return arr


def _info_one_letter_code(res_name: str) -> str | None:
    return _AA3_TO_1.get(res_name.strip().upper())


def connect_via_residue_names(atoms: AtomArray, *, inter_residue: bool = True) -> BondList:
    """Connect intra-residue atoms using CCD definitions + inter-residue polymer backbone links."""
    n = len(atoms)
    bl = BondList(n)
    if n == 0:
        return bl

    # Group indices by (chain_id, res_id, ins_code, hetero, res_name)
    res_groups: list[tuple[str, str, dict[str, int]]] = []
    cur_sig: tuple[Any, ...] | None = None
    cur_map: dict[str, int] = {}
    cur_ch = ""
    cur_rn = ""

    ch_a = atoms.chain_id
    rid_a = atoms.res_id
    ic_a = atoms.ins_code
    het_a = atoms.hetero
    rn_a = atoms.res_name
    an_a = atoms.atom_name

    for i in range(n):
        sig = (str(ch_a[i]), int(rid_a[i]), str(ic_a[i]), bool(het_a[i]), str(rn_a[i]))
        if sig != cur_sig:
            if cur_sig is not None:
                res_groups.append((cur_ch, cur_rn, cur_map))
            cur_sig = sig
            cur_ch = sig[0]
            cur_rn = sig[4].strip().upper()
            cur_map = {}
        cur_map[str(an_a[i]).strip()] = i
    if cur_sig is not None:
        res_groups.append((cur_ch, cur_rn, cur_map))

    # 1. Intra-residue bonds from CCD
    for _ch, rn, amap in res_groups:
        entry = _get_ccd_entry(rn)
        if entry is None:
            continue
        for u, v, bt in entry.get("bonds", ()):
            iu = amap.get(u)
            iv = amap.get(v)
            if iu is not None and iv is not None:
                bl.add_bond(iu, iv, bt)

    # 2. Inter-residue peptide (C-N) and phosphodiester (O3'-P) bonds
    if inter_residue and len(res_groups) > 1:
        coords = atoms.coord
        for k in range(len(res_groups) - 1):
            ch1, _rn1, m1 = res_groups[k]
            ch2, _rn2, m2 = res_groups[k + 1]
            if ch1 != ch2:
                continue
            c_i, n_j = m1.get("C"), m2.get("N")
            if (
                c_i is not None
                and n_j is not None
                and float(np.linalg.norm(coords[c_i] - coords[n_j])) <= 1.75
            ):
                bl.add_bond(c_i, n_j, BondType.SINGLE)
            o3_i, p_j = m1.get("O3'"), m2.get("P")
            if (
                o3_i is not None
                and p_j is not None
                and float(np.linalg.norm(coords[o3_i] - coords[p_j])) <= 1.95
            ):
                bl.add_bond(o3_i, p_j, BondType.SINGLE)
    return bl


def sasa(
    atoms: AtomArray,
    *,
    probe_radius: float = 1.4,
    point_number: int = 200,
    vdw_radii: Any = "Single",
    ignore_ions: bool = False,
) -> np.ndarray:
    """Vectorized Shrake-Rupley SASA using Fibonacci golden-spiral sphere points + cKDTree."""
    n = len(atoms)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    coords = atoms.coord
    elems = np.char.upper(atoms.element.astype(str))
    radii = np.array([_VDW_RADII.get(str(e), 1.70) + probe_radius for e in elems], dtype=np.float64)

    # Golden-spiral unit sphere points
    k = np.arange(point_number, dtype=np.float64)
    z = 1.0 - (2.0 * k + 1.0) / point_number
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = k * (math.pi * (3.0 - math.sqrt(5.0)))
    unit_pts = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=1)  # (P, 3)

    max_r = float(np.max(radii))
    tree = cKDTree(coords)
    out = np.zeros(n, dtype=np.float64)
    four_pi = 4.0 * math.pi
    for i in range(n):
        ri = radii[i]
        nbs = tree.query_ball_point(coords[i], r=ri + max_r)
        nbs = [j for j in nbs if j != i]
        if not nbs:
            out[i] = four_pi * ri * ri
            continue
        pts = coords[i] + ri * unit_pts  # (P, 3)
        nb_c = coords[nbs]  # (M, 3)
        nb_r2 = (radii[nbs] ** 2)[None, :]  # (1, M)
        d2 = np.sum((pts[:, None, :] - nb_c[None, :, :]) ** 2, axis=2)
        exposed = ~np.any(d2 < nb_r2, axis=1)
        out[i] = four_pi * ri * ri * (float(np.count_nonzero(exposed)) / point_number)
    return out


# ---------------------------------------------------------------------------
# 2. Analytical 3D Polar Hydrogen Placement Shim (replaces Hydride in WASM)
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _ortho_frame(u: np.ndarray, ref_vec: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return two orthonormal vectors perpendicular to unit vector u (v aligned to ref_vec if given)."""
    if ref_vec is not None:
        proj = ref_vec - float(np.dot(ref_vec, u)) * u
        if float(np.linalg.norm(proj)) > 1e-4:
            v = _unit(proj)
            w = _unit(np.cross(u, v))
            return v, w
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = _unit(np.cross(u, ref))
    w = _unit(np.cross(u, v))
    return v, w


def _hydride_add_hydrogen(sub_arr: AtomArray) -> tuple[AtomArray, np.ndarray]:
    """Place geometrically accurate 3D polar hydrogens on N/O/S donors for HBPLUS angle checks."""
    n = len(sub_arr)
    if n == 0:
        return sub_arr.copy(), np.ones(0, dtype=bool)
    elems = np.char.upper(sub_arr.element.astype(str))
    anames = np.char.strip(sub_arr.atom_name.astype(str))
    rnames = np.char.upper(sub_arr.res_name.astype(str))
    coords = sub_arr.coord
    chgs = (
        sub_arr.charge
        if "charge" in sub_arr.get_annotation_categories()
        else np.zeros(n, dtype=np.int64)
    )

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    if sub_arr.bonds is not None:
        for row in sub_arr.bonds.as_array():
            i, j, bt = int(row[0]), int(row[1]), int(row[2])
            if 0 <= i < n and 0 <= j < n:
                adj[i].append((j, bt))
                adj[j].append((i, bt))

    # Approximate valence & double-bond count
    def _bond_order_sum(i: int) -> tuple[int, bool]:
        s = 0
        has_arom_or_double = False
        for _nb, bt in adj[i]:
            b = BondType(bt)
            if b in (BondType.DOUBLE, BondType.AROMATIC_DOUBLE):
                s += 2
                has_arom_or_double = True
            elif b in (BondType.TRIPLE, BondType.AROMATIC_TRIPLE):
                s += 3
                has_arom_or_double = True
            elif b in (BondType.AROMATIC, BondType.AROMATIC_SINGLE):
                s += 1
                has_arom_or_double = True
            else:
                s += 1
        return s, has_arom_or_double

    def _is_conjugated_n(i: int) -> bool:
        for nb, _bt in adj[i]:
            if str(elems[nb]) in ("C", "S", "P"):
                for nb2, bt2 in adj[nb]:
                    if nb2 != i and BondType(bt2) in (
                        BondType.DOUBLE,
                        BondType.AROMATIC_DOUBLE,
                        BondType.AROMATIC_SINGLE,
                        BondType.AROMATIC,
                    ):
                        return True
        return False

    new_h_coords: list[np.ndarray] = []
    new_h_parents: list[int] = []

    for i in range(n):
        el = str(elems[i])
        if el not in ("N", "O", "S"):
            continue
        nbs = [nb for nb, _ in adj[i] if str(elems[nb]) not in ("H", "D", "T")]
        if not nbs:
            continue
        chg = int(chgs[i])
        bo_sum, has_mult = _bond_order_sum(i)
        target_val = (3 + chg) if el == "N" else (2 + chg)
        n_h = max(0, target_val - bo_sum)
        # Physiological protonation on standard AA/NA side chains when formal charge wasn't annotated
        an, rn = str(anames[i]), str(rnames[i])
        if chg == 0:
            if rn == "LYS" and an == "NZ" and len(nbs) == 1:
                n_h = 3
            elif rn == "ARG" and an in ("NH1", "NH2") and len(nbs) == 1:
                n_h = 2
            elif (
                (rn in ("ASP", "GLU") and an in ("OD1", "OD2", "OE1", "OE2"))
                or an == "OXT"
                or (rn == "HIS" and an == "ND1" and len(nbs) == 2)
            ):
                n_h = 0
            elif rn == "HIS" and an == "NE2" and len(nbs) == 2:
                n_h = 1
        if n_h == 0:
            continue

        blen = 1.01 if el == "N" else (0.97 if el == "O" else 1.34)
        p = coords[i]
        is_sp2 = (
            (el == "N")
            and (has_mult or _is_conjugated_n(i))
            and (chg <= 0 or len(nbs) == 1 and rn == "ARG")
        )

        if len(nbs) == 1:
            p0 = coords[nbs[0]]
            u = _unit(p - p0)  # points away from parent along parent->donor
            # Grab grandparent to define amide/aromatic plane
            gp = next(
                (g for g, _ in adj[nbs[0]] if g != i and str(elems[g]) not in ("H", "D", "T")), None
            )
            ref = (coords[gp] - p0) if gp is not None else None
            v, w = _ortho_frame(u, ref)
            if is_sp2 and n_h == 2:
                # Two planar 120-deg sp2 hydrogens in the (gp-p0-p) plane!
                c120, s120 = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
                new_h_coords.append(p + blen * (c120 * u + s120 * v))
                new_h_parents.append(i)
                new_h_coords.append(p + blen * (c120 * u - s120 * v))
                new_h_parents.append(i)
            elif is_sp2 and n_h == 1:
                c120, s120 = math.cos(math.radians(60.0)), math.sin(math.radians(60.0))
                new_h_coords.append(p + blen * (c120 * u + s120 * v))
                new_h_parents.append(i)
            else:
                # Tetrahedral sp3 cone (109.5 deg -> 70.5 deg from u)
                ct, st = math.cos(math.radians(70.5)), math.sin(math.radians(70.5))
                for k_h in range(n_h):
                    ang = k_h * (2.0 * math.pi / max(n_h, 3))
                    dir_v = ct * u + st * (math.cos(ang) * v + math.sin(ang) * w)
                    new_h_coords.append(p + blen * _unit(dir_v))
                    new_h_parents.append(i)
        elif len(nbs) == 2:
            d1 = _unit(coords[nbs[0]] - p)
            d2 = _unit(coords[nbs[1]] - p)
            bis = _unit(-(d1 + d2))
            if n_h == 1:
                new_h_coords.append(p + blen * bis)
                new_h_parents.append(i)
            else:
                # Tetrahedral R2NH2+ (two H's perpendicular to d1-d2 plane!)
                nrm = _unit(np.cross(d1, d2))
                ct, st = math.cos(math.radians(54.75)), math.sin(math.radians(54.75))
                new_h_coords.append(p + blen * _unit(ct * bis + st * nrm))
                new_h_parents.append(i)
                new_h_coords.append(p + blen * _unit(ct * bis - st * nrm))
                new_h_parents.append(i)
        elif len(nbs) == 3 and n_h == 1:
            dsum = _unit(coords[nbs[0]] - p) + _unit(coords[nbs[1]] - p) + _unit(coords[nbs[2]] - p)
            new_h_coords.append(p + blen * _unit(-dsum))
            new_h_parents.append(i)

    nh = len(new_h_coords)
    if nh == 0:
        return sub_arr.copy(), np.ones(n, dtype=bool)

    h_arr = AtomArray(nh)
    h_arr.coord = np.asarray(new_h_coords, dtype=np.float64)
    h_arr.element = np.full(nh, "H", dtype="U4")
    h_arr.atom_name = np.full(nh, "H", dtype="U8")
    for k_h, par in enumerate(new_h_parents):
        h_arr.chain_id[k_h] = sub_arr.chain_id[par]
        h_arr.res_id[k_h] = sub_arr.res_id[par]
        h_arr.ins_code[k_h] = sub_arr.ins_code[par]
        h_arr.res_name[k_h] = sub_arr.res_name[par]
        h_arr.hetero[k_h] = sub_arr.hetero[par]
    for cat in sub_arr.get_annotation_categories():
        if cat not in _CORE_ANNOTS:
            dt = sub_arr.get_annotation(cat).dtype
            h_arr.set_annotation(cat, np.zeros(nh, dtype=dt))

    out = sub_arr + h_arr
    if out.bonds is None:
        out.bonds = BondList(len(out))
    for k_h, par in enumerate(new_h_parents):
        out.bonds.add_bond(par, n + k_h, BondType.SINGLE)
    mask = np.zeros(n + nh, dtype=bool)
    mask[:n] = True
    return out, mask


# ---------------------------------------------------------------------------
# 3. RDKit Shim (bridges directly to @rdkit/rdkit 2026.9.3 WASM in browser!)
# ---------------------------------------------------------------------------


class RDKitBondType(IntEnum):
    UNSPECIFIED = 0
    SINGLE = 1
    DOUBLE = 2
    TRIPLE = 3
    AROMATIC = 12


class HybridizationType(IntEnum):
    UNSPECIFIED = 0
    S = 1
    SP = 2
    SP2 = 3
    SP3 = 4


class SanitizeFlags(IntFlag):
    SANITIZE_NONE = 0
    SANITIZE_PROPERTIES = 1
    SANITIZE_KEKULIZE = 2
    SANITIZE_ALL = 0xFFFF


class _Point3D:
    __slots__ = ("x", "y", "z")

    def __init__(self, x: float, y: float, z: float) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class Conformer:
    def __init__(self, n_atoms: int) -> None:
        self._coords = np.zeros((int(n_atoms), 3), dtype=np.float64)

    def SetAtomPosition(self, idx: int, pos: tuple[float, float, float]) -> None:
        self._coords[int(idx)] = (float(pos[0]), float(pos[1]), float(pos[2]))

    def GetAtomPosition(self, idx: int) -> _Point3D:
        x, y, z = self._coords[int(idx)]
        return _Point3D(x, y, z)


class RDAtom:
    def __init__(self, elem_or_z: int | str) -> None:
        if isinstance(elem_or_z, int):
            self._z = int(elem_or_z)
            self._sym = _ATOMIC_NUM_TO_SYM.get(self._z, "C")
        else:
            s = str(elem_or_z).strip()
            self._z = _SYM_TO_ATOMIC_NUM.get(s.upper(), 6)
            self._sym = _ATOMIC_NUM_TO_SYM.get(self._z, s.capitalize())
        self._chg = 0
        self._imp_hs = 0
        self._aromatic = False
        self._idx = 0
        self._mol: RDMol | None = None

    def GetIdx(self) -> int:
        return self._idx

    def GetAtomicNum(self) -> int:
        return self._z

    def GetSymbol(self) -> str:
        return self._sym

    def GetFormalCharge(self) -> int:
        return self._chg

    def SetFormalCharge(self, chg: int) -> None:
        self._chg = int(chg)

    def GetIsAromatic(self) -> bool:
        return self._aromatic

    def GetNeighbors(self) -> list[RDAtom]:
        if self._mol is None:
            return []
        return [self._mol._atoms[j] for j in self._mol._adj[self._idx]]

    def GetBonds(self) -> list[RDBond]:
        if self._mol is None:
            return []
        return [self._mol._bonds[bi] for bi in self._mol._atom_bonds[self._idx]]

    def GetDegree(self) -> int:
        return len(self._mol._adj[self._idx]) if self._mol is not None else 0

    def GetTotalNumHs(self, includeNeighbors: bool = True) -> int:
        exp_h = sum(1 for nb in self.GetNeighbors() if nb._z == 1) if includeNeighbors else 0
        return self._imp_hs + exp_h

    def GetHybridization(self) -> HybridizationType:
        if self._aromatic:
            return HybridizationType.SP2
        bs = self.GetBonds()
        if any(b._btype == RDKitBondType.TRIPLE for b in bs):
            return HybridizationType.SP
        if any(b._btype in (RDKitBondType.DOUBLE, RDKitBondType.AROMATIC) for b in bs):
            return HybridizationType.SP2
        # Check amide / conjugated sp2 nitrogen (N bonded to C=O, C=S, S=O, or aromatic atom)
        if self._z == 7 and self._chg <= 0:
            for nb in self.GetNeighbors():
                if nb._aromatic or any(b._btype == RDKitBondType.DOUBLE for b in nb.GetBonds()):
                    return HybridizationType.SP2
        return HybridizationType.SP3


class RDBond:
    def __init__(
        self, u: int, v: int, btype: RDKitBondType = RDKitBondType.SINGLE, aromatic: bool = False
    ) -> None:
        self._u = int(u)
        self._v = int(v)
        self._btype = btype
        self._aromatic = aromatic
        self._mol: RDMol | None = None

    def GetBeginAtomIdx(self) -> int:
        return self._u

    def GetEndAtomIdx(self) -> int:
        return self._v

    def GetBondType(self) -> RDKitBondType:
        return self._btype

    def SetBondType(self, btype: RDKitBondType) -> None:
        self._btype = btype

    def GetIsAromatic(self) -> bool:
        return self._aromatic

    def GetIsConjugated(self) -> bool:
        if self._aromatic or self._btype in (RDKitBondType.DOUBLE, RDKitBondType.TRIPLE):
            return True
        if self._mol is None:
            return False
        au = self._mol._atoms[self._u]
        av = self._mol._atoms[self._v]
        return (au.GetHybridization() in (HybridizationType.SP2, HybridizationType.SP)) and (
            av.GetHybridization() in (HybridizationType.SP2, HybridizationType.SP)
        )


def _mol_to_v3k(mol: RDMol) -> str:
    """Serialize an RDMol to a V3000 MolBlock understood cleanly by RDKit.js."""
    na = mol.GetNumAtoms()
    nb = mol.GetNumBonds()
    conf = mol._conformers[0] if mol._conformers else None
    lines = [
        "pyligplot",
        "  pyligplot          3D",
        "",
        "  0  0  0     0  0            999 V3000",
        "M  V30 BEGIN CTAB",
        f"M  V30 COUNTS {na} {nb} 0 0 0",
        "M  V30 BEGIN ATOM",
    ]
    for i, a in enumerate(mol._atoms, start=1):
        if conf is not None:
            x, y, z = conf._coords[i - 1]
        else:
            x, y, z = 0.0, 0.0, 0.0
        extra = f" CHG={a._chg}" if a._chg != 0 else ""
        lines.append(f"M  V30 {i} {a._sym} {x:.4f} {y:.4f} {z:.4f} 0{extra}")
    lines.append("M  V30 END ATOM")
    lines.append("M  V30 BEGIN BOND")
    for k, b in enumerate(mol._bonds, start=1):
        if b._btype == RDKitBondType.DOUBLE:
            bt = 2
        elif b._btype == RDKitBondType.TRIPLE:
            bt = 3
        elif b._aromatic or b._btype == RDKitBondType.AROMATIC:
            bt = 4
        else:
            bt = 1
        lines.append(f"M  V30 {k} {bt} {b._u + 1} {b._v + 1}")
    lines.append("M  V30 END BOND")
    lines.append("M  V30 END CTAB")
    lines.append("M  END")
    return "\n".join(lines) + "\n"


def _parse_molblock_coords(mb: str, n_atoms: int) -> np.ndarray | None:
    """Parse atom XYZ coordinates from a V2000 or V3000 MolBlock."""
    lines = mb.splitlines()
    if any("V3000" in ln for ln in lines[:6]):
        coords = np.zeros((n_atoms, 3), dtype=np.float64)
        in_atoms = False
        cnt = 0
        for ln in lines:
            if "M  V30 BEGIN ATOM" in ln:
                in_atoms = True
                continue
            if "M  V30 END ATOM" in ln:
                break
            if in_atoms and ln.startswith("M  V30"):
                parts = ln.split()
                if len(parts) >= 7:
                    idx = int(parts[2]) - 1
                    if 0 <= idx < n_atoms:
                        coords[idx] = (float(parts[4]), float(parts[5]), float(parts[6]))
                        cnt += 1
        return coords if cnt == n_atoms else None
    if len(lines) < 4 + n_atoms:
        return None
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for i in range(n_atoms):
        ln = lines[4 + i]
        try:
            coords[i] = (float(ln[0:10]), float(ln[10:20]), float(ln[20:30]))
        except ValueError:
            return None
    return coords


def _mol_from_rdkit_json(js_mol: Any) -> RDMol:
    """Construct a synchronized Python RDMol from an RDKit.js Mol handle."""
    data = json.loads(js_mol.get_json())
    mdata = data["molecules"][0]
    mol = RDMol()
    for a_obj in mdata.get("atoms", []):
        z = int(a_obj.get("z", 6))
        a = RDAtom(z)
        a._chg = int(a_obj.get("chg", 0))
        a._imp_hs = int(a_obj.get("impHs", 0))
        mol._add_atom(a)

    arom_atoms: set[int] = set()
    arom_bonds: set[int] = set()
    rings: list[tuple[int, ...]] = []
    for ext in mdata.get("extensions", []):
        if ext.get("name") == "rdkitRepresentation":
            arom_atoms.update(ext.get("aromaticAtoms", []))
            arom_bonds.update(ext.get("aromaticBonds", []))
            rings = [tuple(r) for r in ext.get("atomRings", [])]
    for ai in arom_atoms:
        if 0 <= ai < len(mol._atoms):
            mol._atoms[ai]._aromatic = True

    for b_i, b_obj in enumerate(mdata.get("bonds", [])):
        u, v = int(b_obj["atoms"][0]), int(b_obj["atoms"][1])
        bo = int(b_obj.get("bo", 1))
        bt = (
            RDKitBondType.DOUBLE
            if bo == 2
            else (RDKitBondType.TRIPLE if bo == 3 else RDKitBondType.SINGLE)
        )
        mol._add_bond(RDBond(u, v, bt, aromatic=(b_i in arom_bonds)))

    mol._rings = rings
    if js_mol.has_coords():
        mb = js_mol.get_v3Kmolblock()
        pts = _parse_molblock_coords(mb, mol.GetNumAtoms())
        if pts is not None:
            c = Conformer(mol.GetNumAtoms())
            c._coords = pts
            mol.AddConformer(c, assignId=True)
    return mol


class RDMol:
    """RDKit-compatible molecule wrapper backed by RDKit.js WASM when available."""

    def __init__(self, other: RDMol | None = None) -> None:
        self._atoms: list[RDAtom] = []
        self._bonds: list[RDBond] = []
        self._adj: list[list[int]] = []
        self._atom_bonds: list[list[int]] = []
        self._conformers: list[Conformer] = []
        self._rings: list[tuple[int, ...]] = []
        self._smarts: str | None = None
        if other is not None:
            for a in other._atoms:
                na = RDAtom(a._z)
                na._chg = a._chg
                na._imp_hs = a._imp_hs
                na._aromatic = a._aromatic
                self._add_atom(na)
            for b in other._bonds:
                self._add_bond(RDBond(b._u, b._v, b._btype, b._aromatic))
            for c in other._conformers:
                nc = Conformer(len(self._atoms))
                nc._coords = c._coords.copy()
                self._conformers.append(nc)
            self._rings = list(other._rings)
            self._smarts = other._smarts

    def _add_atom(self, atom: RDAtom) -> int:
        idx = len(self._atoms)
        atom._idx = idx
        atom._mol = self
        self._atoms.append(atom)
        self._adj.append([])
        self._atom_bonds.append([])
        return idx

    def _add_bond(self, bond: RDBond) -> int:
        bi = len(self._bonds)
        bond._mol = self
        self._bonds.append(bond)
        self._adj[bond._u].append(bond._v)
        self._adj[bond._v].append(bond._u)
        self._atom_bonds[bond._u].append(bi)
        self._atom_bonds[bond._v].append(bi)
        return bi

    def GetNumAtoms(self) -> int:
        return len(self._atoms)

    def GetNumBonds(self) -> int:
        return len(self._bonds)

    def GetAtoms(self) -> list[RDAtom]:
        return list(self._atoms)

    def GetAtomWithIdx(self, idx: int) -> RDAtom:
        return self._atoms[int(idx)]

    def GetBonds(self) -> list[RDBond]:
        return list(self._bonds)

    def GetNumConformers(self) -> int:
        return len(self._conformers)

    def AddConformer(self, conf: Conformer, assignId: bool = True) -> int:
        self._conformers.append(conf)
        return len(self._conformers) - 1

    def GetConformer(self, idx: int = 0) -> Conformer:
        return self._conformers[int(idx)]

    def _sync_from_rdkit_js(self, *, sanitize: bool = True) -> bool:
        if _is_js_empty(_RDKIT_JS) or self.GetNumAtoms() == 0 or self.GetNumAtoms() > 300:
            self._estimate_implicit_hs_fallback()
            return True
        v3k = _mol_to_v3k(self)
        opts = json.dumps({"removeHs": False, "sanitize": sanitize})
        jm = _js_get_mol(v3k, opts)
        if jm is None:
            return False
        try:
            data = json.loads(jm.get_json())
            mdata = data["molecules"][0]
            atoms_j = mdata.get("atoms", [])
            if len(atoms_j) != len(self._atoms):
                return False
            for a, aj in zip(self._atoms, atoms_j, strict=True):
                a._chg = int(aj.get("chg", 0))
                a._imp_hs = int(aj.get("impHs", 0))
                a._aromatic = False
            arom_a: set[int] = set()
            arom_b: set[int] = set()
            rings: list[tuple[int, ...]] = []
            for ext in mdata.get("extensions", []):
                if ext.get("name") == "rdkitRepresentation":
                    arom_a.update(ext.get("aromaticAtoms", []))
                    arom_b.update(ext.get("aromaticBonds", []))
                    rings = [tuple(r) for r in ext.get("atomRings", [])]
            for ai in arom_a:
                if 0 <= ai < len(self._atoms):
                    self._atoms[ai]._aromatic = True
            bonds_j = mdata.get("bonds", [])
            if len(bonds_j) == len(self._bonds):
                for bi, (b, bj) in enumerate(zip(self._bonds, bonds_j, strict=True)):
                    bo = int(bj.get("bo", 1))
                    b._btype = (
                        RDKitBondType.DOUBLE
                        if bo == 2
                        else (RDKitBondType.TRIPLE if bo == 3 else RDKitBondType.SINGLE)
                    )
                    b._aromatic = bi in arom_b
            self._rings = rings
            return True
        finally:
            jm.delete()

    def _estimate_implicit_hs_fallback(self) -> None:
        """Pure-Python valence/H fallback when RDKit.js is unavailable (headless unit tests)."""
        std_val = {6: 4, 7: 3, 8: 2, 16: 2, 15: 3, 9: 1, 17: 1, 35: 1, 53: 1}
        for a in self._atoms:
            if a._z not in std_val:
                a._imp_hs = 0
                continue
            bo = 0
            for b in a.GetBonds():
                bo += (
                    2
                    if b._btype == RDKitBondType.DOUBLE
                    else (3 if b._btype == RDKitBondType.TRIPLE else 1)
                )
            tv = std_val[a._z] + (a._chg if a._z in (7, 8, 16) else -abs(a._chg))
            a._imp_hs = max(0, tv - bo)

    def UpdatePropertyCache(self, strict: bool = True) -> None:
        ok = self._sync_from_rdkit_js(sanitize=strict)
        if strict and not ok:
            raise ValueError("RDKit.js sanitization failed")

    def GetSubstructMatches(self, query: RDMol) -> tuple[tuple[int, ...], ...]:
        if query is None or query._smarts is None:
            return ()
        if _is_js_empty(_RDKIT_JS) or self.GetNumAtoms() == 0 or self.GetNumAtoms() > 300:
            return ()
        v3k = _mol_to_v3k(self)
        jm = _js_get_mol(v3k, json.dumps({"removeHs": False, "sanitize": True}))
        if jm is None:
            jm = _js_get_mol(v3k, json.dumps({"removeHs": False, "sanitize": False}))
        if jm is None:
            return ()
        qm = _js_get_qmol(query._smarts)
        if qm is None:
            jm.delete()
            return ()
        try:
            raw = jm.get_substruct_matches(qm)
            if _is_js_empty(raw):
                return ()
            parsed = json.loads(str(raw))
            if isinstance(parsed, dict):
                return (tuple(parsed.get("atoms", ())),) if parsed.get("atoms") else ()
            return tuple(tuple(m["atoms"]) for m in parsed if m.get("atoms"))
        except Exception:
            return ()
        finally:
            qm.delete()
            jm.delete()


class RWMol(RDMol):
    def AddAtom(self, atom: RDAtom) -> int:
        return self._add_atom(atom)

    def AddBond(self, u: int, v: int, btype: RDKitBondType = RDKitBondType.SINGLE) -> int:
        return self._add_bond(RDBond(u, v, btype, aromatic=(btype == RDKitBondType.AROMATIC)))

    def GetMol(self) -> RDMol:
        return RDMol(self)


def _rd_mol_from_smiles(smiles: str) -> RDMol | None:
    if not smiles:
        return None
    jm = _js_get_mol(smiles)
    if jm is None:
        return None
    try:
        return _mol_from_rdkit_json(jm)
    finally:
        jm.delete()


def _rd_mol_from_smarts(smarts: str) -> RDMol | None:
    if not smarts:
        return None
    m = RDMol()
    m._smarts = smarts
    return m


def _rd_sd_mol_supplier(
    path: str, *, removeHs: bool = True, sanitize: bool = True
) -> list[RDMol | None]:
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    blocks = [b.strip() for b in txt.split("$$$$") if b.strip()]
    out: list[RDMol | None] = []
    if _is_js_empty(_RDKIT_JS):
        return out
    opts = json.dumps({"removeHs": removeHs, "sanitize": sanitize})
    for blk in blocks:
        jm = _js_get_mol(blk + "\n", opts)
        if jm is None:
            out.append(None)
            continue
        try:
            out.append(_mol_from_rdkit_json(jm))
        finally:
            jm.delete()
    return out


def _rd_mol_from_mol2_file(
    path: str, *, removeHs: bool = True, sanitize: bool = True
) -> RDMol | None:
    """Minimal TRIPOS MOL2 parser converting into RDMol and syncing with RDKit.js."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    mode = ""
    rw = RWMol()
    coords: list[tuple[float, float, float]] = []
    id_map: dict[int, int] = {}
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("@<TRIPOS>"):
            mode = s[9:].upper()
            continue
        if mode == "ATOM":
            parts = s.split()
            if len(parts) < 6:
                continue
            aid = int(parts[0])
            el = parts[5].split(".")[0]
            if removeHs and el.upper() in ("H", "D", "T"):
                continue
            r_idx = rw.AddAtom(RDAtom(el))
            id_map[aid] = r_idx
            coords.append((float(parts[2]), float(parts[3]), float(parts[4])))
        elif mode == "BOND":
            parts = s.split()
            if len(parts) < 4:
                continue
            u, v = id_map.get(int(parts[1])), id_map.get(int(parts[2]))
            if u is None or v is None:
                continue
            bt_s = parts[3].lower()
            bt = (
                RDKitBondType.DOUBLE
                if bt_s == "2"
                else (
                    RDKitBondType.TRIPLE
                    if bt_s == "3"
                    else (RDKitBondType.AROMATIC if bt_s == "ar" else RDKitBondType.SINGLE)
                )
            )
            rw.AddBond(u, v, bt)
    if rw.GetNumAtoms() == 0:
        return None
    mol = rw.GetMol()
    c = Conformer(mol.GetNumAtoms())
    c._coords = np.asarray(coords, dtype=np.float64)
    mol.AddConformer(c, assignId=True)
    if sanitize:
        mol._sync_from_rdkit_js(sanitize=True)
    return mol


def _rd_remove_all_hs(mol: RDMol, *, sanitize: bool = True) -> RDMol:
    keep = [i for i, a in enumerate(mol._atoms) if a._z != 1]
    old_to_new = {o: n for n, o in enumerate(keep)}
    out = RDMol()
    for o in keep:
        a = mol._atoms[o]
        na = RDAtom(a._z)
        na._chg = a._chg
        na._imp_hs = a._imp_hs + sum(1 for nb in a.GetNeighbors() if nb._z == 1)
        na._aromatic = a._aromatic
        out._add_atom(na)
    for b in mol._bonds:
        nu, nv = old_to_new.get(b._u), old_to_new.get(b._v)
        if nu is not None and nv is not None:
            out._add_bond(RDBond(nu, nv, b._btype, b._aromatic))
    if mol._conformers:
        c = Conformer(len(keep))
        c._coords = mol._conformers[0]._coords[keep].copy()
        out.AddConformer(c, assignId=True)
    if sanitize:
        out._sync_from_rdkit_js(sanitize=True)
    return out


def _rd_kekulize(mol: RDMol, *, clearAromaticFlags: bool = False) -> None:
    mol._sync_from_rdkit_js(sanitize=True)
    if clearAromaticFlags:
        for a in mol._atoms:
            a._aromatic = False
        for b in mol._bonds:
            b._aromatic = False


def _rd_sanitize_mol(mol: RDMol, *, sanitizeOps: int = int(SanitizeFlags.SANITIZE_ALL)) -> None:
    strict = bool(sanitizeOps & int(SanitizeFlags.SANITIZE_PROPERTIES))
    ok = mol._sync_from_rdkit_js(sanitize=strict)
    if strict and not ok:
        raise ValueError("SanitizeMol failed")


def _rd_get_symm_sssr(mol: RDMol) -> list[tuple[int, ...]]:
    return list(mol._rings)


def _rd_assign_bond_orders_from_template(template: RDMol, mol: RDMol) -> RDMol:
    """Transfer bond orders, aromaticity, and formal charges from template onto mol by graph isomorphism."""
    t_heavy = _rd_remove_all_hs(template, sanitize=False)
    m_heavy = _rd_remove_all_hs(mol, sanitize=False)
    n = t_heavy.GetNumAtoms()
    if n != m_heavy.GetNumAtoms() or t_heavy.GetNumBonds() != m_heavy.GetNumBonds():
        raise ValueError("Template and target heavy-atom graphs differ in size")
    t_adj = [set(x) for x in t_heavy._adj]
    m_adj = [set(x) for x in m_heavy._adj]
    order = sorted(range(n), key=lambda i: (-len(t_adj[i]), t_heavy._atoms[i]._z))
    cands = [
        [
            j
            for j in range(n)
            if m_heavy._atoms[j]._z == t_heavy._atoms[i]._z and len(m_adj[j]) == len(t_adj[i])
        ]
        for i in range(n)
    ]
    mapping: dict[int, int] = {}
    used: set[int] = set()

    def _bt(pos: int) -> bool:
        if pos == n:
            return True
        u = order[pos]
        for v in cands[u]:
            if v in used:
                continue
            ok = True
            for nb in t_adj[u]:
                if nb in mapping and mapping[nb] not in m_adj[v]:
                    ok = False
                    break
            if not ok:
                continue
            mapping[u] = v
            used.add(v)
            if _bt(pos + 1):
                return True
            del mapping[u]
            used.remove(v)
        return False

    if not _bt(0):
        raise ValueError("No graph isomorphism found between SMILES template and ligand")

    out = RDMol(m_heavy)
    for ti, mi in mapping.items():
        out._atoms[mi]._chg = t_heavy._atoms[ti]._chg
        out._atoms[mi]._aromatic = t_heavy._atoms[ti]._aromatic
    t_bond_map: dict[tuple[int, int], RDBond] = {}
    for tb in t_heavy._bonds:
        lo, hi = (mapping[tb._u], mapping[tb._v])
        if lo > hi:
            lo, hi = hi, lo
        t_bond_map[(lo, hi)] = tb
    for mb in out._bonds:
        lo, hi = (mb._u, mb._v) if mb._u < mb._v else (mb._v, mb._u)
        tb = t_bond_map.get((lo, hi))
        if tb is not None:
            mb._btype = tb._btype
            mb._aromatic = tb._aromatic
    out._sync_from_rdkit_js(sanitize=True)
    return out


def _rd_coordgen_add_coords(mol: RDMol, *, use_coordgen: bool = True) -> None:
    if _is_js_empty(_RDKIT_JS) or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 300:
        raise RuntimeError("RDKit.js unavailable for 2D CoordGen")
    v3k = _mol_to_v3k(mol)
    jm = _js_get_mol(v3k, json.dumps({"removeHs": False, "sanitize": True}))
    if jm is None:
        jm = _js_get_mol(v3k, json.dumps({"removeHs": False, "sanitize": False}))
    if jm is None:
        raise RuntimeError("RDKit.js could not parse molecule for 2D coordinates")
    try:
        jm.set_new_coords(bool(use_coordgen))
        mb = str(jm.get_v3Kmolblock())
        pts = _parse_molblock_coords(mb, mol.GetNumAtoms())
        if pts is None or not np.all(np.isfinite(pts)):
            raise RuntimeError("RDKit.js returned invalid 2D coordinates")
        c = Conformer(mol.GetNumAtoms())
        c._coords = pts
        mol._conformers = [c]
    finally:
        jm.delete()


_PREFER_COORDGEN = True


def _rd_compute_2d_coords(mol: RDMol, *, clearConfs: bool = True) -> None:
    _rd_coordgen_add_coords(mol, use_coordgen=_PREFER_COORDGEN)


class BlockLogs:
    def __enter__(self) -> BlockLogs:
        return self

    def __exit__(self, *args: Any) -> bool:
        return False


# ---------------------------------------------------------------------------
# 4. Install all shims cleanly into sys.modules
# ---------------------------------------------------------------------------


def install_shims() -> None:
    """Register biotite, hydride, and rdkit shims into sys.modules for Pyodide."""
    m_bio = types.ModuleType("biotite")
    m_struc = types.ModuleType("biotite.structure")
    m_info = types.ModuleType("biotite.structure.info")
    m_io = types.ModuleType("biotite.structure.io")
    m_pdb = types.ModuleType("biotite.structure.io.pdb")
    m_pdbx = types.ModuleType("biotite.structure.io.pdbx")

    m_struc.BondType = BondType  # type: ignore[attr-defined]
    m_struc.BondList = BondList  # type: ignore[attr-defined]
    m_struc.AtomArray = AtomArray  # type: ignore[attr-defined]
    m_struc.AtomArrayStack = AtomArrayStack  # type: ignore[attr-defined]
    m_struc.connect_via_residue_names = connect_via_residue_names  # type: ignore[attr-defined]
    m_struc.sasa = sasa  # type: ignore[attr-defined]

    m_info.residue = _info_residue  # type: ignore[attr-defined]
    m_info.one_letter_code = _info_one_letter_code  # type: ignore[attr-defined]

    m_pdb.PDBFile = PDBFile  # type: ignore[attr-defined]
    m_pdb.get_structure = _pdb_get_structure  # type: ignore[attr-defined]
    m_pdb.get_assembly = _pdb_get_assembly  # type: ignore[attr-defined]

    m_pdbx.CIFFile = CIFFile  # type: ignore[attr-defined]
    m_pdbx.BinaryCIFFile = BinaryCIFFile  # type: ignore[attr-defined]
    m_pdbx.CIFBlock = CIFBlock  # type: ignore[attr-defined]
    m_pdbx.get_structure = _cif_get_structure  # type: ignore[attr-defined]
    m_pdbx.get_assembly = _cif_get_assembly  # type: ignore[attr-defined]

    m_io.pdb = m_pdb  # type: ignore[attr-defined]
    m_io.pdbx = m_pdbx  # type: ignore[attr-defined]
    m_struc.info = m_info  # type: ignore[attr-defined]
    m_struc.io = m_io  # type: ignore[attr-defined]
    m_bio.structure = m_struc  # type: ignore[attr-defined]

    m_hyd = types.ModuleType("hydride")
    m_hyd.add_hydrogen = _hydride_add_hydrogen  # type: ignore[attr-defined]

    m_rd = types.ModuleType("rdkit")
    m_rdbase = types.ModuleType("rdkit.rdBase")
    m_chem = types.ModuleType("rdkit.Chem")
    m_allchem = types.ModuleType("rdkit.Chem.AllChem")
    m_cg = types.ModuleType("rdkit.Chem.rdCoordGen")
    m_dep = types.ModuleType("rdkit.Chem.rdDepictor")

    m_rdbase.BlockLogs = BlockLogs  # type: ignore[attr-defined]

    m_chem.BondType = RDKitBondType  # type: ignore[attr-defined]
    m_chem.HybridizationType = HybridizationType  # type: ignore[attr-defined]
    m_chem.SanitizeFlags = SanitizeFlags  # type: ignore[attr-defined]
    m_chem.Atom = RDAtom  # type: ignore[attr-defined]
    m_chem.Bond = RDBond  # type: ignore[attr-defined]
    m_chem.Conformer = Conformer  # type: ignore[attr-defined]
    m_chem.Mol = RDMol  # type: ignore[attr-defined]
    m_chem.RWMol = RWMol  # type: ignore[attr-defined]
    m_chem.MolFromSmiles = _rd_mol_from_smiles  # type: ignore[attr-defined]
    m_chem.MolFromSmarts = _rd_mol_from_smarts  # type: ignore[attr-defined]
    m_chem.SDMolSupplier = _rd_sd_mol_supplier  # type: ignore[attr-defined]
    m_chem.MolFromMol2File = _rd_mol_from_mol2_file  # type: ignore[attr-defined]
    m_chem.RemoveAllHs = _rd_remove_all_hs  # type: ignore[attr-defined]
    m_chem.Kekulize = _rd_kekulize  # type: ignore[attr-defined]
    m_chem.SanitizeMol = _rd_sanitize_mol  # type: ignore[attr-defined]
    m_chem.GetSymmSSSR = _rd_get_symm_sssr  # type: ignore[attr-defined]

    m_allchem.AssignBondOrdersFromTemplate = _rd_assign_bond_orders_from_template  # type: ignore[attr-defined]
    m_cg.AddCoords = _rd_coordgen_add_coords  # type: ignore[attr-defined]
    m_dep.Compute2DCoords = _rd_compute_2d_coords  # type: ignore[attr-defined]
    m_dep.GetPreferCoordGen = lambda: _PREFER_COORDGEN  # type: ignore[attr-defined]
    m_dep.SetPreferCoordGen = lambda v: globals().update(_PREFER_COORDGEN=bool(v))  # type: ignore[attr-defined]

    m_chem.AllChem = m_allchem  # type: ignore[attr-defined]
    m_chem.rdCoordGen = m_cg  # type: ignore[attr-defined]
    m_chem.rdDepictor = m_dep  # type: ignore[attr-defined]
    m_rd.Chem = m_chem  # type: ignore[attr-defined]
    m_rd.rdBase = m_rdbase  # type: ignore[attr-defined]

    for name, mod in [
        ("biotite", m_bio),
        ("biotite.structure", m_struc),
        ("biotite.structure.info", m_info),
        ("biotite.structure.io", m_io),
        ("biotite.structure.io.pdb", m_pdb),
        ("biotite.structure.io.pdbx", m_pdbx),
        ("hydride", m_hyd),
        ("rdkit", m_rd),
        ("rdkit.rdBase", m_rdbase),
        ("rdkit.Chem", m_chem),
        ("rdkit.Chem.AllChem", m_allchem),
        ("rdkit.Chem.rdCoordGen", m_cg),
        ("rdkit.Chem.rdDepictor", m_dep),
    ]:
        sys.modules[name] = mod
