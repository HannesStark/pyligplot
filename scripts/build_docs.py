#!/usr/bin/env python3
"""Build the static GitHub Pages website into docs/ directly from web/ and src/pyligplot/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import biotite.structure.info as info

ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = ROOT / "src" / "pyligplot"
WEB_DIR = ROOT / "web"
DOCS_DIR = ROOT / "docs"

# Core CCD residues baked directly into docs/py/ccd_builtin.json for zero-latency offline support;
# any other PDB ligand CCD is fetched on demand from RCSB (https://files.rcsb.org/ligands/download/<RES>.cif).
BUILTIN_CCD_RESIDUES = sorted(
    {
        # 20 standard amino acids + protonation aliases + selenocysteine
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
        # Canonical DNA & RNA nucleotides
        "DA",
        "DC",
        "DG",
        "DT",
        "A",
        "C",
        "G",
        "U",
        # Common modified polymer residues & caps
        "ACE",
        "NME",
        "NH2",
        "FOR",
        "MSE",
        "SEP",
        "TPO",
        "PTR",
        "KCX",
        "CSO",
        "HYP",
        "MLY",
        "ALY",
        "PSU",
        "5MC",
        # Water, common buffers, ions, glycans, cofactors, and classic example ligands
        "HOH",
        "DOD",
        "SO4",
        "PO4",
        "GOL",
        "EDO",
        "DMS",
        "ACT",
        "CIT",
        "TRS",
        "MES",
        "PEG",
        "MPD",
        "HEM",
        "HEC",
        "CLA",
        "FAD",
        "FMN",
        "NAD",
        "NAP",
        "NDP",
        "ATP",
        "ADP",
        "AMP",
        "ANP",
        "GTP",
        "GDP",
        "GMP",
        "COA",
        "ACO",
        "SAM",
        "SAH",
        "PLP",
        "TPP",
        "BTN",
        "PCP",
        "STI",
        "AQ4",
        "NAG",
        "NDG",
        "MAN",
        "BMA",
        "FUC",
        "GAL",
        "GLC",
        "SIA",
        "SF4",
        "FES",
        "F3S",
        "MG",
        "ZN",
        "CA",
        "FE",
        "MN",
        "CU",
        "NI",
        "CO",
        "NA",
        "K",
        "CL",
    }
)


def build_ccd_builtin() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for rn in BUILTIN_CCD_RESIDUES:
        try:
            res = info.residue(rn)
        except Exception:
            continue
        atoms_map = {
            str(an).strip(): str(el).strip().upper()
            for an, el in zip(res.atom_name, res.element, strict=True)
        }
        bonds_list: list[list[object]] = []
        if res.bonds is not None:
            names = [str(an).strip() for an in res.atom_name]
            for row in res.bonds.as_array():
                i, j, bt = int(row[0]), int(row[1]), int(row[2])
                bonds_list.append([names[i], names[j], bt])
        out[rn] = {"atoms": atoms_map, "bonds": bonds_list}
    return out


def main() -> None:
    if DOCS_DIR.exists():
        shutil.rmtree(DOCS_DIR)
    (DOCS_DIR / "py" / "pyligplot").mkdir(parents=True, exist_ok=True)

    # 1. Copy static web frontend files
    for fname in ("index.html", "style.css", "app.js", "worker.js"):
        src = WEB_DIR / fname
        if src.exists():
            shutil.copy2(src, DOCS_DIR / fname)

    # 2. Copy browser shims + exact pyligplot Python package modules
    shutil.copy2(WEB_DIR / "pyligplot_web_shims.py", DOCS_DIR / "py" / "pyligplot_web_shims.py")
    py_files: list[str] = []
    for p in sorted(SRC_PKG.glob("*.py")):
        shutil.copy2(p, DOCS_DIR / "py" / "pyligplot" / p.name)
        py_files.append(p.name)

    # 3. Generate compact manifest & built-in CCD JSON
    (DOCS_DIR / "py" / "manifest.json").write_text(
        json.dumps({"modules": py_files}, indent=2) + "\n", encoding="utf-8"
    )
    ccd = build_ccd_builtin()
    (DOCS_DIR / "py" / "ccd_builtin.json").write_text(
        json.dumps(ccd, separators=(",", ":")), encoding="utf-8"
    )

    # 4. Prevent Jekyll from ignoring underscore files on GitHub Pages
    (DOCS_DIR / ".nojekyll").write_text("", encoding="utf-8")

    ccd_kb = (DOCS_DIR / "py" / "ccd_builtin.json").stat().st_size / 1024
    print(
        f"Built {DOCS_DIR} ({len(py_files)} pyligplot modules, {len(ccd)} CCD entries = {ccd_kb:.1f} KiB)"
    )


if __name__ == "__main__":
    main()
