# pyligplot

Permissive, pure-Python replacement for **LigPlot+** supporting **LIGPLOT** (protein-ligand 2D), **DIMPLOT** (protein-protein, domain-domain, and protein-nucleic acid 2D), and **Antibody mode** (Fab, VHH nanobody, and scFv CDR loop coloring), with native DSC Level-2 PostScript (`.ps`), Encapsulated PostScript (`.eps`), editable SVG (`.svg`), PDF (`.pdf`), PNG (`.png`), and machine-readable contact tables (`.tsv`).

**Live browser web app (runs 100% locally via Pyodide + RDKit.js WebAssembly; uploaded files never leave your browser):** [https://hannesstark.github.io/pyligplot/](https://hannesstark.github.io/pyligplot/)

## Features

1. **LIGPLOT (protein-ligand 2D)**
   - Atom-level 2D ligand depiction (RDKit CoordGen aligned orthogonally to the 3D PCA pocket plane, with automatic cyclic-peptide and metalloporphyrin/Fe-S cluster flattening).
   - Atom-level hydrogen-bonded, salt-bridged, covalent, disulfide, and metal-coordinated pocket residues with explicit atom names and HBPLUS-style distance labels.
   - Spoked hydrophobic eyelash arcs for non-bonded contacts plus rim hydrophobic spoke ticks on explicit ligand and residue atoms.
   - Bridging water networks, multi-chain pockets, multi-residue covalent/peptidic/glycan ligands, docked external ligands (`--ligand-file` for `.sdf`, `.mol`, `.mol2`, `.pdb`), and explicit bond-order override (`--smiles`).
   - Optional NACCESS-style Shrake-Rupley relative solvent accessibility (RSA) shading halos (`--sasa`).

2. **DIMPLOT (protein-protein, domain-domain, and protein-nucleic acid 2D)**
   - Split-interface diagrams across chains (`--domain1 A --domain2 C`), multi-chain domains (including unified dsDNA/dsRNA duplexes such as `A,B`), or multi-range intra-chain domains (`1-136:A,338-371:A`, supporting negative residue numbers and insertion codes).
   - Optional monotonic sequence ordering (`--sequence-order`), `landscape` or `portrait` orientation, and automatic balanced multi-row splitting (`--max-per-row`) with repeated bridging-residue markers (`*`) and zero cross-row interaction slashes.

3. **Antibody mode (Fab, VHH nanobody, scFv)**
   - Automatic detection of heavy (`H`), light (`L`), single-domain camelid/shark nanobody (`VHH`), and single-chain Fv (`scFv`) chains alongside all contacting antigen chains.
   - Sequence-anchored CDR loop classification (`H1`–`H3`, `L1`–`L3`, `FR`) and real scheme numbering for **Kabat**, **Chothia**, **IMGT**, and **North** (Aho/North), plus `--pre-numbered` support for pre-numbered structures.
   - Color-coded CDR loop atoms, residue labels, and horizontal/vertical loop brackets.

4. **Output formats and themes**
   - Native zero-dependency DSC Level-2 PostScript (`.ps` with exact `setpagedevice` bounding box) and strict EPSF-3.0 (`.eps`), editable vector `.svg`, `.pdf`, and high-DPI `.png`.
   - Two built-in themes: `modern` (default, crisp high-contrast palette) and `classic` (traditional LigPlot+ colors).

## Key Improvements Over Classic LigPlot+

- **Accurate CDR-H3 and CDR-L2/H2 boundaries:** Sequence-anchored CDR detection fixes classic LigPlot+ pre-numbered misassignments (for example, Bevacizumab `1BJ1` CDR-H3 `Tyr103`–`Trp108`, disordered FR4 nanobodies like `7C8W`, and variable-length lambda L2 loops) and excludes crystallization ions (`SO4`, `PO4`, `GOL`) from antibody chains.
- **Full mmCIF, BinaryCIF, PDB, and biological assembly support:** Handles multi-character chain IDs, negative residue numbers, insertion codes, mixed `ATOM`/`HETATM` altloc microheterogeneity (such as `SER`/`SEP` and `MET`/`MSE`), coordinate-only PDBs missing element columns, and `--assembly` expansion without residue-ID collisions.
- **Improved chemistry and hydrogen placement:** Local Hydride protonation preserves multi-hydrogen donors (`-NH2`, `-NH3+`, `R2NH2+`), maintains planar `sp2` peptide and side-chain amides (`ASN`, `GLN`, `ARG`, `--smiles` amides), respects deposited explicit-H tautomer states (such as neutral `HID`), types modified polymer residues (`KCX`, `SEP`, `TPO`, `PTR`, `PSU`, `5MC`) via RDKit, and avoids phantom salt bridges on neutral dipoles (nitro, azide, N-oxide) or broken missing-loop backbones.
- **Clean multi-row and metalloporphyrin layouts:** Seats porphyrin/cluster metals (`HEM`, `CLA`, `SF4`) at their coordinated ring center instead of ejecting them outside the macrocycle, and eliminates cross-row interaction slashes across multi-row DIMPLOT and Antibody strips.

## Installation

Install directly from GitHub with `uv` or `pip` (requires Python 3.11+):

```bash
uv pip install "git+https://github.com/HannesStark/pyligplot.git"
# or
pip install "git+https://github.com/HannesStark/pyligplot.git"
```

For local development and running the test suite:

```bash
git clone https://github.com/HannesStark/pyligplot.git
cd pyligplot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

## CLI Usage

Inspect chains and discovered ligands in a structure:

```bash
pyligplot list 1A95.cif.gz
```

Generate a **LIGPLOT** diagram with SASA halos in PostScript, SVG, and PNG:

```bash
pyligplot ligplot 1A95.cif.gz \
  --ligand PCP --chain B --res-id 301 \
  --sasa --theme modern \
  -o 1a95.ps -o 1a95.svg -o 1a95.png \
  --contacts-tsv 1a95_contacts.tsv
```

Generate a **LIGPLOT** diagram for a docked external ligand with explicit SMILES bond orders:

```bash
pyligplot ligplot receptor.pdb \
  --ligand-file docked_pose.sdf \
  --smiles "c1ccccc1O" \
  -o pose.svg -o pose.ps
```

Generate a multi-row **DIMPLOT** diagram (landscape or portrait, chain-chain or multi-range domain-domain):

```bash
# Chain A vs Chain C (auto multi-row split)
pyligplot dimplot 4EPE.cif.gz -1 A -2 C --max-per-row 10 -o 4epe.ps -o 4epe.svg

# Intra-chain multi-range domain-domain in portrait sequence order
pyligplot dimplot 4EPE.cif.gz \
  -1 "1-136:A,338-371:A" -2 "137-337:A" \
  --orientation portrait --sequence-order \
  -o 4epe_domains.svg
```

Generate an **Antibody** diagram with CDR loop coloring (Kabat, Chothia, IMGT, or North):

```bash
# Auto-detect Fab (H+L), VHH nanobody, or scFv and contacting antigen chains
pyligplot antibody 1BJ1.cif.gz --scheme imgt -o 1bj1_imgt.ps -o 1bj1_imgt.svg

# Explicit chains and portrait layout
pyligplot antibody 1BJ1.cif.gz -H H -L L -A W --scheme kabat --orientation portrait -o 1bj1_port.svg
```

## Python API

```python
from pyligplot import ContactParams, antibody, dimplot, ligplot, list_ligands

# 1. Discover ligands
ligands = list_ligands("1A95.cif.gz")

# 2. LIGPLOT
res_lig = ligplot(
    "1A95.cif.gz",
    ["1a95.ps", "1a95.svg", "1a95.png"],
    ligand="PCP",
    chain="B",
    res_id=301,
    sasa=True,
    theme="modern",
    contacts_tsv="1a95.tsv",
)

# 3. DIMPLOT
res_dim = dimplot(
    "4EPE.cif.gz",
    "A",
    "C",
    ["4epe.ps", "4epe.svg"],
    max_per_row=10,
    orientation="landscape",
)

# 4. Antibody mode
res_ab = antibody(
    "1BJ1.cif.gz",
    ["1bj1.ps", "1bj1.svg"],
    scheme="kabat",
    params=ContactParams(include_waters=True),
)
```

## 1,000-PDB Edge-Case Benchmark

`pyligplot` was tested end-to-end across **1,000 diverse edge-case PDB structures** spanning classic LigPlot+ manual complexes, metalloproteins/metalloporphyrins, covalent and peptidic/glycan ligands, multi-chain pockets, neutron/cryo-EM structures, protein-protein and protein-DNA/RNA DIMPLOT interfaces, and 200 antibody complexes (Fab, VHH nanobodies, scFv, and anti-hapten complexes). Each structure generated `.ps`, `.svg`, and `.png` outputs that were automatically validated for format integrity, non-blank rendering, cross-row slashes, and geometric overlap metrics, alongside visual inspection of contact sheets across three hardening passes:

| Metric (1,000 PDB edge cases) | Run 1 (Initial) | Run 2 (Edge-Case Fixes) | Run 3 (Post Deep Review Pass 2) |
| --- | ---: | ---: | ---: |
| Completed without error (`ok`) | 1000 / 1000 | 1000 / 1000 | **1000 / 1000** |
| Valid `.ps`, `.svg`, `.png` outputs | 1000 / 1000 | 1000 / 1000 | **1000 / 1000** |
| Zero cross-row interaction slashes | 1000 / 1000 | 1000 / 1000 | **1000 / 1000** |
| Zero hard atom overlaps | 929 / 1000 | 971 / 1000 | **971 / 1000 (97.1%)** |
| Zero arc-atom overlaps | 982 / 1000 | 994 / 1000 | **994 / 1000 (99.4%)** |
| Zero label overlaps | 666 / 1000 | 858 / 1000 | **928 / 1000 (92.8%)** |
| Antibody auto-detection (198 true Ab-protein complexes) | 191 / 198 | 198 / 198 | **198 / 198 (100%)** |
| Wall time on 32 CPUs (mean / max per PDB) | 77.3s (2.26s / 17.35s) | 85.9s (2.41s / 17.90s) | **84.7s (2.34s / 17.11s)** |

The 2 remaining antibody-bucket entries (`1P4I`, `2CJU`) are hapten-only antibodies with no protein antigen chain and fall back cleanly to DIMPLOT/LIGPLOT.

## License and Dependency Transparency

`pyligplot` itself is released under the **MIT License** ([LICENSE](LICENSE)). All direct runtime dependencies are permissive open-source packages (no PLIP, no Gemmi, no ProLIF, no Cairo, and no academic-only LigPlot+/HBPLUS/NACCESS binaries):

| Package | Role | License |
| --- | --- | --- |
| `biotite>=1.0` | mmCIF/BinaryCIF/PDB parsing, CCD bond lookup, Shrake-Rupley SASA | BSD-3-Clause |
| `hydride>=1.2` | Local hydrogen placement | BSD-3-Clause |
| `rdkit>=2024.3` | Chemical perception, SMILES templates, 2D CoordGen depiction | BSD-3-Clause |
| `numpy>=1.26` | Geometry and array operations | BSD-3-Clause |
| `scipy>=1.12` | KD-tree spatial indexing and optimization | BSD-3-Clause |
| `matplotlib>=3.8` | PDF and PNG export backend | PSF / Matplotlib |

**Transitive dependency note:** `biotite>=1.0` depends transitively on `biotraj` (LGPL-2.1, used only for trajectory file I/O, which `pyligplot` does not invoke), and standard PyPI `scipy` Linux wheels bundle GCC `libquadmath` (LGPL-2.1 with GCC runtime library exception).
