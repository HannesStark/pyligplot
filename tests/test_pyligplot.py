"""End-to-end integration and edge-case regression tests for pyligplot."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from pyligplot import ContactParams, antibody, dimplot, ligplot, list_ligands
from pyligplot.antibody import annotate_antibody_chain
from pyligplot.cli import main as cli_main
from pyligplot.models import ResidueKey
from pyligplot.structure import load_structure, parse_domain_spec

REF_PDBS = Path("/tmp/pyligplot-docs-ref/pdbs")


def _write_synthetic_pdb(tmp_path: Path, name: str, lines: list[str]) -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\nEND\n", encoding="utf-8")
    return p


def _assert_valid_outputs(paths: list[Path]) -> None:
    for p in paths:
        assert p.exists() and p.stat().st_size > 100, f"Empty or missing output: {p}"
        ext = p.suffix.lower()
        data = p.read_bytes()
        if ext == ".ps":
            txt = data.decode("ascii")
            assert txt.startswith("%!PS-Adobe-3.0")
            assert "%%BoundingBox:" in txt
            assert "setpagedevice" in txt
            assert "showpage" in txt
            assert txt.strip().endswith("%%EOF")
        elif ext == ".eps":
            txt = data.decode("ascii")
            assert txt.startswith("%!PS-Adobe-3.0 EPSF-3.0")
            assert "%%BoundingBox:" in txt
            assert "setpagedevice" not in txt
            assert "showpage" not in txt
            assert txt.strip().endswith("%%EOF")
        elif ext == ".svg":
            root = ET.fromstring(data.decode("utf-8"))
            assert root.tag.endswith("svg")
        elif ext == ".png":
            assert data[:8] == b"\x89PNG\r\n\x1a\n"
        elif ext == ".pdf":
            assert data[:5] == b"%PDF-"


@pytest.mark.skipif(not (REF_PDBS / "1A95.cif.gz").exists(), reason="Reference PDB 1A95 not staged")
def test_1a95_ligplot_exact_hbonds_metals_hydrophobic_and_sasa(tmp_path: Path) -> None:
    outs = [
        tmp_path / "1a95.ps",
        tmp_path / "1a95.svg",
        tmp_path / "1a95.pdf",
        tmp_path / "1a95.png",
    ]
    tsv = tmp_path / "1a95.tsv"
    res = ligplot(
        REF_PDBS / "1A95.cif.gz",
        outs,
        ligand="PCP",
        chain="B",
        res_id=301,
        sasa=True,
        theme="classic",
        params=ContactParams(include_waters=False),
        contacts_tsv=tsv,
    )
    _assert_valid_outputs(outs)
    assert tsv.exists() and "hbond" in tsv.read_text(encoding="utf-8")

    # Verify exact LigPlot+ manual H-bond partner set and metal coordination
    hb_partners = {h.residue_b.label() for h in res.contacts.hbonds}
    expected_hb = {
        "Arg37(B)",
        "Gly38(B)",
        "Arg69(B)",
        "Asp88(B)",
        "Asp89(B)",
        "Asp92(B)",
        "Thr93(B)",
        "Gly94(B)",
        "Thr96(B)",
    }
    assert expected_hb.issubset(hb_partners)
    assert len(res.contacts.metal_bonds) >= 4
    assert len(res.scene.sasa_halos) > 0
    assert res.scene.metrics.hard_atom_overlaps == 0
    assert res.scene.metrics.arc_atom_overlaps == 0
    assert res.scene.metrics.label_overlaps == 0


@pytest.mark.skipif(not (REF_PDBS / "3TMN.cif.gz").exists(), reason="Reference PDB 3TMN not staged")
def test_3tmn_hetero_dipeptide_no_fake_polymer_bond(tmp_path: Path) -> None:
    out = tmp_path / "3tmn.svg"
    res = ligplot(
        REF_PDBS / "3TMN.cif.gz",
        out,
        ligand="VAL",
        chain="E",
        res_id=317,
        params=ContactParams(include_waters=False),
    )
    _assert_valid_outputs([out])
    # Must unify Val317-Trp318 dipeptide AND catch Val317 N -- Asn112 OD1 (2.81 A)
    hb_pairs = {
        (h.residue_a.res_name, h.atom_name_a, h.residue_b.label(), h.atom_name_b)
        for h in res.contacts.hbonds
    }
    assert ("VAL", "N", "Asn112(E)", "OD1") in hb_pairs
    assert ("VAL", "N", "Ala113(E)", "O") in hb_pairs
    assert ("TRP", "NE1", "Asn111(E)", "O") in hb_pairs
    assert len(res.contacts.covalent_bonds) == 0  # No fake 25 A bond to Leu316(E)


@pytest.mark.skipif(not (REF_PDBS / "4EPE.cif.gz").exists(), reason="Reference PDB 4EPE not staged")
def test_4epe_dimplot_multirow_and_portrait(tmp_path: Path) -> None:
    outs = [tmp_path / "4epe_land.ps", tmp_path / "4epe_land.svg"]
    res = dimplot(
        REF_PDBS / "4EPE.cif.gz",
        "A",
        "C",
        outs,
        max_per_row=10,
        orientation="landscape",
        params=ContactParams(include_waters=False),
    )
    _assert_valid_outputs(outs)
    assert res.scene.metrics.n_rows >= 2
    assert res.scene.metrics.n_hbonds >= 10
    assert res.scene.metrics.hard_atom_overlaps == 0

    out_p = tmp_path / "4epe_port.svg"
    res_p = dimplot(
        REF_PDBS / "4EPE.cif.gz",
        "A",
        "C",
        out_p,
        max_per_row=10,
        orientation="portrait",
        sequence_order=True,
        params=ContactParams(include_waters=False),
    )
    _assert_valid_outputs([out_p])
    assert res_p.scene.metrics.n_rows >= 2


@pytest.mark.skipif(not (REF_PDBS / "1BJ1.cif.gz").exists(), reason="Reference PDB 1BJ1 not staged")
def test_1bj1_antibody_kabat_and_schemes_fix_ligplot_bugs(tmp_path: Path) -> None:
    for scheme in ("kabat", "chothia", "imgt", "north"):
        out = tmp_path / f"1bj1_{scheme}.svg"
        res = antibody(
            REF_PDBS / "1BJ1.cif.gz",
            out,
            heavy="H",
            light="L",
            antigen="W",
            scheme=scheme,  # type: ignore[arg-type]
            params=ContactParams(include_waters=False),
        )
        _assert_valid_outputs([out])
        assert res.cdr_annotations is not None
        h_ann = next(a for a in res.cdr_annotations if a.chain_id == "H")
        # Bevacizumab CDR-H3 includes Tyr103..Trp108 (LigPlot+ wrongly marked them FR!)
        h3_ids = {rk.res_id for rk, lp in h_ann.residue_to_loop.items() if lp == "H3"}
        assert {99, 100, 101, 102, 103, 104, 106, 108}.issubset(h3_ids)
        # Crystallization SO4 must NOT leak onto the antibody chain
        all_labels = {lb.text for lb in res.scene.labels}
        assert not any("So4" in lb or "SO4" in lb for lb in all_labels)
        assert res.scene.metrics.hard_atom_overlaps == 0


def test_multichain_pocket_altloc_and_buffer_filtering(tmp_path: Path) -> None:
    # Synthetic dimer (chains A & B) sharing one organic ligand LIG, plus a bystander CL ion
    # and a residue with inconsistent altloc A (occ 0.7) vs altloc B (occ 0.3)
    pdb = _write_synthetic_pdb(
        tmp_path,
        "multichain_altloc.pdb",
        [
            "ATOM      1  N   SER A  10      0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  SER A  10      1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   SER A  10      2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   SER A  10      1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB ASER A  10      2.000  -0.750   1.200  0.70 20.00           C",
            "ATOM      6  OG ASER A  10      3.400  -0.750   1.200  0.70 20.00           O",
            "ATOM      7  CB BSER A  10      2.000  -0.750  -1.200  0.30 20.00           C",
            "ATOM      8  OG BSER A  10      3.400  -0.750  -1.200  0.30 20.00           O",
            "ATOM      9  N   GLY B  20      8.900  -0.750   1.200  1.00 20.00           N",
            "ATOM     10  CA  GLY B  20     10.350  -0.750   1.200  1.00 20.00           C",
            "ATOM     11  C   GLY B  20     10.900   0.650   1.200  1.00 20.00           C",
            "ATOM     12  O   GLY B  20     10.200   1.650   1.200  1.00 20.00           O",
            "HETATM   13  O1  LIG Z 100      6.150  -0.750   1.200  1.00 20.00           O",
            "HETATM   14  C1  LIG Z 100      6.150   0.500   1.200  1.00 20.00           C",
            "HETATM   15  C2  LIG Z 100      7.400   1.200   1.200  1.00 20.00           C",
            "HETATM   16  C3  LIG Z 100      4.900   1.200   1.200  1.00 20.00           C",
            "HETATM   17  C4  LIG Z 100      4.900   2.600   1.200  1.00 20.00           C",
            "HETATM   18  C5  LIG Z 100      6.150   3.300   1.200  1.00 20.00           C",
            "HETATM   19 CL   CL  A 500      5.000  -3.000   1.200  1.00 20.00          CL",
        ],
    )
    cands = list_ligands(pdb, include_buffers=False)
    assert len(cands) == 1 and cands[0].primary.res_name == "LIG"

    out = tmp_path / "mc.svg"
    res = ligplot(pdb, out, params=ContactParams(use_hydride=False, include_waters=False))
    _assert_valid_outputs([out])
    # Both chain A (Ser10 OG altloc A only) AND chain B (Gly20 N) must be in the pocket!
    hb_chains = {h.residue_b.chain_id for h in res.contacts.hbonds}
    assert hb_chains == {"A", "B"}
    # Altloc B atoms must have been excluded cleanly (Ser10 should have 6 heavy atoms, not 8)
    ser_key = ResidueKey("A", 10, "", "SER")
    assert len(res.structure.residue_to_indices[ser_key]) == 6


def test_external_sdf_docked_ligand_and_cli(tmp_path: Path) -> None:
    rec = _write_synthetic_pdb(
        tmp_path,
        "receptor.pdb",
        [
            "ATOM      1  N   ASP A  -5      0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ASP A  -5      1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ASP A  -5      2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ASP A  -5      1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB  ASP A  -5      2.000  -0.750   1.200  1.00 20.00           C",
            "ATOM      6  CG  ASP A  -5      3.500  -0.750   1.200  1.00 20.00           C",
            "ATOM      7  OD1 ASP A  -5      4.100   0.350   1.200  1.00 20.00           O",
            "ATOM      8  OD2 ASP A  -5      4.100  -1.850   1.200  1.00 20.00           O",
        ],
    )
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    conf = mol.GetConformer()
    # Position phenolic oxygen 2.8 A away from Asp(-5) OD1
    o_idx = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
    o_pos = conf.GetAtomPosition(o_idx)
    shift = (6.90 - o_pos.x, 0.35 - o_pos.y, 1.20 - o_pos.z)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + shift[0], p.y + shift[1], p.z + shift[2]))
    sdf = tmp_path / "pose.sdf"
    w = Chem.SDWriter(str(sdf))
    w.write(mol)
    w.close()

    out_ps = tmp_path / "docked.ps"
    out_svg = tmp_path / "docked.svg"
    rc = cli_main(
        [
            "ligplot",
            str(rec),
            "--ligand-file",
            str(sdf),
            "-o",
            str(out_ps),
            "-o",
            str(out_svg),
            "--json",
        ]
    )
    assert rc == 0
    _assert_valid_outputs([out_ps, out_svg])


def test_parse_domain_spec_multirange_and_negative_resids(tmp_path: Path) -> None:
    pdb = _write_synthetic_pdb(
        tmp_path,
        "neg.pdb",
        [
            "ATOM      1  N   ALA A  -2      0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ALA A  -2      1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ALA A  -2      2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  N   ALA A   5      5.000   0.000   0.000  1.00 20.00           N",
            "ATOM      5  CA  ALA A   5      6.458   0.000   0.000  1.00 20.00           C",
            "ATOM      6  C   ALA A   5      7.009   1.420   0.000  1.00 20.00           C",
            "ATOM      7  N   ALA A  20     10.000   0.000   0.000  1.00 20.00           N",
            "ATOM      8  CA  ALA A  20     11.458   0.000   0.000  1.00 20.00           C",
            "ATOM      9  C   ALA A  20     12.009   1.420   0.000  1.00 20.00           C",
        ],
    )
    st = load_structure(pdb)
    sel = parse_domain_spec(st, "-2-5:A,20-20:A")
    assert [r.res_id for r in sel] == [-2, 5, 20]


def test_scfv_and_vhh_antibody_annotation(tmp_path: Path) -> None:
    # Real camelid VHH sequence (contains EREF FR2 hallmark + Cys22/Trp36/Cys96/WGQG)
    vhh_seq = "QVQLQESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRRGYYGSGSYDYWGQGTQVTVSS"
    aa1_to_3 = {
        "A": "ALA",
        "R": "ARG",
        "N": "ASN",
        "D": "ASP",
        "C": "CYS",
        "Q": "GLN",
        "E": "GLU",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "L": "LEU",
        "K": "LYS",
        "M": "MET",
        "F": "PHE",
        "P": "PRO",
        "S": "SER",
        "T": "THR",
        "W": "TRP",
        "Y": "TYR",
        "V": "VAL",
    }
    lines = []
    aid = 1
    for i, ch in enumerate(vhh_seq, start=1):
        rn = aa1_to_3[ch]
        x = i * 3.8
        lines.append(
            f"ATOM  {aid:5d}  N   {rn} H{i:4d}    {x:8.3f}   0.000   0.000  1.00 20.00           N"
        )
        aid += 1
        lines.append(
            f"ATOM  {aid:5d}  CA  {rn} H{i:4d}    {x + 1.4:8.3f}   0.000   0.000  1.00 20.00           C"
        )
        aid += 1
        lines.append(
            f"ATOM  {aid:5d}  C   {rn} H{i:4d}    {x + 2.0:8.3f}   1.400   0.000  1.00 20.00           C"
        )
        aid += 1
    pdb = _write_synthetic_pdb(tmp_path, "vhh.pdb", lines)
    st = load_structure(pdb)
    ann = annotate_antibody_chain(st, "H", scheme="kabat")
    assert ann is not None
    assert ann.chain_type == "VHH"
    loops = set(ann.residue_to_loop.values())
    assert {"H1", "H2", "H3", "FR"}.issubset(loops)


@pytest.mark.skipif(not (REF_PDBS / "4EPE.cif.gz").exists(), reason="Reference PDB 4EPE not staged")
def test_default_dimplot_and_antibody_only_bridging_waters_and_no_cross_row_slashes(
    tmp_path: Path,
) -> None:
    # Default ContactParams has include_waters=True, filter_waters=True
    res_4epe = dimplot(REF_PDBS / "4EPE.cif.gz", "A", "C", tmp_path / "4epe_w.svg")
    d1_set = set(parse_domain_spec(res_4epe.structure, "A"))
    d2_set = set(parse_domain_spec(res_4epe.structure, "C"))
    # Every water in DIMPLOT must bridge BOTH Domain 1 and Domain 2
    for w_rk in res_4epe.contacts.waters:
        links_a = [
            r
            for r in res_4epe.contacts.water_hbonds
            if r.residue_b == w_rk and r.residue_a in d1_set
        ]
        links_b = [
            r
            for r in res_4epe.contacts.water_hbonds
            if r.residue_a == w_rk and r.residue_b in d2_set
        ]
        assert links_a and links_b, f"Non-bridging water leaked into DIMPLOT: {w_rk}"

    def _assert_no_cross_row_slashes(res) -> None:
        div_ys = [d.y1 for d in res.scene.dividers]
        for ln in res.scene.interaction_lines:
            lo, hi = min(ln.y1, ln.y2), max(ln.y1, ln.y2)
            # Direct cross-interface lines cross strictly 1 divider; water-to-residue lines touch 1 endpoint on the divider (cross 0 strictly)
            strictly_crossed = sum(1 for dy in div_ys if lo + 1e-3 < dy < hi - 1e-3)
            max_allowed = 0 if ln.kind == "water_hbond" else 1
            assert strictly_crossed <= max_allowed, (
                f"Cross-row interaction slash: {ln.kind} y=({ln.y1:.2f}->{ln.y2:.2f}) crosses {strictly_crossed} dividers {div_ys}"
            )

    _assert_no_cross_row_slashes(res_4epe)

    if (REF_PDBS / "1BJ1.cif.gz").exists():
        res_1bj1 = antibody(
            REF_PDBS / "1BJ1.cif.gz", tmp_path / "1bj1_w.svg", heavy="H", light="L", antigen="W"
        )
        ag_set = set(parse_domain_spec(res_1bj1.structure, "W"))
        ab_set = set(parse_domain_spec(res_1bj1.structure, "H,L"))
        # Every retained water must truly bridge BOTH Antigen and Antibody (zero surface-only waters!)
        for w_rk in res_1bj1.contacts.waters:
            la = [
                r
                for r in res_1bj1.contacts.water_hbonds
                if r.residue_b == w_rk and r.residue_a in ag_set
            ]
            lb = [
                r
                for r in res_1bj1.contacts.water_hbonds
                if r.residue_a == w_rk and r.residue_b in ab_set
            ]
            assert la and lb, f"Non-bridging water leaked into 1BJ1 antibody diagram: {w_rk}"
        _assert_no_cross_row_slashes(res_1bj1)

    if (REF_PDBS / "1N8Z.cif.gz").exists():
        res_1n8z = antibody(REF_PDBS / "1N8Z.cif.gz", tmp_path / "1n8z_w.svg")
        _assert_no_cross_row_slashes(res_1n8z)


def test_external_sdf_no_ccd_lig_corruption_aromatic_double_bonds_and_isotope(
    tmp_path: Path,
) -> None:
    # Receptor already containing an internal LIG residue so shadowing is also tested
    rec = _write_synthetic_pdb(
        tmp_path,
        "rec_with_lig.pdb",
        [
            "ATOM      1  N   ASP A  10      0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ASP A  10      1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ASP A  10      2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ASP A  10      1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB  ASP A  10      2.000  -0.750   1.200  1.00 20.00           C",
            "ATOM      6  CG  ASP A  10      3.500  -0.750   1.200  1.00 20.00           C",
            "ATOM      7  OD1 ASP A  10      4.100   0.350   1.200  1.00 20.00           O",
            "ATOM      8  OD2 ASP A  10      4.100  -1.850   1.200  1.00 20.00           O",
            "HETATM    9  C1  LIG A 200     25.000  25.000  25.000  1.00 20.00           C",
        ],
    )
    # 1) Linear amine SDF that previously triggered phantom CCD 'LIG' bonds
    mol_lin = Chem.AddHs(Chem.MolFromSmiles("CCCCCCCN(C)C"))
    AllChem.EmbedMolecule(mol_lin, randomSeed=7)
    sdf_lin = tmp_path / "linear.sdf"
    w = Chem.SDWriter(str(sdf_lin))
    w.write(mol_lin)
    w.close()
    res_lin = ligplot(rec, ligand_file=sdf_lin)
    assert res_lin.structure.external_ligand_key is not None
    lig_bonds = [b for b in res_lin.scene.bonds if b.role == "ligand"]
    assert len(lig_bonds) == 9
    assert all(b.order == 1 for b in lig_bonds)

    # 2) Deuterated aromatic phenol SDF ([2H]Oc1ccccc1) must preserve 3 Kekule double bonds
    mol_ar = Chem.AddHs(Chem.MolFromSmiles("[2H]Oc1ccccc1"))
    AllChem.EmbedMolecule(mol_ar, randomSeed=11)
    sdf_ar = tmp_path / "phenol_d.sdf"
    w2 = Chem.SDWriter(str(sdf_ar))
    w2.write(mol_ar)
    w2.close()
    res_ar = ligplot(rec, ligand_file=sdf_ar)
    ar_bonds = [b for b in res_ar.scene.bonds if b.role == "ligand"]
    assert len(ar_bonds) == 7
    assert sum(1 for b in ar_bonds if b.order == 2) == 3


def test_non_ccd_ligand_bonds_and_smiles_no_carbonyl_donor(tmp_path: Path) -> None:
    # Non-CCD acetone ZZZ near Asp COO-: carbonyl O1 must NEVER donate H-bond when SMILES is CC(=O)C
    pdb = _write_synthetic_pdb(
        tmp_path,
        "acetone_zzz.pdb",
        [
            "ATOM      1  N   ASP A  10      0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ASP A  10      1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ASP A  10      2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ASP A  10      1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB  ASP A  10      2.000  -0.750   1.200  1.00 20.00           C",
            "ATOM      6  CG  ASP A  10      3.500  -0.750   1.200  1.00 20.00           C",
            "ATOM      7  OD1 ASP A  10      4.100   0.350   1.200  1.00 20.00           O",
            "ATOM      8  OD2 ASP A  10      4.100  -1.850   1.200  1.00 20.00           O",
            "HETATM    9  O1  ZZZ Z   1      6.900   0.350   1.200  1.00 20.00           O",
            "HETATM   10  C1  ZZZ Z   1      8.120   0.350   1.200  1.00 20.00           C",
            "HETATM   11  C2  ZZZ Z   1      8.870   1.650   1.200  1.00 20.00           C",
            "HETATM   12  C3  ZZZ Z   1      8.870  -0.950   1.200  1.00 20.00           C",
        ],
    )
    res_nosmi = ligplot(pdb, ligand="ZZZ", params=ContactParams(include_waters=False))
    # Without SMILES, geometric bond inference must still draw all 3 heavy bonds
    assert len([b for b in res_nosmi.scene.bonds if b.role == "ligand"]) == 3

    res_smi = ligplot(
        pdb, ligand="ZZZ", smiles="CC(=O)C", params=ContactParams(include_waters=False)
    )
    lig_bonds = [b for b in res_smi.scene.bonds if b.role == "ligand"]
    assert len(lig_bonds) == 3
    assert sum(1 for b in lig_bonds if b.order == 2) == 1
    assert len(res_smi.contacts.hbonds) == 0


def test_hydride_multi_h_planar_amide_and_flanking_backbone(tmp_path: Path) -> None:
    # 1) Planar ASN ND2 with acceptor 2.85 A directly out-of-plane (+Z) must be REJECTED
    pdb_asn = _write_synthetic_pdb(
        tmp_path,
        "asn_oop.pdb",
        [
            "ATOM      1  N   ASN A  10     -2.500   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ASN A  10     -1.050   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ASN A  10     -0.500   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ASN A  10     -1.250   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB  ASN A  10     -0.500  -0.750   0.000  1.00 20.00           C",
            "ATOM      6  CG  ASN A  10      1.000  -0.750   0.000  1.00 20.00           C",
            "ATOM      7  OD1 ASN A  10      1.600   0.320   0.000  1.00 20.00           O",
            "ATOM      8  ND2 ASN A  10      1.620  -1.920   0.000  1.00 20.00           N",
            "HETATM    9  O1  ACT Z   1      1.620  -1.920   2.850  1.00 20.00           O",
            "HETATM   10  C1  ACT Z   1      1.620  -1.920   4.100  1.00 20.00           C",
            "HETATM   11  O2  ACT Z   1      2.700  -1.920   4.700  1.00 20.00           O",
            "HETATM   12  C2  ACT Z   1      0.300  -1.920   4.800  1.00 20.00           C",
        ],
    )
    res_asn = ligplot(
        pdb_asn, ligand="ACT", params=ContactParams(include_waters=False, include_salts=True)
    )
    assert not any(h.atom_name_b == "ND2" for h in res_asn.contacts.hbonds)

    # 2) Symmetric R2NH2+ (dimethylammonium) making TWO H-bonds must keep BOTH hydrogens
    mol_dma = Chem.AddHs(Chem.MolFromSmiles("C[NH2+]C"))
    AllChem.EmbedMolecule(mol_dma, randomSeed=3)
    conf = mol_dma.GetConformer()
    n_idx = next(a.GetIdx() for a in mol_dma.GetAtoms() if a.GetAtomicNum() == 7)
    h_idxs = [
        nb.GetIdx() for nb in mol_dma.GetAtomWithIdx(n_idx).GetNeighbors() if nb.GetAtomicNum() == 1
    ]
    assert len(h_idxs) == 2
    n_pt = conf.GetAtomPosition(n_idx)
    h1_pt = conf.GetAtomPosition(h_idxs[0])
    h2_pt = conf.GetAtomPosition(h_idxs[1])
    # Place two carbonyl oxygens 2.85 A along N->H1 and N->H2
    d1 = (h1_pt.x - n_pt.x, h1_pt.y - n_pt.y, h1_pt.z - n_pt.z)
    l1 = (d1[0] ** 2 + d1[1] ** 2 + d1[2] ** 2) ** 0.5
    o1 = (n_pt.x + 2.85 * d1[0] / l1, n_pt.y + 2.85 * d1[1] / l1, n_pt.z + 2.85 * d1[2] / l1)
    c1 = (o1[0] + 1.23 * d1[0] / l1, o1[1] + 1.23 * d1[1] / l1, o1[2] + 1.23 * d1[2] / l1)
    d2 = (h2_pt.x - n_pt.x, h2_pt.y - n_pt.y, h2_pt.z - n_pt.z)
    l2 = (d2[0] ** 2 + d2[1] ** 2 + d2[2] ** 2) ** 0.5
    o2 = (n_pt.x + 2.85 * d2[0] / l2, n_pt.y + 2.85 * d2[1] / l2, n_pt.z + 2.85 * d2[2] / l2)
    c2 = (o2[0] + 1.23 * d2[0] / l2, o2[1] + 1.23 * d2[1] / l2, o2[2] + 1.23 * d2[2] / l2)

    sdf_dma = tmp_path / "dma.sdf"
    w = Chem.SDWriter(str(sdf_dma))
    w.write(Chem.RemoveHs(mol_dma))  # Force Hydride to place both H's!
    w.close()
    rec_dma = _write_synthetic_pdb(
        tmp_path,
        "dma_rec.pdb",
        [
            f"ATOM      1  CA  GLY A  10    {c1[0] + 1.5:8.3f}{c1[1]:8.3f}{c1[2]:8.3f}  1.00 20.00           C",
            f"ATOM      2  C   GLY A  10    {c1[0]:8.3f}{c1[1]:8.3f}{c1[2]:8.3f}  1.00 20.00           C",
            f"ATOM      3  O   GLY A  10    {o1[0]:8.3f}{o1[1]:8.3f}{o1[2]:8.3f}  1.00 20.00           O",
            f"ATOM      4  CA  GLY B  20    {c2[0] + 1.5:8.3f}{c2[1]:8.3f}{c2[2]:8.3f}  1.00 20.00           C",
            f"ATOM      5  C   GLY B  20    {c2[0]:8.3f}{c2[1]:8.3f}{c2[2]:8.3f}  1.00 20.00           C",
            f"ATOM      6  O   GLY B  20    {o2[0]:8.3f}{o2[1]:8.3f}{o2[2]:8.3f}  1.00 20.00           O",
        ],
    )
    res_dma = ligplot(rec_dma, ligand_file=sdf_dma, params=ContactParams(include_waters=False))
    assert {h.residue_b.chain_id for h in res_dma.contacts.hbonds} == {"A", "B"}


def test_chemistry_uridine_nitro_salt_disulfide_and_ace_cap(tmp_path: Path) -> None:
    # 1) Uridine 'U' is NOT Uranium metal!
    pdb_u = _write_synthetic_pdb(
        tmp_path,
        "uridine.pdb",
        [
            "ATOM      1  P     U A   1      0.000   0.000   0.000  1.00 20.00           P",
            "ATOM      2  O5'   U A   1      1.500   0.000   0.000  1.00 20.00           O",
            "ATOM      3  C5'   U A   1      2.500   1.000   0.000  1.00 20.00           C",
            "ATOM      4  C4'   U A   1      3.900   0.500   0.000  1.00 20.00           C",
            "ATOM      5  C1'   U A   1      4.500   1.900   0.000  1.00 20.00           C",
            "ATOM      6  N1    U A   1      5.900   2.000   0.000  1.00 20.00           N",
            "ATOM      7  O4    U A   1      8.500   2.000   0.000  1.00 20.00           O",
        ],
    )
    st_u = load_structure(pdb_u)
    u_rk = st_u.residue_keys[0]
    assert not st_u.is_metal(u_rk)
    assert st_u.is_nucleic_residue(u_rk)

    # 2) Neutral nitrobenzene must NOT emit bogus salt bridges
    mol_nb = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1[N+](=O)[O-]"))
    AllChem.EmbedMolecule(mol_nb, randomSeed=5)
    conf = mol_nb.GetConformer()
    n_idx = next(a.GetIdx() for a in mol_nb.GetAtoms() if a.GetAtomicNum() == 7)
    n_pt = conf.GetAtomPosition(n_idx)
    sdf_nb = tmp_path / "nitro.sdf"
    w = Chem.SDWriter(str(sdf_nb))
    w.write(mol_nb)
    w.close()
    rec_nb = _write_synthetic_pdb(
        tmp_path,
        "rec_nb.pdb",
        [
            f"ATOM      1  CG  ASP A   1    {n_pt.x + 3.5:8.3f}{n_pt.y + 1.2:8.3f}{n_pt.z:8.3f}  1.00 20.00           C",
            f"ATOM      2  OD1 ASP A   1    {n_pt.x + 3.2:8.3f}{n_pt.y:8.3f}{n_pt.z:8.3f}  1.00 20.00           O",
            f"ATOM      3  CE  LYS A   2    {n_pt.x - 3.5:8.3f}{n_pt.y + 1.4:8.3f}{n_pt.z:8.3f}  1.00 20.00           C",
            f"ATOM      4  NZ  LYS A   2    {n_pt.x - 3.2:8.3f}{n_pt.y:8.3f}{n_pt.z:8.3f}  1.00 20.00           N",
        ],
    )
    res_nb = ligplot(rec_nb, ligand_file=sdf_nb, params=ContactParams(include_waters=False))
    assert len(res_nb.contacts.salt_bridges) == 0

    # 3) Salt bridge atom pair (Lys NZ -- Asp OD1 at 3.60 A) must NOT also appear in hydrophobic contacts
    pdb_sb = _write_synthetic_pdb(
        tmp_path,
        "salt.pdb",
        [
            "ATOM      1  CA  LYS A   1      0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  CE  LYS A   1      1.500   0.000   0.000  1.00 20.00           C",
            "ATOM      3  NZ  LYS A   1      3.000   0.000   0.000  1.00 20.00           N",
            "ATOM      4  OD1 ASP B   2      6.600   0.000   0.000  1.00 20.00           O",
            "ATOM      5  CG  ASP B   2      7.850   0.000   0.000  1.00 20.00           C",
            "ATOM      6  CA  ASP B   2      9.350   0.000   0.000  1.00 20.00           C",
        ],
    )
    res_sb = dimplot(pdb_sb, "A", "B", params=ContactParams(include_waters=False))
    assert len(res_sb.contacts.salt_bridges) == 1
    sb = res_sb.contacts.salt_bridges[0]
    assert not any(
        (h.atom_a, h.atom_b) == (sb.atom_a, sb.atom_b) for h in res_sb.contacts.hydrophobic
    )

    # 4) Disulfide Cys173 SG in 1N8Z must NOT donate H-bonds
    if (REF_PDBS / "1N8Z.cif.gz").exists():
        res_ss = dimplot(
            REF_PDBS / "1N8Z.cif.gz",
            "165-175:C",
            "176-190:C",
            params=ContactParams(include_waters=False),
        )
        assert not any(
            h.residue_a.res_name == "CYS" and h.atom_name_a == "SG" and h.donor_side == "a"
            for h in res_ss.contacts.hbonds
        )


def test_pdb_missing_elements_metal_link_altloc_microhet_and_assembly(tmp_path: Path) -> None:
    # 1) Coordinate-only PDB missing element cols 77-78: must load cleanly & keep CA as Carbon
    pdb_noel = _write_synthetic_pdb(
        tmp_path,
        "no_elem.pdb",
        [
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00",
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00",
            "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00",
            "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00",
        ],
    )
    st_noel = load_structure(pdb_noel)
    assert [str(e) for e in st_noel.atoms.element] == ["N", "C", "C", "O"]

    # 2) PDB metal LINK at 2.90 A -> classified as metal, NOT covalent
    pdb_zn = _write_synthetic_pdb(
        tmp_path,
        "zn_link.pdb",
        [
            "LINK         NE2 HIS A  10                ZN    ZN A 200     1555   1555  2.90",
            "ATOM      1  CG  HIS A  10       0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  NE2 HIS A  10       2.000   0.000   0.000  1.00 20.00           N",
            "HETATM    3 ZN    ZN A 200       4.900   0.000   0.000  1.00 20.00          ZN",
        ],
    )
    res_zn = ligplot(pdb_zn, ligand="ZN", params=ContactParams(include_waters=False))
    assert len(res_zn.contacts.metal_bonds) == 1
    assert len(res_zn.contacts.covalent_bonds) == 0

    # 3) Dual-species altloc microheterogeneity (SER blank backbone + B=THR occ 0.7) -> ONE THR residue
    pdb_mh = _write_synthetic_pdb(
        tmp_path,
        "microhet.pdb",
        [
            "ATOM      1  N   SER A  10       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  SER A  10       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   SER A  10       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   SER A  10       1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB ASER A  10       2.000  -0.750   1.200  0.30 20.00           C",
            "ATOM      6  OG ASER A  10       3.400  -0.750   1.200  0.30 20.00           O",
            "ATOM      7  CB BTHR A  10       2.000  -0.750  -1.200  0.70 20.00           C",
            "ATOM      8  OG1BTHR A  10       3.400  -0.750  -1.200  0.70 20.00           O",
            "ATOM      9  CG2BTHR A  10       1.500  -2.100  -1.600  0.70 20.00           C",
        ],
    )
    st_mh = load_structure(pdb_mh)
    assert len(st_mh.residue_keys) == 1
    assert st_mh.residue_keys[0].res_name == "THR"
    assert len(st_mh.residue_to_indices[st_mh.residue_keys[0]]) == 7

    # 4) Biological assembly on 4EPE disambiguates all 3 symmetry copies without merging residues
    if (REF_PDBS / "4EPE.cif.gz").exists():
        st_asu = load_structure(REF_PDBS / "4EPE.cif.gz")
        st_asm = load_structure(REF_PDBS / "4EPE.cif.gz", assembly_id="1")
        assert len(st_asm.atoms) == 3 * len(st_asu.atoms)
        assert len(st_asm.residue_keys) == 3 * len(st_asu.residue_keys)
        assert len(st_asm.explicit_links) >= len(st_asu.explicit_links)


def test_antibody_scheme_numbers_boundaries_prenumbered_scfv_and_validation(tmp_path: Path) -> None:
    if (REF_PDBS / "1BJ1.cif.gz").exists():
        st_1bj1 = load_structure(REF_PDBS / "1BJ1.cif.gz")
        ann_imgt = annotate_antibody_chain(st_1bj1, "H", scheme="imgt")
        assert ann_imgt is not None
        h2_res = [
            rk for rk in ann_imgt.ordered_residues if ann_imgt.residue_to_loop.get(rk) == "H2"
        ]
        # Canonical IMGT H2 on 1BJ1 H is 8 residues: Ile51..Pro58 (Thr59 is IMGT 66 FR3!)
        assert [rk.res_id for rk in h2_res] == [51, 52, 53, 54, 55, 56, 57, 58]
        # Real IMGT anchor numbers (Cys22->23, Trp36->41, Cys96->104, Trp113->118)
        by_id = {rk.res_id: num for rk, num in ann_imgt.residue_to_scheme_num.items()}
        assert (by_id[22], by_id[36], by_id[96], by_id[113]) == ("23", "41", "104", "118")
        # Constant-domain CH1 residues (e.g. Ser125) must NOT receive V-domain scheme numbers (no duplicates!)
        assert 125 not in by_id
        assert len(set(ann_imgt.residue_to_scheme_num.values())) == len(
            ann_imgt.residue_to_scheme_num
        )
        # 16-aa IMGT H3 on 1BJ1 (97..112) must follow symmetric IMGT insertion rule: 111, 111A, 112B, 112A, 112
        assert [by_id[r] for r in (103, 104, 105, 106, 107)] == [
            "111",
            "111A",
            "112B",
            "112A",
            "112",
        ]

        ann_kabat = annotate_antibody_chain(st_1bj1, "H", scheme="kabat")
        assert ann_kabat is not None
        by_id_k = {rk.res_id: num for rk, num in ann_kabat.residue_to_scheme_num.items()}
        assert (by_id_k[22], by_id_k[36], by_id_k[96], by_id_k[113]) == ("22", "36", "92", "103")

        with pytest.raises(ValueError, match="Heavy chain 'NOPE'"):
            antibody(REF_PDBS / "1BJ1.cif.gz", heavy="NOPE", antigen="W")
        with pytest.raises(ValueError, match="cannot be the same chain"):
            antibody(REF_PDBS / "1BJ1.cif.gz", heavy="H", light="H", antigen="W")
        with pytest.raises(ValueError, match="both antibody and antigen"):
            antibody(REF_PDBS / "1BJ1.cif.gz", heavy="H", antigen="H")

    if (REF_PDBS / "1N8Z.cif.gz").exists():
        # --pre-numbered must still retain BOTH Heavy chain B and Light chain A
        res_pn = antibody(
            REF_PDBS / "1N8Z.cif.gz", pre_numbered=True, params=ContactParams(include_waters=False)
        )
        assert res_pn.cdr_annotations is not None
        assert {(a.chain_id, a.chain_type) for a in res_pn.cdr_annotations} == {
            ("B", "H"),
            ("A", "L"),
        }

    # Disordered-linker scFv with mutated FR4 (LGQG like 1X9Q) AND internal WGQG inside H3
    vh = "EVQLVESGGGLVQPGGSLRLSCAASGYTFTNYGMNWVRQAPGKGLEWVGWINTYTGEPTYAADFKRRFTFSLDTSKSTAYLQMNSLRAEDTAVYYCAKYPHYYWGQGHWYFDVLGQGTLVTV"
    vl = "DIQMTQSPSSLSASVGDRVTITCSASQDISNYLNWYQQKPGKAPKVLIYFTSSLHSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQYSTVPWTFGQGTKVEIK"
    scfv_seq = vh + vl  # Zero linker residues modeled!
    aa1_to_3 = {
        "A": "ALA",
        "R": "ARG",
        "N": "ASN",
        "D": "ASP",
        "C": "CYS",
        "Q": "GLN",
        "E": "GLU",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "L": "LEU",
        "K": "LYS",
        "M": "MET",
        "F": "PHE",
        "P": "PRO",
        "S": "SER",
        "T": "THR",
        "W": "TRP",
        "Y": "TYR",
        "V": "VAL",
    }
    lines = []
    aid = 1
    for i, ch in enumerate(scfv_seq, start=1):
        rn = aa1_to_3[ch]
        x = i * 3.8
        lines.append(
            f"ATOM  {aid:5d}  N   {rn} A{i:4d}    {x:8.3f}   0.000   0.000  1.00 20.00           N"
        )
        aid += 1
        lines.append(
            f"ATOM  {aid:5d}  CA  {rn} A{i:4d}    {x + 1.4:8.3f}   0.000   0.000  1.00 20.00           C"
        )
        aid += 1
        lines.append(
            f"ATOM  {aid:5d}  C   {rn} A{i:4d}    {x + 2.0:8.3f}   1.400   0.000  1.00 20.00           C"
        )
        aid += 1
    pdb_scfv = _write_synthetic_pdb(tmp_path, "scfv.pdb", lines)
    st_scfv = load_structure(pdb_scfv)
    ann_scfv = annotate_antibody_chain(st_scfv, "A", scheme="kabat")
    assert ann_scfv is not None
    assert ann_scfv.chain_type == "scFv"
    assert {"H1", "H2", "H3", "L1", "L2", "L3", "FR"}.issubset(
        set(ann_scfv.residue_to_loop.values())
    )
    # Internal WGQG inside H3 must NOT truncate H3 (H3 must extend through HWYFDV before LGQG)
    h3_seq = "".join(
        st_scfv.residue_one_letter(rk)
        for rk in ann_scfv.ordered_residues
        if ann_scfv.residue_to_loop[rk] == "H3"
    )
    assert "HWYFDV" in h3_seq


def test_portrait_brackets_narrow_legend_ps_sanitization_empty_interface_and_state(
    tmp_path: Path,
) -> None:
    from rdkit.Chem import rdDepictor

    prev_cg = rdDepictor.GetPreferCoordGen()
    if (REF_PDBS / "1BJ1.cif.gz").exists():
        out_svg = tmp_path / "1bj1_port.svg"
        out_ps = tmp_path / "1bj1_port.ps"
        res_p = antibody(
            REF_PDBS / "1BJ1.cif.gz",
            [out_svg, out_ps],
            heavy="H",
            light="L",
            antigen="W",
            orientation="portrait",
            title="1BJ1 Portrait\nINJECTED_PS_TOKEN",
            params=ContactParams(include_waters=False),
        )
        _assert_valid_outputs([out_svg, out_ps])
        assert res_p.scene.metrics.label_overlaps == 0
        # Multiline title must be collapsed to single-line DSC comment (zero newline injection)
        ps_txt = out_ps.read_text(encoding="ascii")
        assert "\nINJECTED_PS_TOKEN" not in ps_txt
        assert "%%Title: 1BJ1 Portrait INJECTED_PS_TOKEN" in ps_txt
        # Portrait vertical brackets must put text to the RIGHT (text-anchor="start")
        svg_txt = out_svg.read_text(encoding="utf-8")
        assert 'text-anchor="start"' in svg_txt

    # Empty interface must warn cleanly and produce 0 rows and 0 dividers
    pdb_far = _write_synthetic_pdb(
        tmp_path,
        "far.pdb",
        [
            "ATOM      1  CA  ALA A  -5      0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  CA  GLY B  10     50.000   0.000   0.000  1.00 20.00           C",
        ],
    )
    st_far = load_structure(pdb_far)
    assert [r.res_id for r in parse_domain_spec(st_far, "-5:A")] == [-5]
    res_far = dimplot(
        pdb_far, "A", "B", tmp_path / "far.ps", params=ContactParams(include_waters=False)
    )
    assert res_far.scene.metrics.n_rows == 0
    assert len(res_far.scene.dividers) == 0
    assert any("No interface contacts" in w for w in res_far.scene.warnings)

    # Global RDKit CoordGen preference must not leak after diagram generation
    assert rdDepictor.GetPreferCoordGen() == prev_cg

    if (REF_PDBS / "3TMN.cif.gz").exists():
        from pyligplot.structure import select_ligand_residues

        st_3tmn = load_structure(REF_PDBS / "3TMN.cif.gz")
        sel_val = select_ligand_residues(st_3tmn, ligand="VAL")
        assert [r.res_id for r in sel_val] == [317, 318]


def test_camelid_vhh_disordered_fr4_wyrq_detection(tmp_path: Path) -> None:
    # Real camelid VHH sequence (7C8W-like) with WYRQ FR2 + disordered WG at FR4 start (QGTQVTVSAG)
    vhh_seq = "QVQLVESGGGLVQAGGSLRLSCAASGFPVEVWRMEWYRQAPGKEREGVAAIESYGHGTRYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCNVKDDGQLAYHYDYQGTQVTVSAG"
    aa1_to_3 = {
        "A": "ALA",
        "R": "ARG",
        "N": "ASN",
        "D": "ASP",
        "C": "CYS",
        "Q": "GLN",
        "E": "GLU",
        "G": "GLY",
        "H": "HIS",
        "I": "ILE",
        "L": "LEU",
        "K": "LYS",
        "M": "MET",
        "F": "PHE",
        "P": "PRO",
        "S": "SER",
        "T": "THR",
        "W": "TRP",
        "Y": "TYR",
        "V": "VAL",
    }
    lines = []
    aid = 1
    for i, ch in enumerate(vhh_seq, start=1):
        rn = aa1_to_3[ch]
        x = i * 3.8
        lines.append(
            f"ATOM  {aid:5d}  N   {rn} A{i:4d}    {x:8.3f}   0.000   0.000  1.00 20.00           N"
        )
        aid += 1
        lines.append(
            f"ATOM  {aid:5d}  CA  {rn} A{i:4d}    {x + 1.4:8.3f}   0.000   0.000  1.00 20.00           C"
        )
        aid += 1
        lines.append(
            f"ATOM  {aid:5d}  C   {rn} A{i:4d}    {x + 2.0:8.3f}   1.400   0.000  1.00 20.00           C"
        )
        aid += 1
    pdb = _write_synthetic_pdb(tmp_path, "vhh_disordered_fr4.pdb", lines)
    st = load_structure(pdb)
    ann = annotate_antibody_chain(st, "A", scheme="kabat")
    assert ann is not None
    assert ann.chain_type == "VHH"
    assert {"H1", "H2", "H3", "FR"}.issubset(set(ann.residue_to_loop.values()))
    # Disordered WG at FR4 start must NOT swallow Asp109/Tyr110 into FR4 (Kabat 101/102; FR4 Q starts at 105)
    by_id_k = {rk.res_id: num for rk, num in ann.residue_to_scheme_num.items()}
    loop_by_id = {rk.res_id: lp for rk, lp in ann.residue_to_loop.items()}
    assert loop_by_id[109] == "H3" and loop_by_id[110] == "H3" and loop_by_id[111] == "FR"
    assert by_id_k[109] == "101" and by_id_k[110] == "102" and by_id_k[111] == "105"
    # Pre-numbered mode must also preserve VHH chain_type
    ann_pn = annotate_antibody_chain(st, "A", scheme="kabat", pre_numbered=True)
    assert ann_pn is not None and ann_pn.chain_type == "VHH"


def test_pass2_structure_parsing_and_chemistry_regressions(tmp_path: Path) -> None:
    # 1) PDB vs mmCIF equivalence on 1A95 (CONECT must not clobber CCD double bonds; use_author_fields=False keeps metalc)
    if (REF_PDBS / "1A95.cif.gz").exists() and (REF_PDBS / "1A95.pdb.gz").exists():
        r_cif = ligplot(REF_PDBS / "1A95.cif.gz", ligand="PCP", chain="B", res_id=301)
        r_pdb = ligplot(REF_PDBS / "1A95.pdb.gz", ligand="PCP", chain="B", res_id=301)
        assert sum(1 for b in r_cif.scene.bonds if b.role == "ligand" and b.order == 2) == 3
        assert sum(1 for b in r_pdb.scene.bonds if b.role == "ligand" and b.order == 2) == 3
        assert (
            r_cif.scene.metrics.n_hbonds,
            r_cif.scene.metrics.n_salt_bridges,
            r_cif.scene.metrics.n_metal_bonds,
        ) == (
            r_pdb.scene.metrics.n_hbonds,
            r_pdb.scene.metrics.n_salt_bridges,
            r_pdb.scene.metrics.n_metal_bonds,
        )
        st_lbl = load_structure(REF_PDBS / "1A95.cif.gz", use_author_fields=False)
        assert sum(1 for lk in st_lbl.explicit_links if lk.conn_type == "metalc") >= 4

    # 2) External --ligand-file must NOT resurrect discarded receptor altloc LINK or attach receptor CONECT onto EXT
    rec_ext = _write_synthetic_pdb(
        tmp_path,
        "rec_alt_conect.pdb",
        [
            "LINK         OG ASER A  10                ZN    ZN A 200     1555   1555  2.10",
            "ATOM      1  N   SER A  10      0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  SER A  10      1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   SER A  10      2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   SER A  10      1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB ASER A  10      2.000  -0.750   1.200  0.30 20.00           C",
            "ATOM      6  OG ASER A  10      3.400  -0.750   1.200  0.30 20.00           O",
            "ATOM      7  CB BSER A  10      2.000  -0.750  -1.200  0.70 20.00           C",
            "ATOM      8  OG BSER A  10      3.400  -0.750  -1.200  0.70 20.00           O",
            "HETATM    9 ZN    ZN A 200      5.500  -0.750   1.200  1.00 20.00          ZN",
            "CONECT    6    9",
        ],
    )
    mol_eth = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol_eth, randomSeed=1)
    sdf_eth = tmp_path / "eth.sdf"
    w_eth = Chem.SDWriter(str(sdf_eth))
    w_eth.write(mol_eth)
    w_eth.close()
    st_ext = load_structure(rec_ext, ligand_file=sdf_eth)
    assert len(st_ext.explicit_links) == 0  # Discarded altloc A LINK must stay discarded!
    ext_indices = set(st_ext.residue_to_indices[st_ext.external_ligand_key])  # type: ignore[index]
    assert not any(
        (b.atom_i in ext_indices) != (b.atom_j in ext_indices) for b in st_ext.bond_records
    )  # Zero phantom CONECT bonds linking receptor to EXT!

    # 3) Mixed ATOM SER / HETATM SEP altloc microheterogeneity -> unified single residue
    pdb_sep_mh = _write_synthetic_pdb(
        tmp_path,
        "atom_hetatm_mh.pdb",
        [
            "ATOM      1  N   SER A  10       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  SER A  10       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   SER A  10       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   SER A  10       1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      5  CB ASER A  10       2.000  -0.750   1.200  0.30 20.00           C",
            "ATOM      6  OG ASER A  10       3.400  -0.750   1.200  0.30 20.00           O",
            "HETATM    7  CB BSEP A  10       2.000  -0.750  -1.200  0.70 20.00           C",
            "HETATM    8  OG BSEP A  10       3.400  -0.750  -1.200  0.70 20.00           O",
            "HETATM    9  P  BSEP A  10       4.600  -0.750  -2.200  0.70 20.00           P",
            "HETATM   10  O1PBSEP A  10       5.900  -0.750  -1.500  0.70 20.00           O",
        ],
    )
    st_sep_mh = load_structure(pdb_sep_mh)
    assert len(st_sep_mh.residue_keys) == 1
    assert st_sep_mh.residue_keys[0].res_name == "SEP"
    assert len(st_sep_mh.residue_to_indices[st_sep_mh.residue_keys[0]]) == 8

    # 4) Coordinate-only PDB missing elements: Heme " NA " -> N (not Na), Glutathione " CO " -> C (not Co)
    pdb_el = _write_synthetic_pdb(
        tmp_path,
        "heme_gsh_noel.pdb",
        [
            "HETATM    1  FE  HEM A 100       0.000   0.000   0.000  1.00 20.00",
            "HETATM    2  NA  HEM A 100       2.000   0.000   0.000  1.00 20.00",
            "HETATM    3  CO  GSH A 200      10.000   0.000   0.000  1.00 20.00",
        ],
    )
    st_el = load_structure(pdb_el)
    assert [str(e) for e in st_el.atoms.element] == ["FE", "N", "C"]

    # 5) Side-chain covalent ALA stays a ligand (not swallowed into polymer); coordinate-only ACE/NME caps stay neutral
    pdb_caps = _write_synthetic_pdb(
        tmp_path,
        "caps_and_cov_ala.pdb",
        [
            "LINK         SG  CYS A  10                CB   ALA A 401     1555   1555  1.82",
            "HETATM    1  CH3 ACE A   9      -2.500   0.000   0.000  1.00 20.00           C",
            "HETATM    2  C   ACE A   9      -1.320   0.000   0.000  1.00 20.00           C",
            "HETATM    3  O   ACE A   9      -0.800   1.120   0.000  1.00 20.00           O",
            "ATOM      4  N   CYS A  10       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      5  CA  CYS A  10       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      6  C   CYS A  10       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      7  O   CYS A  10       1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      8  CB  CYS A  10       2.000  -0.750   1.200  1.00 20.00           C",
            "ATOM      9  SG  CYS A  10       3.800  -0.750   1.200  1.00 20.00           S",
            "HETATM   10  N   NME A  11       3.330   1.550   0.000  1.00 20.00           N",
            "HETATM   11  C   NME A  11       4.000   2.840   0.000  1.00 20.00           C",
            "HETATM   12  N   ALA A 401       5.600   1.200   1.200  1.00 20.00           N",
            "HETATM   13  CA  ALA A 401       5.600   0.000   1.200  1.00 20.00           C",
            "HETATM   14  CB  ALA A 401       5.600  -0.750   1.200  1.00 20.00           C",
        ],
    )
    st_caps = load_structure(pdb_caps)
    ace_rk = ResidueKey("A", 9, "", "ACE")
    nme_rk = ResidueKey("A", 11, "", "NME")
    ala_lig = ResidueKey("A", 401, "", "ALA")
    assert ace_rk in st_caps.capping_residues and nme_rk in st_caps.capping_residues
    assert not st_caps.is_polymer_residue(ala_lig)  # Side-chain covalent ALA stays a ligand!

    # 6) PDB-embedded custom linear ligand named "LIG" gets zero phantom CCD aromatic bonds, and C-I stays bonded
    pdb_custom_lig = _write_synthetic_pdb(
        tmp_path,
        "custom_lig_ci.pdb",
        [
            "ATOM      1  CA  ALA A   1      20.000   0.000   0.000  1.00 20.00           C",
            "HETATM    2  C1  LIG Z   1       0.000   0.000   0.000  1.00 20.00           C",
            "HETATM    3  C2  LIG Z   1       1.520   0.000   0.000  1.00 20.00           C",
            "HETATM    4  C3  LIG Z   1       3.040   0.000   0.000  1.00 20.00           C",
            "HETATM    5  I1  LIG Z   1       5.180   0.000   0.000  1.00 20.00           I",
        ],
    )
    res_ci = ligplot(pdb_custom_lig, ligand="LIG", params=ContactParams(include_waters=False))
    lig_bs = [b for b in res_ci.scene.bonds if b.role == "ligand"]
    assert len(lig_bs) == 3 and all(b.order == 1 for b in lig_bs)

    # 7) --smiles on external SDF (ethanol coords + acetaldehyde SMILES CC=O) updates bond order BEFORE Hydride
    rec_asp = _write_synthetic_pdb(
        tmp_path,
        "rec_asp_smi.pdb",
        [
            "ATOM      1  CB  ASP A  10       0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  CG  ASP A  10       1.500   0.000   0.000  1.00 20.00           C",
            "ATOM      3  OD1 ASP A  10       2.100   1.100   0.000  1.00 20.00           O",
            "ATOM      4  OD2 ASP A  10       2.100  -1.100   0.000  1.00 20.00           O",
        ],
    )
    conf_e = mol_eth.GetConformer()
    o_e = next(a.GetIdx() for a in mol_eth.GetAtoms() if a.GetAtomicNum() == 8)
    op = conf_e.GetAtomPosition(o_e)
    for i in range(mol_eth.GetNumAtoms()):
        p = conf_e.GetAtomPosition(i)
        conf_e.SetAtomPosition(i, (p.x + (4.90 - op.x), p.y + (1.10 - op.y), p.z - op.z))
    sdf_eth2 = tmp_path / "eth_near_asp.sdf"
    w2 = Chem.SDWriter(str(sdf_eth2))
    w2.write(Chem.RemoveHs(mol_eth))
    w2.close()
    res_ald = ligplot(
        rec_asp, ligand_file=sdf_eth2, smiles="CC=O", params=ContactParams(include_waters=False)
    )
    assert len(res_ald.contacts.hbonds) == 0  # Carbonyl O from --smiles must NOT donate to Asp OD1!


def test_pass2_contacts_metals_modified_residues_and_rendering(tmp_path: Path) -> None:
    # 1) Missing-loop internal residue (chain A: res 10 + res 15 separated by >3 A) must NOT form fake terminal salt bridge
    pdb_gap = _write_synthetic_pdb(
        tmp_path,
        "missing_loop.pdb",
        [
            "ATOM      1  N   ALA A  10     -10.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ALA A  10      -8.550   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ALA A  10      -8.000   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ALA A  10      -8.750   2.390   0.000  1.00 20.00           O",
            "ATOM      5  N   ALA A  15       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      6  CA  ALA A  15       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      7  C   ALA A  15       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      8  O   ALA A  15       1.251   2.390   0.000  1.00 20.00           O",
            "ATOM      9  CG  ASP B  20      -4.500   0.000   0.000  1.00 20.00           C",
            "ATOM     10  OD1 ASP B  20      -3.300   0.000   0.000  1.00 20.00           O",
            "ATOM     11  OD2 ASP B  20      -5.100   1.100   0.000  1.00 20.00           O",
        ],
    )
    res_gap = dimplot(pdb_gap, "A", "B", params=ContactParams(include_waters=False))
    assert len(res_gap.contacts.salt_bridges) == 0

    # 2) Explicit-H neutral HID (only HD1 present, NO HE2) must NOT emit a fake NE2 donor H-bond!
    pdb_hid = _write_synthetic_pdb(
        tmp_path,
        "explicit_hid.pdb",
        [
            "ATOM      1  CG  HIS A  10       0.000   0.000   0.000  1.00 20.00           C",
            "ATOM      2  ND1 HIS A  10       1.100   0.800   0.000  1.00 20.00           N",
            "ATOM      3  HD1 HIS A  10       1.100   1.800   0.000  1.00 20.00           H",
            "ATOM      4  CE1 HIS A  10       2.200   0.100   0.000  1.00 20.00           C",
            "ATOM      5  NE2 HIS A  10       1.850  -1.150   0.000  1.00 20.00           N",
            "ATOM      6  CD2 HIS A  10       0.500  -1.250   0.000  1.00 20.00           C",
            "ATOM      7  CG  ASP B  20       5.500  -2.200   0.000  1.00 20.00           C",
            "ATOM      8  OD1 ASP B  20       4.400  -1.900   0.000  1.00 20.00           O",
        ],
    )
    res_hid = dimplot(pdb_hid, "A", "B", params=ContactParams(include_waters=False))
    assert not any(h.atom_name_a == "NE2" for h in res_hid.contacts.hbonds)

    # 3) Neutral organic azide CN=[N+]=[N-] -> 0 salt bridges; pyridinium [nH+] -> ring N is NOT an acceptor
    mol_az = Chem.AddHs(Chem.MolFromSmiles("CN=[N+]=[N-]"))
    AllChem.EmbedMolecule(mol_az, randomSeed=2)
    c_az = mol_az.GetConformer()
    n_az = next(a.GetIdx() for a in mol_az.GetAtoms() if a.GetFormalCharge() == 1)
    np_az = c_az.GetAtomPosition(n_az)
    sdf_az = tmp_path / "azide.sdf"
    w_az = Chem.SDWriter(str(sdf_az))
    w_az.write(mol_az)
    w_az.close()
    rec_az = _write_synthetic_pdb(
        tmp_path,
        "rec_az.pdb",
        [
            f"ATOM      1  CG  ASP A   1    {np_az.x + 3.8:8.3f}{np_az.y + 1.2:8.3f}{np_az.z:8.3f}  1.00 20.00           C",
            f"ATOM      2  OD1 ASP A   1    {np_az.x + 3.4:8.3f}{np_az.y:8.3f}{np_az.z:8.3f}  1.00 20.00           O",
            f"ATOM      3  CE  LYS A   2    {np_az.x - 3.8:8.3f}{np_az.y + 1.2:8.3f}{np_az.z:8.3f}  1.00 20.00           C",
            f"ATOM      4  NZ  LYS A   2    {np_az.x - 3.4:8.3f}{np_az.y:8.3f}{np_az.z:8.3f}  1.00 20.00           N",
        ],
    )
    res_az = ligplot(rec_az, ligand_file=sdf_az, params=ContactParams(include_waters=False))
    assert len(res_az.contacts.salt_bridges) == 0

    # 4) Isolated focal Zn-HOH complex: metal_bonds, n_metal_bonds, TSV, and drawn metal lines MUST match!
    pdb_znw = _write_synthetic_pdb(
        tmp_path,
        "zn_water_only.pdb",
        [
            "HETATM    1 ZN    ZN A 200       0.000   0.000   0.000  1.00 20.00          ZN",
            "HETATM    2  O   HOH A 301       2.100   0.000   0.000  1.00 20.00           O",
        ],
    )
    tsv_znw = tmp_path / "znw.tsv"
    res_znw = ligplot(
        pdb_znw,
        [tmp_path / "znw.ps", tmp_path / "znw.eps"],
        ligand="ZN",
        params=ContactParams(include_waters=True, filter_waters=False),
        contacts_tsv=tsv_znw,
    )
    _assert_valid_outputs([tmp_path / "znw.ps", tmp_path / "znw.eps"])
    assert len(res_znw.contacts.metal_bonds) == 1
    assert res_znw.scene.metrics.n_metal_bonds == 1
    assert sum(1 for ln in res_znw.scene.interaction_lines if ln.kind == "metal") == 1
    assert "metal" in tsv_znw.read_text(encoding="utf-8")

    # 5) Real PDB checks: 4EPE KCX1217(C) RDKit typing + 4EPE/1BJ1 zero water label overlaps + 1N8Z Arg50 no CZ + 4HHB HEM FE centered
    if (REF_PDBS / "4EPE.cif.gz").exists():
        res_kcx = dimplot(
            REF_PDBS / "4EPE.cif.gz",
            "1217-1217:C",
            "1100-1216:C,1218-1400:C",
            params=ContactParams(include_waters=False),
        )
        assert any(h.atom_name_a in ("OQ1", "OQ2", "NZ") for h in res_kcx.contacts.hbonds)
        assert len(res_kcx.contacts.salt_bridges) >= 1
        res_4lw = dimplot(REF_PDBS / "4EPE.cif.gz", "A", "C", max_per_row=10)
        res_4pw = dimplot(
            REF_PDBS / "4EPE.cif.gz", "A", "C", max_per_row=10, orientation="portrait"
        )
        assert res_4lw.scene.metrics.label_overlaps == 0
        assert res_4pw.scene.metrics.label_overlaps == 0

    if (REF_PDBS / "1N8Z.cif.gz").exists():
        res_1n = antibody(REF_PDBS / "1N8Z.cif.gz")
        assert not any(
            s.atom_name_a == "CZ" or s.atom_name_b == "CZ" for s in res_1n.contacts.salt_bridges
        )
        assert res_1n.scene.metrics.label_overlaps == 0

    if (REF_PDBS / "4HHB.cif.gz").exists():
        res_hem = ligplot(REF_PDBS / "4HHB.cif.gz", tmp_path / "hem.ps", ligand="HEM", chain="A")
        _assert_valid_outputs([tmp_path / "hem.ps"])
        fe = next(a for a in res_hem.scene.atoms if a.element == "FE")
        ns = [a for a in res_hem.scene.atoms if a.role == "ligand" and a.element == "N"]
        cx = sum(a.x for a in ns) / len(ns)
        cy = sum(a.y for a in ns) / len(ns)
        assert ((fe.x - cx) ** 2 + (fe.y - cy) ** 2) ** 0.5 < 0.5
        # PostScript hydrophobic legend icon must emit radiating spokes (stroke after arc)
        ps_text = (tmp_path / "hem.ps").read_text(encoding="ascii")
        assert "Hydrophobic contact" in ps_text
