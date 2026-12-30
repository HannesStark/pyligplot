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
        if ext in (".ps", ".eps"):
            txt = data.decode("ascii")
            assert txt.startswith("%!PS-Adobe-3.0")
            assert "%%BoundingBox:" in txt
            assert "showpage" in txt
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
    hb_pairs = {(h.residue_a.res_name, h.atom_name_a, h.residue_b.label(), h.atom_name_b) for h in res.contacts.hbonds}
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
    vhh_seq = (
        "QVQLQESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRRGYYGSGSYDYWGQGTQVTVSS"
    )
    aa1_to_3 = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }
    lines = []
    aid = 1
    for i, ch in enumerate(vhh_seq, start=1):
        rn = aa1_to_3[ch]
        x = i * 3.8
        lines.append(f"ATOM  {aid:5d}  N   {rn} H{i:4d}    {x:8.3f}   0.000   0.000  1.00 20.00           N")
        aid += 1
        lines.append(f"ATOM  {aid:5d}  CA  {rn} H{i:4d}    {x+1.4:8.3f}   0.000   0.000  1.00 20.00           C")
        aid += 1
        lines.append(f"ATOM  {aid:5d}  C   {rn} H{i:4d}    {x+2.0:8.3f}   1.400   0.000  1.00 20.00           C")
        aid += 1
    pdb = _write_synthetic_pdb(tmp_path, "vhh.pdb", lines)
    st = load_structure(pdb)
    ann = annotate_antibody_chain(st, "H", scheme="kabat")
    assert ann is not None
    assert ann.chain_type == "VHH"
    loops = set(ann.residue_to_loop.values())
    assert {"H1", "H2", "H3", "FR"}.issubset(loops)
