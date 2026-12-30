"""Command-line interface for pyligplot (ligplot, dimplot, antibody, list)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pyligplot import __version__
from pyligplot.api import antibody, dimplot, ligplot
from pyligplot.contacts import ContactParams
from pyligplot.structure import discover_ligands, load_structure


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "-o",
        "--out",
        action="append",
        required=True,
        help="Output file path (.ps, .eps, .svg, .pdf, .png; repeatable)",
    )
    p.add_argument("--contacts-tsv", help="Optional path to write machine-readable contacts TSV")
    p.add_argument(
        "--theme",
        choices=("modern", "classic"),
        default="modern",
        help="Color and typography theme (default: modern)",
    )
    p.add_argument("--title", help="Custom diagram title")
    p.add_argument("--model", type=int, default=1, help="1-based model index (default: 1)")
    p.add_argument("--assembly", dest="assembly_id", help="Biological assembly ID (mmCIF or PDB)")
    p.add_argument(
        "--altloc", help="Preferred alternate conformer ID (default: highest occupancy per residue)"
    )
    p.add_argument(
        "--sasa", action="store_true", help="Draw NACCESS-style Shrake-Rupley SASA shading halos"
    )
    p.add_argument("--no-atom-names", action="store_true", help="Hide atom name labels")
    p.add_argument("--no-legend", action="store_true", help="Hide symbol key/legend")
    p.add_argument("--dpi", type=int, default=250, help="PNG resolution in DPI (default: 250)")
    p.add_argument(
        "--hb-max", type=float, default=3.35, help="Max H-bond D-A distance in A (default: 3.35)"
    )
    p.add_argument(
        "--ha-max", type=float, default=2.70, help="Max H-bond H-A distance in A (default: 2.70)"
    )
    p.add_argument(
        "--nb-max",
        type=float,
        default=3.90,
        help="Max non-bonded/hydrophobic distance in A (default: 3.90)",
    )
    p.add_argument(
        "--nonbonded",
        choices=("hbplus", "apolar"),
        default="hbplus",
        help="Non-bonded contact definition (default: hbplus)",
    )
    p.add_argument("--no-waters", action="store_true", help="Exclude water molecules")
    p.add_argument(
        "--no-filter-waters",
        action="store_true",
        help="Keep all ligand-contacting waters (LIGPLOT only; DIMPLOT/Antibody keep bridging waters only)",
    )
    p.add_argument(
        "--include-salts",
        action="store_true",
        help="Include bystander crystallization buffers/salts in pocket",
    )
    p.add_argument(
        "--no-hydride",
        action="store_true",
        help="Disable Hydride H-placement and use heavy-atom H-bond rules only",
    )
    p.add_argument("--json", action="store_true", help="Print JSON summary metrics to stdout")


def _params_from_args(args: argparse.Namespace) -> ContactParams:
    return ContactParams(
        hb_da_max=args.hb_max,
        hb_ha_max=args.ha_max,
        nb_max=args.nb_max,
        nonbonded_mode=args.nonbonded,
        include_waters=not args.no_waters,
        filter_waters=not args.no_filter_waters,
        include_salts=args.include_salts,
        use_hydride=not args.no_hydride,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyligplot",
        description="Permissive Python LigPlot+ replacement: LIGPLOT, DIMPLOT, and Antibody 2D diagrams.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"pyligplot {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # ligplot
    p_lig = sub.add_parser("ligplot", help="2D protein-ligand interaction diagram")
    p_lig.add_argument("structure", help="Input structure (.pdb, .pdb.gz, .cif, .cif.gz, .bcif)")
    p_lig.add_argument("-l", "--ligand", help="Ligand 3-letter residue name (default: auto-detect)")
    p_lig.add_argument("--chain", help="Ligand chain ID")
    p_lig.add_argument("--res-id", type=int, help="Ligand residue sequence number")
    p_lig.add_argument(
        "--ligand-residues",
        nargs="+",
        metavar="CHAIN:RESID",
        help="Explicit multi-residue ligand list (e.g. E:317 E:318)",
    )
    p_lig.add_argument(
        "--ligand-file", help="Separate docked ligand file (.sdf, .mol, .mol2, .pdb)"
    )
    p_lig.add_argument(
        "--smiles", help="Optional ligand SMILES for exact bond orders and aromaticity"
    )
    p_lig.add_argument(
        "--no-truncate-cofactors", action="store_true", help="Draw large adjacent cofactors in full"
    )
    _add_common_flags(p_lig)

    # dimplot
    p_dim = sub.add_parser(
        "dimplot", help="2D protein-protein, domain-domain, or protein-nucleic acid diagram"
    )
    p_dim.add_argument("structure", help="Input structure (.pdb, .cif, .bcif)")
    p_dim.add_argument(
        "--domain1",
        "-1",
        required=True,
        help="Top domain spec (e.g. 'A', 'A,B', or '1-136:A,338-371:A')",
    )
    p_dim.add_argument("--domain2", "-2", required=True, help="Bottom domain spec")
    p_dim.add_argument(
        "--sequence-order", action="store_true", help="Retain monotonic sequence order on Domain 2"
    )
    p_dim.add_argument(
        "--max-per-row",
        type=int,
        default=10,
        help="Max residues per row before multi-row split (default: 10)",
    )
    p_dim.add_argument(
        "--orientation",
        choices=("landscape", "portrait"),
        default="landscape",
        help="Interface orientation",
    )
    _add_common_flags(p_dim)

    # antibody
    p_ab = sub.add_parser(
        "antibody",
        help="2D Antibody-Antigen diagram with CDR loop coloring (Kabat/Chothia/IMGT/North)",
    )
    p_ab.add_argument("structure", help="Input structure (.pdb, .cif, .bcif)")
    p_ab.add_argument("--heavy", "-H", help="Antibody heavy chain ID (default: auto-detect)")
    p_ab.add_argument("--light", "-L", help="Antibody light chain ID (default: auto-detect)")
    p_ab.add_argument(
        "--antigen",
        "-A",
        help="Antigen chain ID(s), comma-separated (default: auto-detect all contacting)",
    )
    p_ab.add_argument(
        "--scheme",
        choices=("kabat", "chothia", "imgt", "north"),
        default="kabat",
        help="CDR numbering scheme",
    )
    p_ab.add_argument(
        "--pre-numbered",
        action="store_true",
        help="Use PDB residue numbers directly as scheme numbers",
    )
    p_ab.add_argument(
        "--max-per-row",
        type=int,
        default=10,
        help="Max residues per row before multi-row split (default: 10)",
    )
    p_ab.add_argument(
        "--orientation",
        choices=("landscape", "portrait"),
        default="landscape",
        help="Interface orientation",
    )
    _add_common_flags(p_ab)

    # list
    p_list = sub.add_parser("list", help="Inspect chains and discovered ligands in a structure")
    p_list.add_argument("structure", help="Input structure (.pdb, .cif, .bcif)")
    p_list.add_argument("--model", type=int, default=1, help="1-based model index (default: 1)")
    p_list.add_argument(
        "--assembly", dest="assembly_id", help="Biological assembly ID (mmCIF or PDB)"
    )
    p_list.add_argument(
        "--include-buffers", action="store_true", help="Include buffer ions and solvents"
    )
    p_list.add_argument("--json", action="store_true", help="Output JSON")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        st = load_structure(
            args.structure, model=args.model, assembly_id=args.assembly_id, compute_sasa=False
        )
        cands = discover_ligands(st, include_buffers=args.include_buffers, include_metals=True)
        payload = {
            "structure": st.name,
            "protein_chains": sorted(st.protein_chains),
            "nucleic_chains": sorted(st.nucleic_chains),
            "ligands": [
                {
                    "display_name": c.display_name,
                    "category": c.category,
                    "n_heavy_atoms": c.n_heavy_atoms,
                    "covalent_to_polymer": c.covalent_to_polymer,
                    "residues": [r.short_id() for r in c.residues],
                }
                for c in cands
            ],
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"{st.name}: protein={payload['protein_chains']} nucleic={payload['nucleic_chains']}"
            )
            for c in cands:
                cov = " [covalent]" if c.covalent_to_polymer else ""
                print(f"  {c.display_name:28s}  {c.category:16s}  heavy={c.n_heavy_atoms}{cov}")
        return 0

    params = _params_from_args(args)
    if args.command == "ligplot":
        res = ligplot(
            args.structure,
            args.out,
            ligand=args.ligand,
            chain=args.chain,
            res_id=args.res_id,
            ligand_residues=args.ligand_residues,
            ligand_file=args.ligand_file,
            smiles=args.smiles,
            model=args.model,
            assembly_id=args.assembly_id,
            altloc=args.altloc,
            sasa=args.sasa,
            theme=args.theme,
            title=args.title,
            show_atom_names=not args.no_atom_names,
            show_legend=not args.no_legend,
            truncate_cofactors=not args.no_truncate_cofactors,
            params=params,
            dpi=args.dpi,
            contacts_tsv=args.contacts_tsv,
        )
    elif args.command == "dimplot":
        res = dimplot(
            args.structure,
            args.domain1,
            args.domain2,
            args.out,
            model=args.model,
            assembly_id=args.assembly_id,
            altloc=args.altloc,
            sequence_order=args.sequence_order,
            max_per_row=args.max_per_row,
            orientation=args.orientation,
            sasa=args.sasa,
            theme=args.theme,
            title=args.title,
            show_atom_names=not args.no_atom_names,
            show_legend=not args.no_legend,
            params=params,
            dpi=args.dpi,
            contacts_tsv=args.contacts_tsv,
        )
    else:
        res = antibody(
            args.structure,
            args.out,
            heavy=args.heavy,
            light=args.light,
            antigen=args.antigen,
            scheme=args.scheme,
            pre_numbered=args.pre_numbered,
            model=args.model,
            assembly_id=args.assembly_id,
            altloc=args.altloc,
            max_per_row=args.max_per_row,
            orientation=args.orientation,
            sasa=args.sasa,
            theme=args.theme,
            title=args.title,
            show_atom_names=not args.no_atom_names,
            show_legend=not args.no_legend,
            params=params,
            dpi=args.dpi,
            contacts_tsv=args.contacts_tsv,
        )

    m = res.scene.metrics
    summary = {
        "mode": res.scene.mode,
        "title": res.scene.title,
        "outputs": [str(Path(p)) for p in res.output_paths],
        "hbonds": m.n_hbonds,
        "salt_bridges": m.n_salt_bridges,
        "metal_bonds": m.n_metal_bonds,
        "covalent_bonds": m.n_covalent_bonds,
        "disulfide_bonds": m.n_disulfide_bonds,
        "hydrophobic_residues": m.n_hydrophobic_residues,
        "waters": m.n_waters,
        "n_rows": m.n_rows,
        "hard_atom_overlaps": m.hard_atom_overlaps,
        "arc_atom_overlaps": m.arc_atom_overlaps,
        "label_overlaps": m.label_overlaps,
        "hbond_crossings": m.hbond_crossings,
        "hbond_bond_cuts": m.hbond_bond_cuts,
        "warnings": res.scene.warnings,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[{res.scene.mode}] {res.scene.title} | HB={m.n_hbonds} SB={m.n_salt_bridges} "
            f"Metal={m.n_metal_bonds} Cov={m.n_covalent_bonds} Hydro={m.n_hydrophobic_residues} "
            f"H2O={m.n_waters} | overlaps(atom={m.hard_atom_overlaps},arc={m.arc_atom_overlaps},lbl={m.label_overlaps}) "
            f"cross={m.hbond_crossings} -> {', '.join(summary['outputs'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
