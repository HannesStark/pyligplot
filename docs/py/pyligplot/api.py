"""High-level Python API for LIGPLOT, DIMPLOT, and Antibody 2D interaction diagrams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pyligplot.antibody import detect_antibody_antigen
from pyligplot.contacts import ContactParams, detect_interactions
from pyligplot.layout_dimplot import build_dimplot_scene
from pyligplot.layout_ligplot import build_ligplot_scene
from pyligplot.models import CDRAnnotation, CDRScheme, ContactSummary, LigandCandidate, Scene2D
from pyligplot.render import ThemeName, save_scene, write_contacts_tsv
from pyligplot.structure import (
    LoadedStructure,
    discover_ligands,
    load_structure,
    parse_domain_spec,
    select_ligand_residues,
)


@dataclass
class DiagramResult:
    """Result object returned by ligplot(), dimplot(), and antibody()."""

    scene: Scene2D
    contacts: ContactSummary
    structure: LoadedStructure
    output_paths: list[Path]
    contacts_tsv: Path | None = None
    cdr_annotations: list[CDRAnnotation] | None = None


def list_ligands(
    structure_path: str | Path,
    *,
    model: int = 1,
    assembly_id: str | None = None,
    include_buffers: bool = False,
) -> list[LigandCandidate]:
    """List discovered ligand/cofactor/glycan/metal candidates in a PDB or mmCIF file."""
    st = load_structure(structure_path, model=model, assembly_id=assembly_id, compute_sasa=False)
    return discover_ligands(st, include_buffers=include_buffers, include_metals=True)


def _save_outputs(
    scene: Scene2D,
    contacts: ContactSummary,
    output: str | Path | list[str | Path] | None,
    *,
    theme: ThemeName,
    dpi: int,
    contacts_tsv: str | Path | None,
) -> tuple[list[Path], Path | None]:
    paths: list[Path] = []
    if output is not None:
        raw_list = [output] if isinstance(output, (str, Path)) else list(output)
        for p in raw_list:
            paths.append(save_scene(scene, p, theme=theme, dpi=dpi))
    tsv_path = write_contacts_tsv(contacts, contacts_tsv) if contacts_tsv is not None else None
    return paths, tsv_path


def ligplot(
    structure_path: str | Path,
    output: str | Path | list[str | Path] | None = None,
    *,
    ligand: str | None = None,
    chain: str | None = None,
    res_id: int | None = None,
    ligand_residues: list[str] | None = None,
    ligand_file: str | Path | None = None,
    smiles: str | None = None,
    model: int = 1,
    assembly_id: str | None = None,
    altloc: str | None = None,
    sasa: bool = False,
    theme: ThemeName = "modern",
    title: str | None = None,
    show_atom_names: bool = True,
    show_legend: bool = True,
    truncate_cofactors: bool = True,
    params: ContactParams | None = None,
    dpi: int = 250,
    contacts_tsv: str | Path | None = None,
) -> DiagramResult:
    """Generate a 2D LIGPLOT protein-ligand interaction diagram."""
    st = load_structure(
        structure_path,
        model=model,
        assembly_id=assembly_id,
        altloc=altloc,
        ligand_file=ligand_file,
        compute_sasa=sasa,
    )
    if (
        ligand_file is not None
        and st.external_ligand_key is not None
        and ligand is None
        and res_id is None
        and ligand_residues is None
    ):
        lig_res = [st.external_ligand_key]
    else:
        lig_res = select_ligand_residues(
            st,
            ligand=ligand,
            chain=chain,
            res_id=res_id,
            ligand_residues=ligand_residues,
        )
    cs = detect_interactions(
        st, lig_res, side_b_residues=None, mode="ligplot", smiles=smiles, params=params
    )
    scene = build_ligplot_scene(
        st,
        lig_res,
        cs,
        smiles=smiles,
        title=title,
        show_sasa=sasa,
        show_atom_names=show_atom_names,
        show_legend=show_legend,
        truncate_cofactors=truncate_cofactors,
    )
    out_paths, tsv_path = _save_outputs(
        scene, cs, output, theme=theme, dpi=dpi, contacts_tsv=contacts_tsv
    )
    return DiagramResult(
        scene=scene, contacts=cs, structure=st, output_paths=out_paths, contacts_tsv=tsv_path
    )


def dimplot(
    structure_path: str | Path,
    domain1: str,
    domain2: str,
    output: str | Path | list[str | Path] | None = None,
    *,
    model: int = 1,
    assembly_id: str | None = None,
    altloc: str | None = None,
    sequence_order: bool = False,
    max_per_row: int = 10,
    orientation: Literal["landscape", "portrait"] = "landscape",
    sasa: bool = False,
    theme: ThemeName = "modern",
    title: str | None = None,
    show_atom_names: bool = True,
    show_legend: bool = True,
    params: ContactParams | None = None,
    dpi: int = 250,
    contacts_tsv: str | Path | None = None,
) -> DiagramResult:
    """Generate a 2D DIMPLOT protein-protein, domain-domain, or protein-nucleic acid diagram."""
    st = load_structure(
        structure_path,
        model=model,
        assembly_id=assembly_id,
        altloc=altloc,
        compute_sasa=sasa,
    )
    d1_res = parse_domain_spec(st, domain1)
    d2_res = parse_domain_spec(st, domain2)
    cs = detect_interactions(st, d1_res, d2_res, mode="dimplot", params=params)
    scene = build_dimplot_scene(
        st,
        d1_res,
        d2_res,
        cs,
        mode="dimplot",
        title=title or f"{st.name} : {domain1} vs {domain2}",
        domain1_label=domain1,
        domain2_label=domain2,
        sequence_order=sequence_order,
        max_per_row=max_per_row,
        orientation=orientation,
        show_sasa=sasa,
        show_atom_names=show_atom_names,
        show_legend=show_legend,
    )
    out_paths, tsv_path = _save_outputs(
        scene, cs, output, theme=theme, dpi=dpi, contacts_tsv=contacts_tsv
    )
    return DiagramResult(
        scene=scene, contacts=cs, structure=st, output_paths=out_paths, contacts_tsv=tsv_path
    )


def antibody(
    structure_path: str | Path,
    output: str | Path | list[str | Path] | None = None,
    *,
    heavy: str | None = None,
    light: str | None = None,
    antigen: list[str] | str | None = None,
    scheme: CDRScheme = "kabat",
    pre_numbered: bool = False,
    model: int = 1,
    assembly_id: str | None = None,
    altloc: str | None = None,
    max_per_row: int = 10,
    orientation: Literal["landscape", "portrait"] = "landscape",
    sasa: bool = False,
    theme: ThemeName = "modern",
    title: str | None = None,
    show_atom_names: bool = True,
    show_legend: bool = True,
    params: ContactParams | None = None,
    dpi: int = 250,
    contacts_tsv: str | Path | None = None,
) -> DiagramResult:
    """Generate a 2D Antibody-Antigen interaction diagram with CDR loop labeling and coloring."""
    st = load_structure(
        structure_path,
        model=model,
        assembly_id=assembly_id,
        altloc=altloc,
        compute_sasa=sasa,
    )
    ag_list: list[str] | None = None
    if isinstance(antigen, str):
        ag_list = [c.strip() for c in antigen.replace("&", ",").split(",") if c.strip()]
    elif antigen is not None:
        ag_list = list(antigen)

    anns, ag_chains = detect_antibody_antigen(
        st,
        heavy=heavy,
        light=light,
        antigen=ag_list,
        scheme=scheme,
        pre_numbered=pre_numbered,
    )

    # Order antibody residues: Heavy chain(s) first, then Light chain(s), strictly in sequence order
    ab_residues = []
    ab_labels = []
    for ann in anns:
        ab_residues.extend(ann.ordered_residues)
        ab_labels.append(f"{ann.chain_id}({ann.chain_type})")

    ag_residues = []
    for ag_ch in ag_chains:
        ag_residues.extend(st.chain_residues(ag_ch, polymer_only=True))

    cs = detect_interactions(st, ag_residues, ab_residues, mode="antibody", params=params)
    ag_label = "+".join(ag_chains)
    ab_label = "+".join(ab_labels)
    scene = build_dimplot_scene(
        st,
        ag_residues,
        ab_residues,
        cs,
        mode="antibody",
        title=title or f"{st.name} : Ag({ag_label}) vs Ab({ab_label}) [{scheme.upper()}]",
        domain1_label=f"Antigen ({ag_label})",
        domain2_label=f"Antibody ({ab_label})",
        sequence_order=True,
        max_per_row=max_per_row,
        orientation=orientation,
        cdr_annotations=anns,
        show_sasa=sasa,
        show_atom_names=show_atom_names,
        show_legend=show_legend,
    )
    out_paths, tsv_path = _save_outputs(
        scene, cs, output, theme=theme, dpi=dpi, contacts_tsv=contacts_tsv
    )
    return DiagramResult(
        scene=scene,
        contacts=cs,
        structure=st,
        output_paths=out_paths,
        contacts_tsv=tsv_path,
        cdr_annotations=anns,
    )
