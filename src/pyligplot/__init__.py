"""pyligplot: Permissive Python implementation of LigPlot+, DIMPLOT, and Antibody 2D diagrams."""

from pyligplot.api import DiagramResult, antibody, dimplot, ligplot, list_ligands
from pyligplot.contacts import ContactParams, detect_interactions
from pyligplot.models import (
    CDRAnnotation,
    ContactSummary,
    InteractionRecord,
    LayoutMetrics,
    LigandCandidate,
    ResidueKey,
    Scene2D,
)
from pyligplot.render import (
    CLASSIC_THEME,
    MODERN_THEME,
    Theme,
    render_postscript,
    render_svg,
    save_scene,
)
from pyligplot.structure import LoadedStructure, discover_ligands, load_structure

__version__ = "0.1.0"

__all__ = [
    "CLASSIC_THEME",
    "MODERN_THEME",
    "CDRAnnotation",
    "ContactParams",
    "ContactSummary",
    "DiagramResult",
    "InteractionRecord",
    "LayoutMetrics",
    "LigandCandidate",
    "LoadedStructure",
    "ResidueKey",
    "Scene2D",
    "Theme",
    "__version__",
    "antibody",
    "detect_interactions",
    "dimplot",
    "discover_ligands",
    "ligplot",
    "list_ligands",
    "load_structure",
    "render_postscript",
    "render_svg",
    "save_scene",
]
