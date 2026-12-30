"""Pure-Python antibody CDR loop assignment (Kabat, Chothia, IMGT, North) and Fab/Ag detection."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from pyligplot.models import CDRAnnotation, CDRLoop, CDRScheme, ResidueKey
from pyligplot.structure import LoadedStructure

logger = logging.getLogger(__name__)

# Pre-numbered residue index ranges for Kabat, Chothia, IMGT, and North schemes
_PRENUM_RANGES: dict[CDRScheme, dict[str, list[tuple[CDRLoop, int, int]]]] = {
    "kabat": {
        "H": [("H1", 31, 35), ("H2", 50, 65), ("H3", 95, 102)],
        "L": [("L1", 24, 34), ("L2", 50, 56), ("L3", 89, 97)],
    },
    "chothia": {
        "H": [("H1", 26, 32), ("H2", 52, 56), ("H3", 95, 102)],
        "L": [("L1", 24, 34), ("L2", 50, 56), ("L3", 89, 97)],
    },
    "imgt": {
        "H": [("H1", 27, 38), ("H2", 56, 65), ("H3", 105, 117)],
        "L": [("L1", 27, 38), ("L2", 56, 65), ("L3", 105, 117)],
    },
    "north": {
        "H": [("H1", 23, 35), ("H2", 50, 58), ("H3", 93, 102)],
        "L": [("L1", 24, 34), ("L2", 49, 56), ("L3", 89, 97)],
    },
}

# Conserved FR3 start motifs right after Kabat H2 (typically R/K-F/V/L/I/A-T/S-I/L/M/V-S/T/A)
_FR3_HEAVY_RE = re.compile(r"[RKQH][FVLIAMW][TSNAI][ILVMFA][STNRD]")


@dataclass(frozen=True)
class _VDomainHit:
    chain_type: str  # "H" or "L"
    cys1: int  # 0-based index of conserved Cys23 in sequence
    trp: int  # 0-based index of conserved Trp41 (Kabat H36/L35)
    cys2: int  # 0-based index of conserved Cys104 (Kabat H92/L88)
    fr4: int  # 0-based index of conserved Trp118 / Phe118 (WGxG / FGxG)
    score: float
    is_vhh: bool = False


def _score_v_domain_candidate(seq: str, c1: int, w: int, c2: int, j: int) -> _VDomainHit | None:
    """Score a candidate immunoglobulin V-domain quadruple (Cys23, Trp41, Cys104, W/FGxG)."""
    n = len(seq)
    if not (8 <= w - c1 <= 26):
        return None
    if not (40 <= c2 - w <= 68):
        return None
    if not (3 <= j - c2 <= 40):
        return None
    if j + 3 >= n:
        return None

    # Check FR4 motif W/F-G-x-G (allow rare A/S at position +3 in engineered antibodies)
    fr4_seg = seq[j : j + 4]
    if fr4_seg[0] not in ("W", "F") or fr4_seg[1] != "G" or fr4_seg[3] not in ("G", "A", "S"):
        return None

    heavy_score = 0.0
    light_score = 0.0
    vhh_hint = False

    # FR4 strong chain-type signal: WGxG -> Heavy/VHH, FGxG -> Light
    if fr4_seg[0] == "W":
        heavy_score += 5.0
    else:
        light_score += 5.0
    if fr4_seg[3] == "G":
        heavy_score += 1.5
        light_score += 1.5

    # FR1 around Cys23
    fr1_pre = seq[max(0, c1 - 4) : c1]
    if any(ch in fr1_pre for ch in ("S", "T", "V", "I", "L")):
        heavy_score += 1.0
        light_score += 1.0
    if c1 >= 2 and seq[c1 - 2 : c1] in ("LS", "VS", "IS", "MS", "TS", "AS", "FS", "RS"):
        heavy_score += 1.5
    if c1 >= 2 and seq[c1 - 2 : c1] in ("IT", "VT", "LT", "IS", "VS", "LS"):
        light_score += 1.0

    # FR2 immediately following Trp41
    fr2 = seq[w : min(n, w + 16)]
    if len(fr2) >= 4:
        if fr2[1] in ("V", "I", "F", "L", "M", "A") and fr2[2] in ("R", "K", "Q", "H") and fr2[3] in ("Q", "K", "H", "R"):
            heavy_score += 4.5
        if fr2[1] in ("Y", "F", "L", "H") and fr2[2] in ("Q", "K", "R", "L") and fr2[3] in ("Q", "K", "H", "R"):
            light_score += 4.5
    if "LEW" in fr2 or "MGW" in fr2 or "VGW" in fr2 or "LGW" in fr2 or "IEW" in fr2:
        heavy_score += 3.5
    if any(m in fr2 for m in ("ERE", "QRE", "KERE", "FER", "YER")):
        heavy_score += 3.0
        vhh_hint = True
    if any(m in fr2 for m in ("LLI", "KLL", "PKL", "PQA", "PGK", "PGQ", "VIY", "LIY", "IIY", "MIY")):
        light_score += 3.5

    # FR3 immediately preceding Cys104 (YYC / YFC / FYC / VYC / HWC)
    fr3_pre = seq[max(0, c2 - 3) : c2]
    if len(fr3_pre) >= 2 and fr3_pre[-1] in ("Y", "F", "H"):
        heavy_score += 2.5
        light_score += 2.5
    if len(fr3_pre) >= 2 and fr3_pre[-2] in ("Y", "F", "V", "I", "L", "A"):
        heavy_score += 1.5
        light_score += 1.5

    # Typical Cys104 - Trp41 spacing: Heavy ~55-58, Light ~51-54
    span_wc = c2 - w
    if 52 <= span_wc <= 61:
        heavy_score += 1.5
    if 49 <= span_wc <= 56:
        light_score += 1.5

    # Typical Trp41 - Cys23 spacing: Heavy ~13-15, Light ~11-18
    span_cw = w - c1
    if 11 <= span_cw <= 17:
        heavy_score += 1.0
    if 10 <= span_cw <= 20:
        light_score += 1.0

    # Typical Cys104 + 2 for Heavy (CAR / CAK / CTR / CAS)
    if c2 + 2 < n and seq[c2 + 1] in ("A", "T", "V", "S", "G") and seq[c2 + 2] in ("R", "K", "S", "T", "G", "H"):
        heavy_score += 1.5

    if heavy_score >= light_score:
        best_type, best_score = "H", heavy_score
    else:
        best_type, best_score = "L", light_score

    if best_score < 11.5:
        return None
    return _VDomainHit(
        chain_type=best_type,
        cys1=c1,
        trp=w,
        cys2=c2,
        fr4=j,
        score=best_score,
        is_vhh=(best_type == "H" and vhh_hint),
    )


def _find_v_domains(seq: str) -> list[_VDomainHit]:
    """Locate one or two (for scFv) immunoglobulin V-domains in a protein sequence."""
    n = len(seq)
    if n < 75:
        return []

    cys_pos = [i for i, ch in enumerate(seq) if ch == "C"]
    trp_pos = [i for i, ch in enumerate(seq) if ch == "W"]
    fr4_pos = [
        i
        for i in range(n - 3)
        if seq[i] in ("W", "F") and seq[i + 1] == "G" and seq[i + 3] in ("G", "A", "S")
    ]
    if len(cys_pos) < 2 or not trp_pos or not fr4_pos:
        return []

    hits: list[_VDomainHit] = []
    for c1 in cys_pos:
        for w in trp_pos:
            if not (8 <= w - c1 <= 26):
                continue
            for c2 in cys_pos:
                if not (40 <= c2 - w <= 68):
                    continue
                for j in fr4_pos:
                    if not (3 <= j - c2 <= 40):
                        continue
                    h = _score_v_domain_candidate(seq, c1, w, c2, j)
                    if h is not None:
                        hits.append(h)

    if not hits:
        return []

    # Greedily select highest-scoring non-overlapping V-domains (handles standard Ig and scFv)
    hits.sort(key=lambda h: (-h.score, h.cys1))
    selected: list[_VDomainHit] = []
    for h in hits:
        h_start = max(0, h.cys1 - 22)
        h_end = min(n, h.fr4 + 10)
        if all(h_end <= max(0, s.cys1 - 22) or h_start >= min(n, s.fr4 + 10) for s in selected):
            selected.append(h)
    selected.sort(key=lambda h: h.cys1)
    return selected


def _find_kabat_h2_end(seq: str, w: int, c2: int) -> int:
    """Locate the end index (inclusive) of Kabat CDR-H2 using conserved FR3 start motif."""
    h2_start = w + 14
    # In Kabat, FR3 is 27..33 residues before Cys92 (positions 66..92 + 82A/B/C insertions)
    search_lo = max(h2_start + 12, c2 - 36)
    search_hi = min(c2 - 24, h2_start + 24)
    if search_lo < search_hi:
        segment = seq[search_lo : search_hi + 5]
        m = _FR3_HEAVY_RE.search(segment)
        if m is not None:
            return search_lo + m.start() - 1
    # Standard default: 32 residues before Cys92 (positions 66..92 + 3 insertions)
    return max(h2_start + 14, min(h2_start + 19, c2 - 32 - 1))


def _assign_domain_cdrs(
    residues: list[ResidueKey],
    seq: str,
    hit: _VDomainHit,
    scheme: CDRScheme,
) -> tuple[dict[ResidueKey, CDRLoop], dict[ResidueKey, str]]:
    """Map V-domain sequence positions to CDR loop labels and scheme numbers."""
    n = len(residues)
    c1, w, c2, j = hit.cys1, hit.trp, hit.cys2, hit.fr4
    ctype = hit.chain_type

    if ctype == "H":
        if scheme == "kabat":
            h2_end = _find_kabat_h2_end(seq, w, c2)
            bounds: list[tuple[CDRLoop, int, int]] = [
                ("H1", c1 + 9, w - 1),
                ("H2", w + 14, h2_end),
                ("H3", c2 + 3, j - 1),
            ]
        elif scheme == "chothia":
            h2_end = min(w + 21, _find_kabat_h2_end(seq, w, c2) - 8)
            bounds = [
                ("H1", c1 + 4, w - 4),
                ("H2", w + 16, max(w + 20, h2_end)),
                ("H3", c2 + 3, j - 1),
            ]
        elif scheme == "imgt":
            h2_end = min(w + 23, _find_kabat_h2_end(seq, w, c2) - 6)
            bounds = [
                ("H1", c1 + 4, w - 3),
                ("H2", w + 15, max(w + 21, h2_end)),
                ("H3", c2 + 1, j - 1),
            ]
        else:  # north
            h2_end = min(w + 23, _find_kabat_h2_end(seq, w, c2) - 6)
            bounds = [
                ("H1", c1 + 1, w - 1),
                ("H2", w + 14, max(w + 21, h2_end)),
                ("H3", c2 + 1, j - 1),
            ]
    else:
        if scheme in ("kabat", "chothia"):
            bounds = [
                ("L1", c1 + 1, w - 1),
                ("L2", w + 15, w + 21),
                ("L3", c2 + 1, j - 1),
            ]
        elif scheme == "imgt":
            bounds = [
                ("L1", c1 + 4, w - 3),
                ("L2", w + 15, w + 17),
                ("L3", c2 + 1, j - 1),
            ]
        else:  # north
            bounds = [
                ("L1", c1 + 1, w - 1),
                ("L2", w + 14, w + 21),
                ("L3", c2 + 1, j - 1),
            ]

    dom_start = max(0, c1 - 22)
    dom_end = min(n - 1, j + 11)
    loop_map: dict[ResidueKey, CDRLoop] = {}
    num_map: dict[ResidueKey, str] = {}

    for idx in range(dom_start, dom_end + 1):
        rk = residues[idx]
        assigned: CDRLoop = "FR"
        for loop_name, lo, hi in bounds:
            if lo <= idx <= hi:
                assigned = loop_name
                break
        loop_map[rk] = assigned
        num_map[rk] = f"{rk.res_id}{rk.ins_code}"

    return loop_map, num_map


def annotate_antibody_chain(
    structure: LoadedStructure,
    chain_id: str,
    *,
    scheme: CDRScheme = "kabat",
    forced_type: str | None = None,
    pre_numbered: bool = False,
) -> CDRAnnotation | None:
    """Assign CDR loops (H1-H3, L1-L3, FR) to a chain via sequence anchors or pre-numbering."""
    residues = structure.chain_residues(chain_id, polymer_only=True)
    if not residues:
        return None

    if pre_numbered:
        ctype = forced_type or ("H" if chain_id.upper().startswith("H") else "L")
        ranges = _PRENUM_RANGES[scheme]["H" if ctype in ("H", "VHH") else "L"]
        loop_map: dict[ResidueKey, CDRLoop] = {}
        num_map: dict[ResidueKey, str] = {}
        for rk in residues:
            assigned: CDRLoop = "FR"
            for loop_name, lo, hi in ranges:
                if lo <= rk.res_id <= hi:
                    assigned = loop_name
                    break
            loop_map[rk] = assigned
            num_map[rk] = f"{rk.res_id}{rk.ins_code}"
        return CDRAnnotation(
            chain_id=chain_id,
            chain_type="H" if ctype in ("H", "VHH") else "L",
            scheme=scheme,
            residue_to_loop=loop_map,
            residue_to_scheme_num=num_map,
            ordered_residues=residues,
            method="pre_numbered",
        )

    seq = "".join(structure.residue_one_letter(rk) for rk in residues)
    hits = _find_v_domains(seq)
    if not hits:
        if forced_type in ("H", "L", "VHH"):
            # Fallback to pre-numbered boundaries if user explicitly specified this chain as H/L
            logger.warning(
                "Could not locate conserved Ig anchors in chain %s; falling back to pre-numbered %s ranges.",
                chain_id,
                scheme,
            )
            return annotate_antibody_chain(
                structure, chain_id, scheme=scheme, forced_type=forced_type, pre_numbered=True
            )
        return None

    combined_loops: dict[ResidueKey, CDRLoop] = {rk: "FR" for rk in residues}
    combined_nums: dict[ResidueKey, str] = {rk: f"{rk.res_id}{rk.ins_code}" for rk in residues}

    for hit in hits:
        eff_hit = hit
        if forced_type in ("H", "L") and len(hits) == 1:
            eff_hit = _VDomainHit(
                forced_type, hit.cys1, hit.trp, hit.cys2, hit.fr4, hit.score, hit.is_vhh
            )
        lmap, nmap = _assign_domain_cdrs(residues, seq, eff_hit, scheme)
        combined_loops.update(lmap)
        combined_nums.update(nmap)

    if len(hits) >= 2 and {h.chain_type for h in hits} == {"H", "L"}:
        final_type = "scFv"
    elif hits[0].is_vhh:
        final_type = "VHH"
    else:
        final_type = forced_type if forced_type in ("H", "L") else hits[0].chain_type

    return CDRAnnotation(
        chain_id=chain_id,
        chain_type=final_type,  # type: ignore[arg-type]
        scheme=scheme,
        residue_to_loop=combined_loops,
        residue_to_scheme_num=combined_nums,
        ordered_residues=residues,
        method="sequence",
    )


def _chain_contact_count(structure: LoadedStructure, ch_a: str, ch_b: str, cutoff: float = 5.0) -> int:
    """Count heavy-atom pairs within cutoff between polymer chains ch_a and ch_b."""
    ra = structure.chain_residues(ch_a, polymer_only=True)
    rb = structure.chain_residues(ch_b, polymer_only=True)
    ia = structure.heavy_indices(ra)
    ib = structure.heavy_indices(rb)
    if len(ia) == 0 or len(ib) == 0:
        return 0
    ta = cKDTree(structure.atoms.coord[ia])
    tb = cKDTree(structure.atoms.coord[ib])
    return sum(len(x) for x in ta.query_ball_tree(tb, r=cutoff))


def detect_antibody_antigen(
    structure: LoadedStructure,
    *,
    heavy: str | None = None,
    light: str | None = None,
    antigen: list[str] | None = None,
    scheme: CDRScheme = "kabat",
    pre_numbered: bool = False,
) -> tuple[list[CDRAnnotation], list[str]]:
    """Detect antibody chain(s) (Fab H+L, VHH nanobody, or scFv) and all contacting antigen chains.

    Supports multi-chain antigens, multi-character mmCIF chain IDs, VHH nanobodies, and
    dual-domain scFv constructs without splitting paired Fab H+L chains across separate views.
    """
    all_poly = sorted(structure.polymer_chains)
    annotations: list[CDRAnnotation] = []
    ab_chains: list[str] = []

    if heavy is not None or light is not None:
        if heavy is not None:
            ann_h = annotate_antibody_chain(
                structure, heavy, scheme=scheme, forced_type="H", pre_numbered=pre_numbered
            )
            if ann_h is not None:
                annotations.append(ann_h)
                ab_chains.append(heavy)
        if light is not None:
            ann_l = annotate_antibody_chain(
                structure, light, scheme=scheme, forced_type="L", pre_numbered=pre_numbered
            )
            if ann_l is not None:
                annotations.append(ann_l)
                ab_chains.append(light)
    else:
        # Auto-classify all protein chains
        detected_h: list[CDRAnnotation] = []
        detected_l: list[CDRAnnotation] = []
        detected_scfv: list[CDRAnnotation] = []
        for ch in sorted(structure.protein_chains):
            ann = annotate_antibody_chain(structure, ch, scheme=scheme, pre_numbered=pre_numbered)
            if ann is None:
                continue
            if ann.chain_type == "scFv":
                detected_scfv.append(ann)
            elif ann.chain_type in ("H", "VHH"):
                detected_h.append(ann)
            elif ann.chain_type == "L":
                detected_l.append(ann)

        if detected_h:
            # Prefer chain named 'H' if present, else the first heavy chain that contacts a non-Ab chain
            non_ab = [c for c in all_poly if c not in {a.chain_id for a in detected_h + detected_l + detected_scfv}]
            best_h = detected_h[0]
            best_score = (-1, 0)
            for ah in detected_h:
                ag_contacts = sum(_chain_contact_count(structure, ah.chain_id, ag) for ag in non_ab)
                score = (1 if ag_contacts > 0 else 0, 1 if ah.chain_id == "H" else 0, ag_contacts)
                if score[:2] > best_score or (score[:2] == best_score and ag_contacts > 0):
                    best_h = ah
                    best_score = score[:2]
            annotations.append(best_h)
            ab_chains.append(best_h.chain_id)

            # Pair best_h with its closest interacting Light chain (1-to-1 Fab pairing)
            if detected_l and best_h.chain_type != "VHH":
                best_l = max(detected_l, key=lambda al: _chain_contact_count(structure, best_h.chain_id, al.chain_id))
                if _chain_contact_count(structure, best_h.chain_id, best_l.chain_id) > 0:
                    annotations.append(best_l)
                    ab_chains.append(best_l.chain_id)
        elif detected_scfv:
            annotations.append(detected_scfv[0])
            ab_chains.append(detected_scfv[0].chain_id)
        elif detected_l:
            annotations.append(detected_l[0])
            ab_chains.append(detected_l[0].chain_id)
        else:
            raise ValueError(
                f"Could not auto-detect antibody chains in {structure.name}; pass --heavy / --light explicitly."
            )

    if antigen:
        ag_chains = [c for c in antigen if c in all_poly and c not in ab_chains]
    else:
        # Find ALL non-antibody polymer chains (protein OR nucleic acid) contacting the selected antibody
        other_ab: set[str] = set(ab_chains)
        for ch in sorted(structure.protein_chains):
            if ch not in other_ab:
                ann = annotate_antibody_chain(structure, ch, scheme=scheme, pre_numbered=False)
                if ann is not None:
                    other_ab.add(ch)

        candidates = [c for c in all_poly if c not in other_ab]
        if not candidates:
            # Handle anti-idiotype antibodies where antigen is another Ig chain
            candidates = [c for c in all_poly if c not in ab_chains]

        scored = [
            (sum(_chain_contact_count(structure, ab, ag) for ab in ab_chains), ag)
            for ag in candidates
        ]
        ag_chains = [ag for cnt, ag in sorted(scored, reverse=True) if cnt > 0]

    if not ag_chains:
        raise ValueError(
            f"No antigen chain contacting antibody chains {ab_chains} in {structure.name}; pass --antigen explicitly."
        )

    return annotations, ag_chains
