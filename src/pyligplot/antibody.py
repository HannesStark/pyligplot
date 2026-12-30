"""Pure-Python antibody CDR loop assignment (Kabat, Chothia, IMGT, North) and Fab/Ag detection."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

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

# Conserved FR3 / FR2 / FR4 motifs for sequence-based CDR assignment
_FR3_HEAVY_RE = re.compile(r"[RKQ][FVLIAM][TSNA][ILVMF][STNRDKAV]")
_FR3_LIGHT_RE = re.compile(r"[GS][VILMF][PA][DNSAE][RKH]")
_FR2_HEAVY_LEW_RE = re.compile(r"[LVIMQ][EGQR][WFYLV]")
_FR2_LIGHT_LIY_RE = re.compile(r"[ILVM][ILVM][IYFH]")
# Downstream FR4 anchors when conserved W118/F118+G119 is disordered or mutated (e.g. camelid VHH QGTQVTVS)
_FR4_HEAVY_TAIL_RE = re.compile(r"[QRKESG][G][TS][LMVIQTA][VLIM]TV[SA]")
_FR4_LIGHT_TAIL_RE = re.compile(r"[QRKESG][G][TS][KRQ][LVIM][EDTV][ILV][KR]")


@dataclass(frozen=True)
class _VDomainHit:
    chain_type: str  # "H" or "L"
    cys1: int  # 0-based index of conserved Cys23 in sequence (may be estimated if N-term truncated)
    trp: int  # 0-based index of conserved Trp41 (Kabat H36/L35)
    cys2: int  # 0-based index of conserved Cys104 (Kabat H92/L88)
    fr4: int  # 0-based index of first modeled FR4 residue (W/F118 if intact, else G119 or X120)
    score: float
    is_vhh: bool = False
    cys1_estimated: bool = False
    fr4_missing_prefix: int = 0  # 0=intact WGxG/FGxG, 1=missing W/F only, 2=missing W/F and G


def _score_fr4_context(seq: str, j: int, missing_prefix: int = 0) -> tuple[float, float]:
    """Score downstream FR4 J-region motif (e.g. WGQGTLVTVS / FGQGTKLEIK) for Heavy vs Light.

    When W118/G119 (or F118/G119) is disordered in crystal structures, ``missing_prefix``
    (1 or 2) aligns ``seq[j:]`` to canonical FR4 offset ``missing_prefix`` without stepping
    backward into CDR3.
    """
    n = len(seq)
    h_sc = 0.0
    l_sc = 0.0

    def _at(canon_off: int) -> str:
        idx = j + canon_off - missing_prefix
        return seq[idx] if 0 <= idx < n else ""

    # Position +4: strongly conserved Thr in both Heavy and Light FR4
    if _at(4) in ("T", "S"):
        h_sc += 2.0
        l_sc += 2.0
    # Heavy FR4: T-[LMVIQTA]-[VLIM]-T-V-S
    if _at(5) in ("L", "M", "V", "T", "Q", "I", "S"):
        h_sc += 1.2
    if _at(6) in ("V", "L", "I", "M"):
        h_sc += 1.2
    if _at(7) in ("T", "S"):
        h_sc += 1.2
    if _at(8) in ("V", "I", "L"):
        h_sc += 1.2
    if _at(9) in ("S", "A", "T"):
        h_sc += 0.8

    # Light FR4: T-[KRQ]-[LVIM]-[EDTV]-[ILV]-[KR]
    if _at(5) in ("K", "R", "Q", "L"):
        l_sc += 1.4
    if _at(6) in ("L", "V", "I", "M"):
        l_sc += 1.2
    if _at(7) in ("E", "D", "T", "V"):
        l_sc += 1.4
    if _at(8) in ("I", "L", "V"):
        l_sc += 1.2
    if _at(9) in ("K", "R", "L"):
        l_sc += 1.0
    return h_sc, l_sc


def _score_v_domain_candidate(
    seq: str,
    c1: int,
    w: int,
    c2: int,
    j: int,
    *,
    cys1_estimated: bool = False,
    fr4_missing_prefix: int = 0,
) -> _VDomainHit | None:
    """Score a candidate immunoglobulin V-domain quadruple (Cys23, Trp41, Cys104, FR4)."""
    n = len(seq)
    if not cys1_estimated and not (5 <= w - c1 <= 26):
        return None
    if not (30 <= c2 - w <= 68):
        return None
    if not (2 <= j - c2 <= 50):
        return None
    if j + (4 - fr4_missing_prefix) > n:
        return None

    h_fr4_ctx, l_fr4_ctx = _score_fr4_context(seq, j, missing_prefix=fr4_missing_prefix)
    heavy_score = 0.0
    light_score = 0.0
    vhh_hint = False

    if fr4_missing_prefix == 0:
        fr4_seg = seq[j : j + 4]
        if fr4_seg[0] == "W" and fr4_seg[1] == "G" and fr4_seg[3] in ("G", "A", "S"):
            heavy_score += 5.0
        elif fr4_seg[0] == "F" and fr4_seg[1] == "G" and fr4_seg[3] in ("G", "A", "S"):
            light_score += 5.0
        elif (
            fr4_seg[1] == "G"
            and fr4_seg[3] == "G"
            and fr4_seg[0] in ("L", "V", "Y", "I", "H")
            and max(h_fr4_ctx, l_fr4_ctx) >= 4.0
        ):
            heavy_score += 1.8 if h_fr4_ctx >= l_fr4_ctx else 0.5
            light_score += 1.8 if l_fr4_ctx > h_fr4_ctx else 0.5
        else:
            return None
        if fr4_seg[3] == "G":
            heavy_score += 1.5
            light_score += 1.5
    else:
        # Disordered W/F118 (+ optional G119): require strong canonical FR4 tail context (e.g. QGTQVTVS)
        g_pos = j + (3 - fr4_missing_prefix)
        if g_pos >= n or seq[g_pos] != "G" or max(h_fr4_ctx, l_fr4_ctx) < 5.5:
            return None
        heavy_score += (1.5 if h_fr4_ctx >= l_fr4_ctx else 0.3) + 1.5
        light_score += (1.5 if l_fr4_ctx > h_fr4_ctx else 0.3) + 1.5

    heavy_score += h_fr4_ctx
    light_score += l_fr4_ctx

    # FR1 around Cys23
    if not cys1_estimated and 0 <= c1 < n:
        fr1_pre = seq[max(0, c1 - 4) : c1]
        if any(ch in fr1_pre for ch in ("S", "T", "V", "I", "L")):
            heavy_score += 1.0
            light_score += 1.0
        if c1 >= 2 and seq[c1 - 2 : c1] in ("LS", "VS", "IS", "MS", "TS", "AS", "FS", "RS"):
            heavy_score += 1.5
        if c1 >= 2 and seq[c1 - 2 : c1] in ("IT", "VT", "LT", "IS", "VS", "LS"):
            light_score += 1.0

    # FR2 immediately following Trp41 (distinguish Heavy/VHH W[VIFYLM][RK]Q from Light W[YFLH][QKL][QK])
    fr2 = seq[w : min(n, w + 16)]
    has_vh_lew = any(m in fr2 for m in ("LEW", "MGW", "VGW", "LGW", "IEW", "VEW"))
    has_vhh_hallmark = any(m in fr2 for m in ("ERE", "QRE", "KERE", "EKE", "FER", "YER", "QRL"))
    if len(fr2) >= 4:
        if (
            fr2[1] in ("V", "I", "F", "Y", "L", "M", "A")
            and fr2[2] in ("R", "K")
            and fr2[3] in ("Q", "K", "H", "R")
        ):
            heavy_score += 4.5
            # Only flag VHH from W[FY]R when canonical VH GLEW/MGW/VGW is absent (prevents misclassifying Fab VH!)
            if fr2[1] in ("F", "Y") and fr2[2] == "R" and not has_vh_lew:
                vhh_hint = True
        if (
            fr2[1] in ("Y", "F", "L", "H")
            and fr2[2] in ("Q", "K", "L")
            and fr2[3] in ("Q", "K", "H", "R")
        ):
            light_score += 4.5
    if has_vh_lew:
        heavy_score += 3.5
    if has_vhh_hallmark:
        heavy_score += 4.5
        vhh_hint = True
    if any(
        m in fr2 for m in ("LLI", "KLL", "PKL", "PQA", "PGK", "PGQ", "VIY", "LIY", "IIY", "MIY")
    ):
        light_score += 3.5

    # FR3 immediately preceding Cys104 (YYC / YFC / FYC / VYC / HWC)
    fr3_pre = seq[max(0, c2 - 3) : c2]
    if len(fr3_pre) >= 2 and fr3_pre[-1] in ("Y", "F", "H"):
        heavy_score += 2.5
        light_score += 2.5
    if len(fr3_pre) >= 2 and fr3_pre[-2] in ("Y", "F", "V", "I", "L", "A"):
        heavy_score += 1.5
        light_score += 1.5

    span_wc = c2 - w
    if 52 <= span_wc <= 61:
        heavy_score += 1.5
    if 49 <= span_wc <= 56:
        light_score += 1.5

    if not cys1_estimated:
        span_cw = w - c1
        if 11 <= span_cw <= 17:
            heavy_score += 1.0
        if 10 <= span_cw <= 20:
            light_score += 1.0

    if (
        c2 + 2 < n
        and seq[c2 + 1] in ("A", "T", "V", "S", "G")
        and seq[c2 + 2] in ("R", "K", "S", "T", "G", "H")
    ):
        heavy_score += 1.5

    if heavy_score >= light_score:
        best_type, best_score = "H", heavy_score
    else:
        best_type, best_score = "L", light_score

    min_thresh = 16.5 if cys1_estimated else 13.5
    if best_score < min_thresh:
        return None
    return _VDomainHit(
        chain_type=best_type,
        cys1=c1,
        trp=w,
        cys2=c2,
        fr4=j,
        score=best_score,
        is_vhh=(best_type == "H" and vhh_hint),
        cys1_estimated=cys1_estimated,
        fr4_missing_prefix=fr4_missing_prefix,
    )


def _find_v_domains(seq: str) -> list[_VDomainHit]:
    """Locate one or two (for scFv) immunoglobulin V-domains in a protein sequence."""
    n = len(seq)
    if n < 65:
        return []

    cys_pos = [i for i, ch in enumerate(seq) if ch == "C"]
    trp_pos = [i for i, ch in enumerate(seq) if ch == "W"]
    # Collect (first_present_fr4_idx, missing_prefix) candidates
    fr4_candidates: dict[tuple[int, int], None] = {}
    for i in range(n - 3):
        if (
            seq[i] in ("W", "F", "L", "V", "Y", "I", "H")
            and seq[i + 1] == "G"
            and seq[i + 3] in ("G", "A", "S")
        ):
            fr4_candidates[(i, 0)] = None

    # Disordered FR4 starts (e.g. camelid VHH 7C8W ...HYDY|QGTQVTVS or 6X03 ...CAA|GQGTQVTVS):
    # Anchor fr4 at the FIRST PRESENT FR4 residue so modeled CDR3 residues are never consumed into FR4!
    for pat in (_FR4_HEAVY_TAIL_RE, _FR4_LIGHT_TAIL_RE):
        for m in pat.finditer(seq):
            ms = m.start()
            if (
                ms >= 2
                and seq[ms - 2] in ("W", "F", "L", "V", "Y", "I", "H")
                and seq[ms - 1] == "G"
            ):
                continue  # Already covered as intact (ms - 2, 0)
            if ms >= 1 and seq[ms - 1] == "G":
                fr4_candidates[(ms - 1, 1)] = None
            else:
                fr4_candidates[(ms, 2)] = None

    fr4_pos = sorted(fr4_candidates.keys())
    if not trp_pos or not fr4_pos or not cys_pos:
        return []

    hits: list[_VDomainHit] = []
    if len(cys_pos) >= 2:
        for c1 in cys_pos:
            for w in trp_pos:
                if not (5 <= w - c1 <= 26):
                    continue
                for c2 in cys_pos:
                    if not (30 <= c2 - w <= 68):
                        continue
                    for j, miss_pre in fr4_pos:
                        if not (2 <= j - c2 <= 50):
                            continue
                        h = _score_v_domain_candidate(
                            seq, c1, w, c2, j, cys1_estimated=False, fr4_missing_prefix=miss_pre
                        )
                        if h is not None:
                            hits.append(h)

    if not hits:
        for w in trp_pos:
            if w > 30:
                continue
            for c2 in cys_pos:
                if not (30 <= c2 - w <= 68):
                    continue
                for j, miss_pre in fr4_pos:
                    if not (2 <= j - c2 <= 50):
                        continue
                    h = _score_v_domain_candidate(
                        seq, w - 14, w, c2, j, cys1_estimated=True, fr4_missing_prefix=miss_pre
                    )
                    if h is not None:
                        hits.append(h)

    if not hits:
        return []

    # Sort by highest score; break ties toward later FR4 (prevents internal WGxG in H3 truncating H3)
    hits.sort(key=lambda h: (-h.score, -h.fr4, h.cys1))
    selected: list[_VDomainHit] = []
    for h in hits:
        # Use core V-domain bounds [cys1..fr4] so disordered-linker scFvs are never suppressed
        h_core_lo = max(0, h.cys1)
        h_core_hi = h.fr4
        if all(h_core_hi + 2 <= max(0, s.cys1) or h_core_lo >= s.fr4 + 2 for s in selected):
            selected.append(h)
    selected.sort(key=lambda h: h.trp)
    return selected


def _find_heavy_h2_bounds(seq: str, w: int, c2: int) -> tuple[int, int]:
    """Locate Kabat CDR-H2 inclusive start (pos 50) and end (pos 65) indices."""
    # Start: normally w + 14, or 5 residues after conserved FR2 LEW/ERE motif (handles missing FR2 residues)
    h2_start = w + 14
    lew_lo = max(w + 5, 0)
    lew_hi = min(len(seq), w + 14)
    best_lew: int | None = None
    for m in _FR2_HEAVY_LEW_RE.finditer(seq[lew_lo:lew_hi]):
        pos = lew_lo + m.start()
        if best_lew is None or abs(pos - (w + 9)) < abs(best_lew - (w + 9)):
            best_lew = pos
    if best_lew is not None and abs(best_lew - (w + 9)) <= 3:
        h2_start = best_lew + 5

    # End: immediately before conserved FR3 start (Kabat pos 66: R/K-F/V/L/I-T/S-I/L/M/V-S/T/K)
    # Standard Kabat FR3 (pos 66..91 + 82A/B/C insertions) is 29 residues before Cys92 (c2 - 29)
    search_lo = max(h2_start + 13, c2 - 35)
    search_hi = min(c2 - 23, h2_start + 23)
    best_end: int | None = None
    best_score = -1.0
    if search_lo < search_hi:
        segment = seq[search_lo : min(len(seq), search_hi + 5)]
        for m in _FR3_HEAVY_RE.finditer(segment):
            fr3_start = search_lo + m.start()
            h2_len = fr3_start - h2_start
            if not (14 <= h2_len <= 22):
                continue
            cand_seg = seq[fr3_start : fr3_start + 5]
            sc = 10.0 - 0.35 * abs((c2 - fr3_start) - 29)
            if cand_seg[0] in ("R", "K"):
                sc += 2.0
            if cand_seg[1] in ("F", "V", "L", "I"):
                sc += 1.5
            if cand_seg[2] in ("T", "S"):
                sc += 1.5
            if cand_seg[4] in ("S", "T"):
                sc += 1.0
            if fr3_start >= 2 and seq[fr3_start - 2] in ("K", "Q", "R", "E", "D", "N"):
                sc += 1.0
            if sc > best_score:
                best_score = sc
                best_end = fr3_start - 1

    if best_end is not None:
        return h2_start, best_end

    # Fallback: 29 residues of FR3 before Cys92 -> h2_end = c2 - 30 (clamped to 16..19 aa H2)
    return h2_start, max(h2_start + 15, min(h2_start + 19, c2 - 30))


def _find_light_l2_bounds(seq: str, w: int, c2: int) -> tuple[int, int]:
    """Locate Kabat CDR-L2 inclusive start (pos 50) and end (pos 56) indices."""
    l2_start = w + 15
    liy_lo = max(w + 7, 0)
    liy_hi = min(len(seq), w + 15)
    best_liy: int | None = None
    for m in _FR2_LIGHT_LIY_RE.finditer(seq[liy_lo:liy_hi]):
        pos = liy_lo + m.start()
        if best_liy is None or abs(pos - (w + 11)) < abs(best_liy - (w + 11)):
            best_liy = pos
    if best_liy is not None and abs(best_liy - (w + 11)) <= 3:
        l2_start = best_liy + 4

    # Search conserved FR3 G[VI]P[DSA]R motif after L2 (supports variable-length lambda L2!)
    search_lo = l2_start + 6
    search_hi = min(c2 - 24, l2_start + 13)
    if search_lo < search_hi:
        segment = seq[search_lo : min(len(seq), search_hi + 5)]
        best_fr3: int | None = None
        for m in _FR3_LIGHT_RE.finditer(segment):
            pos = search_lo + m.start()
            if best_fr3 is None or abs((pos - l2_start) - 7) < abs((best_fr3 - l2_start) - 7):
                best_fr3 = pos
        if best_fr3 is not None:
            return l2_start, best_fr3 - 1
    return l2_start, l2_start + 6


def _ins_letters(count: int) -> list[str]:
    """Generate insertion code suffixes A, B, ..., Z, AA, AB, ..."""
    out: list[str] = []
    for k in range(count):
        if k < 26:
            out.append(chr(ord("A") + k))
        else:
            q, r = divmod(k - 26, 26)
            out.append(chr(ord("A") + q) + chr(ord("A") + r))
    return out


def _number_interval_imgt(lo: int, hi: int, start_num: int, end_num: int) -> dict[int, str]:
    """Assign IMGT symmetric gapped/inserted numbers across [lo..hi] inclusive."""
    length = hi - lo + 1
    if length <= 0:
        return {}
    capacity = end_num - start_num + 1
    if length <= capacity:
        left_n = (length + 1) // 2
        right_n = length - left_n
        mapping: dict[int, str] = {}
        for k in range(left_n):
            mapping[lo + k] = str(start_num + k)
        for k in range(right_n):
            mapping[hi - right_n + 1 + k] = str(end_num - right_n + 1 + k)
        return mapping

    extra = length - capacity
    # Official IMGT rule: midpoint sits at (capacity + 1) // 2 (111 for 105..117);
    # extra insertions alternate symmetrically between mid_left (111A..) and mid_left+1 (112B, 112A),
    # assigning an odd extra insertion to the right side (112A / 112.1) per IMGT CDR3 chart.
    mid_left = start_num + ((capacity + 1) // 2) - 1
    ins_right = (extra + 1) // 2
    ins_left = extra - ins_right
    mapping = {}
    idx = lo
    for num in range(start_num, mid_left + 1):
        mapping[idx] = str(num)
        idx += 1
    for code in _ins_letters(ins_left):
        mapping[idx] = f"{mid_left}{code}"
        idx += 1
    for code in reversed(_ins_letters(ins_right)):
        mapping[idx] = f"{mid_left + 1}{code}"
        idx += 1
    for num in range(mid_left + 1, end_num + 1):
        if idx <= hi:
            mapping[idx] = str(num)
            idx += 1
    return mapping


def _number_interval_kabat(
    lo: int,
    hi: int,
    start_num: int,
    end_num: int,
    ins_after: int,
) -> dict[int, str]:
    """Assign Kabat/Chothia numbers across [lo..hi] inclusive with insertions after ins_after."""
    length = hi - lo + 1
    if length <= 0:
        return {}
    capacity = end_num - start_num + 1
    mapping: dict[int, str] = {}
    if length <= capacity:
        # Fill prefix up to ins_after, then anchor suffix to end_num
        prefix_cap = ins_after - start_num + 1
        suffix_cap = end_num - ins_after
        if length <= prefix_cap:
            for k in range(length):
                mapping[lo + k] = str(start_num + k)
            return mapping
        pre_n = min(prefix_cap, length)
        suf_n = length - pre_n
        # Prefer keeping suffix anchored at end_num when shorter than capacity
        if suf_n < suffix_cap and pre_n == prefix_cap:
            for k in range(pre_n):
                mapping[lo + k] = str(start_num + k)
            for k in range(suf_n):
                mapping[lo + pre_n + k] = str(end_num - suf_n + 1 + k)
        else:
            for k in range(length):
                mapping[lo + k] = str(start_num + k)
        return mapping

    extra = length - capacity
    idx = lo
    for num in range(start_num, ins_after + 1):
        mapping[idx] = str(num)
        idx += 1
    for code in _ins_letters(extra):
        mapping[idx] = f"{ins_after}{code}"
        idx += 1
    for num in range(ins_after + 1, end_num + 1):
        if idx <= hi:
            mapping[idx] = str(num)
            idx += 1
    return mapping


def _assign_domain_cdrs(
    residues: list[ResidueKey],
    seq: str,
    hit: _VDomainHit,
    scheme: CDRScheme,
) -> tuple[dict[ResidueKey, CDRLoop], dict[ResidueKey, str]]:
    """Map V-domain sequence positions to canonical CDR loops and real scheme numbers."""
    n = len(residues)
    c1, w, c2, j = hit.cys1, hit.trp, hit.cys2, hit.fr4
    ctype = hit.chain_type

    dom_start = max(0, (c1 if c1 >= 0 else 0) - 22)
    dom_end = min(n - 1, j + 11)

    if ctype == "H":
        h2_start, kabat_h2_end = _find_heavy_h2_bounds(seq, w, c2)
        if scheme == "kabat":
            bounds: list[tuple[CDRLoop, int, int]] = [
                ("H1", c1 + 9, w - 1),
                ("H2", h2_start, kabat_h2_end),
                ("H3", c2 + 3, j - 1),
            ]
        elif scheme == "chothia":
            # Canonical Chothia H2 = Kabat 52..56 -> end = kabat_h2_end - 9
            bounds = [
                ("H1", c1 + 4, w - 4),
                ("H2", h2_start + 2, max(h2_start + 2, kabat_h2_end - 9)),
                ("H3", c2 + 3, j - 1),
            ]
        elif scheme == "imgt":
            # Canonical IMGT H2 = Kabat 51..57 (IMGT 56..65) -> end = kabat_h2_end - 8
            bounds = [
                ("H1", c1 + 4, w - 3),
                ("H2", h2_start + 1, max(h2_start + 1, kabat_h2_end - 8)),
                ("H3", c2 + 1, j - 1),
            ]
        else:  # north
            # Canonical North H2 = Kabat 50..58 -> end = kabat_h2_end - 7
            bounds = [
                ("H1", c1 + 1, w - 1),
                ("H2", h2_start, max(h2_start, kabat_h2_end - 7)),
                ("H3", c2 + 1, j - 1),
            ]

        idx_to_num: dict[int, str] = {}
        if scheme == "imgt":
            # IMGT anchors: Cys23, Trp41, Cys104, Trp118
            for idx in range(dom_start, min(c1, n)):
                idx_to_num[idx] = str(23 - (c1 - idx))
            if 0 <= c1 < n:
                idx_to_num[c1] = "23"
            for k in range(1, 4):
                if 0 <= c1 + k < w:
                    idx_to_num[c1 + k] = str(23 + k)
            idx_to_num.update(_number_interval_imgt(max(0, c1 + 4), w - 3, 27, 38))
            if w - 2 >= 0:
                idx_to_num[w - 2] = "39"
            if w - 1 >= 0:
                idx_to_num[w - 1] = "40"
            idx_to_num[w] = "41"
            idx_to_num.update(_number_interval_kabat(w + 1, h2_start, 42, 55, 55))
            imgt_h2_end = max(h2_start + 1, kabat_h2_end - 8)
            idx_to_num.update(_number_interval_imgt(h2_start + 1, imgt_h2_end, 56, 65))
            idx_to_num.update(_number_interval_kabat(imgt_h2_end + 1, c2 - 1, 66, 103, 85))
            idx_to_num[c2] = "104"
            idx_to_num.update(_number_interval_imgt(c2 + 1, j - 1, 105, 117))
            for idx in range(j, dom_end + 1):
                idx_to_num[idx] = str(118 + hit.fr4_missing_prefix + (idx - j))
        else:
            # Kabat / Chothia / North Heavy numbering anchors: Cys22, Trp36, Cys92, Trp103
            for idx in range(dom_start, min(c1, n)):
                idx_to_num[idx] = str(22 - (c1 - idx))
            if 0 <= c1 < n:
                idx_to_num[c1] = "22"
            h1_ins = 31 if scheme == "chothia" else 35
            for k in range(1, 9):
                if 0 <= c1 + k < w:
                    idx_to_num[c1 + k] = str(22 + k)
            idx_to_num.update(_number_interval_kabat(max(0, c1 + 9), w - 1, 31, 35, h1_ins))
            idx_to_num[w] = "36"
            idx_to_num.update(_number_interval_kabat(w + 1, h2_start - 1, 37, 49, 49))
            idx_to_num.update(_number_interval_kabat(h2_start, kabat_h2_end, 50, 65, 52))
            idx_to_num.update(_number_interval_kabat(kabat_h2_end + 1, c2 - 1, 66, 91, 82))
            idx_to_num[c2] = "92"
            if c2 + 1 < j:
                idx_to_num[c2 + 1] = "93"
            if c2 + 2 < j:
                idx_to_num[c2 + 2] = "94"
            idx_to_num.update(_number_interval_kabat(c2 + 3, j - 1, 95, 102, 100))
            for idx in range(j, dom_end + 1):
                idx_to_num[idx] = str(103 + hit.fr4_missing_prefix + (idx - j))
    else:
        l2_start, kabat_l2_end = _find_light_l2_bounds(seq, w, c2)
        if scheme in ("kabat", "chothia"):
            bounds = [
                ("L1", c1 + 1, w - 1),
                ("L2", l2_start, kabat_l2_end),
                ("L3", c2 + 1, j - 1),
            ]
        elif scheme == "imgt":
            # IMGT L2 = Kabat 50..52 (3 aa for kappa, up to 7 aa for variable-length lambda L2)
            bounds = [
                ("L1", c1 + 4, w - 3),
                ("L2", l2_start, max(l2_start + 2, kabat_l2_end - 4)),
                ("L3", c2 + 1, j - 1),
            ]
        else:  # north
            bounds = [
                ("L1", c1 + 1, w - 1),
                ("L2", l2_start - 1, kabat_l2_end),
                ("L3", c2 + 1, j - 1),
            ]

        idx_to_num = {}
        if scheme == "imgt":
            for idx in range(dom_start, min(c1, n)):
                idx_to_num[idx] = str(23 - (c1 - idx))
            if 0 <= c1 < n:
                idx_to_num[c1] = "23"
            for k in range(1, 4):
                if 0 <= c1 + k < w:
                    idx_to_num[c1 + k] = str(23 + k)
            idx_to_num.update(_number_interval_imgt(max(0, c1 + 4), w - 3, 27, 38))
            if w - 2 >= 0:
                idx_to_num[w - 2] = "39"
            if w - 1 >= 0:
                idx_to_num[w - 1] = "40"
            idx_to_num[w] = "41"
            idx_to_num.update(_number_interval_kabat(w + 1, l2_start - 1, 42, 55, 55))
            imgt_l2_end = max(l2_start + 2, kabat_l2_end - 4)
            idx_to_num.update(_number_interval_imgt(l2_start, imgt_l2_end, 56, 65))
            idx_to_num.update(_number_interval_kabat(imgt_l2_end + 1, c2 - 1, 66, 103, 85))
            idx_to_num[c2] = "104"
            idx_to_num.update(_number_interval_imgt(c2 + 1, j - 1, 105, 117))
            for idx in range(j, dom_end + 1):
                idx_to_num[idx] = str(118 + hit.fr4_missing_prefix + (idx - j))
        else:
            # Kabat / Chothia / North Light numbering anchors: Cys23, Trp35, Cys88, Phe98
            for idx in range(dom_start, min(c1, n)):
                idx_to_num[idx] = str(23 - (c1 - idx))
            if 0 <= c1 < n:
                idx_to_num[c1] = "23"
            l1_ins = 30 if scheme == "chothia" else 27
            idx_to_num.update(_number_interval_kabat(max(0, c1 + 1), w - 1, 24, 34, l1_ins))
            idx_to_num[w] = "35"
            idx_to_num.update(_number_interval_kabat(w + 1, l2_start - 1, 36, 49, 49))
            idx_to_num.update(_number_interval_kabat(l2_start, kabat_l2_end, 50, 56, 54))
            idx_to_num.update(_number_interval_kabat(kabat_l2_end + 1, c2 - 1, 57, 87, 80))
            idx_to_num[c2] = "88"
            idx_to_num.update(_number_interval_kabat(c2 + 1, j - 1, 89, 97, 95))
            for idx in range(j, dom_end + 1):
                idx_to_num[idx] = str(98 + hit.fr4_missing_prefix + (idx - j))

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
        num_map[rk] = idx_to_num.get(idx, f"{rk.res_id}{rk.ins_code}")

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

    seq = "".join(structure.residue_one_letter(rk) for rk in residues)

    if pre_numbered:
        hits = _find_v_domains(seq)
        if forced_type in ("H", "L", "VHH", "scFv"):
            ctype = forced_type
        else:
            if not hits:
                return None
            if len(hits) >= 2 and {h.chain_type for h in hits} == {"H", "L"}:
                ctype = "scFv"
            elif hits[0].is_vhh:
                ctype = "VHH"
            else:
                ctype = hits[0].chain_type

        loop_map: dict[ResidueKey, CDRLoop] = {rk: "FR" for rk in residues}
        num_map: dict[ResidueKey, str] = {rk: f"{rk.res_id}{rk.ins_code}" for rk in residues}
        if ctype == "scFv" and len(hits) >= 2:
            # Apply pre-numbered H/L ranges per detected domain boundary without altering PDB numbering
            for d_i, h in enumerate(hits):
                d_lo = max(0, h.cys1 - 22) if d_i == 0 else max(0, hits[d_i - 1].fr4 + 1)
                d_hi = (
                    min(len(residues) - 1, h.fr4 + 11)
                    if d_i == len(hits) - 1
                    else min(len(residues) - 1, hits[d_i + 1].cys1 - 1)
                )
                ranges = _PRENUM_RANGES[scheme][h.chain_type]
                for idx in range(d_lo, d_hi + 1):
                    rk = residues[idx]
                    for loop_name, lo, hi in ranges:
                        if lo <= rk.res_id <= hi:
                            loop_map[rk] = loop_name
                            break
        else:
            ranges = _PRENUM_RANGES[scheme]["H" if ctype in ("H", "VHH") else "L"]
            for rk in residues:
                for loop_name, lo, hi in ranges:
                    if lo <= rk.res_id <= hi:
                        loop_map[rk] = loop_name
                        break
        return CDRAnnotation(
            chain_id=chain_id,
            chain_type=ctype,  # type: ignore[arg-type]
            scheme=scheme,
            residue_to_loop=loop_map,
            residue_to_scheme_num=num_map,
            ordered_residues=residues,
            method="pre_numbered",
        )

    hits = _find_v_domains(seq)
    if not hits:
        if forced_type in ("H", "L", "VHH"):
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
    # Only populate residue_to_scheme_num for numbered V-domain residues (prevents duplicate numbers in constant domain)
    combined_nums: dict[ResidueKey, str] = {}

    for hit in hits:
        eff_hit = hit
        if forced_type in ("H", "L") and len(hits) == 1:
            eff_hit = _VDomainHit(
                forced_type,
                hit.cys1,
                hit.trp,
                hit.cys2,
                hit.fr4,
                hit.score,
                hit.is_vhh,
                hit.cys1_estimated,
                hit.fr4_missing_prefix,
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


def _chain_contact_count(
    structure: LoadedStructure, ch_a: str, ch_b: str, cutoff: float = 5.0
) -> int:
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
    """Detect antibody chain(s) (Fab H+L, VHH nanobody, or scFv) and all contacting antigen chains."""
    all_poly = sorted(structure.polymer_chains)
    all_poly_set = set(all_poly)
    annotations: list[CDRAnnotation] = []
    ab_chains: list[str] = []

    requested_ag: list[str] = []
    if antigen:
        missing_ag = [c for c in antigen if c not in all_poly_set]
        if missing_ag:
            raise ValueError(
                f"Antigen chain(s) {missing_ag} not found among polymer chains {all_poly} in {structure.name}."
            )
        requested_ag = list(dict.fromkeys(antigen))

    # Reject contradictory explicit chain assignments (e.g. heavy==light or antibody chain also in antigen)
    if heavy is not None and light is not None and heavy == light:
        raise ValueError(
            f"Heavy and light chain cannot be the same chain ({heavy!r}); omit --light for an scFv."
        )
    overlap_ab_ag = ({heavy, light} - {None}) & set(requested_ag)
    if overlap_ab_ag:
        raise ValueError(
            f"Chain(s) {sorted(overlap_ab_ag)} cannot be assigned to both antibody and antigen."
        )

    if heavy is not None or light is not None:
        if heavy is not None:
            if heavy not in all_poly_set:
                raise ValueError(
                    f"Heavy chain {heavy!r} not found among polymer chains {all_poly} in {structure.name}."
                )
            ann_h = annotate_antibody_chain(
                structure, heavy, scheme=scheme, forced_type="H", pre_numbered=pre_numbered
            )
            if ann_h is None:
                raise ValueError(
                    f"Heavy chain {heavy!r} has no polymer residues in {structure.name}."
                )
            annotations.append(ann_h)
            ab_chains.append(heavy)
        if light is not None:
            if light not in all_poly_set:
                raise ValueError(
                    f"Light chain {light!r} not found among polymer chains {all_poly} in {structure.name}."
                )
            ann_l = annotate_antibody_chain(
                structure, light, scheme=scheme, forced_type="L", pre_numbered=pre_numbered
            )
            if ann_l is None:
                raise ValueError(
                    f"Light chain {light!r} has no polymer residues in {structure.name}."
                )
            annotations.append(ann_l)
            ab_chains.append(light)
    else:
        # Auto-classify all protein chains (excluding explicitly requested antigen chains)
        requested_ag_set = set(requested_ag)
        detected_h: list[CDRAnnotation] = []
        detected_l: list[CDRAnnotation] = []
        detected_scfv: list[CDRAnnotation] = []
        for ch in sorted(structure.protein_chains):
            if ch in requested_ag_set:
                continue
            seq_ann = annotate_antibody_chain(structure, ch, scheme=scheme, pre_numbered=False)
            if seq_ann is None:
                continue
            if pre_numbered:
                ann = annotate_antibody_chain(
                    structure,
                    ch,
                    scheme=scheme,
                    forced_type=seq_ann.chain_type,
                    pre_numbered=True,
                )
                if ann is None:
                    continue
            else:
                ann = seq_ann

            if ann.chain_type == "scFv":
                detected_scfv.append(ann)
            elif ann.chain_type in ("H", "VHH"):
                detected_h.append(ann)
            elif ann.chain_type == "L":
                detected_l.append(ann)

        all_ab_ids = {a.chain_id for a in detected_h + detected_l + detected_scfv}
        target_ag = requested_ag if requested_ag else [c for c in all_poly if c not in all_ab_ids]

        if detected_h:
            # Pair each heavy chain with its closest light chain; if a VHH-flagged chain has strong VH-VL packing
            # (>=20 contacts) with a Light chain, pair it and demote chain_type to conventional Fab 'H'!
            best_pair: tuple[CDRAnnotation, CDRAnnotation | None] | None = None
            best_score: tuple[int, int, int] = (-1, -1, -1)
            for ah in detected_h:
                eff_h = ah
                paired_l: CDRAnnotation | None = None
                if detected_l:
                    cand_l = max(
                        detected_l,
                        key=lambda al: _chain_contact_count(structure, ah.chain_id, al.chain_id),
                    )
                    hl_contacts = _chain_contact_count(structure, ah.chain_id, cand_l.chain_id)
                    if ah.chain_type != "VHH" and hl_contacts > 0:
                        paired_l = cand_l
                    elif ah.chain_type == "VHH" and hl_contacts >= 20:
                        paired_l = cand_l
                        eff_h = CDRAnnotation(
                            chain_id=ah.chain_id,
                            chain_type="H",
                            scheme=ah.scheme,
                            residue_to_loop=ah.residue_to_loop,
                            residue_to_scheme_num=ah.residue_to_scheme_num,
                            ordered_residues=ah.ordered_residues,
                            method=ah.method,
                        )
                h_contacts = sum(
                    _chain_contact_count(structure, eff_h.chain_id, ag) for ag in target_ag
                )
                l_contacts = (
                    sum(_chain_contact_count(structure, paired_l.chain_id, ag) for ag in target_ag)
                    if paired_l is not None
                    else 0
                )
                total_contacts = h_contacts + l_contacts
                score = (
                    1 if total_contacts > 0 else 0,
                    total_contacts,
                    1 if eff_h.chain_id == "H" else 0,
                )
                if score > best_score:
                    best_score = score
                    best_pair = (eff_h, paired_l)

            assert best_pair is not None
            annotations.append(best_pair[0])
            ab_chains.append(best_pair[0].chain_id)
            if best_pair[1] is not None:
                annotations.append(best_pair[1])
                ab_chains.append(best_pair[1].chain_id)
        elif detected_scfv:
            best_scfv = max(
                detected_scfv,
                key=lambda a: sum(
                    _chain_contact_count(structure, a.chain_id, ag) for ag in target_ag
                ),
            )
            annotations.append(best_scfv)
            ab_chains.append(best_scfv.chain_id)
        elif detected_l:
            best_l = max(
                detected_l,
                key=lambda a: sum(
                    _chain_contact_count(structure, a.chain_id, ag) for ag in target_ag
                ),
            )
            annotations.append(best_l)
            ab_chains.append(best_l.chain_id)
        else:
            raise ValueError(
                f"Could not auto-detect antibody chains in {structure.name}; pass --heavy / --light explicitly."
            )

    if not annotations:
        raise ValueError(f"No antibody chains selected in {structure.name}.")

    if requested_ag:
        ag_chains = [c for c in requested_ag if c not in ab_chains]
    else:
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
