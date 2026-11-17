#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 2.4 kb cssDNA CpG SCAFFOLD DESIGN PIPELINE
 Implementation of specification v5 (see pipeline-spec-v4.md / flowcharts)
===============================================================================

 Target construct
 ----------------
   393 nt immutable pScaf cassette  +  48 x 42 nt designed blocks  =  2,409 nt
   One CpG core at offset 0 of every block.  No jitter.
   The finished molecule is CIRCULAR: block 48's 3' end is joined back to
   pScaf's 5' end.  That join is the 49th seam and is treated as a real part
   of the molecule everywhere -- see "The closing seam" below.

 Three stages, chained:
   STAGE 1  enumerate_motifs()   IUPAC patterns -> orthogonal core alphabet
   STAGE 2  generate_blocks()    cores          -> library of legal 42-mers
   STAGE 3  assemble_scaffolds() library        -> ranked scaffolds

 The driver loops STAGE 2 <-> STAGE 3, doubling blocks_per_core on failure,
 until the requested number of scaffolds exists or the user halts.

 WHAT CHANGED IN v5 -- the reverse-complement register
 -----------------------------------------------------
 Criterion G6 (scaffold self-binding) was blind.  SeedIndex.candidate_starts()
 was called with revcomp(A) against an index keyed on revcomp(seq[p:p+k]); the
 two reverse-complements cancelled, so the lookup returned positions where the
 scaffold matches A *forwards* -- the forward index's job -- and it returned
 them in the forward register besides.  A genuine reverse complement could not
 be seen at all.  Everything downstream inherited it: the Stage 2 per-block
 filter, check 4 and check 5c in Stage 3, worst_partner(), and therefore the
 margin_min column of every CSV this pipeline has ever written.

 Observed consequence, scaffold rank 1 of the 14-Sep run: windows 1326 and 1925
 (blocks 23 and 37) pair over 13 of 14 nucleotides for -9.69 kcal/mol, a ddG of
 only +4.06 against a 4.50 bar.  The broken lookup offered 12 candidate
 partners for window 1326, all of them forward matches, and the real partner
 was not among them; the corrected register offers 3 and finds it.

 Three things changed, and only three:

   1. SeedIndex.candidate_starts() takes `flip`.  With flip=False it uses the
      forward register s = p - q; with flip=True the antiparallel register
      s = p - (win - q - k).  Both come from the single function
      seed_register() -- there is now exactly one place in the codebase where
      a seed hit becomes a window start.
   2. Every reverse-complement lookup is queried with A itself and flip=True,
      never with revcomp(A).  Four call sites: check_domains, _wrap_partners,
      worst_partner, precompute_block.
   3. Overlap testing is one function too, separated(), in a linear and a
      circular mode.  It replaces the hand-written `abs(s - st) < d` in
      check_domains AND the interval rule `s <= i or s >= L - 2(d-1) + i` in
      _wrap_partners.  verify_seed_register() asserts the two agree for every
      wrap domain and every partner start.

 scaffold_analysis.py used to carry its own correct copy of the register.  It
 no longer does: CircularScaffold now builds SeedIndex objects and calls
 candidate_starts(), so the audit and the search share one implementation and
 cannot drift apart again.  That duplication is what let the bug live -- the
 search, the per-block filter and the final score all used the same wrong
 lookup, so nothing inside the pipeline could disagree with anything else.

 Config.criteria_version is bumped to 5.  It is part of the config hash, so an
 existing block_list.json -- whose blocks were vetted under the blind G6 -- is
 refused and rebuilt rather than silently reused.

 Running it
 ----------
   Jupyter / notebook:      results = run_pipeline()              # prompts
                            results = run_pipeline(               # or explicit
                                pscaf_path="pscaf.fasta",
                                motifs_path="motifs.txt",
                                n_scaffolds=5, seed=1234)
   Command line:            python scaffold_pipeline.py
   Self test (no files):    python scaffold_pipeline.py --demo
   Register control only:   python scaffold_pipeline.py --verify-register

 Output files
 ------------
   <prefix>.csv          one row per scaffold, ranked best first
   <prefix>_blocks.csv   one row per 42 nt block PER SCAFFOLD -- which scaffold
                         the block belongs to, its position in that scaffold,
                         the core it was built on, its sequence, its coordinates
                         in the finished construct, and its per-block statistics
   <prefix>.fasta        the finished sequences
   block_list.json       the reusable block library
   run_report.json       stage-by-stage diagnostics

 A note on the thermodynamics
 ----------------------------
 Duplex energies use SantaLucia (1998) unified nearest-neighbour DH/DS with the
 standard salt correction, plus a *bubble* treatment for imperfect pairings:
 an ungapped alignment scan, paired runs priced as helices, unpaired runs
 between them priced as symmetric n x n internal loops.  The internal-loop and
 hairpin-loop tables are literature-derived approximations collected in
 LOOP_PARAMS below -- swap in exact values there without touching anything else.

 Author's note on speed: this is written for clarity and correctness first.
 The expensive step is the thermodynamic scan; it is kept tractable by k-mer
 seeding (only sequence windows that share a seed with the query are ever
 scored).  Tune Config.seed_len if you need it faster or more thorough.

 The closing seam (v3.1)
 -----------------------
 Earlier versions checked the 49th junction only against a local 84 nt context
 and left it out of the final score.  It is now treated like every other
 junction: the 13 domains that straddle it are checked for 9-mer uniqueness
 against the whole scaffold, scored thermodynamically against the whole
 scaffold, and included in margin_min / margin_mean / the off-target count.
===============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from itertools import product
from typing import Dict, List, Optional, Sequence, Set, Tuple

# =============================================================================
# SECTION 0 -- CONFIGURATION
# Every threshold in the pipeline lives here.  Stages read it; nothing
# hard-codes a number.  The hash of this object is written into every output
# file so a block_list can never be silently reused under different rules.
# =============================================================================

@dataclass
class Config:
    circular: bool = True
    # ---- criteria version ---------------------------------------------------
    criteria_version: int = 5      # bump whenever a CHECK changes meaning, not
                                   # just a threshold.  It is part of hash(),
                                   # so bumping it refuses an existing
                                   # block_list.json and forces a rebuild.
                                   #   5: reverse-complement register fixed, so
                                   #      G6 actually sees self-binding.  Every
                                   #      library built under 4 or earlier was
                                   #      vetted with G6 blind and must not be
                                   #      reused.

    # ---- construct geometry -------------------------------------------------
    block_len: int = 42            # length of every designed block
    n_blocks: int = 48             # blocks per scaffold
    motif_offset: int = 0          # core sits strictly at the 5' end. No jitter.

    # ---- local sequence criteria (L1-L4) -----------------------------------
    max_atc_run: int = 3           # reject any A, T or C run >= 4
    max_g_run: int = 2             # reject GGG or longer.
                                   #   Side effect: a G-quadruplex needs four
                                   #   G-runs of >=3, so this makes G4 formation
                                   #   impossible and no separate G4 test is
                                   #   needed anywhere in the pipeline.
    gc_window: int = 14            # window for the GC composition test
    gc_lo: float = 0.40
    gc_hi: float = 0.60            # over 14 nt this admits only 6, 7 or 8 G+C

    # ---- core criteria (C1-C7) ---------------------------------------------
    max_comp_stretch: int = 6      # longest complementary stretch allowed
                                   # between any two cores, and within one core
    core_warn_count: int = 150     # warn if the alphabet is thinner than this

    # ---- orthogonality ------------------------------------------------------
    kmer_k: int = 9                # uniqueness index
    strict_kmer_disjoint: bool = True   # OPEN ITEM 3: strict, as agreed.
                                        # False would allow kmer_budget shared.
    kmer_budget: int = 0

    # ---- thermodynamics -----------------------------------------------------
    domain_len: int = 14           # notional staple binding domain, "A"
    ddg_threshold: float = 4.5     # on-target dG must be at least this much
                                   # LOWER than the worst off-target dG
    dg_report_ceiling: float = -7.0        # literature "real off-target site"
                                           # line; always REPORTED
    enforce_dg_ceiling: bool = False
    #   NOTE.  You described the 4.5 kcal/mol ddG rule as translating into
    #   "almost no off-target dG below -7 kcal/mol".  At a 14 nt domain those
    #   are not the same rule: a 14-mer at ~50% GC has an on-target dG near
    #   -15, so ddG >= 4.5 still permits off-targets down to about -10.5, and
    #   a finished scaffold typically shows several hundred sites below -7.
    #   Setting this True applies the -7 ceiling as a hard criterion as well.
    #   It is a much stricter filter and Stage 2 becomes a great deal slower --
    #   turn it on deliberately, not by default.
    #   If you do turn it on, LOWER seed_len to 4 or 5 as well: a 6 nt seed
    #   cannot see a partner whose longest exact match is 5 nt, and such a
    #   partner can reach about -7.2 kcal/mol.  That is harmless under the
    #   4.5 ddG rule (its margin is ~+8) but it violates the -7 ceiling.
    max_cores: int = 0                     # 0 = use the whole alphabet; a
                                           # positive value randomly subsamples
                                           # it (for quick exploratory runs)
    temperature_C: float = 37.0
    mg_mM: float = 10.0            # folding Mg2+
    na_mM: float = 0.0             # any additional monovalent
    seed_len: int = 6              # k-mer seed for finding candidate off-target
                                   # sites.  6 is the right default given that
                                   # strict 9-mer disjointness already forbids
                                   # any 9 bp contiguous match.
                                   #   Note that this bounds what G6 can see as
                                   #   well: a self-binding partner whose
                                   #   longest COMPLEMENTARY run is 5 nt has no
                                   #   6 nt anchor and stays invisible even with
                                   #   the register fixed.  Audit a finished
                                   #   scaffold with scaffold_analysis.py
                                   #   --exhaustive to measure what that costs.
    min_helix: int = 2             # a paired run shorter than this is treated
                                   # as unpaired (folded into the bubble)
    min_hairpin_loop: int = 3      # smallest hairpin loop considered

    # ---- Stage 2 search -----------------------------------------------------
    blocks_per_core: int = 10      # starting library depth (doubles on failure)

    # Composition preference for the WEIGHTED DRAW.  v3.1: these four weights
    # apply ONLY to the terminal base of a block (base 42), which is the base
    # that makes the seam with the next block.  Every interior position draws
    # uniformly from whatever bases the hard criteria leave legal.
    #   Why: the composition weights were only ever meant to keep seams soft.
    #   Applied at every position they fought criterion L4 (6-8 G+C per 14 nt),
    #   which always won, and their only surviving effect was to push blocks to
    #   the bottom of the legal GC band (44% instead of 49.5%) and to bias the
    #   choice of WHICH G+C base gets used towards C.
    #   Set base_weight_scope = "all" to restore the pre-v3.1 behaviour.
    base_weight_scope: str = "terminal"   # "terminal" (base 42 only) or "all"
    base_weight_A: float = 45.0    # weighted draw at the terminal base:
    base_weight_T: float = 45.0    #   ~90% A/T, 10% C/G
    base_weight_C: float = 5.0
    base_weight_G: float = 5.0
    pscaf_7mer_penalty: float = 0.1   # multiplier if the trailing 7-mer already
                                      # occurs in pScaf.  Applies at EVERY
                                      # position -- it is not a composition
                                      # preference.
    dg_evenness_weight: float = 0.5   # strength of the on-target dG evenness
                                      # preference (0 disables it).  Also
                                      # applies at every position.
    force_AT_terminus: bool = False   # fallback switch: hard-constrain base 42
                                      # to A or T if the terminal weighting
                                      # still leaves too many bad seams
    max_nodes: int = 500_000       # per-call node budget inside build_block
    max_failures: int = 5_000      # per-core failed-block budget

    # ---- Stage 3 search -----------------------------------------------------
    stall_limit: int = 200_000     # tries since the last new record depth
    optimisation_mode: str = "rank"   # "rank" or "ratchet" (case-insensitive)
    max_rounds: int = 12           # Stage 2 <-> Stage 3 cycles before giving up
    ratchet_discard_limit: int = 200   # give up ratcheting after this many
                                       # consecutive discards, and keep the
                                       # next scaffold that completes

    # ---- run ----------------------------------------------------------------
    seed: int = 0
    verbose: bool = True

    # ---- derived ------------------------------------------------------------
    @property
    def T_K(self) -> float:
        return self.temperature_C + 273.15

    @property
    def na_eq_M(self) -> float:
        """Monovalent equivalent of the folding salt, in mol/L.

        OPEN ITEM 2, resolved: von Ahsen et al. (2001) / SantaLucia,
            [Na+]_eq (mM) = [Na+] + 120 * sqrt([Mg2+] in mM)
        For 10 mM Mg2+ this gives 120 * sqrt(10) = 379 mM, NOT the 120 mM I
        quoted earlier in conversation -- that was wrong, and this is the
        number the nearest-neighbour salt correction actually wants.
        """
        eq = self.na_mM + 120.0 * math.sqrt(max(self.mg_mM, 0.0))
        return max(eq, 1.0) / 1000.0

    @property
    def gc_lo_count(self) -> int:
        return math.ceil(self.gc_lo * self.gc_window)

    @property
    def gc_hi_count(self) -> int:
        return math.floor(self.gc_hi * self.gc_window)

    def hash(self) -> str:
        import hashlib
        d = {k: v for k, v in asdict(self).items() if k not in ("verbose", "seed")}
        return hashlib.sha256(
            json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# =============================================================================
# SECTION 1 -- SEQUENCE UTILITIES
# =============================================================================

BASES = "ACGT"
_COMP = str.maketrans("ACGTN", "TGCAN")

IUPAC_CODES = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}


def revcomp(s: str) -> str:
    """Reverse complement."""
    return s.translate(_COMP)[::-1]


def expand_iupac(pattern: str) -> List[str]:
    """Every concrete sequence matching one IUPAC pattern."""
    pattern = pattern.strip().upper()
    try:
        options = [IUPAC_CODES[c] for c in pattern]
    except KeyError as e:
        raise ValueError(f"Unknown IUPAC symbol {e} in pattern {pattern!r}")
    return ["".join(t) for t in product(*options)]


def max_run(s: str, bases: str) -> int:
    """Longest run of any single base drawn from `bases`."""
    best = cur = 0
    prev = ""
    for c in s:
        if c == prev and c in bases:
            cur += 1
        elif c in bases:
            cur, prev = 1, c
        else:
            cur, prev = 0, ""
        best = max(best, cur)
    return best


def count_cg(s: str) -> int:
    """Number of CG dinucleotides."""
    return sum(1 for i in range(len(s) - 1) if s[i] == "C" and s[i + 1] == "G")


def find_cg(s: str) -> List[int]:
    """0-based positions of the C of every CG dinucleotide."""
    return [i for i in range(len(s) - 1) if s[i] == "C" and s[i + 1] == "G"]


def longest_common_substring(a: str, b: str) -> int:
    """Length of the longest exact shared substring (DP, small strings)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best


def longest_complementary_stretch(a: str, b: str) -> int:
    """Longest stretch over which `a` and `b` could base-pair with each other."""
    return longest_common_substring(a, revcomp(b))


def kmers(s: str, k: int) -> List[str]:
    return [s[i:i + k] for i in range(len(s) - k + 1)] if len(s) >= k else []


def kmer_set(s: str, k: int) -> Set[str]:
    return set(kmers(s, k))


# ---- local criteria L1-L4 ---------------------------------------------------

def check_L2_L3(s: str, cfg: Config) -> bool:
    """L2 no A/T/C run >= 4.  L3 no G run >= 3."""
    if max_run(s, "ATC") > cfg.max_atc_run:
        return False
    if max_run(s, "G") > cfg.max_g_run:
        return False
    return True


def check_L4(s: str, cfg: Config, only_spanning: Optional[int] = None) -> bool:
    """L4: every COMPLETE gc_window-nt window holds gc_lo_count..gc_hi_count G+C.

    Partial windows shorter than gc_window are not tested -- the criterion
    simply switches on once the sequence is long enough.

    If `only_spanning` is given, only windows that straddle that index are
    tested (used at block junctions, where the two halves were already
    validated on their own).
    """
    w = cfg.gc_window
    if len(s) < w:
        return True
    gc = sum(1 for c in s[:w] if c in "GC")
    for start in range(0, len(s) - w + 1):
        if start > 0:
            if s[start - 1] in "GC":
                gc -= 1
            if s[start + w - 1] in "GC":
                gc += 1
        if only_spanning is not None:
            # the window must contain both sides of the boundary that sits
            # between index `only_spanning` and `only_spanning + 1`
            if not (start <= only_spanning < start + w - 1):
                continue
        if gc < cfg.gc_lo_count or gc > cfg.gc_hi_count:
            return False
    return True


def check_local_all(s: str, cfg: Config, expect_cg: Optional[int] = 1) -> bool:
    """L1-L4 over a complete designed sequence.

    expect_cg=None skips the CpG count (used where pScaf bases are included --
    OPEN ITEM 1, resolved: the stray-CpG rule does NOT apply to pScaf).
    """
    if expect_cg is not None and count_cg(s) != expect_cg:
        return False
    if not check_L2_L3(s, cfg):
        return False
    return check_L4(s, cfg)


# =============================================================================
# SECTION 2 -- THERMODYNAMICS: NEAREST NEIGHBOUR + BUBBLE MODEL
# =============================================================================

# SantaLucia (1998) unified nearest-neighbour parameters.
#   DH in kcal/mol, DS in cal/(mol K), for the 5'->3' doublet on one strand.
NN_H: Dict[str, float] = {
    "AA": -7.9, "TT": -7.9, "AT": -7.2, "TA": -7.2,
    "CA": -8.5, "TG": -8.5, "GT": -8.4, "AC": -8.4,
    "CT": -7.8, "AG": -7.8, "GA": -8.2, "TC": -8.2,
    "CG": -10.6, "GC": -9.8, "GG": -8.0, "CC": -8.0,
}
NN_S: Dict[str, float] = {
    "AA": -22.2, "TT": -22.2, "AT": -20.4, "TA": -21.3,
    "CA": -22.7, "TG": -22.7, "GT": -22.4, "AC": -22.4,
    "CT": -21.0, "AG": -21.0, "GA": -22.2, "TC": -22.2,
    "CG": -27.2, "GC": -24.4, "GG": -19.9, "CC": -19.9,
}
INIT_GC = (0.1, -2.8)     # duplex initiation with a terminal G.C pair
INIT_AT = (2.3, 4.1)      # duplex initiation with a terminal A.T pair

# Loop parameters, DG37 in kcal/mol.  Literature-derived approximations for DNA
# (SantaLucia & Hicks 2004 and the Turner internal-loop tables).  These are the
# only soft numbers in the model; replace them here and nothing else changes.
LOOP_PARAMS = {
    # symmetric n x n internal loop, keyed by TOTAL unpaired bases (2n).
    # Values are NET of the terminal-mismatch stabilisation at the two loop
    # edges, i.e. what the loop actually costs in context.
    "internal": {2: 1.4, 4: 1.9, 6: 2.4, 8: 2.9, 10: 3.2, 12: 3.5},
    "internal_extrap": 1.08,   # DG(N) = DG(12) + coeff * ln(N/12) for N > 12
    "asymmetry": 0.30,         # Ninio-style penalty per unit of |n1 - n2|
    "asymmetry_cap": 3.0,
    # hairpin loop, keyed by loop size
    "hairpin": {3: 3.5, 4: 3.5, 5: 3.3, 6: 4.0, 7: 4.2, 8: 4.3, 9: 4.5},
    "hairpin_extrap": 1.75,
}


def _pair_ok(a: str, b: str) -> bool:
    return (a == "A" and b == "T") or (a == "T" and b == "A") or \
           (a == "C" and b == "G") or (a == "G" and b == "C")


def helix_HS(seq: str) -> Tuple[float, float]:
    """Stacking DH, DS of a perfectly paired helix given one strand."""
    H = S = 0.0
    for i in range(len(seq) - 1):
        d = seq[i:i + 2]
        H += NN_H[d]
        S += NN_S[d]
    return H, S


def _salt_corrected_dG(H: float, S: float, n_phos: int, cfg: Config) -> float:
    """DG37 from DH/DS with the SantaLucia monovalent salt correction."""
    S_salt = S + 0.368 * max(n_phos, 0) * math.log(cfg.na_eq_M)
    return H - cfg.T_K * S_salt / 1000.0


def duplex_dG_perfect(seq: str, cfg: Config) -> float:
    """DG37 of a perfectly complementary duplex, given one strand.

    This is the ON-TARGET energy, dG(A . A*).
    """
    if len(seq) < 2:
        return 0.0
    H, S = helix_HS(seq)
    for end in (seq[0], seq[-1]):
        h, s = INIT_GC if end in "GC" else INIT_AT
        H += h
        S += s
    return _salt_corrected_dG(H, S, len(seq) - 1, cfg)


def internal_loop_dG(n1: int, n2: int) -> float:
    """Net DG37 of an internal loop with n1 unpaired on one strand, n2 on the
    other.  n1 == n2 is the symmetric case; asymmetry costs extra."""
    total = n1 + n2
    tbl = LOOP_PARAMS["internal"]
    if total in tbl:
        dg = tbl[total]
    elif total < 2:
        return 0.0
    else:
        dg = tbl[12] + LOOP_PARAMS["internal_extrap"] * math.log(total / 12.0)
    if n1 != n2:
        dg += min(LOOP_PARAMS["asymmetry"] * abs(n1 - n2),
                  LOOP_PARAMS["asymmetry_cap"])
    return dg


def hairpin_loop_dG(size: int) -> float:
    tbl = LOOP_PARAMS["hairpin"]
    if size in tbl:
        return tbl[size]
    if size < 3:
        return 99.0                      # geometrically forbidden
    return tbl[9] + LOOP_PARAMS["hairpin_extrap"] * math.log(size / 9.0)


def _price_alignment(x: str, paired: Sequence[bool], cfg: Config) -> float:
    """Price one ungapped alignment.

    `x` is the overlapping stretch of the query strand; paired[i] says whether
    x[i] forms a base pair at this register.  Contiguous paired runs of at
    least cfg.min_helix become helices; unpaired runs between two helices
    become symmetric internal loops (same number of unpaired bases on both
    strands, because the alignment is ungapped -- exactly the symmetrical
    misalignment case).  Runs outside the outermost helices dangle and are
    ignored.
    """
    # locate helices
    helices: List[Tuple[int, int]] = []
    i = 0
    n = len(paired)
    while i < n:
        if paired[i]:
            j = i
            while j < n and paired[j]:
                j += 1
            if j - i >= cfg.min_helix:
                helices.append((i, j))
            i = j
        else:
            i += 1
    if not helices:
        return 0.0

    H = S = 0.0
    n_phos = 0
    loops = 0.0
    for (a, b) in helices:
        h, s = helix_HS(x[a:b])
        H += h
        S += s
        n_phos += (b - a) - 1
    for k in range(len(helices) - 1):
        gap = helices[k + 1][0] - helices[k][1]
        loops += internal_loop_dG(gap, gap)          # symmetric by construction
        n_phos += gap                                 # loop backbone

    first, last = x[helices[0][0]], x[helices[-1][1] - 1]
    for end in (first, last):
        h, s = INIT_GC if end in "GC" else INIT_AT
        H += h
        S += s

    return _salt_corrected_dG(H, S, n_phos, cfg) + loops


def align_dG(x: str, y: str, cfg: Config) -> float:
    """Most stable ungapped duplex between x and y, pairing where x[i] == y[j].

    Used two ways:
      sim_dG(a, b)  = align_dG(a, b)            -> dG(B . A*), the off-target
                                                   energy of staple A* on site B
      comp_dG(a, b) = align_dG(a, revcomp(b))   -> dG(A . B), scaffold
                                                   self-binding
    Returns 0.0 if no helix of at least cfg.min_helix can form.
    """
    n, m = len(x), len(y)
    best = 0.0
    lo_off = -(n - cfg.min_helix)
    hi_off = m - cfg.min_helix
    for off in range(lo_off, hi_off + 1):
        lo = max(0, -off)
        hi = min(n, m - off)
        if hi - lo < cfg.min_helix:
            continue
        sub = x[lo:hi]
        paired = [sub[t] == y[lo + off + t] for t in range(hi - lo)]
        if not any(paired):
            continue
        dg = _price_alignment(sub, paired, cfg)
        if dg < best:
            best = dg
    return best


def sim_dG(a: str, b: str, cfg: Config) -> float:
    """dG(B . A*): how well staple A* (= revcomp of domain A) binds site B.
    Symmetric in a and b."""
    return align_dG(a, b, cfg)


def comp_dG(a: str, b: str, cfg: Config) -> float:
    """dG(A . B): how well two scaffold regions bind each other directly."""
    return align_dG(a, revcomp(b), cfg)


def hairpin_dG(s: str, cfg: Config) -> float:
    """Most stable hairpin the sequence can form on its own.

    For every (5' stem start, 3' stem end) pair we grow the stem as far as it
    will pair, then try EVERY stem length from min_helix up to that maximum --
    a maximal stem often eats into the loop and leaves it below the minimum
    geometric size, while a shorter stem from the same pair is perfectly fine.
    """
    n = len(s)
    best = 0.0
    for i in range(n):
        for j in range(i + 2 * cfg.min_helix + cfg.min_hairpin_loop, n + 1):
            Lmax = 0
            while i + Lmax < j - 1 - Lmax and _pair_ok(s[i + Lmax],
                                                       s[j - 1 - Lmax]):
                Lmax += 1
            if Lmax < cfg.min_helix:
                continue
            for L in range(cfg.min_helix, Lmax + 1):
                loop = (j - L) - (i + L)
                if loop < cfg.min_hairpin_loop:
                    break                      # only shrinks as L grows
                stem = s[i:i + L]
                H, S = helix_HS(stem)
                h, sd = (INIT_GC if stem[0] in "GC" else INIT_AT)
                H += h
                S += sd
                dg = _salt_corrected_dG(H, S, L - 1, cfg) + hairpin_loop_dG(loop)
                if dg < best:
                    best = dg
    return best


# =============================================================================
# SECTION 3 -- K-MER SEED INDEX
# The thermodynamic scan is only ever run on sequence windows that share an
# exact seed with the query.  Without this the pipeline is O(L^2) per append
# and completely impractical at L = 2,409.
#
# This is a PRE-FILTER, not an approximation of the energy model: the seed only
# decides WHICH windows are worth the expensive nearest-neighbour + bubble
# calculation.  Every window it nominates is then priced in full, mismatches,
# bulges and all.  Mismatches are therefore handled everywhere EXCEPT inside
# the seed itself: a 14 nt domain needs just one exact 6 nt anchor anywhere
# along it, and the other 8 positions may mismatch freely.
#
# TWO INDICES, TWO REGISTERS -- the thing v4 got wrong
# ----------------------------------------------------
# Both indices are keyed the same way, by seed_keys() below:
#
#   fwd[seq[p:p+k]]          = p        "who reads the same as me"
#   rev[revcomp(seq[p:p+k])] = p        "who pairs with me"
#
# The difference is the QUERY and the REGISTER, and they must move together.
# For a domain A of length d whose seed sits at offset q:
#
#   OFF-TARGET (sim_dG, criterion G5).  Staple A* mis-binds site B when A and B
#   agree letter for letter.  Query fwd with A[q:q+k]; the seed sits at the
#   same offset into both, so the window starts at
#       s = p - q                                        (flip=False)
#
#   SELF-BINDING (comp_dG, criterion G6).  A pairs with B directly when B
#   carries the complement of A's letters, and antiparallel pairing REVERSES
#   the offset: A's 5' end meets B's 3' end.  Query rev with A[q:q+k] -- with
#   A itself, not revcomp(A) -- and the window starts at
#       s = p - (d - q - k)                              (flip=True)
#
# v4 queried rev with revcomp(A) and used the forward register.  Querying an
# rc-keyed index with an rc'd query cancels the two complements, so the lookup
# silently answered the forward question in the forward register: G6 could not
# see a reverse complement at all.  Both registers now come from the single
# function seed_register(), so there is exactly one place where a seed hit
# becomes a window start.  verify_seed_register() plants a control and proves
# it fires.
# =============================================================================

def seed_keys(kmer: str) -> Tuple[str, str]:
    """The (forward index, reverse-complement index) keys for one k-mer.

    The one definition of how the two indices are keyed.  Anything that builds
    a seed index -- SeedIndex.add(), SeedIndex.add_circle(), Thermo.push() --
    goes through here, so the keying convention cannot drift between them.
    """
    return kmer, revcomp(kmer)


def seed_register(p: int, q: int, win: int, k: int, flip: bool) -> int:
    """Where the length-`win` window containing a seed hit starts.

    `p` is the hit's position in the indexed sequence and `q` its offset within
    the query.  flip=False is the forward register (off-target, G5); flip=True
    is the antiparallel register (self-binding, G6).  See the section header.

    This is the only arithmetic of its kind in the codebase.  scaffold_analysis
    imports SeedIndex rather than reimplementing it, so the audit and the search
    always agree about which windows are candidates.
    """
    return p - (win - q - k) if flip else p - q


def separated(st: int, s: int, d: int, L: Optional[int] = None) -> bool:
    """True when the two length-`d` windows starting at `st` and `s` do not
    overlap, so `s` is a legitimate partner for `st`.

    L=None is the linear case, used while a scaffold is still being assembled
    and is not yet a closed circle: plain `abs(s - st) >= d`.

    L=length is the circular case, used on a finished scaffold and for the wrap
    domains that straddle the closing seam: the gap is measured the SHORT way
    round, so a partner just before the origin is not mistaken for one 2,400 nt
    away.  For two arcs of equal length d, `min(gap, L - gap) >= d` is exactly
    "the arcs are disjoint" -- verify_seed_register() asserts it agrees with
    v4's hand-written interval rule for every wrap domain and every partner.
    """
    gap = abs(s - st)
    if L is not None:
        gap %= L
        gap = min(gap, L - gap)
    return gap >= d


class SeedIndex:
    """Maps every seed-length k-mer of a sequence to its positions.

    `circular=True` wraps partner starts back into [0, L) and is what
    scaffold_analysis uses on a finished circle; the default linear mode keeps
    starts inside [0, length - win] and is what Thermo uses while a scaffold is
    still growing.
    """

    def __init__(self, k: int, circular: bool = False):
        self.k = k
        self.circular = circular
        self.pos: Dict[str, List[int]] = defaultdict(list)
        self.length = 0

    # -- building ------------------------------------------------------------
    # `rc=False` builds the forward index, `rc=True` the reverse-complement
    # one; both go through seed_keys(), so a linear index, a circular index and
    # Thermo's incrementally built one are keyed identically and stay
    # interchangeable.
    def add(self, seq: str, offset: int = 0, rc: bool = False) -> None:
        """Index the k-mers of a linear stretch."""
        k = self.k
        for i in range(len(seq) - k + 1):
            self.pos[seed_keys(seq[i:i + k])[int(rc)]].append(offset + i)
        self.length = max(self.length, offset + len(seq))

    def add_circle(self, seq: str, rc: bool = False) -> None:
        """Index a closed circle: L k-mers, including those spanning the origin.

        This is what scaffold_analysis builds its two indices with.
        """
        k = self.k
        ext = seq + seq[:k - 1]
        for p in range(len(seq)):
            self.pos[seed_keys(ext[p:p + k])[int(rc)]].append(p)
        self.length = len(seq)

    # -- lookup --------------------------------------------------------------
    def _window_start(self, p: int, q: int, win: int,
                      flip: bool) -> Optional[int]:
        """Normalise one seed hit to a legal window start, or None."""
        s = seed_register(p, q, win, self.k, flip)
        if self.circular:
            return s % self.length if self.length else None
        return s if 0 <= s <= self.length - win else None

    def candidate_starts(self, query: str, win: int,
                         limit: Optional[Tuple[int, int]] = None,
                         flip: bool = False) -> Set[int]:
        """Start positions of length-`win` windows that share a seed with
        `query`, aligned so the shared seed lines up.

        `flip` selects the register: False for a forward (off-target) lookup
        against a forward-keyed index, True for an antiparallel (self-binding)
        lookup against an rc-keyed index.  In BOTH cases `query` is the domain
        A itself -- never revcomp(A).  See the section header for why.

        `limit` restricts results to [lo, hi) -- used to test only the newly
        added region.
        """
        k = self.k
        out: Set[int] = set()
        for q in range(len(query) - k + 1):
            for p in self.pos.get(query[q:q + k], ()):
                s = self._window_start(p, q, win, flip)
                if s is None:
                    continue
                if limit is None or (limit[0] <= s < limit[1]):
                    out.add(s)
        return out


# =============================================================================
# SECTION 4 -- STAGE 1: ENUMERATE MOTIFS
# Four passes.  Nesting and reverse-complement are relations between cores, so
# they cannot be evaluated inside a single forward filter loop.
# =============================================================================

def enumerate_motifs(patterns: Sequence[str], pscaf: str,
                     cfg: Config) -> Tuple[List[str], dict]:
    """Return (filtered_list, report)."""
    log = _logger(cfg)
    report: dict = {}

    # ---- PASS A: expand into a SET, then per-core criteria C1-C5 -----------
    all_motifs: Set[str] = set()
    for p in patterns:
        all_motifs.update(expand_iupac(p))
    report["pass_a_input"] = len(all_motifs)

    pscaf_up = pscaf.upper()
    pscaf_rc = revcomp(pscaf_up)
    rejected = defaultdict(int)
    pass_a: List[str] = []
    for m in sorted(all_motifs):
        if count_cg(m) != 1:                                   # C1
            rejected["C1 stray CpG"] += 1
            continue
        if max_run(m, "ATC") > cfg.max_atc_run:                # C2
            rejected["C2 A/T/C run"] += 1
            continue
        if max_run(m, "G") > cfg.max_g_run:                    # C3
            rejected["C3 G run"] += 1
            continue
        if longest_complementary_stretch(m, m) > cfg.max_comp_stretch:   # C4
            rejected["C4 self-complementary"] += 1
            continue
        if m in pscaf_up or m in pscaf_rc:                     # C5
            rejected["C5 in pScaf"] += 1
            continue
        pass_a.append(m)
    report["pass_a_kept"] = len(pass_a)
    report["pass_a_rejected"] = dict(rejected)
    log(f"  Pass A  expanded {len(all_motifs):>6d} -> kept {len(pass_a):>6d}")

    # ---- PASS B: nesting.  Longest first, drop substrings of kept cores -----
    pass_a.sort(key=lambda s: (-len(s), s))
    pass_b: List[str] = []
    for m in pass_a:
        if any(m in kept for kept in pass_b if len(kept) > len(m)):
            continue
        pass_b.append(m)
    report["pass_b_kept"] = len(pass_b)
    log(f"  Pass B  nesting     {len(pass_a):>6d} -> kept {len(pass_b):>6d}")

    # ---- PASS C: orthogonality C6, C7 --------------------------------------
    # Greedy, so the order is fixed deterministically first: cores whose own
    # GC content sits nearest 50% score better, then alphabetical.
    def quality(m: str) -> Tuple[float, str]:
        gc = sum(1 for c in m if c in "GC") / len(m)
        return (abs(gc - 0.5), m)

    pass_b.sort(key=quality)
    filtered: List[str] = []
    fset: Set[str] = set()
    for m in pass_b:
        if revcomp(m) in fset:                                  # C6
            continue
        ok = True
        for kept in filtered:                                   # C7
            if longest_complementary_stretch(m, kept) > cfg.max_comp_stretch:
                ok = False
                break
        if ok:
            filtered.append(m)
            fset.add(m)
    report["filtered_list_size"] = len(filtered)
    log(f"  Pass C  orthogonal  {len(pass_b):>6d} -> kept {len(filtered):>6d}")

    # ---- PASS D: assert -----------------------------------------------------
    if len(filtered) < cfg.n_blocks:
        raise RuntimeError(
            f"STAGE 1 ABORT: only {len(filtered)} cores survive but "
            f"{cfg.n_blocks} distinct cores are needed.\n"
            f"  Pass A rejections: {dict(rejected)}\n"
            f"  Supply longer or more IUPAC patterns (a 9-mer pattern such as "
            f"NNNRRCGYY gives far more headroom than a 7-mer)."
        )
    if len(filtered) < cfg.core_warn_count:
        log(f"  WARNING: only {len(filtered)} cores. Stage 3 will have very "
            f"little freedom in core choice.")
        report["warning"] = "thin alphabet"

    filtered.sort()
    return filtered, report


# =============================================================================
# SECTION 5 -- STAGE 2: 42 nt BLOCK GENERATION
# =============================================================================

EXHAUSTED = "EXHAUSTED"     # the base-criteria tree was provably searched out
BUDGET = "BUDGET"           # ran out of node allowance; retrying may help


class Thermo:
    """Thermodynamic context: a growing sequence (pScaf, then blocks) with its
    seed indices, supporting cheap push/pop so a candidate block can be tested
    in place and rolled back without rebuilding anything.

    Two indices, keyed by seed_keys():
      fwd  forward k-mers      -> finds OFF-TARGET sites (staple A* binds any
                                  scaffold site B that resembles A).
                                  Queried with A, flip=False.
      rev  reverse-complement  -> finds SELF-BINDING partners (scaffold region A
                                  pairs with a region B complementary to it).
                                  Queried with A, flip=True.

    Both are queried with the domain A ITSELF.  v4 queried `rev` with
    revcomp(A) and read the result in the forward register, which cancelled the
    complements and turned G6 into a second copy of G5 -- see Section 3.

    Both index the seam as well as the interior, so k-mers spanning a block
    junction are never missed.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.seq = ""
        self.fwd = SeedIndex(cfg.seed_len)
        self.rev = SeedIndex(cfg.seed_len)
        self._undo: List[Tuple[int, List[str], List[str]]] = []
        self._on_cache: Dict[str, float] = {}

    # -- growth --------------------------------------------------------------
    def push(self, s: str) -> None:
        """Append `s`, indexing every new k-mer including those that span the
        junction with what was already there.

        The keying goes through seed_keys(), the same function SeedIndex.add()
        and add_circle() use, so an incrementally built index and a
        from-scratch one are interchangeable.
        """
        k = self.cfg.seed_len
        off = len(self.seq)
        start = max(0, off - (k - 1))
        region = self.seq[start:] + s
        keys_f: List[str] = []
        keys_r: List[str] = []
        for i in range(len(region) - k + 1):
            p = start + i
            if p + k <= off:                # already indexed on an earlier push
                continue
            key_f, key_r = seed_keys(region[i:i + k])
            self.fwd.pos[key_f].append(p)
            self.rev.pos[key_r].append(p)
            keys_f.append(key_f)
            keys_r.append(key_r)
        self.seq += s
        self.fwd.length = self.rev.length = len(self.seq)
        self._undo.append((len(s), keys_f, keys_r))

    def pop(self) -> None:
        """Undo the most recent push.  Pushes are strictly LIFO, so each key's
        last entries are exactly the ones that push added."""
        n, keys_f, keys_r = self._undo.pop()
        for key in reversed(keys_f):
            self.fwd.pos[key].pop()
        for key in reversed(keys_r):
            self.rev.pos[key].pop()
        if n:
            self.seq = self.seq[:-n]
        self.fwd.length = self.rev.length = len(self.seq)

    extend = push          # alias, reads better at construction sites

    # -- the two lookups, in one place ---------------------------------------
    #
    # Everything that asks "who might this domain interact with" goes through
    # this table.  Adding a third interaction type, or changing a register,
    # happens here once rather than in four places that can drift apart.
    def _probes(self):
        """(index, scorer, flip) for the two interaction types."""
        return ((self.fwd, sim_dG, False),      # G5 off-target
                (self.rev, comp_dG, True))      # G6 self-binding

    # -- scoring -------------------------------------------------------------
    def dg_on(self, seq: str) -> float:
        v = self._on_cache.get(seq)
        if v is None:
            v = duplex_dG_perfect(seq, self.cfg)
            self._on_cache[seq] = v
        return v

    def check_domains(self, starts: Sequence[int]) -> Tuple[bool, float]:
        """Apply G5, G6, G7 to the domains beginning at `starts`.
        Returns (ok, worst margin seen).

        sim_dG and comp_dG are both symmetric in their two arguments, so a
        candidate pair discovered while scanning a NEW domain also covers the
        OLD domain it pairs with.  The threshold, however, is relative to each
        domain's own on-target energy, so BOTH sides are tested here -- that is
        what makes the incremental check equivalent to a full rescan.
        """
        cfg = self.cfg
        d = cfg.domain_len
        margin = math.inf
        for st in starts:
            a = self.seq[st:st + d]
            if len(a) < d:
                continue
            on_a = self.dg_on(a)

            # G7 hairpin -- a property of the domain alone
            hp = hairpin_dG(a, cfg)
            if hp < 0.0:
                m = hp - on_a
                if m < margin:
                    margin = m
                if m < cfg.ddg_threshold:
                    return False, m

            # G5 off-target (fwd index) and G6 self-binding (rev index).
            # Both are queried with `a` itself; `flip` picks the register.
            for index, scorer, flip in self._probes():
                for s in index.candidate_starts(a, d, flip=flip):
                    if not separated(st, s, d):   # itself and its overlaps
                        continue
                    b = self.seq[s:s + d]
                    dg = scorer(a, b, cfg)
                    if dg >= 0.0:
                        continue
                    if cfg.enforce_dg_ceiling and dg < cfg.dg_report_ceiling:
                        return False, dg
                    for on in (on_a, self.dg_on(b)):
                        m = dg - on
                        if m < margin:
                            margin = m
                        if m < cfg.ddg_threshold:
                            return False, m
        return True, (0.0 if margin is math.inf else margin)

    # -- the circle ----------------------------------------------------------
    #
    # The finished scaffold is circular: the 3' end of block 48 is joined to
    # the 5' end of pScaf.  That join creates domain_len - 1 = 13 further 14 nt
    # domains which NO linear scan over positions 0 .. L-14 can ever see.
    #
    # They are handled here rather than by concatenating seq + seq[:13] and
    # re-indexing, because duplicating the first 13 bases would put two copies
    # of them in the index and let a wrap domain "find" itself as an
    # off-target partner.  Instead the query is built by hand and the partner
    # list is filtered with separated() in CIRCULAR mode.
    #
    # v4 wrote that filter out by hand as `s <= i or s >= L - 2*(d-1) + i`.
    # The rule was correct, but it was a second, independent expression of
    # "these two windows overlap", and a second expression is a second thing to
    # get wrong.  It now calls separated(..., L) like everything else;
    # verify_seed_register() asserts the two agree at every i and every s.

    def wrap_domain(self, i: int) -> str:
        """The i-th domain straddling the closing seam, i = 0 .. domain_len-2.
        i is the number of bases it borrows from the 5' end of the sequence."""
        d = self.cfg.domain_len
        L = len(self.seq)
        return self.seq[L - (d - 1) + i:] + self.seq[:i + 1]

    def wrap_start(self, i: int) -> int:
        """Where the i-th wrap domain starts, in circular coordinates."""
        d = self.cfg.domain_len
        return (len(self.seq) - (d - 1) + i) % len(self.seq)

    def _wrap_partners(self, i: int, a: str):
        """Yield (scorer, partner_start) for one wrap domain, skipping any
        window that overlaps the wrap domain itself around the circle."""
        cfg = self.cfg
        d = cfg.domain_len
        L = len(self.seq)
        st = self.wrap_start(i)
        for index, scorer, flip in self._probes():
            for s in index.candidate_starts(a, d, flip=flip):
                if not separated(st, s, d, L):
                    continue
                yield scorer, s

    def check_domains_wrap(self) -> Tuple[bool, float]:
        """G5, G6, G7 for the 13 domains that straddle the closing seam,
        scored against the WHOLE scaffold -- not a local window.

        Returns (ok, worst margin seen).  Same contract as check_domains.
        """
        cfg = self.cfg
        d = cfg.domain_len
        if len(self.seq) < 2 * d:
            return True, 0.0
        margin = math.inf
        for i in range(d - 1):
            a = self.wrap_domain(i)
            on_a = self.dg_on(a)

            hp = hairpin_dG(a, cfg)                       # G7
            if hp < 0.0:
                m = hp - on_a
                if m < margin:
                    margin = m
                if m < cfg.ddg_threshold:
                    return False, m

            for scorer, s in self._wrap_partners(i, a):   # G5 and G6
                b = self.seq[s:s + d]
                dg = scorer(a, b, cfg)
                if dg >= 0.0:
                    continue
                if cfg.enforce_dg_ceiling and dg < cfg.dg_report_ceiling:
                    return False, dg
                for on in (on_a, self.dg_on(b)):
                    m = dg - on
                    if m < margin:
                        margin = m
                    if m < cfg.ddg_threshold:
                        return False, m
        return True, (0.0 if margin is math.inf else margin)

    def worst_partner(self, st: int) -> float:
        """Most stable off-target / self-binding partner for one domain.
        Reporting only -- this is what feeds margin_min."""
        cfg = self.cfg
        d = cfg.domain_len
        a = self.seq[st:st + d]
        worst = hairpin_dG(a, cfg)
        for index, scorer, flip in self._probes():
            for s in index.candidate_starts(a, d, flip=flip):
                if not separated(st, s, d):
                    continue
                worst = min(worst, scorer(a, self.seq[s:s + d], cfg))
        return worst

    def worst_partner_wrap(self, i: int) -> Tuple[str, float]:
        """As worst_partner, for the i-th domain across the closing seam.
        Returns (domain sequence, most stable partner dG)."""
        a = self.wrap_domain(i)
        worst = hairpin_dG(a, self.cfg)
        for scorer, s in self._wrap_partners(i, a):
            worst = min(worst, scorer(a, self.seq[s:s + self.cfg.domain_len],
                                      self.cfg))
        return a, worst


def _base_ok(block: str, base: str, pos: int, cg_count: int,
             cfg: Config) -> bool:
    """Base criteria applied to one candidate extension."""
    trial = block + base
    # L1: no stray CpG
    if block and block[-1] == "C" and base == "G":
        if cg_count >= 1:
            return False
    # L2 / L3: runs.  Only the tail can have changed.
    tail = trial[-(max(cfg.max_atc_run, cfg.max_g_run) + 1):]
    if not check_L2_L3(tail, cfg):
        return False
    # L4: the one window that just completed
    if len(trial) >= cfg.gc_window:
        w = trial[-cfg.gc_window:]
        gc = sum(1 for c in w if c in "GC")
        if gc < cfg.gc_lo_count or gc > cfg.gc_hi_count:
            return False
    # optional hard seam constraint
    if cfg.force_AT_terminus and pos == cfg.block_len - 1 and base not in "AT":
        return False
    return True


def _base_weight(block: str, base: str, pos: int, cfg: Config,
                 pscaf_7mers: Set[str], dg_target: float) -> float:
    """Weight of one candidate base in the draw.

    Three independent factors, and only the first is position-dependent:

      composition   ~90% A/T vs 10% C/G, applied ONLY at the terminal base
                    (pos == block_len - 1), which is the base that forms the
                    seam with the next block.  Every interior position is
                    uniform, so the hard criteria -- above all L4's 6-8 G+C
                    per 14 nt -- decide composition on their own.
                    Config.base_weight_scope = "all" restores the old
                    every-position behaviour.
      pScaf reuse   x0.1 if the trailing 7-mer already occurs in pScaf.
      dG evenness   pulls the running 14 nt on-target dG towards the pScaf
                    mean, so staples binding the design are as uniform as
                    staples binding pScaf.
    """
    if cfg.base_weight_scope == "all" or pos == cfg.block_len - 1:
        w = {"A": cfg.base_weight_A, "T": cfg.base_weight_T,
             "C": cfg.base_weight_C, "G": cfg.base_weight_G}[base]
    else:
        w = 1.0                       # uniform: every legal base equally likely
    trial = block + base
    if len(trial) >= 7 and trial[-7:] in pscaf_7mers:
        w *= cfg.pscaf_7mer_penalty
    if cfg.dg_evenness_weight > 0 and len(trial) >= cfg.domain_len:
        dg = duplex_dG_perfect(trial[-cfg.domain_len:], cfg)
        w *= math.exp(-cfg.dg_evenness_weight * abs(dg - dg_target))
    return max(w, 1e-9)


def build_block(core: str, cfg: Config, rng: random.Random,
                pscaf_7mers: Set[str],
                dg_target: float) -> Tuple[Optional[str], str]:
    """Depth-first search with real backtracking.

    Returns (block, reason).  reason is "" on success, EXHAUSTED when the whole
    tree below this core contains no legal 42-mer (the core is dead and must
    never be retried), or BUDGET when the node allowance ran out.
    """
    L = cfg.block_len
    block = core
    tried: List[Set[str]] = [set() for _ in range(L)]
    pos = len(core)
    nodes = 0
    cg = count_cg(core)

    while pos < L:
        if nodes >= cfg.max_nodes:
            return None, BUDGET
        legal = [b for b in BASES
                 if b not in tried[pos] and _base_ok(block, b, pos, cg, cfg)]
        if not legal:
            # dead end: clear this position and step back one base
            tried[pos].clear()
            pos -= 1
            if pos < len(core):
                return None, EXHAUSTED
            removed = block[pos]
            if block[pos - 1:pos + 1] == "CG":
                cg -= 1
            tried[pos].add(removed)
            block = block[:pos]
            continue
        weights = [_base_weight(block, b, pos, cfg, pscaf_7mers, dg_target)
                   for b in legal]
        b = rng.choices(legal, weights=weights, k=1)[0]
        tried[pos].add(b)
        if block and block[-1] == "C" and b == "G":
            cg += 1
        block += b
        pos += 1
        nodes += 1
    return block, ""


def precompute_block(block: str, core: str, cfg: Config,
                     pscaf_thermo: Thermo) -> dict:
    """Everything Stage 3 would otherwise recompute thousands of times."""
    d = cfg.domain_len
    k = cfg.kmer_k
    domains = [block[i:i + d] for i in range(len(block) - d + 1)]
    dg_on = [duplex_dG_perfect(x, cfg) for x in domains]

    # worst off-target / self-binding of this block's domains against pScaf
    # alone.  Both lookups are queried with x itself; flip picks the register.
    worst = 0.0
    for x in domains:
        for s in pscaf_thermo.fwd.candidate_starts(x, d, flip=False):
            worst = min(worst, sim_dG(x, pscaf_thermo.seq[s:s + d], cfg))
        for s in pscaf_thermo.rev.candidate_starts(x, d, flip=True):
            worst = min(worst, comp_dG(x, pscaf_thermo.seq[s:s + d], cfg))
    margin = (worst - max(dg_on)) if worst < 0 else 99.0

    return {
        "seq": block,
        "core": core,
        "kmers": sorted(kmer_set(block, k)),
        "kmers_rc": sorted(kmer_set(revcomp(block), k)),
        "dg_on": dg_on,
        "dg_on_mean": sum(dg_on) / len(dg_on),
        "worst_off_pscaf": worst,
        "margin": margin,
        "gc": sum(1 for c in block if c in "GC") / len(block),
        "first": block[0],
        "last": block[-1],
    }


def generate_blocks(filtered_list: Sequence[str], pscaf: str, cfg: Config,
                    rng: random.Random,
                    block_list: Optional[Dict[str, List[dict]]] = None,
                    seen_blocks: Optional[Set[str]] = None,
                    core_status: Optional[Dict[str, str]] = None
                    ) -> Tuple[Dict[str, List[dict]], Set[str], Dict[str, str]]:
    """STAGE 2.  APPENDS to block_list; never wipes it."""
    log = _logger(cfg)
    block_list = block_list if block_list is not None else {}
    seen_blocks = seen_blocks if seen_blocks is not None else set()
    core_status = core_status if core_status is not None else {}

    pscaf_thermo = Thermo(cfg)
    pscaf_thermo.extend(pscaf)
    pscaf_7mers = kmer_set(pscaf, 7)
    # target on-target dG for the evenness preference: the pScaf mean
    samples = [duplex_dG_perfect(pscaf[i:i + cfg.domain_len], cfg)
               for i in range(0, len(pscaf) - cfg.domain_len, 7)]
    dg_target = sum(samples) / len(samples)

    t0 = time.time()
    for n, core in enumerate(filtered_list, 1):
        if core_status.get(core) == "DEAD":
            continue
        block_list.setdefault(core, [])
        fails = 0
        while len(block_list[core]) < cfg.blocks_per_core:
            if fails >= cfg.max_failures:
                core_status[core] = "LOW-YIELD"
                break
            block, reason = build_block(core, cfg, rng, pscaf_7mers, dg_target)
            if block is None:
                if reason == EXHAUSTED:
                    core_status[core] = "DEAD"
                    break
                fails += 1
                continue
            if block in seen_blocks:
                fails += 1
                continue
            # G1-G4 over the whole 42-mer
            if not check_local_all(block, cfg, expect_cg=1):
                fails += 1
                continue
            # G5-G7 against block + pScaf
            th = Thermo(cfg)
            th.extend(pscaf)
            th.extend(block)
            starts = [len(pscaf) + i
                      for i in range(cfg.block_len - cfg.domain_len + 1)]
            ok, _ = th.check_domains(starts)
            if not ok:
                fails += 1
                continue
            block_list[core].append(precompute_block(block, core, cfg,
                                                     pscaf_thermo))
            seen_blocks.add(block)
        core_status.setdefault(core, "OK")
        if cfg.verbose and (n % 25 == 0 or n == len(filtered_list)):
            done = sum(len(v) for v in block_list.values())
            log(f"  core {n:>4d}/{len(filtered_list)}  library={done:>6d} "
                f"blocks  ({time.time() - t0:5.1f}s)")
    return block_list, seen_blocks, core_status


# =============================================================================
# SECTION 6 -- STAGE 3: SCAFFOLD ASSEMBLY
# =============================================================================

FAIL_STALL = "NO_PROGRESS"
FAIL_LAYER0 = "LAYER0_EXHAUSTION"

PSCAF_HEAD = "PSCAF_HEAD"     # illegal_pairs key for "this block cannot be
                              # the LAST block": the pair is (block, PSCAF_HEAD)
                              # and the candidate filter looks it up at the
                              # final depth.  Before v3.1 the entry was written
                              # but never read, so a block rejected at the
                              # closing seam was retried every single time.


def _junction_ok(prev_tail: str, nxt_head: str, cfg: Config,
                 prev_is_pscaf: bool = False,
                 next_is_pscaf: bool = False) -> bool:
    """Check 1 of the ladder: local criteria ACROSS a block junction.

    Only what the junction itself creates is tested -- both halves were already
    validated on their own, and nothing here may fail on account of pScaf's own
    composition, which is immutable and therefore not ours to fix:

      L1  a CpG formed AT the seam is stray even when one side is pScaf,
          because the design created it.  pScaf's internal CpGs are exempt
          (OPEN ITEM 1: the stray-CpG rule does not apply to pScaf).
      L2/L3  only the single run of identical bases that straddles the seam is
          measured -- a long run sitting entirely inside pScaf is pScaf's, and
          choosing a different block could never fix it.
      L4  the GC window is enforced only where BOTH sides are designed.  At a
          pScaf junction a 14 nt window is mostly pScaf, so its composition
          says nothing about the block.
    """
    w = cfg.gc_window - 1
    a = prev_tail[-w:]
    b = nxt_head[:w]
    if not a or not b:
        return True

    if a[-1] == "C" and b[0] == "G":                        # L1
        return False

    ch = a[-1]                                              # L2 / L3
    if b[0] == ch:
        i = len(a) - 1
        while i > 0 and a[i - 1] == ch:
            i -= 1
        j = 0
        while j + 1 < len(b) and b[j + 1] == ch:
            j += 1
        run = (len(a) - i) + (j + 1)
        limit = cfg.max_g_run if ch == "G" else cfg.max_atc_run
        if run > limit:
            return False

    if not prev_is_pscaf and not next_is_pscaf:             # L4
        if not check_L4(a + b, cfg, only_spanning=len(a) - 1):
            return False
    return True


def _pair_thermo_ok(prev: str, nxt: str, cfg: Config) -> bool:
    """Check 2: G5-G7 restricted to the two blocks around one junction.

    A cheap pre-filter for check 4.  Only domains that actually span the
    junction are tested -- the rest were validated when each block was made.
    `prev` is truncated to one block's worth so that this stays cheap when the
    predecessor is the whole pScaf cassette.
    """
    prev = prev[-cfg.block_len:]
    th = Thermo(cfg)
    th.extend(prev + nxt)
    d = cfg.domain_len
    lo = max(0, len(prev) - d + 1)
    hi = min(len(prev) + len(nxt) - d, len(prev))
    ok, _ = th.check_domains(list(range(lo, hi + 1)))
    return ok


@dataclass
class SearchState:
    scaf: str
    blocks: List[dict] = field(default_factory=list)
    thermo: Optional[Thermo] = None
    kmers: Set[str] = field(default_factory=set)


def search_one_scaffold(block_list: Dict[str, List[dict]], pscaf: str,
                        cfg: Config, rng: random.Random,
                        illegal_pairs: Set[Tuple[str, str]],
                        layer0_used: Set[str]
                        ) -> Tuple[Optional[dict], dict]:
    """Depth-first m-ary search for one scaffold.

    Returns (scaffold_record or None, diagnostics).
    """
    flat: List[dict] = [b for v in block_list.values() for b in v]
    by_depth_pool = flat

    scaf = pscaf
    chosen: List[dict] = []
    tried: List[Set[str]] = [set() for _ in range(cfg.n_blocks)]
    used_cores: Set[str] = set()
    used_blocks: Set[str] = set()
    depth = 0
    best_depth = 0
    stall = 0
    last_depth = cfg.n_blocks - 1

    thermo = Thermo(cfg)
    thermo.extend(pscaf)
    scaf_kmers: Set[str] = kmer_set(pscaf, cfg.kmer_k)

    fail_layer = defaultdict(int)
    fail_core = defaultdict(int)
    margins: List[float] = []
    added_kmers: List[Set[str]] = []     # k-mers each accepted block added

    def diagnostics(reason: str) -> dict:
        return {"reason": reason, "max_depth_reached": best_depth,
                "failures_by_layer": dict(fail_layer),
                "failures_by_core": dict(sorted(fail_core.items(),
                                               key=lambda kv: -kv[1])[:20])}

    while depth < cfg.n_blocks:
        prev_seq = chosen[-1]["seq"] if chosen else pscaf
        prev_id = chosen[-1]["seq"] if chosen else "PSCAF_TAIL"

        # ---- candidate set at this depth ----------------------------------
        cands = []
        for b in by_depth_pool:
            if b["core"] in used_cores:
                continue
            if b["seq"] in used_blocks or b["seq"] in tried[depth]:
                continue
            if (prev_id, b["seq"]) in illegal_pairs:
                continue
            # a block already known to fail the CLOSING seam can never be the
            # last block -- this is the lookup that makes the (b, PSCAF_HEAD)
            # cache entry live.  Only the context-free half of check 5 is
            # cached this way; the 9-mer and whole-scaffold parts depend on
            # the assembled prefix and are never cached.
            if depth == last_depth and (b["seq"], PSCAF_HEAD) in illegal_pairs:
                continue
            if depth == 0 and b["core"] in layer0_used:
                continue
            cands.append(b)

        if not cands:
            # ---- this layer is exhausted: only NOW do we backtrack ---------
            fail_layer[depth] += 1
            tried[depth].clear()
            depth -= 1
            if depth < 0:
                return None, diagnostics(FAIL_LAYER0)
            gone = chosen.pop()
            used_cores.discard(gone["core"])
            used_blocks.discard(gone["seq"])
            scaf = scaf[:-cfg.block_len]
            tried[depth].add(gone["seq"])
            thermo.pop()                       # O(block) rollback, not O(L)
            scaf_kmers -= added_kmers.pop()
            margins.pop()
            continue

        # ---- margin-weighted pick -----------------------------------------
        weights = [max(c["margin"], 0.01) ** 2 for c in cands]
        cand = rng.choices(cands, weights=weights, k=1)[0]
        tried[depth].add(cand["seq"])
        stall += 1
        if stall > cfg.stall_limit:
            return None, diagnostics(FAIL_STALL)

        # The ladder PUSHES the candidate onto `thermo` for check 4 and pops it
        # again on any failure, so `thermo` always mirrors `scaf` exactly.
        ok, margin, new_k = _check_ladder(cand, prev_seq, prev_id, depth, scaf,
                                          scaf_kmers, thermo, pscaf, cfg,
                                          illegal_pairs)
        if not ok:
            fail_core[cand["core"]] += 1
            continue

        # ---- accept --------------------------------------------------------
        scaf = scaf + cand["seq"]
        chosen.append(cand)
        used_cores.add(cand["core"])
        used_blocks.add(cand["seq"])
        scaf_kmers |= new_k
        added_kmers.append(new_k)
        margins.append(margin)
        depth += 1
        if depth > best_depth:
            best_depth = depth
            stall = 0

    record = _score_scaffold(scaf, chosen, pscaf, cfg, margins)
    return record, diagnostics("OK")


def _check_ladder(cand: dict, prev_seq: str, prev_id: str, depth: int,
                  scaf: str, scaf_kmers: Set[str], thermo: Thermo,
                  pscaf: str, cfg: Config,
                  illegal_pairs: Set[Tuple[str, str]]
                  ) -> Tuple[bool, float, Set[str]]:
    """The checks, cheapest first.

    Checks 1, 2 and 5a depend on exactly TWO BLOCKS, so their failures are
    permanently valid and are cached in illegal_pairs.
    Checks 3, 4, 5b and 5c depend on the WHOLE ASSEMBLED PREFIX, so a failure
    there rejects only this candidate in this context and MUST NOT be cached --
    caching them would silently prune legal pairs for the rest of the run.

    On success the candidate is left pushed onto `thermo`; on any failure
    `thermo` is restored, so it always mirrors the accepted scaffold.
    Returns (ok, margin, k-mers this block adds).
    """
    b = cand["seq"]
    k = cfg.kmer_k

    # ---- 1. junction local criteria  (cacheable) --------------------------
    if not _junction_ok(prev_seq, b, cfg, prev_is_pscaf=(depth == 0)):
        illegal_pairs.add((prev_id, b))
        return False, 0.0, set()

    # ---- 2. pair thermodynamics  (cacheable) ------------------------------
    if not _pair_thermo_ok(prev_seq, b, cfg):
        illegal_pairs.add((prev_id, b))
        return False, 0.0, set()

    # ---- 3. k-mer disjointness  (NOT cacheable) ---------------------------
    # Note what this rule can and cannot do.  It forbids any 9 nt of contiguous
    # identity or complementarity, which bounds the damage a missed partner can
    # do -- but a self-binding pair broken by a single mismatch (7 matched, 1
    # mismatched, 6 matched, say) has no 9 nt run and passes here legitimately.
    # Catching that one is check 4's job, which is why check 4 has to be able
    # to see reverse complements at all.
    seam = scaf[-(k - 1):] + b[:k - 1]
    new_k = set(cand["kmers"]) | kmer_set(seam, k)
    new_k_rc = set(cand["kmers_rc"]) | kmer_set(revcomp(seam), k)
    if cfg.strict_kmer_disjoint:
        if (new_k & scaf_kmers) or (new_k_rc & scaf_kmers) or (new_k & new_k_rc):
            return False, 0.0, set()
    elif len(new_k & scaf_kmers) > cfg.kmer_budget:
        return False, 0.0, set()

    # ---- 4. incremental thermodynamics  (NOT cacheable) -------------------
    # Only the 42 new nucleotides can create new interactions, so only the
    # domains that touch them are tested.  That is exactly block_len = 42
    # domain starts: 29 lying wholly inside the new block (42 - 14 + 1) plus
    # the 13 that straddle the seam behind it.  (Earlier drafts said "55";
    # that double-counted.)  Partners are found through the seed index, which
    # covers the WHOLE scaffold so far -- pScaf, every earlier block, and
    # every seam between them.
    thermo.push(b)
    d = cfg.domain_len
    lo = max(0, len(scaf) - d + 1)
    hi = len(scaf) + len(b) - d
    ok, margin = thermo.check_domains(list(range(lo, hi + 1)))
    if not ok:
        thermo.pop()
        return False, 0.0, set()

    # ---- 5. closing seam: the 49th junction -------------------------------
    # The molecule is circular, so this junction is as real as any other and
    # is checked to the same standard: local criteria, then 9-mer uniqueness
    # against the whole scaffold, then thermodynamics against the whole
    # scaffold.
    if cfg.circular and depth == cfg.n_blocks - 1:

        # 5a. local criteria + local pair thermodynamics  (cacheable) -------
        if not _junction_ok(b, pscaf, cfg, next_is_pscaf=True) or \
           not _pair_thermo_ok(b, pscaf[:cfg.block_len], cfg):
            illegal_pairs.add((b, PSCAF_HEAD))
            thermo.pop()
            return False, 0.0, set()

        # 5b. 9-mer uniqueness across the closing seam  (NOT cacheable) -----
        # The 8 nine-mers that straddle the join exist only once the last
        # block is chosen, and whether they collide depends on the whole
        # scaffold, so this cannot be cached against the block alone.
        wrap_seam = b[-(k - 1):] + pscaf[:k - 1]
        wrap_k = kmer_set(wrap_seam, k)
        known = scaf_kmers | new_k
        if cfg.strict_kmer_disjoint:
            wrap_k_rc = kmer_set(revcomp(wrap_seam), k)
            if (wrap_k & known) or (wrap_k_rc & known) or \
               (wrap_k & new_k_rc) or (wrap_k & wrap_k_rc):
                thermo.pop()
                return False, 0.0, set()
        elif len(wrap_k & known) > cfg.kmer_budget:
            thermo.pop()
            return False, 0.0, set()

        # 5c. whole-scaffold thermodynamics of the 13 wrap domains ----------
        ok_w, margin_w = thermo.check_domains_wrap()
        if not ok_w:
            thermo.pop()
            return False, 0.0, set()
        if margin_w < margin:
            margin = margin_w

        # the wrap 9-mers belong to the finished circle; adding them keeps
        # scaf_kmers a truthful description of it (nothing reads it after the
        # last block, but a future post-hoc check might)
        new_k = new_k | wrap_k

    return True, margin, new_k


def _block_records(chosen: List[dict], pscaf: str, cfg: Config,
                   accept_margins: Optional[Sequence[float]] = None
                   ) -> List[dict]:
    """Per-block provenance for one finished scaffold.

    One entry per 42 nt block, in 5'->3' order along the construct, carrying
    everything needed to trace a block back to where it came from: the core it
    was grown on, its own sequence, where it sits in the finished scaffold, and
    the per-block statistics Stage 2 precomputed.  `accept_margins[i]` is the
    worst ddG margin seen at the moment block i was accepted into THIS
    scaffold, which is context-dependent and therefore not a property of the
    block in the library.
    """
    out: List[dict] = []
    for i, b in enumerate(chosen):
        start = len(pscaf) + i * cfg.block_len          # 0-based
        core = b["core"]
        cg_in_block = find_cg(b["seq"])
        dg_on = b.get("dg_on") or []
        out.append({
            "block_index": i + 1,                        # 1-based, 1..n_blocks
            "core": core,
            "core_len": len(core),
            "seq": b["seq"],
            "start_nt": start + 1,                       # 1-based, inclusive
            "end_nt": start + len(b["seq"]),
            "core_start_nt": start + 1 + cfg.motif_offset,
            "core_end_nt": start + cfg.motif_offset + len(core),
            "cpg_pos_nt": (start + cg_in_block[0] + 1) if cg_in_block else None,
            "gc": b.get("gc"),
            "dg_on_mean": b.get("dg_on_mean"),
            "dg_on_min": min(dg_on) if dg_on else None,
            "dg_on_max": max(dg_on) if dg_on else None,
            "worst_off_pscaf": b.get("worst_off_pscaf"),
            "library_margin": b.get("margin"),
            "accept_margin": (accept_margins[i]
                              if accept_margins is not None
                              and i < len(accept_margins) else None),
        })
    return out


def _score_scaffold(scaf: str, chosen: List[dict], pscaf: str,
                    cfg: Config,
                    accept_margins: Optional[Sequence[float]] = None) -> dict:
    """Full margin score over the finished, CIRCULAR scaffold.

    Two passes, and the second is the one that used to be missing:
      * the L - 13 domains that fit inside the linear sequence, and
      * the 13 domains that straddle the closing seam, where block 48's 3' end
        meets pScaf's 5' end.  The molecule is circular, so these are real
        domains that real staples will bind, and they now contribute to
        margin_min, margin_mean and the off-target count like any other.

    From v5 this genuinely includes self-binding (G6): worst_partner() queries
    the rc index in the antiparallel register, so margin_min is no longer blind
    in one eye.  margin_min values from v4 and earlier are not comparable.

    v5 also splits the score, and the reason is a direct consequence of the
    fix.  pScaf is immutable, and a real cassette can contain an inverted
    repeat -- the 393 nt cassette in use here pairs nt 150 with nt 181 over a
    perfect 9 nt complement, worth -9.90 kcal/mol for a margin of +3.89.  Once
    G6 can see self-binding at all, that one immutable site pins margin_min to
    +3.89 for EVERY scaffold the pipeline will ever build from this cassette,
    and ranking on it becomes meaningless.  So two numbers are reported:

      margin_min            every domain of the circle.  The honest number.
      margin_min_fixable    only domains containing at least one DESIGNED
                            base, i.e. the ones a different block could still
                            change.  This is what scaffolds are ranked on.

    "Fixable" is deliberately not the same split scaffold_analysis stacks its
    histograms by.  That one asks "does this window contain immutable bases?"
    and counts a boundary-spanning window as pScaf.  This one asks "could the
    design change this window at all?", so a window is pScaf-only when all
    domain_len of its bases lie inside the cassette.  The 13 domains straddling
    pScaf/block 1 and the 13 straddling the closing seam are therefore
    FIXABLE -- the design chose the blocks on one side of each, and check 4 and
    check 5c work hard to vet them.  Dropping them from the ranking key would
    hide exactly the failures those checks exist to catch.
    """
    th = Thermo(cfg)
    th.extend(scaf)
    d = cfg.domain_len
    P = len(pscaf)
    margins = []
    fixable = []
    pscaf_only = []
    wrap_margins = []
    n_bad = 0
    for st in range(0, len(scaf) - d + 1):
        worst = th.worst_partner(st)
        if worst >= 0.0:
            continue
        m = worst - th.dg_on(scaf[st:st + d])
        margins.append(m)
        # a window is pScaf's alone only if ALL of it lies inside the cassette
        (pscaf_only if st + d <= P else fixable).append(m)
        if worst < cfg.dg_report_ceiling:
            n_bad += 1
    for i in range(d - 1):                       # the closing seam
        a, worst = th.worst_partner_wrap(i)
        if worst >= 0.0:
            continue
        m = worst - th.dg_on(a)
        margins.append(m)
        fixable.append(m)                        # contains block 48's 3' end
        wrap_margins.append(m)
        if worst < cfg.dg_report_ceiling:
            n_bad += 1
    return {
        "sequence": scaf,
        "length": len(scaf),
        "pscaf_len": len(pscaf),
        "cores": [b["core"] for b in chosen],
        "blocks": [b["seq"] for b in chosen],
        "block_records": _block_records(chosen, pscaf, cfg, accept_margins),
        "margin_min": min(margins) if margins else 99.0,
        "margin_mean": sum(margins) / len(margins) if margins else 99.0,
        "margin_min_fixable": min(fixable) if fixable else 99.0,
        "margin_min_pscaf_only": min(pscaf_only) if pscaf_only else 99.0,
        "n_domains_fixable": len(fixable),
        "wrap_margin_min": min(wrap_margins) if wrap_margins else 99.0,
        "wrap_domains_checked": d - 1,
        "n_domains_scored": len(margins),
        "n_offtarget_below_ceiling": n_bad,
        "gc": sum(1 for c in scaf if c in "GC") / len(scaf),
        "n_cpg_designed": count_cg(scaf) - count_cg(pscaf),
    }


def assemble_scaffolds(block_list: Dict[str, List[dict]], pscaf: str,
                       cfg: Config, rng: random.Random, n_wanted: int,
                       illegal_pairs: Set[Tuple[str, str]],
                       layer0_used: Set[str],
                       all_scafs: List[dict]) -> Tuple[bool, dict]:
    """STAGE 3.  Returns (success, diagnostics)."""
    log = _logger(cfg)
    best_margin = max((_rank_key(s) for s in all_scafs), default=-math.inf)
    # case-insensitive: "RATCHET", "Ratchet" and "ratchet" all mean ratchet
    ratchet = cfg.optimisation_mode.strip().lower() == "ratchet"
    discards = 0

    while len(all_scafs) < n_wanted:
        t0 = time.time()
        rec, diag = search_one_scaffold(block_list, pscaf, cfg, rng,
                                        illegal_pairs, layer0_used)
        if rec is None:
            log(f"  FAILED ({diag['reason']}) after {time.time()-t0:.1f}s, "
                f"max depth {diag['max_depth_reached']}/{cfg.n_blocks}")
            return False, diag
        if ratchet and _rank_key(rec) < best_margin:
            discards += 1
            log(f"  discarded (ratchet {discards}/"
                f"{cfg.ratchet_discard_limit}): fixable margin "
                f"{_rank_key(rec):.2f} < best {best_margin:.2f}")
            if discards < cfg.ratchet_discard_limit:
                continue
            log("  ratchet discard limit reached -- keeping this scaffold and "
                "continuing (raise Config.ratchet_discard_limit to push "
                "harder)")
        discards = 0
        best_margin = max(best_margin, _rank_key(rec))
        layer0_used.add(rec["cores"][0])
        all_scafs.append(rec)
        log(f"  scaffold {len(all_scafs)}/{n_wanted}  fixable margin_min="
            f"{_rank_key(rec):.2f}  (all domains {rec['margin_min']:.2f}; "
            f"closing seam {rec['wrap_margin_min']:.2f})  "
            f"GC={rec['gc']*100:.1f}%  ({time.time()-t0:.1f}s)")
    return True, {"reason": "OK"}


# =============================================================================
# SECTION 7 -- DRIVER AND FILE I/O
# =============================================================================

def _logger(cfg: Config):
    def log(msg: str) -> None:
        if cfg.verbose:
            print(msg, flush=True)
    return log


# ---------------------------------------------------------------------------
# Reading .docx
#
# A .docx is a ZIP of XML.  python-docx is used when it is installed; otherwise
# the same text is pulled out with the standard library alone (zipfile +
# ElementTree), so nothing has to be installed to run the pipeline.
#
# Word documents are not plain text files, and that matters here: a sequence
# pasted into Word usually arrives with a heading above it, may be split across
# several paragraphs, and may carry non-breaking spaces, soft line breaks,
# residual line numbers and lower-case letters.  Blindly stripping every
# non-ACGT character would happily turn the heading "pScaf 393 nt" into the
# subsequence "CA" and splice it onto the front of the construct.  So each
# paragraph is classified whole -- it is either sequence or it is prose -- and
# anything skipped is reported rather than silently discarded.
# ---------------------------------------------------------------------------

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_paragraphs_stdlib(path: str) -> List[str]:
    """Paragraph text from a .docx using only the standard library."""
    import zipfile
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(path) as zf:
        names = [n for n in ("word/document.xml",) if n in zf.namelist()]
        if not names:
            raise ValueError(f"{path}: not a Word document (no word/document.xml)")
        root = ET.fromstring(zf.read(names[0]))

    out: List[str] = []
    for para in root.iter(W_NS + "p"):
        parts: List[str] = []
        for node in para.iter():
            tag = node.tag
            if tag == W_NS + "t":
                parts.append(node.text or "")
            elif tag == W_NS + "tab":
                parts.append("\t")
            elif tag in (W_NS + "br", W_NS + "cr"):
                parts.append("\n")
        text = "".join(parts)
        # a soft line break inside one Word paragraph is still a line to us
        out.extend(text.split("\n"))
    return out


def _docx_paragraphs(path: str) -> List[str]:
    """Paragraph text from a .docx, including text inside tables."""
    try:
        import docx                       # python-docx, if it is installed
    except ImportError:
        return _docx_paragraphs_stdlib(path)

    doc = docx.Document(path)
    out: List[str] = []
    for para in doc.paragraphs:
        out.extend(para.text.split("\n"))
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                out.extend(cell.text.split("\n"))
    return out


def _clean(line: str) -> str:
    """Normalise one line of text out of Word."""
    return (line.replace(" ", " ")     # non-breaking space
                .replace("‑", "-")     # non-breaking hyphen
                .replace("​", "")      # zero-width space
                .strip())


def _read_lines(path: str) -> List[str]:
    """Lines of text from .docx, or from a plain text / FASTA file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".docx":
        return [_clean(ln) for ln in _docx_paragraphs(path)]
    if ext == ".doc":
        raise ValueError(
            f"{path}: legacy .doc is not supported. Open it in Word and "
            f"'Save As' .docx, or convert it with "
            f"`soffice --headless --convert-to docx {path}`.")
    with open(path, encoding="utf-8-sig") as fh:
        return [_clean(ln) for ln in fh]


def read_sequence(path: str, verbose: bool = True) -> str:
    """Read a DNA sequence from a .docx, .fasta or plain text file.

    Every line is classified as a whole.  A line counts as sequence only if,
    after whitespace and digits are removed, it is at least 10 characters long
    and consists ENTIRELY of A/C/G/T/U/N.  Everything else -- headings, notes,
    FASTA description lines -- is skipped and reported, so a stray heading can
    never leak bases into the construct.
    """
    seq_parts: List[str] = []
    skipped: List[str] = []
    for raw in _read_lines(path):
        if not raw or raw.startswith(">") or raw.startswith("#"):
            continue
        candidate = re.sub(r"[\s\d]", "", raw).upper()
        if len(candidate) >= 10 and not (set(candidate) - set("ACGTUN")):
            seq_parts.append(candidate)
        elif raw:
            skipped.append(raw)

    seq = "".join(seq_parts).replace("U", "T")
    if not seq:
        raise ValueError(
            f"{path}: no sequence found. Lines are only accepted when they "
            f"consist entirely of A/C/G/T/N (spaces and digits are ignored) "
            f"and are at least 10 characters long."
            + (f" Skipped: {skipped[:5]}" if skipped else ""))
    if verbose and skipped:
        print(f"  {os.path.basename(path)}: skipped {len(skipped)} non-sequence "
              f"line(s), e.g. {skipped[0][:60]!r}")
    if verbose:
        print(f"  {os.path.basename(path)}: read {len(seq)} nt from "
              f"{len(seq_parts)} line(s)")
    return seq


def read_patterns(path: str, verbose: bool = True) -> List[str]:
    """Read IUPAC patterns from a .docx or plain text file, one per line.

    '#' starts a comment.  A line counts as a pattern only if what remains is
    4-30 characters of IUPAC alphabet; prose in the document is skipped and
    reported.
    """
    valid = set(IUPAC_CODES)
    out: List[str] = []
    skipped: List[str] = []
    for raw in _read_lines(path):
        line = raw.split("#", 1)[0].strip().upper()
        line = re.sub(r"\s", "", line)
        if not line:
            continue
        if 4 <= len(line) <= 30 and not (set(line) - valid):
            if line not in out:
                out.append(line)
        else:
            skipped.append(raw.strip())

    if not out:
        raise ValueError(
            f"{path}: no IUPAC patterns found. A pattern line must be 4-30 "
            f"characters drawn from {''.join(sorted(valid))}."
            + (f" Skipped: {skipped[:5]}" if skipped else ""))
    if verbose and skipped:
        print(f"  {os.path.basename(path)}: skipped {len(skipped)} "
              f"non-pattern line(s), e.g. {skipped[0][:60]!r}")
    return out


def save_block_list(path: str, block_list: Dict[str, List[dict]],
                    core_status: Dict[str, str], cfg: Config) -> None:
    payload = {
        "config_hash": cfg.hash(),
        "criteria_version": cfg.criteria_version,
        "seed": cfg.seed,
        "blocks_per_core": cfg.blocks_per_core,
        "core_status": core_status,
        "cores": block_list,
    }
    with open(path, "w") as fh:
        json.dump(payload, fh)


def load_block_list(path: str, cfg: Config
                    ) -> Tuple[Dict[str, List[dict]], Set[str], Dict[str, str]]:
    with open(path) as fh:
        payload = json.load(fh)
    if payload.get("config_hash") != cfg.hash():
        old_v = payload.get("criteria_version", "<=4")
        extra = ""
        if old_v != cfg.criteria_version:
            extra = (f"\n  criteria_version {old_v} -> {cfg.criteria_version}: "
                     f"these blocks were vetted under a DIFFERENT set of "
                     f"checks and must not be reused.")
        raise ValueError(
            f"{path} was built under different criteria "
            f"(hash {payload.get('config_hash')} vs {cfg.hash()}). "
            f"Delete it or restore the old Config.{extra}")
    bl = payload["cores"]
    seen = {b["seq"] for v in bl.values() for b in v}
    return bl, seen, payload.get("core_status", {})


def _rank_key(s: dict) -> float:
    """What scaffolds are ranked and ratcheted on: the worst margin among the
    domains the design could still change.

    Falls back to margin_min for records made before v5, which have no
    fixable/pScaf-only split.  See _score_scaffold() for why the split exists.
    """
    return s.get("margin_min_fixable", s["margin_min"])


def _fmt(v, spec: str = ".3f"):
    """CSV cell: blank for a missing value, otherwise formatted."""
    return "" if v is None else format(v, spec)


def write_block_table(path: str, ranked: List[dict], cfg: Config) -> None:
    """One row per 42 nt block PER SCAFFOLD.

    This is the provenance table: every block that went into every scaffold,
    which scaffold it went into, where in that scaffold it sits, and which core
    it was grown on.  Scaffolds appear in the same rank order as the scaffold
    CSV, so `scaffold_rank` joins the two files.

    Reconstruction check: for one scaffold, concatenating `block_sequence` in
    `block_index` order and prefixing pScaf reproduces the scaffold sequence
    exactly.
    """
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "scaffold_rank",        # 1 = best, matches <prefix>.csv
            "scaffold_id",          # scaffold_1, scaffold_2, ...
            "block_index",          # 1..n_blocks, 5'->3' along the scaffold
            "core",                 # the CpG core this block was grown on
            "core_len",
            "block_sequence",       # the 42 nt block itself
            "block_len",
            "start_nt",             # 1-based coords in the finished scaffold,
            "end_nt",               #   which begins with the pScaf cassette
            "core_start_nt",
            "core_end_nt",
            "cpg_pos_nt",           # position of the C of this block's CpG
            "gc_percent",
            "dg_on_mean",           # mean 14 nt on-target dG inside the block
            "dg_on_min",
            "dg_on_max",
            "worst_off_target_dg_vs_pscaf",
            "library_margin",       # precomputed block margin (vs pScaf alone)
            "accept_margin",        # worst ddG margin when it was accepted here
        ])
        for rank, s in enumerate(ranked, 1):
            recs = s.get("block_records")
            if not recs:                       # older records: rebuild what we can
                recs = [{"block_index": i + 1, "core": c, "seq": b}
                        for i, (c, b) in enumerate(zip(s.get("cores", []),
                                                       s.get("blocks", [])))]
            for r in recs:
                w.writerow([
                    rank,
                    f"scaffold_{rank}",
                    r.get("block_index"),
                    r.get("core", ""),
                    r.get("core_len", len(r.get("core", "")) or ""),
                    r.get("seq", ""),
                    len(r.get("seq", "")),
                    r.get("start_nt", ""),
                    r.get("end_nt", ""),
                    r.get("core_start_nt", ""),
                    r.get("core_end_nt", ""),
                    r.get("cpg_pos_nt") if r.get("cpg_pos_nt") else "",
                    _fmt(r.get("gc") * 100 if r.get("gc") is not None else None,
                         ".2f"),
                    _fmt(r.get("dg_on_mean")),
                    _fmt(r.get("dg_on_min")),
                    _fmt(r.get("dg_on_max")),
                    _fmt(r.get("worst_off_pscaf")),
                    _fmt(r.get("library_margin")),
                    _fmt(r.get("accept_margin")),
                ])


def write_scaffolds(prefix: str, scafs: List[dict], cfg: Config) -> List[str]:
    """Ranked best-first by margin_min, then margin_mean.

    Writes three files and returns their paths:
      <prefix>.csv          one row per scaffold
      <prefix>_blocks.csv   one row per block per scaffold (provenance table)
      <prefix>.fasta        the sequences
    """
    ranked = sorted(scafs, key=lambda s: (-_rank_key(s), -s["margin_mean"]))
    import csv
    with open(prefix + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "margin_min_fixable", "margin_min", "margin_mean",
                    "margin_min_pscaf_only",
                    "closing_seam_margin_min", "n_domains_scored",
                    "n_domains_fixable",
                    "n_offtarget_below_-7", "gc_percent", "n_designed_cpg",
                    "length", "pscaf_len", "criteria_version",
                    "cores", "sequence"])
        for i, s in enumerate(ranked, 1):
            w.writerow([i, f"{_rank_key(s):.3f}",
                        f"{s['margin_min']:.3f}", f"{s['margin_mean']:.3f}",
                        f"{s.get('margin_min_pscaf_only', 99.0):.3f}",
                        f"{s.get('wrap_margin_min', float('nan')):.3f}",
                        s.get("n_domains_scored", ""),
                        s.get("n_domains_fixable", ""),
                        s["n_offtarget_below_ceiling"], f"{s['gc']*100:.2f}",
                        s["n_cpg_designed"], s["length"],
                        s.get("pscaf_len", ""), cfg.criteria_version,
                        ";".join(s["cores"]), s["sequence"]])

    write_block_table(prefix + "_blocks.csv", ranked, cfg)

    with open(prefix + ".fasta", "w") as fh:
        for i, s in enumerate(ranked, 1):
            fh.write(f">scaffold_{i} margin_min={s['margin_min']:.3f} "
                     f"margin_mean={s['margin_mean']:.3f} len={s['length']} "
                     f"circular\n")
            for j in range(0, len(s["sequence"]), 70):
                fh.write(s["sequence"][j:j + 70] + "\n")

    return [prefix + ".csv", prefix + "_blocks.csv", prefix + ".fasta"]


def run_pipeline(pscaf_path: Optional[str] = None,
                 motifs_path: Optional[str] = None,
                 n_scaffolds: Optional[int] = None,
                 seed: Optional[int] = None,
                 block_list_path: str = "block_list.json",
                 out_prefix: str = "scaffolds",
                 cfg: Optional[Config] = None) -> dict:
    """Top-level driver.  Prompts for anything not supplied."""
    if pscaf_path is None:
        pscaf_path = input(
            "pScaf sequence file (.docx / .fasta / .txt) [pscaf.docx]: "
        ).strip() or "pscaf.docx"
    if motifs_path is None:
        motifs_path = input(
            "IUPAC motif file (.docx / .txt) [motifs.docx]: "
        ).strip() or "motifs.docx"
    if n_scaffolds is None:
        n_scaffolds = int(input("Number of scaffolds to generate [5]: ").strip()
                          or "5")
    if seed is None:
        seed = int(input("Random seed [1]: ").strip() or "1")

    cfg = cfg or Config()
    cfg.seed = seed
    log = _logger(cfg)
    rng = random.Random(seed)

    # Cheap insurance, every run: the seed-index register is the thing that was
    # silently wrong for four versions, so it is asserted before any work.
    verify_seed_register(cfg, verbose=False)

    log("=" * 70)
    log("reading inputs")
    pscaf = read_sequence(pscaf_path, cfg.verbose)
    patterns = read_patterns(motifs_path, cfg.verbose)
    log("=" * 70)
    log(f"pScaf        {len(pscaf)} nt   ({count_cg(pscaf)} native CpGs, exempt)")
    log(f"patterns     {len(patterns)}: {', '.join(patterns)}")
    log(f"target       {cfg.n_blocks} x {cfg.block_len} nt + pScaf = "
        f"{len(pscaf) + cfg.n_blocks * cfg.block_len} nt (circular)")
    log(f"salt         {cfg.mg_mM} mM Mg2+  ->  "
        f"{cfg.na_eq_M*1000:.0f} mM Na+ equivalent")
    log(f"draw         composition weights applied at: {cfg.base_weight_scope}")
    log(f"criteria     v{cfg.criteria_version}  (G6 register verified)")
    log(f"seed {seed}   config {cfg.hash()}")
    log("=" * 70)

    # ---- STAGE 1 -----------------------------------------------------------
    log("\nSTAGE 1  enumerate motifs")
    filtered, s1_report = enumerate_motifs(patterns, pscaf, cfg)
    if cfg.max_cores and cfg.max_cores < len(filtered):
        # random, not alphabetical: an alphabetical slice of an IUPAC expansion
        # shares its leading bases, which biases every junction in the design
        filtered = sorted(rng.sample(filtered, cfg.max_cores))
        s1_report["subsampled_to"] = cfg.max_cores
        log(f"  subsampled to {cfg.max_cores} cores (Config.max_cores)")

    # ---- block library: load or build --------------------------------------
    block_list: Dict[str, List[dict]] = {}
    seen: Set[str] = set()
    core_status: Dict[str, str] = {}
    if os.path.exists(block_list_path):
        try:
            block_list, seen, core_status = load_block_list(block_list_path, cfg)
            have = sum(len(v) for v in block_list.values())
            log(f"\nloaded {have} blocks from {block_list_path}")
        except ValueError as e:
            log(f"\n{e}\n  -> rebuilding")

    illegal_pairs: Set[Tuple[str, str]] = set()
    layer0_used: Set[str] = set()
    all_scafs: List[dict] = []
    rounds = []

    for rnd in range(1, cfg.max_rounds + 1):
        log(f"\nSTAGE 2  generate blocks  (round {rnd}, "
            f"blocks_per_core = {cfg.blocks_per_core})")
        block_list, seen, core_status = generate_blocks(
            filtered, pscaf, cfg, rng, block_list, seen, core_status)
        save_block_list(block_list_path, block_list, core_status, cfg)
        n_blocks_total = sum(len(v) for v in block_list.values())
        n_usable = sum(1 for c in filtered if block_list.get(c))
        log(f"  library: {n_blocks_total} blocks over {n_usable} usable cores"
            f"   (written to {block_list_path})")
        if n_usable < cfg.n_blocks:
            raise RuntimeError(
                f"Only {n_usable} cores produced any block, but "
                f"{cfg.n_blocks} distinct cores are needed.")

        log(f"\nSTAGE 3  assemble scaffolds  (want {n_scaffolds})")
        ok, diag = assemble_scaffolds(block_list, pscaf, cfg, rng, n_scaffolds,
                                      illegal_pairs, layer0_used, all_scafs)
        rounds.append({"round": rnd, "blocks_per_core": cfg.blocks_per_core,
                       "library": n_blocks_total, "scaffolds": len(all_scafs),
                       "diagnostics": diag})
        if ok:
            break
        if diag["reason"] == FAIL_LAYER0 and cfg.blocks_per_core > 512:
            log("  layer-0 exhaustion with a large library: the criteria, not "
                "the library size, are binding. Stopping.")
            break
        cfg.blocks_per_core *= 2
        log(f"  -> doubling blocks_per_core to {cfg.blocks_per_core} and "
            f"retrying (illegal_pairs kept: {len(illegal_pairs)})")
    else:
        log(f"\nmax_rounds ({cfg.max_rounds}) reached.")

    # ---- outputs ------------------------------------------------------------
    if all_scafs:
        paths = write_scaffolds(out_prefix, all_scafs, cfg)
        n_rows = sum(len(s["blocks"]) for s in all_scafs)
        log(f"\nwrote {len(all_scafs)} scaffolds to "
            f"{paths[0]} / {paths[2]}  (ranked best first)")
        log(f"wrote {n_rows} block rows to {paths[1]}  "
            f"(scaffold, position, core, sequence)")
        best = max(all_scafs, key=_rank_key)
        log(f"best fixable margin_min = {_rank_key(best):.2f} kcal/mol "
            f"(threshold {cfg.ddg_threshold}); closing seam "
            f"{best['wrap_margin_min']:.2f}")
        floor = min(s.get("margin_min_pscaf_only", 99.0) for s in all_scafs)
        if floor < cfg.ddg_threshold:
            log(f"NOTE: pScaf pairs with itself somewhere, margin "
                f"{floor:+.2f} < {cfg.ddg_threshold}. The cassette is "
                f"immutable, so no")
            log(f"      choice of blocks can lift it and it would pin "
                f"margin_min for every scaffold; that is why")
            log(f"      ranking uses margin_min_fixable. Run "
                f"scaffold_analysis.py to see where, and expect the")
            log(f"      staples spanning that region to have a competitor.")
    else:
        log("\nno scaffolds produced.")

    report = {"config": asdict(cfg), "config_hash": cfg.hash(),
              "stage1": s1_report, "core_status_counts":
                  {v: sum(1 for x in core_status.values() if x == v)
                   for v in set(core_status.values())},
              "rounds": rounds, "n_scaffolds": len(all_scafs)}
    with open("run_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    log("wrote run_report.json")

    return {"scaffolds": all_scafs, "block_list": block_list,
            "filtered_list": filtered, "report": report, "config": cfg}


# =============================================================================
# SECTION 8 -- VERIFICATION, DEMO, SELF TEST
# =============================================================================

def verify_seed_register(cfg: Optional[Config] = None,
                         verbose: bool = True) -> dict:
    """Planted control for the reverse-complement register (criterion G6).

    This is the test whose absence let the v4 bug live for four versions.  It
    plants a PERFECT reverse complement of a known domain far away in an
    otherwise random sequence and asserts that the pipeline notices.  A perfect
    complement has ddG exactly 0 against its partner's on-target duplex, so it
    is the most unmissable self-binding site that can exist: any G6
    implementation that does not fail on it is not working at all.

    Five assertions:
      1. the corrected lookup (query A, flip=True) nominates the planted site;
      2. the v4 lookup (query revcomp(A), flip=False) does NOT -- kept as a
         regression witness, so if anyone reintroduces it the test says so;
      3. every candidate the v4 lookup *did* return is a forward match, i.e.
         it was silently doing the off-target index's job;
      4. check_domains() now REJECTS the planted domain, and worst_partner()
         prices it at the full on-target energy;
      5. the unified circular overlap rule, separated(st, s, d, L), agrees with
         v4's hand-written interval rule for every wrap domain and every
         partner start -- so replacing it changed nothing.

    Returns a dict of what it measured.  Raises AssertionError on failure.
    """
    cfg = cfg or Config()
    d = cfg.domain_len
    k = cfg.seed_len
    rng = random.Random(4242)
    L = 2000
    seq = list("".join(rng.choice("ACGT") for _ in range(L)))

    src, rc_at = 300, 1500
    a = "".join(seq[src:src + d])
    seq[rc_at:rc_at + d] = list(revcomp(a))
    seq = "".join(seq)

    th = Thermo(cfg)
    th.extend(seq)

    # 1. the corrected register finds it
    good = th.rev.candidate_starts(a, d, flip=True)
    assert rc_at in good, (
        f"G6 REGRESSION: a perfect reverse complement planted at {rc_at} is "
        f"not among the {len(good)} candidates the rc index offers for the "
        f"domain at {src}.  seed_register(flip=True) is wrong.")

    # 2. and the v4 call does not -- the bug, pinned down
    bad = th.rev.candidate_starts(revcomp(a), d, flip=False)
    assert rc_at not in bad, (
        "the v4 lookup unexpectedly found the planted site; this control no "
        "longer distinguishes the two registers, so rewrite it before "
        "trusting it.")

    # 3. what the v4 call returned instead: forward matches
    fwd_like = sum(1 for s in bad
                   if longest_common_substring(a, seq[s:s + d]) >= k)
    assert fwd_like == len(bad), (
        "the v4 rc lookup returned something that is neither a forward nor a "
        "reverse-complement match; the index keying has changed too.")

    # 4. G6 now fires, and prices it correctly
    ok, margin = th.check_domains([src])
    assert not ok, ("check_domains() accepted a domain with a perfect reverse "
                    "complement 1,200 nt away -- G6 is still blind.")
    on = duplex_dG_perfect(a, cfg)
    worst = th.worst_partner(src)
    assert abs(worst - on) < 1e-9, (
        f"worst_partner() priced a perfect reverse complement at {worst:+.3f} "
        f"instead of the on-target {on:+.3f}.")

    # 5. the unified overlap rule matches v4's interval rule exactly
    mismatches = 0
    for i in range(d - 1):
        st = (L - (d - 1) + i) % L
        for s in range(0, L - d + 1):
            v4_skip = (s <= i) or (s >= L - 2 * (d - 1) + i)
            if v4_skip == separated(st, s, d, L):
                mismatches += 1
    assert mismatches == 0, (
        f"separated(..., L) disagrees with the v4 wrap-exclusion rule at "
        f"{mismatches} (wrap domain, partner) combinations.")

    out = {"planted_at": rc_at, "domain_at": src,
           "candidates_corrected": len(good), "candidates_v4": len(bad),
           "v4_candidates_that_were_forward_matches": fwd_like,
           "dg_on": on, "worst_partner": worst, "ddg": worst - on,
           "wrap_rule_mismatches": mismatches}
    if verbose:
        print("verify_seed_register")
        print(f"  planted a perfect revcomp of the domain at nt {src + 1} "
              f"at nt {rc_at + 1} in a {L} nt random sequence")
        print(f"  corrected register  {len(good):>3d} candidates, planted site "
              f"FOUND")
        print(f"  v4 register         {len(bad):>3d} candidates, planted site "
              f"absent; all {fwd_like} were forward matches")
        print(f"  check_domains       REJECTS it, ddG {worst - on:+.2f} "
              f"(bar {cfg.ddg_threshold})")
        print(f"  wrap overlap rule   agrees with v4's interval rule at all "
              f"{(d - 1) * (L - d + 1)} (i, s) combinations")
    return out


def _write_demo_inputs(pscaf: str) -> Tuple[str, str]:
    """Write the demo's pScaf and motif files as .docx if python-docx is
    installed, otherwise as plain text.  The .docx versions are deliberately
    messy -- a heading, blank paragraphs, the sequence broken across several
    line-numbered paragraphs -- so the demo exercises the line classifier
    rather than a tidy file that would pass either way."""
    try:
        import docx
    except ImportError:
        with open("demo_pscaf.fasta", "w") as fh:
            fh.write(">demo_pscaf\n" + pscaf + "\n")
        with open("demo_motifs.txt", "w") as fh:
            fh.write("# mouse-optimal RRCGYY with three free 5' bases\n")
            fh.write("NNNRRCGYY\n")
        print("  (python-docx not installed -- demo inputs written as "
              "plain text instead of .docx)")
        return "demo_pscaf.fasta", "demo_motifs.txt"

    d = docx.Document()
    d.add_heading("pScaf 393 nt cassette", level=1)
    d.add_paragraph("Synthetic sequence for the demo run. 393 nt.")
    d.add_paragraph("")
    for i in range(0, len(pscaf), 60):                   # line-numbered blocks
        d.add_paragraph(f"{i + 1:>5}  " + " ".join(
            pscaf[j:j + 10] for j in range(i, min(i + 60, len(pscaf)), 10)))
    d.save("demo_pscaf.docx")

    m = docx.Document()
    m.add_heading("CpG core patterns", level=1)
    m.add_paragraph("One IUPAC pattern per line. R=AG, Y=CT, N=ACGT.")
    m.add_paragraph("Mouse-optimal RRCGYY with three free 5' bases; the CG "
                    "lands 5-6 nt from the core's 5' end.")
    m.add_paragraph("NNNRRCGYY")
    m.add_paragraph("# NNNGTCGTT   <- human-optimal, commented out")
    m.save("demo_motifs.docx")
    return "demo_pscaf.docx", "demo_motifs.docx"


def verify_block_table(path: str, scafs: List[dict], pscaf: str,
                       cfg: Config) -> None:
    """Read <prefix>_blocks.csv back and prove it reconstructs every scaffold.

    Cheap insurance that the provenance table really is the scaffold, and not
    an independently-assembled list that could drift out of step with it.
    """
    import csv
    ranked = sorted(scafs, key=lambda s: (-_rank_key(s), -s["margin_mean"]))
    got: Dict[int, List[Tuple[int, str, str, int]]] = defaultdict(list)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            got[int(row["scaffold_rank"])].append(
                (int(row["block_index"]), row["core"], row["block_sequence"],
                 int(row["start_nt"])))
    assert len(got) == len(ranked), "block table is missing scaffolds"
    for rank, s in enumerate(ranked, 1):
        rows = sorted(got[rank])
        assert len(rows) == cfg.n_blocks, \
            f"scaffold {rank}: {len(rows)} block rows, expected {cfg.n_blocks}"
        rebuilt = pscaf + "".join(r[2] for r in rows)
        assert rebuilt == s["sequence"], \
            f"scaffold {rank}: block rows do not reconstruct the sequence"
        for i, (idx, core, seq, start) in enumerate(rows):
            assert idx == i + 1
            assert seq.startswith(core), \
                f"scaffold {rank} block {idx}: core is not at offset 0"
            assert s["sequence"][start - 1:start - 1 + len(seq)] == seq, \
                f"scaffold {rank} block {idx}: start_nt is wrong"
        assert len({r[1] for r in rows}) == cfg.n_blocks, \
            f"scaffold {rank}: cores are not distinct"
    print(f"  block table                OK, {sum(len(v) for v in got.values())}"
          f" rows over {len(got)} scaffolds; every scaffold reconstructs "
          f"exactly from its blocks")


def verify_closing_seam(scafs: List[dict], cfg: Config) -> None:
    """Prove the 49th junction really was checked against the whole scaffold.

    Three assertions, one per gap that v3.1 closed:
      1. the 13 wrap domains exist and were scored (they are in margin_min);
      2. every 9-mer straddling the closing seam is unique in the circle;
      3. no wrap domain has an off-target partner anywhere in the scaffold
         that breaches the ddG threshold -- checked here by brute force,
         with NO seed index, so it is an independent test of check 5c.
    """
    d = cfg.domain_len
    k = cfg.kmer_k
    for n, s in enumerate(scafs, 1):
        scaf = s["sequence"]
        L = len(scaf)
        circ = scaf + scaf[:max(d, k) - 1]

        # 1. the wrap domains were scored
        assert s.get("wrap_domains_checked") == d - 1, \
            "the closing-seam domains are missing from the score"
        assert s.get("wrap_margin_min") is not None

        # 2. 9-mer uniqueness across the seam, both strands
        all_k = [circ[i:i + k] for i in range(L)]          # every circular 9-mer
        counts = defaultdict(int)
        for x in all_k:
            counts[x] += 1
        for i in range(L - (k - 1), L):                    # the seam 9-mers
            x = circ[i:i + k]
            assert counts[x] == 1, \
                f"scaffold {n}: seam 9-mer {x} occurs {counts[x]}x in the circle"
            assert counts[revcomp(x)] == 0, \
                f"scaffold {n}: seam 9-mer {x} has its revcomp in the circle"

        # 3. brute-force thermodynamics of every wrap domain vs every window
        worst_margin = math.inf
        for i in range(d - 1):
            a = circ[L - (d - 1) + i:L - (d - 1) + i + d]
            on_a = duplex_dG_perfect(a, cfg)
            occ = set(range(L - (d - 1) + i, L)) | set(range(0, i + 1))
            for st in range(L):
                # circular coordinates on both sides, so a partner window that
                # itself wraps is compared against the wrap domain correctly
                if occ & {(st + t) % L for t in range(d)}:
                    continue
                b = circ[st:st + d]
                for dg in (sim_dG(a, b, cfg), comp_dG(a, b, cfg)):
                    if dg >= 0.0:
                        continue
                    for on in (on_a, duplex_dG_perfect(b, cfg)):
                        worst_margin = min(worst_margin, dg - on)
        assert worst_margin >= cfg.ddg_threshold, \
            (f"scaffold {n}: brute force found a closing-seam off-target with "
             f"margin {worst_margin:.2f} < {cfg.ddg_threshold}")
        print(f"  closing seam scaffold {n}     OK, 13 wrap domains, seam "
              f"9-mers unique, brute-force worst margin "
              f"{worst_margin:+.2f} kcal/mol")


def _demo():
    """Small end-to-end run on a synthetic pScaf, for checking the machinery.

    Writes Word-format input files and runs the whole pipeline at reduced
    scale, so it finishes in well under a minute.
    """
    cfg = Config()
    cfg.n_blocks = 8              # small target so the demo is quick
    cfg.blocks_per_core = 4
    cfg.max_cores = 80
    cfg.stall_limit = 20_000
    cfg.max_rounds = 3
    rng = random.Random(7)

    pscaf = "".join(rng.choice("ACGT") for _ in range(393))

    print("--- sanity checks " + "-" * 52)
    print(f"  revcomp(GACGTT)            {revcomp('GACGTT')}   (expect AACGTC)")
    print(f"  Na+ equivalent of 10 mM Mg {cfg.na_eq_M * 1000:.0f} mM")
    print(f"  perfect 14-mer duplex      "
          f"{duplex_dG_perfect('GACGTTACGTACGT', cfg):+.2f} kcal/mol")
    a = "AGCTTGCAGGTACA"
    b = "AGCTTGAAGGTACA"          # matches 6, mismatches 2, matches 6
    print("  bubble model, 6+6 with a 2x2 loop:")
    print(f"    naive 'longest perfect helix only' "
          f"{duplex_dG_perfect('AGCTTG', cfg):+.2f} kcal/mol -> looks harmless")
    print(f"    bubble model                      "
          f"{sim_dG(a, b, cfg):+.2f} kcal/mol -> competes with a real staple")
    print(f"  hairpin GCCTAAATTAGGC      {hairpin_dG('GCCTAAATTAGGC', cfg):+.2f}"
          f" kcal/mol (4 bp stem, 5 nt loop)")
    # the number of new domains per appended block is block_len, always
    d, bl = cfg.domain_len, cfg.block_len
    print(f"  new domains per block      {(bl - d + 1)} inside + {d - 1} across "
          f"the seam = {bl} (not 55)")
    print("-" * 70)

    # the control that the v4 bug would have failed
    verify_seed_register(cfg)
    print("-" * 70)

    pscaf_path, motifs_path = _write_demo_inputs(pscaf)
    print(f"  demo inputs                {pscaf_path}, {motifs_path}")
    roundtrip = read_sequence(pscaf_path, verbose=False)
    assert roundtrip == pscaf, "docx round-trip lost or altered bases"
    print(f"  docx round-trip            OK, {len(roundtrip)} nt recovered "
          f"(heading and line numbers correctly ignored)")
    print("-" * 70)

    if os.path.exists("demo_block_list.json"):
        os.remove("demo_block_list.json")

    out = run_pipeline(pscaf_path=pscaf_path, motifs_path=motifs_path,
                       n_scaffolds=2, seed=7,
                       block_list_path="demo_block_list.json",
                       out_prefix="demo_scaffolds", cfg=cfg)

    if out["scaffolds"]:
        print("--- output checks " + "-" * 52)
        verify_block_table("demo_scaffolds_blocks.csv", out["scaffolds"],
                           pscaf, cfg)
        verify_closing_seam(out["scaffolds"], cfg)
        print("-" * 70)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true",
                    help="run a small synthetic end-to-end test")
    ap.add_argument("--verify-register", action="store_true",
                    help="run the planted reverse-complement control and exit")
    ap.add_argument("--pscaf")
    ap.add_argument("--motifs")
    ap.add_argument("-n", "--n-scaffolds", type=int)
    ap.add_argument("-s", "--seed", type=int)
    args = ap.parse_args()
    if args.verify_register:
        verify_seed_register()
    elif args.demo:
        _demo()
    else:
        run_pipeline(pscaf_path=args.pscaf, motifs_path=args.motifs,
                     n_scaffolds=args.n_scaffolds, seed=args.seed)
