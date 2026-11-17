"""Candidate generation and orthogonality filtering.

Wraps `scaffold_pipeline.build_block` (which handles backtracking 42-mer generation
under L1-L4 and pScaf/dG weights) and provides:
  1. `sweep_plan`: turn a factor report into fix / sweep / randomize decisions,
  2. `expand_pattern` & `generate`: expand IUPAC cores and generate 42-mers,
  3. `enforce_fixed`: filter candidates to match FIX factor values,
  4. `OrthogonalityGuard`: enforce k-mer disjointness during greedy selection.
"""

from __future__ import annotations

import random

from .features import revcomp
from .factors import FIX, SWEEP, RANDOMIZE
from . import scaffold_pipeline as sp

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "N": "ACGT", "S": "CG",
         "V": "ACG", "B": "CGT", "D": "AGT", "H": "ACT", "W": "AT",
         "R": "AG", "Y": "CT", "K": "GT", "M": "AC"}

ROUND1_PATTERNS = ["NSSVTTCGT", "NSSTVTCGT", "NSSVTCGT", "NSSTTCGT", "NSSTCGT"]
ROUND_PATTERNS = ["NSSWCGT", "NSSNWCGT", "NSSNNWCGT", "NSSNNNWCGT", "NSSNNNNWCGT"]


def expand_pattern(pattern: str) -> list[str]:
    out = [""]
    for ch in pattern:
        out = [p + b for p in out for b in IUPAC[ch]]
    return out


def sweep_plan(rows, levels_per_factor: int = 4) -> dict:
    """{factor: 'sweep'|'fix'|'randomize'} plus the fixed values to hold."""
    plan = {"sweep": [], "fix": {}, "randomize": []}
    for r in rows:
        if r.decision == SWEEP:
            plan["sweep"].append(r.factor)
        elif r.decision == FIX:
            plan["fix"][r.factor] = r.best_value
        else:
            plan["randomize"].append(r.factor)
    plan["levels_per_factor"] = levels_per_factor
    return plan


def generate(cores, n_per_core=20, seed=0, cfg=None, pscaf=None):
    """Generate candidate 42-mers using scaffold_pipeline.build_block."""
    if cfg is None:
        cfg = sp.Config()
    elif isinstance(cfg, dict):
        valid = {k: v for k, v in cfg.items() if k in sp.Config.__dataclass_fields__}
        cfg = sp.Config(**valid)
    rng = random.Random(seed)
    if pscaf:
        pscaf_7mers = sp.kmer_set(pscaf, 7)
        samples = [sp.duplex_dG_perfect(pscaf[i:i + cfg.domain_len], cfg)
                   for i in range(0, len(pscaf) - cfg.domain_len, 7)]
        dg_target = sum(samples) / len(samples) if samples else 0.0
    else:
        pscaf_7mers, dg_target = set(), 0.0

    out = []
    for core in cores:
        for _ in range(n_per_core):
            blk, reason = sp.build_block(core, cfg, rng, pscaf_7mers, dg_target)
            if blk:
                out.append({"sequence": blk, "core": core})
    return out


def enforce_fixed(candidates, fixed: dict):
    """Keep only candidates whose FIX factors already sit at their best value.

    Filtering after candidate generation is the cheap way and is fine
    while the fixed set is small; if most candidates get thrown away, push the
    constraint into the generator instead.
    """
    if not fixed:
        return candidates
    from .features import FACTORS
    out = []
    for c in candidates:
        s = c["sequence"]
        ok = True
        for f, want in fixed.items():
            if want is None or f not in FACTORS:
                continue
            val = FACTORS[f][1](s)
            if isinstance(want, tuple):
                op, thresh = want
                if (op == ">=" and float(val) < thresh) or (op == "<=" and float(val) > thresh):
                    ok = False
                    break
            elif str(val) != str(want):
                ok = False
                break
        if ok:
            out.append(c)
    return out


class OrthogonalityGuard:
    """ Rejects a candidate that repeats a k-mer internally, matches its own
    reverse complement, shares a k-mer with `reference` (pScaf above all), or
    shares one with a sequence already accepted.

    Not a substitute for Stage 3, which checks the assembled scaffold with
    nearest-neighbour dG margins. At kmer_k >= cfg.kmer_k (9) and
    max_identity off, this only rejects what could never survive Stage 3.
    Below that k, or with max_identity on, it starts rejecting blocks Stage 3
    would have accepted.
    """

    def __init__(self, kmer_k=10, max_identity=None, existing=(), reference=()):
        """`max_identity` caps pairwise percent identity and defaults to OFF.

        `reference` holds long immutable sequences every candidate must avoid
        -- pScaf above all.
        """
        self.k = kmer_k
        self.max_identity = max_identity
        self.accepted = []
        self.reference_kmers = set()
        for r in reference:
            ks = self._kmers(r)
            self.reference_kmers |= ks | {revcomp(w) for w in ks}
        for s in existing:
            self.accept(s)

    def _kmers(self, s):
        return {s[i:i + self.k] for i in range(len(s) - self.k + 1)}

    def ok(self, s):
        ks_list = [s[i:i + self.k] for i in range(len(s) - self.k + 1)]
        ks = set(ks_list)
        ks_rc = {revcomp(w) for w in ks}
        if len(ks) < len(ks_list) or (ks & ks_rc) or (ks & self.reference_kmers):
            return False
        for other, ko in self.accepted:
            if ks & ko or ks_rc & ko:
                return False
            if self.max_identity is not None:
                n = min(len(s), len(other))
                if sum(a == b for a, b in zip(s[:n], other[:n])) / n > self.max_identity:
                    return False
        return True

    def accept(self, s):
        self.accepted.append((s, self._kmers(s)))
