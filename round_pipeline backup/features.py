"""Turn a 42-mer into features, grouped into factors.

Importance, confidence and coverage are all computed per FACTOR, 
not per column, because the factor is what you can choose to sweep or freeze.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from itertools import product
from functools import lru_cache


BASES = "ACGT"
COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def max_run(s: str, alphabet: str) -> int:
    best = cur = 0
    prev = ""
    for ch in s:
        if ch == prev and ch in alphabet:
            cur += 1
        elif ch in alphabet:
            cur, prev = 1, ch
        else:
            cur, prev = 0, ""
        best = max(best, cur)
    return best

def tail_kmer2_counts(s: str) -> list[int]:
    pos = cpg_positions(s)
    tail = s[pos[0] + 5:] if pos else s
    return _kmer_counts(tail, 2, KMER2)

def cpg_positions(s: str) -> list[int]:
    return [m.start() for m in re.finditer("(?=CG)", s)]

try:
    import RNA
    RNA.params_load_DNA_Mathews2004()
    # _HAVE_VIENNA = True
    _HAVE_VIENNA = False
except ImportError:
    _HAVE_VIENNA = False
    print("Warning: Fallback in [features]. ViennaRNA unavailable; using scaffold_pipeline approximation")


from . import scaffold_pipeline as _sp
_SP_CFG = _sp.Config()

@lru_cache(maxsize=1 << 18)
def _approximate_self_structure(s: str) -> float:
    """min(best hairpin, best homodimer)

    hairpin_dG is Stage 3's G7 criterion; comp_dG(s, s) is the same alignment
    engine asked whether two copies of the block pair with each other. Both
    return 0.0 when no helix of cfg.min_helix can form, and <= 0 otherwise, so
    more negative = more structure.
    """
    return float(min(_sp.hairpin_dG(s, _SP_CFG), _sp.comp_dG(s, s, _SP_CFG)))

@lru_cache(maxsize=1 << 18)
def self_structure_score(s: str, temp_c: float = 37.0, na_molar: float = 0.379) -> float:
    """Most stable self-structure the oligo can form, kcal/mol (<= 0).

    Computes `min(monomer MFE, net homodimer MFE)` where `net = dimer_total - 2 * mono`.
    MORE NEGATIVE = MORE STRUCTURE. Falls back to `scaffold_pipeline` hairpin/comp_dG
    approximations if ViennaRNA is unavailable.
    """
    if not _HAVE_VIENNA:
        return _approximate_self_structure(s)

    md = RNA.md()
    md.temperature = temp_c
    md.salt = na_molar

    mono = RNA.fold_compound(s, md).mfe()[1]
    dimer_total = RNA.fold_compound(f"{s}&{s}", md).mfe_dimer()[1]
    dimer_net = dimer_total - 2.0 * mono   # extra stability from pairing, vs two folded monomers
    return float(min(mono, dimer_net))

# --- factor definitions ---------------------------------------------------
# Each entry: name -> (kind, extractor)
#   kind "num" -> one numeric column
#   kind "cat" -> one column per observed level (one-hot)

KMER1 = list(BASES)
KMER2 = ["".join(p) for p in product(BASES, repeat=2)]
KMER3 = ["".join(p) for p in product(BASES, repeat=3)]

def _kmer_counts(s: str, k: int, vocab: list[str]) -> list[int]:
    c = {w: 0 for w in vocab}
    for i in range(len(s) - k + 1):
        w = s[i:i + k]
        if w in c:
            c[w] += 1
    return [c[w] for w in vocab]

def kmer1_counts(s: str) -> list[int]:
    return _kmer_counts(s, 1, KMER1)

def kmer2_counts(s: str) -> list[int]:
    return _kmer_counts(s, 2, KMER2)

def kmer3_counts(s: str) -> list[int]:
    return _kmer_counts(s, 3, KMER3)

# column labels for "numvec" factors: one factor, many numeric columns
# NUMVEC_COLS = {
#     "kmer1": KMER1,
#     "kmer2": KMER2,
#     "kmer3": KMER3,
# }
NUMVEC_COLS = {
    "tail_kmer2": KMER2,
}

FACTORS = OrderedDict([
    # the CpG 
    # ("cpg_pos",      ("cat", lambda s: cpg_positions(s)[0] if cpg_positions(s) else -1)), # removed for round 3
    ("base_minus2",  ("cat", lambda s: s[cpg_positions(s)[0] - 2] if cpg_positions(s) and cpg_positions(s)[0] >= 2 else "NA")),
    ("base_minus1",  ("cat", lambda s: s[cpg_positions(s)[0] - 1] if cpg_positions(s) and cpg_positions(s)[0] >= 1 else "NA")),
    ("base_plus2",   ("cat", lambda s: s[cpg_positions(s)[0] + 2] if cpg_positions(s) and cpg_positions(s)[0] + 2 < len(s) else "NA")),
    ("base_plus3",   ("cat", lambda s: s[cpg_positions(s)[0] + 3] if cpg_positions(s) and cpg_positions(s)[0] + 3 < len(s) else "NA")),
    ("base_plus4",   ("cat", lambda s: s[cpg_positions(s)[0] + 4] if cpg_positions(s) and cpg_positions(s)[0] + 4 < len(s) else "NA")),
    ("base_plus5",   ("cat", lambda s: s[cpg_positions(s)[0] + 5] if cpg_positions(s) and cpg_positions(s)[0] + 5 < len(s) else "NA")),

    # 5' end composition (the "xCx" question)
    ("end5_base1",      ("cat", lambda s: s[0])),
    ("end5_base2",      ("cat", lambda s: s[1])),
    ("end5_base3",      ("cat", lambda s: s[2])),

    # whole-sequence composition
    ("gc_total",     ("num", lambda s: sum(c in "GC" for c in s) / len(s))),
    ("max_run_A",   ("num", lambda s: max_run(s, "A"))),
    ("max_run_G",    ("num", lambda s: max_run(s, "G"))),
    ("max_run_C",   ("num", lambda s: max_run(s, "C"))),
    ("max_run_T",   ("num", lambda s: max_run(s, "T"))),
    # ("kmer1",        ("numvec", kmer1_counts)),
    # ("kmer2",        ("numvec", kmer2_counts)),
    # ("kmer3",        ("numvec", kmer3_counts)),
    # ("tail_kmer2",   ("numvec", tail_kmer2_counts)),

    # secondary structure
    # ("self_struct",  ("num", self_structure_score)),
])


def raw_factor_values(seqs):
    """{factor: [value per sequence]} before any encoding."""
    return {name: [fn(s) for s in seqs] for name, (_, fn) in FACTORS.items()}


def build_matrix(seqs, schema=None):
    """Return (X, colnames, factor_of_col).

    `schema` is a previously returned colnames list. Pass it whenever you
    featurize candidates, so they land in the SAME columns the model was
    trained on. Without it the one-hot levels are re-derived from whatever
    sequences you happen to be encoding, the candidate matrix silently gains
    or loses columns, and the model either errors or -- worse, if the counts
    happen to match -- reads the wrong column as the wrong feature.

    A level in the candidates that the training data never contained is
    dropped, which is correct: the model has no coefficient for it. Those
    sequences are still reachable through the DOE slice, which works on raw
    factor values rather than the matrix.
    """
    raw = raw_factor_values(seqs)
    colnames, factor_of_col, columns = [], [], []

    for name, (kind, _) in FACTORS.items():
        vals = raw[name]
        if kind == "num":
            colnames.append(name)
            factor_of_col.append(name)
            columns.append([float(v) for v in vals])
        elif kind == "numvec":
            for idx, label in enumerate(NUMVEC_COLS[name]):
                colnames.append(f"{name}={label}")
                factor_of_col.append(name)
                columns.append([float(v[idx]) for v in vals])
        else:
            if schema is None:
                levels = sorted({v for v in vals})
            else:
                pref = f"{name}="
                levels = [c[len(pref):] for c in schema if c.startswith(pref)]
            for lv in levels:
                colnames.append(f"{name}={lv}")
                factor_of_col.append(name)
                columns.append([1.0 if str(v) == str(lv) else 0.0 for v in vals])

    X = [[columns[j][i] for j in range(len(columns))] for i in range(len(seqs))]
    return X, colnames, factor_of_col
