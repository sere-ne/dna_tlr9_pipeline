"""Turn thousands of candidates into the batch you actually order."""
from __future__ import annotations

import random
import numpy as np
from .features import build_matrix, raw_factor_values
from .design import OrthogonalityGuard
from . import scaffold_pipeline as sp

def _far_enough(seq: str, chosen_seqs: list[str], min_diffs: int = 8) -> bool:
    return all(sum(a != b for a, b in zip(seq, prev)) >= min_diffs for prev in chosen_seqs)


def _greedy_diverse(cand_idx, scores, n, seqs, guard):
    """Pick top-scoring candidates subject to `guard.ok` and >= 8 nt Hamming
    distance from already-selected sequences in this slice; mutates `guard`.
    """
    chosen = []
    for i in sorted(cand_idx, key=lambda idx: -scores[idx]):
        if len(chosen) >= n:
            break
        if not _far_enough(seqs[i], [seqs[j] for j in chosen]) or not guard.ok(seqs[i]):
            continue
        guard.accept(seqs[i])
        chosen.append(i)
    return chosen


def _greedy_exploit_scaffold(candidates, pred, guard, pscaf,
                             n_blocks=48, seed=0):
    """Rank by predicted activity, then greedily pick up to `n_blocks` with
    distinct cores that satisfy `guard.ok` and admit >= 1 valid Stage 3 scaffold
    ordering (checked via `sp.Config()` defaults, e.g., 9-mer disjointness and
    ddG >= 4.5, plus circular closing-seam validation once `n_blocks == 48`).
    """
    cfg = sp.Config(n_blocks=n_blocks, verbose=False)
    pscaf_th = sp.Thermo(cfg)
    pscaf_th.extend(pscaf)
    rng = random.Random(seed)

    chosen, used_cores, block_list = [], set(), {}
    for i in sorted(range(len(candidates)), key=lambda idx: -pred[idx]):
        if len(chosen) >= n_blocks:
            break
        seq, core = candidates[i]["sequence"], candidates[i]["core"]
        if core in used_cores or not guard.ok(seq):
            continue

        blk = sp.precompute_block(seq, core, cfg, pscaf_th)
        block_list[core] = [blk]
        # Verify an ordering exists for the blocks picked so far (full circular
        # closing-seam check triggers automatically once len == n_blocks).
        # sub_cfg = sp.Config(n_blocks=len(chosen) + 1, circular=(len(chosen) + 1 == 48), verbose=False)
        sub_cfg = sp.Config(n_blocks=len(chosen) + 1, circular=(len(chosen) + 1 == 48), verbose=False)
        ok, _ = sp.assemble_scaffolds(
            block_list, pscaf, sub_cfg, rng, n_wanted=1,
            illegal_pairs=set(), layer0_used=set(), all_scafs=[]
        )
        if not ok:
            del block_list[core]
            continue

        guard.accept(seq)
        used_cores.add(core)
        chosen.append(i)

    if len(chosen) < n_blocks:
        print(f"Only found {len(chosen)}/{n_blocks} stitchable exploit blocks")
    return chosen


def doe_slice(candidates, sweep_factors, n, seed=0, guard=None, taken=()):
    """Round-robin sample across `(factor, value)` buckets for balanced coverage.

    Enforces orthogonality to pScaf and self and past round successes, not each other.
    """
    if not sweep_factors or n <= 0:
        return []
    rng = np.random.default_rng(seed)
    seqs = [c["sequence"] for c in candidates]
    raw = raw_factor_values(seqs)

    buckets = {}
    for f in sweep_factors:
        vals = raw.get(f)
        if vals is None or (vals and isinstance(vals[0], (list, tuple, np.ndarray))):
            continue
        for i, v in enumerate(vals):
            buckets.setdefault((f, v), []).append(i)
    if not buckets:
        return []

    keys = sorted(buckets, key=str)
    for key in keys:
        rng.shuffle(buckets[key])

    guard = guard or OrthogonalityGuard(kmer_k=10)
    chosen, used = [], set(taken)
    while len(chosen) < n:
        progressed = False
        for key in keys:
            if len(chosen) >= n:
                break
            while buckets[key]:
                i = buckets[key].pop()
                if i in used or not guard.ok(seqs[i]):
                    continue
                used.add(i)
                chosen.append(i)
                progressed = True
                break
        if not progressed:
            break
    return chosen


def select_batch(candidates, ensemble, sweep_factors, batch_size=96,
                 exploit_frac=0.15, explore_frac=0.35, seed=0,
                 guard=None, doe_guard=None, pscaf=None, schema=None):
    """Select exploit, DOE, and explore slices into a single batch."""
    seqs = [c["sequence"] for c in candidates]
    X, _, _ = build_matrix(seqs, schema=schema)
    X = np.asarray(X, float)
    pred = ensemble.predict(X)
    dis = ensemble.disagree(X)

    n_exploit = int(round(batch_size * exploit_frac))
    n_explore = int(round(batch_size * explore_frac))
    n_doe = max(0, batch_size - n_exploit - n_explore)

    taken, out = set(), []

    # 1. Exploit: greedily pick 48 stitchable blocks by activity + orthogonality
    if pscaf is not None:
        exploit_idx = _greedy_exploit_scaffold(
            candidates, pred, guard, pscaf,
            n_blocks=min(48, n_exploit), seed=seed
        )
    else:
        exploit_idx = _greedy_diverse(range(len(seqs)), pred, n_exploit, seqs, guard)
    for idx in exploit_idx:
        taken.add(idx)
        out.append((idx, "exploit"))

    if len(out) < n_exploit:
        print(f"Warning: Fallback in [select_batch]. Only {len(out)}/{n_exploit} stitchable exploit blocks; filling remainder with _greedy_diverse")
        pool = [i for i in range(len(seqs)) if i not in taken]
        for idx in _greedy_diverse(pool, pred, n_exploit - len(out), seqs, guard):
            taken.add(idx)
            out.append((idx, "exploit"))

    # 2. DOE: orthogonal to pScaf and themselves, not each other
    got_doe = doe_slice(candidates, sweep_factors, n_doe, seed=seed,
                        guard=doe_guard or guard, taken=taken)
    for idx in got_doe:
        taken.add(idx)
        if guard is not None:
            guard.accept(seqs[idx])
        out.append((idx, "doe"))

    # 3. Explore: fills remaining budget (including any unused DOE slots)
    if len(got_doe) < n_doe:
        print(f"Warning: Fallback in [select_batch]. Only {len(got_doe)}/{n_doe} DOE slots filled; reallocating {n_doe - len(got_doe)} to explore")
    n_explore += n_doe - len(got_doe)
    pool = [i for i in range(len(seqs)) if i not in taken]
    for idx in _greedy_diverse(pool, dis, n_explore, seqs, guard):
        taken.add(idx)
        out.append((idx, "explore"))

    batch = []
    for idx, slice_name in out:
        rec = dict(candidates[idx])
        rec.update(slice=slice_name, predicted=float(pred[idx]),
                   disagreement=float(dis[idx]))
        batch.append(rec)
    return batch