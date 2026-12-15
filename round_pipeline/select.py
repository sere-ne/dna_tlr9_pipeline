"""Turn thousands of candidates into the batch you actually order."""
from __future__ import annotations

import os
import pandas as pd
import random
import numpy as np
from .features import build_matrix, raw_factor_values
from .design import OrthogonalityGuard
from . import scaffold_pipeline as sp
from functools import lru_cache
import RNA
from dataclasses import replace

RNA.params_load_DNA_Mathews2004()

@lru_cache(maxsize=16384)
def vienna_dG(seq: str, temp_c: float = 37.0, na_molar: float = 0.379) -> float:
    md = RNA.md()
    md.temperature = temp_c
    md.salt = na_molar
    mono = RNA.fold_compound(seq, md).mfe()[1]
    dimer_net = RNA.fold_compound(f"{seq}&{seq}", md).mfe_dimer()[1] - 2.0 * mono
    return float(min(mono, dimer_net))

def _far_enough(seq: str, chosen_seqs: list[str], min_diffs: int = 8) -> bool:
    return all(sum(a != b for a, b in zip(seq, prev)) >= min_diffs for prev in chosen_seqs)


def _greedy_diverse(cand_idx, scores, n, seqs, guard, min_dg: float = -8.5):
    """Pick top-scoring candidates subject to `guard.ok` and >= 8 nt Hamming
    distance from already-selected sequences in this slice; mutates `guard`.
    """
    chosen = []
    for i in sorted(cand_idx, key=lambda idx: -scores[idx]):
        if len(chosen) >= n:
            break
        if not _far_enough(seqs[i], [seqs[j] for j in chosen]) or not guard.ok(seqs[i]):
            continue
        if vienna_dG(seqs[i]) < min_dg:
            continue
        guard.accept(seqs[i])
        chosen.append(i)
    return chosen


def _greedy_exploit_scaffold(candidates, pred, guard, pscaf,
                             n_blocks=48, seed=0, max_per_core=10,
                             min_dg: float = -8.5,
                             pool_sizes=(55, 100, 144, 480, 1440, None), top_frac=0.10,
                             verbose=True):
    """Assemble a scaffold from the best-predicted blocks that will stitch. 
    First tries the top 55 candidates, then 100, 144, 480, 1440, then the whole top 10% pool."""
    cfg = sp.Config(n_blocks=n_blocks, circular=(n_blocks == 48), verbose=False)
    pscaf_th = sp.Thermo(cfg)
    pscaf_th.extend(pscaf)
    rng = random.Random(seed)

    order = sorted(range(len(candidates)), key=lambda i: -pred[i])
    floor = float(np.quantile(pred, 1.0 - top_frac))
    per_core, qualified = {}, []
    for i in order:
        seq, core = candidates[i]["sequence"], candidates[i]["core"]
        if per_core.get(core, 0) >= max_per_core:
            continue
        if guard is not None and not guard.ok(seq):
            continue
        if vienna_dG(seq) < min_dg:
            continue
        per_core[core] = per_core.get(core, 0) + 1
        qualified.append(i)
    have_cores = len({candidates[i]["core"] for i in qualified})
    if have_cores < n_blocks:
        print(f"Exploit: only {have_cores} cores have a usable block, "
              f"need {n_blocks}")
        return []

    pre = {}                       # precompute_block is the expensive bit
    illegal_pairs = set()          # pair-level failures stay valid across tiers

    for size in pool_sizes:
        if size is None:
            pool = [i for i in qualified if pred[i] >= floor]
            label = f"top {top_frac:.0%} (old pool)"
        else:
            pool = qualified[:size]
            label = f"top {size}"
        n_cores = len({candidates[i]["core"] for i in pool})
        if n_cores < n_blocks:
            if verbose:
                print(f"Exploit tier {label}: {n_cores} cores < {n_blocks}, "
                      f"widening")
            continue

        block_list = {}
        for i in pool:
            core = candidates[i]["core"]
            if i not in pre:
                pre[i] = sp.precompute_block(candidates[i]["sequence"], core,
                                             cfg, pscaf_th)
            block_list.setdefault(core, []).append(pre[i])
        if verbose:
            print(f"Exploit tier {label}: {len(pool)} blocks, {n_cores} cores, "
                  f"predicted mean {np.mean([pred[i] for i in pool]):.1f}",
                  flush=True)

        cfg_t = (cfg if size is None
                 else replace(cfg, stall_limit=max(5_000,
                                                   cfg.stall_limit // 10)))
        all_scafs = []
        ok, diag = sp.assemble_scaffolds(block_list, pscaf, cfg_t, rng,
                                         n_wanted=1,
                                         illegal_pairs=illegal_pairs,
                                         layer0_used=set(),
                                         all_scafs=all_scafs)
        if not ok or not all_scafs:
            print(f"Exploit tier {label} failed ({diag.get('reason')}, depth "
                  f"{diag.get('max_depth_reached')}/{n_blocks})")
            continue

        seq_to_idx = {candidates[i]["sequence"]: i for i in pool}
        chosen = [seq_to_idx[s] for s in all_scafs[0]["blocks"]]
        if guard is not None:
            for i in chosen:
                guard.accept(candidates[i]["sequence"])
        if verbose:
            p = [pred[i] for i in chosen]
            print(f"Exploit: {len(chosen)} blocks, predicted mean "
                  f"{np.mean(p):.1f} / min {min(p):.1f}")
        return chosen

    print("Exploit: every tier failed to assemble")
    return []


def doe_slice(candidates, sweep_factors, n, seed=0, guard=None, taken=(),
              min_dg: float = -8.5, bucket_weights=None, balance=(), max_levels: int = 6):
    """Round-robin sample across `(factor, value)` buckets for balanced coverage.

    Enforces orthogonality to pScaf and self and past round successes, not each other.
    
    `bucket_weights` is {factor: {level: weight}} from plan["fix_multi"]. Those
    factors have their levels appear in proportion to their q75 instead of equally. 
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
        if not 2 <= len(set(vals)) <= max_levels:
            continue
        for i, v in enumerate(vals):
            buckets.setdefault((f, v), []).append(i)
    if not buckets:
        return []

    bucket_weights = dict(bucket_weights or {})
    for f in balance:
        levels = {k[1] for k in buckets if k[0] == f}
        if len(levels) >= 2 and f not in bucket_weights:
            bucket_weights[f] = {str(v): 1.0 / len(levels) for v in levels}

    keys = sorted(buckets, key=str)
    for key in keys:
        rng.shuffle(buckets[key])

    # per-level caps for the weighted factors
    caps, wfac = {}, []
    for f, wts in (bucket_weights or {}).items():
        fkeys = [k for k in keys if k[0] == f]
        if len(fkeys) < 2:
            continue
        wfac.append(f)
        exact = {k: n * float(wts.get(str(k[1]), 0.0)) for k in fkeys}
        base = {k: int(exact[k]) for k in fkeys}
        for k in sorted(fkeys, key=lambda k: -(exact[k] - base[k]))[
                :max(0, n - sum(base.values()))]:
            base[k] += 1
        caps.update(base)

    guard = guard or OrthogonalityGuard(kmer_k=10)
    chosen, used, got = [], set(taken), {}
    while len(chosen) < n:
        progressed = False
        for key in keys:
            if len(chosen) >= n:
                break
            if key in caps and got.get(key, 0) >= caps[key]:
                continue
            while buckets[key]:
                i = buckets[key].pop()
                if i in used or not guard.ok(seqs[i]) or vienna_dG(seqs[i]) < min_dg:
                    continue
                # a sequence carries a level for EVERY factor, so one drawn
                # from another factor's bucket can still overfill a capped
                # level here. Gating only the level's own bucket is not
                # enough: it let C reach 25 against a cap of 21.
                if any(got.get((f, raw[f][i]), 0) >= caps[(f, raw[f][i])]
                       for f in wfac if (f, raw[f][i]) in caps):
                    continue
                used.add(i)
                chosen.append(i)
                progressed = True
                # count by the level the sequence actually carries, for every
                # weighted factor -- not just the bucket it was drawn from,
                # which would undercount whenever another factor supplied it
                for f in wfac:
                    k2 = (f, raw[f][i])
                    got[k2] = got.get(k2, 0) + 1
                break
        if not progressed:
            break
    return chosen


def select_batch(candidates, ensemble, sweep_factors, batch_size=96,
                 exploit_frac=0.15, explore_frac=0.35, seed=0,
                 guard=None, doe_guard=None, pscaf=None, schema=None, balance=(),
                 bucket_weights=None, min_dg: float = -8.5, out_dir=None):
    """Select exploit, DOE, and explore slices into a single batch."""
    seqs = [c["sequence"] for c in candidates]
    print(f"Featurizing {len(seqs)} candidates...", flush=True)
    X, _, _ = build_matrix(seqs, schema=schema)
    print("Predicting and selecting batch...", flush=True)
    X = np.asarray(X, float)
    pred = ensemble.predict(X)

    # plot distribution
    dis = ensemble.disagree(X)
    # if out_dir is not None:
    #     pd.DataFrame({
    #         "sequence": seqs,
    #         "core": [c["core"] for c in candidates],
    #         "predicted": pred,
    #         "disagreement": dis,
    #     }).to_csv(os.path.join(out_dir, "candidate_predictions.csv.gz"),
    #               index=False, float_format="%.4f")

    n_exploit = int(round(batch_size * exploit_frac))
    n_explore = int(round(batch_size * explore_frac))
    n_doe = max(0, batch_size - n_exploit - n_explore)

    taken, out = set(), []

    # 1. Exploit: greedily pick 48 stitchable blocks by activity + orthogonality
    if pscaf is not None:
        exploit_idx = _greedy_exploit_scaffold(
            candidates, pred, guard, pscaf,
            n_blocks=min(48, n_exploit), seed=seed, min_dg=min_dg
        )
    else:
        exploit_idx = _greedy_diverse(range(len(seqs)), pred, n_exploit, seqs, guard, min_dg=min_dg)
    for idx in exploit_idx:
        taken.add(idx)
        out.append((idx, "exploit"))
    if len(out) < n_exploit:
        print(f"Warning: Fallback in [select_batch]. Only {len(out)}/{n_exploit} stitchable exploit blocks; filling remainder with _greedy_diverse")
        pool = [i for i in range(len(seqs)) if i not in taken]
        for idx in _greedy_diverse(pool, pred, n_exploit - len(out), seqs, guard, min_dg=min_dg):
            taken.add(idx)
            out.append((idx, "exploit"))

    # 2. DOE: orthogonal to pScaf and themselves, not each other
    got_doe = doe_slice(candidates, sweep_factors, n_doe, seed=seed, balance=balance,
                        guard=doe_guard or guard, taken=taken, min_dg=min_dg, bucket_weights=bucket_weights)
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
    for idx in _greedy_diverse(pool, dis, n_explore, seqs, guard, min_dg=min_dg):
        taken.add(idx)
        out.append((idx, "explore"))

    batch = []
    for idx, slice_name in out:
        rec = dict(candidates[idx])
        rec.update(slice=slice_name, predicted=float(pred[idx]),
                   disagreement=float(dis[idx]), vienna_dG=vienna_dG(seqs[idx]))
        batch.append(rec)
    return batch