"""One command per round (run from parent folder):
python -m round_pipeline.run_round --data round_pipeline/rounds/*.csv --n 96 --out round2/ --rules round_pipeline/rules.yaml

Reads every round measured so far, fits, writes the factor report, generates
candidates, picks the batch, and writes an order sheet plus a decision log.

Pause/resume usage: 
1. python -m round_pipeline.run_round --data rounds/*.csv --n 96 --out roundn/ --rules rules.yaml --pause   
2. review roundn/factor_report.txt and roundn/sweep_plan.json, then update rules.yaml if necessary
3. python -m round_pipeline.run_round --data rounds/*.csv --n 96 --out roundn/ --rules rules.yaml --resume

Note that it is possible to pause and add a factor to 
frozen_by_hand, always_sweep, or pinned_by_design, but not remove.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .design import (ROUND_PATTERNS, OrthogonalityGuard, enforce_fixed,
                     expand_pattern, generate, sweep_plan)
from .factors import (FIX, PINNED, RANDOMIZE, SWEEP, FactorRow, best_value,
                      build_report, format_report)
from .features import build_matrix, raw_factor_values
from .models import Ensemble, cross_validate, exploit_fraction
from .select import select_batch

from . import scaffold_pipeline as sp

PSCAF_ZHANG = (
    "CGTACGTCAGTACGGAGGATCCACGCGCCCTGTAGCGGCGCATTAAGCGCGGCGGGTGTGGTGGTTACGC"
    "GCAGCGTGACCGCTACACTTGCCAGCGCCCTAGCGCCCGCTCCTTTCGCTTTCTTCCCTTCCTTTCTCGC"
    "CACGTTCGCCGGCTTTCCCCGTCAAGCTCTAAATCGGGGGCTCCCTTTAGGGTTCCGATTTAGTGCTTTA"
    "CGGCACCTCGACCCCAAAAAACTTGATTTGGGTGATGGTTCACGTAGTGGGCCATCGCCCTGATAGACGG"
    "TTTTTCGCCCTTTGACGTTGGAGTCCACGTTCTTTAATAGTGGACTCTTGTTCCAAACTGGAACAACACT"
    "CAACCCTATCTCGGGCTATTCTTTTGATTTATAAGGGATTTTGCCGATTTCGGGGTACC"
)
DEFAULT_RULES = {
    # how many levels each factor could take given the CURRENT designer
    "expected_levels": {"base_minus2": 4, "base_minus1": 2, "base_plus2": 1,
                        "base_plus3": 4, "base_plus4": 4, "end5_base1": 4, "end5_base2": 2, "end5_base3": 2, "cpg_pos": 3},
    "frozen_by_hand": [],
    "always_sweep": [],
    "pinned_by_design": ["base_plus2"],
    "log_target": True,
    "batch_size": 96,
    # Set adaptive_exploit: true to let the exploit slice track held-out Spearman instead.
    "exploit_frac": 0.30,
    "explore_frac": 0.30,
    "adaptive_exploit": False,
    "n_boot": 60,
    # null means: calibrate against shuffled activity instead of a hand-set number
    "imp_threshold": None,
    "conf_threshold": 0.60,
    "cov_threshold": 0.60,
    "patterns": ROUND_PATTERNS,
    "n_per_core": 20,
    "min_dg": -8.5,
    # whether round n+1 must also be orthogonal to everything already ordered.
    # Orthogonality to earlier rounds applies only to the sequences that could
    # end up in the final 48 -- the active ones. 
    "orthogonal_to_past": True,
    "past_activity_min": 50.0,
    "kmer_k": 10,
    # off by default: the k-mer rule always rejects first, so this never fires
    "max_identity": None,
    # path to a FASTA/plain-text file holding pScaf.
    "pscaf_path": None,
    "balance_factors": ["cpg_pos"]
}


def load_pscaf(path):
    if not path or not os.path.exists(path):
        print(f"pScaf: {len(PSCAF_ZHANG)} nt (default PSCAF_ZHANG)")
        return [PSCAF_ZHANG]
    txt = open(path).read()
    seq = "".join(ch for ln in txt.splitlines() if not ln.startswith(">")
                  for ch in ln.strip().upper() if ch in "ACGT")
    print(f"pScaf: {len(seq)} nt")
    return [seq]


def load_rounds(patterns):
    frames = []
    for p in patterns:
        for path in sorted(glob.glob(p)):
            df = pd.read_csv(path).dropna(subset=["sequence", "activity"])
            df["source"] = str(Path(path).resolve())
            frames.append(df)
    if not frames:
        raise SystemExit(f"no data matched {patterns}")
    return pd.concat(frames, ignore_index=True)

def _retuple(v):
    return tuple(v) if isinstance(v, list) else v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default="round_out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", action="store_true",
                    help="write factor_report.txt and sweep_plan.json, then exit")
    ap.add_argument("--resume", action="store_true",
                    help="resume from checkpoint after reviewing rules.yaml")
    args = ap.parse_args()

    rules = dict(DEFAULT_RULES)
    if args.rules and os.path.exists(args.rules):
        rules.update(yaml.safe_load(open(args.rules)) or {})
    os.makedirs(args.out, exist_ok=False)

    df = load_rounds(args.data)
    seqs, y = df["sequence"].tolist(), df["activity"].to_numpy(float)
    print(f"{len(seqs)} measured sequences from {df['source'].nunique()} round(s)")

    X, colnames, factor_of_col = build_matrix(seqs)
    raw = raw_factor_values(seqs)

    ckpt_path = os.path.join(args.out, "checkpoint.json")
    plan_path = os.path.join(args.out, "sweep_plan.json")
    report_path = os.path.join(args.out, "factor_report.txt")

    if args.resume:
        ckpt = json.load(open(ckpt_path))
        cv = ckpt["cv"]
        sp_ = cv["ensemble"]["spearman"]
        rows = [FactorRow(**{**r, "best_value": _retuple(r["best_value"])}) for r in ckpt["rows"]]
        plan = json.load(open(plan_path))
        for r in rows:
            if r.factor in rules["pinned_by_design"]:
                r.decision, r.best_value, r.note = PINNED, None, "constant on purpose; settled, do not sweep"
            elif r.factor in rules["always_sweep"]:
                r.decision, r.best_value, r.note = SWEEP, None, "forced by rules file"
            elif r.factor in rules["frozen_by_hand"]:
                r.decision = FIX
                r.best_value = r.best_value or best_value(raw, y, r.factor)
                r.note = "frozen by rules file"
        plan = sweep_plan(rows, levels_per_factor=plan.get("levels_per_factor", 4))
    else:
        cv = cross_validate(X, y, log_target=rules["log_target"], seed=args.seed)
        sp_ = cv["ensemble"]["spearman"]
        print(f"held-out  R2={cv['ensemble']['r2']:.3f}  Spearman={sp_:.3f}")
        for k, v in cv["per_model"].items():
            print(f"    {k:<6} R2={v['r2']:>6.3f}  Spearman={v['spearman']:>6.3f}")

        rows = build_report(
            seqs, y, X, factor_of_col, raw,
            expected_levels=rules["expected_levels"], log_target=rules["log_target"],
            seed=args.seed, imp_threshold=rules["imp_threshold"],
            conf_threshold=rules["conf_threshold"], cov_threshold=rules["cov_threshold"],
            n_boot=rules["n_boot"], frozen_by_hand=rules["frozen_by_hand"],
            always_sweep=rules["always_sweep"],
            pinned_by_design=rules["pinned_by_design"],
            keep_all_levels=rules.get("keep_all_levels", ()))
        plan = sweep_plan(rows)

    print("\n" + format_report(rows))
    with open(report_path, "w") as f:
        f.write(format_report(rows) + "\n")
    with open(plan_path, "w") as f:
        json.dump(plan, f, indent=2, default=str)
    with open(ckpt_path, "w") as f:
        json.dump({"cv": cv, "rows": [r.as_dict() for r in rows]}, f, indent=2, default=str)

    if args.pause:
        print(f"\nPaused: review {report_path} and {plan_path}, "
              f"edit {args.rules or 'rules.yaml'} if needed, then re-run with --resume.")
        return
    
    reference = load_pscaf(rules["pscaf_path"])
    cands_ckpt = os.path.join(args.out, "candidates_ckpt.json")
    loaded_cands = None
    if args.resume and os.path.exists(cands_ckpt):
        with open(cands_ckpt) as f:
            saved = json.load(f)
        if saved.get("fix") == plan["fix"]:
            loaded_cands = saved["cands"]
            print(f"\nLoaded {len(loaded_cands)} candidates from {cands_ckpt}")

    if loaded_cands is not None:
        cands = loaded_cands
    else:
        sp_cfg = sp.Config()
        raw_cores = sorted({c for p in rules["patterns"] for c in expand_pattern(p)})
        cores = [
            m for m in raw_cores
            if sp.count_cg(m) == 1                                                # C1
            and sp.max_run(m, "ATC") <= sp_cfg.max_atc_run                        # C2
            and sp.max_run(m, "G") <= sp_cfg.max_g_run                            # C3
            and sp.longest_complementary_stretch(m, m) <= sp_cfg.max_comp_stretch # C4
        ]
        print(f"\n{len(cores)}/{len(raw_cores)} cores passed Pass A from {len(rules['patterns'])} patterns")
        cands = generate(cores, n_per_core=rules["n_per_core"], seed=args.seed, pscaf=reference[0])
        print(f"{len(cands)} candidates generated")
        if plan["fix"]:
            cands = enforce_fixed(cands, plan["fix"])
            print(f"{len(cands)} hold the fixed factors at their best value {plan['fix']}")
        with open(cands_ckpt, "w") as f:
            json.dump({"fix": plan["fix"], "cands": cands}, f)

    weights = {k: max(0.0, v["spearman"]) ** 2 for k, v in cv["per_model"].items()}
    ens = Ensemble(log_target=rules["log_target"], seed=args.seed, weights=weights).fit(X, y)
    ef = exploit_fraction(sp_) if rules["adaptive_exploit"] else rules["exploit_frac"]
    if rules["orthogonal_to_past"]:
        cut = rules["past_activity_min"]
        kp = rules.get("keeper_data") or args.data
        kdf = load_rounds(kp)
        keepers = sorted({s for s, a in zip(kdf["sequence"], kdf["activity"])
                          if a >= cut})
        print(f"orthogonal to {len(keepers)} past sequences "
              f"(activity >= {cut:.1f}, from {kp})")
    else:
        keepers = []
    xf = rules["explore_frac"]
    # seeded with what is already ordered, so round n+1 is orthogonal to round n,
    # and with pScaf, which no round can design around
                       
    guard = OrthogonalityGuard(kmer_k=rules["kmer_k"],
                            max_identity=rules["max_identity"],
                            existing=keepers,
                            reference=reference)
    # with nothing left to sweep, balance the DOE slice over the randomize
    # factors instead: once a dominant factor is fixed, the effects that were
    # buried under it become estimable, and that is the round-2 experiment.
    doe_guard = OrthogonalityGuard(kmer_k=rules.get("doe_kmer_k", rules["kmer_k"]),
                                   max_identity=rules["max_identity"],
                                   existing=keepers,
                                   reference=reference)
    balance = [f for f in rules.get("balance_factors", []) if f in plan["randomize"]]
    doe_factors = plan["sweep"] + list(plan.get("fix_multi", {})) + plan["randomize"]
    if not doe_factors:
        print("Warning: No factors to sweep; using randomize factors")
        doe_factors = plan["randomize"]
    batch = select_batch(cands, ens, doe_factors, batch_size=args.n,
                         exploit_frac=ef, explore_frac=xf, seed=args.seed,
                         guard=guard, doe_guard=doe_guard,
                         pscaf=None, schema=colnames, balance=balance,
                         min_dg=rules["min_dg"], bucket_weights=plan.get("fix_multi"), out_dir=args.out)
    if len(batch) < args.n:
        print(f"WARNING: only {len(batch)} of {args.n} slots filled -- the "
              f"orthogonality rule is binding. Generate more candidates, relax "
              f"kmer_k / max_identity, or accept a smaller batch.")

    out = pd.DataFrame(batch)
    out.to_csv(os.path.join(args.out, "order_sheet.csv"), index=False)

    log = {
        "n_training": len(seqs),
        "cv": {"ensemble": cv["ensemble"], "per_model": cv["per_model"]},
        "budget": {"exploit": round(ef, 3), "explore": round(xf, 3),
                   "doe": round(1 - ef - xf, 3)},
        "orthogonality": {"kmer_k": rules["kmer_k"],
                          "max_identity": rules["max_identity"],
                          "vs_past_rounds": rules["orthogonal_to_past"],
                          "vs_pscaf": bool(reference)},
        "min_dg": rules["min_dg"],
        "factors": [r.as_dict() for r in rows],
        "plan": plan,
        "doe_factors": doe_factors,
        "n_candidates": len(cands),
        "slice_counts": out["slice"].value_counts().to_dict(),
    }
    with open(os.path.join(args.out, "decision_log.json"), "w") as f:
        json.dump(log, f, indent=2, default=str)

    print(f"\nbudget  exploit {ef:.0%} / explore {xf:.0%} / doe {1-ef-xf:.0%}")
    print(f"wrote {args.out}/order_sheet.csv, factor_report.txt, decision_log.json")


if __name__ == "__main__":
    main()
