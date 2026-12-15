# dna_tlr9_pipeline

An active learning pipeline for designing 42 nt CpG oligonucleotides that are
TLR9-agonistic and mutually orthogonal, so that they can be used as DNA origami
staples or stitched end to end into a scaffold.

Each round fits a model ensemble on the activity measured so far, scores the design
factors, decides which factors to fix, sweep, or randomize, then generates candidates
under sequence and orthogonality constraints, and writes an order sheet for the
next batch.

## Layout

    round_pipeline/
      run_round.py          one command per round, writes the order sheet
      factors.py            factor importance, confidence, coverage, decisions
      features.py           sequence features
      models.py             ridge, lasso, random forest, gradient boosting
      design.py             candidate generation from 5' core patterns
      select.py             batch selection and orthogonality
      scaffold_pipeline.py  core enumeration, block building, scaffold assembly
      rules.yaml            per-round overrides
      rounds/               measured activity data
      tests/

## Requirements

Python 3.11 or later, with numpy, pandas, scikit-learn, scipy, PyYAML and
ViennaRNA.

    pip install numpy pandas scikit-learn scipy pyyaml ViennaRNA

## Running a round

From the parent folder of round_pipeline:

    python -m round_pipeline.run_round --data round_pipeline/rounds/*.csv --n 96 --out round3/ --rules round_pipeline/rules.yaml

Add --pause to stop after the factor report, review round3/factor_report.txt
and round3/sweep_plan.json, edit rules.yaml if needed, then rerun with --resume.

## Data

Our measured activity data is not published here. The example data file included, 
round_pipeline/rounds/example_round1.csv, is synthetic. It consists of 84 random 42 nt
sequences that satisfy the design constraints, with randomly generated activities. It
exists so that the pipeline runs end to end. The sequences carry no real motif signal, 
so a factor report produced from it will find nothing.

To run on your own data, supply a CSV with sequence and activity columns, where
activity is a percentage of a reference CpG oligo.