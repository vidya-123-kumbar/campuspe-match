#!/usr/bin/env bash
# Reproduce everything (about 4-5 minutes on a laptop CPU)
set -e
python -m src.data_gen          # data/pairs.csv, data/shifted_test.csv (seeded)
python -m src.train             # models/model.joblib, results/metrics.json, experiments.csv, figures
python -m src.eda               # results/findings.md + eda_*.png
python -m src.error_analysis    # results/error_analysis.md
python -m src.sanity_checks     # results/sanity_checks.md
python -m pytest -q tests       # unit tests
