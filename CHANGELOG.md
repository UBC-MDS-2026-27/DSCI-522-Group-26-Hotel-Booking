# Changelog

## Fixes from earlier feedback (Milestone 4)

### Peer review: @merfraser — addressed by Anushka Seth

[Original review](https://github.com/UBC-MDS-2026-27/data-analysis-review-2026/issues/28#issuecomment-7537998703).

- **Dataset citation:** Added an accessible Kaggle link and a citation to the
  original Antonio, Almeida, and Nunes publication in the README Project
  overview. Evidence: [README Project overview](README.md#project-overview),
  and the article citation now uses its DOI in
  [references.bib](analysis/references.bib).
- **Results layout:** Moved the raw-data and training-split validation tables
  out of the Methods section and into the Results section, inline with their
  interpretation and cross-referenced from the surrounding prose. Evidence:
  [Data validation results](analysis/main_analysis.qmd#data-validation).

### Peer review: @Kshitij-Agarwal-AI — addressed by Nathan Li

[Original review](https://github.com/UBC-MDS-2026-27/data-analysis-review-2026/issues/28#issuecomment-7537142866).

- **Author affiliations:** The report listed authors without their institutional
  affiliations. Added structured Quarto author metadata linking all four authors
  to the University of British Columbia, Master of Data Science.
  Evidence: [report source](analysis/main_analysis.qmd).
- **Confusion matrices at 0.35 and 0.50:** Percentages alone did not show how many
  bookings would be flagged or missed. The evaluation script now exports TN,
  FP, FN and TP counts for both prespecified thresholds from the saved model.
  The report reads those counts and compares the operational workload without
  retraining the model or selecting a threshold using test labels. Added the
  output to the Makefile dependencies and checked counts with known predictions.
  Evidence: [evaluation script](scripts/evaluate_model.py),
  [tests](tests/test_evaluate_model.py), [Makefile](Makefile), and
  [report source](analysis/main_analysis.qmd#booking-counts-at-two-decision-thresholds).
- **Support and documentation consistency:** Added instructions for seeking help
  through GitHub Issues. Added the split-validation script and output to the
  README directory tree, corrected the pipeline count from six to seven, and
  aligned the tree with the current evaluation files.
  Evidence: [support instructions](CONTRIBUTING.md#seeking-support) and
  [repository contents](README.md#repository-contents).


## Peer review: @vcRichard — addressed by Trung Nghia Vo

[Original review](https://github.com/UBC-MDS-2026-27/data-analysis-review-2026/issues/28#issuecomment-7530600070).

- **Duplicate leakage across splits:** Removed exact duplicate source rows
  before creating the stratified train/test split, and updated the validation
  output to clarify that they are excluded from modeling. Updated the
  post-deduplication target-rate validation range to 25–30%. Evidence:
  [split script](scripts/clean_split_data.py),
  [validation script](scripts/validate_data.py),
  [split-validation script](scripts/validate_split_data.py),
  [configuration](config.yml), and
  [duplicate-removal test](tests/test_clean_split_data.py).
- **High-cardinality categorical features:** Grouped categorical levels
  occurring in less than 1% of a training fold with
  `OneHotEncoder.min_frequency`, configurable through `config.yml`. Evidence:
  [model-fitting script](scripts/fit_model.py) and [configuration](config.yml).
- **Hard-coded metric drift:** Replaced manually typed README metrics with
  links to the generated result tables. The report now reads and formats model
  scores from those CSVs inline. Evidence: [README](README.md) and
  [report source](analysis/main_analysis.qmd).
