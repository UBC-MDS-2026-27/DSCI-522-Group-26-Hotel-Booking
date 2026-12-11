# Changelog

## Fixes from earlier feedback (Milestone 4)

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
