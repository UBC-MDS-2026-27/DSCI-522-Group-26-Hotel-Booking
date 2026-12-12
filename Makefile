# Let Python import from the repo root (so `from src... import` works)
export PYTHONPATH := $(CURDIR)

REPORT_DEPS := analysis/main_analysis.qmd analysis/references.bib config.yml \
	data/raw/hotel_bookings.csv \
	data/processed/hotel_bookings_train.csv data/processed/hotel_bookings_test.csv \
	$(addprefix results/tables/, \
		basic_validation_results.csv split_validation_results.csv \
		cancellation_balance.csv cancellation_by_lead_time.csv \
		cancellation_by_deposit_type.csv cancellation_by_hotel_month.csv \
		cv_results.csv model_info.csv threshold_results.csv test_results.csv \
		confusion_matrices.csv) \
	$(addprefix results/figures/, \
		cancellation_balance.png cancellation_by_lead_time.png \
		cancellation_by_deposit_type.png cancellation_by_hotel_month.png \
		cv_performance.png threshold_tradeoff.png)

# Run the complete analysis, publish the HTML report and render the PDF.
.PHONY: all
all: publish

# Run the test suite without regenerating analysis artifacts.
.PHONY: test
test:
	uv run --with pytest python -m pytest

# Recreate the project from source files and published-report dependencies.
.PHONY: clean
clean:
	rm -rf data/raw data/processed results
	rm -rf analysis/main_analysis_files analysis/main_analysis.html analysis/main_analysis.pdf

# Copy the Quarto HTML report to GitHub Pages only when it has changed.
.PHONY: publish
publish: docs/index.html

docs/index.html: analysis/main_analysis.html
	mkdir -p docs
	cp analysis/main_analysis.html docs/index.html
	touch docs/.nojekyll

# Download the raw data from Kaggle.
data/raw/hotel_bookings.csv: scripts/download_data.py config.yml
	uv run python scripts/download_data.py --config config.yml

# Check the raw data before cleaning or splitting it.
results/tables/basic_validation_results.csv: data/raw/hotel_bookings.csv scripts/validate_data.py src/check_missingness.py config.yml
	uv run python scripts/validate_data.py --config config.yml

# Create reproducible, stratified training and test partitions.
data/processed/hotel_bookings_train.csv data/processed/hotel_bookings_test.csv: data/raw/hotel_bookings.csv scripts/clean_split_data.py config.yml
	uv run python scripts/clean_split_data.py --config config.yml

# Summarize the training set and save exploratory tables and figures.
results/tables/cancellation_balance.csv \
results/tables/cancellation_by_lead_time.csv \
results/tables/cancellation_by_deposit_type.csv \
results/tables/cancellation_by_hotel_month.csv \
results/figures/cancellation_balance.png \
results/figures/cancellation_by_lead_time.png \
results/figures/cancellation_by_deposit_type.png \
results/figures/cancellation_by_hotel_month.png: data/processed/hotel_bookings_train.csv scripts/exploratory_analysis.py config.yml
	uv run python scripts/exploratory_analysis.py --config config.yml

# Validate only the training partition for target and feature anomalies.
results/tables/split_validation_results.csv: data/processed/hotel_bookings_train.csv scripts/validate_split_data.py src/pairwise_associations.py src/association_strength.py config.yml
	uv run python scripts/validate_split_data.py --config config.yml

# Compare models, select the threshold, and fit the final model.
results/models/hotel_cancellation_model.pkl \
results/tables/cv_results.csv \
results/tables/model_info.csv \
results/tables/threshold_results.csv \
results/figures/cv_performance.png \
results/figures/threshold_tradeoff.png: data/processed/hotel_bookings_train.csv results/tables/split_validation_results.csv scripts/fit_model.py config.yml
	uv run python scripts/fit_model.py --config config.yml

# Evaluate the fitted model once on the held-out test set.
results/tables/test_results.csv results/tables/confusion_matrices.csv &: data/processed/hotel_bookings_test.csv results/models/hotel_cancellation_model.pkl scripts/evaluate_model.py src/evaluate.py config.yml
	uv run python scripts/evaluate_model.py --config config.yml

# Render the report after every source, result, figure, or table it uses changes.
analysis/main_analysis.html: $(REPORT_DEPS)
	uv run quarto render analysis/main_analysis.qmd --to html
