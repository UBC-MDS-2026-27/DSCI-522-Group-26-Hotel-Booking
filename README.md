# Hotel Booking Cancellation Prediction

This project analyzes hotel booking data and develops a baseline model to predict whether a reservation will be cancelled. The goal is to understand cancellation patterns and assess how well booking information can identify bookings at higher risk of cancellation.

## Authors

- Trung Nghia Vo
- Misha Shen
- Nathan Li
- Anushka Seth

## Dataset Source
The dataset used in this report are found at https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## Live report URL

You can read a copy of the report at https://ubc-mds-2026-27.github.io/DSCI-522-Group-26-Hotel-Booking/

## Summary

This project asks whether hotel-booking information available at reservation time can predict whether a booking will be cancelled. We compare a majority-class baseline with logistic regression and evaluate both on a held-out test set. Logistic regression performs much better at ranking and identifying cancellations, and a lower decision threshold catches more cancellations while producing more false alarms. These findings could help hotels direct cancellation-risk follow-up more effectively, but the best threshold depends on hotel-specific costs and must be validated on future and external bookings.

## Project overview

The workflow uses the [Hotel Booking Demand dataset](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), originally published by Antonio, Almeida, and Nunes (2019) in *[Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126)*, Data in Brief, 22, 41–49. The dataset contains 119,390 bookings from City Hotels and Resort Hotels. The target variable is `is_canceled`:

- `1`: the booking was cancelled
- `0`: the booking was not cancelled

In the original source, 44,224 bookings were cancelled (37.0%) and 75,166 were not (63.0%). Because the target classes are not evenly balanced, the project emphasizes average precision, recall, and F1 where accuracy alone seems insufficient.

## Analysis

The analysis is split into command-line scripts under `scripts/` that download and validate the data, prepare the predictors, explore the training data, fit models, and evaluate the selected model on a held-out test set. The Quarto report at [`analysis/main_analysis.qmd`](analysis/main_analysis.qmd) displays the saved validation results, figures, tables, and model metrics.

The exploratory visualizations use the training partition only and show:

- The training-set cancellation balance.
- Cancellation rates across booking lead-time groups.
- Cancellation rates by deposit type.
- Cancellation rates by hotel type and arrival month.

The report also visualizes cross-validation model scores and the precision-recall trade-off across candidate decision thresholds.

### Data preparation and modeling

The analysis removes `reservation_status` and `reservation_status_date`, which reveal the booking outcome, and `assigned_room_type`, `booking_changes`, and `days_in_waiting_list`, which are not available at booking time. Exact duplicate source rows are removed before the split. The remaining predictors are prepared using median imputation and standardization for numeric features, and missing-value handling and one-hot encoding for categorical features. Categorical levels represented in less than 1% of the training fold are grouped as infrequent. Missing `agent` and `company` IDs are represented as `-1` and treated as categorical values.

The data is split into training and test partitions using an 80/20 stratified split with random seed 42. The post-deduplication cancellation-rate validation range is 25–30%, configured in `config.yml`; the raw-source rate is higher because duplicate rows are unevenly distributed across classes. A majority-class dummy classifier is compared with logistic regression using five-fold cross-validation on the training data. Average precision is used for model selection. The decision threshold is selected by maximizing F1 on out-of-fold training predictions; the test set is held out for final evaluation.

`clean_split_data.py` saves separate training and test CSVs. During cross-validation and model fitting, preprocessing is learned inside the scikit-learn pipeline; the exported split files are not preprocessed in advance.

### Reported results

The evaluation reports cross-validation and held-out test metrics, plus the selected decision threshold. See the current [test results CSV](results/tables/test_results.csv) and [model information CSV](results/tables/model_info.csv) for scores from the latest pipeline run. Lowering the threshold generally catches more cancellations but also produces more false alarms.

## Repository contents

```text
.
├── .github/
│   └── workflows/
│       └── publish-dockerhub.yml
├── docs/
│   ├── index.html             # Published report for GitHub Pages
│   └── .nojekyll              # Serve the report without Jekyll
├── analysis/
│   ├── main_analysis.qmd       # Analysis source
│   └── main_analysis.html      # Rendered report
├── config.yml                  # Data, split, and model settings
├── data/                       # Generated by the scripts; not committed
│   ├── raw/
│   │   └── hotel_bookings.csv  # Downloaded source data
│   └── processed/
│       ├── hotel_bookings_train.csv
│       └── hotel_bookings_test.csv
├── results/
│   ├── figures/
│   │   ├── cancellation_balance.png
│   │   ├── cancellation_by_deposit_type.png
│   │   ├── cancellation_by_hotel_month.png
│   │   ├── cancellation_by_lead_time.png
│   │   ├── cv_performance.png
│   │   └── threshold_tradeoff.png
│   ├── models/
│   │   └── hotel_cancellation_model.pkl
│   └── tables/
│       ├── basic_validation_results.csv
│       ├── cancellation_balance.csv
│       ├── cancellation_by_deposit_type.csv
│       ├── cancellation_by_hotel_month.csv
│       ├── cancellation_by_lead_time.csv
│       ├── cv_results.csv
│       ├── confusion_matrices.csv # Booking counts at thresholds 0.35 and 0.50; generated, not committed
│       ├── model_info.csv
│       ├── split_validation_results.csv
│       ├── test_results.csv
│       └── threshold_results.csv
├── scripts/
│   ├── download_data.py
│   ├── validate_data.py
│   ├── clean_split_data.py
│   ├── validate_split_data.py
│   ├── exploratory_analysis.py
│   ├── fit_model.py
│   └── evaluate_model.py
├── src/                        # Helper functions used by the scripts
│   ├── __init__.py
│   ├── association_strength.py
│   ├── check_missingness.py
│   ├── evaluate.py
│   └── pairwise_associations.py
├── tests/
│   ├── test_association_strength.py
│   ├── test_check_missingness.py
│   ├── test_clean_split_data.py
│   ├── test_evaluate.py
│   ├── test_evaluate_model.py
│   └── test_pairwise_associations.py
├── CHANGELOG.md
├── Makefile
├── Dockerfile
├── docker-compose.yml
├── .python-version
├── .gitignore
├── pyproject.toml              # Python dependencies and project settings
├── uv.lock                     # Locked Python dependency versions
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── LICENSE.md
├── team-contract.pdf
└── README.md
```

The `data/` directory is created when the scripts run and is not included in
the repository. The scripts write analysis artifacts to `results/`. The
`docs/` directory contains the copy of the report published through GitHub Pages.

## How to run the analysis

Install [Git](https://git-scm.com/downloads) and
[Docker Desktop](https://www.docker.com/products/docker-desktop/).
Start Docker Desktop and wait until the Docker engine is running.
Python, uv, Quarto, and the analysis packages are provided inside
the container; they do not need to be installed separately on
your computer.

Run the following commands in Git Bash on Windows or Terminal
on macOS.

### Clone the repository

```bash
git clone https://github.com/UBC-MDS-2026-27/DSCI-522-Group-26-Hotel-Booking.git
cd DSCI-522-Group-26-Hotel-Booking
```

Run all remaining commands from this repository directory.

### Run the Makefile workflow

After preparing the Docker environment, run the entire pipeline and publish
the rendered report with one command:

```bash
docker compose run --rm analysis-env make all
```

The pipeline reruns only targets whose input files or scripts are newer than
their outputs. Start again from a clean analysis state with:

```bash
docker compose run --rm analysis-env make clean
```

This removes downloaded data, generated results, and rendered report files
but preserves `docs/`, which GitHub Pages uses.

Run the automated tests with:

```bash
docker compose run --rm analysis-env make test
```

### Prepare the mounted configuration files

The container mounts your SSH public key and Git configuration.
Check whether these files already exist:

```bash
ls -l ~/.ssh/id_ed25519.pub ~/.gitconfig
```

If you do not already have an SSH key at that location, generate
one:

```bash
ssh-keygen -t ed25519
```

Accept the default file location. Follow the prompts to choose a
passphrase or leave it empty. Do not overwrite an existing key.

Check your Git identity:

```bash
git config --global user.name
git config --global user.email
```

If either value is missing, set it using your own name and email:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### Download the project environment

```bash
docker compose pull
```

Docker Compose downloads the image specified in
[`docker-compose.yml`](docker-compose.yml), pinned to a commit-SHA
tag. Use the configured tag rather than replacing it with `latest`.

### Run the analysis scripts

This workflow follows the [Milestone 3 requirements](https://ubc-mds.github.io/DSCI_522_dsci-workflows_students/assignments/milestone3.html): run the scripts in order, then render the report. Choose either method below.

#### Option 1: Run the pipeline in one temporary container

From the repository root, run:

```bash
docker compose run --rm analysis-env bash -lc '
uv run python scripts/download_data.py --config config.yml &&
uv run python scripts/validate_data.py --config config.yml &&
uv run python scripts/clean_split_data.py --config config.yml &&
uv run python scripts/exploratory_analysis.py --config config.yml &&
uv run python scripts/validate_split_data.py &&
uv run python scripts/fit_model.py --config config.yml &&
uv run python scripts/evaluate_model.py --config config.yml
'
```

The `&&` operators stop the pipeline if a script fails. This starts one
temporary container for all seven scripts instead of a separate container per
script. The project folder is mounted into it, so downloaded data and generated
results remain in your working tree. An internet connection is required to
download the Docker image and dataset.

#### Option 2: Run the scripts in a persistent container

From the repository root, start the container and open a shell in it:

```bash
docker compose up -d
docker compose exec analysis-env bash
```

In the container shell, run the scripts in order:

```bash
uv run python scripts/download_data.py --config config.yml
uv run python scripts/validate_data.py --config config.yml
uv run python scripts/clean_split_data.py --config config.yml
uv run python scripts/exploratory_analysis.py --config config.yml
uv run python scripts/validate_split_data.py
uv run python scripts/fit_model.py --config config.yml
uv run python scripts/evaluate_model.py --config config.yml
```

When finished, exit the shell and stop the container from the repository root:

```bash
exit
docker compose down
```

### Render the report

After running the scripts, render the report from the repository root with a
temporary container:

```bash
docker compose run --rm analysis-env uv run quarto render analysis/main_analysis.qmd --to html
```

If you chose Option 2, you can instead render from the open container shell:

```bash
uv run quarto render analysis/main_analysis.qmd --to html
```

Rendering reads the saved results; it does not rerun the analysis scripts.
Open `analysis/main_analysis.html` in a browser to read the report. Its figures
and styles are embedded in the HTML file.

For editing the project, connecting Positron to the container,
or updating dependencies, see
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Dependencies

The reproducible environment is defined by
[`Dockerfile`](Dockerfile),
[`docker-compose.yml`](docker-compose.yml),
[`pyproject.toml`](pyproject.toml),
[`uv.lock`](uv.lock), and
[`.python-version`](.python-version).

The Docker image supplies Python, uv, Quarto, and the required
Python packages. Exact direct Python dependency versions are
listed in `pyproject.toml`, and resolved dependency versions are
recorded in `uv.lock`.

## Limitations

- The analysis compares only a dummy classifier and logistic regression; other models may perform better.
- The F1-based threshold assumes precision and recall are equally important, rather than using hotel-specific business costs.
- Exact duplicate source rows are removed before splitting. The random split may still not represent performance on future bookings or at other hotels.
- The dataset covers two hotels and a limited time period. A random split may not represent performance on future bookings or at other hotels.

## Licenses

- The original project code is licensed under the [MIT License](LICENSE.md).
- The original report, figures, tables, and rendered report content are licensed under the [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License](LICENSE.md) (CC BY-NC-ND 4.0).
- Embedded report code remains under the MIT License.
- Third-party software and data retain their respective licenses.

## AI use statement

Claude Sonnet 5.5 (Anthropic) and ChatGPT (OpenAI) were used to proofread this report and to suggest code syntax for threshold selection and uv environment setup. All outputs were reviewed and verified by the authors, who take full responsibility for the final content. Example prompts used during development include:

- Proofread this section for grammar and clarity. Keep technical terms and meaning unchanged, and list your changes.

- Suggest scikit-learn syntax to select the F1-maximizing classification threshold on a validation set.

- Suggest how to safely change the >= dependency constraints in my pyproject.toml to exact == versions that match my current uv environment, and update the project version.
