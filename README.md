# Severe hypoglycaemia and CGM analysis

This repository generates the statistical results and figures for the pooled
analysis of continuous glucose monitoring (CGM) metrics and severe
hypoglycaemia across seven type 1 diabetes trials: CITY, FLAIR, WISDM, IOBP2,
REPLACE-BG, DCLP3 and DCLP5.

The repository contains the analysis code. The deidentified analysis files are
distributed separately and are deliberately excluded from Git.

This code accompanies the manuscript:

**Associations with severe hypoglycaemia based on continuous glucose monitoring data metrics**

Ramu Vathenen<sup>1</sup>, Parizad Avari<sup>1</sup>, Monika Reddy<sup>1</sup>,
Nick Oliver<sup>1</sup>, Pantelis Georgiou<sup>2</sup>,
Lalantha Leelarathna<sup>1</sup>, Taiyu Zhu<sup>2,3</sup>

<sup>1</sup> Department of Metabolism, Digestion and Reproduction,
Imperial College London, Hammersmith Hospital, Du Cane Road, London W12 0NN,
United Kingdom<br>
<sup>2</sup> Department of Electrical and Electronic Engineering,
Imperial College London, South Kensington Campus, London SW7 2AZ,
United Kingdom<br>
<sup>3</sup> Department of Biostatistics and Health Informatics,
Institute of Psychiatry, Psychology and Neuroscience, King's College London,
16 De Crespigny Park, London SE5 8AB, United Kingdom

A link to the published paper will be added when available.

## Requirements

- Python 3.10 or 3.11

## Installation

```bash
conda env create -f environment.yml
conda activate shypo-repro
python -m pip install -e . --no-deps
```

## Add the analysis data

Create a `data` folder in the repository and place these two separately shared
files inside it:

```text
data/
├── analysis_data.csv.gz
└── equal_duration_tbr_blocks.csv.gz
```

`analysis_data.csv.gz` contains one row per participant, analysis window and
CGM segment. `equal_duration_tbr_blocks.csv.gz` contains the six-hour summaries
used in the equal-duration day/night sensitivity analysis. The source trial
exports and timestamp-level CGM traces are not included.

## Generate the results

From the repository root, with the Python environment activated, run:

```bash
python run_analysis.py
```

The analysis normally completes in under one minute and writes all generated
content to `results/`, including:

- logistic-regression estimates across whole-study, 28-day, 14-day and 7-day
  windows;
- model-comparison and sensitivity-analysis tables;
- day/night and equal-duration contrasts;
- pre-event TBR summaries;
- manuscript forest plots and the sample-flow figure; and
- `run_manifest.json`, which records the input checksums and package versions.

Custom input and output locations can also be supplied:

```bash
python run_analysis.py \
  --data /path/to/analysis_data.csv.gz \
  --equal-duration-data /path/to/equal_duration_tbr_blocks.csv.gz \
  --output /path/to/results
```

## Analysis overview

The outcome is whether a participant experienced at least one severe
hypoglycaemia event. Each CGM metric is analysed in a separate logistic
regression model. Adjusted models include age, sex, body mass index and baseline
HbA1c. Analyses are repeated across four CGM windows and for overall, daytime
and nocturnal CGM summaries.

The repository also generates the reported completeness, leave-one-study-out,
multiple-testing, standardized-effect, glucose-variability and day/night
sensitivity analyses. Full definitions are provided in
[`docs/analysis_specification.md`](docs/analysis_specification.md).

There is no development/test split, cross-validation or external evaluation
cohort. Reported AUC values are apparent fitted-sample summaries and should not
be interpreted as validated predictive performance.

## Repository structure

```text
run_analysis.py                 Main analysis entry point
src/shypo_repro/                Analysis, model and plotting functions
docs/analysis_specification.md  Detailed outcome and model definitions
environment.yml                 Reproducible Conda environment
data/                           Local input files, excluded from Git
results/                        Generated tables and figures, excluded from Git
```

## Licence

The software is released under the BSD 3-Clause License. The licence applies
to the code only; access to the analysis data remains subject to the applicable
data-sharing terms.
