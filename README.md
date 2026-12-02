# Supplementary Materials and Reproducibility Resources

## Overview

This repository provides the supplementary data, Python implementation, and analytical outputs supporting the methodological appraisal and sensitivity analyses in the review *Rethinking AI for bone tumor classification and segmentation: A review of performance, generalizability, and clinical translation*.

The methodological appraisal framework comprises six domains, each scored on a 0–2 scale, yielding a maximum total score of 12. Sensitivity analyses were conducted to examine the robustness of study classifications and the stability of the main conclusions under alternative scoring and classification strategies.

## Repository Structure

- `data/`: Study-level data extraction, original appraisal scores, and study classifications across sensitivity analysis scenarios.
- `code/`: Python scripts and package dependencies required to reproduce the sensitivity analyses.
- `results/`: Generated statistical summaries and sensitivity analysis outputs.

## Sensitivity Analysis

The analyses include:

1. Alternative classification cut-offs.
2. Alternative domain-weighting schemes.
3. Non-compensatory appraisal.
4. Leave-one-domain-out analyses.
5. Agreement statistics and rank correlations.
6. Percentile bootstrap confidence intervals.
7. Assessment of conclusion stability.
8. Domain-level descriptive statistics.

## Reproducibility

Python version and package dependencies are specified in `code/requirements.txt`.

To reproduce the analyses, install the required dependencies and execute the analysis script:

```bash
python code/sensitivity_analysis.py
```

The generated CSV files are saved in the designated output directory.

## Data and Code Availability

The repository provides the study-level data used in the methodological appraisal, the analysis scripts, and the corresponding outputs to facilitate verification and reproducibility.

Please refer to the accompanying manuscript and supplementary materials for detailed descriptions of the appraisal framework, scoring criteria, and analytical procedures.
