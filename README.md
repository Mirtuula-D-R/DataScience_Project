# Data Cleaning & Visualization Project

An end-to-end data preprocessing and visualization pipeline in Python. It takes a deliberately messy e-commerce orders dataset, audits and cleans it, then turns it into charts, a dashboard, and a written report of key findings.

## Features

- **Data audit:** shape, duplicates, missing values, and summary statistics before and after cleaning
- **Duplicates:** detected and removed
- **Missing values:** median imputation (grouped by category where it makes sense) for numeric columns, `"Unknown"` for categorical columns
- **Outliers:** flagged with the 3×IQR rule per category and re-imputed
- **Invalid values:** domain rules (age 18–100, rating 1–5, quantity > 0) turn impossible entries into missing values
- **Inconsistent data:** whitespace, casing, typos, and three mixed date formats standardised
- **Feature engineering:** `revenue`, `month`, `age_group`
- **Visual outputs:** before/after comparison, multi-panel dashboard, correlation matrix
- **Auto-generated report** with cleaning log, findings, and recommendations

## Tech Stack

Python 3.9+ · pandas · NumPy · Matplotlib · Seaborn

## Cleaning Pipeline

| Step | Problem | Approach |
|------|---------|----------|
| 1 | Duplicate rows | `drop_duplicates()` |
| 2 | Inconsistent text | Strip, title-case, fix typos |
| 3 | Mixed date formats | Parse each format explicitly into `datetime` |
| 4 | Impossible values | Domain rules, set to missing |
| 5 | Outliers | 3×IQR per category, re-impute |
| 6 | Missing values | Group median / mode / `"Unknown"` |
| 7 | Types & features | Fix dtypes, add revenue, month, age group |

**Result:** 2,060 raw rows → 2,000 clean rows, with zero missing values or duplicates remaining.

## Key Findings (sample data)

- **Electronics** generates about 48% of total revenue.
- Revenue peaks in **November**, around 2.2× the median month, a clear holiday-season effect.
- **North** is the strongest region and **East** the weakest.
- Delivery time and customer rating are essentially uncorrelated (r ≈ 0.04).


## Design Decisions

- **Median over mean** for imputation, because it is robust to outliers.
- **Fix rather than delete** outliers and invalid values, so no rows (and no information) are lost.
- **Every cleaning step is logged**, which keeps the process transparent and reproducible.

## Possible Improvements

- Add automated tests for the cleaning rules
- Build an interactive dashboard with Streamlit or Plotly Dash
- Try model-based imputation (KNN or iterative imputer)
- Parameterise the cleaning rules through a config file
