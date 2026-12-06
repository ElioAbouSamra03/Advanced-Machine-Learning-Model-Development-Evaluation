# Dataset Documentation

| Item | Details |
|---|---|
| **Name** | Bank Marketing — `bank-additional-full.csv` |
| **Source** | UCI Machine Learning Repository |
| **Direct URL** | https://archive.ics.uci.edu/dataset/222/bank+marketing |
| **Citation** | S. Moro, P. Cortez and P. Rita (2014). *A Data-Driven Approach to Predict the Success of Bank Telemarketing.* Decision Support Systems, 62, 22–31. |
| **Licence** | CC BY 4.0 |
| **Records** | 41,188 (41,176 after removing 12 exact duplicates) |
| **Features** | 20 input features + 1 binary target |
| **Period** | May 2008 – November 2010, one Portuguese bank |
| **Task** | Binary classification — will the client subscribe to a term deposit? |
| **Positive rate** | 11.3 % (4,640 "yes") |

## Why this dataset was selected
* Well above the requirement (≥ 10,000 records, ≥ 8 features) and **not** one of the excluded toy datasets.
* A real business problem with a clear use (prioritising whom to call).
* Mix of numeric, categorical, time and macro-economic features → room for meaningful feature engineering.
* Real data-quality issues to handle: hidden missing values (`"unknown"`), a sentinel value (`pdays = 999`), duplicates, heavy-tailed counts, a target-leakage column (`duration`) and class imbalance.

## Features

| Column | Type | Description |
|---|---|---|
| age | numeric | client age |
| job | categorical | type of job (12 levels incl. `unknown`) |
| marital | categorical | marital status |
| education | categorical | education level |
| default | categorical | has credit in default? |
| housing | categorical | has housing loan? |
| loan | categorical | has personal loan? |
| contact | categorical | contact type: cellular / telephone |
| month | categorical | last contact month |
| day_of_week | categorical | last contact weekday |
| duration | numeric | last call duration in seconds — **dropped (leakage)** |
| campaign | numeric | number of contacts in this campaign |
| pdays | numeric | days since last contact in a previous campaign (999 = never) |
| previous | numeric | number of contacts before this campaign |
| poutcome | categorical | outcome of the previous campaign |
| emp.var.rate | numeric | employment variation rate (quarterly) |
| cons.price.idx | numeric | consumer price index (monthly) |
| cons.conf.idx | numeric | consumer confidence index (monthly) |
| euribor3m | numeric | Euribor 3-month rate (daily) |
| nr.employed | numeric | number employed (quarterly) |
| **y** | target | subscribed to a term deposit (yes/no) |

The code renames dotted columns to underscores (`emp.var.rate` → `emp_var_rate`) and encodes `y` as 1/0.

## Data quality summary
| Issue | Extent | Handling |
|---|---|---|
| `pdays = 999` sentinel | 96.3 % | → NaN + median impute, plus `prev_contacted` flag |
| `default = unknown` | 20.9 % | kept as a category (informative: 5 % vs 13 % subscription) |
| `education = unknown` | 4.2 % | kept as a category |
| `housing` / `loan = unknown` | 2.4 % | kept as a category |
| `job` / `marital = unknown` | 0.8 % / 0.2 % | kept as a category |
| Exact duplicates | 12 rows | removed |
| `duration` leakage | — | column dropped |
| Heavy tails (`campaign`, `previous`) | ~1 % | capped at train 99th percentile |

## File in this project
`data/raw/bank-additional-full.csv` contains the same 41,188 records. The loader (`src/data_loader.py`) accepts **both** the official UCI file (semicolon-separated, dotted names, `yes`/`no` target) and comma-separated copies with underscore names and a 0/1 target. To use the official download, unzip `bank-additional.zip` from the URL above and place `bank-additional-full.csv` in `data/raw/`, replacing the existing file.
