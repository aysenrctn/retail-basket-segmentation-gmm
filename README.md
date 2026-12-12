# Retail Basket and Customer Segmentation — Gaussian Mixture Model

**Course:** Data Mining (2026–2027 Fall) · **Problem type:** Clustering · **Algorithm:** Gaussian Mixture Model (GMM)

**Dataset:** *Retail Store Sales: Dirty for Data Cleaning* — Kaggle
<https://www.kaggle.com/datasets/ahmedmohamed2003/retail-store-sales-dirty-for-data-cleaning>
12,575 transactions × 11 features; 8 categories, 200 items, 25 customers, 2022-01-01 → 2025-01-18.

The project measures how data preprocessing changes clustering quality: the same GMM is trained once on minimally prepared raw data (Experiment I) and once on fully preprocessed data (Experiment II), and both are evaluated on the same test set.

> The code comments, generated reports and the main presentation are in Turkish. An English copy of the presentation can be generated with `python main.py --stage presentation_en`.

---

## 1. Installation and usage

```bash
pip install -r requirements.txt
python main.py                      # all modules (~5 min)
python main.py --quick              # skips the feature selection experiment (~1.5 min)
python main.py --stage experiments  # a single module
```

Stage names: `stats, viz, advviz, similarity, quality, clean, transform, reduction, experiments, report, presentation`

Each module writes:
- its charts to `outputs/figures/<module>/`,
- its tables to `outputs/tables/<module>/` (CSV + Markdown),
- an annotated findings report to `outputs/reports/<module>.md`.

**Overall summary of results:** `outputs/reports/00_SONUC_OZETI.md`

**Presentation (45 slides, Turkish):** `outputs/sunum/Perakende_Sepet_Segmentasyonu_GMM.pptx`, regenerated from the tables with `python main.py --stage presentation`.

**Presentation (45 slides, English):** `outputs/sunum/Retail_Basket_Segmentation_GMM_EN.pptx`, a one-to-one translation of the Turkish deck (text, tables and chart labels). Generated with `python main.py --stage presentation_en` (~5 min; not part of the full run). Translation dictionaries are in `src/i18n/`, English charts in `outputs/figures_en/`. The Turkish outputs are not modified.

## 2. Roadmap and mapping to the assignment

| # | Module (`src/`) | Assignment item | Contents |
|---|---|---|---|
| 1 | `statistics_analysis.py` | 5.1 | Feature types, mean / weighted / trimmed mean, median, mode, variance, std, MAD, quartiles, IQR, five-number summary, skewness, kurtosis, 4 normality tests, covariance and correlation matrices (Pearson/Spearman), chi-square, Cramér's V, MCAR test (Bonferroni), Kruskal-Wallis |
| 2 | `visualization.py` | 5.2 (basic) | Histogram, boxplot, quantile plot, Q-Q (normal + two-sample), scatter, scatter matrix, bar, heatmap, missing value matrix and patterns |
| 3 | `advanced_visualization.py` | 5.2 (advanced) | Pixel-oriented, circle segments, geometric projection (PCA), parallel coordinates, landscapes, Chernoff faces, stick figures, star glyphs, squarified tree-map, sunburst, dimensional stacking, worlds-within-worlds, tag cloud, social network. **All written by hand, no extra packages needed.** |
| 4 | `similarity.py` | 5.3 | Data / similarity / distance matrices; Euclidean, Manhattan, Minkowski, Supremum, Hamming, Jaccard, cosine, symmetric / asymmetric binary, simple matching, ordinal, Gower. Comparison of the measures (Spearman + k-NN overlap), effect of scaling on distance |
| 5 | `data_quality.py` | 3.1, Exp. I-5 | Problem inventory: missing, inconsistent, erroneous, duplicate, outliers (IQR, Z, Modified-Z, DBSCAN, K-Means, LOF), irrelevant and redundant features |
| 6 | `cleaning.py` | 5.4, 5.5 | Cleaning pipeline with an audit log, deterministic recovery, star schema with product catalogue + calendar (data integration), smoothing by bins and regression |
| 7 | `transformation.py` | 5.6, 5.7 | Min-Max, Z-Score, Decimal, MAD (formula + verification), log transform, encoding, feature generation, aggregation, equal-width / equal-frequency / histogram / k-means / decision tree / **ChiMerge** discretization, concept hierarchies |
| 8 | `reduction.py` | 5.8, 5.9 | SRSWOR, SRSWR, stratified and cluster sampling, data cube roll-up / drill-down, histogram, clustering-based reduction, regression, **log-linear model**, **Haar DWT (by hand)**, lossless compression, PCA |
| 9 | `experiments.py` | 6, 7.2, 9, 10 | Choice of K, covariance type, **Experiment I vs Experiment II**, cumulative ablation, comparisons of normalization / imputation / transformation / binning / feature selection / PCA / sampling, stability, customer segmentation |
| 10 | `report.py` | 8 | Data quality before/after table and overall summary |
| 11 | `presentation.py` | 11 | PPTX presentation covering the 17 required sections (numbers are read from the tables) |
| 11b | `presentation_en.py` | 11 | English copy of the same presentation (dictionaries: `src/i18n/`) |
| – | `preprocessing.py` | 6.3 | Every preprocessing step is an **sklearn transformer** → learned on training data only inside a `Pipeline` (no data leakage) |
| – | `modeling.py` | 6.3, 7.2 | Shared experiment protocol, GMM pipelines, evaluation metrics |

## 3. Experiment protocol

- **Same observations:** the 11,971 transactions with a known basket amount. The 604 records missing both amount and quantity are excluded from both experiments.
- **Same split:** 80% train / 20% test, `random_state=42`, stratified by category. Preprocessing and the GMM are `fit` on the training set only and applied to the test set with `predict`.
- **Same model parameters** (`config.GMM_PARAMS`): `n_components=4, covariance_type='full', n_init=5, reg_covar=0.01, init_params='kmeans', random_state=42`
- **Experiment I (minimal fixes):** `transaction_id` is dropped, text columns are converted to integer codes, the date to a day number, and missing values are filled with −1.
- **Experiment II:** deterministic price repair (price = total / quantity) → item from the catalogue → discount 'Unknown' → feature generation → feature selection (price, quantity, total) → Z-Score → GMM.
- **Comparable evaluation:** the two experiments use different feature spaces, so silhouette and similar metrics are also computed in a **common reference space** (z-scored unit price, quantity, amount). In addition, η² (explained share of amount variance), context NMI (do the segments capture an irrelevant feature?) and bootstrap ARI (stability) are reported.
- **Choices in the additional experiments** are made on a validation set held out from training; the test set is used for reporting only.

## 4. Main results (test data)

| Metric | Experiment I (before) | Experiment II (after) |
|---|---|---|
| Silhouette (reference space) ↑ | 0.083 | **0.403** |
| Davies-Bouldin (reference space) ↓ | 3.086 | **0.772** |
| Calinski-Harabasz (reference space) ↑ | 356 | **2360** |
| η² basket amount ↑ | 0.266 | **0.773** |
| Max. context NMI ↓ | 0.348 (missing price!) | **0.007** |
| Number of features | 10 | 3 |

Exact values are in `outputs/tables/09_experiments/exp1_vs_exp2.md`; run times vary by machine.

**Basket segments found:** Cheap item – low quantity · Cheap item – high quantity · Expensive item – low quantity · Expensive item – high quantity. The last one is ~25% of baskets and ~50% of revenue.

## 5. Files

The repository contains only the code and the original data:

| File | Contents |
|---|---|
| `data/raw/retail_store_sales.csv` | Original dataset |

The following files are created by running `python main.py`:

| File | Contents |
|---|---|
| `data/processed/retail_store_sales_clean.csv` | Cleaned, integrated dataset (11,971 × 24) |
| `data/processed/dim_product_catalog.csv`, `dim_calendar.csv` | Dimension tables from data integration |
| `data/processed/model_train_processed.csv`, `model_test_processed.csv` | Matrices fed to the Experiment II model + segment and segment probability |
| `data/processed/train_test_split_ids.csv` | Train/test split (reproducibility) |
| `outputs/` | All charts, tables, reports and presentations |

## 6. Note on the dataset

The dataset is synthetic. Price, quantity, customer, payment method, location and date are independent and uniformly distributed. As a result, the only real structure that defines the basket segments is the relationship `total = price × quantity`. There is no statistically strong separation at the customer level. This is stated and discussed explicitly in the reports. No artificial errors were added to the data.
