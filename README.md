# Numerai Unity EDA

Compare coverage, missingness, turnover and feature stability across the training and validation periods of **Numerai Classic v6.0**. The [notebook](walkthrough.ipynb) and [CLI](unity.py) run the same analysis on local Numerai files. There is no simulated fallback. This independent project is unaffiliated with Numerai.

## Run on Classic v6.0

Obtain `v6.0/features.json`, `v6.0/train.parquet` and `v6.0/validation.parquet` from the same Numerai snapshot. See the [data guide](https://docs.numer.ai/numerai-tournament/data) and [Unity release](https://forum.numer.ai/t/the-unity-data-release/8367). Keep all three together outside the checkout. Use Python 3.12 and uv.

```sh
export NUMERAI_V6_DATA="$HOME/unity_data/v6.0"
uv sync --locked --python 3.12
uv run --locked python unity.py classic
```

Change the path above or pass `--data /path/to/v6.0`. The command prints a private output directory. Open `report.html` there, use `features.csv` for sorting, or inspect `report.md` and `summary.json`. For Jupyter, set the variable before launching it and select a kernel with the locked DuckDB version. Keep executed notebooks, data and results private. Review [Numerai's terms](https://numer.ai/terms) before sharing any derived material.

## Exploratory notebook

Run [walkthrough.ipynb](walkthrough.ipynb) from top to bottom in a fresh kernel. It uses DuckDB and the Python standard library. Jupyter displays inline charts, and Python without IPython prints their ranges. The notebook adds the following analyses to the CLI report.

| Question | Evidence |
| --- | --- |
| Which observations enter the study? | File identities, date ranges, gaps, split labels, ticker counts and FIGI coverage |
| When does the universe change? | Per-date size and turnover, largest membership changes, annual coverage and null rates |
| Which features need scrutiny? | All-midpoint dates, bin frequencies, quartiles, missingness and shifts for the shared ticker subset |
| How redundant are the factors? | Within-date pairwise Pearson correlations across continuous factors on up to 32 training dates and fixed-pair rank diagnostics |
| Could a feature copy a target? | Daily cross-sectional checks against every observable target. Confirmed matches stop both Classic entry points |
| Are the labels usable? | Per-target distributions, missing dates, null-safe aliases and separate evidence for release timing |

The study is descriptive. It does not train a model, derive predictors from labels or score the test set. Test and optional live rows enter isolated integrity checks only. They never enter feature profiles, correlations or model selection. Benchmarks, predictions and neutralizer matrices are excluded.

### Leakage boundaries

The Classic reader rejects duplicate keys, inconsistent split schemas, undeclared feature or target columns, malformed metadata and test dates overlapping validation. The notebook checks file identities again after its additional queries. The Classic CLI and notebook check every date separately. For each numeric feature and observable target y, the audit screens for y, 4y, 1−y and 4−4y. It hashes ticker/value pairs, then confirms candidates by exact comparison including null positions. A confirmed equality warrants investigation even when coincidental. The categorical country field is excluded. Partial copies, other transformations, lagged dependencies and upstream revisions can escape this test.

The JSON report records the observable target count on every date under `copy_audit`. Zero means a copy check was impossible. Test dates can contain some shorter-horizon labels. A live file beside the historical files must contain only later live dates with null targets. Omit the file when working with a historical-only snapshot.

### Snapshot identity and publication evidence

[Numerai's data guide](https://docs.numer.ai/numerai-tournament/data) describes point-in-time features and explains how target maturity differs by horizon. The files alone cannot prove historical publication times or the absence of revisions. A calendar entry for an explicit 4, 20 or 60 session target must allow at least that many calendar days. This lower bound cannot establish actual exchange sessions or release dates.

To prevent accidental changes, set `NUMERAI_V6_PIN` to a trusted Classic `summary.json` generated with the same files before launching the CLI or notebook. A mismatch in the metadata, train, validation or optional live hashes stops the run. Preserve the original snapshot separately.

To investigate two downloads, run the comparison in a private directory. It writes JSON to standard output and exits with status 1 for changed file hashes, even when no value differences are detected. Key, schema or metadata mismatches stop the comparison.

```sh
uv run --locked python revisions.py "$BASELINE" "$CANDIDATE" > changes.json
```

The comparison checks date, ticker and split alignment. It screens each column by date with order-independent hashes and counts differing cells directly for flagged columns. Hashes can collide. A changed value does not identify the reason for the revision or which version was historically available.

Treat every comparison using validation membership or statistics as retrospective. If those results inform feature selection, evaluate on a new untouched holdout. For predictive work, fit preprocessing inside each chronological training fold, check feature availability and purge outcomes crossing the boundary. Calendar checks apply only to the selected target. Other target profiles describe snapshot contents.

### Handling revised columns

The comparison produces a private `risk` section and per-date `diagnostics`. Treat exit code 1 as a failed identity check. Investigate the differences before using either version. Use a trusted, completed report for the same files. The following helper checks snapshot hashes and rebuilds the exclusion list.

```python
import json
import os
from pathlib import Path
from revisions import guarded_features

folder = Path(os.environ["NUMERAI_V6_DATA"]).expanduser()
report = json.loads(Path("changes.json").read_text())
columns = guarded_features(folder, report)
```

The helper excludes any changed feature across **all** dates and partitions. It rejects a changed target or other non-feature column, an inconsistent selection, an empty selection or an unfamiliar snapshot. The list can include categorical fields. It identifies candidates unchanged between two downloads only. It cannot certify historical availability or detect revisions shared by both versions. The full EDA deliberately retains flagged columns for inspection. No training or submission pipeline is modified.

For each changed numeric feature on each training or validation date, the report gives midpoint counts, distinct counts and within-date Pearson correlations of the original value, replacement and difference with each baseline target. Calculations use the same complete rows for all three and require at least 20 pairs. Constant series return null. Test and live outcomes are excluded. These associations are descriptive and never determine which features are removed. Adjacent dates and targets can overlap, and inspecting many associations increases the chance of large extremes.

Use independent publication records to decide whether to reinstate a column. Keep both original downloads. Do not use revised values to reconstruct an earlier decision unless you can verify their availability then.

## Feature coverage

The Classic command scans every column in `feature_sets.all`. It groups numeric Signals features separately from the binned columns and treats `feature_country` as categorical. Use `--batch-size 16` to reduce the default width of 32 numeric columns. The accepted range is 1–64. DuckDB uses up to four threads with a 2 GB buffer limit. The process can also use memory outside this buffer and temporary disk space.

Each row of `features.csv` corresponds to a single feature. The JSON includes the same estimates and supporting counts.

- **Numeric features** have date-weighted means and null fractions. A fully missing date contributes to missingness and is excluded from the mean. A feature with no observed values has no mean or mean change.
- **Continuous features** have exact pooled quartiles over observed values, calculated one column at a time.
- **Binned features** have pooled frequencies and a list of dates when every row is in bin 2. A central bin alone cannot establish that a feature was unavailable.
- **Country** has a distribution over observed categories. Total variation is half the sum of absolute differences in bin or category shares.
- **Common tickers** appear at least once in each split. The analysis recomputes means and missingness on this subset, and country shares where applicable. Membership can still change from date to date. This retrospective comparison uses validation membership and must stay out of training.

Changes are validation minus train. For example, compare `change_mean` with `change_common_mean` to see how sensitive a shift is to membership. Missing estimates are blank in CSV and null in JSON.

The pooled diagnostics for rank stability and redundancy retain a fixed selection for comparison across runs.

| Role | Fields |
| --- | --- |
| Binned | `feature_intelligence_1`, `feature_intelligence_41` |
| Continuous | `feature_adv_20d_factor`, `feature_beta_factor` |
| Label availability only | `target_raw_return_20` |

The reader checks these names against the metadata and requires numeric columns. It selects only `train` and `validation` rows from their respective files. It counts and excludes `test` rows before inferring the first and last validation dates. The last validation date serves as the default observation cutoff. An explicit `--as-of` must cover every included date.

## Label availability

By default the report counts non-null values of the selected target in the snapshot and marks publication timing **unknown**. Zero eligible rows with unknown timing means there is no evidence to establish eligibility. It says nothing about how many labels actually matured.

For historical checks, use a private JSON calendar based on a verified publication log. Copy the two file hashes from the `train.sha256` and `validation.sha256` entries in `summary.json`. The example leaves the date map empty. Populate it with ISO observation dates as keys and ISO publication dates as values. Each entry applies to the selected target for the entire observation date.

```json
{
  "target": "target_raw_return_20",
  "source": "Replace with the release log reference",
  "sha256": {"train": "<train SHA-256>", "validation": "<validation SHA-256>"},
  "available_on": {}
}
```

```sh
uv run --locked python unity.py classic --calendar /path/to/calendar.json --embargo-days 7
```

For the notebook set `NUMERAI_V6_CALENDAR` to the file path. The loader checks the target, both hashes, provenance field, duplicate keys and date order. It cannot authenticate an external release log. Missing entries remain unknown. The default embargo is zero. Publication plus embargo must be strictly before validation starts for training and on or before the cutoff for validation. `observed_eligible` additionally requires a non-null target.

For sensitivity analysis only, `--horizon-days 28` explicitly requests a calendar-day estimate instead of a publication calendar. It cannot be combined with `--calendar`.

The JSON records the file fingerprints, selected fields, windows and excluded count. Both files are hashed twice and the projected rows sorted, so allow time and temporary disk space. An identical rerun checks the existing reports and leaves them in place. If a file differs, preserve your edits and move the old output directory before rerunning.

## Custom local projection

For a different selection, supply the names, first validation date, observation cutoff and any optional timing parameters. Custom files without `data_type` must already be split. With that column present, only rows matching the requested split are included. This mode records a field fingerprint, so keep your own record of the selection.

```sh
uv run --locked python unity.py local --data "$NUMERAI_V6_DATA" \
  --target "$TARGET" --binned "$BIN_A" "$BIN_B" \
  --continuous "$RAW_A" "$RAW_B" --boundary "$FIRST_VALIDATION_DATE" \
  --as-of "$CUTOFF" --horizon-days "$HORIZON_DAYS" --embargo-days "$EMBARGO_DAYS"
```

## Interpret the pooled diagnostics

| Measure | Calculation and limitation |
| --- | --- |
| Coverage and turnover | Number of assets per date and one minus Jaccard similarity between consecutive sets. No transition crosses a split. |
| Missingness | Explicit null fraction across the two continuous columns, averaged equally over dates. The interval uses the 2.5th and 97.5th percentiles of 1,000 resamples of overlapping four-date blocks. At least 16 dates are required. Block length is illustrative. |
| Distribution | Pooled bin proportions and total variation between splits. Central is the date-weighted share at bin two. Continuous quartiles use all observed values up to 100,000 per split, then a seeded uniform reservoir. |
| Drift | Validation minus training average of date-level means across observed continuous values. Changing composition and missingness can move this statistic even without a shift in the underlying assets. |
| Redundancy | Within-date Spearman correlation between the two selected columns of each family. |
| Stability | Spearman correlation across common tickers on successive dates for each selected column, then the date-level mean across available columns. |

Both correlation measures use average ranks for ties and pairwise complete observations. Constant columns and pairs with fewer than 20 observations contribute no estimate. Reported date counts expose those exclusions. Each split must contain at least eight dates and at least 20 assets per date. A single snapshot cannot establish what data was known at an earlier date.

## Verification

Run `uv run --locked python -m unittest -v`. Public CI uses small generated fixtures and needs no data credentials. The tests cover opposing shifts, missing columns and values, disjoint universes, calendar mismatches, delayed releases, embargo boundaries, excluded test rows, and equivalence between batch widths.

Run the full snapshot test locally with the environment variable below. It checks metadata coverage, target counts and independent single-column estimates.

```sh
UNITY_TEST_DATA="$NUMERAI_V6_DATA" uv run --locked python -m unittest -v
```

To check a new snapshot privately, compare the report with independent counts grouped by `data_type`. Check a single feature by averaging its within-date means separately for each split. The number of profiles should equal the number of distinct entries in `feature_sets.all`.

## Embargoed revision experiment

The optional research scripts use NumPy and PyArrow in a separate analysis environment. The EDA lockfile stays unchanged. Use Python 3.12, the locked DuckDB build, NumPy 2.4.6 and PyArrow 24.0.0 to reproduce this run. Run the comparison first, review its differences and keep the private report. Use the original snapshot first and the comparison snapshot second. The original directory must include matching train and validation benchmark model and neutralizer Parquet files.

```sh
python -m unittest test_experiment test_experiment_metrics
python experiment.py "$BASELINE" "$CANDIDATE" changes.json "$NEW_PRIVATE_RUN"
python score_experiment.py "$BASELINE" "$NEW_PRIVATE_RUN"
python score_experiment.py "$BASELINE" "$NEW_PRIVATE_RUN" --holdout
```

Use a fresh run directory outside the checkout. It contains per-date predictions, labels and identifiers, the fit log, and separate walk-forward and holdout CSVs. Keep it private. The experiment deliberately reintroduces quarantined columns for sensitivity analysis. It does not alter the default feature guard.

| Group | Inputs |
| --- | --- |
| A | 1,025 unchanged features |
| B | A plus all 15 original columns |
| C | A plus all 15 replacement columns |
| D | A plus the three replacement agility columns |
| E | A plus the twelve replacement constitution columns |

The experiment requires the reviewed metadata and identical ordered keys, partitions and Jupiter 60 labels across both downloads. It reads dates chronologically and excludes test and live rows. Each numeric feature is centred within the current date, missing values receive zero after centring, and nonconstant columns are scaled to unit RMS. Country indicators use a vocabulary frozen before 2012. This assumes the whole cross-section is available simultaneously. Each fit minimises mean date-level mean squared error against centred `target_jupiter_60` plus the squared coefficient norm, using ridge penalty 1. The primary run weights dates equally. Seeds 17, 43 and 97 apply independent exponential weights to consecutive 20-era training blocks shared across groups. These are robustness checks, not extra independent observations.

Expanding training starts in 2003. Evaluation windows are 2013–15, 2016–18, 2019–20, 2021–22 and 2023–24. The reserved modelling period starts in 2025 and ends on the last available validation date. Earlier validation history can enter subsequent fits. Models remain frozen throughout each window. The last included training date must be strictly earlier than January 1 of the evaluation year minus the chosen total gap. The primary gap is 20 weeks and sensitivity gaps are 16 and 24 weeks. These calendar gaps approximate label maturity. They cannot verify release dates. Earlier EDA and the revision inventory used historical validation, so the reserved period is not an untouched prospective trial.

The scorer aligns by ticker and date and follows [Numerai's scoring functions](https://github.com/numerai/numerai-tools/blob/master/numerai_tools/scoring.py). CORR uses Gaussian ranks and signed 1.5 powers. NCORR removes the least-squares projection onto the supplied neutralizers plus an intercept from Gaussian ranks before Pearson correlation. The LGBM benchmark receives the same scoring. It is not the Meta Model, so MMC is unavailable. Exposure is the mean of the per-era maximum absolute Pearson correlation between raw predictions and the group's transformed inputs. Similarity is Pearson correlation with raw benchmark predictions.

Weekly summaries include unannualised mean divided by population standard deviation, additive peak-to-trough drawdown, worst rolling 52-era mean and paired win fraction. Paired mean differences use 2,000 moving-block bootstrap draws of length 20. Interpret intervals descriptively, particularly for the short holdout and multiple contrasts. Compare C with B to isolate snapshot differences, and C with A to assess the whole feature addition. A positive result cannot certify point-in-time availability.

The summary also gives a circular 20-week block sensitivity interval using 5,000 draws. Unlike non-wrapping blocks, these give edge dates the same inclusion probability but can join the end of a period to its beginning. Disagreement between methods indicates sensitivity to the resampling assumptions.

### LightGBM and matched-sample ridge

The optional tree experiment uses the same private comparison report, training cutoffs, country encoding, cross-sectional transforms, Jupiter target, evaluation rows, weighting variants and scoring functions as the ridge experiment. It requires LightGBM 4.6.0 in the experiment environment. Allow roughly 35 GB of temporary and output space for the two new runs. Keep the output directory outside Git. In the following commands, `RIDGE_RUN` is the previously scored full ridge directory and `TREES` is a fresh private directory.

```sh
python -m unittest test_tree_experiment
python tree_experiment.py "$BASELINE" "$CANDIDATE" changes.json "$TREES"
for MODEL in lightgbm sample_ridge
do
  python score_experiment.py "$BASELINE" "$TREES/$MODEL"
  python score_experiment.py "$BASELINE" "$TREES/$MODEL" --holdout
done
python compare_models.py "$TREES" "$RIDGE_RUN"
```

To bound training cost, each weekly cross-section contributes 192 tickers sampled without replacement after preprocessing. Seed 709 fixes this draw across all five groups, gaps and weighting variants. The second ridge control trains on precisely these rows. The original ridge run uses all available training rows. Compare the trees with both controls. Every model scores the full evaluation cross-section. Models are fixed before evaluation and use no early stopping.

LightGBM uses 48 regression trees, learning rate 0.05, 15 leaves, at least 150 observations per leaf, 15 histogram bins, 20% feature sampling and 35% row bagging per iteration. Each cutoff builds new histograms from its training prefix. Original and replacement columns occupy matching slots in separate matrices. Zero split-gain multipliers block excluded inputs. Each fit checks that no split used an excluded feature. The feature sampling seed stays fixed while the same 20-week training block weights used in ridge vary. These runs do not explore uncertainty from different ticker draws or tree seeds.

The two contrasts CSVs pair each group with full ridge, sampled ridge and the supplied LGBM benchmark on the same weeks. Inspect seed 0 at gap 20 first. The paired differences use LightGBM minus the comparator. The supplied benchmark has its own training protocol. It is a reference score, not a controlled comparison of algorithms. The holdout has already been examined in the preceding ridge analysis. Reserve fresh observations for any subsequent model-selection claim.

### Full-row nested LightGBM

Run the full training protocol with two snapshots, their reviewed comparison report, the original full ridge directory and a new private output directory. The optional package versions are the same as above. This is a high-memory job. Allow at least 45 GB of temporary disk space, a 64 GB class machine and time for repeated fits. The temporary cache contains confidential inputs.

```sh
python -m unittest test_nested
python nested.py "$BASELINE" "$CANDIDATE" changes.json "$RIDGE_RUN" "$NEW_NESTED_RUN"
```

Every eligible training row is included. Bagging is off. Dates receive equal total weight, and observations within each date receive equal weight. The run uses the primary 20-week total gap, the same Jupiter 60 target and the same six evaluation windows as full ridge. Folds expand from 2003. Each training date must be strictly earlier than January 1 of the evaluation year minus 20 weeks. This rule approximates release timing. It does not verify publication dates.

| Outer evaluation | Earlier one-year validation windows |
| --- | --- |
| 2013–2015 | 2009 and 2011 |
| 2016–2018 | 2011 and 2013 |
| 2019–2020 | 2013 and 2016 |
| 2021–2022 | 2016 and 2019 |
| 2023–2024 | 2019 and 2021 |
| 2025 onward | 2021 and 2023 |

Each inner fit also has a 20-week gap. For each outer window, choose the combination of 7 or 15 leaves and 16, 32 or 48 rounds that maximises the average of the two earlier calendar-year mean NCORRs. Ties favour fewer leaves, then fewer rounds. The search runs on A only. All five groups share its settings to isolate the effect of feature membership. Gradient boosting is incremental, so checkpoints and previously computed historical fits can be reused. The start year of an outer window can inform later folds only. No 2025 or later row enters fitting or selection.

Split bins for shared features are frozen using a LightGBM reference dataset ending before the first inner validation window. LightGBM can sample up to 100,000 rows when constructing bin thresholds. The training prefix itself is never subsampled. The shared encoded matrix is sliced to the eligible prefix before each fit. The 15 additional columns are binned within each training prefix, and excluded columns are blocked and checked. Country categories are fixed using dates before 2007. Remaining settings include learning rate 0.09, minimum leaf size 500, 15 bins, 6% column sampling per tree and seed 709. The earlier sampled tree run used different settings, so its difference from this run cannot be attributed solely to row count.

The private run log records the cutoffs, row counts, inner scores, chosen settings and added-feature split counts. Scores are paired by week with full ridge and the supplied benchmark. The 2025 onward period is reserved for scoring in this run, but was already inspected in earlier experiments. Use genuinely new observations for confirmation.
