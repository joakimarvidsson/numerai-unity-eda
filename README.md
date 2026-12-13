# Numerai Unity EDA

Compare coverage, missingness, turnover and feature stability across the training and validation periods of **Numerai Classic v6.0**. The [notebook](walkthrough.ipynb) and [CLI](unity.py) run the same analysis on local Numerai files. There is no simulated fallback. This independent project is unaffiliated with Numerai.

## Run on Classic v6.0

Obtain `v6.0/features.json`, `v6.0/train.parquet` and `v6.0/validation.parquet` from the same Numerai snapshot. See the [data guide](https://docs.numer.ai/numerai-tournament/data) and [Unity release](https://forum.numer.ai/t/the-unity-data-release/8367). Keep all three together outside the checkout. Use Python 3.12 and uv.

```sh
export NUMERAI_V6_DATA="$HOME/unity_data/v6.0"
uv sync --locked --python 3.12
uv run --locked python unity.py classic
```

Change the path above or pass `--data /path/to/v6.0`. The command prints a private output directory. Open `report.html` there, or inspect `report.md` and `summary.json`. For Jupyter, set the variable before launching it and select a kernel with the locked DuckDB version. Keep executed notebooks, data and results private. Review [Numerai's terms](https://numer.ai/terms) before sharing any derived material.

The default projection is fixed so that file order cannot change the study.

| Role | Fields |
| --- | --- |
| Binned | `feature_intelligence_1`, `feature_intelligence_41` |
| Continuous | `feature_adv_20d_factor`, `feature_beta_factor` |
| Label availability only | `target_raw_return_20` |

The reader checks these names against the metadata and requires numeric columns. It selects only `train` and `validation` rows from their respective files. It counts and excludes `test` rows before inferring the first and last validation dates. The last validation date serves as the default observation cutoff. An explicit `--as-of` must cover every included date. The default 28 calendar days plus a seven-day embargo approximate label availability. Override with `--horizon-days` and `--embargo-days` as needed. These dates do not prove when labels were released.

The JSON records the file fingerprints, selected fields, windows and excluded count. Both files are hashed twice and the projected rows sorted, so allow time and temporary disk space. An identical rerun checks the existing reports and leaves them in place. If a file differs, preserve your edits and move the old output directory before rerunning.

## Custom local projection

For a different selection, supply the names, first validation date, observation cutoff and calendar windows explicitly. Custom files without `data_type` must already be split. With that column present, only rows matching the requested split are included. This mode records a field fingerprint, so keep your own record of the selection.

```sh
uv run --locked python unity.py local --data "$NUMERAI_V6_DATA" \
  --target "$TARGET" --binned "$BIN_A" "$BIN_B" \
  --continuous "$RAW_A" "$RAW_B" --boundary "$FIRST_VALIDATION_DATE" \
  --as-of "$CUTOFF" --horizon-days "$HORIZON_DAYS" --embargo-days "$EMBARGO_DAYS"
```

## Interpret the measures

| Measure | Calculation and limitation |
| --- | --- |
| Coverage and turnover | Number of assets per date and one minus Jaccard similarity between consecutive sets. No transition crosses a split. |
| Missingness | Explicit null fraction across the two continuous columns, averaged equally over dates. The interval uses the 2.5th and 97.5th percentiles of 1,000 resamples of overlapping four-date blocks. At least 16 dates are required. Block length is illustrative. |
| Distribution | Pooled bin proportions and total variation between splits. Central is the date-weighted share at bin two. Continuous quartiles use all observed values up to 100,000 per split, then a seeded uniform reservoir. |
| Drift | Validation minus training average of date-level means across observed continuous values. Changing composition and missingness can move this statistic even without a shift in the underlying assets. |
| Redundancy | Within-date Spearman correlation between the two selected columns of each family. |
| Stability | Spearman correlation across common tickers on successive dates for each selected column, then the date-level mean across available columns. |
| Label maturity | Count rows whose date plus horizon plus embargo falls strictly before the training boundary or at/before the validation cutoff. Also count non-null labels among eligible rows. The program never measures predictive strength. |

Both correlation measures use average ranks for ties and pairwise complete observations. Constant columns and pairs with fewer than 20 observations contribute no estimate. Reported date counts expose those exclusions. Each split must contain at least eight dates and at least 20 assets per date. A single snapshot cannot establish what data was known at an earlier date.

A central bin can represent an unavailable feature. Its share cannot identify the cause. The two pooled factors can move in opposite directions, and these four features cannot represent the entire dataset.

## Verification and follow-up plan

Run `uv run --locked python -m unittest -v`. CI uses small generated test fixtures only. It needs no credentials. To verify a new snapshot privately, compare split counts and date ranges against independent queries grouped by `data_type`, then check that the notebook and CLI summaries agree.

1. **Separate feature effects.** Report per-column distributions, missingness and drift alongside the pooled statistics. Add a common-ticker comparison and test opposite shifts that cancel in the pooled mean, a fully missing column and a changing universe.
2. **Verify label timing.** Support a snapshot-specific availability calendar keyed by target and observation date. Mark unmatched dates unknown. Test holidays, delayed publication and labels released exactly at the split boundary before using counts in model evaluation.
3. **Broaden coverage.** Add a metadata-driven scan in bounded batches. Separate categorical fields and flag dates where every value is central. Compare batch results with a single-column reference, and measure memory and runtime on a full snapshot.
