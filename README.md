# Numerai Unity EDA

**Can stable bins mask a changing panel?** In a 72-date synthetic experiment, both samples put exactly 20% of observations in each bin. Yet continuous-feature missingness rose from 1.46% to 8.07%, while the average number of assets fell from 120 to 105. Those changes were deliberately built into the generator.

[Read the synthetic report](demo/report.md) · [Explore the notebook](walkthrough.ipynb) · [Downloadable HTML source](demo/report.html) · [Aggregate JSON](demo/summary.json)

This independent educational project contains original analysis code and simulated observations only. These findings describe the simulation. The project is unaffiliated with Numerai.

## Run the public experiment

Use Python 3.12 and uv. DuckDB is the sole runtime dependency. The demo requires no credentials or market data.

```sh
uv sync --locked
uv run --locked python -m unittest
uv run --locked unity.py demo
```

Open `demo/report.html` locally. The HTML includes no scripts or external resources. To run the output-free notebook, select an existing Jupyter kernel with the same Python and DuckDB versions. The CLI and the walkthrough share the same generator and analysis.

## Why inspect two feature families?

Numerai introduced [Unity](https://forum.numer.ai/t/the-unity-data-release/8367) as Classic v6 and Signals v3.1. The [official data guide](https://docs.numer.ai/numerai-tournament/data) describes 1,017 binned features and 22 original numeric Signals features. An unavailable feature on a date can be encoded by the central bin, so counting literal nulls alone will miss some gaps. The proportion at the midpoint by itself cannot identify why an observation received that value.

The local example follows the **Classic v6.0** date and ticker convention. The [tournament roadmap](https://forum.numer.ai/t/the-tournament-roadmap/8377) describes how availability changes. Do not mix files from the two tournaments. Check the current catalogue, selected fields and [terms](https://numer.ai/terms) before using any data.

## Analyze your own authorized files privately

Obtain `train.parquet`, `validation.parquet` and the field definitions from the official source. Choose a target, two binned features and two continuous features using the metadata before inspecting results. This small projection illustrates the diagnostic method and cannot characterize all features. Keep input files outside this checkout.

Set the shell variables below using your own local directory, actual column names, first validation date, analysis cutoff, outcome horizon and embargo. Use ISO dates and integer calendar days. Include a conservative allowance for trading holidays, release delays and other uncertainties. Verify the actual label calendar separately.

```sh
uv run --locked unity.py local --data "$DATA" \
  --target "$TARGET" --binned "$BIN_A" "$BIN_B" \
  --continuous "$RAW_A" "$RAW_B" --boundary "$FIRST_VALIDATION_DATE" \
  --as-of "$CUTOFF" --horizon-days "$HORIZON_DAYS" --embargo-days "$EMBARGO_DAYS"
```

The CLI validates selected fields and rejects duplicate ticker/date pairs. It streams ordered, projected rows from local Parquet and checks file hashes before and after analysis. Sorting can require temporary disk space. Reports go to an ignored `.private/` directory keyed by the results. They include file and field-selection fingerprints. Keep your variable values in your own private run record. Use a fresh working directory for a repeat run. Never publish local inputs, outputs, derivatives or notebook execution state without verifying rights. No claim of live-data compatibility has been validated with proprietary inputs.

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

## Reproduce the control

Seed 709 generates persistent asset effects, rotating membership and weekly observations. The second split changes pool size, turnover, the null probability and one continuous column's location. The final two dates have absent labels. The synthetic labels are availability markers. This design tests whether diagnostics respond to known changes without using a financial prediction model.
