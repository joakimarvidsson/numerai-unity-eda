# Unity panel diagnostics

**Synthetic control** · Generated example only. No Numerai observations or performance estimates.

Validation starts 2022-10-14. Observation cutoff 2023-05-19. Calendar horizon 28 days plus 7 days of embargo.

Binned total variation was 0.000. The date-weighted continuous mean changed by 0.249. Changes can reflect different assets, missing observations or shifts in the values themselves.

| Diagnostic | Train | Validation |
| --- | ---: | ---: |
| Dates | 40 | 32 |
| Rows | 4800 | 3360 |
| Quartile sample | 9460 | 6178 |
| Mature and observed | 4200 | 2835 |
| Mature by calendar rule | 4200 | 2835 |
| Assets | 120.000 (40 dates) | 105.000 (32 dates) |
| Turnover | 3.28% (39 dates) | 5.56% (31 dates) |
| Missing | 1.46% (40 dates) | 8.07% (32 dates) |
| Location | 0.069 (40 dates) | 0.318 (32 dates) |
| Central | 20.00% (40 dates) | 20.00% (32 dates) |
| Binned redundancy | 0.667 (40 dates) | 0.688 (32 dates) |
| Binned stability | 0.808 (39 dates) | 0.813 (31 dates) |
| Continuous redundancy | 0.837 (40 dates) | 0.862 (32 dates) |
| Continuous stability | 0.741 (39 dates) | 0.782 (31 dates) |
| Missingness · 95% block interval | 1.23% / 1.65% | 7.47% / 8.44% |
| Continuous · p25 / p50 / p75 | -0.669 / 0.106 / 0.797 | -0.484 / 0.364 / 1.166 |
| Share in bins 0 to 4 | 20.00% / 20.00% / 20.00% / 20.00% / 20.00% | 20.00% / 20.00% / 20.00% / 20.00% / 20.00% |

Two columns per family. Redundancy compares columns within each date. Stability compares matching assets across consecutive dates. Both use tie-aware ranks. Label eligibility is a user-defined calendar approximation. No predictive associations are computed.
