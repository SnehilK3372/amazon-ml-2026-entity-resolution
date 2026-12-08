# Data audit (recomputed by `python -m ber audit`)

| Fact | Measured | Audit (PLAN.md section 2) |
|---|---|---|
| train S1 / S2 / S3 | 2,206,821 / 5,034,616 / 5,285,603 | 2,206,821 / 5,034,616 / 5,285,603 |
| train India: S1 share, S2+S3 per S1 | 40.0%, 4.68 | train 4.68/S1; test 5.5-5.8/S1 |
| train US: S1 share, S2+S3 per S1 | 60.0%, 4.67 | train 4.68/S1; test 5.5-5.8/S1 |
| train empty address S2/S3 (S1 count) | 3.34% (0) | 3.3% train, 2.7% test; S1 never |
| test S1 / S2 / S3 | 1,732,544 / 4,887,273 / 5,082,316 | 1,732,544 / 4,887,273 / 5,082,316 |
| test France: S1 share, S2+S3 per S1 | 15.0%, 5.53 | train 4.68/S1; test 5.5-5.8/S1 |
| test India: S1 share, S2+S3 per S1 | 46.8%, 5.82 | train 4.68/S1; test 5.5-5.8/S1 |
| test US: S1 share, S2+S3 per S1 | 38.3%, 5.76 | train 4.68/S1; test 5.5-5.8/S1 |
| test empty address S2/S3 (S1 count) | 2.66% (0) | 3.3% train, 2.7% test; S1 never |
| matches per S1: mean, max | 3.461, 11 | 3.46, 11 |
| matches per S1, India | 3.465 | same in US and India |
| matches per S1, US | 3.459 | same in US and India |
| histogram 0/1/2/3/4/5/6/7+ | 5.6% / 5.4% / 17.0% / 24.1% / 21.9% / 14.6% / 7.5% / 4.0% | 5.6/5.4/17.0/24.1/21.9/14.6/7.5/4.0% |
| singleton share | 5.58% | 5.58% |
| matched S2/S3 IDs in exactly one list | 100.0000% of 7,638,365 | 100% of 7,638,365 |
| S2 unmatched | 26.64% | 26.6% |
| S3 unmatched | 25.37% | 25.4% |
| country identical on matched pairs | 100.0000% | 100% |
| India native-script names S2 / S3 | 23.5% / 13.2% | 23% / 12% |
