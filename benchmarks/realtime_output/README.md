# Real output across publication vintages

## Replay the experiment

From the repository root, refit all models from the bundled vintage cells, print the paired table, and audit the selected predictor operands. The commands use local data and require a new output directory for the gate.

```sh
python -m pip install . numpy
python -m benchmarks.realtime_output.replay --out-dir ./output-vintages
python -m benchmarks.realtime_output.paired --rows ./output-vintages/forecast_results.csv
python -m benchmarks.realtime_output.gate --forecast-results ./output-vintages/forecast_results.csv --out-dir ./output-vintages/gate
```

Open `output-vintages/gate/gate-report.json` to inspect the CLI outcomes, independently selected point-in-time cell and replayed SQL result. The gate projects the two recorded operand selections per forecast onto a versioned table for the unchanged RelFence CLI. For the block-length and calendar sensitivities add `--sensitivity` to the paired command. To verify the original source transcription, pass `--workbook PATH` to the replay with an XLSX matching the published checksum. [Source and extraction rules](./SOURCE.md) · [Report](../../REPORT.md#can-the-same-check-audit-economic-releases)

## Protocol fixed before scoring

Use the Philadelphia Fed's quarterly real GNP/GDP matrix. A row is an observation quarter, a column is a publication vintage, and a cell is a reported output level. The same observation can have different levels across columns. The series changes from GNP to GDP and from fixed to chain weights. Compare growth using two levels within a single column so a change in the dollar base alone does not determine the comparison. The archive records quarterly information sets. [Source and series documentation](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/routput)

For target quarter (t), nowcast its annualized log growth at the end of (t) from the growth of (t-1). Both rates are 400 times the natural log of the ratio of successive levels. Score against growth in the first quarterly column containing both target levels. This is a quarterly archive target; the agency's advance release can differ. Use the last day of each vintage quarter as a conservative availability bound and midnight at the start of the next quarter as the cutoff. Calendar bounds do not represent observed publication timestamps.

Fit an expanding AR(1) by least squares with an intercept, using targets from 1980Q1 onward and only labels already observed at the forecast origin. Evaluate 1990Q1 through 2024Q4. Keep the training labels, retained row IDs, and forecast origins common. Compare training predictors as originally observable at each row's origin with predictors recalculated from the fixed 2025Q4 snapshot. Cross those fits with both versions of the scoring predictor. Also fit a deployable comparator using past predictors revised up through the *current forecast origin*, then score with the predictor available at that origin. Compare all against the expanding mean of mature labels and persistence of the observed lag.

The primary statistic is the paired difference in mean absolute error (MAE), with historical minus snapshot as the direction of the end-to-end contrast. Report RMSE and paired quarter counts. Use 10,000 paired circular block resamples of the original calendar with seed 42 and an eight-quarter block. Check blocks of four and twelve quarters. Show point estimates excluding calendar 2020 targets and for origins in the chain-weighted era. These are sensitivities of the evaluation window; training still uses earlier observations. None of these arms or periods is chosen by performance.
