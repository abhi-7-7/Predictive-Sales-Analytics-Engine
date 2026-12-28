# Architecture and decisions

## Follow a prediction

1. The Streamlit entry point in `app.py` loads the trusted repository bundle once. Its training vocabulary supplies category pairs and country currencies. The app generates three rows at 75%, 100% and 125% of the requested goal.
2. `campaign.features` selects only title, goal, dates, geography, currency and categories. It trims titles, uses calendar days, derives month and weekday, and maps malformed country codes to Unknown. Backers, pledged amounts and outcomes never enter the features.
3. The fitted ColumnTransformer combines a 2,500-term TF-IDF title vocabulary with standardized numeric data and one-hot categories. New categories are ignored by the encoder. A title can have no known terms, in which case structured features still contribute.
4. Logistic regression produces a score. The bundle stores its threshold, fitted preprocessing, available choices, historical group counts, schema version and evaluation. Only load trusted joblib files. The app does not need the raw CSV or train on startup.

## Why these choices

Use the creator's original goal with log1p and currency indicators. This reduces the impact of unusually large goals and avoids relying on a USD conversion whose date is uncertain. A shared goal slope across currencies is a simplification. Launch year is omitted to avoid extrapolating a linear time trend beyond 2017.

The pipeline retains L2 logistic regression with C = 1 and uses natural class frequencies. It learns transformations on training data alone. No cross-validation is run on precomputed features. A fixed classifier and a validation cutoff keep the two decisions separate.

## Evaluation boundaries

From 378,661 records, 331,675 have successful or failed outcomes. Use 235,128 campaigns closed before 2016 for fitting, 46,089 launched and closed in 2016 for threshold selection and 43,419 launched in 2017 for testing. This excludes 7,039 campaigns crossing split boundaries. IDs are checked for uniqueness. Repeated creators and relaunches may still occur.

The combined validation cutoff maximizes success F1. Against the 0.50 cutoff it catches 6,305 additional successes and adds 7,872 false alarms on the test year. Accuracy drops from 69.0% to 65.4%. A false positive means predicting that a campaign will reach its goal when it actually fails. The app is exploratory and the comparison cannot establish causation.

The 2017 period was examined during earlier project experiments. A genuinely new cohort is needed for a prospective estimate. Validate calibration, language coverage, country and category performance before relying on scores for present-day decisions.
