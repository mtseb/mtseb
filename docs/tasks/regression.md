# Regression

Data: the official TSER train/test split.

1. Encode the train and test series.
2. Standardize the vectors and the target with the train mean and standard deviation.
3. Fit ridge regression; alpha is chosen by cross-validation on the train set (RidgeCV) from 13
   values between 1e-3 and 1e3 on a log scale.
4. Predict the test targets and transform them back to the original units.

Scores: **R²** (main), RMSE in the target's original units; the chosen alpha is stored.
