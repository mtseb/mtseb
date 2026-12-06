# Classification

Data: the official train/test split of UCR and UEA datasets, the FULL train set (not mteb's
few-shot sampling; few-shot can be added later as a variant).

1. Encode the train and test series.
2. Standardize the vectors with the mean and standard deviation of the train vectors.
3. Fit logistic regression with C = 1 and no tuning on the train vectors.
4. Predict the test series.

Scores: **accuracy** (main), macro F1.
