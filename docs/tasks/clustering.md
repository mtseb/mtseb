# Clustering

Data: the test split only, of datasets with at least 300 test series. Labels are used only for
scoring.

1. Encode the test series.
2. Scale every vector to length 1.
3. Run k-means with k = the number of classes, once for each of the seeds 0 to 9.

Scores: **V-measure** (main) and ARI, each the mean over the 10 seeds; the value of every seed
is stored too.
