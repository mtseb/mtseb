# Retrieval

Data: GIFT-Eval (only the test part of each series, the last 10%) and Monash. LOTSA is not used
because it is pretraining data. Series with missing values are left out.

1. Keep the series with at least 3 x 512 points; draw up to 1000 of them (seed 0).
2. From each series draw a query window of 512 points, where the series leaves room for:
   - Identity target: another window of the same series that overlaps neither the query nor
     the window after it;
   - Continuation target: the window right after the query.
3. Encode queries and targets. Rank each query against the targets of all drawn series by
   cosine similarity. Ties count against the model, so a model that gives every window the
   same vector scores at chance level.

Scores, for both Identity and Continuation: nDCG@10, Recall@1, Recall@10, MRR. Main score:
**Identity nDCG@10**. The number of series used and eligible is stored.
