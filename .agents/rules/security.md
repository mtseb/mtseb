# Security and data

1. A secret never enters code, git, an agent's memory or a log. It is read only from an
   environment variable or the system keyring.
2. `.env` is in `.gitignore`. `.env.example` lists the key names, with no values.
3. Data, model weights, embeddings and results are never committed to this repository. Data,
   embeddings and results live in `data/`, `cache/` and `results/` inside the repository,
   which `.gitignore` excludes (the README says how to move them elsewhere). `results/` is a
   clone of the separate results repository, github.com/mtseb/results, as in mteb.
4. Sample data that a test needs lives in `tests/fixtures/`, small and documented.
5. Every dataset records its licence. A dataset whose licence forbids redistribution is never
   re-uploaded; the benchmark downloads it from its source.
6. Never run code built from untrusted data (`eval`, `exec`, unpickling and the like).
7. `.tmp/` is in `.gitignore` for scratch files, worktrees and run logs; `.agents/notes/` is
   in `.gitignore` for agent notes.
8. Never load a model with `trust_remote_code` or install code cloned from GitHub without the
   owner's approval.
