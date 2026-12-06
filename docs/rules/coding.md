# Coding rules

Rules for all code in this repository. [principles.md](principles.md) ranks above this file;
[python.md](python.md) adds to it.

## Naming

1. Full words, no abbreviations, except names the field already uses (for example `df`) and
   folder names (rule 9).
2. Booleans read as questions: `is_open`, `has_gaps`.
3. Functions are verbs; values and classes are nouns.
4. No `-ing` names; plural names are fine (`metrics`, `strategies`, `preprocess`, `plot`).
5. Banned names: `misc`, `helpers`, `common`, `manager`. `util` only for package infrastructure.
6. Where a reference library has a name for the thing, use that name: mteb first for benchmark
   concepts (task, task type, benchmark, main score), then pandas, torch and numpy.
7. One name per concept across the repository (for example, always "window", never "segment" or
   "sample" for the same thing).

## Structure and size

8. Flat structure, at most three folder levels below the package root.
9. A folder name is one word, lowercase (`tasks`, `models`, `datasets`). When one word is not
   enough, use a short abbreviation, never two joined words (not `task_types`).
10. A folder has at least 3 and at most about 12 code files.
11. A file holds one family of concepts: soft limit 500 lines, hard limit 1000 lines.
12. A function does one real job, nests at most three blocks deep, starts with guard clauses, and
    has a complexity of at most 10. The linter checks this.
13. Implementation files are private; the public API is exported from one place per package.
14. Dependencies inside a package go one way, with no import cycle, checked by a tool in CI.
15. A heavy optional dependency is loaded lazily, inside the function that needs it.
16. Tests live outside the package, in `tests/` at the repository root, mirroring the package.

## Comments and docs

17. **Section-header comments only.** Above a complex section (about every 5 to 10 lines) a
    comment of one to four lines says what the section does and why.
18. Never alternate code and comment lines inside a section. No end-of-line comments. A simple
    section has no comment.
19. If a section has a clear name, first try making it its own function.
20. No commented-out code.
21. A comment and the docs change in the same commit as the code they describe.
22. Everything public has a docstring; the API reference is built from them.

## Errors

23. An error is never silent: no empty catch and no catch-all.
24. Catch only an error you know how to handle.
25. An error message says what was wrong and what is right.
26. No silent fallback: a missing value raises an error.
27. The package has its own error classes.

## Values

28. A closed set of values is an enum, never a free string. Only open values such as a symbol or a
    series id stay strings.
29. Time is UTC, stored as int64 nanoseconds.
30. The parameters of a component are its constructor arguments; no global state.
31. A value that changes a score (a window length, a split date, a metric option) has no hidden
    default: it is written in the task or dataset file. Common technical options may have
    defaults, as in pandas.

## Tests

32. A bug fix starts with a test that fails without the fix.
33. Tests are fast and independent: no network, no order between tests.
34. Randomness always has a fixed seed.
35. Floats are compared with a tolerance, never with `==`.
36. Golden data and recordings are never shrunk or deleted; only added to.
37. There is no coverage threshold for the whole project (pandas). Every change tests its new code.
38. Whatever a tool can check, a tool checks. Review is for design.

## Before you finish

39. Review your own change: could it be less code, simpler or clearer? If yes, rewrite it.
40. Check that each new rule or name you relied on is written in exactly one place.
