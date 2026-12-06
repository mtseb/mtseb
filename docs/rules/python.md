# Python rules

Rules only Python has. [principles.md](principles.md) and [coding.md](coding.md) hold here too and
rank above this file.

## Complexity ladder

| Step | Allowed |
|---|---|
| 1 | plain functions, `for`, `if`, lists and dicts |
| 2 | dataclasses, enums, simple comprehensions |
| 3 | generators, context managers (`with`), `Protocol` |
| 4 | decorators, closures, `functools` |
| 5 | metaprogramming (metaclasses, descriptors, `__getattr__`, changing classes at runtime): only with the owner's approval |

## Versions and tools

| Job | Choice |
|---|---|
| Python | 3.12 to 3.14 (SPEC 0) |
| Lint, format, import order | ruff |
| Type check | pyright, strict |
| Environment and dependencies | uv |
| Tests | pytest, hypothesis |

All settings live in `pyproject.toml`. Lines are at most 100 characters. Complexity, function
length and argument count are checked by ruff. A hand-written test checks the public API snapshot.

## Layout

1. Flat layout without `src/`, like mteb, numpy and pandas: the package `mtseb/` sits at the
   repository root; `tests/`, `docs/` and `scripts/` sit beside it.
2. The public API is exported only from `__init__.py`, listed in `__all__`. Implementation files
   start with `_`.
3. The package ships a `py.typed` file.
4. Importing the package has no side effect: no print, no logging setup, no network.
5. Use `logging.getLogger(__name__)`. A library never prints and never configures handlers.
6. Optional dependencies load through one helper function of the package, lazily. Heavy imports
   such as torch go inside the function that needs them.
7. A component's parameters are its constructor arguments. Dataset and task settings live in
   their own files (one per dataset), not in code.
8. No data inside the package. Sample data for tests lives in `tests/fixtures/`.
9. Functions do not change their input in place; they return a new result, as pandas does.

## Style and naming

10. `ruff format` formats the code. Nobody formats by hand.
11. Imports: standard library, then third-party, then the package itself. Absolute imports only;
    no `import *`.

    | What | Form | Example |
    |---|---|---|
    | package, module | short, lowercase | `package.data` |
    | function, variable, method | `snake_case` | `compute_total` |
    | class | `PascalCase` | `OrderLine` |
    | constant | `UPPER_CASE` | `MAX_RETRIES` |
    | internal | leading `_` | `_align_index` |

12. Never shadow a built-in (`list`, `id`, `type`, `input`).

## Functions, classes and data

13. Optional arguments are keyword-only (after `*`).
14. No mutable default arguments. Use `None` and build the value inside.
15. No boolean flag that makes a function do two jobs. Write two functions.
16. One return shape. Never a tuple in one case and a dict in another.
17. No `else` after `return` or `raise`.
18. Records are `@dataclass(frozen=True, slots=True)` No pydantic.
19. A closed set of values is a `StrEnum`.
20. Composition over deep inheritance. Interfaces are `Protocol`s.
21. Plain attributes; `@property` only when it is really needed.
22. Every public class has a readable `__repr__`.
23. Bulk data is columnar (Arrow or pandas) and becomes a torch tensor only when needed.
24. No Python loop over numeric data: vectorize with numpy, pandas or torch.

## Types

25. Every public API is fully typed; internal code should be too.
26. Modern syntax: `list[int]`, `X | None`, `type Alias = ...`.
27. `Any` only when it is truly needed.
28. Type-only imports go under `if TYPE_CHECKING:`.

## Docstrings

29. NumPy style: `Parameters`, `Returns`, `Raises`, `Examples`.
30. `Examples` run as doctests.
31. ruff finds commented-out code (`ERA001`).

## Errors

32. No bare `except:` and no `except Exception: pass`.
33. The package's errors live in one module, `errors.py`. Each error also inherits from the
    matching built-in (for example `ValueError`).
34. `raise ... from err` keeps the chain.
35. `assert` only in tests, never to check input.

## Idioms

36. `enumerate` and `zip(strict=True)` instead of `range(len(...))`.
37. Comprehensions only when simple; otherwise a plain loop.
38. Generators for streams, f-strings for formatting, `with` for resources, `pathlib` for paths.
39. `match` only when it really fits the shape of the data.

## Tests

40. pytest functions, not classes. `parametrize` for cases, fixtures for shared data.
41. `hypothesis` for numeric logic.
42. `pytest.approx` or `numpy.testing.assert_allclose`, never `==` on floats.
43. `numpy.random.default_rng(seed)` with a fixed seed.
44. GPU tests are marked `@pytest.mark.cuda`.

## Security

45. Never `eval`, `exec` or unpickle untrusted data.
46. `.gitignore` has `__pycache__/`, `.venv/`, `dist/`, `.tmp/` and `.env`.

## Sources

- PEP 8: https://peps.python.org/pep-0008/
- PEP 257: https://peps.python.org/pep-0257/
- Google Python Style Guide: https://google.github.io/styleguide/pyguide.html
- Scientific Python Development Guide: https://learn.scientific-python.org/development/
- pandas code standards: https://pandas.pydata.org/docs/development/contributing_codebase.html
- SPEC 0: https://scientific-python.org/specs/spec-0000/
