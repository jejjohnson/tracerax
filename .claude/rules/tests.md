---
paths:
  - "tests/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of modules; every submodule declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `--doctest-modules` on `src/tracerax` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is a `TraceraxError` and a standard-library exception |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `tests/conftest.py` | `jax_enable_x64` is on for the whole suite; jaxtyping and beartype check every annotated array; hypothesis has no deadline, because the first example compiles |
| `tests/test_import_isolation.py` | Importing every module loads no stack library but functax, integrix and their own dependencies |
| `tests/test_harness.py` | Each closed form agrees with an independent evaluation, and the reference runs are what they say; the checks themselves are tested in pipekit-array |
| `uv sync --locked` in every test job | `uv.lock` matches the pins in `pyproject.toml` |
| `[tool.coverage.report] fail_under = 90` | Coverage of `src/tracerax` in the unit tier's run in CI |
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo), format, types on `src/tracerax` and `scripts` |

Each function brings four tests, as `add-particle-function` lays out, with the checks of `pipekit_array.testing` and the oracles of `tests/` ([#15](https://github.com/jejjohnson/tracerax/issues/15), [#46](https://github.com/jejjohnson/tracerax/issues/46)):

1. **Oracle**: a closed form (`tests/_oracles.py`) or a run written out in NumPy (`tests/_reference.py`), at a stated tolerance, in float64 (`assert_matches_oracle`). A linear map and its transpose also get the dot-product test (`assert_adjoint`, with a `seed`).
2. **Transforms**: eager, `jit` and `vmap` over a batch of one agree (`assert_traces`).
3. **Gradients**: autodiff against central differences at a fixed key, where the function is smooth (`assert_grad_matches_fd`).
4. **Masks**: an inactive or unreleased particle changes nothing and stays finite.

A result that is a sample goes through `assert_uniform`, `assert_mean` or `assert_variance` (`pipekit_array.testing`), with a constant key. `tests/_closures.py` holds the two turbulence closures.

`tests/_reference.py` holds the reference runs: a Langevin step, a trajectory, the counts, the residence, a backward residence (the footprint's) and a gridded wind, in NumPy and SciPy, with none of tracerax's code. They reproduced plumax's own values at `96449d2` to 1e-12, before plumax took its particles from tracerax ([plumax#410](https://github.com/jejjohnson/plumax/issues/410)), so a change of those numbers changes plumax's.

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Tests that assert on random draws

tracerax draws random numbers from a key the caller passes, and its results are then samples. A failing `hypothesis` example is pinned with an explicit `@example` so it keeps being run.

- **Incidental randomness** (any draw would do): seed it (`jax.random.key(0)`, `numpy.random.default_rng(0)`) so a failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical property): bound the statistic by its own sampling distribution (a number of standard errors, a test's p-value floor), not by a tolerance tuned on one draw, and say in a comment where the bound comes from.
