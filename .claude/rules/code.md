---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your machine and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **JAX** | Everything | Traceable: static shapes, no Python control flow on traced values, no host round-trips. Nothing inside the library calls `jax.jit`: the caller jits once, at the top. |
| **Equinox** | The state, the steps, the velocities and the accumulators as `eqx.Module`s | Arrays are always leaves; configuration is `eqx.field(static=True)`. Field checks in `__check_init__`, checks on traced values with `eqx.error_if`. |
| **integrix** | The solvers, `erk_step`, `scan_for` (with `checkpointed_scan` and `truncated_scan`), `count_steps` and `step_lengths` | No Butcher tableau, checkpoint block or truncated gradient is written here. |
| **diffrax** (minor version pinned, as integrix pins it) | Its solvers' tableaux | `solver.step` inside a scan supports one AD mode only, so a step in the loop unrolls the tableau ([#18](https://github.com/jejjohnson/tracerax/issues/18)). |
| **functax** (`functax[jax]`) | Interpolation of a gridded velocity, binning, edges and cell areas | No interpolation weight or bin index is written here: a deposit, and the cell of a particle, are a `Binning` plan on the grid of the cells. |
| **pipekit-array** and **pipekit-ops** | `safe_sqrt`, `stand_in`, `check_values` and `divide_or_nan` (`pipekit_array.arrays`), the test checks (`pipekit_array.testing`), `is_concrete` (`pipekit_ops`) | A helper about no particle is taken from them, not written here ([#46](https://github.com/jejjohnson/tracerax/issues/46)). |
| **einx** | Reductions, contractions, broadcasts and rearranges | No `axis=`, `.T`, `reshape` or `[:, None]` on dense arrays. |
| **jaxtyping** | Array annotations | Named dims from the shared vocabulary ("House style"); checked at runtime in tests through the import hook in `tests/conftest.py`. |
| **SciPy, hypothesis, beartype** (the `test` group) | Reference results, property tests, the runtime type checker | Never imported by `src/`. plumax is never a test dependency, because plumax imports tracerax. |
| **pytest + `--doctest-modules`** | The suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A bilinear or trilinear read, `jnp.searchsorted` on a grid axis, `map_coordinates` | functax's `Linear().fit(RectilinearGrid(...), ...)` with `Policies`; for one field per position column, `fit_components` and `read_components` (`tracerax._src.velocity.gridded`) |
| A check of a count, of the position columns, or of whether a value is traced | `check_count`, `check_dimension` (`tracerax._src._validate`), `pipekit_ops.is_concrete` |
| An integer promoted to the default float | `as_floating` (`tracerax._src._validate`) |
| `eqx.error_if` beside an eager check of the same values | `pipekit_array.arrays.check_values(..., error=ValidationError)`, with the condition computed in NumPy when the array is concrete, so that `jit` adds no host callback |
| A division that gives NaN where the denominator is 0 | `pipekit_array.arrays.divide_or_nan` |
| f = 2Ω sin φ written out | `geophysix.rotation.coriolis` |
| `jnp.histogram`, `segment_sum` into cells, a deposit, a cloud-in-cell weight | `deposit` on `Cells` (`tracerax.bin`), one functax `Binning` plan that keeps the mass at walls and on stretched cells |
| The cell each particle is in, as a flat index | the one tap per particle of a nearest `Binning` plan on `cell_grid` (`tracerax._src.bin.cells`, `plan.read.stencil.indices`), as `Regions.at` reads its labels |
| A cell area or volume from edges | `Cells.volumes` (`tracerax.bin`), which is `functax.quad.cell_area` |
| An RK4 step, a Butcher tableau | integrix's and diffrax's solvers, stepped by `integrix.march.erk_step` |
| `jax.checkpoint` over blocks of a scan, a `stop_gradient` on the carry | `integrix.adjoint.checkpointed_scan`, `truncated_scan` |
| A `where` on the result of a field read at a masked particle | `pipekit_array.arrays.stand_in` before the read and `choose` (`tracerax._src.advect.masks`) after it |
| The time and the mean velocity at the start of a stochastic step | `mean_at_start` (`tracerax._src.advect.masks`) |
| A second loop for a new kind of particle | a `ParticleStep`; the one loop, `tracerax.advect.integrate`, runs any of them |
| A sum over a run, a histogram inside a scan | an `Accumulator` (`tracerax.advect`); for the time spent in cells, `Residence` (`tracerax.bin`), and by each particle in labelled regions, `RegionTime` (`tracerax.analysis`), or `region_time` for a path that is already saved |
| `ceil(T / dt)` and a shorter last step | `integrix.march.count_steps`, `step_lengths` |
| A reflection at a wall, a modulo fold | `Walls` (`tracerax.advect`) |
| A turbulence closure, a mixing-length profile | plumax's; here it is an argument |
| A hand-written Earth radius or a great-circle distance | `geophysix.earth` |
| A separation, a skill score or a dispersion of trajectories | `diagnostix.trajectories`, outside tracerax |
| A material derivative, a vorticity, the gradient of a velocity at particles | `velocity_derivatives` (`tracerax._src.velocity.derivatives`) |
| A loop of `jax.jvp` over the position columns | `tangents` with `unit_columns` (`tracerax._src.velocity.derivatives`) |
| Unit vectors from longitude and latitude, east and north vectors | `tracerax._src._sphere`, on functax's |
| `x.T`, `x.reshape(...)`, `x[:, None]`, `jnp.sum(x, axis=…)` | `einx.rearrange`, `einx.sum` and friends |
| A new exception for a bad argument | `ValidationError` |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. The conventions

These are the decisions of [#14](https://github.com/jejjohnson/tracerax/issues/14), where the measurements behind them are.

- **Scope.** tracerax owns a calculation whose state is a set of positions carried forward in time, or an analysis that needs the run or the cells. A scheme that discards its departure points after each step is integrix's. Turbulence closures, plume physics and source inversions are plumax's.
- **Dependencies.** JAX, Equinox, einx, jaxtyping, diffrax, `functax[jax]`, integrix and geophysix are required, and there are no extras. No other stack library is imported: gaussx arrives through integrix and is never imported directly.
- **JAX only.** Pure functions and Equinox modules. Nothing inside the library calls `jax.jit`; the caller jits once, at the top.
- **Shapes are static.** Particles are masked, never dropped, and a masked particle keeps finite values.
- **Units.** SI: metres, seconds, m s⁻¹, kg. Positions are metres in a local frame the caller chooses, because float32 cannot resolve a 1 cm step 10⁶ m from the origin. On the sphere they are (longitude, latitude) in degrees, and velocities stay in m s⁻¹.
- **Axis order.** Position columns are (x, y) or (x, y, z), and cells follow the same order. A gridded velocity keeps its fields as (time, z, y, x) or (time, y, x).
- **Velocity.** A callable `velocity(t, position)`, the argument order of diffrax and `integrix.march`, returning one velocity per particle. `t` is a scalar or one time per particle.
- **Steps.** What moves a state is a `ParticleStep` ([#16](https://github.com/jejjohnson/tracerax/issues/16)): deterministic, on the plane or on the sphere, Langevin, random displacement or inertial. One loop ([#20](https://github.com/jejjohnson/tracerax/issues/20)) runs any of them.
- **Time.** Seconds from an epoch the caller chooses near the run, because float32 resolves only 128 s at Unix-epoch seconds. A run has a start `t0`, which may be traced, and a static signed `duration`, negative for a backward run. Inside a run, times are offsets from `t0`.
- **Randomness.** One key per run, passed in and split up front into one key per step, or the noise itself, one array per step. Nothing reads a global seed.
- **Precision.** The output dtype follows the positions' dtype; nothing enables x64.

### 2. Public functions and modules

- **Validate once, at the boundary.** A public function or module checks its inputs and raises `ValidationError`, whose message names the argument and the bad value. Static checks go in `__check_init__`; checks on traced arrays use `eqx.error_if`, so they survive `jit`. Internal helpers assume well-formed data.
- **Pure and traceable.** Never mutate an input. A function runs under `jit`, `vmap` and `grad` with static shapes.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Algorithm:` for a function that implements a method, `Args:` (meaning, symbol and unit, no type), `Returns:`, `Raises:` and an executable `Examples:` block whose outputs are shapes, `allclose` booleans or reprs, never raw floats.

### 3. Exceptions

- Every error derives from `TraceraxError` and from the closest standard-library exception: `ValidationError` is a bad argument and also a `ValueError`. A new error goes into `exceptions.py`, is exported, and joins the list in `tests/test_exceptions.py`.

### The public API

- Private code lives in `src/tracerax/_src/<module>/`; the public modules re-export it. Export a public name from its module's `__all__`; both stay in plain `sorted()` order, which `tests/test_public_api.py` checks (ruff's `RUF022` is off: its isort-style order differs). `src/tracerax/__init__.py` exports `__version__` and the exceptions only.
- A new module declares a sorted `__all__`, joins `SUBMODULES` in `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: tracerax.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the public name (``[`TraceraxError`](xref:api#tracerax.TraceraxError)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules hold in every package built from this template:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

Its JAX/Equinox rules apply in full:

- **Layout.** Logic lives only under `tracerax/_src/`; a public module only re-exports. One concept per file: a protocol and its implementations share a file.
- **Types and shapes.** Every array argument and return is annotated with jaxtyping and named dims; shapes live in types, never in comments. Dims come from the shared vocabulary of `python-style`, and tracerax adds `particle`, `axis` (the 2 or 3 position columns), `term`, `step` and `save`.
- **Array operations.** einx instead of `axis=`, `.T`, `reshape` and `[:, None]`.
- **Modules.** Arrays live in `eqx.Module`s and are always leaves, never static fields. Fixed parameters are fields; variables are arguments of `__call__`.
- **Keys** are keyword-only, named `key`, last, and split once at the top.
- **Precision.** No silent dtype cast; a constant is created in the input's dtype or is a Python scalar.

Doctests print shapes, `allclose` booleans or reprs, never raw floats.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; tracerax has no CLI. `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
