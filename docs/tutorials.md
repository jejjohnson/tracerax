---
title: Go with the flow
subtitle: "Particles carried by currents and winds, counted and followed, with tracerax: 38 notebooks in five parts"
short_title: Go with the flow
description: "The contents of the tracerax tutorial series on Lagrangian particles: 38 notebooks in 16 chapters and five parts, from seeding a spill and reading a current at each particle to concentrations, connectivity between reefs, transport barriers and the skill of a drifter forecast, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and its notebooks."
---

+++ {"part": "abstract"}

Oil from a leaking well, larvae from a coral reef, a raft of seaweed, a lost container, the gas from a chimney: each is carried by a current or a wind, spread by turbulence, and ends up somewhere that someone needs to know about. The questions are Lagrangian. Where will it go, where did it come from, how much of it will be here tomorrow, and which places are connected by the flow? This series teaches tracerax, which carries particles forward and backward in time through a velocity, counts where they are, and analyses where they went, all in JAX, so every run can be differentiated, vmapped and compiled. It starts with a cloud of particles and the velocity at each of them, moves them with currents, turbulence, diffusion and their own inertia, counts them into concentrations, and ends with connectivity, transport barriers, the skill of a drifter forecast and three capstones. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 18 notebooks with a ★ are the core path, which goes from a cloud of particles to an oil-spill forecast and a reef network, and can be read alone and in order. If you already have trajectories and want to analyse them, read [chapter 3](#gf-ch3) for the loop and then Part IV on its own.

**Where this series starts.** It assumes Python, NumPy and a little JAX, and a velocity field to move particles through. The velocity fields come from elsewhere: the ocean models of [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/), the reading of a grid at a point from [Between the samples](https://jejjohnson.github.io/functax/tutorials/), and the time stepping from [Add it up](https://jejjohnson.github.io/integrix/tutorials/). Plumes of gas and their footprints, the atmospheric side of this series, are carried further in [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/).

**Who does what.** tracerax owns what needs particles and a run. `tracerax.particles` holds the particle state and the ways to seed it, `tracerax.velocity` the velocity at each particle, `tracerax.advect` the one loop that runs every kind of step and the steps themselves, `tracerax.bin` the cells, deposits, concentrations and residence times, and `tracerax.analysis` the regions, connectivities and finite-time Lyapunov exponents. functax reads grids at the particles, integrix supplies the Runge–Kutta tableaux and the adjoints, geophysix the sphere, diagnostix scores trajectories against observed ones, and plumax builds footprints and plumes on tracerax's pieces. Each chapter has an *Under the hood* paragraph that names what it uses.

**What the letters mean.** [One table](#gf-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written; tracerax has no notebooks yet, so every row is new. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#gf-build-list) says what is missing. *Where it breaks* names one way the chapter's method misleads or fails, which its notebooks will show.

(gf-levels-roles)=
## Levels and roles

The whole series is one sentence: **put particles in a flow, move them step by step, count where they are, and say which places the flow connects.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what the capstones of [chapter 16](#gf-ch16) do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#gf-ch1), [2](#gf-ch2), [5](#gf-ch5) to [7](#gf-ch7), [13](#gf-ch13) | a cloud, a current, a barrier |
| adjective | what is it like, and what does that allow? | [4](#gf-ch4) | round, so a step is a turn of a unit vector |
| verb | what is done? | [3](#gf-ch3), [8](#gf-ch8) to [10](#gf-ch10), [14](#gf-ch14) | carry, differentiate, count, score |
| adverb | how, and what could you swap? | inside the chapters | backward in time, with a longer step, with cloud-in-cell |
| noun phrase | what holds the answer? | [11](#gf-ch11), [12](#gf-ch12), [15](#gf-ch15) | a footprint, a connectivity matrix |
| sentence | what does the whole thing do? | [16](#gf-ch16) | a spill and a wind in, a beach out |

The verb of [chapter 3](#gf-ch3) stays the same through all of Part II. `integrate` runs one loop, and chapters 4 to 7 only change the step that you give it, or the velocity inside it. So choosing a transport model is choosing that step, and Part III counts the particles whichever step moved them.

**What you call is the main object you import, and its rung on the same ladder.** The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used. [3.2](#gf-ch3) is an adverb (backward), but what you call is still `integrate`, an algorithm. A name with a dot belongs to the library in front of it.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a cloud of particles, a set of cells or a running count | noun |
| primitive | one call on it | verb |
| model | an object that holds meaning and state, such as a velocity or a step | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure once, beside the ladder | none |

A dash means that the notebook needs new code (⚒). Where a notebook uses several objects, the column gives the one that carries its idea.

(gf-contents)=
## Contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                Go with the flow (38)        ★ = core path, ⚒ = needs new code

                              I · Particles and the flow that moves them                    tracerax.particles, tracerax.velocity
L2    noun                      1  A cloud of particles
L3  ○ noun         setup           1.1 ★ A spill as particles: at a point, along a line, in a box, over hours
L3  ○ noun         structure       1.2   Masses, release times and the active flag
L2    noun                      2  The velocity at a particle
L3  ○ noun         model           2.1 ★ A current from a grid, each component on its own nodes
L3  ○ noun         model           2.2 ★ Leeway: a current plus three per cent of the wind
L3  ○ adverb                       2.3   A wind on its own clock                                           ⚒
L3  ○ noun                         2.4   Coasts: a velocity extended onto land, and particles that stop    ⚒

                              II · Moving them                                              tracerax.advect
L2    verb                      3  Following the current
L3  ○ verb         algorithm       3.1 ★ One loop for every step: forward in time, the trajectory, the domain
L3  ○ adverb       algorithm       3.2 ★ Backward in time: where did this water come from?
L3  ○ adverb       model           3.3   Releases inside a step, the step size and the order
L2    adjective                 4  On the sphere
L3  ○ adverb       model           4.1 ★ Across the date line and over the pole, on unit vectors
L3  ○ adverb       model           4.2   Single precision on the sphere: why the steps must be long
L2    noun                      5  Turbulence in the boundary layer
L3  ○ noun         model           5.1 ★ A Langevin step and the well-mixed condition
L3  ○ noun         structure       5.2   Walls: the ground, the lid and any number of crossings
L2    noun                      6  Diffusion at the sea surface
L3  ○ noun         model           6.1 ★ A random displacement, and the drift that keeps a cloud uniform
L3  ○ noun         model           6.2   A diffusivity read from a grid
L2    noun                      7  Objects with inertia
L3  ○ noun         model           7.1 ★ Sargassum rafts: the Maxey–Riley step for buoyant objects
L3  ○ adverb       model           7.2   The slow manifold: inertia without memory, and where it fails
L2    verb                      8  Gradients through a run
L3  ○ verb         algorithm       8.1 ★ How far the landing point moves when the release or the windage moves
L3  ○ verb         algorithm       8.2   Find the source: a backward problem solved with gradients

                              III · Counting them                                           tracerax.bin
L2    verb                      9  From particles to concentrations
L3  ○ verb         primitive       9.1 ★ Cells, deposits and a concentration map
L3  ○ adverb       primitive       9.2   How many particles: counting noise and cloud-in-cell
L3  ○ verb         primitive       9.3   Columns: from a cloud in three dimensions to what a satellite sees
L2    verb                      10 Sums without trajectories
L3  ○ verb         structure       10.1 ★ Residence in each cell, summed during the run
L3  ○ adverb       primitive       10.2   A continuous source from one puff
L3  ○ noun         structure       10.3   Your own accumulator
L2    noun phrase               11 Footprints
L3  ○ noun phrase  structure       11.1   A satellite pixel's surface footprint, from a backward run

                              IV · Where it goes                                            tracerax.analysis, diagnostix
L2    noun phrase               12 Regions and connectivity
L3  ○ noun phrase  primitive       12.1 ★ Larvae between reefs: the connectivity matrix
L3  ○ noun         structure       12.2 ★ Retention in a bay: the time spent in each region
L3  ○ verb         primitive       12.3   Ending in a region, or ever visiting it
L2    noun                      13 Transport barriers
L3  ○ noun         primitive       13.1 ★ Ridges of the finite-time Lyapunov exponent: the walls the flow builds
L3  ○ adverb       primitive       13.2   Forward and backward: repelling and attracting ridges
L3  ○ adverb       primitive       13.3   On the sphere, over long windows
L2    verb                      14 Scoring trajectories
L3  ○ verb         primitive       14.1 ★ A simulated drifter against an observed one: separation and skill
L3  ○ verb         primitive       14.2   Absolute and pair dispersion: from ballistic to diffusive
L2    noun phrase               15 Trajectories as labelled data
L3  ○ noun phrase                  15.1   Particles and times as an xarray Dataset, seeded and advected as operators  ⚒

                              V · Capstones
L1    sentence                  16 Capstones
L1  ○ sentence                     16.1 ★ An oil spill: an ensemble of winds, a concentration and where it beaches  ⚒
L1  ○ sentence     primitive       16.2 ★ A reef network: connectivity over ten years of currents
L1  ○ sentence     algorithm       16.3   Where did the debris come from: backward runs and a gradient search
```

(gf-systems)=
## The systems

Every example is something people really track. Each one is small enough to run in a notebook, on a toy grid, a subsample or one model run.

| System | What you would see | Why it is here |
| --- | --- | --- |
| An oil spill | a slick leaving a damaged tanker, drifting with the current and pushed by the wind | seeding, leeway, diffusion, concentrations and where it beaches |
| A wind-driven gyre | the currents and eddies of a closed ocean basin, from a quasi-geostrophic model | the velocity field most of the series moves particles through |
| A gas plume | gas from a chimney in the lowest kilometre of the air, mixed up and down by turbulence | the Langevin step, walls, concentrations and footprints |
| Sargassum rafts | mats of floating seaweed that gather in some places and not others | objects with inertia, which do not follow the water |
| Coral reefs | larvae that leave one reef and settle on another days later | regions, connectivity and retention |
| A bay | water that lingers near the coast or is flushed out to sea | residence time in a region |
| Surface drifters | buoys that follow the surface current and report their position | trajectories to score a simulation against, and dispersion |

(gf-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $N$, $p$ | a count, an index | the number of particles, and one of them |
| $D$ | 2 or 3 | the number of position coordinates |
| $\vect{x}_p(t)$ | $(D,)$ | the position of particle $p$ at time $t$ [m], or longitude and latitude in degrees on the sphere |
| $m_p$, $t_{r,p}$ | numbers | the mass that particle $p$ carries [kg] and its release time [s] |
| $\vect{u}(t, \vect{x})$ | $(D,)$ | the velocity at a point [m s⁻¹] |
| $t_0$, $T$, $\Delta t$ | numbers | the start of a run, its signed duration (negative for a backward run) and the step [s] |
| $\Phi_{t_0}^{t_1}$ | a map | the flow map that carries a position from $t_0$ to $t_1$ |
| $j$, $V_j$ | an index, a number | a cell and its volume [m³], or its area on two axes |
| $c_j$ | a number | the concentration in cell $j$ [kg m⁻³] |
| $K$ | a number or $(D,)$ | a diffusivity [m² s⁻¹] |
| $\sigma$, $\tau_L$ | numbers | the standard deviation of the turbulent velocity [m s⁻¹] and its Lagrangian time scale [s] |
| $\mathrm{d}W$ | $(D,)$ | the increment of a Wiener process, with variance $\mathrm{d}t$ |

$\mathbb{E}$ is an expectation, $\langle \cdot \rangle$ a mean over particles, $\Vert \cdot \Vert$ the Euclidean norm, and $\mathbb{I}[\cdot]$ is 1 when its condition holds and 0 otherwise.

(gf-course)=
## The series

**What it is.** Part I seeds a cloud of particles and reads a velocity at each of them, from a grid, from a sum of a current and a wind, and near a coast. Part II moves them: along the current, forward and backward in time, on the sphere, with the turbulence of the air, the diffusion of the sea surface and the inertia of a floating object, and takes gradients through a run. Part III counts them into concentrations and residence times without storing their paths, and builds a footprint. Part IV asks where the flow takes things: which regions are connected, where the barriers to transport are, and how good a drifter forecast was. Part V puts it together in an oil-spill forecast, a reef network and a search for the source of debris.

**The essence.** A Lagrangian calculation carries a set of positions through a velocity and counts where they go; everything else (concentrations, connectivity, barriers, skill) is a sum over those positions or over the time they spend somewhere.

**Objectives.** By the end of the series you can:

- seed particles where and when a release happens, and read a gridded velocity at each of them;
- move particles forward and backward in time with currents, turbulence, diffusion or inertia, on the plane and the sphere;
- turn particles into concentrations, residence times and footprints, keeping every gram inside the cells;
- compute connectivity between regions, finite-time Lyapunov exponents, and the skill of a trajectory forecast;
- differentiate a whole run, to find how its outcome depends on the release or the forcing.

(gf-part-1)=
## Part I · Particles and the flow that moves them

*What is a particle, and what velocity does it feel?*

**What it is.** Chapter 1 seeds a cloud of particles at a point, along a line, in a box and over a release period, each with a mass and a release time. Chapter 2 reads a velocity at each particle: from a grid with each component on its own staggered nodes, as a current plus a share of the wind, with a wind on its own clock, and near a coast.

**The essence.** A particle is a position, a mass, a release time and a flag that says whether it is still moving; the velocity it feels is a gridded field read where it is.

**Objectives.** By the end of the part you can:

- seed a release that matches how a substance really entered the sea or the air;
- build a velocity from model output on a staggered grid, and add a share of the wind;
- say what a particle feels near a coast.

(gf-ch1)=
### 1 · A cloud of particles

**Level 2 · noun.** The cloud of particles that everything else moves.

**ELI5.** When a tanker leaks, the oil doesn't come out as one blob in one moment; it leaks from a point for hours, or spreads along the line the ship sailed. To follow it, you imagine it split into thousands of tiny pieces, each carrying a bit of the oil and each leaving the ship at its own time. Follow every piece, and together they show where the oil goes.

**What it is.** The first notebook seeds a spill four ways: all at one point, spread along the track of a ship, scattered in a box, and released steadily over twelve hours. The second looks inside the particle state: the masses that add up to the spill, the release time of each particle, and the flag that turns a particle off when it leaves the domain.

**The essence.** A release is described by where and when each particle starts and how much it carries; a steady leak is a release spread over time, with each particle carrying the leak rate times the release period divided by the number of particles.

**Objectives.** By the end of the chapter you can:

- seed particles at a point, along a line, in a box and over a release period;
- give the particles masses that add up to the release;
- read which particles are released and still active.

**Symbols.** $Q$ is the rate of a steady leak [kg s⁻¹] and $T_r$ the length of the release.

**Key equations**

- A steady release: $t_{r,p} = t_{\mathrm{start}} + (p - \frac{1}{2}) T_r / N$, the middles of $N$ equal pieces of the release period
- The mass each particle carries: $m_p = Q T_r / N$, so $\sum_p m_p = Q T_r$

**Under the hood.** [`ParticleState`](xref:api#tracerax.particles.ParticleState), [`at_point`](xref:api#tracerax.particles.at_point), [`along_line`](xref:api#tracerax.particles.along_line), [`in_box`](xref:api#tracerax.particles.in_box) and [`release_times`](xref:api#tracerax.particles.release_times).

**Read more.** [van Sebille et al. (2018)](https://doi.org/10.1016/j.ocemod.2017.11.008) on the fundamentals and practices of Lagrangian ocean analysis.

**Where it breaks.** A few thousand particles describe the middle of a cloud well and its edges badly: the rare particle that goes far is the one that reaches a beach, and with too few particles the forecast says the beach is safe. The number of particles is set by the smallest concentration that matters, not by the mass of the spill.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | A spill as particles: at a point, along a line, in a box, over hours | noun | `at_point` (setup) | an oil spill | `at_point`, `along_line`, `in_box`, `release_times` | new |
| 1.2 | Masses, release times and the active flag | noun | `ParticleState` (structure) | an oil spill | `ParticleState`, masses that add up, release times, the active flag | new |

(gf-ch2)=
### 2 · The velocity at a particle

**Level 2 · noun.** What pushes each particle: the velocity where it is.

**ELI5.** An ocean model stores its currents on a grid, like a list of arrows on squared paper, and a particle is almost never exactly on an arrow. So you work out the current at the particle from the nearest arrows around it. Something floating on the surface also feels the wind, a little, so you add a small share of the wind to the current. And near the coast the current must not push anything onto land.

**What it is.** The first notebook reads the current of a wind-driven gyre at each particle from the model's staggered grid, with the east–west and north–south components each read on their own nodes. The second adds three per cent of the wind to the current for the leeway of floating oil, as a weighted sum whose weights can be differentiated. The third reads a wind on its own clock, such as seconds of a weather file, while the run counts its time from zero. The fourth handles coasts: the velocity is extended onto the land next to the sea with a slip coefficient, and a particle that stops on land is reported and keeps its place.

**The essence.** A gridded velocity is read at each particle by interpolation, each component on its own nodes; a drift is a weighted sum of velocities, and the weights are parameters like any other.

**Objectives.** By the end of the chapter you can:

- build a velocity from the output of a model on a C-grid;
- add a share of the wind to a current, and differentiate with respect to that share;
- read a velocity whose clock differs from the run's;
- say what happens to particles at a coast.

**Symbols.** $\vect{u}_o$ is the current, $\vect{u}_w$ the wind at 10 m and $\beta$ the windage coefficient. $w_s$ are the interpolation weights of the nodes $i_s$ around a particle.

**Key equations**

- A gridded component: $u_d(t, \vect{x}) = \sum_s w_s u_{d, i_s}$, over the nodes of component $d$'s own grid
- The drift of a floating object: $\vect{u} = \vect{u}_o + \beta \vect{u}_w$, with $\beta$ about 0.03 for oil
- A wind on its own clock: $\vect{u}(t, \vect{x}) = \vect{u}_w(t_0 + t, \vect{x})$, so the run starts at $t = 0$

**Under the hood.** [`GriddedVelocity`](xref:api#tracerax.velocity.GriddedVelocity) and its `fit`, over functax interpolants, with [`cgrid_grids`](xref:api#tracerax.velocity.cgrid_grids) for the staggered nodes; [`WeightedSum`](xref:api#tracerax.velocity.WeightedSum), [`uniform`](xref:api#tracerax.velocity.uniform) and [`uniform_in_space`](xref:api#tracerax.velocity.uniform_in_space). A wind on its own clock is [tracerax#62](https://github.com/jejjohnson/tracerax/issues/62), and coasts are the ⚒ of 2.4.

**Read more.** [Breivik and Allen (2008)](https://doi.org/10.1016/j.jmarsys.2007.02.010) on leeway in an operational search-and-rescue model, and [Between the samples](https://jejjohnson.github.io/functax/tutorials/) on reading a grid at a point.

**Where it breaks.** Reading the two components of a C-grid as if they sat at the cell centres shifts each by half a cell, and in a narrow boundary current that is the difference between inshore and offshore. Near a coast a linear read mixes the zero velocity on land with the current at sea, so particles slow down unrealistically as they approach the shore, which a slip coefficient is meant to control.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | A current from a grid, each component on its own nodes | noun | `GriddedVelocity` (model) | a wind-driven gyre | `GriddedVelocity.fit`, `cgrid_grids`, staggered nodes | new |
| 2.2 ★ | Leeway: a current plus three per cent of the wind | noun | `WeightedSum` (model) | an oil spill | `WeightedSum`, windage, a gradient with respect to $\beta$ | new |
| 2.3 | A wind on its own clock | adverb | — | a gas plume | a time shift, single precision far from the epoch | new ⚒ |
| 2.4 | Coasts: a velocity extended onto land, and particles that stop | noun | — | an oil spill | extension onto land, a slip coefficient, particles on land | new ⚒ |

(gf-part-2)=
## Part II · Moving them

*How does each kind of particle move, and how much does where it ends up depend on where it started?*

**What it is.** Chapter 3 runs the one loop of tracerax with a deterministic step, forward and backward in time. Chapter 4 moves particles on the sphere. Chapter 5 adds the turbulence of the atmospheric boundary layer with a Langevin step and reflecting walls. Chapter 6 adds the diffusion of the sea surface with a random displacement. Chapter 7 gives a floating object its own inertia. Chapter 8 differentiates a whole run.

**The essence.** Every kind of motion is a step that moves each particle over its own duration; one loop runs any step forward or backward, and the step decides the physics.

**Objectives.** By the end of the part you can:

- run particles forward and backward with the right step for the physics;
- move them on the sphere across the date line and the poles;
- keep a well-mixed cloud well mixed, in the air and at the sea surface;
- take the gradient of where particles end up with respect to where and how they started.

(gf-ch3)=
### 3 · Following the current

**Level 2 · verb.** Carry the particles along.

**ELI5.** To follow a piece of oil, you look at the current where it is, move it a little in that direction, look again, move it again, and so on, every few minutes. Run the same rule backwards and you can find where a piece of water came from. A careful way of taking each small move matters: look only at the start of each move and the piece drifts off course; look at a few points along the move and it stays on.

**What it is.** The first notebook runs the spill forward through the gyre with a Runge–Kutta step: one loop for every particle, the trajectory saved every few steps, and particles that leave the domain switched off where they are. The second runs backward from a point, to find where its water was a week earlier. The third releases particles in the middle of a step, which the loop handles exactly, and compares step sizes and Runge–Kutta orders against a fine reference.

**The essence.** The loop splits the run into steps and moves each particle over its own share of each step; a deterministic step is one explicit Runge–Kutta step, and a backward run undoes the steps of a forward one.

**Objectives.** By the end of the chapter you can:

- run particles forward and backward with a deterministic step;
- save trajectories, and switch off particles that leave the domain;
- choose a step size and an order from the error against a fine run.

**Symbols.** $\delta_{p,k}$ is how long particle $p$ moves in step $k$, $s_k$ the start of step $k$, and $a_{ij}$, $b_i$, $c_i$ the tableau of a Runge–Kutta method.

**Key equations**

- The motion: $\mathrm{d}\vect{x}_p / \mathrm{d}t = \vect{u}(t, \vect{x}_p)$
- One step of each particle's own length: $\delta_{p,k} = \mathrm{clip}(s_k + \Delta t_k - \max(s_k, r_p), 0, \Delta t_k)$, so a release inside a step is exact
- The Runge–Kutta stages: $\vect{k}_i = \vect{u}(t + c_i \delta, \vect{x} + \delta \sum_{j<i} a_{ij} \vect{k}_j)$, and $\vect{x} \leftarrow \vect{x} + \delta \sum_i b_i \vect{k}_i$

**Under the hood.** [`integrate`](xref:api#tracerax.advect.integrate), [`Deterministic`](xref:api#tracerax.advect.Deterministic), [`Box`](xref:api#tracerax.advect.Box) and [`Result`](xref:api#tracerax.advect.Result). The tableaux come from integrix and diffrax.

**Read more.** [Add it up](https://jejjohnson.github.io/integrix/tutorials/) on time stepping, and [van Sebille et al. (2018)](https://doi.org/10.1016/j.ocemod.2017.11.008).

**Where it breaks.** A backward run of a deterministic step undoes the forward run only where the flow is smooth at the scale of a step; in a strongly stretching flow, small errors grow along the way back and the particle returns somewhere else. A particle that crosses the edge of the data mid-step is evaluated outside it, and if the field is NaN there, its gradient is NaN too.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | One loop for every step: forward in time, the trajectory, the domain | verb | `integrate` (algorithm) | an oil spill | `integrate`, `Deterministic`, `save_every`, `Box`, `Result` | new |
| 3.2 ★ | Backward in time: where did this water come from? | adverb | `integrate` (algorithm) | a wind-driven gyre | a negative duration, where the water was a week ago | new |
| 3.3 | Releases inside a step, the step size and the order | adverb | `Deterministic` (model) | a wind-driven gyre | each particle's own duration, error against a fine run, RK orders | new |

(gf-ch4)=
### 4 · On the sphere

**Level 2 · adjective.** The same motion, on a round Earth.

**ELI5.** Maps of the Earth stretch near the poles and cut the world at a line in the Pacific. A piece of ice drifting near the North Pole, or a buoy crossing that line, confuses any rule that moves it on a flat map. Moving it on the globe itself, as an arrow from the centre of the Earth, has no edges and no stretch.

**What it is.** The first notebook moves particles across the date line and over the pole, stepping on unit vectors from the centre of the Earth and returning to longitude and latitude after each step. The second shows the price of single precision on the sphere: each return to longitude and latitude rounds by up to a metre, so steps must be long against a metre, and it compares single and double precision for a month of drift.

**The essence.** On the sphere a step works on unit vectors, which have no date line and no pole; in single precision each step must move a particle far more than the rounding of a coordinate.

**Objectives.** By the end of the chapter you can:

- move particles on the sphere across the date line and the poles;
- choose a step long enough for single precision, or switch to double.

**Symbols.** $\vect{r}$ is the unit vector of a position, $R$ the radius of the Earth, and $\hat{\vect{e}}_\lambda$, $\hat{\vect{e}}_\phi$ the unit vectors east and north.

**Key equations**

- A stage on the sphere: $\vect{k}_i = (u \hat{\vect{e}}_\lambda + v \hat{\vect{e}}_\phi)(t + c_i \delta, \vect{r} + \delta \sum_{j<i} a_{ij} \vect{k}_j) / R$
- Back onto the sphere: $\vect{r} \leftarrow \vect{r} / \Vert \vect{r} \Vert$

**Under the hood.** [`DeterministicSphere`](xref:api#tracerax.advect.DeterministicSphere), with the Earth's radius from a geophysix ellipsoid passed as `earth`.

**Read more.** [van Sebille et al. (2018)](https://doi.org/10.1016/j.ocemod.2017.11.008).

**Where it breaks.** In single precision a step that moves a particle only a few metres is lost in the rounding of longitude and latitude, and the rounding is biased the same way every step, so a slow drift is underestimated, and a very slow one does not move at all. Long steps or double precision fix it; short steps make it worse.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Across the date line and over the pole, on unit vectors | adverb | `DeterministicSphere` (model) | surface drifters | `DeterministicSphere`, unit vectors, `earth` | new |
| 4.2 | Single precision on the sphere: why the steps must be long | adverb | `DeterministicSphere` (model) | surface drifters | rounding per step, a bias that adds up, float64 | new |

(gf-ch5)=
### 5 · Turbulence in the boundary layer

**Level 2 · noun.** What the turbulence of the air adds to each step.

**ELI5.** Smoke from a chimney doesn't follow the wind in a straight line; gusts and swirls throw it up and down, and it spreads into a growing cloud. Each puff remembers its last gust for a little while, then gets a new one. Near the ground the gusts are weaker than higher up, and the smoke can't go through the ground or, often, through the lid of warm air above. Getting this right means a cloud that is evenly spread stays evenly spread.

**What it is.** The first notebook moves gas from a chimney with a Langevin step: each particle carries its turbulent velocity, which forgets itself over a Lagrangian time scale and is kicked at random, with a drift in the vertical that keeps a well-mixed cloud well mixed where the turbulence changes with height. The second reflects particles at the ground and at the top of the boundary layer, any number of times in one step, and checks that a uniform cloud stays uniform.

**The essence.** A Langevin step gives each particle a turbulent velocity with memory; the well-mixed condition fixes the drift that stops particles from piling up where turbulence is weak.

**Objectives.** By the end of the chapter you can:

- move particles with a Langevin step and a turbulence closure;
- reflect them at the ground and the top of the boundary layer;
- test a model with the well-mixed condition.

**Symbols.** $w'$ is the vertical turbulent velocity, $\sigma_w(z)$ its standard deviation and $\tau_L(z)$ its Lagrangian time scale; $h$ is the height of the boundary layer.

**Key equations**

- The vertical Langevin step: $\mathrm{d}w' = -\frac{w'}{\tau_L} \mathrm{d}t + \frac{1}{2} \frac{\partial \sigma_w^2}{\partial z} \left(1 + \frac{w'^2}{\sigma_w^2}\right) \mathrm{d}t + \sqrt{\frac{2 \sigma_w^2}{\tau_L}} \mathrm{d}W$
- Reflection between two walls of height $h$: with $r = z - z_{\mathrm{bottom}}$ and $m = \lfloor r / h \rfloor$, $z$ folds back into the layer and $w'$ changes sign when $m$ is odd

**Under the hood.** [`Langevin`](xref:api#tracerax.advect.Langevin) and [`langevin_step`](xref:api#tracerax.advect.langevin_step), the [`TurbulenceModel`](xref:api#tracerax.advect.TurbulenceModel) protocol, [`Walls`](xref:api#tracerax.advect.Walls) and [`with_turbulent_velocity`](xref:api#tracerax.particles.with_turbulent_velocity). Closures such as Hanna's come from plumax.

**Read more.** [Thomson (1987)](https://doi.org/10.1017/S0022112087001940) on the well-mixed condition, and [Wilson and Flesch (1993)](https://doi.org/10.1175/1520-0450(1993)032<1695:FBIRFD>2.0.CO;2) on walls that keep it.

**Where it breaks.** Reflection keeps a cloud well mixed only where the turbulence is uniform near the wall; where $\sigma_w$ changes sharply at the ground, perfect reflection piles particles up or empties the layer, and a step longer than $\tau_L$ near the ground makes it worse. The test is the one the second notebook runs: a uniform cloud must stay uniform.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | A Langevin step and the well-mixed condition | noun | `Langevin` (model) | a gas plume | `Langevin`, `TurbulenceModel`, $\sigma_w(z)$, $\tau_L(z)$, the drift term | new |
| 5.2 | Walls: the ground, the lid and any number of crossings | noun | `Walls` (structure) | a gas plume | `Walls`, folding, a uniform cloud that stays uniform | new |

(gf-ch6)=
### 6 · Diffusion at the sea surface

**Level 2 · noun.** What the eddies too small to see add to each step.

**ELI5.** A drop of ink in a stream is carried along and spreads out at the same time, because small swirls too small to see push each bit of ink a little at random. At the sea surface the swirls are stronger in some places than others. If you push each bit at random by more where the swirls are stronger, the ink drifts away from the strong places and gathers where they are weak, unless you also nudge it the right way.

**What it is.** The first notebook spreads the spill with a random displacement: each particle moves with the current plus a random step set by a diffusivity, plus the drift that keeps a uniform cloud uniform where the diffusivity varies. The second reads the diffusivity from a grid, as the current is read, and shows the cloud piling up in the weak-mixing regions when the drift term is left out.

**The essence.** A random displacement is diffusion seen by one particle; where the diffusivity varies, the drift term is what makes the particles' density obey the diffusion equation.

**Objectives.** By the end of the chapter you can:

- spread particles with a constant or a gridded diffusivity;
- explain and check the drift term.

**Symbols.** $K_i$ is the diffusivity along axis $i$ and $\xi$ standard normal noise.

**Key equations**

- The random displacement: $x_i \leftarrow x_i + (u_i + \partial K_i / \partial x_i) \Delta t + \sqrt{2 K_i \Delta t} \xi$
- The equation it solves for the density $\rho$: $\partial \rho / \partial t + \nabla \cdot (\vect{u} \rho) = \nabla \cdot (K \nabla \rho)$

**Under the hood.** [`RandomDisplacement`](xref:api#tracerax.advect.RandomDisplacement) and [`displacement_step`](xref:api#tracerax.advect.displacement_step), with [`ConstantDiffusivity`](xref:api#tracerax.advect.ConstantDiffusivity), [`GriddedDiffusivity`](xref:api#tracerax.advect.GriddedDiffusivity) and the [`Diffusivity`](xref:api#tracerax.advect.Diffusivity) protocol.

**Read more.** [Visser (1997)](https://doi.org/10.3354/meps158275) on the drift term and the particles that pile up without it.

**Where it breaks.** A diffusivity stands in for every motion smaller than the grid, so it depends on the grid: the same value is too much on a fine grid that resolves the eddies and too little on a coarse one. A diffusivity read linearly from a grid has a derivative that jumps between cells, and the drift term jumps with it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | A random displacement, and the drift that keeps a cloud uniform | noun | `RandomDisplacement` (model) | an oil spill | `RandomDisplacement`, `ConstantDiffusivity`, the drift $\partial K / \partial x$ | new |
| 6.2 | A diffusivity read from a grid | noun | `GriddedDiffusivity` (model) | an oil spill | `GriddedDiffusivity`, a piled-up cloud without the drift | new |

(gf-ch7)=
### 7 · Objects with inertia

**Level 2 · noun.** Objects that don't quite follow the water.

**ELI5.** A raft of seaweed is not a drop of water. It is heavier and bigger than the water around it, so it lags behind when the current turns, slides outward in a swirl like a car going round a bend, and feels the wind. Over weeks, rafts collect in some places and not others, which is why beaches far apart get very different amounts of seaweed.

**What it is.** The first notebook moves sargassum rafts with the Maxey–Riley equation for buoyant objects at the sea surface: each raft has its own velocity, which relaxes towards the water's over a time scale and feels the rotation of the Earth and of the eddies, and rafts gather in some eddies and leave others. The second replaces the full equation by its slow manifold, a velocity without memory that the raft reaches after a time long against its relaxation time, and shows where the shortcut fails.

**The essence.** An object with inertia does not follow the water: its velocity relaxes towards a mix of the water's and the air's, plus terms from the flow's acceleration and rotation, and those terms gather objects in some eddies and expel them from others.

**Objectives.** By the end of the chapter you can:

- move buoyant objects with the Maxey–Riley step;
- use the slow-manifold velocity, and say when it is good enough.

**Symbols.** $\vect{v}_p$ is the object's velocity, $\vect{v}$ the water's, $\vect{v}_a$ the air's, $\alpha$ the share of the air, $\tau$ the inertial time scale, $R$ a buoyancy factor, $f$ the Coriolis parameter, $\omega$ the water's vorticity and $J$ the rotation by 90°.

**Key equations**

- The mix of water and air: $\vect{u} = (1 - \alpha) \vect{v} + \alpha \vect{v}_a$
- The Maxey–Riley equation at the surface: $\mathrm{d}\vect{v}_p / \mathrm{d}t = R \mathrm{D}\vect{v} / \mathrm{D}t + \vect{u} / \tau + R (f + \omega / 3) J \vect{v} - \vect{v}_p / \tau - (f + R \omega / 3) J \vect{v}_p$
- The slow manifold, to first order in $\tau$: $\vect{v}_p \approx \vect{u} + \tau (R \mathrm{D}\vect{v} / \mathrm{D}t + R (f + \omega / 3) J \vect{v} - \mathrm{D}\vect{u} / \mathrm{D}t - (f + R \omega / 3) J \vect{u})$

**Under the hood.** [`Inertial`](xref:api#tracerax.advect.Inertial) and [`SlowManifold`](xref:api#tracerax.advect.SlowManifold); the water's velocity must be read with a scheme whose gradient is continuous, such as functax's cubic interpolation, because its derivatives enter.

**Read more.** [Maxey and Riley (1983)](https://doi.org/10.1063/1.864230) for the equation, and [Beron-Vera et al. (2019)](https://doi.org/10.1063/1.5110731) for its form at the sea surface.

**Where it breaks.** The slow manifold holds only after a time long against $\tau$ and while $\tau$ is small against the time scales of the flow; a raft released into a fast-changing flow, or a large object with a long $\tau$, is not on the manifold and the shortcut moves it wrongly. The equation also needs the water's acceleration and vorticity, so a velocity read linearly, whose derivatives jump at cell edges, gives an object that jolts at every edge.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Sargassum rafts: the Maxey–Riley step for buoyant objects | noun | `Inertial` (model) | sargassum rafts | `Inertial`, $\tau$, buoyancy, clustering in eddies | new |
| 7.2 | The slow manifold: inertia without memory, and where it fails | adverb | `SlowManifold` (model) | sargassum rafts | `SlowManifold`, the order in $\tau$, cubic reads | new |

(gf-ch8)=
### 8 · Gradients through a run

**Level 2 · verb.** Differentiate the run.

**ELI5.** If the spill had started a kilometre further north, or the wind had pushed the oil a little harder, where would it have landed? You could run the forecast again for every small change, but the computer can work out, in one go, how much each starting choice moves the landing point. Turned around, the same trick finds where a piece of debris must have started to end up where it was found.

**What it is.** The first notebook differentiates the end positions of a run with respect to the release point and the windage coefficient, in forward and reverse mode, and checks the result against small changes. The second solves a backward problem: given where debris was found, it searches for the release point and time that best explain it, with gradients through the whole run and a choice of how much of the run to store for the reverse pass.

**The essence.** A tracerax run is a JAX function of its inputs, so the gradient of where particles end up with respect to where and how they started comes from the run itself; reverse mode needs memory for the steps it stores, and the adjoint decides how many.

**Objectives.** By the end of the chapter you can:

- differentiate end positions with respect to the release and the forcing;
- choose between storing, checkpointing and truncating a run for reverse mode;
- solve a small source-finding problem with gradients.

**Symbols.** $\vect{x}_0$ is a release point, $J$ a misfit between modelled and found positions and $\nabla \Phi$ the Jacobian of the flow map.

**Key equations**

- The sensitivity of an end position: $\partial \vect{x}(t_1) / \partial \vect{x}_0 = \nabla \Phi_{t_0}^{t_1}(\vect{x}_0)$
- The misfit of a source: $J(\vect{x}_0) = \sum_q \Vert \Phi_{t_0}^{t_q}(\vect{x}_0) - \vect{x}^{\mathrm{obs}}_q \Vert^2$, minimised over $\vect{x}_0$

**Under the hood.** [`integrate`](xref:api#tracerax.advect.integrate) with `adjoint` set to integrix's checkpointed or truncated adjoint, under `jax.grad` or `jax.jacfwd`; argminax minimises the misfit.

**Read more.** [The bottom of the valley](https://jejjohnson.github.io/argminax/tutorials/) on the minimisation.

**Where it breaks.** Through a chaotic flow the gradient of an end position grows exponentially with the length of the run, so the misfit of a long backward search has many narrow valleys and a gradient method finds the nearest, not the best. A particle that leaves the domain is frozen where it left, but its position still depends on its start through that exit point, so its gradient is not zero; it no longer feels the flow, though, so later observations pull the source along the edge rather than through the flow, and a search can be drawn there.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | How far the landing point moves when the release or the windage moves | verb | `integrate` (algorithm) | an oil spill | `jax.jacfwd`, `jax.grad`, a check against small changes | new |
| 8.2 | Find the source: a backward problem solved with gradients | verb | `integrate` (algorithm) | an oil spill | a misfit, `adjoint`, checkpointed and truncated runs | new |

(gf-part-3)=
## Part III · Counting them

*How much of it is here, and how long does it stay?*

**What it is.** Chapter 9 deposits particles into cells and turns them into a concentration, a noise you can estimate, and a column. Chapter 10 sums the time particles spend in each cell during the run without storing their paths, and builds a steady concentration from one puff. Chapter 11 runs particles backward from a satellite pixel to find which surface cells it is sensitive to.

**The essence.** A concentration is the mass of the particles in a cell divided by its volume; a residence time is the time they spend there, summed during the run, and both keep every gram inside the cells.

**Objectives.** By the end of the part you can:

- turn particles into a concentration map, and say how noisy it is;
- sum residence times during a run, and get a steady plume from one puff;
- build a surface footprint from a backward run.

(gf-ch9)=
### 9 · From particles to concentrations

**Level 2 · verb.** Count the particles into cells.

**ELI5.** Lay a grid of squares over the sea and count the pieces of oil in each square, weighted by how much oil each piece carries; divide by the size of the square and you have how thick the oil is there. With few pieces, the count jumps from square to square by chance, so you need enough pieces, or a gentler way of sharing each piece between neighbouring squares. A satellite looking down sees the total from top to bottom, not each layer.

**What it is.** The first notebook deposits the spill into cells and turns the deposit into a concentration, with every gram inside the edges kept. The second compares a histogram, which puts each particle in one cell, with cloud-in-cell, which shares it between neighbours, and measures how the noise falls with the number of particles. The third sums a three-dimensional plume over height into the column a satellite sees.

**The essence.** A deposit is the transpose of reading a grid at the particles, so it keeps the whole mass; its noise falls as one over the square root of the particles per cell.

**Objectives.** By the end of the chapter you can:

- deposit particles into cells and compute a concentration that conserves mass;
- choose between a histogram and cloud-in-cell, and estimate the noise;
- turn a concentration into a column.

**Symbols.** $m_p$ is the mass of particle $p$, $V_j$ the volume of cell $j$, $n_j$ the number of particles in cell $j$, $H$ the matrix that reads the cells at the particles and $\vect{d}$ the mass deposited in each cell.

**Key equations**

- The concentration: $c_j = \frac{1}{V_j} \sum_p m_p \mathbb{I}[\vect{x}_p \in j]$
- A deposit as the transpose of a read: $\vect{d} = H^\top \vect{m}$ and $c_j = d_j / V_j$, so $\sum_j c_j V_j = \sum_{p \text{ inside}} m_p$
- The relative noise of a count: $\sqrt{\mathrm{Var}(c_j)} / c_j \approx 1 / \sqrt{n_j}$

**Under the hood.** [`Cells`](xref:api#tracerax.bin.Cells), [`deposit`](xref:api#tracerax.bin.deposit) with `kind="nearest"` or `"linear"`, [`concentration`](xref:api#tracerax.bin.concentration) and [`column`](xref:api#tracerax.bin.column); the deposit is a functax binning plan.

**Read more.** [Stohl et al. (2005)](https://doi.org/10.5194/acp-5-2461-2005) on a particle dispersion model's concentrations.

**Where it breaks.** A concentration from particles is noisy where it matters most, at the thin edges of a plume, and refining the grid makes each cell's count smaller and the noise larger. A cell size and a particle count are chosen together, and a smooth-looking map from few particles is usually a map from cells too coarse to see the plume's shape.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Cells, deposits and a concentration map | verb | `concentration` (primitive) | an oil spill | `Cells`, `deposit`, `concentration`, mass kept at the walls | new |
| 9.2 | How many particles: counting noise and cloud-in-cell | adverb | `deposit` (primitive) | an oil spill | `"nearest"` and `"linear"`, noise against $N$ | new |
| 9.3 | Columns: from a cloud in three dimensions to what a satellite sees | verb | `column` (primitive) | a gas plume | `column`, a vertical sum | new |

(gf-ch10)=
### 10 · Sums without trajectories

**Level 2 · verb.** Count during the run, without keeping the paths.

**ELI5.** To know how long water stays in each part of a bay, you could write down where every piece is at every minute and add it up afterwards, but that fills a library. Instead, each piece adds the minute it just spent to a running total for the square it is in, and you keep only the totals. A chimney that smokes all day is like many single puffs one after another, so one puff's totals tell you the whole day's smoke.

**What it is.** The first notebook sums the time particles spend in each cell during the run, so a run of a million steps stores one array of totals and no paths. The second turns one puff's residence into the steady concentration of a source that never stops. The third writes an accumulator of your own, such as the time each particle spends above a depth.

**The essence.** An accumulator sums a quantity over the run as it goes, so memory does not grow with the number of steps; a steady source is a superposition of puffs, so its concentration is one puff's residence times the rate.

**Objectives.** By the end of the chapter you can:

- sum residence times during a run;
- compute a steady concentration from one puff;
- write an accumulator for any sum over a run.

**Symbols.** $R_j$ is the residence time in cell $j$ [s] and $Q$ a source's rate [kg s⁻¹].

**Key equations**

- Residence: $R_j = \sum_p \sum_k \delta_{p,k} \mathbb{I}[\vect{x}_p(t_k) \in j]$
- A steady source from one puff of $N$ particles: $c_j = Q R_j / (N V_j)$

**Under the hood.** [`Residence`](xref:api#tracerax.bin.Residence) as the `accumulate` of [`integrate`](xref:api#tracerax.advect.integrate), [`steady_concentration`](xref:api#tracerax.bin.steady_concentration), and the [`Accumulator`](xref:api#tracerax.advect.Accumulator) protocol.

**Read more.** [Lin et al. (2003)](https://doi.org/10.1029/2002JD003161) on time-integrated particle sums in the atmosphere.

**Where it breaks.** A steady concentration from one puff needs a steady velocity and a run long enough for every particle to leave the cells; in a wind that turns during the day, the puff released at noon and the puff released at midnight go different ways, and one puff's residence describes neither.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | Residence in each cell, summed during the run | verb | `Residence` (structure) | a bay | `Residence`, `accumulate`, no trajectory stored | new |
| 10.2 | A continuous source from one puff | adverb | `steady_concentration` (primitive) | a gas plume | `steady_concentration`, puffs superposed | new |
| 10.3 | Your own accumulator | noun | `Accumulator` (structure) | a bay | the `Accumulator` protocol, `init` and `update` | new |

(gf-ch11)=
### 11 · Footprints

**Level 2 · noun phrase.** One pixel and all the ground it saw, held in one map.

**ELI5.** A satellite sees extra gas over one spot and you want to know where it came from. Instead of releasing particles from every possible source and waiting to see which reach the spot, you release them from the spot and run time backwards: wherever the backward particles linger near the ground is where a source would have been seen. That map of "where could it have come from" is the footprint.

**What it is.** The notebook runs particles backward from a satellite pixel through a turbulent boundary layer, sums the time they spend near the ground in each cell, and turns it into the pixel's sensitivity to a surface flux in each cell.

**The essence.** A footprint is the residence time of a backward run near the ground, divided by the air density and the depth of the surface layer: the sensitivity of a receptor to a flux at each surface cell.

**Objectives.** By the end of the chapter you can:

- run a backward Langevin run from a receptor;
- turn its residence near the ground into a footprint.

**Symbols.** $h_s$ is the depth of the surface layer and $\rho$ the density of the air.

**Key equations**

- The footprint: $F_j = \frac{1}{N \rho h_s} \sum_p \int \mathbb{I}[\vect{x}_p(t) \in j, z_p(t) < h_s] \mathrm{d}t$
- A receptor's enhancement from surface fluxes $\phi_j$: $\Delta c = \sum_j F_j \phi_j$

**Under the hood.** [`integrate`](xref:api#tracerax.advect.integrate) backward with [`Langevin`](xref:api#tracerax.advect.Langevin) and a [`Residence`](xref:api#tracerax.bin.Residence) restricted by `where` to the surface layer. plumax builds the footprint itself on these pieces.

**Read more.** [Lin et al. (2003)](https://doi.org/10.1029/2002JD003161) for the footprint, and [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/) for the inversions that use it.

**Where it breaks.** A backward Langevin run is the adjoint of the forward one only when the turbulence satisfies the well-mixed condition and the air density is accounted for; with a closure that violates it, the forward and backward answers to the same question disagree.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | A satellite pixel's surface footprint, from a backward run | noun phrase | `Residence` (structure) | a gas plume | a backward run, residence near the ground, sensitivity | new |

(gf-part-4)=
## Part IV · Where it goes

*Which places does the flow connect, where are its walls, and how good was the forecast?*

**What it is.** Chapter 12 labels regions and asks what fraction of the particles from one region end in, or ever visit, another, and how long they stay. Chapter 13 finds the barriers to transport as ridges of the finite-time Lyapunov exponent. Chapter 14 scores a simulated trajectory against an observed drifter and measures dispersion. Chapter 15 carries trajectories as labelled xarray data.

**The essence.** Where the flow takes things is a set of sums over particles (fractions, times, stretching rates, separations) and each one answers a different question about the same runs.

**Objectives.** By the end of the part you can:

- build connectivity matrices and residence times for regions;
- map transport barriers with forward and backward FTLE;
- score a drifter forecast and measure dispersion.

(gf-ch12)=
### 12 · Regions and connectivity

**Level 2 · noun phrase.** Who sends particles to whom, held in one matrix.

**ELI5.** Baby corals drift for days before they settle, and whether a damaged reef recovers depends on which other reefs send it babies. Release many pretend babies from every reef, let the currents carry them, and count how many from each reef arrive at each other reef. The table of counts says which reefs feed which, and which ones are on their own.

**What it is.** The first notebook labels reefs as regions on a grid of cells, releases larvae from each, and builds the connectivity matrix: the fraction of each reef's larvae that end on each reef. The second sums the time particles released in a bay spend in each region, and reads the bay's residence time from it. The third compares ending in a region with ever visiting it, which can differ by a lot for a reef that larvae pass over without stopping.

**The essence.** A connectivity matrix is the fraction of the particles of each region that end in each region; a residence time is the time they spend there, summed during the run.

**Objectives.** By the end of the chapter you can:

- label regions on cells and build a connectivity matrix;
- compute the residence time of a region;
- tell ending connectivity from visiting connectivity.

**Symbols.** $L(\vect{x})$ is the region label of a position, $N_i$ the number of particles that start in region $i$, and $\tau_{p,i}$ the time particle $p$ spends in region $i$.

**Key equations**

- Connectivity: $C_{ij} = \frac{1}{N_i} \sum_{p \in i} \mathbb{I}[L(\vect{x}_p(t_1)) = j]$
- Time in a region: $\tau_{p,i} = \sum_k \delta_{p,k} \mathbb{I}[L(\vect{x}_p(t_k)) = i]$
- Visiting connectivity: $C^{\mathrm{v}}_{ij} = \frac{1}{N_i} \sum_{p \in i} \mathbb{I}[\tau_{p,j} > 0]$, whose rows may sum to more than one

**Under the hood.** [`Regions`](xref:api#tracerax.analysis.Regions), [`connectivity`](xref:api#tracerax.analysis.connectivity), [`visited_connectivity`](xref:api#tracerax.analysis.visited_connectivity) and [`RegionTime`](xref:api#tracerax.analysis.RegionTime).

**Read more.** [Cowen and Sponaugle (2009)](https://doi.org/10.1146/annurev.marine.010908.163757) on larval dispersal and the connectivity of marine populations.

**Where it breaks.** Connectivity is piecewise constant in the positions, so it has no useful gradient: a small change to the currents moves no particle across a region's edge until it moves many, and the matrix jumps. A connectivity from one year of currents describes that year; reefs that are connected only in some years look isolated or linked depending on the year chosen.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | Larvae between reefs: the connectivity matrix | noun phrase | `connectivity` (primitive) | coral reefs | `Regions`, `connectivity`, rows and their sums | new |
| 12.2 ★ | Retention in a bay: the time spent in each region | noun | `RegionTime` (structure) | a bay | `RegionTime`, residence time of a region | new |
| 12.3 | Ending in a region, or ever visiting it | verb | `visited_connectivity` (primitive) | coral reefs | `visited_connectivity`, passing over a reef | new |

(gf-ch13)=
### 13 · Transport barriers

**Level 2 · noun.** The lines that water doesn't cross.

**ELI5.** Two leaves dropped side by side in a stream can stay together for a long way, or be torn apart in a moment, depending on where you drop them. The places where neighbours are torn apart fastest form lines in the water, and those lines act like invisible walls: things on one side stay on that side. Finding the walls tells you where a spill can and cannot go.

**What it is.** The first notebook computes the finite-time Lyapunov exponent on a grid of seeds in the gyre, with the gradient of the flow map from forward mode through the run, and draws its ridges, the barriers to transport. The second compares forward and backward exponents: forward ridges repel, backward ridges attract. The third computes the exponent on the sphere and over long windows, multiplying the Jacobians of shorter windows so nothing overflows.

**The essence.** The finite-time Lyapunov exponent is the rate at which neighbours separate along the direction that separates them most; its ridges are the lines that transport does not cross.

**Objectives.** By the end of the chapter you can:

- compute FTLE fields with forward-mode derivatives of the run;
- read forward and backward ridges as repelling and attracting barriers;
- compute FTLE on the sphere and over long windows.

**Symbols.** $\nabla \Phi$ is the Jacobian of the flow map, $\lambda_{\max}$ the largest eigenvalue of the Cauchy–Green tensor and $\Lambda$ the exponent.

**Key equations**

- The Cauchy–Green tensor: $C = \nabla \Phi^\top \nabla \Phi$
- The exponent: $\Lambda(\vect{x}_0) = \frac{1}{\vert T \vert} \ln \sqrt{\lambda_{\max}(C)}$
- Long windows: $\nabla \Phi_{t_0}^{t_n} = \nabla \Phi_{t_{n-1}}^{t_n} \dots \nabla \Phi_{t_0}^{t_1}$, renormalised after each product

**Under the hood.** [`ftle`](xref:api#tracerax.analysis.ftle) with `n_windows` and `earth`.

**Read more.** [Shadden et al. (2005)](https://doi.org/10.1016/j.physd.2005.10.007) on Lagrangian coherent structures from FTLE, and [Haller (2015)](https://doi.org/10.1146/annurev-fluid-010313-141322) on their theory.

**Where it breaks.** An FTLE ridge marks fast separation, which is not always a barrier: a strong shear along a jet gives a ridge that particles cross freely. The field also depends on the window, and a window shorter than the time it takes to cross an eddy shows ridges that a longer window would not.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | Ridges of the finite-time Lyapunov exponent: the walls the flow builds | noun | `ftle` (primitive) | a wind-driven gyre | `ftle`, forward mode, Cauchy–Green, ridges | new |
| 13.2 | Forward and backward: repelling and attracting ridges | adverb | `ftle` (primitive) | a wind-driven gyre | the sign of the duration, attracting and repelling lines | new |
| 13.3 | On the sphere, over long windows | adverb | `ftle` (primitive) | surface drifters | `earth`, `n_windows`, renormalised products | new |

(gf-ch14)=
### 14 · Scoring trajectories

**Level 2 · verb.** Compare a run with what was observed.

**ELI5.** To know whether a drift forecast is any good, you throw real buoys in the water, forecast where they will go, and see how far off you were. Being 10 km off after a day means more in a calm sea than in a fast current, so the error is compared with how far the buoy travelled. A cloud of buoys also spreads out over time, quickly at first and then more slowly, and the rate tells you what kind of mixing the sea is doing.

**What it is.** The first notebook compares a simulated trajectory with an observed drifter: the separation at each time, the normalised cumulative separation, and a skill score that is 1 for a perfect forecast and 0 for one beyond a tolerance. The second measures absolute and pair dispersion of a cloud of drifters, and reads the change from ballistic spreading at short times to diffusive spreading at long times.

**The essence.** A trajectory's error is judged against how far it travelled; dispersion grows as time squared while particles remember their velocity and as time once they have forgotten it.

**Objectives.** By the end of the chapter you can:

- score a simulated drifter against an observed one;
- compute absolute and pair dispersion, and read the ballistic and diffusive regimes.

**Symbols.** $d_t$ is the separation between the simulated and observed positions at time $t$, $l_t$ the length of the observed path up to $t$, and $T_L$ the Lagrangian integral time scale.

**Key equations**

- The normalised cumulative separation: $s = \sum_t d_t / \sum_t l_t$, and the skill $S = \max(0, 1 - s / n)$ for a tolerance $n$
- Absolute dispersion: $A^2(t) = \langle \Vert \vect{x}_p(t) - \vect{x}_p(0) \Vert^2 \rangle$, growing as $t^2$ for $t \ll T_L$ and as $t$ for $t \gg T_L$

**Under the hood.** diagnostix's trajectory scores: [`separation`](https://jejjohnson.github.io/diagnostix/reference/trajectories/#diagnostix.trajectories.separation), [`cumulative_separation`](https://jejjohnson.github.io/diagnostix/reference/trajectories/#diagnostix.trajectories.cumulative_separation), [`trajectory_skill`](https://jejjohnson.github.io/diagnostix/reference/trajectories/#diagnostix.trajectories.trajectory_skill), [`absolute_dispersion`](https://jejjohnson.github.io/diagnostix/reference/trajectories/#diagnostix.trajectories.absolute_dispersion) and [`pair_dispersion`](https://jejjohnson.github.io/diagnostix/reference/trajectories/#diagnostix.trajectories.pair_dispersion), on trajectories from [`integrate`](xref:api#tracerax.advect.integrate).

**Read more.** [Liu and Weisberg (2011)](https://doi.org/10.1029/2010JC006837) on the skill score, [Taylor (1922)](https://doi.org/10.1112/plms/s2-20.1.196) on the two regimes of dispersion, [LaCasce (2008)](https://doi.org/10.1016/j.pocean.2008.02.002) on statistics from drifters, and [More than one number](https://jejjohnson.github.io/diagnostix/tutorials/) for scores in general.

**Where it breaks.** The skill score depends on its tolerance and on the length of the comparison, so two published skills are comparable only with the same settings. A drifter forecast can score well because it moved little in a slow region, and a separation averaged over many drifters hides the few that went the wrong way, which are often the ones that mattered.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | A simulated drifter against an observed one: separation and skill | verb | `diagnostix.trajectories.trajectory_skill` (primitive) | surface drifters | `separation`, `cumulative_separation`, `trajectory_skill` | new |
| 14.2 | Absolute and pair dispersion: from ballistic to diffusive | verb | `diagnostix.trajectories.absolute_dispersion` (primitive) | surface drifters | `absolute_dispersion`, `pair_dispersion`, $T_L$ | new |

(gf-ch15)=
### 15 · Trajectories as labelled data

**Level 2 · noun phrase.** A run with its names, held in one dataset.

**ELI5.** A list of positions means little without saying which particle and which time each one is. Storing trajectories in a table with named sides (particle along one, time along the other) and the units written on it lets them be saved, plotted, compared with real buoys and handed to other tools without mistakes.

**What it is.** The notebook seeds and advects particles as operators on an xarray Dataset of velocities, and gets back a trajectory Dataset with dims of particle and time, coordinates and units, ready to compare with drifter data or to save.

**The essence.** A trajectory is labelled data with dims of particle and time; wrapping tracerax's arrays in that form lets the rest of the xarray stack read them.

**Objectives.** By the end of the chapter you can:

- seed and advect particles from an xarray velocity Dataset;
- get trajectories back as a labelled Dataset.

**Symbols.** None beyond the shared ones.

**Key equations**

- The trajectory Dataset: $\vect{x}(\mathrm{particle}, \mathrm{time})$, with the release time and mass of each particle as coordinates

**Under the hood.** The xrops operators `SeedParticles` and `AdvectParticles` that wrap tracerax and label what comes back are planned in [geotoolz#696](https://github.com/jejjohnson/geotoolz/issues/696) and not built.

**Read more.** [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer/) for xrops.

**Where it breaks.** Particles that are released late or leave the domain early have positions only for part of the run, so a rectangular particle-by-time Dataset is full of gaps that a careless mean treats as zeros or drops silently.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 | Particles and times as an xarray Dataset, seeded and advected as operators | noun phrase | — | surface drifters | dims of particle and time, xrops operators | new ⚒ |

(gf-part-5)=
## Part V · Capstones

*Can the pieces answer the questions people actually ask?*

**What it is.** Chapter 16 runs three whole studies: an oil-spill forecast over an ensemble of winds, with a concentration map and where the oil beaches; a reef network's connectivity over ten years of currents; and a search for the source of debris with backward runs and gradients.

**The essence.** A real Lagrangian question is an ensemble of runs, a sum over the particles, and an honest statement of how much the answer depends on what was uncertain.

**Objectives.** By the end of the part you can:

- assemble a full Lagrangian study from the pieces of this series;
- carry the uncertainty of the forcing into the answer with an ensemble.

(gf-ch16)=
### 16 · Capstones

**Level 1 · sentence.** The whole method, on three real questions.

**ELI5.** When a ship leaks oil, the coast guard needs to know within hours where it will come ashore, and the weather forecast itself is uncertain. When a reef is damaged, managers need to know which other reefs will reseed it, in a typical year and in a bad one. When debris washes up, investigators want to know where it went into the water. Each question is answered by many runs, not one.

**What it is.** The first notebook forecasts an oil spill over an ensemble of wind forecasts: leeway and diffusion for each member, a concentration map of the ensemble, and the chance that oil reaches each stretch of coast. The second builds the connectivity of a reef network over ten years of currents, one run per year, and reports which links hold every year and which only some. The third finds where debris entered the water from where it was found, with backward runs to narrow the search and gradients to refine it.

**The essence.** An ensemble of runs turns an uncertain forcing into a probability: of reaching a coast, of a reef being connected, of a source being here.

**Objectives.** By the end of the chapter you can:

- run an ensemble of forcings, and report probabilities instead of one path;
- build a connectivity over many years and separate robust links from occasional ones;
- combine backward runs and gradients to locate a source.

**Symbols.** $e$ is an ensemble member of $E$, and $P_k$ the probability that oil reaches stretch $k$ of coast.

**Key equations**

- The chance of beaching: $P_k = \frac{1}{E} \sum_{e} \mathbb{I}[\text{some particle of member } e \text{ stops on stretch } k]$
- Robust links: $C^{\min}_{ij} = \min_{\mathrm{year}} C_{ij}^{(\mathrm{year})}$, beside the mean

**Under the hood.** Everything in the series, with `jax.vmap` over ensemble members. Beaching needs coasts, the ⚒ of 2.4.

**Read more.** [Breivik and Allen (2008)](https://doi.org/10.1016/j.jmarsys.2007.02.010), [Cowen and Sponaugle (2009)](https://doi.org/10.1146/annurev.marine.010908.163757) and [van Sebille et al. (2018)](https://doi.org/10.1016/j.ocemod.2017.11.008).

**Where it breaks.** An ensemble covers only the uncertainty it was built from: an ensemble of winds with one current says nothing about the current's error, and a ten-year connectivity says nothing about a year unlike any of the ten. The probabilities are of the model, given its forcings, not of the sea.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | An oil spill: an ensemble of winds, a concentration and where it beaches | sentence | — | an oil spill | an ensemble of winds, `vmap`, the chance of beaching | new ⚒ |
| 16.2 ★ | A reef network: connectivity over ten years of currents | sentence | `connectivity` (primitive) | coral reefs | a run per year, robust and occasional links | new |
| 16.3 | Where did the debris come from: backward runs and a gradient search | sentence | `integrate` (algorithm) | surface drifters | backward runs, a misfit, a gradient search | new |

## What this page leaves out

Some subjects are close to this one and are taught elsewhere, or not yet.

- Semi-Lagrangian advection of fields, whose departure points are discarded after each step, belongs to integrix and the ocean models, not to tracerax.
- The ocean and atmosphere models that make the velocities are in [A planet in boxes](https://jejjohnson.github.io/sesmax/tutorials/), and plumes, footprints and source inversions in the atmosphere are carried further in [Follow the methane](https://jejjohnson.github.io/plumax/tutorials/).
- Turbulence closures, such as Hanna's profiles of $\sigma$ and $\tau_L$, are written in plumax; this series uses them as arguments.
- Particles that sink, rise, age, decay or grow (biology, oil weathering, sediment) are not in tracerax; a step that adds them is a new step on the same loop.
- Exact reflection at a coastline is not planned; coasts are handled by the extension onto land of 2.4.

(gf-build-list)=
## What has to be built first

Four notebooks carry a ⚒; one of them is on the core path. Each one has an issue.

| For | What is missing | Issue |
| --- | --- | --- |
| 2.3 | `time_shifted`, a velocity read on its own clock, so a run can start at zero with a wind whose times are far from it | [tracerax#62](https://github.com/jejjohnson/tracerax/issues/62) |
| 2.4, 16.1 | coasts: a velocity extended onto the land next to the sea with a slip coefficient, and a mask of the particles that stopped on land | [tracerax#96](https://github.com/jejjohnson/tracerax/issues/96) |
| 15.1 | xrops operators that seed and advect particles on xarray data and return a labelled trajectory Dataset | [geotoolz#696](https://github.com/jejjohnson/geotoolz/issues/696) |
