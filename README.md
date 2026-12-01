# LangevInMedium.jl

Langevin dynamics of heavy quarks in an expanding medium, on the CPU and the GPU.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22791006.svg)](https://doi.org/10.5281/zenodo.22791006)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![Julia](https://img.shields.io/badge/Julia-1.12-9558B2)](https://julialang.org)

<p align="center">
  <img src="docs/figures/expanding_medium.gif" alt="Charm quarks in an expanding medium and their transverse-momentum spectrum" width="100%">
</p>

Charm quarks start with a hard spectrum in a medium that cools and expands. The black circle is the
freeze-out temperature. The quarks inside it (blue) approach local equilibrium (black curve).

## How it works

The medium is a table of the temperature $`T(r,\tau)`$ and the flow velocity $`v(r,\tau)`$, for example from
a hydrodynamic simulation. In each time step every quark is boosted to the rest frame of the fluid,
receives drag and noise there, and is boosted back and moved.

<p align="center">
  <img src="docs/figures/step.svg" alt="One time step" width="92%">
</p>

```math
a = e^{-\eta\,\Delta t}, \qquad \sigma^2 = T E^*\,(1-a^2), \qquad \eta = \frac{m}{E^*}\,\eta_D, \qquad \eta_D = \frac{T^2}{m\,D_sT}
```

The only transport coefficient is the dimensionless $`D_sT`$. The equilibrium is the Jüttner distribution.
[The method page](docs/method.md) has the details.

## Install

```sh
git clone https://github.com/RuwenSchulz/LangevInMedium.jl.git
cd LangevInMedium.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

## Quick start

```julia
using LangevInMedium, Random

# the medium, T[i, j] at (r[i], τ[j]) in GeV, and the radial flow velocity v
r = collect(0.0:0.125:26.0)
τ = collect(0.4:0.05:10.4)
T = [max(0.05, 0.5 * (0.4/t)^(1/3) * exp(-x^2/32)) for x in r, t in τ]
v = [0.65 * tanh(x/4) * min(1, t/2) for x in r, t in τ]

# the initial quarks, density[i, j] at (p[i], x[j]) on uniform grids
x = collect(range(0, 20; length = 150))
p = collect(range(0, 10; length = 300))
density = [(1 + (q/2.1)^2)^(-3.1) * exp(-y^2/18) for q in p, y in x]

Random.seed!(1)
t, mom, pos = simulate_ensemble_bulk(CPUBackend(), x, p, density, T, v, (r, τ);
    N_particles = 10_000, Δt = 5e-3,
    initial_time = 0.4, final_time = 10.4, save_interval = 0.5,
    m = 1.5, DsT = 0.2,
    dimensions = 2, momentum_dimensions = 3,
    bjorken_redshift = true, bjorken_frame = :lab, proper_time_kicks = true)
```

`pos[k]` holds the transverse positions (2 × N) and `mom[k]` the momenta (3 × N) at time `t[k]`.

For the GPU, load `CUDA` and pass `GPUBackend()`. A step costs about 200 ns per quark on one CPU thread and
3 ns on an RTX 5070.

Three settings above are not the defaults, so that older runs can be reproduced. New runs should use them.

| setting | reason |
|---|---|
| `momentum_dimensions = 3` | $`D_s`$ and the relaxation time of the current refer to 3-D momenta |
| `bjorken_frame = :lab` | the longitudinal expansion must not change the transverse momentum |
| `proper_time_kicks = true` | the equilibrium in a moving fluid is then the boosted Jüttner distribution |

## Examples

| example | content |
|---|---|
| [01 uniform bath](examples/01_uniform_bath.jl) | relaxation in a box at constant temperature |
| [02 expanding medium](examples/02_expanding_medium.jl) | charm spectrum at freeze-out |
| [03 collision settings](examples/03_four_limits.jl) | Langevin, relaxation time, comoving and free streaming |
| [04 rapidity](examples/04_pz_and_rapidity.jl) | longitudinal momentum and rapidity spectrum |
| [05 GPU freeze-out](examples/05_gpu_freezeout.jl) | freeze-out captured during a GPU run |

```sh
julia --project=. examples/01_uniform_bath.jl
```

The figures are [on the examples page](examples/README.md). Drawing them needs `Plots` and `LaTeXStrings`.

## Checks

The engine is compared with closed forms. Here are 100 000 quarks in a uniform bath that all start with
$`p_x = 2.5`$ GeV. Blue points are the engine and black lines the expected result.

<p align="center">
  <img src="examples/figures/01_uniform_bath.png" alt="Comparison with closed forms in a uniform bath" width="88%">
</p>

[The validation page](docs/validation.md) has the other checks and the error from the step size.

## Documentation

| page | content |
|---|---|
| [Method](docs/method.md) | the step, the coefficients, the frames and the limits |
| [Keywords](docs/keywords.md) | all options of `simulate_ensemble_bulk` |
| [Validation](docs/validation.md) | checks, step size and tests |
| [Notes](docs/NOTES.md) | known biases and limits |
| [Changelog](CHANGELOG.md) | changes, including those that move results |

## Citation

Please cite the version you used. The DOI [10.5281/zenodo.22791006](https://doi.org/10.5281/zenodo.22791006)
resolves to the newest one, and version 0.2.4 is
[10.5281/zenodo.22791456](https://doi.org/10.5281/zenodo.22791456). GitHub's "Cite this repository" button uses
[CITATION.cff](CITATION.cff).

© 2026 Ruwen Schulz, [Apache License 2.0](LICENSE).
