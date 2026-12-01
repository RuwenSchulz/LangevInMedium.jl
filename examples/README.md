# Examples

```sh
julia --project=. examples/01_uniform_bath.jl
LIM_NOPLOT=1 julia --project=. examples/01_uniform_bath.jl     # numbers only
```

Each example prints its numbers and draws a figure, which needs `Plots` and `LaTeXStrings`. The backgrounds and
helper functions are in [example_common.jl](example_common.jl).

## [01 Uniform bath](01_uniform_bath.jl)

Quarks with $`p_x = 2.5`$ GeV in a box at $`T = 0.3`$ GeV. They reach the equilibrium $`\langle p^2 \rangle`$ and the Jüttner
distribution, their current decays with the slowest rate of the Fokker–Planck operator, and they diffuse with
$`D_s = D_sT/T`$.

<p align="center"><img src="figures/01_uniform_bath.png" alt="Uniform bath" width="88%"></p>

## [02 Expanding medium](02_expanding_medium.jl)

Charm in a medium that cools and expands, with a $`D_sT`$ that depends on the temperature. The spectrum at freeze-out
is softer than the initial one.

<p align="center"><img src="figures/02_expanding_medium.png" alt="Expanding medium" width="92%"></p>

## [03 Collision settings](03_four_limits.jl)

Five settings in a fluid that moves with half the speed of light. With collisions the quarks reach the boosted
Jüttner distribution. `DsT = 0` gives the momentum of the fluid without thermal width, and free streaming keeps the
initial momentum.

<p align="center"><img src="figures/03_four_limits.png" alt="Four limits" width="92%"></p>

## [04 Longitudinal momentum and rapidity](04_pz_and_rapidity.jl)

Two ways to fill the longitudinal momentum at the start, and the kernel that turns a production profile in $`\eta_s`$
into a rapidity spectrum.

<p align="center"><img src="figures/04_pz_and_rapidity.png" alt="Longitudinal momentum and rapidity" width="92%"></p>

## [05 Freeze-out on the GPU](05_gpu_freezeout.jl)

Each quark records its state when it leaves the hot region, so the memory does not grow with the number of
snapshots. The crossing is interpolated within the step.
