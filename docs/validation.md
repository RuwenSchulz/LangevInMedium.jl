# Validation

Markers are the engine and black lines are closed forms. The numbers are in [bench/results](../bench/results).

## Diffusion without relativity

With `relativistic = false` the quarks follow an Ornstein–Uhlenbeck process. The covariances of position and
momentum agree with it from free motion to diffusion, within 0.6 %.

```math
\sigma_{pp} = mT, \qquad \sigma_{xp} = \frac{T}{\eta}\,(1 - e^{-\eta t}), \qquad \sigma_{xx} = \frac{2T}{m\eta^2}\,(\eta t - 1 + e^{-\eta t})
```

<p align="center"><img src="../bench/results/figures/semianalytic_S1_ou_covariance.png" alt="Phase-space covariance" width="52%"></p>

## Equilibrium

The final momenta follow the Jüttner distribution with two and with three momentum components. A
Kolmogorov–Smirnov test with 200 000 quarks finds no difference at the 95 % level.

<p align="center"><img src="../bench/results/figures/semianalytic_S4_juttner_shape.png" alt="Equilibrium distribution" width="52%"></p>

## Relaxation-time collisions

A quark has not collided with probability $`e^{-t/\tau_n}`$ and is thermal after its first collision. All moments
then follow

```math
\langle g \rangle(t) = e^{-t/\tau_n}\,\langle g \rangle_0 + (1 - e^{-t/\tau_n})\,\langle g \rangle_{\mathrm{eq}} .
```

For $`\langle p^2 \rangle`$, four step sizes over a factor of 100 agree with it within 0.5 %.

<p align="center"><img src="../bench/results/figures/semianalytic_S2_bgk_moment_law.png" alt="Relaxation-time collisions" width="92%"></p>

## Longitudinal expansion

In free streaming $`p_z^*`$ falls as $`1/\tau`$, to rounding error. The positions converge to the closed form at
first order in the step.

<p align="center"><img src="../bench/results/figures/semianalytic_S3_free_streaming.png" alt="Free streaming in a Bjorken medium" width="92%"></p>

## Comoving limit

With `DsT = 0` each quark has $`p = m\gamma v`$ at its own radius. A snapshot pairs the momentum of one step with the
position after it, which leaves a deviation of first order in the step.

<p align="center"><img src="../bench/results/figures/semianalytic_S5_blastwave.png" alt="Comoving limit" width="92%"></p>

## Other checks

| quantity | expected | engine |
|---|---|---|
| diffusion coefficient from the mean-square displacement, $`m/T`$ = 3.3, 5.0, 9.6 | 1 | 0.998, 0.997, 0.998 |
| initial decay rate of the current in units of $`\eta_D`$, 3 momentum rows | 0.640 | 0.636 |
| the same with 2 momentum rows | 0.698 | 0.695 |
| fraction of quarks above 3 GeV after ten drag times | 0.00420 | 0.00423 |

## Step size

The drag uses the energy at the start of the step. This lowers $`\langle p^2 \rangle`$.

<p align="center"><img src="figures/step_size.png" alt="Bias from the step size" width="52%"></p>

At $`\eta_D\Delta t = 0.01`$ the bias is 0.16 % with three momentum rows. The Galilean process has none. $`D_s`$ is
unbiased within 1 % up to $`\eta_D\Delta t = 0.16`$. The script is `bench/bench_accuracy.jl`.

In an expanding medium the default variable step takes 1729 steps where $`\Delta t = 10^{-3}`$ fm takes 10 000. Both
differ from a run at $`2.5\cdot10^{-4}`$ fm by less than 0.15 %, which is the size of the statistical error. The same
holds for a constant step of the same cost (`bench/bench_adaptive.jl`).

## Tests

```sh
LIM_FAST=1 julia --project=. test/runtests.jl      # 30 s
julia --project=. test/runtests.jl                 # 10 min
julia --project=. test/regression_corpus.jl        # seeded runs, compared bit by bit
```

`test_kernel_parity.jl` gives the CPU and the GPU kernels the same inputs and the same noise and compares them
quark by quark, at a relative difference of 1e-12 or less. Whole runs agree in the ensemble, because the GPU has
its own random numbers.

`regression_corpus_baseline.txt` holds hashes of ten seeded CPU runs. A change that keeps the default dynamics has
to reproduce them. For a deliberate change, write new ones with `LIM_CORPUS_WRITE=1` and note it in the changelog.
The GPU part compares moments, and its check of $`\langle p_x \rangle`$ fails in about one run in twenty.
`LIM_CORPUS_NOGPU=1` skips it.

| benchmark | content |
|---|---|
| `bench_semianalytic.jl` | the closed forms and figures above |
| `bench_physics_gates.jl` | diffusion, equilibrium tail, current decay and step bias |
| `bench_accuracy.jl` | error as a function of the step |
| `bench_adaptive.jl` | variable step against constant steps |
| `bench_gpu_parity.jl` | CPU against GPU on four backgrounds |
| `bench_throughput.jl` | time per quark and step |
