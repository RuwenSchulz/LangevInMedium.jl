# Notes

The history of these points is in [`CHANGELOG.md`](../CHANGELOG.md).

## Known biases and limits

- **Drag at the start of the step.** With `relativistic = true`, `η_D·m/E` is evaluated at the start of the
  step. This gives an O(ηΔt) bias on ⟨p²⟩, ≈ −1.1 % at ηΔt = 0.08 and 0.05 % at ηΔt = 2.6·10⁻³
  (`bench/bench_accuracy.jl`). The Galilean propagator is exact at any Δt.
- **`integrator_mode = 1`** (GPU) has the larger bias. Uniform bath, N = 10⁶, ⟨p²⟩ against the 2-D Jüttner
  value, SEM 0.14 %:

  | ηΔt | mode 0 | mode 1 |
  |---|---|---|
  | 0.05 | −1.03 % | −1.74 % |
  | 0.10 | −1.36 % | −3.49 % |
  | 0.20 | −3.23 % | −6.53 % |
  | 0.30 | −4.26 % | −9.19 % |

  The half step `p_mid = e^{−η_eff Δt/2}·p` has no noise and can only lower |p|, so E_mid < E and the
  midpoint drag is always the larger one. In the stationary state the noise raises ⟨p²⟩ as much as the drag
  lowers it, and the correct midpoint energy is close to the initial one. `test_gpu_only_paths.jl` (F5)
  marks it with `@test_broken`.
- **`eval_tau_n_spline` extrapolates** outside its table and can return a negative time, which the kernels
  read as `η_D = κ = 0`. The drivers stay inside the table. A caller with a narrower spline has to clamp the
  query; see the docstring. `test_kernel_units.jl` (U2) marks it with `@test_broken`.
- **`DsT_linear`.** Negative values are refused for the scalar `DsT` only. With `DsT_linear = true` the
  value `slope·max(T, Tfo) + offset` can be negative if `Tfo` is lowered below `−offset/slope`
  (0.090 GeV for the defaults), and such a cell has no drag and no noise.
- **The boosts are regularised**, `γ = 1/√(1 − v² + 1e-10)`. γ is low by ≈ ½·1e-10/(1−v²), and a
  lab → rest frame → lab round trip contracts momenta by ≈ 1e-10/(1−v²), ≈ 9e-7 over 5800 steps at v = 0.6.
  The regularisation also limits γ to ≈ 1e5 (`test_kernel_units.jl`, U3b and U3c).
- **Two momentum rows** relax to the 2-D Jüttner distribution. For a comparison with 3-D hydrodynamic
  coefficients use `momentum_dimensions = 3`, or allow for the 5–12 % difference in λ₁.
- **`save_interval`** should divide the evolution. Otherwise the last steps are not in the history; the
  returned times are the true ones and a warning says what is missing.
- A background table with `T ≤ 0` anywhere is refused by the spline builder.
- The background is clamped outside its table. A warning is issued when the run leaves the time axis and
  when particles finish outside the radial axis.
- With `cartesian_spatial_sampling = true` the acceptance of the FONLL sampler is the fraction of the disc
  that the medium fills, a few per cent for Pb+Pb in a 20 fm disc. It runs on the host, single-threaded.
- `momentum_langevin = false` ignores `V2Evolutionn`, while the boosts apply it.
- **GPU.** The methods exist only after `using CUDA`. The history of `N·(saves+1)` momenta stays on the device
  until the end of the run. Differences from the CPU (`test_kernel_parity.jl`, D1): at T → 0 the RTA on the
  CPU sets the momentum to zero, and the GPU draws from the coldest column of its table. For Δt ≤ 0, which
  the drivers refuse, the noise differs. With `collision_mode = :none` and `position_diffusion = true` the
  GPU adds no diffusion noise.

## The weak-coupling limits

At `D_sT = 0` there is no noise and the particle carries the momentum of the fluid. At `D_sT → 0⁺` drag and
noise stay in balance and the particle keeps the width of the local Jüttner distribution. `:none` has no
collision term. `examples/03_four_limits.jl` runs all three. To reach `D_sT → 0⁺` numerically the step has to
resolve the drag: at `η_effΔt ≫ 1` the OU step is a Gaussian draw at fixed E, about 2 % off in ⟨E*⟩.

## Tests

`test_kernel_parity.jl` drives each CPU/GPU kernel pair with the same inputs and the same noise arrays and
compares them per particle at 1e-12 or tighter. The device uses FMA and the host does not, so any expression
with a multiply-add differs at the ulp level: the interpolant and the spline evaluator below one ulp in range,
the boosts by 1–2 ulps, the force kernel by ≈ 1.6e-14 relative.

`test/regression_corpus_baseline.txt` holds SHA-256 hashes of ten seeded CPU runs. A change that keeps the
default dynamics must reproduce every hash. Regenerate with `LIM_CORPUS_WRITE=1` only for a deliberate change
and record it in the changelog. The GPU half compares moments, and its ⟨p_x⟩ check fails in about one run in
twenty. `LIM_CORPUS_NOGPU=1` runs the CPU hashes only.
