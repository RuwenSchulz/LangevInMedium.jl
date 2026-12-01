# Changelog

Entries marked *(changes outputs)* change the default dynamics or the meaning of a label. Outputs from
before and after such an entry are not comparable.

## Unreleased

### Added
- `kappa_law = KappaLaw(gL, gT)`: momentum diffusion that depends on |p*| and differs along (κ_L) and
  across (κ_T) the rest-frame momentum, on both backends. The operator is `∂_i[B_ij π ∂_j(f/π)]`, so the
  Jüttner distribution is stationary for any law. The Itô step carries the drift
  `λ = κ_L/(2TE) − κ_L'/(2p) − (d−1)(κ_L − κ_T)/(2p²)` and is integrated as an OU step with frozen
  coefficients. A law is a shape, κ_X = N(T)·(2T³/D_sT)·g_X(p, T). With `norm = :green_kubo` (default)
  the Green–Kubo D_s is D_sT/T, with `:rest` the drag at rest is fixed, with `:none` g is taken as given.
  Refused in radial mode, with `relativistic = false`, `:rta`, `:none`, the comoving limit, `adaptive_dt`
  and `integrator_mode = 1`. Runs without a law are unchanged. Test: `test/test_kappa_law.jl`.
- Variable time step: `adaptive_dt = true`, or `time_grid = [t_0, …, t_n]`, on both backends. The step is
  the same for all particles and is built before the run from the background and the transport parameters
  (`adaptive_time_grid`, exported), so it is the same on CPU and GPU and for every seed. Snapshots land on
  `initial_time + k·save_interval` and on `final_time`. The fixed-Δt path is bit-identical.
  Test: `test/test_adaptive_dt.jl`. Cost and accuracy: `bench/bench_adaptive.jl`.
- `bjorken_frame = :lab | :lrf`: where the Bjorken redshift acts. `:lrf` scales p_z on the rest-frame
  momenta between the two boosts. The boost back reads the reduced E*, so with transverse flow every step
  lowers the lab p_⊥ by `γ·v·δE*`, which free streaming conserves. In the fluid frame this is a spurious
  force `−u^r p_z²/(τE*)`, with a first-order diffusion current `−n D_s κ₂ u^r/τ`,
  κ₂ = ⟨p_x²p_z²/E²⟩/T² ≈ 0.9. `:lab` scales the lab momenta before the boost. `:lrf` stays the default so
  that earlier outputs reproduce; new runs should use `:lab`. Without flow the two agree.
  Test: `test/test_bjorken_frame.jl`.

### Changed
- README, documentation and figures rewritten. The reference moved from the README to `docs/`, and all figures
  share `examples/plot_style.jl`. The figures need `LaTeXStrings` in addition to `Plots`.
- Example 02 is now `02_expanding_medium.jl`. Examples 02, 04 and 05 use `bjorken_frame = :lab`, example 03 uses
  `proper_time_kicks = true`, and example 01 compares the current with the slowest rate of the Fokker–Planck
  operator in place of `1/τ_n`.
- Licence from MIT to Apache-2.0.
- Comments, docstrings and documentation rewritten. No change to the code apart from the wording of some
  warnings and error messages.

### Fixed
- `_snapshot_times` returned `range(t0, tf)` also when Δt does not divide `tf − t0`. The run then stops at
  the last whole step, and the time axis was stretched. It now returns the true times with a warning.
  Windows that divide are bit-identical.
- Five tests activated the parent folder's environment and one used `SpecialFunctions`, which is not a
  dependency, so `test/runtests.jl` failed in a plain clone.
- `test/bitid_production_paths.jl` could not fail, because its failure counter was local to a loop.
- Flow direction on a 2-D (x, y, τ) background. Two kernels took the flow to point along r̂, which is right
  on a radial table only. `proper_time_kicks` used `|v|·k·r̂` instead of `v⃗·k⃗` (CPU and GPU, OU and RTA), and
  the GPU kernel for the comoving limit wrote the momentum along r̂. Radial backgrounds are bit-identical.
  Test: `test/test_flow_direction2d.jl`.

## 0.2.4 — 2026-09-15

The dynamics are unchanged.

### Fixed
- The warning for a `save_interval` that does not divide the evolution had `maxlog = 1`, which counts per
  source line, so only the first affected run of a session issued it. It also names the requested final
  time and the last snapshot now.
- `bench_physics_gates.jl`: gates (a) and (b) lost their last save interval (12 % and half of the window).
  The window is now a multiple of the save interval. All 18 gates pass.
- `_to_cdf!` broke ties with an absolute `eps(Float64)`, which has no effect above a cumulative of ≈ 10³.
  Now `nextfloat`. The sampled moments did not change.

### Changed
- `bench_semianalytic.jl` (S5) plots the residual of each particle against its radius.
- `examples/01_uniform_bath.jl` shows the statistical floor of the ℓ=1 panel.
- The module docstring gave `η_eff` in place of `η_D`.

## 0.2.3 — 2026-09-02 *(changes outputs)*

Four of the ten `regression_corpus.jl` hashes were regenerated for the first two entries.

### Fixed
- *(changes outputs)* `sample_particles_from_FONLL` used `cumsum(w)·mean(diff(grid))`, a Riemann sum with
  one constant spacing. Now a cumulative trapezoid on the actual nodes. ⟨p⟩ against the exact value for a
  FONLL-like shape on [0, 10]:

  | p grid | before | after |
  |---|---|---|
  | uniform, 100 nodes | −3.14 % | −0.01 ± 0.05 % |
  | uniform, 300 nodes | −1.08 % | −0.08 ± 0.05 % |
  | uniform, 1200 nodes | −0.29 % | −0.09 ± 0.05 % |
  | log-spaced, 300 nodes | −44.6 % | −0.07 ± 0.05 % |

- *(changes outputs)* The RTA collision probability per step is `−expm1(−Δt·dil/τ_n)` instead of `Δt/τ_n`.
  The linear form made the rate too fast, by 5 % at Δt = 0.05 fm and 22 % at 0.2 fm (τ_n = 0.6 fm). Below
  0.1 % at Δt ≈ 10⁻³ fm.
- *(changes outputs)* `_step_count` replaces `floor(Int, (tf − t0)/Δt)`, which lost a step when the quotient
  fell a fraction of an ulp below an integer, and with it up to a whole save interval.
- The comoving limit left the p_z row at its initial value, so with `momentum_dimensions = 3` the particles
  moved 7 % slower than the fluid at v = 0.5. All rows beyond the spatial ones are now zero.
- `collision_mode = :none` is free streaming. Before, only a negative `DsT` gave it. `DsT = 0` is the
  comoving limit and `DsT → 0⁺` the thermal comoving limit.
- `m ≤ 0` and `DsT < 0` are refused. They used to give free streaming.
- Warnings when the run leaves the tabulated time axis and when particles finish outside the radial axis.

### Added
- `bench/bench_accuracy.jl`: the Δt bias, `|⟨p²⟩ bias| ≈ 12.0 %·(η_DΔt)^0.94`.
- `bench/bench_semianalytic.jl`: closed forms with plots (S1–S5).
- `examples/`: five runnable setups.

## 0.2.2 — 2026-09-01

The default dynamics are bit-identical to 0.2.1.

### Added
- `pz_init = :thermal | :comoving` (both backends). `:comoving` sets `p_z* = 0`: a quark produced at
  t = z = 0 arrives at τ₀ with η_s = y. On a Pb+Pb background the choice moves the freeze-out p_T spectrum
  by less than 1 %, dN/dy by 2 % and the rapidity kernel by 6 %.
- `track_eta_s` (both backends): integrates `dη_s/dτ = (1/τ)(p_z*/E*)` from 0 and returns the history as a
  fourth element.
- `test/test_pz_lab_rapidity.jl`: compares row 3 of the momenta, `p_z* = m_T sinh(y − η_s)`, with an
  independent integrator in Cartesian lab coordinates.

## 0.2.1 — 2026-08-31

The default dynamics are bit-identical to 0.2.0.

### Fixed
- `kernel_compute_all_forces_cpu!` and the RTA kernel no longer allocate per particle (2× faster).
- `randn!(ξ)` in place in the CPU drivers.
- `interpolate_2d_cuda` uses a binary search instead of a linear scan of the axes.
- Docstrings: the stationary variance is `MT` in the Galilean case and `T·E` in the relativistic one.

### Added
- `test/test_kernel_parity.jl`: CPU and GPU kernels on the same inputs and noise, per particle.
- `test/test_kernel_units.jl`, `test/test_gpu_only_paths.jl`, `test/test_time_convention.jl`.

### Known
- `eval_tau_n_spline` extrapolates outside its table, `integrator_mode = 1` has a larger bias than mode 0,
  and two CPU/GPU differences remain. See [`docs/NOTES.md`](docs/NOTES.md).

### Removed
- `sample_particles_from_density`, `sample_initial_particles_from_pdf!` and
  `sample_initial_particles_at_origin!`, which had no users. The second made every momentum component
  positive and placed a particle of radius r at r√2.

## 0.2.0 — 2026-08-22

The CPU default dynamics are bit-identical to 0.1.0.

### Fixed
- `interpolate_2d_cuda` extrapolated beyond the table, which gave T < 0 and NaN. It clamps now, as the CPU
  does.
- The GPU boosts did not clamp |v| < 1.
- GPU force kernel: `T ≥ 0` and the `T ≥ eps` floor of the position diffusion, as on the CPU.
- `time_points` were wrong when `save_interval` did not divide the evolution.
- `save_interval ≥` total time could crash. A run without any step is refused.
- The CPU method ignored `integrator_mode = 1` and unknown `collision_mode` values. Both are errors now.
- `simulate_ensemble_bulk(GPUBackend(), …)` without CUDA gives a clear message.
- `print_cuda_status()` runs only with `verbose = true`.

### Removed
- The general-coordinates backends `CPU_GCBackend` and `GPU_GCBackend`, three exports without a definition,
  and eleven unused dependencies.

### Added
- `test/regression_corpus.jl` with its baseline, the `bench/` suite, `LIM_FAST=1`, docstrings, README.

### Known
- The CPU and GPU kernels are separate implementations of the same algorithm.
- The GPU path is loaded through Requires.jl and is not precompiled.
- `freezeout_capture` returns a different shape than the histories.

## 0.1.0

- 2026-08-21 *(changes outputs)* `momentum_dimensions = 3` and `bjorken_redshift`: a longitudinal `p_z` on
  the 2-D transverse plane. `DsT_quad`, `DsT_Tref`. The defaults are bit-identical.
- 2026-08-16 *(changes outputs)* `relativistic = false` uses Galilean boosts (`p∥ ∓ m·v`). Before, Galilean
  runs used Lorentz boosts, which is inconsistent at O(T/M) on a flowing background.
- 2026-08-06 *(changes outputs)* `relativistic = false` streams with `p/m`. Before, it changed only the drag.
- 2026-08-03 *(changes outputs)* The RTA uses the current time `tau_n_main3` instead of the drag time.
- 2026-08-02 *(changes outputs)* The drag time is `tau_drag = m·DsT/T²` instead of `tau_n_main3`. Earlier
  outputs have `D_s` larger than the label by K₃/K₂ (1.26–1.74).
- 2026-07-16 ħc = 0.197327 GeV·fm (was 1/5.068), Jüttner inverse CDF, GPU freeze-out capture, GPU RTA.
