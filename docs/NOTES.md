# Notes

## Known biases and limits

**Step size.** With `relativistic = true` the drag is evaluated at the start of the step, which gives a bias of
first order in the step. See [Validation](validation.md#step-size).

**Midpoint drag.** `integrator_mode = 1` (GPU) has the larger bias. The half step that gives the midpoint energy has
no noise and can only lower the momentum, so the drag comes out too strong. In a uniform bath with 10⁶ quarks and
a statistical error of 0.14 %, the bias of ⟨p²⟩ is

| η_DΔt | mode 0 | mode 1 |
|---|---|---|
| 0.05 | −1.03 % | −1.74 % |
| 0.10 | −1.36 % | −3.49 % |
| 0.20 | −3.23 % | −6.53 % |
| 0.30 | −4.26 % | −9.19 % |

**Strong coupling.** For `DsT` → 0⁺ the step has to resolve the drag. At η Δt ≫ 1 each step redraws the momentum
at a fixed energy, and the mean energy is off by about 2 %.

**Boosts.** γ is regularised as 1/√(1 − v² + 1e-10). A boost to the rest frame and back changes a momentum by a
relative 1e-10/(1 − v²).

**Temperature-dependent `DsT`.** Negative values are refused for the scalar `DsT` only. With `DsT_linear` the value
can turn negative if `Tfo` is below −offset/slope (0.090 GeV for the defaults), and such cells have no drag and
no noise.

**Background.** Outside its table the background keeps the values at the edge. The engine warns when the run
leaves the time axis and when quarks finish outside the radial axis. A table with T ≤ 0 is refused.

**Drag table.** `eval_tau_n_spline` extrapolates outside its table and can return a negative time, which the kernels
read as no drag and no noise. The drivers stay inside the table.

**Snapshots.** If `save_interval` does not divide the evolution, the last steps are not in the history. The
returned times are the true ones, and a warning says what is missing.

**Sampling.** With `cartesian_spatial_sampling = true` a small medium in a large disc rejects most of the trials. The
sampler runs on one CPU thread.

**Elliptic flow.** `momentum_langevin = false` ignores `V2Evolutionn`, while the boosts apply it.

**GPU.** The history of N·(snapshots + 1) momenta stays on the device until the end of the run. With
`collision_mode = :none` and `position_diffusion = true` the GPU adds no diffusion noise, while the CPU does. At
T → 0 the relaxation-time collisions set the momentum to zero on the CPU and draw from the coldest column of the
table on the GPU.
