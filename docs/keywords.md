# Keywords

```julia
t, mom, pos = simulate_ensemble_bulk(backend, r_grid, p_grid, density,
                                     T_field, v_field, (xgrid, tgrid); keywords...)
```

| argument | meaning |
|---|---|
| `backend` | `CPUBackend()`, or `GPUBackend()` after `using CUDA` |
| `density[i, j]` | initial phase-space density at `(p_grid[i], r_grid[j])`, on uniform grids |
| `T_field[i, j]` | temperature in GeV at `(xgrid[i], tgrid[j])` |
| `v_field[i, j]` | radial flow velocity in units of c |

A background on the transverse plane has a grid `(xgrid, ygrid, tgrid)`, a table `T[x, y, t]` and a pair
`(u^x, u^y)` of tables. Times and lengths are in fm, momenta and masses in GeV.

The result is the list of times, the momenta `mom[k]` (momentum rows × N) and the positions `pos[k]`
(`dimensions` × N).

## Run

| keyword | default | meaning |
|---|---|---|
| `N_particles` | 10 000 | number of quarks |
| `initial_time`, `final_time` | 0, 1 | in fm |
| `Δt` | 0.001 | step |
| `save_interval` | 0.1 | time between snapshots, a divisor of the evolution time |
| `verbose` | false | device and memory at the start, GPU only |

## Initial quarks

| keyword | default | meaning |
|---|---|---|
| `x_init`, `p_init` | | positions and rest-frame momenta (2 × N) in place of the sampling from `density` |
| `cartesian_spatial_sampling` | true | rejection in the disc. `false` is the inverse CDF in r and is faster |
| `antithetic_momenta` | false | pairs (p, −p) |
| `pz_init` | `:thermal` | `:thermal` or `:comoving` (`p_z* = 0`) |

## Transport

| keyword | default | meaning |
|---|---|---|
| `m` | 1.0 | quark mass |
| `DsT` | 0.2 | the dimensionless $`D_sT`$ |
| `DsT_linear`, `DsT_slope`, `DsT_offset`, `Tfo` | false, 1.765, −0.159, 0.156 | $`D_sT = \mathrm{slope}\cdot\max(T, T_{\mathrm{fo}}) + \mathrm{offset}`$ |
| `DsT_quad`, `DsT_Tref` | false, 0 | $`D_sT\cdot(T/T_{\mathrm{ref}})^2`$ |
| `collision_mode` | `:langevin` | `:langevin`, `:rta` (relaxation time) or `:none` (free streaming) |
| `kappa_law` | | [momentum-dependent diffusion](method.md#momentum-dependent-diffusion) |
| `momentum_langevin` | true | false is the comoving limit $`p = m\gamma v`$ |
| `relativistic` | true | false is the Galilean process |
| `proper_time_kicks` | false | kicks over the proper time of the quark. **Use `true` in new runs** |
| `position_diffusion` | false | extra kicks $`\sqrt{2D_s\Delta t}`$ on the positions |

## Space and momentum

| keyword | default | meaning |
|---|---|---|
| `dimensions` | 3 | position components. **Pass 2** for the transverse plane, 1 for the radial mode |
| `momentum_dimensions` | 0 | 0 means `dimensions`. **Use 3** with `dimensions = 2` |
| `bjorken_redshift` | false | $`dp_z/d\tau = -p_z/\tau`$, needs 3 momentum rows and `initial_time > 0` |
| `bjorken_frame` | `:lrf` | frame of the redshift. **Use `:lab` in new runs** |
| `track_eta_s` | false | also return the history of $`\Delta\eta_s`$, as a fourth value |
| `reflecting_boundary` | false | reflect at `r = xgrid[end]` |
| `V2Evolutionn`, `psi2` | none, 0 | elliptic flow, $`v \to v\,(1 + 2v_2\cos 2(\varphi - \Psi_2))`$ |

## Variable step

| keyword | default | meaning |
|---|---|---|
| `adaptive_dt` | false | [variable step](method.md#variable-step), `Δt` is unused |
| `adaptive_drag_tol`, `adaptive_bg_tol` | 0.01, 0.01 | tolerances |
| `dt_min`, `dt_max` | 1e-5, 0.1 | bounds in fm |
| `time_grid` | | step boundaries of your own, which contain all snapshot times |

## GPU only

| keyword | default | meaning |
|---|---|---|
| `freezeout_capture` | false | return `(pos, mom, tau, flag)` at the crossing of `T = Tfo` in place of the histories |
| `freezeout_interp` | true | interpolate the crossing within the step |
| `integrator_mode` | 0 | 1 is a midpoint drag with a [larger bias](NOTES.md) |

## Homogeneous box

`simulate_ensemble_bulk(CPUBackend(), T; ...)` is a toy run of momenta in a box, with a fixed $`\kappa = 2.5\,T^3`$. It
ignores `DsT`.
