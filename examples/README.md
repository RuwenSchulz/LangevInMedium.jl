# Examples

Five runnable setups, smallest first. Each prints its measured numbers next to the closed form or the
expectation and writes a figure to `examples/figures/`.

```sh
julia --project=. examples/01_uniform_bath.jl
LIM_NOPLOT=1 julia --project=. examples/01_uniform_bath.jl   # numbers only
```

They share `example_common.jl`, which holds two background builders (`uniform_bath`,
`bjorken_fireball`), a FONLL-shaped initial density and a Jüttner sampler used as an independent
reference. It is not part of the package.

| | setup | what it shows |
|---|---|---|
| `01_uniform_bath.jl` | a box at fixed `T` without flow, all quarks at one initial momentum | ⟨p²⟩ relaxes to the Jüttner value, the ℓ=1 current decays at `(K₂/K₃)η_D`, the MSD slope is `2·d·D_s`, and the final `\|p\|` histogram follows the Jüttner. All of these have a closed form |
| `02_bjorken_fireball.jl` | a cooling, radially expanding medium, particles sampled from a FONLL-shaped density, `DsT_linear`, freeze-out read off the snapshots | the effect of the radial flow on the `p_T` spectrum and the freeze-out/initial ratio. From snapshots the freeze-out time is resolved to the save interval |
| `03_four_limits.jl` | Langevin, RTA, `DsT = 0`, `DsT → 0⁺` and `collision_mode = :none` on one background | three different weak-coupling limits. `DsT = 0` is comoving (`p = m·γ·v`, no thermal width), `DsT → 0⁺` is thermal comoving (`⟨p_x⟩` 23 % higher in this setup), and `:none` is free streaming |
| `04_pz_and_rapidity.jl` | `momentum_dimensions = 3`, both `pz_init` modes, the Bjorken redshift, `track_eta_s` | row 3 is `p_z* = m_T sinh(y − η_s)`, how fast the two initialisations converge, and the kernel `P(K)` in `dN/dy = ρ(η_s) ⊛ P(K)` |
| `05_gpu_freezeout.jl` | the GPU path with `freezeout_capture` | the memory scales with `N` (≈ 500× less than the full history here) and the crossing is resolved to `Δt`. The run does not stop at freeze-out. Without CUDA it runs on the CPU |

## Notes for your own runs

- `p_init` is a local-rest-frame momentum. The engine applies the lab boost at `t0`, which matters on a
  flowing background.
- `dimensions` sets the positions and `momentum_dimensions` the momenta. A run with 2-D momenta relaxes
  to the 2-D Jüttner, whose ℓ=1 rate differs from the 3-D `K₂/K₃·η_D` by 5–12 % over `z = 3.5–10`. The
  hydrodynamic coefficients are the 3-D ones, so use `dimensions = 2` with `momentum_dimensions = 3`.
- `D_sT` is the only transport coefficient. It fixes `τ_drag = m·D_sT/T²`, and `τ_n = τ_drag·K₃/K₂`
  follows. Building the drag from `tau_n_main3` makes `D_s` too large by 1.26–1.74×.
- Set `proper_time_kicks = true` on a flowing background. With kicks over the lab step `Δt` the
  stationary state is `f_J/(γ(1+v·v_r))` instead of the boosted Jüttner, which is a spurious inward
  diffusion current. The default is `false` so that older outputs reproduce.
- `η_DΔt ≈ 0.01` costs ≈ 0.1 % on `⟨p²⟩`, because the relativistic drag is evaluated at the start of the
  step. `bench/bench_accuracy.jl` gives the step size for a required accuracy.

## Related benchmarks

`bench/bench_semianalytic.jl` compares the engine with closed forms and plots the result.
`bench/bench_physics_gates.jl` is a pass/fail suite in physical units, and `bench/bench_accuracy.jl`
measures the error as a function of `Δt`.
