module Simulate

using ..Backends: AbstractBackend, CPUBackend, GPUBackend
using ..Utils
using ..SimulateCPU
using ..KappaLaws: KappaLaw

export simulate_ensemble_bulk

# `simulate_ensemble_bulk` dispatches on the backend. The CPU methods are defined here. The GPU methods are
# added by simulate_gpu_wrapper.jl from the Requires hook in __init__, after `using CUDA`.

"""
    simulate_ensemble_bulk(backend, r_grid, p_grid, density, T_field, v_field, (xgrid, tgrid); kwargs...)

Propagate `N_particles` heavy quarks from `initial_time` to `final_time` in steps `Δt` on the
tabulated background and return `(time_points, momenta, positions)`, where `momenta[k]` is the
`(momentum rows, N)` matrix at `time_points[k]` (likewise `positions`, `(dimensions, N)`).

Background: `T_field[i, j] = T(xgrid[i], tgrid[j])` in GeV, `v_field` the radial flow velocity
(c = 1). Both are interpolated bilinearly in `(r, τ)` and clamped to the table at its edges. A grid
`(xgrid, ygrid, tgrid)` with `T[x, y, t]` and a pair `(u^x, u^y)` of the same shape is a background
on the transverse plane.

Initial condition: `x_init`/`p_init` (`(2, N)` each, lab positions and local-rest-frame momenta;
the initial lab boost is applied inside) or, when absent, `N_particles` samples from
`density[p_index, r_index]` on `(r_grid, p_grid)` via `sample_particles_from_FONLL`
(`cartesian_spatial_sampling`, `antithetic_momenta`).

Keywords:
- `m`: quark mass [GeV]. `DsT`: the dimensionless `D_s·T`. The drag is the Einstein relation
  `1/η_D = tau_drag = m·DsT/T²`. The current time `tau_n_main3` follows from it (see `tau_drag`).
- `DsT_linear, DsT_slope, DsT_offset, Tfo`: `DsT(T) = slope·max(T, Tfo) + offset`.
  `DsT_quad, DsT_Tref`: `DsT(T) = DsT·(T/Tref)²`, a T-independent drag time.
- `dimensions`: 2 = transverse plane (x, y); 1 = radial mode (r, p_r).
  `momentum_dimensions = 3` with `dimensions = 2` adds a longitudinal `p_z` row, and
  `bjorken_redshift` then applies `dp_z/dτ = −p_z/τ` between kicks (needs `initial_time > 0`).
- `bjorken_frame`: where the redshift acts. `:lab` conserves the lab `p_⊥` under free streaming.
  `:lrf` (default, for reproducing earlier outputs) does not on a flowing background.
- `pz_init`: the p_z row at t0, `:thermal` (local Jüttner conditional, default) or `:comoving`
  (`p_z* = 0`, a quark produced at t = z = 0). See `append_pz`.
- `track_eta_s`: also integrate `dη_s/dτ = (1/τ)(p_z*/E*)` from 0 and return its history as a fourth
  element, which gives `y_lab = η_s + atanh(p_z*/E*)`. Changes no other output. Needs
  `momentum_dimensions = 3` and `initial_time > 0`.
- `relativistic`: `true` = Jüttner kinematics (drag `·m/E`, streaming `p/E`, Lorentz boosts);
  `false` = the exactly solvable Galilean process (drag `η_D`, streaming `p/m`, `p∥ ∓ m·v`).
- `proper_time_kicks`: kick over the particle's proper time `Δt·E*/E_lab`. Without it the stationary
  state on a flowing background is not the boosted Jüttner. Default `false`.
- `collision_mode`: `:langevin` (exact OU step), `:rta` (BGK re-draw from the local Jüttner with
  probability `1 − e^{−Δt/τ_n}`, τ_n the current time), or `:none` (free streaming: no drag, no
  noise, no frame change; the Bjorken redshift still applies).
- `momentum_langevin = false` or `DsT = 0`: the comoving limit, `p = m·γ·v` with every momentum row
  beyond the spatial ones set to zero. Negative `DsT` is refused.
- `position_diffusion`: extra overdamped `√(2D_sΔt)` kicks on the positions, in addition to the
  diffusion of the momentum dynamics. `reflecting_boundary`: reflect at `r = xgrid[end]`.
- `V2Evolutionn, psi2`: optional elliptic modulation `v → v(1 + 2v₂cos2(φ−Ψ₂))`.
- `save_interval`: snapshot cadence. If it does not divide the evolution, the trailing steps are not
  in the history, `time_points` holds the true times and a warning is issued.
- `adaptive_dt = true`: a variable, global step built from the background before the run
  (`adaptive_time_grid`): `η_D·h ≤ adaptive_drag_tol` in the hottest cell,
  `h·|∂τη_D| ≤ adaptive_bg_tol·η_max`, and `dt_min ≤ h ≤ dt_max`. `time_grid = [t_0, …, t_n]` passes
  the step boundaries in. With either, `Δt` is unused, snapshots land on
  `initial_time + k·save_interval` and on `final_time`, and `time_points` is a `Vector`.
- `kappa_law = KappaLaw(gL, gT)`: momentum diffusion that depends on |p*| and differs along
  (κ_L) and across (κ_T) the quark's rest-frame momentum, with the Itô drift that keeps the Jüttner
  stationary. `norm = :green_kubo` (default) scales it so that the Green–Kubo D_s is D_sT/T.
  Cartesian, relativistic, `:langevin` only, and not with `adaptive_dt` (pass `time_grid`). See
  kappa_law.jl.
- GPU only: `freezeout_capture`/`freezeout_interp` (returns a NamedTuple of the T = Tfo crossing
  instead of histories), `integrator_mode = 1` (drift-midpoint drag), `verbose`.

The CPU path is bit-reproducible under `Random.seed!`.
"""
function simulate_ensemble_bulk(
    backend::CPUBackend,
    r_grid_Langevin,
    p_grid_Langevin,
    heavy_quark_density,
    TemperatureEvolutionn,
    VelocityEvolutionn,
    SpaceTimeGrid;
    N_particles::Int = 10_000,
    Δt::Float64 = 0.001,
    initial_time::Float64 = 0.0,
    final_time::Float64 = 1.0,
    save_interval::Float64 = 0.1,
    m::Float64 = 1.0,
    DsT::Float64 = 0.2,
    DsT_linear::Bool = false,
    DsT_slope::Float64 = 1.765,
    DsT_offset::Float64 = -0.159,
    Tfo::Float64 = 0.156,
    DsT_quad::Bool = false,
    DsT_Tref::Float64 = 0.0,
    dimensions::Int = 3,
    cartesian_spatial_sampling::Union{Nothing,Bool} = nothing,
    antithetic_momenta::Bool = false,
    position_diffusion::Bool = false,
    momentum_langevin::Bool = true,
    reflecting_boundary::Bool = false,
    collision_mode::Symbol = :langevin,
    x_init::Union{Nothing, AbstractMatrix} = nothing,
    p_init::Union{Nothing, AbstractMatrix} = nothing,
    V2Evolutionn::Union{Nothing, AbstractMatrix} = nothing,
    psi2::Float64 = 0.0,
    integrator_mode::Int = 0,   # only 0 on the CPU
    # true: drag η_D·m/E (Jüttner equilibrium), streaming p/E, Lorentz boosts
    # false: drag η_D (Maxwell), streaming p/m, Galilean boosts p∥ ∓ m·v
    relativistic::Bool = true,
    momentum_dimensions::Int = 0,     # 0: = dimensions; 3 with dimensions = 2 adds p_z (utils.jl)
    bjorken_redshift::Bool = false,   # dp_z/dτ = −p_z/τ between kicks
    bjorken_frame::Symbol = :lrf,     # :lrf | :lab (conserves the lab p_⊥); see simulate_cpu.jl
    proper_time_kicks::Bool = false,  # kick over the proper time Δt·E*/E_lab (kernels_cpu.jl)
    pz_init::Symbol = :thermal,   # p_z row at t0: :thermal | :comoving (p_z* = 0); see append_pz
    track_eta_s::Bool = false,    # also return the η_s history; see kernel_accumulate_eta_s_cpu!
    verbose::Bool = false,        # no effect on the CPU
    adaptive_dt::Bool = false,    # variable step from the background (timegrid.jl); Δt unused
    adaptive_drag_tol::Float64 = 0.01,   # η_D·h ≤ this in the hottest cell
    adaptive_bg_tol::Float64 = 0.01,     # h·|∂τ η_D| ≤ this · η_max
    dt_min::Float64 = 1e-5,
    dt_max::Float64 = 0.1,
    time_grid::Union{Nothing, AbstractVector} = nothing,   # explicit step boundaries; Δt unused
    kappa_law::Union{Nothing, KappaLaw} = nothing,         # κ_L(p, T) ≠ κ_T(p, T); see KappaLaw
)
    integrator_mode == 0 ||
        error("simulate_ensemble_bulk(::CPUBackend): integrator_mode=$(integrator_mode) is not implemented on the CPU (only 0, the pre-point exact-OU step); the drift-midpoint variant (1) exists on the GPU path only.")
    (collision_mode == :langevin || collision_mode == :rta || collision_mode == :none) ||
        error("simulate_ensemble_bulk(::CPUBackend): collision_mode=$(collision_mode) is not supported (only :langevin, :rta and :none).")
    return simulate_ensemble_bulk_cpu(r_grid_Langevin,p_grid_Langevin,heavy_quark_density,
        TemperatureEvolutionn, VelocityEvolutionn, SpaceTimeGrid;
        N_particles = N_particles, Δt = Δt,
        initial_time = initial_time, final_time = final_time,
        save_interval = save_interval, m = m, DsT = DsT,
        DsT_linear = DsT_linear, DsT_slope = DsT_slope, DsT_offset = DsT_offset, Tfo = Tfo,
        DsT_quad = DsT_quad, DsT_Tref = DsT_Tref,
        dimensions = dimensions,
        cartesian_spatial_sampling = cartesian_spatial_sampling,
        antithetic_momenta = antithetic_momenta,
        position_diffusion = position_diffusion,
        momentum_langevin = momentum_langevin,
        reflecting_boundary = reflecting_boundary,
        collision_mode = collision_mode,
        x_init = x_init,
        p_init = p_init,
        V2Evolutionn = V2Evolutionn,
        psi2 = psi2,
        relativistic = relativistic,
        momentum_dimensions = momentum_dimensions,
        bjorken_redshift = bjorken_redshift,
        bjorken_frame = bjorken_frame,
        proper_time_kicks = proper_time_kicks,
        pz_init = pz_init,
        track_eta_s = track_eta_s,
        adaptive_dt = adaptive_dt,
        adaptive_drag_tol = adaptive_drag_tol,
        adaptive_bg_tol = adaptive_bg_tol,
        dt_min = dt_min,
        dt_max = dt_max,
        time_grid = time_grid,
        kappa_law = kappa_law,
    )
end

"""
    simulate_ensemble_bulk(::CPUBackend, T; N_particles, Δt, initial_time, final_time, save_interval, m, p0, DsT, initial_condition, dimensions)

Homogeneous box at temperature `T` without positions: momenta only, started from `"delta"`
(all |p| = p0, isotropic) or `"bimodal"`. Returns `(time_points, |p| snapshots)`. A toy path for
relaxation studies. Its force kernel uses a fixed `κ = 2.5 T³` and ignores `DsT`.
"""
function simulate_ensemble_bulk(
    backend::CPUBackend,
    T::Float64;
    N_particles::Int = 10_000,
    Δt::Float64 = 0.001,
    initial_time::Float64 = 0.0,
    final_time::Float64 = 1.0,
    save_interval::Float64 = 0.1,
    m::Float64 = 1.0,
    p0 = 1.0,
    DsT = 0.2,
    initial_condition = "delta",
    dimensions::Int = 3,
)
    return simulate_ensemble_bulk_cpu(
        T;
        N_particles = N_particles, Δt = Δt,
        initial_time = initial_time, final_time = final_time,
        save_interval = save_interval, m = m,dimensions = dimensions,initial_condition = initial_condition, p0 = p0
    )
end

# The GPU backend is attached when CUDA is loaded (Requires.jl) and is not precompiled.
# ENV["LIM_QUIET"] = "1" silences the load notice.
using Requires

function __init__()
    @require CUDA="052768ef-5323-5732-b1bb-66c8b64840ba" begin
        using CUDA
        include("simulate_gpu_wrapper.jl")
        get(ENV, "LIM_QUIET", "0") == "1" || @info "LangevInMedium: CUDA loaded, simulate_ensemble_bulk(GPUBackend(), …) is available."
    end
end

# Without CUDA the GPU methods do not exist. This catch-all gives a clear message instead of a MethodError;
# the GPU method is more specific and wins once CUDA is loaded.
function simulate_ensemble_bulk(backend::GPUBackend, args...; kwargs...)
    error("""
    simulate_ensemble_bulk(::GPUBackend, ...) was called, but GPU support is not loaded.

    The GPU path is attached at runtime by Requires.jl: run `using CUDA` before calling into
    LangevInMedium (CUDA.jl must be installed and `CUDA.functional()` must be true). On a machine
    without a usable GPU, pass `CPUBackend()` instead.
    """)
end

end # module Simulate
