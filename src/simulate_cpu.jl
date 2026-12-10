module SimulateCPU

using ProgressMeter
using Random: randn!
using ..KernelsCPU
using ..Utils
using ..Transport
using ..TimeGrid
using ..KappaLaws: KappaLaw, build_kappa_table

export simulate_ensemble_bulk_cpu, _snapshot_times, _step_count, _check_time_window,
       _warn_escaped_particles, _validate_transport_inputs, _variable_step_grid,
       _validate_kappa_law

"""
    _step_count(t0, tf, Δt) -> Int

Number of steps in `[t0, tf]`. `(tf − t0)/Δt` can land a fraction of an ulp below an integer
(`1.4 − 0.4 = 0.9999999999999999`), so a plain `floor` would lose a whole step and with it the last
save interval. The quotient is snapped up when it is within 64 ulps of the next integer (≈ 9·10⁻¹⁰ at
1.26·10⁵ steps), far below any shortfall a caller could mean.
"""
function _step_count(t0::Real, tf::Real, Δt::Real)
    q = (Float64(tf) - Float64(t0)) / Float64(Δt)
    isfinite(q) || return 0
    steps = floor(Int, q)
    if (steps + 1) - q <= 64 * eps(max(abs(q), 1.0))
        steps += 1
    end
    return steps
end

"""
    _check_time_window(t0, tf, tgrid)

Warn when the requested evolution leaves the tabulated time axis. The interpolation clamps to the
table, so beyond `tgrid[end]` the medium stays frozen at its last slice. This is a warning and not an
error, because a frozen medium can be what the caller wants.
"""
function _check_time_window(t0::Real, tf::Real, tgrid)
    lo = Float64(first(tgrid)); hi = Float64(last(tgrid))
    tol = 1e-9 * max(1.0, abs(hi - lo))
    if Float64(t0) < lo - tol || Float64(tf) > hi + tol
        @warn "simulate_ensemble_bulk: the requested window leaves the tabulated time axis; the background is frozen outside it" requested = (Float64(t0), Float64(tf)) tabulated = (lo, hi)
    end
    return nothing
end

"""
    _warn_escaped_particles(positions, xgrid)

Warn if particles finished outside the tabulated radial axis, where `T` and `v` keep their rim values.
One pass over the final positions. The warning has no `maxlog`, which would count per source line
and so report only the first of many runs in a session.
"""
function _warn_escaped_particles(positions::AbstractMatrix, xgrid)
    N = size(positions, 2)
    N == 0 && return nothing
    rmax = Float64(last(xgrid))
    rmax > 0 || return nothing
    cnt = 0; rmaxseen = 0.0
    @inbounds for i in 1:N
        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += Float64(positions[d, i])^2
        end
        r = sqrt(r2)
        r > rmax && (cnt += 1)
        r > rmaxseen && (rmaxseen = r)
    end
    if cnt > 0
        @warn "simulate_ensemble_bulk: particles finished outside the tabulated radial axis, where T and v keep their rim values" escaped = cnt of_N = N fraction = round(cnt / N; digits = 4) r_max_reached = round(rmaxseen; digits = 3) xgrid_end = rmax
    end
    return nothing
end

"""
    _validate_transport_inputs(m, DsT, T_field = nothing; DsT_linear = false, DsT_slope, DsT_offset, Tfo)

Refuse `m ≤ 0` and `DsT < 0`. For these `tau_drag` returns 0, which the kernels read as
`η_D = κ = 0`, so the run would free-stream. `DsT == 0` is allowed: it is the comoving limit
`p = m·γ·v`. Free streaming is `collision_mode = :none`.

With `DsT_linear = true` the D_sT used is `effective_DsT(T) = DsT_slope·max(T, Tfo) + DsT_offset`, which is
negative where max(T, Tfo) < −DsT_offset/DsT_slope (0.090 GeV for the defaults). Given the background's
temperature table, the run is refused if that happens in any of its cells, for the same reason. The law is
linear in max(T, Tfo), so its smallest value is at the coldest or the hottest finite cell.
"""
function _validate_transport_inputs(m::Real, DsT::Real, T_field = nothing; DsT_linear::Bool = false,
                                    DsT_slope::Real = 1.765, DsT_offset::Real = -0.159, Tfo::Real = 0.156)
    (isfinite(m) && m > 0) ||
        error("simulate_ensemble_bulk: m = $m is not a positive mass (tau_drag would return 0 and the run would stream freely).")
    (isfinite(DsT) && DsT >= 0) ||
        error("simulate_ensemble_bulk: DsT = $DsT is negative (tau_drag would return 0 and the run would stream freely). For free streaming pass collision_mode = :none; for the comoving limit pass DsT = 0.")
    if DsT_linear && T_field !== nothing && any(isfinite, T_field)
        Tlo, Thi = extrema(Iterators.filter(isfinite, T_field))
        law(T) = effective_DsT(T, DsT; DsT_linear = true, DsT_slope, DsT_offset, Tfo)
        lo, Tat = law(Tlo) <= law(Thi) ? (law(Tlo), Tlo) : (law(Thi), Thi)
        lo >= 0 ||
            error("simulate_ensemble_bulk: the linear D_sT(T) = $DsT_slope·max(T, $Tfo) + ($DsT_offset) is $lo < 0 at T = $Tat GeV on this background (tau_drag would return 0 and those cells would stream freely). Keep Tfo above −DsT_offset/DsT_slope = $(-DsT_offset / DsT_slope) GeV.")
    end
    return nothing
end

"""
    _validate_kappa_law(kappa_law; dimensions, relativistic, collision_mode, momentum_langevin, DsT,
                        adaptive_dt, integrator_mode)

Refuse the combinations in which a `kappa_law` would have no effect or no meaning. The law belongs to
the relativistic Langevin operator in the Cartesian rest frame. Radial mode has no transverse
direction, `relativistic = false` does not have the Jüttner as its stationary state, and `:rta`,
`:none` and the comoving limit have no Langevin step. `adaptive_dt` builds its grid from the
constant-κ drag (pass a `time_grid` instead). The GPU's `integrator_mode = 1` is not implemented.
"""
function _validate_kappa_law(kappa_law; dimensions, relativistic, collision_mode, momentum_langevin,
                             DsT, adaptive_dt, integrator_mode = 0)
    kappa_law === nothing && return nothing
    kappa_law isa KappaLaw || error("simulate_ensemble_bulk: kappa_law must be a KappaLaw, got $(typeof(kappa_law))")
    dimensions == 1 && error("simulate_ensemble_bulk: kappa_law needs the Cartesian path; radial mode (dimensions = 1) carries p_r only and has no transverse direction")
    relativistic || error("simulate_ensemble_bulk: kappa_law keeps the Jüttner stationary and needs relativistic = true")
    collision_mode === :langevin || error("simulate_ensemble_bulk: kappa_law modifies the Langevin step; collision_mode = $(collision_mode) would ignore it")
    (momentum_langevin && DsT > 0) || error("simulate_ensemble_bulk: kappa_law with the comoving limit (DsT = 0 or momentum_langevin = false) would be ignored")
    adaptive_dt && error("simulate_ensemble_bulk: adaptive_dt builds the step from the constant-κ drag and does not see a kappa_law; pass an explicit time_grid")
    integrator_mode == 0 || error("simulate_ensemble_bulk: kappa_law is implemented for integrator_mode = 0 only")
    return nothing
end

"""
    _snapshot_times(t0, tf, Δt, steps, save_every, num_saves)

Times of the `num_saves + 1` stored snapshots. Snapshot k is taken after step k·save_every, at
t0 + k·save_every·Δt. When the steps fill the window (steps divisible by save_every, and
steps·Δt = tf − t0 to 10⁻⁹ relative) this is `range(t0, tf, length)`. Otherwise the true times are
returned, with a warning that says what is missing: the last `steps − num_saves·save_every` steps,
or the time between the last step and tf. No `maxlog`, as in `_warn_escaped_particles`.
"""
function _snapshot_times(t0, tf, Δt, steps, save_every, num_saves)
    # The range is exact only if the steps also fill the window. If Δt does not divide tf − t0, the
    # run stops short of tf. The tolerance is far above the 64-ulp snap of `_step_count`.
    whole = abs(steps * Δt - (tf - t0)) <= 1e-9 * abs(tf - t0)
    if steps % save_every == 0 && whole
        return range(t0, tf, length = num_saves + 1)
    end
    last_snapshot = t0 + num_saves * save_every * Δt
    if steps % save_every == 0
        @warn "Δt does not divide final_time − initial_time: the run stops at the last whole step, short of final_time; time_points reflect the snapshots actually taken" requested_final_time = tf last_step_time = t0 + steps * Δt last_snapshot
    else
        dropped = steps - num_saves * save_every
        @warn "save_interval does not divide the evolution: the last $dropped step(s) ($(dropped * Δt) fm) are not in the returned history; time_points reflect the snapshots actually taken" requested_final_time = tf last_snapshot
    end
    return range(t0, last_snapshot, length = num_saves + 1)
end

"""
    _variable_step_grid(time_grid, adaptive_dt, T_field, tgrid; initial_time, final_time, save_interval, ...)
        -> (grid, save_steps) | (nothing, nothing)

The step boundaries and the steps after which to take a snapshot (timegrid.jl), or
`(nothing, nothing)` for a fixed Δt. Used by the CPU and the GPU driver.
"""
function _variable_step_grid(time_grid, adaptive_dt::Bool, T_field, tgrid;
                             initial_time, final_time, save_interval, m, DsT, drag_active::Bool,
                             adaptive_drag_tol, adaptive_bg_tol, dt_min, dt_max,
                             DsT_linear, DsT_slope, DsT_offset, Tfo, DsT_quad, DsT_Tref)
    if time_grid !== nothing
        adaptive_dt && error("simulate_ensemble_bulk: pass either time_grid or adaptive_dt = true")
        return Float64.(collect(time_grid)), check_time_grid(time_grid, initial_time, final_time, save_interval)
    end
    adaptive_dt || return nothing, nothing
    return adaptive_time_grid(T_field, tgrid; initial_time, final_time, save_interval, m, DsT,
        drag_tol = adaptive_drag_tol, bg_tol = adaptive_bg_tol, dt_min, dt_max, drag_active,
        DsT_linear, DsT_slope, DsT_offset, Tfo, DsT_quad, DsT_Tref)
end

function simulate_ensemble_bulk_cpu(
    r_grid_Langevin,p_grid_Langevin, heavy_quark_density,
    TemperatureEvolutionn, VelocityEvolutionn, SpaceTimeGrid;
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
    relativistic::Bool = true,
    # 0: momentum rows = `dimensions`. 3 with dimensions = 2 adds a longitudinal p_z (utils.jl).
    momentum_dimensions::Int = 0,
    # dp_z/dτ = −p_z/τ between kicks; needs momentum_dimensions = 3
    bjorken_redshift::Bool = false,
    # Where the Bjorken redshift acts. `:lrf` scales p_z after the boost to the rest frame. The boost
    # back then uses the reduced E*, so with transverse flow the lab p_⊥ falls by γ·v·δE* per step.
    # In the fluid frame this is a spurious force −u^r p_z²/(τE*), with a current −n D_s κ₂ u^r/τ,
    # κ₂ = ⟨p_x²p_z²/E²⟩/T² ≈ 0.9. `:lab` scales p_z on the lab momenta before the boost and conserves
    # the lab p_⊥, as free streaming does. Without flow the two agree. `:lrf` is the default so that
    # earlier outputs reproduce.
    bjorken_frame::Symbol = :lrf,
    # kick over the particle's proper time Δt* = Δt·E*/E_lab (kernels_cpu.jl)
    proper_time_kicks::Bool = false,
    # p_z row at t0: :thermal (local Jüttner conditional) or :comoving (p_z* = 0); see `append_pz`
    pz_init::Symbol = :thermal,
    # accumulate η_s (dη_s/dτ = (1/τ)(p_z*/E*)) and return its history as a fourth element. Nothing in
    # the dynamics reads it. Needs momentum_dimensions = 3 and initial_time > 0.
    track_eta_s::Bool = false,
    # Variable step. `adaptive_dt = true` builds the step boundaries from the background with
    # `adaptive_time_grid` (timegrid.jl); `time_grid` passes them in. `Δt` is then unused and the
    # snapshots land on t0 + k·save_interval and on final_time.
    adaptive_dt::Bool = false,
    adaptive_drag_tol::Float64 = 0.01,
    adaptive_bg_tol::Float64 = 0.01,
    dt_min::Float64 = 1e-5,
    dt_max::Float64 = 0.1,
    time_grid::Union{Nothing, AbstractVector} = nothing,
    # κ_L(p, T) ≠ κ_T(p, T) (kappa_law.jl); nothing: constant isotropic κ
    kappa_law::Union{Nothing, KappaLaw} = nothing)

    # --- input checks ---
    _validate_transport_inputs(m, DsT, TemperatureEvolutionn; DsT_linear, DsT_slope, DsT_offset, Tfo)
    bjorken_frame in (:lrf, :lab) || error("simulate_ensemble_bulk: bjorken_frame must be :lrf or :lab, got $(bjorken_frame)")
    _validate_kappa_law(kappa_law; dimensions, relativistic, collision_mode, momentum_langevin, DsT,
                        adaptive_dt = adaptive_dt && time_grid === nothing)
    # SpaceTimeGrid[end] is the time axis for both (x, t) and (x, y, t) grids
    _check_time_window(initial_time, final_time, SpaceTimeGrid[end])
    total_time = final_time - initial_time
    # `:none` is free streaming. `DsT = 0` and `momentum_langevin = false` are the comoving limit.
    free_stream = collision_mode === :none
    # grid === nothing: fixed Δt. Otherwise step k runs from grid[k] to grid[k+1] and the snapshots are
    # taken after the steps in save_steps (timegrid.jl).
    grid, save_steps = _variable_step_grid(time_grid, adaptive_dt, TemperatureEvolutionn,
        SpaceTimeGrid[end]; initial_time, final_time, save_interval, m, DsT,
        drag_active = momentum_langevin && DsT > 0.0 && !free_stream,
        adaptive_drag_tol, adaptive_bg_tol, dt_min, dt_max,
        DsT_linear, DsT_slope, DsT_offset, Tfo, DsT_quad, DsT_Tref)
    if grid === nothing
        steps = _step_count(initial_time, final_time, Δt)
        steps >= 1 || error("simulate_ensemble_bulk: final_time − initial_time = $total_time is shorter than Δt = $Δt (no step to take)")
        # With save_interval == total time, round(save/Δt) can exceed the number of steps, so clamp it
        # to take the last snapshot.
        save_every = min(round(Int, save_interval / Δt), steps)
        save_every >= 1 || error("simulate_ensemble_bulk: save_interval = $save_interval is shorter than Δt = $Δt")
        num_saves = div(steps, save_every)
        save_slot = Int[]
    else
        steps = length(grid) - 1
        save_every = 0
        num_saves = length(save_steps)
        save_slot = zeros(Int, steps)          # history index written after step k (0 = none)
        for (i, k) in enumerate(save_steps)
            save_slot[k] = i + 1
        end
    end

    # --- background geometry ---
    # It follows from the data. A 2-tuple (xgrid, tgrid) with a matrix T is a radial background. A
    # 3-tuple (xgrid, ygrid, tgrid) with a 3-D T and a (u^x, u^y) pair is a function of the transverse
    # plane. A 3-D table with a 2-tuple grid is a shape error.
    local xgrid, ygrid, tgrid, VxField, VyField
    if length(SpaceTimeGrid) == 3
        xgrid, ygrid, tgrid = SpaceTimeGrid
        ndims(TemperatureEvolutionn) == 3 || error(
            "simulate_ensemble_bulk: a 3-element SpaceTimeGrid selects the 2-D background, so the " *
            "temperature table must be T[x, y, t] (got ndims = $(ndims(TemperatureEvolutionn)))")
        (VelocityEvolutionn isa Union{Tuple,AbstractVector} && length(VelocityEvolutionn) == 2) || error(
            "simulate_ensemble_bulk: the 2-D background needs the flow as a vector, i.e. " *
            "(u_x, u_y) tables of size (nx, ny, nt); got $(typeof(VelocityEvolutionn))")
        VxField, VyField = VelocityEvolutionn
        V2Evolutionn === nothing || error(
            "simulate_ensemble_bulk: V2Evolution and a 2-D background both describe the azimuthal " *
            "anisotropy; pass only one of them")
        size(VxField) == size(TemperatureEvolutionn) == size(VyField) || error(
            "simulate_ensemble_bulk: T, u_x and u_y must share the table shape " *
            "$(size(TemperatureEvolutionn)) / $(size(VxField)) / $(size(VyField))")
        (length(xgrid), length(ygrid), length(tgrid)) == size(TemperatureEvolutionn) || error(
            "simulate_ensemble_bulk: grid lengths $((length(xgrid), length(ygrid), length(tgrid))) " *
            "do not match the table shape $(size(TemperatureEvolutionn))")
    else
        xgrid, tgrid = SpaceTimeGrid
        ygrid = nothing; VxField = nothing; VyField = nothing
    end
    # the 2-D background tables, passed to the kernels together
    bg2d = (; ygrid = ygrid, VxField = VxField, VyField = VyField)
    # The scalar flow table for proper_time_kicks. On a 2-D background the kernels take |v| from the
    # (u^x, u^y) pair instead.
    Vfield_scalar = ygrid === nothing ? VelocityEvolutionn : nothing

    # For dimensions == 1 the radial degree of freedom is sampled in Cartesian (x, y) and reduced to
    # r = √(x² + y²) and p_r = p·ê_r, which avoids small-r artefacts of sampling on the polar grid.
    do_cartesian_sampling = cartesian_spatial_sampling === nothing ? (dimensions == 1 || dimensions >= 2) : cartesian_spatial_sampling

    # Initial particles: x_init/p_init if given, otherwise sampled from the density matrix, optionally
    # with antithetic momentum pairs.
    if x_init !== nothing && p_init !== nothing
        x_matrix = Matrix{Float64}(x_init)
        p_matrix = Matrix{Float64}(p_init)
    elseif antithetic_momenta
        N_half = N_particles ÷ 2
        N_rem  = N_particles - 2 * N_half

        x_half, p_half = sample_particles_from_FONLL(r_grid_Langevin, p_grid_Langevin, heavy_quark_density, N_half;
            cartesian_spatial_sampling = do_cartesian_sampling)

        x_matrix = zeros(eltype(x_half), size(x_half, 1), N_particles)
        p_matrix = zeros(eltype(p_half), size(p_half, 1), N_particles)

        @inbounds for i in 1:N_half
            j1 = 2i - 1
            j2 = 2i
            x_matrix[:, j1] .= x_half[:, i]
            x_matrix[:, j2] .= x_half[:, i]
            p_matrix[:, j1] .= p_half[:, i]
            p_matrix[:, j2] .= -p_half[:, i]
        end

        if N_rem == 1
            x1, p1 = sample_particles_from_FONLL(r_grid_Langevin, p_grid_Langevin, heavy_quark_density, 1;
                cartesian_spatial_sampling = do_cartesian_sampling)
            x_matrix[:, end] .= x1[:, 1]
            p_matrix[:, end] .= p1[:, 1]
        end
    else
        x_matrix, p_matrix = sample_particles_from_FONLL(r_grid_Langevin, p_grid_Langevin, heavy_quark_density, N_particles;
            cartesian_spatial_sampling = do_cartesian_sampling)
    end

    if dimensions == 1
        radial_mode = true
    else
        radial_mode = false
    end

    if radial_mode
        # --- radial reduction ---
        r_samples = sqrt.(x_matrix[1, :].^2 .+ x_matrix[2, :].^2)

        # ê_r is undefined at r = 0, so use a random unit vector for very small r.
        dr0 = (length(r_grid_Langevin) >= 2) ? abs(float(r_grid_Langevin[2] - r_grid_Langevin[1])) : 0.0
        r_axis_eps = max(1e-12, 0.5 * dr0)

        ex = similar(r_samples)
        ey = similar(r_samples)
        is_regular = r_samples .> r_axis_eps

        @inbounds begin
            ex[is_regular] .= x_matrix[1, is_regular] ./ r_samples[is_regular]
            ey[is_regular] .= x_matrix[2, is_regular] ./ r_samples[is_regular]

            nsmall = count(.!is_regular)
            if nsmall > 0
                rx = randn(nsmall)
                ry = randn(nsmall)
                invn = 1.0 ./ (sqrt.(rx.^2 .+ ry.^2) .+ eps())
                ex[.!is_regular] .= rx .* invn
                ey[.!is_regular] .= ry .* invn
            end
        end

        # p_r = p⃗ · ê_r
        p_r_samples = ex .* p_matrix[1, :] .+ ey .* p_matrix[2, :]

        # shape (1, N)
        positions = reshape(r_samples, 1, :)
        momenta   = reshape(p_r_samples, 1, :)

    else
        # --- Cartesian mode ---
        positions = copy(x_matrix)
        momenta   = copy(p_matrix)
    end

    # --- momentum rows (p_z on the transverse plane) ---
    pdim = momentum_dimensions <= 0 ? dimensions : momentum_dimensions
    check_momentum_dims(dimensions, pdim, radial_mode, bjorken_redshift, initial_time;
                        pz_init = pz_init, track_eta_s = track_eta_s)
    if size(momenta, 1) < pdim
        # The sampled momenta are rest-frame momenta here (the lab boost follows below), so p_z is set
        # in the local rest frame; see `append_pz`.
        momenta = append_pz(pz_init, momenta, positions, m,
            ygrid === nothing ?
                (r -> interpolate_2d_cpu(xgrid, tgrid, TemperatureEvolutionn, r, initial_time)) :
                (r -> error("unreachable: T_of_xy is supplied on a 2-D background"));
            antithetic = antithetic_momenta && x_init === nothing,
            # on a 2-D background the local temperature depends on (x, y), not on r alone
            T_of_xy = ygrid === nothing ? nothing :
                ((x, y) -> interpolate_3d_cpu(xgrid, ygrid, tgrid, TemperatureEvolutionn,
                                              x, y, initial_time)))
    end
    size(momenta, 1) == pdim || error("momentum rows $(size(momenta, 1)) ≠ momentum_dimensions $pdim")

    momenta_history = zeros(Float64, pdim, N_particles, num_saves + 1)
    position_history = zeros(Float64, dimensions, N_particles, num_saves + 1)
    # η_s starts at 0: the run accumulates the change, and the production value η_s(τ0) enters
    # afterwards by convolution
    eta_s         = track_eta_s ? zeros(Float64, N_particles) : Float64[]
    eta_s_history = track_eta_s ? zeros(Float64, N_particles, num_saves + 1) : zeros(Float64, 0, 0)

    kernel_boost_to_lab_frame_cpu!(
    momenta, positions, xgrid, tgrid,
    VelocityEvolutionn, m, N_particles, 0, Δt, initial_time,radial_mode = radial_mode,
    V2Evolution = V2Evolutionn, psi2 = psi2, relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)

    momenta_history[:,:,1] .= momenta
    position_history[:, :, 1] .= positions

    # working buffers
    p_mags              = zeros(N_particles)
    p_units             = zeros(pdim, N_particles)
    ηD_vals             = zeros(N_particles)
    kL_vals             = zeros(N_particles)
    kT_vals             = zeros(N_particles)
    deterministic_terms = zeros(pdim, N_particles)
    stochastic_terms    = zeros(pdim, N_particles)
    ξ                   = randn(pdim, N_particles)
    random_directions   = randn(pdim, N_particles)

    norm_factors = sqrt.(sum(random_directions .^ 2, dims=1))
    random_directions ./= norm_factors

    # --- transport-time splines, needed for the Langevin and RTA steps ---
    tau_Tmin::Float64 = 0.0
    tau_invdT::Float64 = 1.0
    tau_vals = Float64[0.0, 0.0]
    # the RTA step uses the current time; see build_taun_current_spline
    taun_vals = Float64[0.0, 0.0]
    if momentum_langevin && DsT > 0.0 && !free_stream
        Tmin = max(float(minimum(TemperatureEvolutionn)), 0.0)
        Tmax = max(float(maximum(TemperatureEvolutionn)), Tmin + eps(Float64))
        tau_Tmin, tau_invdT, tau_vals = build_tau_drag_spline(m, DsT;
            Tmin = Tmin, Tmax = Tmax, nT = 1024,
            DsT_linear = DsT_linear,
            DsT_slope = DsT_slope,
            DsT_offset = DsT_offset,
            Tfo = Tfo,
            DsT_quad = DsT_quad,
            DsT_Tref = DsT_Tref)
        if collision_mode == :rta
            _, _, taun_vals = build_taun_current_spline(m, DsT;
                Tmin = Tmin, Tmax = Tmax, nT = 1024,
                DsT_linear = DsT_linear,
                DsT_slope = DsT_slope,
                DsT_offset = DsT_offset,
                Tfo = Tfo,
                DsT_quad = DsT_quad,
                DsT_Tref = DsT_Tref)
        end
    end
    # κ_L/κ_T table over the temperature range of the drag spline (kappa_law.jl)
    ktab = kappa_law === nothing ? nothing :
        build_kappa_table(kappa_law, m, pdim;
            Tmin = max(float(minimum(TemperatureEvolutionn)), 0.0),
            Tmax = float(maximum(TemperatureEvolutionn)))

    # --- time evolution ---
    @showprogress 10 "Running Langevin CPU simulation..." for step in 1:steps
        # Kernels read time as tk + kstep·h (end of step) or tk + (kstep − 1)·h (start of step).
        # Fixed Δt: (step, Δt, initial_time). Variable step: (1, t_{k+1} − t_k, t_k).
        if grid === nothing
            kstep = step; h = Δt; tk = initial_time
        else
            kstep = 1; tk = grid[step]; h = grid[step + 1] - grid[step]
        end

        # in place; not needed under `:none`
        free_stream || randn!(ξ)

        # 0. Bjorken redshift on the lab momenta (bjorken_frame = :lab)
        if bjorken_redshift && bjorken_frame === :lab
            kernel_bjorken_redshift_cpu!(momenta, 3, kstep, h, tk, N_particles)
        end

        # 1. Boost to the local rest frame. Under `:none` the lab momenta are constant and the boost pair
        # is skipped, since its γ regularisation would contract them by ≈ 1e-10 per step.
        if !free_stream
            kernel_boost_to_rest_frame_cpu!(
                momenta, positions, xgrid, tgrid,
                VelocityEvolutionn, m, N_particles, kstep, h, tk,radial_mode = radial_mode,
                V2Evolution = V2Evolutionn, psi2 = psi2, relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)
        end

        # 1b. Bjorken redshift of p_z in the rest frame (bjorken_frame = :lrf; see the keyword above).
        # It is the longitudinal free-streaming law, so it also applies under `:none`.
        if bjorken_redshift && bjorken_frame === :lrf
            kernel_bjorken_redshift_cpu!(momenta, 3, kstep, h, tk, N_particles)
        end

        if free_stream
            # the lab momenta are constant

        elseif !momentum_langevin || DsT == 0.0
            kernel_set_to_fluid_velocity_cpu!(
                momenta, positions,  xgrid, tgrid,
                VelocityEvolutionn, m, N_particles, kstep, h, tk,radial_mode = radial_mode,
                relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)
        elseif collision_mode == :rta
            # RTA/BGK: re-draw from the local Jüttner with probability 1 − e^{−Δt/τ_n}. τ_n is the
            # current time, so that the ℓ = 1 rate equals that of the OU process.
            kernel_rta_collision_cpu!(
                TemperatureEvolutionn, xgrid, tgrid,
                momenta, positions,
                h, m, N_particles, kstep, tk, DsT;
                tau_Tmin = tau_Tmin, tau_invdT = tau_invdT, tau_vals = taun_vals,
                dimensions = pdim, radial_mode = radial_mode,
                proper_time_kicks = proper_time_kicks, Vfield = Vfield_scalar, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)

            # back to the lab frame
            kernel_boost_to_lab_frame_cpu!(
                momenta, positions, xgrid, tgrid,
                VelocityEvolutionn, m, N_particles, kstep, h, tk,radial_mode = radial_mode,
                V2Evolution = V2Evolutionn, psi2 = psi2, relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)
        elseif ktab !== nothing
            # 2'. κ_L(p, T) ≠ κ_T(p, T)
            kernel_compute_forces_kappa_cpu!(
                TemperatureEvolutionn, xgrid, tgrid,
                momenta, positions,
                ξ, deterministic_terms, stochastic_terms,
                h, m, pdim, N_particles, kstep, tk;
                tau_Tmin = tau_Tmin, tau_invdT = tau_invdT, tau_vals = tau_vals, ktab = ktab,
                proper_time_kicks = proper_time_kicks,
                Vfield = Vfield_scalar, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)
            kernel_update_momenta_LRF_cpu!(
                momenta, deterministic_terms, stochastic_terms,
                h, pdim, N_particles)
            kernel_boost_to_lab_frame_cpu!(
                momenta, positions, xgrid, tgrid,
                VelocityEvolutionn, m, N_particles, kstep, h, tk,radial_mode = radial_mode,
                V2Evolution = V2Evolutionn, psi2 = psi2, relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)
        else

            # 2. drag and noise in the rest frame
            kernel_compute_all_forces_cpu!(
                TemperatureEvolutionn, xgrid, tgrid,
                momenta, positions, p_mags, p_units,
                ηD_vals, kL_vals, kT_vals,
                ξ, deterministic_terms, stochastic_terms,
                h, m, random_directions,
                pdim, N_particles, kstep, tk,DsT,
                tau_Tmin = tau_Tmin,
                tau_invdT = tau_invdT,
                tau_vals = tau_vals,
                radial_mode = radial_mode,
                relativistic = relativistic,
                proper_time_kicks = proper_time_kicks,
                Vfield = Vfield_scalar, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)

            # 3. momentum update
            kernel_update_momenta_LRF_cpu!(
                momenta, deterministic_terms, stochastic_terms,
                h, pdim, N_particles)

            # 4. back to the lab frame
            kernel_boost_to_lab_frame_cpu!(
                momenta, positions, xgrid, tgrid,
                VelocityEvolutionn, m, N_particles, kstep, h, tk,radial_mode = radial_mode,
                V2Evolution = V2Evolutionn, psi2 = psi2, relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField)
        end
        # 5. positions

        kernel_update_positions_cpu!(
                    positions, momenta, m, h, N_particles,kstep,tk,
                    xgrid,tgrid, TemperatureEvolutionn,DsT;
                    dimensions,
                    momentum_dimensions = pdim,
                    radial_mode = radial_mode,
                    position_diffusion = position_diffusion,
                    reflecting_boundary = reflecting_boundary,
                    relativistic = relativistic, ygrid = bg2d.ygrid, VxField = bg2d.VxField, VyField = bg2d.VyField
                )

        # 5b. space-time rapidity (see kernel_accumulate_eta_s_cpu!)
        if track_eta_s
            τa_eta = tk + (kstep - 1) * h
            if τa_eta > 0
                kernel_accumulate_eta_s_cpu!(eta_s, momenta, m, log((τa_eta + h) / τa_eta),
                                             N_particles, pdim)
            end
        end

        # NaN / Inf check
        if any(!isfinite, momenta) || any(!isfinite, positions)
            @error "Detected NaN or Inf at step=$step"
            display("Warning: step $step — NaN/Inf detected in simulation state.")
            println("Non-finite in momenta? ", any(!isfinite, momenta))
            println("Non-finite in positions? ", any(!isfinite, positions))
            error("Breaking simulation due to NaN/Inf at step $step")
        end

        # 6. snapshots
        save_idx = grid === nothing ? (step % save_every == 0 ? div(step, save_every) + 1 : 0) :
                                      save_slot[step]
        if save_idx > 0

            kernel_save_momenta_cpu!(
                            momenta_history,momenta,save_idx, N_particles)

            kernel_save_positions_cpu!(
                position_history, positions, save_idx, N_particles)

            if track_eta_s
                @inbounds eta_s_history[:, save_idx] .= eta_s
            end
        end

    end

    _warn_escaped_particles(positions, xgrid)

    # --- output ---
    # The snapshots sit at t0 + k·save_every·Δt, which ends before final_time when save_every does not
    # divide the steps. With a variable step they sit on the grid points after save_steps.
    time_points = grid === nothing ?
        _snapshot_times(initial_time, final_time, Δt, steps, save_every, num_saves) :
        grid[vcat(1, save_steps .+ 1)]
    position_history_vec = [position_history[:, :, i] for i in 1:size(position_history, 3)]
    momenta_history_vec  = [momenta_history[:, :, i] for i in 1:size(momenta_history, 3)]
    if track_eta_s
        eta_s_history_vec = [eta_s_history[:, i] for i in 1:size(eta_s_history, 2)]
        return time_points, momenta_history_vec, position_history_vec, eta_s_history_vec
    end
    return time_points, momenta_history_vec, position_history_vec
end

function simulate_ensemble_bulk_cpu(
    T::Float64;
    N_particles::Int = 10_000,
    Δt::Float64 = 0.001,
    initial_time::Float64 = 0.0,
    final_time::Float64 = 1.0,
    save_interval::Float64 = 0.1,
    m::Float64 = 1.0,
    dimensions::Int = 3,
    p0 = 1.0,
    initial_condition = "delta"
    )

    total_time = final_time - initial_time
    steps = floor(Int, total_time / Δt)
    save_every = round(Int, save_interval / Δt)
    num_saves = div(steps, save_every)

    moment = sample_initial_particles_at_origin_no_position!(initial_condition,p0, dimensions, N_particles)

    momenta = copy(moment)

    momenta_history = [zeros(N_particles) for _ in 1:num_saves + 1]

    momenta_history[1] .= sqrt.(sum(momenta .^ 2, dims=1))[:]

    # working buffers
    p_mags              = zeros(N_particles)
    p_units             = zeros(dimensions, N_particles)
    ηD_vals             = zeros(N_particles)
    kL_vals             = zeros(N_particles)
    kT_vals             = zeros(N_particles)
    deterministic_terms = zeros(dimensions, N_particles)
    stochastic_terms    = zeros(dimensions, N_particles)
    ξ                   = randn(dimensions, N_particles)
    random_directions   = randn(dimensions, N_particles)

    norm_factors = sqrt.(sum(random_directions .^ 2, dims=1))
    random_directions ./= norm_factors

    # --- time evolution ---
    @showprogress 10 "Running Langevin CPU simulation..." for step in 1:steps
        randn!(ξ)

        # drag and noise
        kernel_compute_all_forces_cpu!(
            T,
            momenta, p_mags, p_units,
            ηD_vals, kL_vals, kT_vals,
            ξ, deterministic_terms, stochastic_terms,
            Δt, m, random_directions,
            dimensions, N_particles, step, initial_time)

        # momentum update
        kernel_update_momenta_LRF_cpu!(
            momenta, deterministic_terms, stochastic_terms,
            Δt, dimensions, N_particles)

        # snapshots
        if step % save_every == 0
            save_idx = div(step, save_every) + 1
            kernel_save_snapshot_cpu!(
                momenta_history[save_idx],
                sqrt.(sum(momenta .^ 2, dims=1))[:], N_particles)
        end

    end

    time_points = _snapshot_times(initial_time, final_time, Δt, steps, save_every, num_saves)

    return time_points, momenta_history
end

end # module SimulateCPU
