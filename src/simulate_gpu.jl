module SimulateGPU

using ProgressMeter
using ..KernelsGPU
using ...Utils
using ...KernelsCPU: interpolate_2d_cpu, interpolate_3d_cpu   # T lookups for the initial p_z
using ...SimulateCPU: _snapshot_times, _step_count, _check_time_window, _warn_escaped_particles,
                      _validate_transport_inputs, _variable_step_grid, _validate_kappa_law
using ...KappaLaws: KappaLaw, build_kappa_table
using CUDA
using ...Transport

export simulate_ensemble_bulk_gpu

function print_cuda_status()
    dev = CUDA.device()
    name = CUDA.name(dev)
    cap = CUDA.capability(dev)
    println("CUDA status:")
    println("  Device : $name")
    println("  Compute Capability : $cap")
    CUDA.memory_status()
end

function simulate_ensemble_bulk_gpu(
    r_grid_Langevin,p_grid_Langevin,heavy_quark_density,
    TemperatureEvolutionn, VelocityEvolutionn, SpaceTimeGrid;
    N_particles::Int64=10_000,
    Δt::Float64=0.001,
    initial_time::Float64=0.0,
    final_time::Float64=1.0,
    save_interval::Float64=0.1,
    m::Float64=1.0,
    DsT::Float64=0.2,
    DsT_linear::Bool=false,
    DsT_slope::Float64=1.765,
    DsT_offset::Float64=-0.159,
    Tfo::Float64=0.156,
    DsT_quad::Bool=false,
    DsT_Tref::Float64=0.0,
    dimensions::Int64=3,
    cartesian_spatial_sampling::Union{Nothing,Bool}=nothing,
    antithetic_momenta::Bool=false,
    position_diffusion::Bool = false,
    momentum_langevin::Bool = true,
    reflecting_boundary::Bool = false,
    collision_mode::Symbol = :langevin,
    x_init::Union{Nothing, AbstractMatrix} = nothing,
    p_init::Union{Nothing, AbstractMatrix} = nothing,
    V2Evolutionn::Union{Nothing, AbstractMatrix} = nothing,
    psi2::Float64 = 0.0,
    freezeout_capture::Bool = false,
    freezeout_interp::Bool = true,
    integrator_mode::Int = 0,   # 0: exact OU step with the drag at the start of the step, 1: drift midpoint
    relativistic::Bool = true,  # true: drag η_D·M/E (Jüttner), false: η_D (Maxwell)
    momentum_dimensions::Int = 0,   # 0: = dimensions; 3 with dimensions = 2 adds p_z (utils.jl)
    bjorken_redshift::Bool = false, # dp_z/dτ = −p_z/τ between kicks; needs momentum_dimensions = 3
    bjorken_frame::Symbol = :lrf,   # :lrf | :lab (conserves the lab p_⊥); see simulate_cpu.jl
    proper_time_kicks::Bool = false, # kick over the proper time Δt·E*/E_lab (kernels_cpu.jl)
    pz_init::Symbol = :thermal,     # :thermal | :comoving (p_z* = 0); see append_pz
    track_eta_s::Bool = false,      # also return the η_s history as a fourth element
    verbose::Bool = false,          # print device and memory status at entry
    adaptive_dt::Bool = false,      # variable step from the background (timegrid.jl); Δt unused
    adaptive_drag_tol::Float64 = 0.01,
    adaptive_bg_tol::Float64 = 0.01,
    dt_min::Float64 = 1e-5,
    dt_max::Float64 = 0.1,
    time_grid::Union{Nothing, AbstractVector} = nothing,
    kappa_law::Union{Nothing, KappaLaw} = nothing,   # κ_L(p, T) ≠ κ_T(p, T); see kappa_law.jl
)
    CUDA.reclaim()
    verbose && print_cuda_status()
    bjorken_frame in (:lrf, :lab) || error("simulate_ensemble_bulk: bjorken_frame must be :lrf or :lab, got $(bjorken_frame)")

    try
        # --- input checks, as in the CPU driver ---
        _validate_transport_inputs(m, DsT, TemperatureEvolutionn; DsT_linear, DsT_slope, DsT_offset, Tfo)
        _validate_kappa_law(kappa_law; dimensions, relativistic, collision_mode, momentum_langevin, DsT,
                            adaptive_dt = adaptive_dt && time_grid === nothing, integrator_mode)
        _check_time_window(initial_time, final_time, SpaceTimeGrid[end])
        total_time = final_time - initial_time
        # grid === nothing: fixed Δt. Otherwise step k runs from grid[k] to grid[k+1].
        grid, save_steps = _variable_step_grid(time_grid, adaptive_dt, TemperatureEvolutionn,
            SpaceTimeGrid[end]; initial_time, final_time, save_interval, m, DsT,
            drag_active = momentum_langevin && DsT > 0.0 && collision_mode !== :none,
            adaptive_drag_tol, adaptive_bg_tol, dt_min, dt_max,
            DsT_linear, DsT_slope, DsT_offset, Tfo, DsT_quad, DsT_Tref)
        if grid === nothing
            steps = _step_count(initial_time, final_time, Δt)
            steps >= 1 || error("simulate_ensemble_bulk: final_time − initial_time = $total_time is shorter than Δt = $Δt (no step to take)")
            save_every = min(round(Int, save_interval / Δt), steps)
            save_every >= 1 || error("simulate_ensemble_bulk: save_interval = $save_interval is shorter than Δt = $Δt")
            num_saves = steps ÷ save_every
            save_slot = Int[]
        else
            steps = length(grid) - 1
            save_every = 0
            num_saves = length(save_steps)
            save_slot = zeros(Int, steps)      # history index written after step k (0 = none)
            for (i, k) in enumerate(save_steps)
                save_slot[k] = i + 1
            end
        end
        # With freeze-out capture no history is needed: each particle stores its state when it first crosses
        # T = Tfo. One snapshot is kept for the allocation below.
        if freezeout_capture
            num_saves = 1
            save_every = max(steps, 1)
            if grid !== nothing
                fill!(save_slot, 0); save_slot[end] = 2
            end
        end

        threads = 256
        blocks = cld(N_particles, threads)

        # --- background, uploaded to the GPU; the geometry follows from the data as in the CPU driver ---
        local xgrid, ygrid, tgrid, VelocityEvolution, VxField, VyField
        if length(SpaceTimeGrid) == 3
            xgridd, ygridd, ttgrid = SpaceTimeGrid
            ndims(TemperatureEvolutionn) == 3 || error(
                "simulate_ensemble_bulk(GPU): a 3-element SpaceTimeGrid selects the 2-D background, " *
                "so the temperature table must be T[x, y, t] (got ndims = $(ndims(TemperatureEvolutionn)))")
            (VelocityEvolutionn isa Union{Tuple,AbstractVector} && length(VelocityEvolutionn) == 2) || error(
                "simulate_ensemble_bulk(GPU): the 2-D background needs the flow as a vector, " *
                "i.e. (u_x, u_y) tables of size (nx, ny, nt); got $(typeof(VelocityEvolutionn))")
            V2Evolutionn === nothing || error(
                "simulate_ensemble_bulk(GPU): V2Evolution and a 2-D background both describe the " *
                "azimuthal anisotropy; pass only one of them")
            vx_h, vy_h = VelocityEvolutionn
            size(vx_h) == size(vy_h) == size(TemperatureEvolutionn) || error(
                "simulate_ensemble_bulk(GPU): T, u_x and u_y must share the table shape")
            (length(xgridd), length(ygridd), length(ttgrid)) == size(TemperatureEvolutionn) || error(
                "simulate_ensemble_bulk(GPU): grid lengths do not match the table shape")
            xgrid = CuArray(xgridd); ygrid = CuArray(ygridd); tgrid = CuArray(ttgrid)
            TemperatureEvolution = CuArray(TemperatureEvolutionn)
            VxField = CuArray(vx_h); VyField = CuArray(vy_h)
            # no scalar flow table here; |v| comes from the pair
            VelocityEvolution = CuArray(zeros(Float64, 1, 1))
        else
            xgridd, ttgrid = SpaceTimeGrid
            xgrid = CuArray(xgridd)
            ygrid = nothing
            tgrid = CuArray(ttgrid)
            TemperatureEvolution = CuArray(TemperatureEvolutionn)
            VelocityEvolution = CuArray(VelocityEvolutionn)
            VxField = nothing; VyField = nothing
        end
        # optional elliptic modulation: the v2(r, t) table, or a dummy
        use_v2 = V2Evolutionn !== nothing
        V2Evolution = use_v2 ? CuArray(V2Evolutionn) : CuArray(zeros(Float64, 1, 1))

        # --- drag spline τ_drag(T), built on the host ---
        tau_Tmin::Float64 = 0.0
        tau_invdT::Float64 = 1.0
        tau_vals = Float64[0.0, 0.0]
        # the RTA step uses the current time; see build_taun_current_spline
        taun_vals = Float64[0.0, 0.0]
        if momentum_langevin && DsT > 0.0 && collision_mode !== :none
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
        tau_vals_d = CuArray(tau_vals)
        taun_vals_d = CuArray(taun_vals)
        # κ_L/κ_T table (kappa_law.jl), built on the host as for the CPU
        pdim_k = momentum_dimensions <= 0 ? dimensions : momentum_dimensions
        ktab = kappa_law === nothing ? nothing :
            build_kappa_table(kappa_law, m, pdim_k;
                Tmin = max(float(minimum(TemperatureEvolutionn)), 0.0),
                Tmax = float(maximum(TemperatureEvolutionn)))
        kvals_d = ktab === nothing ? nothing : CuArray(ktab.vals)

        # --- RTA: Jüttner inverse-CDF table, built on the host ---
        rta_mode = collision_mode == :rta
        # `:none` is free streaming
        free_stream = collision_mode === :none
        invcdf_nU::Int = 2
        invcdf_nT::Int = 2
        invcdf_Tmin::Float64 = 0.0
        invcdf_invdT::Float64 = 1.0
        invcdf_d = CuArray(Float64[0.0, 0.0, 0.0, 0.0])
        # the RTA |p*| law is p^(pdim−1) e^{−E/T}, so the table uses the number of momentum rows
        pdim = momentum_dimensions <= 0 ? dimensions : momentum_dimensions
        if rta_mode && momentum_langevin && DsT > 0.0
            Tmin_ic = max(float(minimum(TemperatureEvolutionn)), 0.0)
            Tmax_ic = max(float(maximum(TemperatureEvolutionn)), Tmin_ic + eps(Float64))
            invcdf_vals, invcdf_nU, invcdf_nT, invcdf_Tmin, invcdf_invdT =
                build_juttner_invcdf(m, pdim; Tmin = Tmin_ic, Tmax = Tmax_ic,
                                     nT = 256, nU = 2048, np = 8192)
            invcdf_d = CuArray(invcdf_vals)
        end

        do_cartesian_sampling = cartesian_spatial_sampling === nothing ? (dimensions == 1 || dimensions >= 2) : cartesian_spatial_sampling

        # Initial particles: x_init/p_init if given, otherwise sampled from the density matrix, optionally
        # with antithetic momentum pairs.
        x_matrix, p_matrix = if x_init !== nothing && p_init !== nothing
            Matrix{Float64}(x_init), Matrix{Float64}(p_init)
        elseif antithetic_momenta
            N_half = N_particles ÷ 2
            N_rem = N_particles - 2 * N_half

            x_half, p_half = sample_particles_from_FONLL(
                r_grid_Langevin, p_grid_Langevin, heavy_quark_density, N_half;
                cartesian_spatial_sampling = do_cartesian_sampling,
            )

            x_matrix_local = zeros(eltype(x_half), size(x_half, 1), N_particles)
            p_matrix_local = zeros(eltype(p_half), size(p_half, 1), N_particles)

            @inbounds for i in 1:N_half
                j1 = 2i - 1
                j2 = 2i
                x_matrix_local[:, j1] .= x_half[:, i]
                x_matrix_local[:, j2] .= x_half[:, i]
                p_matrix_local[:, j1] .= p_half[:, i]
                p_matrix_local[:, j2] .= -p_half[:, i]
            end

            if N_rem == 1
                x1, p1 = sample_particles_from_FONLL(
                    r_grid_Langevin, p_grid_Langevin, heavy_quark_density, 1;
                    cartesian_spatial_sampling = do_cartesian_sampling,
                )
                x_matrix_local[:, end] .= x1[:, 1]
                p_matrix_local[:, end] .= p1[:, 1]
            end

            x_matrix_local, p_matrix_local
        else
            sample_particles_from_FONLL(
                r_grid_Langevin, p_grid_Langevin, heavy_quark_density, N_particles;
                cartesian_spatial_sampling = do_cartesian_sampling,
            )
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
            position = reshape(r_samples, 1, :)
            moment   = reshape(p_r_samples, 1, :)

        else
            # --- Cartesian mode ---
            position = copy(x_matrix)
            moment   = copy(p_matrix)
        end

        # --- momentum rows (p_z on the transverse plane), completed on the host ---
        check_momentum_dims(dimensions, pdim, radial_mode, bjorken_redshift, initial_time;
                            pz_init = pz_init, track_eta_s = track_eta_s)
        track_eta_s && freezeout_capture &&
            error("simulate_ensemble_bulk_gpu: track_eta_s and freezeout_capture cannot be combined (the capture path returns the crossing state, not histories).")
        if size(moment, 1) < pdim
            # on a 2-D background the local temperature depends on (x, y), not on r alone
            moment = append_pz(pz_init, moment, position, m,
                ygrid === nothing ?
                    (r -> interpolate_2d_cpu(xgridd, ttgrid, TemperatureEvolutionn, r, initial_time)) :
                    (r -> error("unreachable: T_of_xy is supplied on a 2-D background"));
                antithetic = antithetic_momenta && x_init === nothing,
                T_of_xy = ygrid === nothing ? nothing :
                    ((x, y) -> interpolate_3d_cpu(xgridd, ygridd, ttgrid,
                                                  TemperatureEvolutionn, x, y, initial_time)))
        end
        size(moment, 1) == pdim || error("momentum rows $(size(moment, 1)) ≠ momentum_dimensions $pdim")

        positions = CuArray(position)
        momenta = CuArray(moment)

        # --- boost of the initial momenta to the lab frame, at t = t0 ---
        @cuda threads=threads blocks=blocks kernel_boost_to_lab_frame_gpu!(
            momenta, positions, xgrid, tgrid,
            VelocityEvolution, m, N_particles, 0, Δt, initial_time, radial_mode, use_v2, V2Evolution, psi2,
            relativistic, ygrid, VxField, VyField)

        # --- history arrays ---
        # 2-D layout (dimensions, N_particles*(num_saves+1)), which avoids 3-D device arrays in kernels
        momenta_history_gpu  = CUDA.zeros(Float64, pdim, N_particles * (num_saves + 1))
        momenta_history_gpu[:, 1:N_particles] .= momenta

        position_history_gpu = CUDA.zeros(Float64, dimensions, N_particles * (num_saves + 1))
        position_history_gpu[:, 1:N_particles] .= positions

        # η_s starts at 0; η_s(τ0) enters afterwards by convolution (see kernel_accumulate_eta_s_cpu!)
        eta_s_gpu         = track_eta_s ? CUDA.zeros(Float64, N_particles) : CUDA.zeros(Float64, 1)
        eta_s_history_gpu = track_eta_s ? CUDA.zeros(Float64, N_particles * (num_saves + 1)) : CUDA.zeros(Float64, 1)

        # --- freeze-out capture arrays ---
        fo_pos_gpu  = freezeout_capture ? CUDA.zeros(Float64, dimensions, N_particles) : nothing
        fo_mom_gpu  = freezeout_capture ? CUDA.zeros(Float64, pdim, N_particles) : nothing
        fo_tau_gpu  = freezeout_capture ? CUDA.zeros(Float64, N_particles) : nothing
        fo_flag_gpu = freezeout_capture ? CUDA.zeros(Float64, N_particles) : nothing
        # last state above Tfo, for the interpolation (last_T = 0: a crossing in step 1 is stored as it is)
        last_pos_gpu = freezeout_capture ? CUDA.zeros(Float64, dimensions, N_particles) : nothing
        last_mom_gpu = freezeout_capture ? CUDA.zeros(Float64, pdim, N_particles) : nothing
        last_tau_gpu = freezeout_capture ? CUDA.zeros(Float64, N_particles) : nothing
        last_T_gpu   = freezeout_capture ? CUDA.zeros(Float64, N_particles) : nothing

        # --- working buffers ---
        p_mags              = CUDA.zeros(Float64, N_particles)
        p_units             = CUDA.zeros(Float64, pdim, N_particles)
        ηD_vals             = CUDA.zeros(Float64, N_particles)
        kL_vals             = CUDA.zeros(Float64, N_particles)
        kT_vals             = CUDA.zeros(Float64, N_particles)
        stochastic_terms    = CUDA.zeros(Float64, pdim, N_particles)
        deterministic_terms = CUDA.zeros(Float64, pdim, N_particles)
        ξ_momentum          = CUDA.zeros(Float64, pdim, N_particles)
        ξ_position          = CUDA.zeros(Float64, dimensions, N_particles)  # position diffusion (spatial rows)
        random_directions   = CUDA.zeros(Float64, pdim, N_particles)        # momentum-space directions
        # RTA uniforms (collision decision, |p*| draw); the direction uses random_directions
        u_collide           = rta_mode ? CUDA.zeros(Float64, N_particles) : CUDA.zeros(Float64, 1)
        u_sample            = rta_mode ? CUDA.zeros(Float64, N_particles) : CUDA.zeros(Float64, 1)

        # --- time evolution ---
        @showprogress 10 "Running Langevin simulation GPU Cartesian..." for step in 1:steps
            # fixed Δt: (step, Δt, initial_time); variable step: (1, t_{k+1} − t_k, t_k)
            if grid === nothing
                kstep = step; h = Δt; tk = initial_time
            else
                kstep = 1; tk = grid[step]; h = grid[step + 1] - grid[step]
            end

            if rta_mode
                # two uniforms per particle and a Gaussian direction, normalised in the kernel
                CUDA.rand!(u_collide)
                CUDA.rand!(u_sample)
                CUDA.randn!(random_directions)
                if position_diffusion
                    CUDA.randn!(ξ_position)
                end
            elseif !free_stream
                CUDA.randn!(ξ_momentum)  # OU noise
                # ξ_position is used only by the position diffusion, random_directions only by the radial force
                # kernel (direction at p ≈ 0)
                if position_diffusion
                    CUDA.randn!(ξ_position)
                end
                if radial_mode
                    CUDA.randn!(random_directions)
                    random_norms = sqrt.(sum(random_directions .^ 2, dims=1))
                    random_directions ./= random_norms
                end
            elseif position_diffusion
                # free streaming has no momentum noise, but the positions still diffuse, as in the CPU driver
                CUDA.randn!(ξ_position)
            end

            # 0. Bjorken redshift on the lab momenta (bjorken_frame = :lab)
            if bjorken_redshift && bjorken_frame === :lab
                @cuda threads=threads blocks=blocks kernel_bjorken_redshift_gpu!(
                    momenta, 3, kstep, h, tk, N_particles)
            end

            # 1. Boost to the local rest frame; skipped under `:none`, as in the CPU driver.
            if !free_stream
                @cuda threads=threads blocks=blocks kernel_boost_to_rest_frame_gpu!(
                    momenta, positions, xgrid, tgrid, VelocityEvolution,
                    m, N_particles, kstep, h, tk,radial_mode, use_v2, V2Evolution, psi2,
                    relativistic, ygrid, VxField, VyField)
            end

            # 1b. Bjorken redshift of p_z in the rest frame (bjorken_frame = :lrf; see simulate_cpu.jl)
            if bjorken_redshift && bjorken_frame === :lrf
                @cuda threads=threads blocks=blocks kernel_bjorken_redshift_gpu!(
                    momenta, 3, kstep, h, tk, N_particles)
            end

            if free_stream
                # the lab momenta are constant

            elseif !momentum_langevin || DsT == 0.0

                @cuda threads=threads blocks=blocks kernel_set_to_fluid_velocity_gpu!(
                    momenta, positions, xgrid, tgrid,
                    VelocityEvolution, m, N_particles, kstep, h, tk,radial_mode,
                    relativistic, ygrid, VxField, VyField)
            elseif rta_mode
                # RTA/BGK: re-draw from the local Jüttner with probability 1 − e^{−Δt/τ_n}. τ_n is the current
                # time, so that the ℓ = 1 rate equals that of the OU process.
                @cuda threads=threads blocks=blocks kernel_rta_collision_gpu!(
                    momenta, positions, xgrid, tgrid, TemperatureEvolution,
                    h, m, N_particles, kstep, tk, DsT,
                    tau_Tmin, tau_invdT, taun_vals_d,
                    invcdf_d, invcdf_nU, invcdf_nT, invcdf_Tmin, invcdf_invdT,
                    pdim, radial_mode,
                    u_collide, u_sample, random_directions,
                    proper_time_kicks, VelocityEvolution, ygrid, VxField, VyField)

                @cuda threads=threads blocks=blocks kernel_boost_to_lab_frame_gpu!(
                    momenta, positions, xgrid, tgrid, VelocityEvolution,
                    m, N_particles, kstep, h, tk,radial_mode, use_v2, V2Evolution, psi2,
                    relativistic, ygrid, VxField, VyField)
            elseif ktab !== nothing
                # 2'. κ_L(p, T) ≠ κ_T(p, T)
                @cuda threads=threads blocks=blocks kernel_compute_forces_kappa_gpu!(
                    TemperatureEvolution, xgrid, tgrid, momenta, positions,
                    ξ_momentum, deterministic_terms, stochastic_terms,
                    h, m, pdim, N_particles, kstep, tk,
                    tau_Tmin, tau_invdT, tau_vals_d,
                    kvals_d, ktab.invdp, ktab.np, ktab.Tmin, ktab.invdT, ktab.nT,
                    proper_time_kicks, VelocityEvolution, ygrid, VxField, VyField)
                @cuda threads=threads blocks=blocks kernel_update_momenta_LRF_gpu!(
                    momenta, deterministic_terms, stochastic_terms,
                    h, pdim, N_particles)
                @cuda threads=threads blocks=blocks kernel_boost_to_lab_frame_gpu!(
                    momenta, positions, xgrid, tgrid, VelocityEvolution,
                    m, N_particles, kstep, h, tk,radial_mode, use_v2, V2Evolution, psi2,
                    relativistic, ygrid, VxField, VyField)
            else
                # 2. drag and noise in the rest frame
                @cuda threads=threads blocks=blocks kernel_compute_all_forces_gpu!(
                    TemperatureEvolution, xgrid, tgrid, momenta, positions,
                    p_mags, p_units, ηD_vals, kL_vals, kT_vals,
                    ξ_momentum, deterministic_terms, stochastic_terms,
                    h, m, random_directions, pdim, N_particles,
                    kstep, tk, DsT,
                    tau_Tmin, tau_invdT, tau_vals_d,
                    radial_mode, Int32(integrator_mode), relativistic,
                    proper_time_kicks, VelocityEvolution, ygrid, VxField, VyField)

                # 3. momentum update
                @cuda threads=threads blocks=blocks kernel_update_momenta_LRF_gpu!(
                    momenta, deterministic_terms, stochastic_terms,
                    h, pdim, N_particles)

                # 4. back to the lab frame
                @cuda threads=threads blocks=blocks kernel_boost_to_lab_frame_gpu!(
                    momenta, positions, xgrid, tgrid, VelocityEvolution,
                    m, N_particles, kstep, h, tk,radial_mode, use_v2, V2Evolution, psi2,
                    relativistic, ygrid, VxField, VyField)
            end
            # 5. positions
            @cuda threads=threads blocks=blocks kernel_update_positions_gpu!(
                positions, momenta, m, h, N_particles, kstep, tk,
                xgrid, tgrid, TemperatureEvolution, DsT, dimensions, radial_mode, position_diffusion, reflecting_boundary, ξ_position,
                relativistic, pdim, ygrid, VxField, VyField)

            # 5b. space-time rapidity (see kernel_accumulate_eta_s_cpu!)
            if track_eta_s
                τa_eta = tk + (kstep - 1) * h
                if τa_eta > 0
                    @cuda threads=threads blocks=blocks kernel_accumulate_eta_s_gpu!(
                        eta_s_gpu, momenta, m, log((τa_eta + h) / τa_eta), N_particles, pdim)
                end
            end

            # 5c. freeze-out capture
            if freezeout_capture
                @cuda threads=threads blocks=blocks kernel_capture_freezeout_gpu!(
                    fo_pos_gpu, fo_mom_gpu, fo_tau_gpu, fo_flag_gpu,
                    last_pos_gpu, last_mom_gpu, last_tau_gpu, last_T_gpu,
                    positions, momenta, xgrid, tgrid, TemperatureEvolution, Tfo,
                    N_particles, kstep, h, tk, dimensions, radial_mode, freezeout_interp, ygrid, VxField, VyField)
            end

            # 6. snapshots
            save_idx = grid === nothing ? (step % save_every == 0 ? div(step, save_every) + 1 : 0) :
                                          save_slot[step]
            if save_idx > 0
                @cuda threads=threads blocks=blocks kernel_save_momenta_gpu!(
                    momenta_history_gpu, momenta, save_idx, N_particles,pdim)
                @cuda threads=threads blocks=blocks kernel_save_positions_gpu!(
                    position_history_gpu, positions, save_idx, N_particles,dimensions)
                if track_eta_s
                    @inbounds eta_s_history_gpu[(save_idx-1)*N_particles+1 : save_idx*N_particles] .= eta_s_gpu
                end
            end
        end

        # --- output with freeze-out capture ---
        if freezeout_capture
            fo = (pos=Array(fo_pos_gpu), mom=Array(fo_mom_gpu), tau=Array(fo_tau_gpu), flag=Array(fo_flag_gpu))
            finalize(fo_pos_gpu); finalize(fo_mom_gpu); finalize(fo_tau_gpu); finalize(fo_flag_gpu)
            finalize(last_pos_gpu); finalize(last_mom_gpu); finalize(last_tau_gpu); finalize(last_T_gpu)
            finalize(momenta_history_gpu); finalize(position_history_gpu)
            GC.gc(true); CUDA.reclaim()
            return fo
        end

        _warn_escaped_particles(Array(positions), xgridd)

        # --- output: copy the histories to the host and slice there ---
        time_points = grid === nothing ?
            _snapshot_times(initial_time, final_time, Δt, steps, save_every, num_saves) :
            grid[vcat(1, save_steps .+ 1)]
        full_mom_cpu = Array(momenta_history_gpu)
        full_pos_cpu = Array(position_history_gpu)
        momenta_history_vec  = [full_mom_cpu[:, (s-1)*N_particles+1 : s*N_particles] for s in 1:num_saves+1]
        position_history_vec = [full_pos_cpu[:, (s-1)*N_particles+1 : s*N_particles] for s in 1:num_saves+1]
        eta_s_history_vec = if track_eta_s
            full_eta_cpu = Array(eta_s_history_gpu)
            [full_eta_cpu[(s-1)*N_particles+1 : s*N_particles] for s in 1:num_saves+1]
        else
            nothing
        end
        finalize(eta_s_gpu); finalize(eta_s_history_gpu)

        # --- free the device arrays ---
        finalize(momenta_history_gpu)
        finalize(position_history_gpu)
        finalize(positions)
        finalize(momenta)
        finalize(p_mags)
        finalize(p_units)
        finalize(ηD_vals)
        finalize(kL_vals)
        finalize(kT_vals)
        finalize(stochastic_terms)
        finalize(deterministic_terms)
        finalize(ξ_momentum)
        finalize(ξ_position)
        finalize(random_directions)
        finalize(u_collide)
        finalize(u_sample)
        finalize(invcdf_d)
        finalize(tau_vals_d)
        finalize(taun_vals_d)
        kvals_d === nothing || finalize(kvals_d)

        momenta_history_gpu = nothing
        position_history_gpu = nothing
        positions = nothing
        momenta = nothing
        p_mags = nothing
        p_units = nothing
        ηD_vals = nothing
        kL_vals = nothing
        kT_vals = nothing
        stochastic_terms = nothing
        deterministic_terms = nothing
        ξ_momentum = nothing
        ξ_position = nothing
        random_directions = nothing

        GC.gc(true)
        GC.gc(true)
        CUDA.reclaim()

        if track_eta_s
            return time_points, momenta_history_vec, position_history_vec, eta_s_history_vec
        end
        return time_points, momenta_history_vec, position_history_vec

    finally
        GC.gc()
        CUDA.reclaim()
        GC.gc()
        CUDA.reclaim()
    end
end

end # module SimulateGPU
