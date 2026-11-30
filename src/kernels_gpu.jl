module KernelsGPU

using CUDA
using ...Constants: fmGeV
using ...KappaLaws: kappa_step!

export
    kernel_boost_to_rest_frame_gpu!,
    kernel_boost_to_lab_frame_gpu!,
    kernel_compute_all_forces_gpu!,
    kernel_compute_forces_kappa_gpu!,
    kernel_update_momenta_LRF_gpu!,
    kernel_bjorken_redshift_gpu!,
    kernel_accumulate_eta_s_gpu!,
    kernel_update_positions_gpu!,
    kernel_set_to_fluid_velocity_gpu!,
    kernel_save_momenta_gpu!,
    kernel_save_positions_gpu!,
    kernel_capture_freezeout_gpu!,
    kernel_rta_collision_gpu!,
    interpolate_2d_cuda

# Linear interpolation of a transport-time spline, the device twin of `Transport.eval_tau_n_spline`. The OU
# kernels pass the drag spline and the RTA kernel the current spline. Outside [Tmin, Tmax] it extrapolates
# as the CPU version does; see the docstring there.
@inline function _eval_time_spline_cuda(T::Float64, Tmin::Float64, invdT::Float64, tau_vals)
    n = length(tau_vals)
    n < 2 && return Float64(tau_vals[1])
    if !isfinite(T)
        return 0.0
    end
    u = (T - Tmin) * invdT
    i = Int(floor(u)) + 1
    i = clamp(i, 1, n - 1)
    t = u - (i - 1)          # not clamped, as on the CPU
    y0 = Float64(tau_vals[i])
    y1 = Float64(tau_vals[i + 1])
    return (1.0 - t) * y0 + t * y1
end

# earlier name
const _eval_tau_n_spline_cuda = _eval_time_spline_cuda

# --- interpolation ---

# Axis lookup: the node below `q`, its neighbour (itself on a length-1 axis) and the blend weight. A binary
# search, which gives the index of `searchsortedlast` on a sorted axis. Twin of `_axis_cell`.
@inline function _axis_cell_cuda(a, q)
    n = length(a)
    n == 1 && return (1, 1, 0.0)
    qc = q < a[1] ? a[1] : (q > a[n] ? a[n] : q)
    lo = 1; hi = n
    while lo < hi
        mid = (lo + hi + 1) >>> 1
        if a[mid] <= qc
            lo = mid
        else
            hi = mid - 1
        end
    end
    idx = lo < 1 ? 1 : (lo > n - 1 ? n - 1 : lo)
    a0 = a[idx]; d = a[idx + 1] - a0
    return (idx, idx + 1, CUDA.abs(d) < eps(Float64) ? 0.0 : (qc - a0) / d)
end

# Trilinear lookup on an (x, y, t) background, the device twin of `interpolate_3d_cpu`.
@inline function interpolate_3d_cuda(x, y, t, values, xi, yi, ti)
    i, ip, xd = _axis_cell_cuda(x, xi)
    j, jp, yd = _axis_cell_cuda(y, yi)
    k, kp, td = _axis_cell_cuda(t, ti)

    @inbounds begin
        c000 = values[i, j, k];   c100 = values[ip, j, k]
        c010 = values[i, jp, k];  c110 = values[ip, jp, k]
        c001 = values[i, j, kp];  c101 = values[ip, j, kp]
        c011 = values[i, jp, kp]; c111 = values[ip, jp, kp]
    end

    c00 = c000 * (1 - xd) + c100 * xd
    c10 = c010 * (1 - xd) + c110 * xd
    c01 = c001 * (1 - xd) + c101 * xd
    c11 = c011 * (1 - xd) + c111 * xd

    c0 = c00 * (1 - yd) + c10 * yd
    c1 = c01 * (1 - yd) + c11 * yd

    return c0 * (1 - td) + c1 * td
end

# Background scalar at a particle: the radial table if `ygrid === nothing`, otherwise (x, y, t). The branch
# is on a type and is resolved at compile time.
@inline function _bg_scalar_cuda(xgrid, ygrid, tgrid, field, x, y, r, t)
    return ygrid === nothing ? interpolate_2d_cuda(xgrid, tgrid, field, r, t) :
                               interpolate_3d_cuda(xgrid, ygrid, tgrid, field, x, y, t)
end

@inline function _bg_flowmag_cuda(xgrid, ygrid, tgrid, Vfield, VxField, VyField, x, y, r, t)
    if VxField === nothing
        return interpolate_2d_cuda(xgrid, tgrid, Vfield, r, t)
    end
    vx = interpolate_3d_cuda(xgrid, ygrid, tgrid, VxField, x, y, t)
    vy = interpolate_3d_cuda(xgrid, ygrid, tgrid, VyField, x, y, t)
    return CUDA.sqrt(vx*vx + vy*vy)
end

# E*/E_lab = 1/(γ(1 + v⃗·k⃗/E*)) on a 2-D background, the twin of `_proper_time_dil_2d`.
@inline function _proper_time_dil_2d_cuda(xgrid, ygrid, tgrid, VxField, VyField, x, y, t, k1, k2, Estar)
    vx = interpolate_3d_cuda(xgrid, ygrid, tgrid, VxField, x, y, t)
    vy = interpolate_3d_cuda(xgrid, ygrid, tgrid, VyField, x, y, t)
    v2 = vx * vx + vy * vy
    if v2 > 0.999999 * 0.999999
        s = 0.999999 / CUDA.sqrt(v2)
        vx *= s; vy *= s; v2 = 0.999999 * 0.999999
    end
    γv = 1.0 / CUDA.sqrt(1.0 - v2)
    den = γv * (1.0 + (vx * k1 + vy * k2) / Estar)
    return 1.0 / (den > 1e-6 ? den : 1e-6)
end

@inline function interpolate_2d_cuda(x, y, values, xi, yi)
    xi = xi < x[1] ? x[1] : (xi > x[length(x)] ? x[length(x)] : xi)
    yi = yi < y[1] ? y[1] : (yi > y[length(y)] ? y[length(y)] : yi)
    # binary search for the largest index with node ≤ query
    i = 1
    let lo = 1, hi = length(x)
        while lo < hi
            mid = (lo + hi + 1) >>> 1
            if x[mid] <= xi
                lo = mid
            else
                hi = mid - 1
            end
        end
        i = lo
    end

    j = 1
    let lo = 1, hi = length(y)
        while lo < hi
            mid = (lo + hi + 1) >>> 1
            if y[mid] <= yi
                lo = mid
            else
                hi = mid - 1
            end
        end
        j = lo
    end

    i = clamp(i, 1, length(x) - 1)
    j = clamp(j, 1, length(y) - 1)

    x0, x1 = x[i], x[i+1]
    y0, y1 = y[j], y[j+1]

    v00, v10 = values[i, j], values[i+1, j]
    v01, v11 = values[i, j+1], values[i+1, j+1]

    dx = x1 - x0
    dy = y1 - y0
    xd = CUDA.abs(dx) < eps(Float64) ? 0.0 : (xi - x0) / dx
    yd = CUDA.abs(dy) < eps(Float64) ? 0.0 : (yi - y0) / dy

    c0 = v00 * (1 - xd) + v10 * xd
    c1 = v01 * (1 - xd) + v11 * xd

    return c0 * (1 - yd) + c1 * yd
end

# Bilinear lookup in (u, T) of the Jüttner inverse-CDF table from `Transport.build_juttner_invcdf`:
# invCDF[(jT−1)*nU + iu] = p*(u_iu; T_jT), u ∈ [0, 1], T ∈ [Ttab_min, Ttab_min + (nT−1)/invdT].
@inline function _juttner_invcdf_lookup(
    invCDF, nU::Int, nT::Int, Ttab_min::Float64, Ttab_invdT::Float64,
    u::Float64, T::Float64,
    )
    # fractional u index in [0, nU−1]
    uu = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u)
    fu = uu * (nU - 1)
    iu = Int(floor(fu))
    iu = iu < 0 ? 0 : (iu > nU - 2 ? nU - 2 : iu)
    tu = fu - iu

    # fractional T index in [0, nT−1]
    fT = (T - Ttab_min) * Ttab_invdT
    jT = Int(floor(fT))
    jT = jT < 0 ? 0 : (jT > nT - 2 ? nT - 2 : jT)
    tT = fT - jT
    tT = tT < 0.0 ? 0.0 : (tT > 1.0 ? 1.0 : tT)

    # flat 1-based indices, u along the columns
    b0 = jT * nU
    b1 = (jT + 1) * nU
    @inbounds v00 = invCDF[b0 + iu + 1]
    @inbounds v10 = invCDF[b0 + iu + 2]
    @inbounds v01 = invCDF[b1 + iu + 1]
    @inbounds v11 = invCDF[b1 + iu + 2]

    c0 = v00 * (1.0 - tu) + v10 * tu
    c1 = v01 * (1.0 - tu) + v11 * tu
    return c0 * (1.0 - tT) + c1 * tT
end

# --- kernels: one CUDA thread per particle, positional arguments in the order of the CPU keywords ---

"""
    kernel_boost_to_rest_frame_gpu!

Device twin of `kernel_boost_to_rest_frame_cpu!`: lab momenta to the local fluid rest frame, with a
Lorentz boost along the flow or, with `relativistic = false`, the Galilean `p∥ −= m·v`.
"""
@inline function kernel_boost_to_rest_frame_gpu!(
    momenta, positions, xgrid, tgrid, VelocityEvolution,
    m::Float64, N_particles::Int, steps, Δt, initial_time,
    radial_mode::Bool, use_v2::Bool, V2Evolution, psi2::Float64,
    relativistic::Bool = true,     # false: Galilean, p∥ −= m·v
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        t_now = steps * Δt + initial_time

        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += positions[d, i]^2
        end
        r = sqrt(r2)
        if r < eps(Float64)
            return
        end

        # local fluid velocity: magnitude v and unit vector (dirx, diry)
        local v::Float64, dirx::Float64, diry::Float64
        if VxField !== nothing
            vx = interpolate_3d_cuda(xgrid, ygrid, tgrid, VxField, positions[1, i], positions[2, i], t_now)
            vy = interpolate_3d_cuda(xgrid, ygrid, tgrid, VyField, positions[1, i], positions[2, i], t_now)
            v = CUDA.sqrt(vx*vx + vy*vy)
            v < eps(Float64) && return       # no flow, nothing to boost
            dirx = vx / v; diry = vy / v
        else
            v = interpolate_2d_cuda(xgrid, tgrid, VelocityEvolution, r, t_now)
            if use_v2 && size(positions, 1) >= 2
                v2m = interpolate_2d_cuda(xgrid, tgrid, V2Evolution, r, t_now)
                φ = atan(positions[2, i], positions[1, i])
                v *= (1.0 + 2.0 * v2m * cos(2.0 * (φ - psi2)))
            end
            # radial_mode has one position row, so positions[2, i] does not exist there
            dirx = positions[1, i] / r
            diry = size(positions, 1) >= 2 ? positions[2, i] / r : 0.0
        end
        if !relativistic
            # Galilean: subtract the flow momentum m·v
            if radial_mode
                @inbounds momenta[1, i] -= m * v
            else
                @inbounds momenta[1, i] -= m * v * dirx
                @inbounds momenta[2, i] -= m * v * diry
            end
            return
        end

        # guard against |v| ≥ 1 from the table
        vmax = sqrt(1.0 - 1e-12)
        v = v < -vmax ? -vmax : (v > vmax ? vmax : v)
        v2 = v * v
        γ = 1.0 / sqrt(1.0 - v2 + 1e-10)

        # particle energy
        p2 = 0.0
        for d in 1:size(momenta, 1)
            p2 += momenta[d, i]^2
        end
        E = sqrt(p2 + m^2)

        if radial_mode
            # radial mode: p_r only
            @inbounds momenta[1, i] = γ * (momenta[1, i] - v * E)

        else
            # Cartesian mode: decompose along the flow direction (r̂ on a radial background)
            rhatx, rhaty = dirx, diry

            px, py = momenta[1, i], momenta[2, i]
            p_parallel = px * rhatx + py * rhaty
            p_perp_x = px - p_parallel * rhatx
            p_perp_y = py - p_parallel * rhaty

            p_parallel_new = γ * (p_parallel - v * E)

            @inbounds momenta[1, i] = p_parallel_new * rhatx + p_perp_x
            @inbounds momenta[2, i] = p_parallel_new * rhaty + p_perp_y
        end
    end
    return
end

"""
    kernel_boost_to_lab_frame_gpu!

Device twin of `kernel_boost_to_lab_frame_cpu!`: the inverse of `kernel_boost_to_rest_frame_gpu!`.
"""
@inline function kernel_boost_to_lab_frame_gpu!(
    momenta, positions, xgrid, tgrid, VelocityEvolution,
    m::Float64, N_particles::Int, steps, Δt, initial_time,
    radial_mode::Bool, use_v2::Bool, V2Evolution, psi2::Float64,
    relativistic::Bool = true,     # false: Galilean, p∥ += m·v
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += positions[d, i]^2
        end
        r = sqrt(r2)
        if r < eps(Float64)
            return
        end

        t_now = steps * Δt + initial_time
        # local fluid velocity: magnitude v and unit vector (dirx, diry)
        local v::Float64, dirx::Float64, diry::Float64
        if VxField !== nothing
            vx = interpolate_3d_cuda(xgrid, ygrid, tgrid, VxField, positions[1, i], positions[2, i], t_now)
            vy = interpolate_3d_cuda(xgrid, ygrid, tgrid, VyField, positions[1, i], positions[2, i], t_now)
            v = CUDA.sqrt(vx*vx + vy*vy)
            v < eps(Float64) && return       # no flow, nothing to boost
            dirx = vx / v; diry = vy / v
        else
            v = interpolate_2d_cuda(xgrid, tgrid, VelocityEvolution, r, t_now)
            # optional m = 2 modulation, the same as in the rest-frame boost
            if use_v2 && size(positions, 1) >= 2
                v2m = interpolate_2d_cuda(xgrid, tgrid, V2Evolution, r, t_now)
                φ = atan(positions[2, i], positions[1, i])
                v *= (1.0 + 2.0 * v2m * cos(2.0 * (φ - psi2)))
            end
            # radial_mode has one position row, so positions[2, i] does not exist there
            dirx = positions[1, i] / r
            diry = size(positions, 1) >= 2 ? positions[2, i] / r : 0.0
        end
        if !relativistic
            if radial_mode
                @inbounds momenta[1, i] += m * v
            else
                @inbounds momenta[1, i] += m * v * dirx
                @inbounds momenta[2, i] += m * v * diry
            end
            return
        end

        # guard against |v| ≥ 1 from the table
        vmax = sqrt(1.0 - 1e-12)
        v = v < -vmax ? -vmax : (v > vmax ? vmax : v)
        v2 = v * v
        γ = 1.0 / sqrt(1.0 - v2 + 1e-10)

        # particle energy in the rest frame
        p2 = 0.0
        for d in 1:size(momenta, 1)
            p2 += momenta[d, i]^2
        end
        E = sqrt(p2 + m^2)

        if radial_mode
            # radial mode: p_r only
            @inbounds momenta[1, i] = γ * (momenta[1, i] + v * E)

        else
            # Cartesian mode: decompose along the flow direction (r̂ on a radial background)
            rhatx, rhaty = dirx, diry

            px, py = momenta[1, i], momenta[2, i]
            p_parallel = px * rhatx + py * rhaty
            p_perp_x = px - p_parallel * rhatx
            p_perp_y = py - p_parallel * rhaty

            # opposite sign to the rest-frame boost
            p_parallel_new = γ * (p_parallel + v * E)

            @inbounds momenta[1, i] = p_parallel_new * rhatx + p_perp_x
            @inbounds momenta[2, i] = p_parallel_new * rhaty + p_perp_y
        end
    end
    return
end

"""
    kernel_compute_all_forces_gpu!

Device twin of `kernel_compute_all_forces_cpu!`: drag and noise of the exact Ornstein–Uhlenbeck step in
the rest frame, per particle. `tau_vals` is the drag spline from `build_tau_drag_spline`.

`integrator_mode = 1` evaluates the drag at a noise-free half step (GPU only). Its bias on ⟨p²⟩ is about
twice that of mode 0; see docs/NOTES.md, "Known biases and limits".
"""
@inline function kernel_compute_all_forces_gpu!(
    TemperatureEvolution, xgrid, tgrid,
    momenta, positions, p_mags, p_units,
    ηD_vals, kL_vals, kT_vals,
    ξ, deterministic_terms, stochastic_terms,
    Δt, m, random_directions,
    dimensions, N_particles, steps, initial_time, DsT,
    tau_Tmin::Float64, tau_invdT::Float64, tau_vals,
    radial_mode::Bool, integrator_mode::Int32,   # 0: exact OU step with the drag at the start of the step, 1: drift midpoint
    relativistic::Bool,                           # true: drag η_D·M/E (Jüttner), false: η_D (Maxwell)
    proper_time_kicks::Bool, Vfield,              # kick over the proper time Δt·E*/E_lab
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        M = m

        # local radius and temperature; `dimensions` is the number of momentum rows here
        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += positions[d, i]^2
        end
        r = sqrt(r2)
        T = _bg_scalar_cuda(xgrid, ygrid, tgrid, TemperatureEvolution, positions[1, i],
                            size(positions,1) >= 2 ? positions[2, i] : 0.0, r, steps * Δt + initial_time)
        T = T > 0.0 ? T : 0.0

        # τ_drag = M·DsT/T² from the drag spline (fm). This is the drag time, not tau_n_main3; see
        # `Transport.tau_drag`.
        τ_drag = (DsT > 0.0) ? _eval_time_spline_cuda(Float64(T), tau_Tmin, tau_invdT, tau_vals) : 0.0
        ηD = (τ_drag > 0.0 && isfinite(τ_drag)) ? (1.0 / τ_drag) : 0.0
        κ  = (τ_drag > 0.0 && isfinite(τ_drag)) ? ((2.0 * M * Float64(T)) / τ_drag) : 0.0
        kL = sqrt(κ)
        kT = sqrt(κ)

        @inbounds ηD_vals[i] = ηD
        @inbounds kL_vals[i] = kL
        @inbounds kT_vals[i] = kT

        # proper-time dilation Δt* = Δt·E*/E_lab = Δt/(γ(1 + v·k_r/E*))
        dil = 1.0
        if proper_time_kicks && VxField !== nothing
            # 2-D background: the flow vector
            p2_all = 0.0
            for d in 1:dimensions
                @inbounds p2_all += momenta[d, i]^2
            end
            dil = _proper_time_dil_2d_cuda(xgrid, ygrid, tgrid, VxField, VyField, positions[1, i],
                                           size(positions,1) >= 2 ? positions[2, i] : 0.0, steps * Δt + initial_time,
                                           momenta[1, i], size(momenta,1) >= 2 ? momenta[2, i] : 0.0,
                                           CUDA.sqrt(p2_all + M * M))
        elseif proper_time_kicks
            v = _bg_flowmag_cuda(xgrid, ygrid, tgrid, Vfield, VxField, VyField, positions[1, i],
                                 size(positions,1) >= 2 ? positions[2, i] : 0.0, r, steps * Δt + initial_time)
            v = v > 0.999999 ? 0.999999 : (v < -0.999999 ? -0.999999 : Float64(v))
            γv = 1.0 / sqrt(1.0 - v * v)
            kr = 0.0
            for d in 1:size(positions, 1)
                kr += momenta[d, i] * positions[d, i]
            end
            kr /= (r > 1e-12 ? r : 1e-12)
            p2_all = 0.0
            for d in 1:dimensions
                p2_all += momenta[d, i]^2
            end
            Estar = sqrt(p2_all + M^2)
            den = γv * (1.0 + v * kr / Estar)
            dil = 1.0 / (den > 1e-6 ? den : 1e-6)
        end

        if radial_mode
            # radial mode: Euler step, noise projected along p̂
            p_sq = 0.0
            for d in 1:dimensions
                p_sq += momenta[d, i]^2
            end
            p = sqrt(p_sq)
            @inbounds p_mags[i] = p

            # unit vector along p, random if p ≈ 0
            for d in 1:dimensions
                @inbounds p_units[d, i] = p < eps(Float64) ? random_directions[d, i] :
                                                              momenta[d, i] / p
            end

            # η_eff = η_D·M/E makes the Jüttner distribution stationary
            E_LRF_r = sqrt(p_sq + M^2)
            η_eff_r = relativistic ? ηD * M / E_LRF_r : ηD   # non-relativistic: constant drag ⇒ Maxwell

            for d in 1:dimensions
                det_term = -η_eff_r * momenta[d, i] * (Δt * dil)

                sto_term = 0.0
                for j in 1:dimensions
                    sto_term += (kL - kT) * p_units[d, i] * p_units[j, i] * ξ[j, i] +
                                kT * (d == j ? 1.0 : 0.0) * ξ[j, i]
                end

                @inbounds deterministic_terms[d, i] = det_term
                @inbounds stochastic_terms[d, i]    = sto_term * sqrt(dil)
            end

        else
            # Cartesian mode: exact OU step with η_eff = η_D·M/E and κ = 2MTη_D, for which the Jüttner
            # distribution is stationary
            if ηD > 0.0 && Δt > 0.0
                p2_lrf = 0.0
                for d in 1:dimensions
                    p2_lrf += momenta[d, i]^2
                end
                E_LRF   = sqrt(p2_lrf + M^2)
                η_eff   = relativistic ? ηD * M / E_LRF : ηD    # drag at the start of the step
                if integrator_mode == Int32(1)
                    # Drift midpoint: a noise-free half step to p_mid, η_eff at p_mid, then the full OU
                    # step with that η_eff. Without the noise the half step can only lower |p|, which is
                    # the origin of the larger bias of this mode.
                    a_half = exp(-η_eff * (0.5 * Δt * dil))
                    p2_mid = 0.0
                    for d in 1:dimensions
                        pm = a_half * momenta[d, i]
                        p2_mid += pm * pm
                    end
                    E_mid = sqrt(p2_mid + M^2)
                    η_eff = relativistic ? ηD * M / E_mid : ηD   # drag at the midpoint
                end
                # a uses the proper step Δt·dil, the prefactor the lab Δt, because the update kernel
                # multiplies by √Δt. The stationary variance is κ/(2η_eff) for any dil.
                a       = exp(-η_eff * Δt * dil)
                noise_pref = kT * sqrt((1.0 - a * a) / (2.0 * η_eff * Δt))
                for d in 1:dimensions
                    @inbounds deterministic_terms[d, i] = (a - 1.0) * momenta[d, i]
                    @inbounds stochastic_terms[d, i]    = noise_pref * ξ[d, i]
                end
            else
                for d in 1:dimensions
                    @inbounds deterministic_terms[d, i] = 0.0
                    @inbounds stochastic_terms[d, i]    = kT * ξ[d, i]
                end
            end
        end
    end
    return
end

"""
    kernel_compute_forces_kappa_gpu!

Device twin of `kernel_compute_forces_kappa_cpu!`: κ_L(p, T) ≠ κ_T(p, T) from the host-built table
(`build_kappa_table`, uploaded as `kvals`). The step per particle is `KappaLaws.kappa_step!`, shared with
the CPU kernel.
"""
@inline function kernel_compute_forces_kappa_gpu!(
    TemperatureEvolution, xgrid, tgrid,
    momenta, positions,
    ξ, deterministic_terms, stochastic_terms,
    Δt, m, dimensions, N_particles, steps, initial_time,
    tau_Tmin::Float64, tau_invdT::Float64, tau_vals,
    kvals, k_invdp::Float64, k_np::Int, k_Tmin::Float64, k_invdT::Float64, k_nT::Int,
    proper_time_kicks::Bool, Vfield,
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        M = Float64(m)
        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += positions[d, i]^2
        end
        r = sqrt(r2)
        t_now = steps * Δt + initial_time
        T = _bg_scalar_cuda(xgrid, ygrid, tgrid, TemperatureEvolution, positions[1, i],
                            size(positions,1) >= 2 ? positions[2, i] : 0.0, r, t_now)
        T = T > 0.0 ? Float64(T) : 0.0
        τ_drag = _eval_time_spline_cuda(T, tau_Tmin, tau_invdT, tau_vals)
        κ0 = (τ_drag > 0.0 && isfinite(τ_drag)) ? (2.0 * M * T) / τ_drag : 0.0

        dil = 1.0
        if proper_time_kicks
            p2_all = 0.0
            for d in 1:dimensions
                @inbounds p2_all += momenta[d, i]^2
            end
            Estar = sqrt(p2_all + M * M)
            if VxField !== nothing
                dil = _proper_time_dil_2d_cuda(xgrid, ygrid, tgrid, VxField, VyField, positions[1, i],
                                               size(positions,1) >= 2 ? positions[2, i] : 0.0, t_now,
                                               momenta[1, i], size(momenta,1) >= 2 ? momenta[2, i] : 0.0, Estar)
            else
                v = _bg_flowmag_cuda(xgrid, ygrid, tgrid, Vfield, VxField, VyField, positions[1, i],
                                     size(positions,1) >= 2 ? positions[2, i] : 0.0, r, t_now)
                v = v > 0.999999 ? 0.999999 : (v < -0.999999 ? -0.999999 : Float64(v))
                γv = 1.0 / sqrt(1.0 - v * v)
                kr = 0.0
                for d in 1:size(positions, 1)
                    kr += momenta[d, i] * positions[d, i]
                end
                kr /= (r > 1e-12 ? r : 1e-12)
                den = γv * (1.0 + v * kr / Estar)
                dil = 1.0 / (den > 1e-6 ? den : 1e-6)
            end
        end

        kappa_step!(momenta, ξ, deterministic_terms, stochastic_terms, i, dimensions, κ0, dil,
                    Float64(Δt), M, T, kvals, k_invdp, k_np, k_Tmin, k_invdT, k_nT)
    end
    return
end

"""
    kernel_update_momenta_LRF_gpu!

Device twin of `kernel_update_momenta_LRF_cpu!`: `p += deterministic + √Δt·stochastic`.
"""
@inline function kernel_update_momenta_LRF_gpu!(
    momenta, deterministic_terms, stochastic_terms,
    Δt, dimensions, N_particles
    )
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        for d in 1:dimensions
            Δp = @inbounds deterministic_terms[d, i] + sqrt(Δt) * stochastic_terms[d, i]
            @inbounds momenta[d, i] += Δp
        end
    end
    return
end

"""
    kernel_bjorken_redshift_gpu!

Device twin of `kernel_bjorken_redshift_cpu!`: `p_z ← p_z·τ_a/(τ_a + Δt)` with `τ_a = t0 + (step−1)Δt`.
"""
@inline function kernel_bjorken_redshift_gpu!(momenta, pz_row::Int, steps, Δt::Float64, initial_time::Float64, N_particles::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        τa = initial_time + (steps - 1) * Δt
        if τa > 0.0
            @inbounds momenta[pz_row, i] *= τa / (τa + Δt)
        end
    end
    return
end

"""
    kernel_accumulate_eta_s_gpu!

Device twin of `kernel_accumulate_eta_s_cpu!`: `η_s += dlogtau·p_z*/E*` with `dlogtau = log(τ_b/τ_a)` and
`E* = √(m² + Σ_{d≤pdim} p_d²)`.
"""
@inline function kernel_accumulate_eta_s_gpu!(eta_s, momenta, m::Float64, dlogtau::Float64,
                                              N_particles::Int, pdim::Int)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        p2 = 0.0
        for d in 1:pdim
            @inbounds p2 += momenta[d, i]^2
        end
        @inbounds eta_s[i] += dlogtau * momenta[3, i] / sqrt(p2 + m * m)
    end
    return
end

"""
    kernel_update_positions_gpu!

Device twin of `kernel_update_positions_cpu!`: `x += Δt·p/E` or `Δt·p/m`, with optional position diffusion
and reflection at `r = xgrid[end]`.
"""
@inline function kernel_update_positions_gpu!(
    positions,
    momenta,
    m::Float64,
    Δt::Float64,
    N_particles::Int,
    steps::Int,
    initial_time::Float64,
    xgrid,
    tgrid,
    Tfield,
    DsT::Float64,
    dimensions::Int,
    radial_mode::Bool,
    position_diffusion::Bool,
    reflecting_boundary::Bool,
    random_normals,  # pre-generated normals for the position diffusion
    relativistic::Bool,
    momentum_dimensions::Int = dimensions,   # momentum rows; only E uses the longitudinal one
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing,
)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N_particles
        r_max = length(xgrid) >= 1 ? xgrid[end] : 0.0
        dr0 = (length(xgrid) >= 2) ? CUDA.abs(xgrid[2] - xgrid[1]) : 0.0
        r_axis_eps = CUDA.max(1e-12, 0.5 * dr0)
        # energy
        E2 = m * m
        for d in 1:momentum_dimensions
            E2 += momenta[d, idx]^2
        end
        E = relativistic ? CUDA.sqrt(E2) : m   # streaming velocity p/E, or p/m

        if radial_mode
            r = positions[1, idx]
            pr = momenta[1, idx]

            r_abs  = CUDA.abs(r)
            r_safe = (r_abs < r_axis_eps) ? r_axis_eps : r_abs

            dr = (pr / E) * Δt

            if position_diffusion
                T = _bg_scalar_cuda(xgrid, ygrid, tgrid, Tfield, positions[1, idx],
                                    size(positions,1) >= 2 ? positions[2, idx] : 0.0, r_safe, steps * Δt + initial_time)
                # D_s = DsT/T in GeV⁻¹, converted to fm
                D = (DsT / (T > eps(Float64) ? T : eps(Float64))) / fmGeV
                if D > 0.0
                    ξ = random_normals[1, idx]
                    dr += (D / r_safe) * Δt + CUDA.sqrt(2.0 * D * Δt) * ξ
                end
            end

            # reflection at r = 0
            r_new = r + dr
            if r_new < 0.0
                r_new = -r_new
                @inbounds momenta[1, idx] = -momenta[1, idx]
            end

            if reflecting_boundary && r_max > 0.0 && r_new > r_max
                r_new = 2.0 * r_max - r_new
                @inbounds momenta[1, idx] = -momenta[1, idx]
                if r_new < 0.0
                    r_new = -r_new
                    @inbounds momenta[1, idx] = -momenta[1, idx]
                end
            end

            @inbounds positions[1, idx] = r_new

        else
            # Cartesian update
            for d in 1:dimensions
                @inbounds positions[d, idx] += Δt * momenta[d, idx] / E
            end

            if position_diffusion
                # diffusion in coordinate space: x_d → x_d + √(2DΔt)·ξ_d, D = DsT/T(r, τ)
                r2 = 0.0
                for d in 1:dimensions
                    r2 += positions[d, idx]^2
                end
                r = CUDA.sqrt(r2)
                T = _bg_scalar_cuda(xgrid, ygrid, tgrid, Tfield, positions[1, idx],
                                    size(positions,1) >= 2 ? positions[2, idx] : 0.0, r, steps * Δt + initial_time)
                # D_s = DsT/T in GeV⁻¹, converted to fm
                D = (DsT / (T > eps(Float64) ? T : eps(Float64))) / fmGeV
                if D > 0.0
                    σ = CUDA.sqrt(2.0 * D * Δt)
                    for d in 1:dimensions
                        @inbounds positions[d, idx] += σ * random_normals[d, idx]
                    end
                end
            end

            if reflecting_boundary && r_max > 0.0
                r2 = 0.0
                for d in 1:dimensions
                    r2 += positions[d, idx]^2
                end
                r_now = CUDA.sqrt(r2)
                if r_now > r_max
                    invr = 1.0 / CUDA.max(r_now, r_axis_eps)

                    ppar = 0.0
                    for d in 1:dimensions
                        ppar += momenta[d, idx] * (positions[d, idx] * invr)
                    end
                    for d in 1:dimensions
                        @inbounds momenta[d, idx] -= 2.0 * ppar * (positions[d, idx] * invr)
                    end

                    scale = (2.0 * r_max - r_now) * invr
                    for d in 1:dimensions
                        @inbounds positions[d, idx] *= scale
                    end
                end
            end
        end
    end
    return
end

"""
    kernel_save_momenta_gpu!

Store `momenta` as snapshot `save_idx` of the flat history array.
"""
@inline function kernel_save_momenta_gpu!(
    momenta_history::CuDeviceMatrix{Float64},
    current_momentum,
    save_idx::Int,
    N_particles::Int,
    dimensions::Int,
    )
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N_particles
        col_offset = (save_idx - 1) * N_particles
        for d in 1:dimensions
            @inbounds momenta_history[d, col_offset + idx] = current_momentum[d, idx]
        end
    end
    return
end

"""
    kernel_save_positions_gpu!

Store `positions` as snapshot `save_idx` of the flat history array.
"""
@inline function kernel_save_positions_gpu!(
    position_history::CuDeviceMatrix{Float64},
    current_positions,
    save_idx::Int,
    N_particles::Int,
    dimensions::Int
    )
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N_particles
        col_offset = (save_idx - 1) * N_particles
        for d in 1:dimensions
            @inbounds position_history[d, col_offset + idx] = current_positions[d, idx]
        end
    end
    return
end

"""
    kernel_capture_freezeout_gpu!

Record the freeze-out crossing of each particle while the run goes on. A particle above `Tfo` caches its
state. On its first step below, position, momentum and τ are stored, interpolated linearly in T to
`T = Tfo` (`interp = true`) or as they are. Memory scales with N, since no history is stored. The particle
keeps propagating afterwards.
"""
@inline function kernel_capture_freezeout_gpu!(
    fo_pos, fo_mom, fo_tau, fo_flag, last_pos, last_mom, last_tau, last_T,
    positions, momenta, xgrid, tgrid, Tfield, Tfo::Float64,
    N_particles::Int, steps::Int, Δt::Float64, initial_time::Float64,
    dimensions::Int, radial_mode::Bool, interp::Bool,
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N_particles
        @inbounds if fo_flag[idx] == 0.0
            r = 0.0
            if radial_mode
                @inbounds r = CUDA.abs(positions[1, idx])
            else
                r2 = 0.0
                for d in 1:dimensions
                    @inbounds r2 += positions[d, idx]^2
                end
                r = CUDA.sqrt(r2)
            end
            τ = steps * Δt + initial_time
            T = _bg_scalar_cuda(xgrid, ygrid, tgrid, Tfield, positions[1, idx],
                                size(positions,1) >= 2 ? positions[2, idx] : 0.0, r, τ)
            if T < Tfo
                Tl = last_T[idx]
                # frac = 1 stores the current state
                frac = (interp && Tl > Tfo && Tl > T) ? (Tl - Tfo) / (Tl - T) : 1.0
                for d in 1:dimensions
                    @inbounds fo_pos[d, idx] = last_pos[d, idx] + frac * (positions[d, idx] - last_pos[d, idx])
                end
                for d in 1:size(momenta, 1)
                    @inbounds fo_mom[d, idx] = last_mom[d, idx] + frac * (momenta[d, idx] - last_mom[d, idx])
                end
                @inbounds fo_tau[idx] = last_tau[idx] + frac * (τ - last_tau[idx])
                @inbounds fo_flag[idx] = 1.0
            else
                # above Tfo: cache the state for the interpolation
                for d in 1:dimensions
                    @inbounds last_pos[d, idx] = positions[d, idx]
                end
                for d in 1:size(momenta, 1)
                    @inbounds last_mom[d, idx] = momenta[d, idx]
                end
                @inbounds last_tau[idx] = τ
                @inbounds last_T[idx] = T
            end
        end
    end
    return
end

"""
    kernel_rta_collision_gpu!

Device twin of `kernel_rta_collision_cpu!`: with probability `1 − e^{−Δt/τ_n(T)}` re-draw the rest-frame
momentum from the local isotropic Jüttner distribution. |p*| comes from the inverse-CDF table of
`build_juttner_invcdf` instead of a rejection loop, so every thread does the same work. `tau_vals` must be
the current-time spline from `build_taun_current_spline`. `dimensions` is the number of momentum rows.

The random numbers are drawn before the launch: `u_collide[i]` ~ U(0,1) decides the collision,
`u_sample[i]` ~ U(0,1) draws |p*|, and `dir_gauss[d, i]` ~ N(0,1) gives the direction (its sign in
`radial_mode`).
"""
@inline function kernel_rta_collision_gpu!(
    momenta, positions, xgrid, tgrid, Tfield,
    Δt::Float64, m::Float64, N_particles::Int, steps, initial_time::Float64, DsT::Float64,
    tau_Tmin::Float64, tau_invdT::Float64, tau_vals,
    invCDF, nU::Int, nT::Int, Ttab_min::Float64, Ttab_invdT::Float64,
    dimensions::Int, radial_mode::Bool,
    u_collide, u_sample, dir_gauss,
    proper_time_kicks::Bool = false, Vfield = nothing,   # collide over the proper time
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= N_particles
        M = m
        # local radius and temperature
        r = 0.0
        if radial_mode
            @inbounds r = CUDA.abs(positions[1, i])
        else
            r2 = 0.0
            for d in 1:size(positions, 1)       # `dimensions` = momentum rows below
                @inbounds r2 += positions[d, i]^2
            end
            r = CUDA.sqrt(r2)
        end
        T = _bg_scalar_cuda(xgrid, ygrid, tgrid, Tfield, positions[1, i],
                            size(positions,1) >= 2 ? positions[2, i] : 0.0, r, steps * Δt + initial_time)
        Tpos = T > 0.0 ? T : 0.0

        # the diffusion-current time, from build_taun_current_spline
        τn = (DsT > 0.0 && Tpos > 0.0) ? _eval_time_spline_cuda(Tpos, tau_Tmin, tau_invdT, tau_vals) : 0.0

        # proper-time dilation, as in kernel_compute_all_forces_gpu!
        dil = 1.0
        if proper_time_kicks && VxField !== nothing
            # 2-D background: the flow vector
            p2_all = 0.0
            for d in 1:dimensions
                @inbounds p2_all += momenta[d, i]^2
            end
            dil = _proper_time_dil_2d_cuda(xgrid, ygrid, tgrid, VxField, VyField, positions[1, i],
                                           size(positions,1) >= 2 ? positions[2, i] : 0.0, steps * Δt + initial_time,
                                           momenta[1, i], size(momenta,1) >= 2 ? momenta[2, i] : 0.0,
                                           CUDA.sqrt(p2_all + M * M))
        elseif proper_time_kicks && (Vfield !== nothing || VxField !== nothing)
            v = _bg_flowmag_cuda(xgrid, ygrid, tgrid, Vfield, VxField, VyField, positions[1, i],
                                 size(positions,1) >= 2 ? positions[2, i] : 0.0, r, steps * Δt + initial_time)
            v = v > 0.999999 ? 0.999999 : (v < -0.999999 ? -0.999999 : Float64(v))
            γv = 1.0 / CUDA.sqrt(1.0 - v * v)
            kr = 0.0
            for d in 1:size(positions, 1)
                @inbounds kr += momenta[d, i] * positions[d, i]
            end
            kr /= (r > 1e-12 ? r : 1e-12)
            p2_all = 0.0
            for d in 1:dimensions
                @inbounds p2_all += momenta[d, i]^2
            end
            Estar = CUDA.sqrt(p2_all + M * M)
            den = γv * (1.0 + v * kr / Estar)
            dil = 1.0 / (den > 1e-6 ? den : 1e-6)
        end

        # exponential collision probability over the step, as on the CPU
        Pcol = (τn > 0.0 && isfinite(τn)) ? clamp(-CUDA.expm1(-Δt * dil / τn), 0.0, 1.0) : 1.0

        @inbounds uc = u_collide[i]
        if uc < Pcol
            @inbounds us = u_sample[i]
            pstar = _juttner_invcdf_lookup(invCDF, nU, nT, Ttab_min, Ttab_invdT, us, Tpos)
            if radial_mode
                # signed radial magnitude, the sign from a Gaussian
                @inbounds g1 = dir_gauss[1, i]
                s = g1 < 0.0 ? -1.0 : 1.0
                @inbounds momenta[1, i] = s * pstar
            else
                nrm2 = 0.0
                for d in 1:dimensions
                    @inbounds g = dir_gauss[d, i]
                    nrm2 += g * g
                end
                inv = pstar / CUDA.sqrt(nrm2 > 1e-300 ? nrm2 : 1e-300)
                for d in 1:dimensions
                    @inbounds momenta[d, i] = dir_gauss[d, i] * inv
                end
            end
        end
    end
    return
end

"""
    kernel_set_to_fluid_velocity_gpu!

Device twin of `kernel_set_to_fluid_velocity_cpu!`: the comoving limit, `m·γ·v` along the flow
(`relativistic`) or `m·v`.
"""
@inline function kernel_set_to_fluid_velocity_gpu!(
    momenta,
    positions,
    xgrid,
    tgrid,
    VelocityEvolution,
    m::Float64,
    N_particles::Int,
    steps::Int,
    Δt::Float64,
    initial_time::Float64,
    radial_mode::Bool,
    relativistic::Bool = true,     # false: m·v instead of m·γ·v
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing
    )
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= N_particles
        if radial_mode
            # positions is (1, N)
            r = positions[1, idx]
        else
            # positions is (2, N)
            x = positions[1, idx]
            y = positions[2, idx]
            r = CUDA.sqrt(x * x + y * y)
        end

        if r < eps(Float64)  # avoid divide-by-zero
            return
        end

        # the fluid is longitudinally comoving in Milne coordinates, so p_z* = 0
        @inbounds for d in 3:size(momenta, 1)
            momenta[d, idx] = 0.0
        end

        τ_now = steps * Δt + initial_time
        local v::Float64, dirx::Float64, diry::Float64
        if VxField !== nothing
            vx = interpolate_3d_cuda(xgrid, ygrid, tgrid, VxField, positions[1, idx],
                                     size(positions,1) >= 2 ? positions[2, idx] : 0.0, τ_now)
            vy = interpolate_3d_cuda(xgrid, ygrid, tgrid, VyField, positions[1, idx],
                                     size(positions,1) >= 2 ? positions[2, idx] : 0.0, τ_now)
            v = CUDA.sqrt(vx*vx + vy*vy)
            dirx = v < eps(Float64) ? 0.0 : vx/v
            diry = v < eps(Float64) ? 0.0 : vy/v
        else
            v = interpolate_2d_cuda(xgrid, tgrid, VelocityEvolution, r, τ_now)
            dirx = positions[1, idx]/r
            diry = size(positions,1) >= 2 ? positions[2, idx]/r : 0.0
        end

        if !relativistic
            if radial_mode
                @inbounds momenta[1, idx] = m * v
            else
                @inbounds momenta[1, idx] = m * v * dirx
                @inbounds momenta[2, idx] = m * v * diry
            end
            return
        end

        # |v| clamped below 1
        vmax = CUDA.sqrt(1.0 - 1e-12)
        v = v < -vmax ? -vmax : (v > vmax ? vmax : v)
        γ = 1.0 / CUDA.sqrt(1.0 - v * v + 1e-10)

        if radial_mode
            # radial mode
            @inbounds momenta[1, idx] = m * γ * v

        else
            # Cartesian mode: along the flow
            @inbounds momenta[1, idx] = m * γ * v * dirx
            @inbounds momenta[2, idx] = m * γ * v * diry
        end
    end
    return
end

end # module KernelsGPU
