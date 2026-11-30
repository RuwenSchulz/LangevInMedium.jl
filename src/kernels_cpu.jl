module KernelsCPU

using LinearAlgebra
using ..Constants: fmGeV
using ..Transport: eval_tau_n_spline
using ..KappaLaws: KappaTable, kappa_step!

export interpolate_2d_cpu,
    interpolate_3d_cpu,
       kernel_boost_to_rest_frame_cpu!,
       kernel_boost_to_lab_frame_cpu!,
       kernel_compute_all_forces_cpu!,
       kernel_compute_forces_kappa_cpu!,
       kernel_update_momenta_LRF_cpu!,
       kernel_bjorken_redshift_cpu!,
       kernel_accumulate_eta_s_cpu!,
       kernel_rta_collision_cpu!,
       kernel_update_positions_cpu!,
       kernel_save_snapshot_cpu!,
       kernel_save_momenta_cpu!,
       kernel_save_positions_cpu!,
       kernel_set_to_fluid_velocity_cpu!

"""
    interpolate_2d_cpu(x, y, values, xi, yi)

Bilinear lookup of a tabulated field `values[i, j]` on `(x[i], y[j])` at `(xi, yi)`. The query point
is clamped to the table, so a point outside it reads the edge value. Degenerate cells (`x1 == x0`)
return the node value.
"""
function interpolate_2d_cpu(x, y, values, xi, yi)
    # Clamp to the table. Extrapolating can give T < 0 or |v| > 1 and then NaN in γ.
    xi = clamp(xi, first(x), last(x))
    yi = clamp(yi, first(y), last(y))

    i = searchsortedlast(x, xi)
    j = searchsortedlast(y, yi)

    i = clamp(i, 1, length(x) - 1)
    j = clamp(j, 1, length(y) - 1)

    x0, x1 = x[i], x[i + 1]
    y0, y1 = y[j], y[j + 1]

    v00, v10 = values[i, j], values[i + 1, j]
    v01, v11 = values[i, j + 1], values[i + 1, j + 1]

    dx = (x1 - x0)
    dy = (y1 - y0)
    xd = abs(dx) < eps() ? 0.0 : (xi - x0) / dx
    yd = abs(dy) < eps() ? 0.0 : (yi - y0) / dy

    c0 = v00 * (1 - xd) + v10 * xd
    c1 = v01 * (1 - xd) + v11 * xd

    return c0 * (1 - yd) + c1 * yd
end

"""
    _bg_flowmag(xgrid, ygrid, tgrid, Vfield, VxField, VyField, x, y, r, t)

Flow magnitude at a particle: the radial table `Vfield[r, t]`, or `|(v^x, v^y)|` on a 2-D background.
"""
@inline function _bg_flowmag(xgrid, ygrid, tgrid, Vfield, VxField, VyField, x, y, r, t)
    if VxField === nothing
        return interpolate_2d_cpu(xgrid, tgrid, Vfield, r, t)
    end
    vx = interpolate_3d_cpu(xgrid, ygrid, tgrid, VxField, x, y, t)
    vy = interpolate_3d_cpu(xgrid, ygrid, tgrid, VyField, x, y, t)
    return sqrt(vx*vx + vy*vy)
end

"""
    _proper_time_dil_2d(xgrid, ygrid, tgrid, VxField, VyField, x, y, t, k1, k2, Estar)

The proper-time dilation E*/E_lab = 1/(γ(1 + v⃗·k⃗/E*)) on a 2-D background. The flow is the vector
(v^x, v^y) at the particle, (k1, k2) the rest-frame transverse momentum and `Estar` the full
rest-frame energy. The radial path uses |v|·k·r̂, which is the same quantity when the flow points
along r̂. |v| is clamped at 0.999999 by scaling the vector. GPU twin: `_proper_time_dil_2d_cuda`.
"""
@inline function _proper_time_dil_2d(xgrid, ygrid, tgrid, VxField, VyField, x, y, t, k1, k2, Estar)
    vx = interpolate_3d_cpu(xgrid, ygrid, tgrid, VxField, x, y, t)
    vy = interpolate_3d_cpu(xgrid, ygrid, tgrid, VyField, x, y, t)
    v2 = vx * vx + vy * vy
    if v2 > 0.999999 * 0.999999
        s = 0.999999 / sqrt(v2)
        vx *= s; vy *= s; v2 = 0.999999 * 0.999999
    end
    γv = 1.0 / sqrt(1.0 - v2)
    den = γv * (1.0 + (vx * k1 + vy * k2) / Estar)
    return 1.0 / (den > 1e-6 ? den : 1e-6)
end

"""
    _bg_scalar(xgrid, ygrid, tgrid, field, x, y, r, t)

Background scalar at a particle: the radial table `field[r, t]` if `ygrid === nothing`, otherwise
`field[x, y, t]`.
"""
@inline function _bg_scalar(xgrid, ygrid, tgrid, field, x, y, r, t)
    return ygrid === nothing ? interpolate_2d_cpu(xgrid, tgrid, field, r, t) :
                               interpolate_3d_cpu(xgrid, ygrid, tgrid, field, x, y, t)
end

"""
    _axis_cell(a, q) -> (i, i_next, weight)

Locate `q` on the axis `a`: the node below it, its neighbour and the blend weight. The query is
clamped to the table. A length-1 axis returns its node twice with weight 0, so a background that
does not depend on one coordinate can be passed as a single slice.

This is a top-level function because a closure inside `interpolate_3d_cpu` would share the variable
`i` with the enclosing scope and overwrite the x index.
"""
@inline function _axis_cell(a, q)
    n = length(a)
    n == 1 && return (1, 1, 0.0)
    qc = clamp(q, first(a), last(a))
    idx = clamp(searchsortedlast(a, qc), 1, n - 1)
    a0 = a[idx]; d = a[idx + 1] - a0
    return (idx, idx + 1, abs(d) < eps() ? 0.0 : (qc - a0) / d)
end

"""
    interpolate_3d_cpu(x, y, t, values, xi, yi, ti)

Trilinear lookup of a tabulated field `values[i, j, k]` on `(x[i], y[j], t[k])`, for a background
that depends on the transverse plane: `T(x, y, τ)`, `u^x(x, y, τ)`, `u^y(x, y, τ)`.

The conventions are those of `interpolate_2d_cpu`: clamped queries, the cell from
`searchsortedlast`, and the node value on a degenerate axis. On a field without y dependence the
result agrees with `interpolate_2d_cpu` to a few ulp (the y blend rounds once more), which
`test_background3d.jl` checks.
"""
function interpolate_3d_cpu(x, y, t, values, xi, yi, ti)
    i, ip, xd = _axis_cell(x, xi)
    j, jp, yd = _axis_cell(y, yi)
    k, kp, td = _axis_cell(t, ti)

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

"""
    kernel_boost_to_rest_frame_cpu!

Boost every particle's momentum from the lab into the local fluid rest frame at its own
`(r, t_now = step·Δt + t0)`: a Lorentz boost along the flow with the interpolated velocity `v`
(clamped below 1), or with `relativistic = false` the Galilean `p∥ −= m·v`. In `radial_mode`
`momenta` holds `p_r` only. `V2Evolution`/`psi2` modulate `v` in azimuth. Particles at `r < eps` are
left alone because r̂ is undefined there.
"""
function kernel_boost_to_rest_frame_cpu!(
    momenta, positions, xgrid, tgrid, VelocityEvolution,
    m, N, step, Δt, t0;
    radial_mode::Bool = false,
    V2Evolution = nothing, psi2::Float64 = 0.0,
    # 2-D background (optional): with ygrid and the u^x(x, y, t), u^y(x, y, t) tables the flow is
    # read as a vector at the particle's (x, y) instead of a magnitude along r̂. Not together with
    # V2Evolution, which models the same anisotropy.
    ygrid = nothing, VxField = nothing, VyField = nothing,
    # false: the Galilean frame change p*∥ = p∥ − m·v, with no γ, no E and no clamp on v.
    relativistic::Bool = true
    )
    @inbounds for i in 1:N
        t_now = step * Δt + t0

        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += positions[d, i]^2
        end
        r = sqrt(r2)
        if r < eps()
            continue
        end

        # local fluid velocity: magnitude v and unit vector (dirx, diry)
        local v::Float64, dirx::Float64, diry::Float64
        if VxField !== nothing
            vx = interpolate_3d_cpu(xgrid, ygrid, tgrid, VxField, positions[1, i], positions[2, i], t_now)
            vy = interpolate_3d_cpu(xgrid, ygrid, tgrid, VyField, positions[1, i], positions[2, i], t_now)
            v = sqrt(vx*vx + vy*vy)
            v < eps() && continue          # no flow, nothing to boost
            dirx = vx / v; diry = vy / v
        else
            v = interpolate_2d_cpu(xgrid, tgrid, VelocityEvolution, r, t_now)
            # optional m = 2 modulation of the radial flow: v → v(1 + 2 v2(r, t) cos 2(φ − Ψ₂))
            if V2Evolution !== nothing && size(positions, 1) >= 2
                v2m = interpolate_2d_cpu(xgrid, tgrid, V2Evolution, r, t_now)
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
                momenta[1, i] -= m * v
            else
                momenta[1, i] -= m * v * dirx
                momenta[2, i] -= m * v * diry
            end
            continue
        end

        # guard against |v| ≥ 1 from the table
        vmax = sqrt(1.0 - 1e-12)
        v = clamp(v, -vmax, vmax)
        v2 = v * v
        γ  = 1.0 / sqrt(1.0 - v2 + 1e-10)

        # particle energy
        p2 = 0.0
        for d in 1:size(momenta, 1)
            p2 += momenta[d, i]^2
        end
        E = sqrt(p2 + m^2)

        if radial_mode
            VxField === nothing || error("radial_mode is incompatible with a 2-D background: p_r alone cannot represent a boost along a non-radial flow")
            # radial mode: p_r only
            momenta[1, i] = γ * (momenta[1, i] - v * E)

        else
            # Cartesian mode
            if size(positions, 1) < 2
                error("Cartesian boost requires at least 2D positions")
            end

            # decompose along the flow direction (r̂ on a radial background)
            rhatx, rhaty = dirx, diry

            px, py = momenta[1, i], momenta[2, i]
            p_parallel = px * rhatx + py * rhaty
            p_perp_x = px - p_parallel * rhatx
            p_perp_y = py - p_parallel * rhaty

            p_parallel_new = γ * (p_parallel - v * E)

            momenta[1, i] = p_parallel_new * rhatx + p_perp_x
            momenta[2, i] = p_parallel_new * rhaty + p_perp_y
        end
    end
    return nothing
end

"""
    kernel_boost_to_lab_frame_cpu!

Inverse of `kernel_boost_to_rest_frame_cpu!` at the same `(r, t_now)`: rest-frame momenta back to the
lab. Called once at t0 on the sampled rest-frame momenta and after every momentum update. Same
switches (`relativistic`, `radial_mode`, `V2Evolution`).
"""
function kernel_boost_to_lab_frame_cpu!(
    momenta, positions, xgrid, tgrid, VelocityEvolution,
    m, N, step, Δt, t0;
    radial_mode::Bool = false,
    V2Evolution = nothing, psi2::Float64 = 0.0,
    # 2-D background (optional), as in kernel_boost_to_rest_frame_cpu!
    ygrid = nothing, VxField = nothing, VyField = nothing,
    relativistic::Bool = true          # false: Galilean, p∥ += m·v
    )
    @inbounds for i in 1:N
        r2 = 0.0
        for d in 1:size(positions, 1)
            r2 += positions[d, i]^2
        end
        r = sqrt(r2)
        if r < eps()
            continue
        end

        t_now = step * Δt + t0
        # local fluid velocity: magnitude v and unit vector (dirx, diry)
        local v::Float64, dirx::Float64, diry::Float64
        if VxField !== nothing
            vx = interpolate_3d_cpu(xgrid, ygrid, tgrid, VxField, positions[1, i], positions[2, i], t_now)
            vy = interpolate_3d_cpu(xgrid, ygrid, tgrid, VyField, positions[1, i], positions[2, i], t_now)
            v = sqrt(vx*vx + vy*vy)
            v < eps() && continue          # no flow, nothing to boost
            dirx = vx / v; diry = vy / v
        else
            v = interpolate_2d_cpu(xgrid, tgrid, VelocityEvolution, r, t_now)
            # optional m = 2 modulation, the same as in the rest-frame boost
            if V2Evolution !== nothing && size(positions, 1) >= 2
                v2m = interpolate_2d_cpu(xgrid, tgrid, V2Evolution, r, t_now)
                φ = atan(positions[2, i], positions[1, i])
                v *= (1.0 + 2.0 * v2m * cos(2.0 * (φ - psi2)))
            end
            # radial_mode has one position row, so positions[2, i] does not exist there
            dirx = positions[1, i] / r
            diry = size(positions, 1) >= 2 ? positions[2, i] / r : 0.0
        end

        if !relativistic
            if radial_mode
                momenta[1, i] += m * v
            else
                momenta[1, i] += m * v * dirx
                momenta[2, i] += m * v * diry
            end
            continue
        end

        vmax = sqrt(1.0 - 1e-12)
        v = clamp(v, -vmax, vmax)
        v2 = v * v
        γ  = 1.0 / sqrt(1.0 - v2 + 1e-10)

        # particle energy in the rest frame
        p2 = 0.0
        for d in 1:size(momenta, 1)
            p2 += momenta[d, i]^2
        end
        E = sqrt(p2 + m^2)

        if radial_mode
            # radial mode: p_r only
            momenta[1, i] = γ * (momenta[1, i] + v * E)

        else
            # Cartesian mode
            if size(positions, 1) < 2
                error("Cartesian boost requires at least 2D positions")
            end

            # decompose along the flow direction (r̂ on a radial background)
            rhatx, rhaty = dirx, diry

            px, py = momenta[1, i], momenta[2, i]
            p_parallel = px * rhatx + py * rhaty
            p_perp_x = px - p_parallel * rhatx
            p_perp_y = py - p_parallel * rhaty

            # opposite sign to the rest-frame boost
            p_parallel_new = γ * (p_parallel + v * E)

            momenta[1, i] = p_parallel_new * rhatx + p_perp_x
            momenta[2, i] = p_parallel_new * rhaty + p_perp_y
        end
    end
    return nothing
end

"""
    kernel_compute_all_forces_cpu!

Drag and noise of the exact Ornstein–Uhlenbeck step in the rest frame, per particle.

The kernel reads `T(r, t)` and the drag time `τ_drag(T)` from the spline
`(tau_Tmin, tau_invdT, tau_vals)` built by `build_tau_drag_spline`. It sets `η_D = 1/τ_drag`,
`κ = 2MT/τ_drag` and `η_eff = η_D·M/E` (`relativistic`) or `η_D`, and writes

    deterministic_terms = (a − 1)·p,                         a = e^{−η_eff Δt}
    stochastic_terms    = √κ·√((1 − a²)/(2η_eff Δt))·ξ

so that `kernel_update_momenta_LRF_cpu!` reproduces the stationary variance `κ/(2η_eff)` at any Δt.
In the Galilean branch this is `MT`. With `relativistic = true` it is `T·E`, the equipartition
⟨p_i²⟩ = T⟨E⟩ of the Jüttner distribution, at fixed E. Since E is read at the start of the step, the
relativistic branch has an O(ηΔt) bias on ⟨p²⟩ (docs/NOTES.md, "Known biases and limits"). The
Galilean branch has none.

`radial_mode` uses the Euler form. The noise there is isotropic (`kL == kT == √κ`), so `p_mags`,
`p_units` and `random_directions` do not affect the result. Anisotropic diffusion is the separate
kernel `kernel_compute_forces_kappa_cpu!`.
"""
function kernel_compute_all_forces_cpu!(
    Tfield, xgrid, tgrid,
    momenta, positions,
    p_mags, p_units,       # used only in radial mode
    ηD_vals, kL_vals, kT_vals,
    ξ, deterministic_terms, stochastic_terms,
    Δt, m, random_directions,
    dimensions, N, step, t0, DsT;
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing,
    tau_Tmin::Float64,
    tau_invdT::Float64,
    tau_vals::AbstractVector{<:Real},
    radial_mode::Bool = false,
    relativistic::Bool = true,
    # Kick over the particle's proper time Δt* = Δt·E*/E_lab = Δt/(γ(1 + v·k_r/E*)). With the lab Δt
    # the stationary state on a flowing background is f_J/(γ(1 + v·v_r)), which carries a spurious
    # inward current ν^r/n ≈ −γ v ⟨v_r²⟩. Streaming and boosts stay per lab time. Default false.
    proper_time_kicks::Bool = false,
    Vfield::Union{Nothing,AbstractMatrix} = nothing
 )
    M = m
    # The flow comes from Vfield on a radial background and from (VxField, VyField) on a 2-D one.
    proper_time_kicks && Vfield === nothing && VxField === nothing &&
        error("kernel_compute_all_forces_cpu!: proper_time_kicks needs the velocity field " *
              "(scalar Vfield on a radial background, or the (VxField, VyField) pair on a 2-D one)")

    @inbounds for i in 1:N
        # Radius by an explicit loop: slicing positions[:, i] would allocate for every particle.
        r2_i = 0.0
        for d in 1:size(positions, 1)
            r2_i += positions[d, i]^2
        end
        r = sqrt(r2_i)
        T = _bg_scalar(xgrid, ygrid, tgrid, Tfield, positions[1, i],
                       size(positions,1) >= 2 ? positions[2, i] : 0.0, r, step * Δt + t0)
        T = max(float(T), 0.0)

        DsT_safe = DsT <= 0 ? 0.0 : DsT

        # τ_drag = M·DsT/T² from the drag spline (fm). This is the drag time, not tau_n_main3. The
        # current time follows from it, because the ℓ = 1 mode decays at η_D·K₂/K₃ (see `tau_drag`).
        τ_drag = DsT_safe == 0.0 ? 0.0 : eval_tau_n_spline(T, tau_Tmin, tau_invdT, tau_vals)

        # Einstein relation and fluctuation–dissipation, both from the same drag time:
        #   η_D = 1/τ_drag        [1/fm]       ⇒  D_s = T/(M η_D) = DsT/T
        #   κ   = 2MT/τ_drag      [GeV²/fm]    ⇒  D_s = 2T²/κ   (Eq. 11 of arXiv:2205.07692)
        ηD = (τ_drag > 0.0 && isfinite(τ_drag)) ? (1.0 / τ_drag) : 0.0
        κ  = (τ_drag > 0.0 && isfinite(τ_drag)) ? ((2.0 * M * T) / τ_drag) : 0.0
        kL = sqrt(κ)
        kT = sqrt(κ)

        ηD_vals[i], kL_vals[i], kT_vals[i] = ηD, kL, kT

        # proper-time dilation; k_r is the rest-frame radial momentum and E* the full rest-frame energy
        dil = 1.0
        if proper_time_kicks && VxField !== nothing
            # 2-D background: E_lab/E* = γ(1 + v⃗·k⃗/E*) with the flow vector
            p2_all = 0.0
            for d in 1:dimensions
                p2_all += momenta[d, i]^2
            end
            dil = _proper_time_dil_2d(xgrid, ygrid, tgrid, VxField, VyField, positions[1, i],
                                      size(positions,1) >= 2 ? positions[2, i] : 0.0, step * Δt + t0,
                                      momenta[1, i], size(momenta,1) >= 2 ? momenta[2, i] : 0.0,
                                      sqrt(p2_all + M^2))
        elseif proper_time_kicks
            v = _bg_flowmag(xgrid, ygrid, tgrid, Vfield, VxField, VyField, positions[1, i],
                            size(positions,1) >= 2 ? positions[2, i] : 0.0, r, step * Δt + t0)
            v = clamp(float(v), -0.999999, 0.999999)
            γv = 1.0 / sqrt(1.0 - v * v)
            kr = 0.0
            for d in 1:size(positions, 1)
                kr += momenta[d, i] * positions[d, i]
            end
            kr /= max(r, 1e-12)
            p2_all = 0.0
            for d in 1:dimensions
                p2_all += momenta[d, i]^2
            end
            Estar = sqrt(p2_all + M^2)
            dil = 1.0 / max(γv * (1.0 + v * kr / Estar), 1e-6)
        end

        if radial_mode
            # radial mode: Euler step, noise projected along p̂
            p2_i = 0.0
            for d in 1:size(momenta, 1)
                p2_i += momenta[d, i]^2
            end
            p = sqrt(p2_i)
            p_mags[i] = p

            # unit vector along p, random if p ≈ 0
            for d in 1:dimensions
                p_units[d, i] = p < eps() ? random_directions[d, i] :
                                              momenta[d, i] / p
            end

            # η_eff = η_D·M/E with κ = 2MTη_D makes the Jüttner distribution stationary
            E_LRF_r = sqrt(p^2 + M^2)
            η_eff_r = relativistic ? ηD * M / E_LRF_r : ηD   # non-relativistic: constant drag ⇒ Maxwell

            for d in 1:dimensions
                det_term = -η_eff_r * momenta[d, i] * (Δt * dil)

                sto_term = 0.0
                for j in 1:dimensions
                    sto_term += (kL - kT) * p_units[d, i] * p_units[j, i] * ξ[j, i] +
                                kT * (d == j ? 1.0 : 0.0) * ξ[j, i]
                end

                deterministic_terms[d, i] = det_term
                # the noise variance scales with the proper step, hence √dil (the update kernel
                # multiplies by √Δt)
                stochastic_terms[d, i]    = sto_term * sqrt(dil)
            end

        else
            # Cartesian mode: exact OU step with η_eff = η_D·M/E and κ = 2MTη_D, for which the
            # Jüttner distribution is stationary
            if ηD > 0
                p2_lrf = 0.0
                for d in 1:dimensions
                    p2_lrf += momenta[d, i]^2
                end
                E_LRF   = sqrt(p2_lrf + M^2)
                η_eff   = relativistic ? ηD * M / E_LRF : ηD   # non-relativistic: constant drag ⇒ Maxwell
                # a uses the proper step Δt·dil. The prefactor keeps the lab Δt in its denominator
                # because the update kernel multiplies by √Δt. Together they give the stationary
                # variance κ/(2η_eff) for any Δt and dil.
                a       = exp(-η_eff * Δt * dil)
                noise_pref = (Δt > 0 && η_eff > 0) ?
                                 (kT * sqrt((1 - a * a) / (2 * η_eff * Δt))) : 0.0
                for d in 1:dimensions
                    deterministic_terms[d, i] = (a - 1) * momenta[d, i]
                    stochastic_terms[d, i]    = noise_pref * ξ[d, i]
                end
            else
                for d in 1:dimensions
                    deterministic_terms[d, i] = 0.0
                    stochastic_terms[d, i]    = kT * ξ[d, i]
                end
            end
        end
    end

    return nothing
end

function kernel_compute_all_forces_cpu!(
    T,
    momenta, p_mags, p_units,
    ηD_vals, kL_vals, kT_vals,
    ξ, deterministic_terms, stochastic_terms,
    Δt, m, random_directions,
    dimensions, N, step, t0
    )
    for i in 1:N
        p = sqrt(sum(momenta[:, i] .^ 2))
        p_mags[i] = p

        # unit vector along p, random if p ≈ 0
        for d in 1:dimensions
            p_units[d, i] = p < eps() ? random_directions[d, i] : momenta[d, i] / p
        end

        κ = 2.5 * T^3
        ηD = κ/(2 * T * m)
        kL, kT = sqrt(κ), sqrt(κ)

        ηD_vals[i], kL_vals[i], kT_vals[i] = ηD, kL, kT

        for d in 1:dimensions
            det_term = -ηD * momenta[d, i] * Δt

            sto_term = 0.0
            for j in 1:dimensions
                sto_term += ((kL - kT) * p_units[d, i] * p_units[j, i] * ξ[j, i] +
                            kT * (d == j ? 1.0 : 0.0) * ξ[j, i])
            end

            deterministic_terms[d, i] = det_term
            stochastic_terms[d, i] = sto_term
        end
    end
end

"""
    kernel_compute_forces_kappa_cpu!(Tfield, xgrid, tgrid, momenta, positions, ξ,
        deterministic_terms, stochastic_terms, Δt, m, dimensions, N, step, t0;
        tau_Tmin, tau_invdT, tau_vals, ktab::KappaTable, ...)

The rest-frame step with a momentum-dependent, anisotropic κ_L(p, T), κ_T(p, T) (`kappa_law`,
kappa_law.jl). Reads T and τ_drag as `kernel_compute_all_forces_cpu!` does, sets κ₀ = 2MT/τ_drag and
passes the particle to `kappa_step!`, which the GPU shares. The proper-time dilation is the same as
in the constant-κ kernel. Cartesian path only; the drivers refuse radial mode and
`relativistic = false` with a law.
"""
function kernel_compute_forces_kappa_cpu!(
    Tfield, xgrid, tgrid,
    momenta, positions,
    ξ, deterministic_terms, stochastic_terms,
    Δt, m, dimensions, N, step, t0;
    ygrid = nothing, VxField = nothing, VyField = nothing,
    tau_Tmin::Float64,
    tau_invdT::Float64,
    tau_vals::AbstractVector{<:Real},
    ktab::KappaTable,
    proper_time_kicks::Bool = false,
    Vfield::Union{Nothing,AbstractMatrix} = nothing,
 )
    M = Float64(m)
    proper_time_kicks && Vfield === nothing && VxField === nothing &&
        error("kernel_compute_forces_kappa_cpu!: proper_time_kicks needs the velocity field")
    @inbounds for i in 1:N
        r2_i = 0.0
        for d in 1:size(positions, 1)
            r2_i += positions[d, i]^2
        end
        r = sqrt(r2_i)
        t_now = step * Δt + t0
        T = _bg_scalar(xgrid, ygrid, tgrid, Tfield, positions[1, i],
                       size(positions,1) >= 2 ? positions[2, i] : 0.0, r, t_now)
        T = max(float(T), 0.0)
        τ_drag = eval_tau_n_spline(T, tau_Tmin, tau_invdT, tau_vals)
        κ0 = (τ_drag > 0.0 && isfinite(τ_drag)) ? (2.0 * M * T) / τ_drag : 0.0

        dil = 1.0
        if proper_time_kicks
            p2_all = 0.0
            for d in 1:dimensions
                p2_all += momenta[d, i]^2
            end
            Estar = sqrt(p2_all + M^2)
            if VxField !== nothing
                dil = _proper_time_dil_2d(xgrid, ygrid, tgrid, VxField, VyField, positions[1, i],
                                          size(positions,1) >= 2 ? positions[2, i] : 0.0, t_now,
                                          momenta[1, i], size(momenta,1) >= 2 ? momenta[2, i] : 0.0, Estar)
            else
                v = clamp(float(_bg_flowmag(xgrid, ygrid, tgrid, Vfield, VxField, VyField, positions[1, i],
                                            size(positions,1) >= 2 ? positions[2, i] : 0.0, r, t_now)),
                          -0.999999, 0.999999)
                γv = 1.0 / sqrt(1.0 - v * v)
                kr = 0.0
                for d in 1:size(positions, 1)
                    kr += momenta[d, i] * positions[d, i]
                end
                kr /= max(r, 1e-12)
                dil = 1.0 / max(γv * (1.0 + v * kr / Estar), 1e-6)
            end
        end

        kappa_step!(momenta, ξ, deterministic_terms, stochastic_terms, i, dimensions, κ0, dil,
                    Float64(Δt), M, T, ktab.vals, ktab.invdp, ktab.np, ktab.Tmin, ktab.invdT, ktab.nT)
    end
    return nothing
end

"""
    kernel_update_momenta_LRF_cpu!

`p += deterministic + √Δt·stochastic` for the `dimensions` momentum rows: the second half of the OU
step prepared by `kernel_compute_all_forces_cpu!`.
"""
function kernel_update_momenta_LRF_cpu!(
    momenta, deterministic_terms, stochastic_terms,
    Δt, dimensions, N
    )
    sqrtΔt = sqrt(Δt)
    @inbounds for i in 1:N
        for d in 1:dimensions
            momenta[d, i] += deterministic_terms[d, i] + sqrtΔt * stochastic_terms[d, i]
        end
    end
    return nothing
end

# --- Bjorken redshift of the longitudinal momentum (boost-invariant background, u^η = 0) ---
# A particle of rapidity y at space-time rapidity η has p_z* = m_T sinh(y − η) in the frame comoving
# with the Bjorken flow, and dη/dτ = tanh(y − η)/τ along its free path, so between kicks
#     dp_z*/dτ = −m_T cosh(y − η)·tanh(y − η)/τ = −p_z*/τ.
# The kernel applies p_z ← p_z·τ_a/τ_b over the step τ_a = t0 + (step − 1)Δt → τ_b = τ_a + Δt. The
# splitting from the OU kick is accurate to O(Δt²).
"""
    kernel_bjorken_redshift_cpu!

Longitudinal free streaming of a boost-invariant system between kicks: `p_z ← p_z·τ_a/(τ_a + Δt)` on
row `pz_row`, with `τ_a = t0 + (step−1)Δt`. Over many steps the factors telescope to
`⟨p_z²⟩ ∝ 1/τ²`.
"""
function kernel_bjorken_redshift_cpu!(momenta, pz_row::Int, step, Δt, t0, N)
    τa = t0 + (step - 1) * Δt
    τa > 0 || return nothing
    f = τa / (τa + Δt)
    @inbounds for i in 1:N
        momenta[pz_row, i] *= f
    end
    return nothing
end

# --- Space-time rapidity ---
# The package stores two position rows (x, y) and up to three momentum rows. The longitudinal
# coordinate is the Milne η_s, which streams like the transverse ones with the metric factor 1/τ:
#     dx_⊥/dτ = p_⊥/E*          (kernel_update_positions_cpu!)
#     dη_s/dτ = (1/τ)(p_z*/E*)  (here)
# η_s is cyclic. Nothing in the dynamics reads it, so tracking it changes no other output. It gives
# the lab rapidity y_lab = η_s + atanh(p_z*/E*), and since K = Δη_s + y*(freeze-out) does not depend
# on η_s(τ0), dN/dy = ρ(η_s) ⊛ P(K) for any production profile ρ.
"""
    kernel_accumulate_eta_s_cpu!(eta_s, momenta, m, dlogtau, N, pdim)

One step of `dη_s/dτ = (1/τ)(p_z*/E*)`: `η_s += log(τ_b/τ_a)·p_z*/E*`, with
`E* = √(m² + Σ_{d≤pdim} p_d²)`, the energy the position update streams with (lab p_⊥, comoving p_z).
`dlogtau = log(τ_b/τ_a)` is passed in, so the factor 1/τ is integrated exactly over the step and only
`p_z*/E*` is held fixed.
"""
function kernel_accumulate_eta_s_cpu!(eta_s, momenta, m, dlogtau, N, pdim)
    @inbounds for i in 1:N
        p2 = 0.0
        for d in 1:pdim
            p2 += momenta[d, i]^2
        end
        eta_s[i] += dlogtau * momenta[3, i] / sqrt(p2 + m * m)
    end
    return nothing
end

# --- RTA / BGK collision ---
# Magnitude of an isotropic rest-frame Jüttner momentum, P(p*) ∝ p*^(d−1) exp(−(E − m)/T), by
# rejection. d is the number of momentum components (1 radial, 2 transverse plane, 3 full).
@inline function _draw_juttner_pstar_lib(m::Float64, T::Float64, d::Int)
    T <= 0.0 && return 0.0
    a = d - 1
    # mode of p^a exp(−(E − m)/T): a T E = p² = E² − m²  ⇒  E = (aT + √(a²T² + 4m²))/2
    E_peak = (a * T + sqrt(a * a * T * T + 4.0 * m * m)) / 2.0
    p_peak = sqrt(max(E_peak * E_peak - m * m, 1e-12))
    gpeak  = (p_peak^a) * exp(-(E_peak - m) / T)          # a==0 ⇒ p_peak=0, gpeak=1 (0^0=1)
    wmax   = 1.3 * max(gpeak, 1e-300)
    pmax   = 16.0 * sqrt(m * T) + 16.0 * T
    @inbounds for _ in 1:100000
        p = pmax * rand()
        E = sqrt(m * m + p * p)
        w = (p^a) * exp(-(E - m) / T)
        rand() * wmax <= w && return p
    end
    return p_peak
end

"""
    kernel_rta_collision_cpu!

Relaxation-time (BGK) collision in the rest frame. With probability `1 − e^{−Δt/τ_n(T)}` the momentum
is re-drawn from the local isotropic Jüttner distribution, `|p*| ∝ p^{d−1} e^{−(E−m)/T}` with a random
direction. Otherwise it is kept.

`tau_vals` must be the current-time spline from `build_taun_current_spline`, not the drag spline of
the OU kernel. BGK relaxes every moment at 1/τ, while the ℓ = 1 mode of the OU process decays at
`η_D·K₂/K₃ = 1/τ_n`. With `τ_n = τ_drag·K₃/K₂` the two collision models agree in the diffusion
current. BGK cannot match all moments at once.

Call it between `kernel_boost_to_rest_frame_cpu!` and `kernel_boost_to_lab_frame_cpu!`. `dimensions`
must equal the number of momentum rows.
"""
function kernel_rta_collision_cpu!(
    Tfield, xgrid, tgrid,
    momenta, positions,
    Δt, m, N, step, t0, DsT;
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing,
    tau_Tmin::Float64,
    tau_invdT::Float64,
    tau_vals::AbstractVector{<:Real},
    dimensions::Int = 2,
    radial_mode::Bool = false,
    proper_time_kicks::Bool = false,        # collide over the proper time
    Vfield = nothing,
 )
    M = m
    # the loop below is @inbounds over d ≤ dimensions
    dimensions == size(momenta, 1) || throw(DimensionMismatch(
        "kernel_rta_collision_cpu!: dimensions=$dimensions but momenta has $(size(momenta, 1)) rows"))
    N <= size(momenta, 2) || throw(DimensionMismatch("kernel_rta_collision_cpu!: N=$N > $(size(momenta, 2)) particles"))
    @inbounds for i in 1:N
        r2_i = 0.0
        for d in 1:size(positions, 1)
            r2_i += positions[d, i]^2
        end
        r = sqrt(r2_i)
        T = max(float(_bg_scalar(xgrid, ygrid, tgrid, Tfield, positions[1, i],
                                 size(positions,1) >= 2 ? positions[2, i] : 0.0, r, step * Δt + t0)), 0.0)
        τn = (DsT > 0.0 && T > 0.0) ? eval_tau_n_spline(T, tau_Tmin, tau_invdT, tau_vals) : 0.0
        # proper-time dilation, as in kernel_compute_all_forces_cpu!
        dil = 1.0
        if proper_time_kicks && VxField !== nothing
            # 2-D background: the flow vector
            p2_all = 0.0
            for d in 1:dimensions
                p2_all += momenta[d, i]^2
            end
            dil = _proper_time_dil_2d(xgrid, ygrid, tgrid, VxField, VyField, positions[1, i],
                                      size(positions,1) >= 2 ? positions[2, i] : 0.0, step * Δt + t0,
                                      momenta[1, i], size(momenta,1) >= 2 ? momenta[2, i] : 0.0,
                                      sqrt(p2_all + M * M))
        elseif proper_time_kicks && (Vfield !== nothing || VxField !== nothing)
            v = float(_bg_flowmag(xgrid, ygrid, tgrid, Vfield, VxField, VyField, positions[1, i],
                                  size(positions,1) >= 2 ? positions[2, i] : 0.0, r, step * Δt + t0))
            v = clamp(v, -0.999999, 0.999999)
            γv = 1.0 / sqrt(1.0 - v * v)
            kr = 0.0
            for d in 1:size(positions, 1)
                kr += momenta[d, i] * positions[d, i]
            end
            kr = r > 1e-12 ? kr / r : 0.0
            p2_all = 0.0
            for d in 1:dimensions
                p2_all += momenta[d, i]^2
            end
            Estar = sqrt(p2_all + M * M)
            den = γv * (1.0 + v * kr / Estar)
            dil = 1.0 / (den > 1e-6 ? den : 1e-6)
        end
        # The collision probability over a step is exponential, 1 − e^{−Δt*/τ_n}. A linear Δt*/τ_n would
        # make the rate too fast at finite Δt. τ_n ≤ 0 means instantaneous relaxation: always re-draw.
        Pcol = (τn > 0.0 && isfinite(τn)) ? clamp(-expm1(-Δt * dil / τn), 0.0, 1.0) : 1.0
        rand() < Pcol || continue
        pstar = _draw_juttner_pstar_lib(M, T, dimensions)
        if radial_mode
            momenta[1, i] = (rand() < 0.5 ? -pstar : pstar)     # signed radial magnitude
        else
            # random isotropic direction
            nrm2 = 0.0
            for d in 1:dimensions
                g = randn(); momenta[d, i] = g; nrm2 += g * g
            end
            inv = pstar / sqrt(max(nrm2, 1e-300))
            for d in 1:dimensions
                momenta[d, i] *= inv
            end
        end
    end
    return nothing
end

"""
    kernel_update_positions_cpu!

Stream the positions: `x += Δt·p/E` with `E = √(m² + Σp²)` over all `momentum_dimensions` rows
(`relativistic`), or `x += Δt·p/m`. Options: overdamped diffusion `√(2D_sΔt)·ξ` with
`D_s = DsT/T(r, t)` (`position_diffusion`, which adds to the diffusion the momentum dynamics already
produces) and reflection at `r = xgrid[end]` (`reflecting_boundary`). `radial_mode` reflects at
`r = 0` and adds the `D/r` drift.
"""
function kernel_update_positions_cpu!(
    positions, momenta, m, Δt, N,step,t0,
    xgrid,tgrid, Tfield,DsT;
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing,
    dimensions::Int = 2,
    # number of momentum rows (3 on a 2-D plane carrying p_z); only E = √(m² + Σp²) uses it
    momentum_dimensions::Int = dimensions,
    radial_mode::Bool = false,
    position_diffusion::Bool = false,
    reflecting_boundary::Bool = false,
    # true: dx/dt = p/E. false: dx/dt = p/m, to go with the Galilean drag and boosts.
    relativistic::Bool = true,
    )
    # cutoff near the axis for the geometric drift D/r, from the grid spacing
    r_axis_eps = if length(xgrid) >= 2
        max(1e-12, 0.5 * abs(float(xgrid[2] - xgrid[1])))
    else
        1e-6
    end

    r_max = length(xgrid) >= 1 ? float(last(xgrid)) : 0.0
    @inbounds for i in 1:N
        # energy
        E2 = m^2
        for d in 1:momentum_dimensions
            E2 += momenta[d, i]^2
        end
        E = relativistic ? sqrt(E2) : m       # streaming velocity p/E, or p/m

        if radial_mode
            r = positions[1, i]
            pr = momenta[1, i]

            r_abs  = abs(r)
            r_safe = (r_abs < r_axis_eps) ? r_axis_eps : r_abs

            dr = (pr / E) * Δt

            # Optional overdamped diffusion in coordinate space. Off by default, since the momentum
            # dynamics already diffuses the positions.
            if position_diffusion
                T = _bg_scalar(xgrid, ygrid, tgrid, Tfield, positions[1, i],
                              size(positions,1) >= 2 ? positions[2, i] : 0.0, r_safe, step * Δt + t0)
                # D_s = DsT/T in GeV⁻¹, converted to fm
                D = (DsT / max(float(T), eps())) / fmGeV
                if D > 0
                    ξ = randn()
                    dr += (D / r_safe) * Δt + sqrt(2 * D * Δt) * ξ
                end
            end

            # reflection at r = 0
            r_new = r + dr
            if r_new < 0
                r_new = -r_new
                momenta[1, i] = -momenta[1, i]
            end

            if reflecting_boundary && r_max > 0.0 && r_new > r_max
                r_new = 2 * r_max - r_new
                momenta[1, i] = -momenta[1, i]
                if r_new < 0.0
                    r_new = -r_new
                    momenta[1, i] = -momenta[1, i]
                end
            end

            positions[1, i] = r_new

        else
            # Cartesian update
            for d in 1:dimensions
                positions[d, i] += Δt * momenta[d, i] / E
            end

            # optional diffusion in coordinate space (see above)
            if position_diffusion
                r2 = 0.0
                for d in 1:dimensions
                    r2 += positions[d, i]^2
                end
                r_now = sqrt(r2)
                T = _bg_scalar(xgrid, ygrid, tgrid, Tfield, positions[1, i],
                              size(positions,1) >= 2 ? positions[2, i] : 0.0, r_now, step * Δt + t0)
                # D_s = DsT/T in GeV⁻¹, converted to fm
                D = (DsT / max(float(T), eps())) / fmGeV
                if D > 0
                    σ = sqrt(2 * D * Δt)
                    for d in 1:dimensions
                        positions[d, i] += σ * randn()
                    end
                end
            end

            if reflecting_boundary && r_max > 0.0
                r2 = 0.0
                for d in 1:dimensions
                    r2 += positions[d, i]^2
                end
                r_now = sqrt(r2)
                if r_now > r_max
                    # radial unit vector before the reflection
                    invr = 1.0 / max(r_now, r_axis_eps)

                    # flip the radial momentum component, keep the tangential one
                    ppar = 0.0
                    for d in 1:dimensions
                        ppar += momenta[d, i] * (positions[d, i] * invr)
                    end
                    for d in 1:dimensions
                        momenta[d, i] -= 2 * ppar * (positions[d, i] * invr)
                    end

                    # reflect the position at r = r_max
                    scale = (2 * r_max - r_now) * invr
                    for d in 1:dimensions
                        positions[d, i] *= scale
                    end
                end
            end
        end
    end
end

"""
    kernel_save_snapshot_cpu!

Copy a per-particle scalar (|p| on the homogeneous-box path) into the history.
"""
function kernel_save_snapshot_cpu!(
    history_col, snapshot::Vector{Float64}, N::Int
    )
    @inbounds for i in 1:N
        history_col[i] = snapshot[i]
    end
end

"""
    kernel_save_momenta_cpu!

Store `momenta` into `momenta_history[:, :, save_idx]`.
"""
function kernel_save_momenta_cpu!(
    momenta_history, current_momentum, save_idx::Int, N::Int
    )
    D = size(current_momentum, 1)
    @inbounds for i in 1:N
        @simd for d in 1:D
            momenta_history[d, i, save_idx] = current_momentum[d, i]
        end
    end
    return nothing
end

"""
    kernel_save_positions_cpu!

Store `positions` into `position_history[:, :, save_idx]`.
"""
function kernel_save_positions_cpu!(
    position_history, current_positions, save_idx::Int, N::Int
    )
    D = size(current_positions, 1)
    @inbounds for i in 1:N
        @simd for d in 1:D
            position_history[d, i, save_idx] = current_positions[d, i]
        end
    end
    return nothing
end

"""
    kernel_set_to_fluid_velocity_cpu!

Comoving limit: set the momentum to that of the fluid, `m·γ·v` along the flow (`relativistic`) or
`m·v`. Used when `momentum_langevin = false` or `DsT = 0`.
"""
function kernel_set_to_fluid_velocity_cpu!(
    momenta::Array{Float64,2},
    positions::Array{Float64,2},
    xgrid, tgrid, VelocityEvolution,
    m::Float64,
    N::Int,
    step::Int,
    Δt::Float64,
    t0::Float64;
    # 2-D background (optional); otherwise the radial tables
    ygrid = nothing, VxField = nothing, VyField = nothing,
    radial_mode::Bool = false,
    relativistic::Bool = true,         # false: m·v instead of m·γ·v
    )
    @inbounds for i in 1:N
        if radial_mode
            # positions is (1, N)
            r = positions[1, i]
        else
            # positions is (2, N)
            x = positions[1, i]
            y = positions[2, i]
            r = sqrt(x^2 + y^2)
        end

        if r < eps()  # avoid divide-by-zero
            continue
        end

        # The fluid is longitudinally comoving in Milne coordinates, so p_z* = 0. The row has to be
        # cleared because it enters E = √(m² + p_⊥² + p_z*²) in the position update.
        for d in 3:size(momenta, 1)
            momenta[d, i] = 0.0
        end

        τ_now = step * Δt + t0
        # on a 2-D background the momentum points along the flow vector
        local v::Float64, dirx::Float64, diry::Float64
        if VxField !== nothing
            vx = interpolate_3d_cpu(xgrid, ygrid, tgrid, VxField, positions[1, i],
                                    size(positions,1) >= 2 ? positions[2, i] : 0.0, τ_now)
            vy = interpolate_3d_cpu(xgrid, ygrid, tgrid, VyField, positions[1, i],
                                    size(positions,1) >= 2 ? positions[2, i] : 0.0, τ_now)
            v = sqrt(vx*vx + vy*vy)
            dirx = v < eps() ? 0.0 : vx/v
            diry = v < eps() ? 0.0 : vy/v
        else
            v = interpolate_2d_cpu(xgrid, tgrid, VelocityEvolution, r, τ_now)
            dirx = positions[1, i]/r
            diry = size(positions,1) >= 2 ? positions[2, i]/r : 0.0
        end
        if !relativistic
            if radial_mode
                momenta[1, i] = m * v
            else
                x = positions[1, i]; y = positions[2, i]
                momenta[1, i] = m * v * dirx
                momenta[2, i] = m * v * diry
            end
            continue
        end

        vmax = sqrt(1.0 - 1e-12)
        v = clamp(v, -vmax, vmax)

        γ = 1.0 / sqrt(1.0 - v^2 + 1e-10)

        if radial_mode
            # radial mode
            momenta[1, i] = m * γ * v

        else
            # Cartesian mode: along the flow
            momenta[1, i] = m * γ * v * dirx
            momenta[2, i] = m * γ * v * diry
        end
    end
    return nothing
end

end # module KernelsCPU
