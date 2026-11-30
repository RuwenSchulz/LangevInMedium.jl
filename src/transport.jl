module Transport

using ..Constants: fmGeV
using Bessels

export tau_n_main3, tau_drag, build_tau_drag_spline, build_taun_current_spline, eval_tau_n_spline, effective_DsT, build_juttner_invcdf
export LV_TAUN_SCALE

function __init__()
    LV_TAUN_SCALE[] = parse(Float64, get(ENV, "LV_TAUN_SCALE", "1.0"))
    LV_TAUN_SCALE[] == 1.0 ||
        @warn "LangevInMedium: the transport times are scaled by LV_TAUN_SCALE (this also rescales η_D, κ and D_s)" scale=LV_TAUN_SCALE[]
end

const _TINY = 1e-300

"""
    LV_TAUN_SCALE

Diagnostic factor on the drag and current splines, read from the environment variable
`LV_TAUN_SCALE` when the module loads. Default 1.

In hydrodynamics κ and τ_n are independent, so scaling τ_n changes the relaxation rate at fixed D_s.
Here there is one coefficient: η_D = 1/τ_drag and κ = 2MT/τ_drag both follow from the drag time, so
the factor also changes D_s and the Navier–Stokes limit.

It is a Ref set in `__init__`, because a `const` read from ENV would be fixed at precompilation.
"""
const LV_TAUN_SCALE = Ref(1.0)

"""
    tau_n_main3(T, m, DsT) -> Float64

The diffusion-current relaxation time τ_n in fm, from the Bessel-moment matching
τ_n = D_s z K₃(z)/K₂(z) with z = m/T and D_s = DsT/T. `T` and `m` in GeV, `DsT` dimensionless.

Another matching found in the literature is τ_n = D_s/c_n² with c_n² = (T/m) K₂(z)/K₁(z). By the
recurrence K₃(z) − K₁(z) = (4/z)K₂(z) the two differ by 4 D_s.
"""
@inline function tau_n_main3(T::Real, m::Real, DsT::Real)::Float64
    Tm = Float64(T)
    Mm = Float64(m)
    Ds = Float64(DsT)

    if !isfinite(Tm) || !isfinite(Mm) || !isfinite(Ds) || Tm <= 0.0 || Mm <= 0.0 || Ds <= 0.0
        return 0.0
    end

    z = Mm / Tm
    z <= 0.0 && return 0.0

    # τ_n = D_s z K₃(z)/K₂(z). For z ≤ 50 it is evaluated through (2K₁ − 3K₃ + K₅) = (48/z²)K₃. For
    # larger z that combination loses its digits to cancellation, so K₃/K₂ is used directly.
    K2x = Bessels.besselkx(2, z)
    K3x = Bessels.besselkx(3, z)
    denominator = max(abs(K2x), _TINY)

    if z > 50.0
        ratio_K3K2 = K3x / denominator * sign(K2x == 0 ? 1.0 : K2x)
        τ_GeVinv = (Ds / Tm) * z * ratio_K3K2
        return min(τ_GeVinv / fmGeV, 1e20)
    end

    K1x = Bessels.besselkx(1, z)
    K5x = Bessels.besselkx(5, z)

    numerator = 2 * K1x - 3 * K3x + K5x
    ratio = numerator / denominator * sign(K2x == 0 ? 1.0 : K2x)

    z3_over_Tm = z^3 / Tm
    if !isfinite(z3_over_Tm) || z3_over_Tm > 1e50
        z3_over_Tm = 1e50
    end

    τ_GeVinv = (Ds / 48.0) * z3_over_Tm * ratio
    if !isfinite(τ_GeVinv) || abs(τ_GeVinv) > 1e50
        return 1e50 * sign(τ_GeVinv)
    end

    return τ_GeVinv / fmGeV
end

"""
    tau_drag(T, m, DsT) -> Float64      [fm]

The drag time 1/η_D, from the Einstein relation:

    D_s = T/(m η_D)   ⇒   1/η_D = m D_s/T = m·DsT/T²        (×ħc for fm)

It differs from `tau_n_main3` = D_s z K₃/K₂, the diffusion-current relaxation time τ_n of the
Israel–Stewart equation. For a Fokker–Planck process with drag η_D the ℓ=1 mode relaxes at

    λ₁ = η_D · ⟨(m/E)p²⟩/⟨p²⟩ = η_D · K₂(z)/K₃(z)     (3-D)

so its current time is (1/η_D)·K₃/K₂ = D_s z K₃/K₂ = τ_n. A Langevin process built with `tau_drag`
therefore reproduces both D_s and τ_n. Building the drag from `tau_n_main3` applies K₃/K₂ twice, and
the realised D_s is then too large by K₃/K₂ (1.27 at z = 10, 1.77 at z = 3.75).
"""
@inline function tau_drag(T::Real, m::Real, DsT::Real)::Float64
    Tm = Float64(T); Mm = Float64(m); Ds = Float64(DsT)
    (!isfinite(Tm) || !isfinite(Mm) || !isfinite(Ds) || Tm <= 0.0 || Mm <= 0.0 || Ds <= 0.0) &&
        return 0.0
    return Mm * Ds / (Tm^2) / fmGeV      # (GeV^-1) -> fm
end

@inline function effective_DsT(T::Real, DsT::Real; DsT_linear::Bool=false, DsT_slope::Real=1.765, DsT_offset::Real=-0.159, Tfo::Real=0.156, DsT_quad::Bool=false, DsT_Tref::Real=0.0)::Float64
    if DsT_quad
        # DsT(T) = DsT·(T/T_ref)² makes tau_drag = m·DsT/T_ref² independent of T, for which the
        # non-relativistic moment equations close on an inhomogeneous T(r). It has no Tfo clamp, which
        # would make the drag depend on T again below Tfo.
        DsT_linear && error("effective_DsT: DsT_quad and DsT_linear are mutually exclusive")
        DsT_Tref > 0.0 || error("effective_DsT: DsT_quad requires DsT_Tref > 0")
        x = Float64(T) / Float64(DsT_Tref)
        return Float64(DsT) * x * x
    end
    if !DsT_linear
        return Float64(DsT)
    end
    Tf = max(Float64(T), Float64(Tfo))
    return Float64(DsT_slope) * Tf + Float64(DsT_offset)
end

"""
    _build_time_spline(timefn, m, DsT; Tmin, Tmax, nT, ...) -> (Tmin, invdT, vals)

Linear spline on a uniform T grid of a transport time `timefn(T, m, DsT_eff)` in fm. `timefn` is
`tau_drag` or `tau_n_main3`.
"""
function _build_time_spline(
    timefn,
    m::Real,
    DsT::Real;
    Tmin::Real,
    Tmax::Real,
    nT::Integer = 400,
    DsT_linear::Bool=false,
    DsT_slope::Real=1.765,
    DsT_offset::Real=-0.159,
    Tfo::Real=0.156,
    DsT_quad::Bool=false,
    DsT_Tref::Real=0.0,
)
    Tmin_f = Float64(Tmin)
    Tmax_f = Float64(Tmax)
    n = Int(nT)
    n < 2 && error("nT must be >= 2")
    Tmin_f > 0.0 || error("Tmin must be > 0")
    Tmax_f > Tmin_f || error("Tmax must be > Tmin")

    dT = (Tmax_f - Tmin_f) / (n - 1)
    invdT = 1.0 / dT

    vals = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        Ti = Tmin_f + (i - 1) * dT
        DsT_eff = effective_DsT(Ti, DsT; DsT_linear=DsT_linear, DsT_slope=DsT_slope, DsT_offset=DsT_offset, Tfo=Tfo, DsT_quad=DsT_quad, DsT_Tref=DsT_Tref)
        vals[i] = timefn(Ti, m, DsT_eff) * LV_TAUN_SCALE[]
    end
    return Tmin_f, invdT, vals
end

"""
    build_tau_drag_spline(m, DsT; Tmin, Tmax, nT) -> (Tmin, invdT, tau_drag_vals)

Spline of the drag time `tau_drag` in fm, for the Langevin step. The Israel–Stewart current time is
`build_taun_current_spline`.
"""
build_tau_drag_spline(m::Real, DsT::Real; kwargs...) =
    _build_time_spline(tau_drag, m, DsT; kwargs...)

"""
    build_taun_current_spline(m, DsT; Tmin, Tmax, nT) -> (Tmin, invdT, taun_vals)

Spline of the diffusion-current relaxation time `tau_n_main3` = `tau_drag · K₃/K₂` in fm, for the RTA
collision kernels. BGK relaxes every moment at `1/τ`, so with this time the RTA and the Langevin
process have the same ℓ=1 rate.
"""
build_taun_current_spline(m::Real, DsT::Real; kwargs...) =
    _build_time_spline(tau_n_main3, m, DsT; kwargs...)

"""
    eval_tau_n_spline(T, Tmin, invdT, tau_vals) -> Float64

Evaluate a time spline from `build_tau_drag_spline` or `build_taun_current_spline`.

The function extrapolates linearly outside `[Tmin, Tmax]`. The cell index is clamped but the weight is
not. Both transport times fall like 1/T², so the extrapolation is inaccurate below Tmin and becomes
negative above Tmax:

| query on a `[0.12, 0.50]` drag spline (m = 1.5, DsT = 0.11634, nT = 1024) | returns | `tau_drag` |
|---|---|---|
| T = 0.05 | 5.168 fm | 13.774 fm |
| T = 0.90 | −0.083 fm | 0.043 fm |

The kernels read a non-positive time as `η_D = κ = 0`, so such a particle streams freely. The drivers
build the spline over the temperature range of the background and clamp the lookup to the table, so
they stay in range up to rounding. A caller with a narrower spline has to clamp the query first.

Clamping the weight, `t = clamp(u - (i - 1), 0.0, 1.0)`, would fix this. It changes the last bits of
runs that sit at the edge of the temperature range (|Δp| ≈ 3e-14 per particle, moments unchanged) and
so the hashes of `test/regression_corpus_baseline.txt`. `test_kernel_units.jl` (U2) marks it with
`@test_broken`.
"""
@inline function eval_tau_n_spline(
    T::Real,
    Tmin::Float64,
    invdT::Float64,
    tau_vals::AbstractVector{<:Real},
)::Float64
    n = length(tau_vals)
    n < 2 && return Float64(first(tau_vals))

    x = Float64(T)
    if !isfinite(x)
        return 0.0
    end

    u = (x - Tmin) * invdT
    i = Int(floor(u)) + 1
    i = clamp(i, 1, n - 1)
    # the weight is not clamped; see the docstring
    t = u - (i - 1)

    y0 = Float64(tau_vals[i])
    y1 = Float64(tau_vals[i + 1])
    return (1.0 - t) * y0 + t * y1
end

"""
    build_juttner_invcdf(m, dimensions; Tmin, Tmax, nT, nU, np)
        -> (invCDF::Vector{Float64}, nU::Int, nT::Int, Ttab_min::Float64, Ttab_invdT::Float64)

Inverse-CDF table of the isotropic rest-frame Jüttner momentum,

    P(p*) ∝ p*^(d-1) · exp(-(E-m)/T),   E = sqrt(m² + p*²),   d = `dimensions`,

the distribution that `_draw_juttner_pstar_lib` (kernels_cpu.jl) samples by rejection. On the GPU a
table lookup costs the same for every thread.

Layout: flat column-major, `invCDF[(jT-1)*nU + iu]` = p*(u_iu ; T_jT), with
- u_iu = (iu-1)/(nU-1)            uniform on [0,1],          iu = 1..nU
- T_jT = Ttab_min + (jT-1)/invdT  uniform on [Tmin,Tmax],    jT = 1..nT

For each T the CDF is a cumulative trapezoid on a fine p* grid up to `pmax = 16√(mT) + 16T` (the cap of
the CPU sampler), inverted onto the u grid by a monotone sweep. `kernel_rta_collision_gpu!`
interpolates it bilinearly in (u, T).
"""
function build_juttner_invcdf(
    m::Real, dimensions::Integer;
    Tmin::Real, Tmax::Real,
    nT::Integer = 256, nU::Integer = 2048, np::Integer = 8192,
    quantile_cap::Real = 1.0e-6,
)
    M  = Float64(m)
    d  = Int(dimensions)
    a  = d - 1
    nTi = Int(nT); nUi = Int(nU); npi = Int(np)
    nTi >= 2 || error("nT must be >= 2")
    nUi >= 2 || error("nU must be >= 2")
    npi >= 2 || error("np must be >= 2")

    # pad the temperature range; the lookup clamps to the table
    Tmin_f = max(Float64(Tmin), 1e-4)
    Tmax_f = max(Float64(Tmax), Tmin_f * (1.0 + 1e-6))
    span   = Tmax_f - Tmin_f
    Tmin_f = max(Tmin_f - 0.02 * span, 1e-4)
    Tmax_f = Tmax_f + 0.02 * span

    dT    = (Tmax_f - Tmin_f) / (nTi - 1)
    invdT = 1.0 / dT

    invCDF = Vector{Float64}(undef, nUi * nTi)

    pgrid = Vector{Float64}(undef, npi)
    cdf   = Vector{Float64}(undef, npi)

    @inbounds for jT in 1:nTi
        T    = Tmin_f + (jT - 1) * dT
        pmax = 16.0 * sqrt(M * T) + 16.0 * T
        dp   = pmax / (npi - 1)

        # p* grid, PDF and cumulative-trapezoid CDF
        pgrid[1] = 0.0
        # w(p) = p^a exp(−(E − m)/T), with p^0 = 1
        wprev = (a == 0) ? 1.0 : 0.0        # p=0: p^a = 0 for a>=1, 1 for a=0
        cdf[1] = 0.0
        for k in 2:npi
            p = (k - 1) * dp
            pgrid[k] = p
            E = sqrt(M * M + p * p)
            w = (a == 0) ? exp(-(E - M) / T) : (p^a) * exp(-(E - M) / T)
            cdf[k] = cdf[k - 1] + 0.5 * (wprev + w) * dp
            wprev = w
        end
        norm = cdf[npi]
        invnorm = norm > 0.0 ? 1.0 / norm : 0.0
        for k in 1:npi
            cdf[k] *= invnorm
        end
        cdf[npi] = 1.0   # u = 1 maps to pmax

        # Cap at the 1 − quantile_cap quantile. The tail up to pmax carries almost no weight, but linear
        # interpolation across the last u bin would spread a fraction 1/nU of the draws over it and
        # raise ⟨p²⟩.
        p_hi = pgrid[npi]
        thr = 1.0 - Float64(quantile_cap)
        for k in 1:npi
            if cdf[k] >= thr
                p_hi = pgrid[k]
                break
            end
        end

        # invert F(p) = u onto the u grid
        base = (jT - 1) * nUi
        k = 1
        for iu in 1:nUi
            u = (iu - 1) / (nUi - 1)
            while k < npi && cdf[k + 1] < u
                k += 1
            end
            c0 = cdf[k]; c1 = cdf[k + 1]
            p0 = pgrid[k]; p1 = pgrid[k + 1]
            frac = (c1 > c0) ? (u - c0) / (c1 - c0) : 0.0
            frac = frac < 0.0 ? 0.0 : (frac > 1.0 ? 1.0 : frac)
            pval = p0 + frac * (p1 - p0)
            invCDF[base + iu] = pval < p_hi ? pval : p_hi
        end
    end

    return invCDF, nUi, nTi, Tmin_f, invdT
end

end # module Transport
