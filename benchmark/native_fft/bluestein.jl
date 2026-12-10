using ReactiveKernels, Enzyme, AbstractFFTs, FFTA, LinearAlgebra, Statistics
using ADTypes: AutoEnzyme

# Exact reference dense basis (same formula as primary.jl gp_basis_table)
function ref_basis(gp_type::Int64, gp_M::Int64, gp_L::Float64, w0::Float64, n::Int64)
    count = gp_type == 1 ? 2 * gp_M : gp_M
    out = zeros(n, count)
    centre = (n + 1) / 2
    for j in 1:gp_M
        for t in 1:n
            x = 2 * (t - centre) / (n - 1)
            if gp_type == 1
                angle = (w0 * x) * j
                out[t, j] = cos(angle)
                out[t, gp_M + j] = sin(angle)
            else
                out[t, j] = sin(pi / (2 * gp_L) * (x + gp_L) * j) / sqrt(gp_L)
            end
        end
    end
    out
end

# Data-only Bluestein chirp plan for evenly-spaced 1D HSGP basis on [-1, 1]:
#   gp_type != 1 (SE / Matern): phi_j(x_t) = sin(pi*(x_t + L)/(2*L)*j) / sqrt(L)
#   gp_type == 1 (Periodic):    cos(w0*x_t*j), sin(w0*x_t*j)
# Works for ANY real gp_L > 0 and ANY real w0, in O((n+M) log(n+M)) time and O(n+M) space.
@kernel gp_bluestein_plan(gp_on::Bool, gp_type::Int64, gp_M::Int64,
    gp_L::Float64, w0::Float64, gp_dimension::Int64) = begin
    plan = begin
        if !gp_on || gp_dimension <= 0 || gp_M <= 0
            zeros(0)
        elseif gp_dimension == 1
            zeros(0)
        else
            n = gp_dimension
            M = gp_M
            P = 2
            while P < n + M - 1
                P = 2 * P
            end
            # Angles in half-turns (multiples of pi) for full precision at large n, M:
            # angle(t, j) = pi * (j * a_pi + j * (t - 1) * b_pi)
            periodic = gp_type == 1
            a_pi = periodic ? (-w0 / pi) : ((gp_L - 1.0) / (2.0 * gp_L))
            b_pi = periodic ? (2.0 * w0 / (pi * (n - 1))) : (1.0 / (gp_L * (n - 1)))
            scale = periodic ? 1.0 : (1.0 / sqrt(gp_L))
            invP = 1.0 / P

            out = zeros(2 * M + 2 * n + 2 * P)
            # u[k+1] = scale * exp(i * pi * ((k+1)*a_pi + 0.5*b_pi*k^2))
            for k in 0:(M - 1)
                h = (k + 1) * a_pi + 0.5 * b_pi * (Float64(k) * Float64(k))
                r = h - 2.0 * floor(0.5 * h)
                th = pi * r
                out[k + 1] = scale * cos(th)
                out[M + k + 1] = scale * sin(th)
            end
            # v[t] = exp(i * pi * ((t-1)*b_pi + 0.5*b_pi*(t-1)^2))
            off_v = 2 * M
            for t in 1:n
                tm1 = Float64(t - 1)
                h = tm1 * b_pi + 0.5 * b_pi * (tm1 * tm1)
                r = h - 2.0 * floor(0.5 * h)
                th = pi * r
                out[off_v + t] = cos(th)
                out[off_v + n + t] = sin(th)
            end
            # w[0..P-1]: circular chirp exp(-i * pi * 0.5 * b_pi * d^2)
            w = fill(Complex(0.0, 0.0), P)
            for d in 0:(n - 1)
                df = Float64(d)
                h = -0.5 * b_pi * (df * df)
                r = h - 2.0 * floor(0.5 * h)
                th = pi * r
                w[d + 1] = Complex(cos(th), sin(th))
            end
            for d in 1:(M - 1)
                df = Float64(d)
                h = -0.5 * b_pi * (df * df)
                r = h - 2.0 * floor(0.5 * h)
                th = pi * r
                w[P - d + 1] = Complex(cos(th), sin(th))
            end
            W = AbstractFFTs.fft(w)
            off_W = 2 * M + 2 * n
            for i in 1:P
                out[off_W + i] = real(W[i]) * invP
                out[off_W + P + i] = imag(W[i]) * invP
            end
            out
        end
    end
    return plan
end

@kernel gp_bluestein_noise(gp_on::Bool, gp_type::Int64, gp_M::Int64,
    gp_dimension::Int64, plan::AbstractVector{Float64},
    c::AbstractVector{Float64}) = begin
    noise = begin
        if !gp_on || gp_dimension <= 0 || gp_M <= 0
            zeros(gp_on ? gp_dimension : 0)
        elseif gp_dimension == 1
            zeros(1)
        else
            n = gp_dimension
            M = gp_M
            P = 2
            while P < n + M - 1
                P = 2 * P
            end
            periodic = gp_type == 1
            a = fill(Complex(0.0, 0.0), P)
            for k in 0:(M - 1)
                ur = plan[k + 1]
                ui = plan[M + k + 1]
                if periodic
                    cr = c[k + 1]
                    ci = -c[M + k + 1]
                    a[k + 1] = Complex(cr * ur - ci * ui, cr * ui + ci * ur)
                else
                    ck = c[k + 1]
                    a[k + 1] = Complex(ck * ur, ck * ui)
                end
            end
            A = AbstractFFTs.fft(a)
            off_W = 2 * M + 2 * n
            prod = fill(Complex(0.0, 0.0), P)
            for i in 1:P
                ar = real(A[i])
                ai = imag(A[i])
                wr = plan[off_W + i]
                wi = plan[off_W + P + i]
                prod[i] = Complex(ar * wr - ai * wi, ar * wi + ai * wr)
            end
            z = AbstractFFTs.bfft(prod)
            off_v = 2 * M
            out = zeros(n)
            for t in 1:n
                vr = plan[off_v + t]
                vi = plan[off_v + n + t]
                zr = real(z[t])
                zi = imag(z[t])
                if periodic
                    out[t] = vr * zr - vi * zi
                else
                    out[t] = vr * zi + vi * zr
                end
            end
            out
        end
    end
    return noise
end

@kernel bluestein_loss(gp_on::Bool, gp_type::Int64, gp_M::Int64,
    gp_dimension::Int64, plan::AbstractVector{Float64},
    c::AbstractVector{Float64}, tw::AbstractVector{Float64}) = begin
    y = gp_bluestein_noise(gp_on, gp_type, gp_M, gp_dimension, plan, c)
    loss = begin
        s = 0.0
        for t in 1:length(y)
            s += y[t] * tw[t]
        end
        s
    end
    return loss
end

@kernel dense_loss(PHI::AbstractMatrix{Float64}, c::AbstractVector{Float64},
    tw::AbstractVector{Float64}) = begin
    y = PHI * c
    loss = begin
        s = 0.0
        for t in 1:length(y)
            s += y[t] * tw[t]
        end
        s
    end
    return loss
end
