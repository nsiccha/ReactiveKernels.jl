using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsCpp, ReactiveKernelsPPL
using Test
HSGP_BUILDS = Dict{String,Any}()
function run_case(name, brmi)
    println("CASE ", name); flush(stdout)
    rk = RKBRMI(brmi)
    HSGP_BUILDS[name] = rk
    entry = cpp_entry(rk.model, rk_bound_plan(rk); want=:sampler, name=:hsgp_repro, gradient=:unconstrained)
    dir = joinpath(CHECK, name)
    mkpath(dir)
    write(joinpath(dir, "kernel.cpp"), entry.source)
    write(joinpath(dir, "kernel.h"), cpp_header(entry))
    println("EMITTED ", name, " bytes=", sizeof(entry.source)); flush(stdout)
end
# 1. Cumulated Matérn 3/2 HSGP (non-stationary, c=1.5)
let nt = 25, ngp = 24, nc = 18
    d = (; step=collect(1.0:ngp), day=collect(1:nt), n_gp=ngp, n_centre=nc,
           hold_pos=min.(1:nt, ngp + 1), centre_pos=collect(1:nc),
           k_gp=8, c_gp=1.5,
           y=0.3 .* sin.((1:nt) ./ 5) .+ 0.1)
    m = @brm d begin
        gp_step ~ 0 + hsgp(step; k = k_gp, c = c_gp, cov = :matern32)
        gp_level = vcat(0.0, cumsum(gp_step))
        gp_path = gp_level[hold_pos]
        gp_rt = gp_path .- sum(gp_path[centre_pos]) / n_centre
        sigma ~ Exponential(1)
        mu ~ 1 + offset(gp_rt)
        y .~ Normal.(mu, sigma)
    end
    run_case("1a_cumulated_hsgp_matern32_c", m)
end

# 1b. Cumulated Matérn 3/2 HSGP with explicit domain=(lo, hi)
let nt = 25, ngp = 24, nc = 18
    d = (; step=collect(1.0:ngp), day=collect(1:nt), n_gp=ngp, n_centre=nc,
           hold_pos=min.(1:nt, ngp + 1), centre_pos=collect(1:nc),
           k_gp=8, dom_lo=-10.0, dom_hi=40.0,
           y=0.3 .* sin.((1:nt) ./ 5) .+ 0.1)
    m = @brm d begin
        gp_step ~ 0 + hsgp(step; k = k_gp, domain = (dom_lo, dom_hi), cov = :matern32)
        gp_level = vcat(0.0, cumsum(gp_step))
        gp_path = gp_level[hold_pos]
        gp_rt = gp_path .- sum(gp_path[centre_pos]) / n_centre
        sigma ~ Exponential(1)
        mu ~ 1 + offset(gp_rt)
        y .~ Normal.(mu, sigma)
    end
    run_case("1b_cumulated_hsgp_matern32_domain", m)
end

# 1c. Periodic HSGP
let nt = 25
    d = (; step=collect(1.0:nt), k_gp=6, per=7.0, y=0.3 .* sin.((1:nt) ./ 5) .+ 0.1)
    m = @brm d begin
        sigma ~ Exponential(1)
        mu ~ 1 + hsgp(step; k = k_gp, cov = :periodic, period = per)
        y .~ Normal.(mu, sigma)
    end
    run_case("1c_hsgp_periodic", m)
end

