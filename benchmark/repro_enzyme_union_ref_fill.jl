# Backend-only reproduction of ReactiveKernels snag nested-fill-help-2499e909.
# Requires only Enzyme. Run in a fresh Julia process; no runtime activity or
# custom derivative rules. A repaired backend must pass all assertions.
using Enzyme

function filled_square(x, slot)
    out = fill!(slot[], 1.0)
    out[2] = x[1]^2
    out[2]
end

function stored_square(x, slot)
    out = slot[]
    out[1] = 1.0
    out[2] = x[1]^2
    out[2]
end

function check_case(f, slot)
    x = [0.1]
    dx = zeros(1)
    shadow = Enzyme.make_zero(slot)
    fd = (f(x .+ 1e-6, slot) - f(x .- 1e-6, slot)) / 2e-6
    value = f(x, slot)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, f, Enzyme.Active,
                            Enzyme.Duplicated(x, dx),
                            Enzyme.Duplicated(slot, shadow))
    println("case=", nameof(f), " slot=", typeof(slot),
            " value=", value, " ad_value=", result[2],
            " expected=", 2x[1], " finite_difference=", fd,
            " gradient=", dx[1], " shadow=", shadow[])
    @assert x == [0.1]
    @assert result[2] == value
    @assert isapprox(fd, 0.2; atol=1e-10)
    isapprox(dx[1], 0.2; atol=1e-10)
end

println("Julia ", VERSION, "; Enzyme ", Base.pkgversion(Enzyme))
println(Enzyme.dogfood_libenzyme())
@assert !isdefined(Main, :ReactiveKernels)
concrete = check_case(filled_square, Ref(zeros(2)))
scalar_stores = check_case(stored_square,
                          Ref{Union{Nothing,Vector{Float64}}}(zeros(2)))
union_fill = check_case(filled_square,
                       Ref{Union{Nothing,Vector{Float64}}}(zeros(2)))
println("concrete_pass=", concrete, " scalar_stores_pass=", scalar_stores,
        " union_fill_pass=", union_fill)
@assert concrete && scalar_stores && union_fill
