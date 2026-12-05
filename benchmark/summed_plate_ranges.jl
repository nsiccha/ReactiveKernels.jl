# Bounded public reproductions for summed-plate range defects 05gbm2e/0mv75ru.
# Run in an environment with this checkout and Enzyme:
#   julia --project=<env> benchmark/summed_plate_ranges.jl
# This reports reference disagreements; it is not an acceptance test of a fix.
using ReactiveKernels, Enzyme

@kernel range_power(rows::Vector{Float64}, s::Float64) = begin
    terms = plate(rows) do x
        (x / s)^2
    end
    total::Float64 = sum(terms)
    return total
end
@kernel range_abs2(rows::Vector{Float64}, s::Float64) = begin
    terms = plate(rows) do x
        abs2(x / s)
    end
    total::Float64 = sum(terms)
    return total
end
@kernel range_product(rows::Vector{Float64}, s::Float64) = begin
    terms = plate(rows) do x
        z = x / s
        z * z
    end
    total::Float64 = sum(terms)
    return total
end
@kernel range_normal(rows::Vector{Float64}, s::Float64) = begin
    terms = plate(rows) do x
        -0.5 * (x / s)^2 - log(s)
    end
    total::Float64 = sum(terms)
    return total
end
@kernel range_normal_live_location(rows::Vector{Float64}, mu::Float64, s::Float64) = begin
    terms = plate(rows) do x
        -0.5 * ((x - mu) / s)^2 - log(s)
    end
    total::Float64 = sum(terms)
    return total
end

function reference_power(rows, s)
    total = 0.0
    for x in rows
        total += (x / s)^2
    end
    total
end
function reference_abs2(rows, s)
    total = 0.0
    for x in rows
        total += abs2(x / s)
    end
    total
end
function reference_product(rows, s)
    total = 0.0
    for x in rows
        z = x / s
        total += z * z
    end
    total
end
function reference_normal(rows, s)
    total = 0.0
    for x in rows
        total += -0.5 * (x / s)^2 - log(s)
    end
    total
end
function reference_normal_live_location(rows, mu, s)
    total = 0.0
    for x in rows
        total += -0.5 * ((x - mu) / s)^2 - log(s)
    end
    total
end

scale_derivative(f, args...) = last(only(Enzyme.autodiff(
    Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
    map(Enzyme.Const, args[1:end-1])..., Enzyme.Active(last(args)))))

function report(name, spec, reference, cases)
    fast = prepare(spec)
    literal = prepare(spec; simplify=false)
    println("PREPARED\t", name)
    for c in cases
        case, args = first(c), Base.tail(c)
        values = (reference(args...), literal(args...), fast(args...))
        gradients = map(f -> scale_derivative(f, args...), (reference, literal, fast))
        println(join((name, case, length(first(args)), last(args), values..., gradients...), '\t'))
        flush(stdout)
    end
end

println("Julia ", VERSION, " commit=", Base.GIT_VERSION_INFO.commit_short)
println("RK ", pkgversion(ReactiveKernels), " source=", pathof(ReactiveKernels))
println("Enzyme ", pkgversion(Enzyme), " source=", pathof(Enzyme))
if isdefined(Enzyme, :dogfood_libenzyme)
    native = Enzyme.dogfood_libenzyme()
    println("libEnzyme ", native)
    native.matches || error("The loaded Enzyme build does not match the declared dogfood build")
end
println("spelling\tcase\tn\ts\tjulia\tliteral\toptimized\tds_julia\tds_literal\tds_optimized")
square_cases = (
    ("underflow", [1e-170], 1e-150),
    ("subnormal_square", [1e-160], 1e-150),
    ("unscaled_overflow", [1e160], 1e10),
    ("ordinary", [2.0], 1.3),
    ("empty", Float64[], 1.3),
)
for (name, spec, reference) in (("power", range_power, reference_power),
                               ("abs2", range_abs2, reference_abs2),
                               ("product", range_product, reference_product))
    report(name, spec, reference, square_cases)
end
report("normal", range_normal, reference_normal, (
    ("finite_two_rows", [2.2e154, 2.2e154], 1.9),
    ("authored_overflow", [1.5e154], 1.0),
    ("ordinary", [2.0, -0.5], 1.9),
    ("empty", Float64[], 1.9),
))
report("normal_live_location", range_normal_live_location, reference_normal_live_location, (
    ("finite_two_rows", [2.2e154, 2.2e154], 0.0, 1.9),
    ("authored_overflow", [1.5e154], 0.0, 1.0),
    ("ordinary", [2.0, -0.5], 0.0, 1.9),
    ("empty", Float64[], 0.0, 1.9),
))
println("RANGE_REPRO_COMPLETE")
