# Standalone CPU reproducer: only Enzyme is required.
#
# Each function squares two numbers, keeps the squares in a vector and returns
# the first plus three times the second. At `x = [0.5, 1.0]` the value is 3.25
# and the gradient is `[1.0, 6.0]`. The functions differ in how the vector gets
# its entries.
#
# With registered Enzyme 0.13.233, 0.13.238 and 0.13.239, the same with all three:
# - on Julia 1.10 the first four give wrong gradients without an error (the first
#   two versions on 1.10.14, the last on 1.10.12): what the vector held before a
#   `push!` loses its slope;
# - on Julia 1.12.7 those four are right, and `any_cells` stops with an
#   `IllegalTypeAnalysisException`.
# Enzyme's `dogfood` line gives all six right on both (`997c1cc0` on Julia
# 1.10.12, `450d6d98` on 1.12.7).
#
#   julia --project=<environment with Enzyme> repro_enzyme_vector_push.jl
using Enzyme

push_read(x) = (s = [x[1]^2]; push!(s, x[2]^2); s[1] + 3s[2])
push_pop(x) = (s = Float64[x[1]^2]; push!(s, x[2]^2); t = pop!(s); s[1] + 3t)
function grown(x)
    s = Float64[]
    for v in x
        push!(s, v^2)
    end
    total, weight = 0.0, 3.0
    while !isempty(s)
        total += weight * pop!(s)
        weight -= 2.0
    end
    total
end
two_first(x) = (s = Float64[x[1]^2, x[2]^2]; push!(s, x[1] * x[2]); s[1] + 3s[2] + 0.0 * s[3])
# The vector has its length from the start.
by_index(x) = (s = Vector{Float64}(undef, 2); s[1] = x[1]^2; s[2] = x[2]^2; s[1] + 3s[2])
# The vector holds values of any type.
function any_cells(x)
    s = Any[]
    for v in x
        push!(s, Base.inferencebarrier(v^2))
    end
    (sum(s) + 2.0 * s[2]::Float64)::Float64
end

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " from ", pathof(Enzyme))
for f in (push_read, push_pop, grown, two_first, by_index, any_cells)
    x, slope = [0.5, 1.0], zeros(2)
    outcome = try
        autodiff(Reverse, Const(f), Active, Duplicated(x, slope))
        (slope ≈ [1.0, 6.0] ? "right  " : "WRONG  ") * string(slope)
    catch err
        "stops  " * string(nameof(typeof(err)))
    end
    println(rpad(nameof(f), 11), outcome, "  value ", f([0.5, 1.0]))
end
