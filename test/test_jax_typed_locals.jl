module JAXTypedLocalTests
# A local with a declared type, `k::Int = v`, converts every value it is given, and
# throws for one that the type does not hold. `jax_source` dropped the type, so
# `k::Int = 0.5` stayed 0.5. The entries of `Int[a, b]` were cut off the same way.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const X = [0.5, 2.0, -0.25, 1.5]
const CASES = NamedTuple[]
# `q = f(x)` in the JAX functions, and in `prepare_data` where `x` is data. The gradient
# is with respect to `s`, or to `x` too for a helper that is `smooth` in it.
function on_both_sides(f; x = X, smooth = false)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(s::Float64, x::V) = begin
        q = $f(x)
        total = s * q
        return total
    end
    common = (; kernel = k, args = (2.0, x), have = (:s, :x), want = :total)
    push!(CASES, (; name = string(f, ", device"), common..., data = (), grad = smooth))
    push!(CASES, (; name = string(f, ", prepared"), common..., data = (:x,), grad = true))
end

# One assignment.
@traceable fits(x) = begin k::Int = x[2]; k + 0.5 end
@traceable fraction(x) = begin k::Int = x[1]; k + 0.5 end
@traceable single(x) = begin a::Float32 = x[2] / 3; a + 0.0 end
@traceable integer_as_float(x) = begin a::Float64 = length(x); a / 3 end
@traceable as_bool(x) = begin b::Bool = x[2] - 1; b ? x[1] : x[3] end
@traceable no_bool(x) = begin b::Bool = x[2]; b ? x[1] : x[3] end
@traceable too_large(x) = begin k::Int32 = x[2] * 2e10; k + 0.5 end
@traceable any_real(x) = begin a::Real = x[1]; 2a end
@traceable a_vector(x) = begin v::Vector{Float64} = x; sum(v) + v[2] end
foreach(on_both_sides, (fits, fraction, single, integer_as_float, as_bool, no_bool, too_large))
foreach(f -> on_both_sides(f; smooth = true), (any_real, a_vector))

# Every later assignment.
@traceable assigned_again(x) = begin k::Int = 1; k = x[2]; k + 0.5 end
@traceable fraction_later(x) = begin k::Int = 1; k = x[1]; k + 0.5 end
@traceable declared_later(x) = begin local k::Int; k = x[1]; k + 0.5 end
@traceable updated(x) = begin k::Int = 1; k += x[2]; k *= 3; k + 0.5 end
@traceable fraction_added(x) = begin k::Int = 1; k += x[1]; k + 0.5 end
@traceable narrow_sum(x) = begin a::Float32 = 0.1; a += x[4]; a / 3 end
@traceable one_of_two(x) = begin k::Int = 1; k, z = x[2], x[1]; k + z end
@traceable fraction_of_two(x) = begin k::Int = 1; (k, z) = (x[1], x[2]); k + z end
@traceable by_property(x) = begin k::Int = 1; (; k, z) = (; k = x[2], z = x[1]); k + z end
foreach(on_both_sides, (assigned_again, fraction_later, declared_later, updated, fraction_added,
                        narrow_sum, one_of_two, fraction_of_two, by_property))

# In a branch and in a loop.
@traceable in_a_branch(x) = begin k::Int = 1; if x[2] > 1; k = x[2]; end; k + 0.5 end
@traceable fraction_in_a_branch(x) = begin k::Int = 1; if x[2] > 1; k = x[1]; end; k + 0.5 end
@traceable other_branch(x) = begin k::Int = 1; if x[2] > 5; k = x[1]; end; k + 0.5 end
@traceable in_a_loop(x) = begin k::Int = 0; for i in eachindex(x); k += 4x[i]; end; k + 0.5 end
@traceable fraction_in_a_loop(x) = begin k::Int = 0; for i in eachindex(x); k += x[i]; end; k + 0.5 end
@traceable summed(x) = begin a::Float64 = 0; for i in eachindex(x); a += x[i]^2; end; a end
@traceable rounded_sum(x) = begin a::Float32 = 0; for i in eachindex(x); a += x[i] / 7; end; a + 0.0 end
@traceable own_in_a_loop(x) = begin a = 0.0; for i in 2:2; k::Int = x[i]; a += k; end; a end
foreach(on_both_sides, (in_a_branch, fraction_in_a_branch, other_branch, in_a_loop, fraction_in_a_loop,
                        rounded_sum, own_in_a_loop))
on_both_sides(summed; smooth = true)

# Another variable of the same name, and the value of the assignment itself.
@traceable another_k(x) = begin k::Int = 1; y = let k = x[1]; 2k end; k + y end
@traceable argument_of_a_function(x) = begin k::Int = 1; f = k -> 2k; f(x[1]) + k end
@traceable the_value(x) = begin y = (k::Int = x[2]); y / 4 + k end
foreach(on_both_sides, (another_k, argument_of_a_function, the_value))

# Entries of a typed array.
@traceable whole_entries(x) = begin v = Int[x[2], 3]; sum(v) + 0.5 end
@traceable fraction_entry(x) = begin v = Int[x[1], 2]; sum(v) + 0.5 end
@traceable single_entries(x) = begin v = Float32[x[2] / 3, 2]; sum(v) + 0.0 end
@traceable float_entries(x) = begin v = Float64[x[1], 2]; sum(v) + v[1] end
@traceable narrow_entries(x) = begin v = Int32[i * 2_000_000_000 for i in 1:2]; sum(v) + x[1] end
@traceable whole_comprehension(x) = begin v = Int[4v for v in x]; sum(v) + 0.5 end
@traceable fraction_comprehension(x) = begin v = Int[v for v in x]; sum(v) + 0.5 end
foreach(on_both_sides, (whole_entries, fraction_entry, single_entries, narrow_entries,
                        whole_comprehension, fraction_comprehension))
on_both_sides(float_entries; smooth = true)

@testset "declared types convert as in Julia" begin
    rk_jax_test_cases(CASES)
end

end
