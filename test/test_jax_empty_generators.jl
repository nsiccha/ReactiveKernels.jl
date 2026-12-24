module JAXEmptyGeneratorTests
# `sum` and `prod` of a generator without elements throw in Julia, as such a generator
# has no element type to give a zero of. `jax_source` gave 0 and 1. With `init` the
# value is `init`, and `any` and `all` of nothing have one.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const CASES = NamedTuple[]
function with_entries_and_without(f; empty = Float64[], grad = true)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(s::Float64, x::V) = begin
        q = $f(x)
        total = s * q
        return total
    end
    common = (; kernel = k, have = (:s, :x), want = :total)
    for (what, x) in ((", entries", [0.5, 1.5, 2.0]), (", none", empty))
        push!(CASES, (; name = string(f, what, ", device"), common..., args = (2.0, x), data = (), grad))
        push!(CASES, (; name = string(f, what, ", prepared"), common..., args = (2.0, x), data = (:x,), grad = true))
    end
end
@traceable by_index(x) = sum(x[i]^2 for i in eachindex(x))
@traceable by_entry(x) = sum(2v for v in x)
@traceable by_pair(x) = sum(i * v for (i, v) in enumerate(x))
@traceable product(x) = prod(1 + v for v in x)
@traceable counted(x) = sum(1 for v in x) + 0.5
@traceable from_init(x) = sum((v^2 for v in x); init = 1.5)
@traceable product_from_init(x) = prod((v for v in x); init = 1.5)
@traceable two_axes(x) = sum(v * w for v in x, w in 1:2)
@traceable some_or_all(x) = (any(v > 1 for v in x) ? 1.0 : 2.0) + (all(v > 1 for v in x) ? 10.0 : 20.0)
@traceable guarded(x) = isempty(x) ? 3.0 : sum(v^2 for v in x)
foreach(with_entries_and_without, (by_index, by_entry, by_pair, product, counted, from_init, product_from_init,
                                   two_axes, some_or_all, guarded))
# A filter that keeps nothing.
@traceable filtered(x) = sum(v^2 for v in x if v > 0.2)
with_entries_and_without(filtered; empty = [-1.0, -2.0])

# A branch on a parameter that is not taken holds the empty generator.
@traceable untaken(s, x) = s > 100 ? sum(v for v in x) : s
@kernel untaken_kernel(s::Float64, x::V) = begin
    total = untaken(s, x)^2
    return total
end
for data in ((), (:x,))
    push!(CASES, (; name = "untaken, $data", kernel = untaken_kernel, args = (2.0, Float64[]), have = (:s, :x),
                  data, want = :total, grad = true))
end

# Groups whose length is data: every one has entries, or one has none.
@kernel groups(s::Float64, x::V, first::Vector{Int}, last::Vector{Int}) = begin
    cells = plate(first, last, Ref(x), Ref(s)) do a, b, x, s
        abs2(sum(s * x[i] for i in a:b))
    end
    total = sum(cells)
    return total
end
for (what, last) in (("full groups", [2, 3, 5]), ("an empty group", [2, 2, 5]))
    push!(CASES, (; name = what, kernel = groups, args = (2.0, [0.5, 1.5, 2.0, -1.0, 0.25], [1, 3, 4], last),
                  have = (:s, :x, :first, :last), data = (:x, :first, :last), want = :total, grad = true))
end

@testset "generators without elements as in Julia" begin
    rk_jax_test_cases(CASES)
end

@testset "a length known while tracing is not tested when the program runs" begin
    text = jax_source(kernel_of_by_index; have = (:s, :x), want = :total).text
    @test occursin("reducing over an empty collection", text)
    @test !occursin("_rk_check(", text)
end

end
