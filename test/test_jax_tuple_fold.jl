module JAXTupleFoldTests
using ReactiveKernels, Test, Enzyme
include("jax_python.jl")

# A trailing Vararg formal reads as the tuple of its arguments, also an empty one.
@traceable rest_total(a, xs...) = a * sum(xs; init = 0.5)
@traceable rest_product(a, xs...) = a + prod(abs2, xs; init = 2.0)

# Tuple reductions as Julia folds them: in order from `init`, which is the
# value of an empty tuple, with `init`'s own type.
const forms = (
    empty_sum = :(sum((); init = 0.0)),
    empty_int_init = :(sum((); init = 0)),
    empty_float32_init = :(sum((); init = 2.0f0)),
    empty_input_init = :(sum((); init = x)),
    empty_mapped_sum = :(sum(abs2, (); init = 1.0)),
    empty_prod = :(prod((); init = 2.0)),
    empty_input_prod = :(prod((); init = x)),
    empty_mapped_prod = :(prod(abs2, (); init = 2.0)),
    pair_sum = :(sum((x, 2x); init = 0.5)),
    ordered_sum = :(sum((x, x); init = 1e16)),
    mixed_sum = :(sum((x, 3); init = 1)),
    mapped_sum = :(sum(abs2, (x, 3.0); init = 1)),
    pair_prod = :(prod((x, 2x); init = 0.5)),
    mapped_prod = :(prod(abs2, (x, 3.0); init = 2)),
    mapped_prod_without_init = :(prod(abs2, (x, 3.0))),
    bool_count = :(sum((x > 0, x > 1); init = 0)),
    rest_none = :(rest_total(x)),
    rest_one = :(rest_total(x, x)),
    rest_three = :(rest_total(x, x, 2x, 3.0)),
    rest_product_none = :(rest_product(x)),
    rest_product_two = :(rest_product(x, 3.0, x)),
    lazy_arms = :(x > 0 ? sum((x, 2x); init = 1.0) : prod(abs2, (); init = x)),
)
for (name, form) in pairs(forms)
    @eval @kernel $name(x::Float64) = begin
        total = x + $form
        return total
    end
end
# Small integers widen as Julia's `add_sum` and `mul_prod` widen them.
@kernel small_sum(s::Float64, n::Int64) = begin
    total = s * sum(identity, (Int8(n), Int8(n)); init = Int8(0))
    return total
end
@kernel small_prod(s::Float64, n::Int64) = begin
    total = s * prod((Int8(n), Int8(2)); init = Int8(1))
    return total
end
# Runtime arrays keep runtime reductions; a cell folds its own fixed tuple.
@kernel vector_folds(x::Float64, v::Vector{Float64}) = begin
    total = x * sum(v; init = 0.5) + prod(v; init = 2.0) + sum(abs2, v; init = 1.0)
    return total
end
@kernel cell_folds(x::Float64, v::Vector{Float64}) = begin
    parts = plate(v, Ref(x)) do e, a
        a * sum((e, 2e); init = 0.5) + rest_total(e) + prod((); init = a)
    end
    total = sum(parts)
    return total
end
# A tuple of `k` elements folds in `k` steps from one binding of the tuple.
fixed_arity(k) = Core.eval(@__MODULE__, :(@kernel $(Symbol(:arity_, k))(x::Float64) = begin
    total = sum(($((:($i * x) for i in 1:k)...),); init = 0.5)
    return total
end))

@testset "JAX tuple sum/prod fold from init" begin
    mktempdir() do dir
        xs = [1.0, 1.7, -0.6]
        records = String[]
        for name in keys(forms)
            spec = getfield(@__MODULE__, name)
            native = prepare(spec; want = :total)
            values = [native(x) for x in xs]
            grads = [Enzyme.autodiff(Reverse, native, Active, Active(x))[1][1] for x in xs]
            write(joinpath(dir, string(name, ".py")), jax_source(spec; want = :total))
            push!(records, "(" * join(_rk_py.((string(name), xs, values, grads)), ", ") * ")")
        end
        write(joinpath(dir, "cases.py"), "CASES = [" * join(records, ",\n") * "]\n")
        # An empty tuple's sum is `init` itself, with `init`'s type.
        @test sum((); init = 0) === 0 && prod((); init = 2.0f0) === 2.0f0
        # Julia adds in order from `init`; adding the elements first differs.
        @test prepare(ordered_sum; want = :total)(1.0) == 1.0 + ((1e16 + 1.0) + 1.0) !=
              1.0 + (1e16 + (1.0 + 1.0))
        for (name, spec) in ((:small_sum, small_sum), (:small_prod, small_prod))
            @test prepare(spec; want = :total)(1.5, 100) == 300.0
            write(joinpath(dir, string(name, ".py")), jax_source(spec; want = :total))
        end
        src = string(jax_source(vector_folds; want = :total))
        @test occursin("jnp.sum(v)", src) && occursin("jnp.prod(v)", src) && !occursin("values", src)
        vector_records = String[]
        for (name, spec) in ((:vector_folds, vector_folds), (:cell_folds, cell_folds))
            native = prepare(spec; want = :total)
            write(joinpath(dir, string(name, ".py")), jax_source(spec; want = :total))
            for n in (0, 3, 19)
                v = collect(range(-0.8, 1.3; length = n))
                g = Enzyme.autodiff(Reverse, native, Active, Active(1.7), Const(v))[1][1]
                push!(vector_records,
                      "(" * join(_rk_py.((string(name), n, v, native(1.7, v), g)), ", ") * ")")
            end
        end
        write(joinpath(dir, "vector_cases.py"), "CASES = [" * join(vector_records, ",\n") * "]\n")
        # The fixed arity, not data, sets the fold's length: one step per element.
        lines = Dict(k => count(==('\n'), string(jax_source(fixed_arity(k); want = :total)))
                     for k in (2, 4, 8))
        @test lines[4] - lines[2] == 2 && lines[8] - lines[4] == 4
        @test count("3 * x", string(jax_source(fixed_arity(4); want = :total))) == 1
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_tuple_fold.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end
end
