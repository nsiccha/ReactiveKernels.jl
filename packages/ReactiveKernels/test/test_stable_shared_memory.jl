# A write in place through a second name for an array. The stable rewrites
# (`src/stable_rewrites.jl`) read `log.(e)` with `e = exp.(x)` as `x`, which
# holds only while no statement between the two has written `x`. A write
# through another name for the same memory (`y = x; y[1] = 3`) is such a
# statement: it was not seen, and the kernel returned the sum over the
# overwritten array, without an error
# (todo `ReactiveKernels:derivative-transform/todos/2026-12-25T10-51-01-590-01o3xog`).
# `src/stable_writes.jl` finds the writes that another name may see. After one, a
# definition made before it is read only where it and all it reads are numbers,
# which no write into an array changes.
# The same holds for a write through an entry of a list, through a field, by a
# function that writes its second argument (`map!`), and by a function of the
# body that runs later than it stands.
#
# The oracle is the same statements run by Julia as written. Only where `exp` leaves
# the range of the numbers is it the exact value of a form that must be kept.
module StableSharedMemoryTest

using ReactiveKernels
using ReactiveKernels: LogExpFunctions
using LinearAlgebra
using Test

const RK = ReactiveKernels
const logistic = LogExpFunctions.logistic

# The calls of `exp` in a prepared program, plain, in RK's own form or dotted.
_is_exp(x) = (x isa Symbol || x isa GlobalRef || Meta.isexpr(x, :.)) && RK._rw_is_exp(RK._rw_resolve(x, @__MODULE__))
_exp_calls(x) = 0
function _exp_calls(ex::Expr)
    ex.head in (:quote, :inert) && return 0
    called = ex.head === :call && (_is_exp(ex.args[1]) ||
        length(ex.args) > 1 && RK._rw_is_broadcasted(RK._rw_resolve(ex.args[1], @__MODULE__)) && _is_exp(ex.args[2]))
    called + sum(_exp_calls, ex.args; init = 0)
end

# --- kernels: each spelling against the same statements run by Julia -----------

# `x = [1.0, -2.0]` at the test point, so the sum of `log.(exp.(x))` is -1.0
# whatever is written into `x` afterwards.
const Q = [0.5, -1.0]

# What stands between `e = exp.(x)` and `sum(log.(e))`, one write each.
const SPELLINGS = [
    :second_name => [:(y = x), :(y[1] = 3.0)],
    :of_identity => [:(y = identity(x)), :(y[1] = 3.0)],
    :of_an_assertion => [:(y = x::Vector{Float64}), :(y[1] = 3.0)],
    :of_vec => [:(y = vec(x)), :(y[1] = 3.0)],
    :of_reshape => [:(y = reshape(x, 2, 1)), :(y[1, 1] = 3.0)],
    :of_view => [:(y = view(x, 1:1)), :(y[1] = 3.0)],
    :view_written => [:(view(x, 1:1)[1] = 3.0)],
    :vec_written => [:(vec(x) .= 3.0)],
    :entry_updated => [:(x[1] += 2.0)],
    :whole_updated => [:(x .+= 5.0)],
    :second_name_updated => [:(y = x), :(y .*= 4.0)],
    :of_a_list => [:(xs = [x, q]), :(xs[1][1] = 3.0)],
    :of_a_field => [:(held = (; a = x)), :(held.a[1] = 3.0)],
    :of_map => [:(y = x), :(map!(abs, y, y))],
    :in_a_branch => [:(y = x), :(if q[1] > 0; y[1] = 3.0; end)],
]
# The statements in the kernel's block, in the body of a loop, and in a helper.
for (name, between) in SPELLINGS
    block = :(x = 2 .* q; e = exp.(x); $(between...); sum(log.(e)))
    loop = :(t = 0.0; for i in 1:2; x = i .* q; e = exp.(x); $(between...); t += sum(log.(e)); end; t)
    in_block, in_loop, in_helper, helper = (Symbol(name, end_) for end_ in (:_block, :_loop, :_helper, :_statements))
    @eval begin
        $helper(q) = $(Expr(:let, Expr(:block), deepcopy(block)))
        $(Symbol(name, :_steps))(q) = $(Expr(:let, Expr(:block), deepcopy(loop)))
        @kernel $in_block(q::Vector{Float64}) = begin lp::Float64 = $(deepcopy(block)) end
        @kernel $in_loop(q::Vector{Float64}) = begin lp::Float64 = $(deepcopy(loop)) end
        @kernel $in_helper(q::Vector{Float64}) = begin lp::Float64 = $helper(q) end
    end
end

@kernel shared_in_a_loop(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        t = 0.0
        for i in 1:2
            t += sum(log.(e))
            y = x
            y[i] = 3.0
        end
        t
    end
end
@kernel shared_logistic(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        p = logistic.(x)
        y = x
        y[1] = 3.0
        sum(log.(p))
    end
end
@kernel shared_logistic_complement(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        p = logistic.(x)
        y = x
        y[1] = 3.0
        sum(log1p.(-p))
    end
end
@kernel shared_softplus(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        y = x
        y[1] = 3.0
        sum(log1p.(e))
    end
end
# The logistic written out, and the minus of its exponent under a name.
@kernel shared_written_logistic(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        p = 1 ./ (1 .+ exp.(.-x))
        y = x
        y[1] = 3.0
        sum(log.(p) .+ log1p.(.-p))
    end
end
@kernel shared_minus_of_logistic(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        v = .-x
        y = x
        y[1] = 3.0
        sum(log.(1 ./ (1 .+ exp.(v))))
    end
end

# A helper whose source stands in a file, which a preparation can read.
function overwritten_in_a_helper(q)
    x = 2 .* q
    e = exp.(x)
    y = x
    y[1] = 3.0
    sum(log.(e))
end
@kernel shared_in_a_helper(q::Vector{Float64}) = begin
    lp::Float64 = overwritten_in_a_helper(q)
end

# A local whose declared type can round what it gets, here a type that the kernel is given as a value.
after_one(x) = x + one(x)
@eval @kernel shared_typed_local(q::Vector{Float32}) = begin
    lp::Float32 = begin
        local e::$(Vector{Float32})
        x = [after_one(q[1]), after_one(q[2])]
        e = exp.(x)
        x .= 0.0f0
        sum(log.(e))
    end
end

# The non-allocating program is tested where its extension is loaded
# (test_stable_rewrites_nonallocating.jl).
const PREPARERS = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
    (prepare,) : (prepare, prepare_nonallocating)

@testset "a write through a second name: the value Julia gives" begin
    for (name, _) in SPELLINGS, (place, julia) in ((:_block, :_statements), (:_loop, :_steps), (:_helper, :_statements))
        @testset "$name$place" begin
            kernel, value = getfield(@__MODULE__, Symbol(name, place)), getfield(@__MODULE__, Symbol(name, julia))(copy(Q))
            # Julia's sum over the array as it was: -1 for `2 .* Q`, and -1/2 more for `1 .* Q`.
            @test value ≈ (place === :_loop ? -1.5 : -1.0)
            for prepared in PREPARERS
                @test prepared(kernel)(copy(Q)) ≈ value rtol = 1e-14
            end
        end
    end
    @test prepare(second_name_block; simplify = false)(copy(Q)) ≈ -1.0 rtol = 1e-14
    for prepared in PREPARERS
        @test prepared(shared_in_a_loop)(copy(Q)) ≈ -2.0 rtol = 1e-14
        @test prepared(shared_in_a_helper)(copy(Q)) ≈ -1.0 rtol = 1e-14
        @test prepared(shared_typed_local)(Float32[0.3, 0.7]) ≈ 3
        @test prepared(shared_logistic)(copy(Q)) ≈ log(logistic(1.0)) + log(logistic(-2.0)) rtol = 1e-14
        @test prepared(shared_logistic_complement)(copy(Q)) ≈ log(logistic(-1.0)) + log(logistic(2.0)) rtol = 1e-14
        @test prepared(shared_softplus)(copy(Q)) ≈ log1p(exp(1.0)) + log1p(exp(-2.0)) rtol = 1e-14
        @test prepared(shared_written_logistic)(copy(Q)) ≈
            sum(log(logistic(x)) + log(logistic(-x)) for x in (1.0, -2.0)) rtol = 1e-14
        @test prepared(shared_minus_of_logistic)(copy(Q)) ≈ log(logistic(1.0)) + log(logistic(-2.0)) rtol = 1e-14
    end
end

# --- what the rewrite keeps ----------------------------------------------------

@kernel nothing_written(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        sum(log.(e))
    end
end
@kernel another_array_written(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        z = zeros(2)
        z[1] = 3.0
        sum(log.(e)) + z[2]
    end
end
@kernel a_copy_written(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        y = copy(x)
        y[1] = 3.0
        sum(log.(e)) + y[2]
    end
end
@kernel written_before(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        y = x
        y[1] = 3.0
        e = exp.(x)
        sum(log.(e))
    end
end

@testset "the rewrite stays where no write lies between" begin
    for (name, kernel, value) in ((:nothing_written, nothing_written, -1.0),
                                  (:another_array_written, another_array_written, -1.0),
                                  (:a_copy_written, a_copy_written, -3.0), (:written_before, written_before, 1.0))
        @testset "$name" begin
            k = prepare(kernel)
            @test k(copy(Q)) ≈ value rtol = 1e-14
            @test prepare(kernel; simplify = false)(copy(Q)) ≈ value rtol = 1e-14
            # `log.(exp.(x))` is read as `x`: no exponential is left.
            @test _exp_calls(code_expr(k)) == 0
        end
    end
    # With the write between, the exponential is computed.
    @test _exp_calls(code_expr(prepare(second_name_block))) > 0
end

# The write changes x, but a number read from x does not give it a second name.
# The other array r still gives the stable form of log.(e), including in a cell.
const NUMBER_READS = (
    (:total, :(sum(x))), (:largest, :(maximum(x))), (:entry, :(x[2])),
    (:squares, :(sum(abs2, x))), (:products, :(sum(x .* r))),
)
for (name, read) in NUMBER_READS
    body = quote
        x = 2 .* r
        t = $read
        e = exp.(r)
        x[1] = 3.0
        t + x[1] + sum(abs, log.(e))
    end
    @eval begin
        @kernel $(Symbol(:read_, name))(r::Vector{Float64}) = begin
            y = $(deepcopy(body))
        end
        @kernel $(Symbol(:cells_read_, name))(rs::Vector{Vector{Float64}}) = begin
            y = plate(rs) do r
                $(deepcopy(body))
            end
        end
        $(Symbol(:value_, name))(r) = (x = 2 .* r; $read) + 3.0 + sum(abs, r)
    end
end

@testset "a number read before a write into a new array" begin
    for (name, _) in NUMBER_READS
        @testset "$name" begin
            value = getfield(@__MODULE__, Symbol(:value_, name))
            k = prepare(getfield(@__MODULE__, Symbol(:read_, name)))
            cells = prepare(getfield(@__MODULE__, Symbol(:cells_read_, name)))
            rs = [[800.0, -900.0], [1.0, -2.0, 0.5]]
            old = deepcopy(rs)
            @test k.(rs) ≈ value.(rs)
            @test cells(rs) ≈ value.(rs)
            @test rs == old
        end
    end
end

# The pass names the computed argument of a stored logistic. The name holds a
# broadcast that is not computed yet: what counts is the array or number it reads.
@kernel read_computed_argument(r::Vector{Float64}, s::Float64) = begin
    y = begin
        x = 2 .* r
        t = sum(x)
        p = logistic.(2 .* r)
        x[1] = 3.0
        t + x[1] + sum(log.(p))
    end
end
@kernel read_computed_number(r::Vector{Float64}, s::Float64) = begin
    y = begin
        x = 2 .* r
        t = sum(x)
        p = logistic.(2 .* s)
        x[1] = 3.0
        t + x[1] + log.(p)
    end
end
# This argument reads the array that is written.
@kernel read_written_argument(r::Vector{Float64}, s::Float64) = begin
    y = begin
        x = 2 .* r
        t = sum(x)
        p = logistic.(2 .* x)
        x[1] = 3.0
        t + x[1] + sum(log.(p))
    end
end

@testset "a computed argument of a logistic before a write" begin
    stable(x) = LogExpFunctions.loglogistic(x)
    for prepared in PREPARERS
        r, s = [-400.0, 1.0], -400.0
        @test prepared(read_computed_argument)(copy(Q), s) ≈ 2sum(Q) + 3 + sum(stable, 2Q)
        @test prepared(read_computed_number)(copy(r), s) ≈ 2sum(r) + 3 + stable(2s)
        @test prepared(read_written_argument)(copy(Q), s) ≈ 2sum(Q) + 3 + sum(stable, 4Q)
    end
    # What shares memory with an array that `prepare_nonallocating` fills again is not
    # known (`_rw_step_holds`), so after a write there only a form of numbers stays.
    @test prepare(read_computed_argument)([-400.0, 1.0], -400.0) ≈ -795 + sum(stable, [-800.0, 2.0])
end

# Only `x` names the array here, so the write ends just the definitions that read `x`.
# The pass names an operand of the stored value. That name holds a broadcast over `x`
# which is not computed yet, or shares its storage.
const WRITTEN_OPERANDS = (
    (:product, :(2 .* x)), (:view, :(view(x, 1:2))), (:same, :(identity(x))), (:vec, :(vec(x))),
)
const WRITTEN_VALUES = (
    (:logistic, a -> :(logistic.($a)), :(sum(log.(p)))),
    (:complement, a -> :(logistic.($a)), :(sum(log.(1 .- p)))),
    (:minus, a -> :(1 .- logistic.($a)), :(sum(log.(p)))),
    (:exponential, a -> :(exp.($a)), :(sum(log.(p)))),
    (:written_out, a -> :(1 ./ (1 .+ exp.($a))), :(sum(log.(p)))),
    (:bound, a -> :(let u = $a; logistic.(2 .* u); end), :(sum(log.(p)))),
)
for (operand, a) in WRITTEN_OPERANDS, (value, make, last) in WRITTEN_VALUES
    before = Any[:(x = 2 .* q), :(p = $(make(a)))]
    @eval begin
        @kernel $(Symbol(:written_, operand, :_, value))(q::Vector{Float64}) = begin
            y = begin
                $(deepcopy(before)...)
                x[1] = 3.0
                $(deepcopy(last))
            end
        end
        # The statements of the body without the write, run by Julia.
        $(Symbol(:unwritten_, operand, :_, value))(q) = ($(deepcopy(before)...); $(deepcopy(last)))
    end
end
@kernel written_typed(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        local p::Vector{Float64}
        p = logistic.(2 .* x)
        x[1] = 3.0
        sum(log.(p))
    end
end
# The write stands inside the `let` that binds the definition.
@kernel written_minus_in_let(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        p = logistic.(2 .* x)
        let n = 1 .- p
            x[1] = 3.0
            sum(log.(n))
        end
    end
end
@kernel written_alias_in_let(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        p = logistic.(2 .* x)
        let z = p
            x[1] = 3.0
            sum(log.(z))
        end
    end
end
@kernel written_by_update(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        e = exp.(view(x, 1:2))
        x .+= 1.0
        sum(log.(e))
    end
end
# An index of the author's gives a view of `x`, which the pass names.
struct FirstEntry end
Base.getindex(x::Vector{Float64}, ::FirstEntry) = view(x, 1:1)
@kernel written_index_exp(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        e = exp.(x[FirstEntry()])
        x[1] = 3.0
        sum(log.(e))
    end
end
@kernel written_index_logistic(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        p = logistic.(x[FirstEntry()])
        x[1] = 3.0
        sum(log.(p))
    end
end
@kernel written_getindex(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        e = exp.(getindex(x, FirstEntry()))
        x[1] = 3.0
        sum(log.(e))
    end
end
# The entry is a number, so `log(p)` keeps its stable form.
@kernel written_entries(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        s = 0.0
        for i in 1:2
            p = logistic(x[i])
            x[i] = 0.0
            s += log(p)
        end
        s
    end
end
# So are the entries of a range up to the end and of a mask.
@kernel written_to_the_end(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        p = logistic.(x[2:end])
        x[2] = 0.0
        sum(log.(p))
    end
end
@kernel written_masked(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        m = q .< 0
        p = logistic.(x[m])
        x[2] = 0.0
        sum(log.(p))
    end
end
# An author's method of `cumsum` may give its argument back, so the write ends `p`.
@kernel written_cumsum(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        p = logistic.(cumsum(x))
        x[1] = 3.0
        sum(log.(p))
    end
end
# `sum(x)` is a number by the time of the write, so `log.(p)` keeps its stable form.
@kernel written_after_sum(q::Vector{Float64}) = begin
    y = begin
        x = 2 .* q
        p = logistic.(sum(x) .* q)
        x[1] = 3.0
        sum(log.(p))
    end
end

@testset "a write into the array that a named operand reads" begin
    for (operand, _) in WRITTEN_OPERANDS, (value, _, _) in WRITTEN_VALUES
        @testset "$operand $value" begin
            right = getfield(@__MODULE__, Symbol(:unwritten_, operand, :_, value))(Q)
            for prepared in PREPARERS
                k = prepared(getfield(@__MODULE__, Symbol(:written_, operand, :_, value)))
                @test k(copy(Q)) ≈ right rtol = 1e-14
            end
        end
    end
    lp(x) = log(logistic(x))
    for prepared in PREPARERS
        @test prepared(written_typed)(copy(Q)) ≈ sum(lp, 4Q) rtol = 1e-14
        @test prepared(written_minus_in_let)(copy(Q)) ≈ sum(x -> log(1 - logistic(x)), 4Q) rtol = 1e-14
        @test prepared(written_alias_in_let)(copy(Q)) ≈ sum(lp, 4Q) rtol = 1e-14
        @test prepared(written_by_update)(copy(Q)) ≈ sum(2Q) rtol = 1e-14
        @test prepared(written_cumsum)(copy(Q)) ≈ sum(lp, cumsum(2Q)) rtol = 1e-14
        @test prepared(written_index_exp)(copy(Q)) ≈ 1.0 rtol = 1e-14
        @test prepared(written_index_logistic)(copy(Q)) ≈ lp(1.0) rtol = 1e-14
        @test prepared(written_getindex)(copy(Q)) ≈ 1.0 rtol = 1e-14
        r = [-400.0, 1.0]
        @test prepared(written_entries)(copy(r)) ≈ sum(LogExpFunctions.loglogistic, 2r) rtol = 1e-14
        @test prepared(written_to_the_end)([1.0, -0.5]) ≈ lp(-1.0) rtol = 1e-14
        @test prepared(written_masked)([1.0, -0.5]) ≈ lp(-1.0) rtol = 1e-14
        @test prepared(written_after_sum)(copy(Q)) ≈ sum(lp, sum(2Q) .* Q) rtol = 1e-14
    end
    # Of arrays, so only here (see the computed argument above).
    r = [-400.0, 1.0]
    @test prepare(written_to_the_end)([1.0, -400.0]) == -800.0
    @test prepare(written_masked)([1.0, -400.0]) == -800.0
    @test prepare(written_after_sum)(copy(r)) ≈ sum(LogExpFunctions.loglogistic, sum(2r) .* r)
end

# --- the pass itself: each body against the same statements run by Julia -------

struct Holder
    f::Vector{Float64}
end
mutable struct Cell
    f::Vector{Float64}
end
pick(t) = t[1]
same(x) = x
step_of(a, b) = a + b
nothing_of(a) = 0.0
# An operator that gives its operand back, and an array type with methods of its
# own: a sorted vector is its own `sort`, `reverse`, `collect` and `vcat`.
struct Same end
Base.:*(::Same, x::Vector{Float64}) = x
struct Sorted <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::Sorted) = size(x.data)
Base.getindex(x::Sorted, i::Int) = x.data[i]
Base.setindex!(x::Sorted, v, i::Int) = (x.data[i] = v)
Base.sort(x::Sorted) = x
Base.reverse(x::Sorted) = x
Base.collect(x::Sorted) = x.data
Base.vcat(x::Sorted) = x
# An array whose entries are views of its memory.
struct Rows <: AbstractVector{SubArray{Float64,1,Matrix{Float64},Tuple{Int,Base.Slice{Base.OneTo{Int}}},true}}
    data::Matrix{Float64}
end
Base.size(x::Rows) = (size(x.data, 1),)
Base.getindex(x::Rows, i::Int) = view(x.data, i, :)
Base.setindex!(x::Rows, v, i::Int) = (x.data[i, :] .= v)
Base.similar(x::Rows) = Rows(zeros(size(x.data)))
rows_of(q) = Rows([q'; q'])

# Functions as a generated gradient calls them. Each writes one argument alone, gives it
# back and says so of all its methods: `add!` and `hold!` the first, `add_to_second!` the
# second. `fill_and_take!` says nothing, and gives back the argument that it does not write.
# `number_like` says that it gives a number, and `first_given` that it gives back its first argument.
add!(out, x) = (out .+= x; out)
hold!(out, x) = (out[1] = x; out)
add_to_second!(x, out) = (out .+= x; out)
fill_and_take!(out, x) = (out .= 3.0; x)
number_like(like::T, value) where {T<:Number} = convert(T, value)::T
first_given(x, y) = x
for (f, parameters) in ((add!, (:out, Expr(:..., :read))), (hold!, (:out, Expr(:..., :read))),
                        (add_to_second!, (:first, :out, Expr(:..., :read))))
    @eval RK._traceable_form(::Type{$(typeof(f))}, ::Val{:writes}) = ($parameters, :(out[1] = read; out), $(@__MODULE__))
end
RK._traceable_form(::Type{typeof(number_like)}, ::Val{:writes}) = ((:like, :value), 0, @__MODULE__)
RK._traceable_form(::Type{typeof(first_given)}, ::Val{:writes}) = ((:x, :y), :x, @__MODULE__)

# The statements as one block.
_block(statements...) = Base.remove_linenums!(Expr(:block,
    Iterators.flatten(s isa Vector ? s : Any[s] for s in statements)...))

# Build the program as `_stable_body` does.
function _program(body, arg)
    lazy = RK._stable_lazy(RK._stable_view(body, [arg], @__MODULE__))
    Expr(:->, Expr(:tuple, arg), Meta.isexpr(lazy, :block) ? lazy : Expr(:block, lazy))
end
function _rewrite_checked(ast)
    before = copy(ast)
    rewritten = RK._stable_rewrites(ast, ())
    @test ast == before
    rewritten
end
_rewritten(body) = _rewrite_checked(_program(body, :q))
_value(ast) = Base.invokelatest(Core.eval(@__MODULE__, ast), copy(Q))
# Whether a rewrite of a logarithm stands in `ast`.
_joined(ast) = occursin("_rk_log_of", string(ast))

@testset "another value for a name leaves what was computed from it" begin
    # `x` is written in place and `a` only gets another value.
    body = quote
        x = 2 .* q
        a = 1600 * q[1]
        e = exp(identity(a))
        a = 2.0
        x[1] = a
        log(e) + sum(x)
    end
    ast = RK._stable_rewrites(_program(body, :q), ())
    @test _joined(ast)
    @test _value(ast) ≈ 800
end

@testset "removing an unused assignment in an index leaves the input intact" begin
    # Dropping r makes p unread on the next sweep. The original still reads p.
    ast = _program(quote
        y = zeros(2)
        y[(p = logistic(v); 1)] = 3.0
        r = exp(p)
        e = exp(v)
        return sum(y) + log(e)
    end, :v)
    rewritten = _rewrite_checked(ast)
    @test !haskey(RK._rw_count!(Dict{Symbol,Int}(), rewritten.args[2]), :p)
    @test RK.compile(copy(rewritten))(0.7) ≈ 3.7
    @test RK.compile(copy(ast))(0.7) ≈ 3.7
    @test _rewrite_checked(ast) == rewritten

    # A let stores a single binding directly and several bindings in a block.
    for index in (:(let t = v; 1 end), :(let t = v, i = 1; i end))
        body = _block(:(y = zeros(2)), :(y[$index] = 3.0), :(e = exp(v)), :(sum(y) + log(e)))
        result = _rewrite_checked(_program(body, :v))
        @test !haskey(RK._rw_count!(Dict{Symbol,Int}(), result.args[2]), :t)
        @test RK.compile(result)(0.7) ≈ 3.7
    end
end

const PRE = [:(x = 2 .* q), :(e = exp.(x))]
const LISTS = [:(xs = [2 .* q, q .+ 1.0]), :(v = xs[1]), :(e = exp.(v))]
const FIN = :(sum(log.(e)))

# Even for a vector of numbers, an index of the author's can give back a view.
struct FirstView end
Base.getindex(x::Vector{Float64}, ::FirstView) = view(x, 1:1)

# Arithmetic on a wrapper, even one in a vector, can give its storage back.
struct WrappedData
    data::Vector{Float64}
end
Base.broadcasted(::typeof(*), ::Int, q::WrappedData) = q.data
Base.broadcasted(::typeof(*), ::Int, q::Vector{WrappedData}) = only(q).data
struct WrapIndex end
Base.getindex(x::Vector{Float64}, ::WrapIndex) = WrappedData(x)

# A method added after preparation can change a number into a view.
struct LateIndex end
const LATE_READS = Ref(0)
Base.getindex(x::Vector, ::LateIndex) = (LATE_READS[] += 1; x[1])
@kernel late_read(q::Vector{Float64}) = begin
    v = begin
        x = 2 .* q
        t = x[LateIndex()]
        y = t
        e = exp.(y)
        x[1] = 3.0
        sum(log.(e))
    end
end

@testset "a read that gives an array another name" begin
    for body in (
        _block(:(x = 2 .* q), :(t = sum(x)), :(y = x), :(e = exp.(y)), :(x[1] = t), FIN),
        # t is a number, but the second broadcast gives x back under y.
        _block(:(x = 2 .* q), :(t = sum(x)), :(y = 2 .* x[WrapIndex()]), :(e = exp.(y)),
               :(x[1] = 3.0), :(t + sum(log.(e)))),
        _block(:(x = 2 .* q), :(t = sum(x)), :(y = 2 .* x[WrapIndex()]), :(e = let z = y; exp.(z) end),
               :(x[1] = 3.0), :(t + sum(log.(e)))),
        _block(:(x = 2 .* q), :(y = x[FirstView()]), :(e = exp.(y)), :(x[1] = 3.0), FIN),
        _block(:(x = 2 .* q), :(t = x[FirstView()]), :(y = t), :(t = 0.0), :(e = exp.(y)), :(x[1] = 3.0), FIN),
        _block(:(x = 2 .* q), :(t = sum(x)), :(e = exp.(x)), :(x[1] = t), FIN),
        _block(:(u = q), :(x = 2 .* q), :(t = sum(x)), :(e = exp.(u)), :(x[1] = t), :(q[1] = 3.0), FIN),
        _block(:(x = 2 .* q), :(if false; t = sum(x); end), :(e = exp.(q)), :(x[1] = 3.0), :(false ? t : sum(log.(e)))),
        _block(:(x = 2 .* q), :(y = q), :(a = 0.0), :(for i in 1:2
            e = exp.(y)
            x[1] = 2.0 + i
            a += sum(log.(e))
            y = x[FirstView()]
        end), :a),
        _block(:(xs = 2 .* [q, q]), :(y = xs[1]), :(e = exp.(y)), :(xs[1][1] = 3.0), FIN),
    )
        lazy = RK._stable_lazy(RK._stable_view(deepcopy(body), [:q], @__MODULE__))
        ast = Expr(:->, Expr(:tuple, Expr(:(::), :q, Vector{Float64})), lazy)
        @test _value(RK._stable_rewrites(ast, ())) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
    end

    for rebind in (false, true)
        body = _block(:(x = 2 .* q), :(t = sum(x)), :(e = exp.(r)), rebind ? :(q = r) : nothing,
                      :(x[1] = 3.0), :(t + sum(log.(e))))
        lazy = RK._stable_lazy(RK._stable_view(deepcopy(body), [:q, :r], @__MODULE__))
        ast = Expr(:->, Expr(:tuple, :q, :r), lazy)
        f = Core.eval(@__MODULE__, RK._stable_rewrites(ast, ()))
        for wrap in (WrappedData, r -> [WrappedData(r)])
            r = copy(Q)
            @test Base.invokelatest(f, wrap(r), r) ≈ 2 * sum(Q)
            @test r == [3.0, -1.0]
        end
    end

    function check_read(k)
        LATE_READS[] = 0
        @test Base.invokelatest(k, copy(Q)) ≈ 1.0
        @test LATE_READS[] == 1
    end
    warm = prepare(late_read)
    check_read(warm)
    @eval Base.getindex(x::Vector{Float64}, ::LateIndex) = (LATE_READS[] += 1; view(x, 1:1))
    check_read(warm)
    check_read(Base.invokelatest(prepare, late_read))
end

# A statement between `e = exp.(x)` and `sum(log.(e))` writes the array the
# exponential read. Julia gives the sum over the array as it was.
const WRITTEN_BETWEEN = [
    # Another name for the array.
    "y = x" => _block(PRE, :(y = x), :(y[1] = 3.0), FIN),
    "y = same(x)" => _block(PRE, :(y = same(x)), :(y[1] = 3.0), FIN),
    "y = begin x end" => _block(PRE, :(y = begin x end), :(y[1] = 3.0), FIN),
    "y = max(x, x)" => _block(PRE, :(y = max(x, x)), :(y[1] = 3.0), FIN),
    "y = x; y .= 0.5" => _block(PRE, :(y = x), :(y .= 0.5), FIN),
    # An entry of a list, a tuple, a field.
    "w = xs[1]" => _block(LISTS, :(w = xs[1]), :(w[1] = 3.0), FIN),
    "y = view(xs[1], 1:1)" => _block(LISTS, :(y = view(xs[1], 1:1)), :(y[1] = 3.0), FIN),
    "view(xs[1], 1:1) .= 3" => _block(LISTS, :(view(xs[1], 1:1) .= 3.0), FIN),
    "y = first(xs)" => _block(LISTS, :(y = first(xs)), :(y[1] = 3.0), FIN),
    "a list of lists" => _block(:(xss = [[2 .* q, q .+ 1.0]]), :(u = xss[1]), :(v = u[1]),
        :(e = exp.(v)), :(w = xss[1][1]), :(w[1] = 3.0), FIN),
    "push!(xs, x); xs[1][1] = 3" => _block(PRE, :(xs = Vector{Float64}[]), :(push!(xs, x)),
        :(xs[1][1] = 3.0), FIN),
    "xs[1] = x; xs[1][1] = 3" => _block(PRE, :(xs = [q .+ 0.0, q .+ 0.0]), :(xs[1] = x),
        :(xs[1][1] = 3.0), FIN),
    "ys = copy(xs); ys[1][1] = 3" => _block(LISTS, :(ys = copy(xs)), :(ys[1][1] = 3.0), FIN),
    "ys = xs[1:1]; ys[1][1] = 3" => _block(LISTS, :(ys = xs[1:1]), :(ys[1][1] = 3.0), FIN),
    "ys = identity.([x]); ys[1][1] = 3" => _block(PRE, :(ys = identity.([x])), :(ys[1][1] = 3.0), FIN),
    "t = copy([x, q]); e = exp.(t[1]); x[1] = 3" => _block(:(x = 2 .* q), :(t = copy([x, q])),
        :(e = exp.(t[1])), :(x[1] = 3.0), FIN),
    "s = Holder(x); s.f[1] = 3" => _block(PRE, :(s = Holder(x)), :(s.f[1] = 3.0), FIN),
    "s = Cell(q); s.f = x; s.f[1] = 3" => _block(PRE, :(s = Cell(q)), :(s.f = x), :(s.f[1] = 3.0), FIN),
    "t = (; a = x); t.a[1] = 3" => _block(PRE, :(t = (; a = x)), :(t.a[1] = 3.0), FIN),
    "t = (; a = x); t.a .= 0" => _block(PRE, :(t = (; a = x)), :(t.a .= 0.0), FIN),
    "t = (; a = x); y = t.a" => _block(PRE, :(t = (; a = x)), :(y = t.a), :(y[1] = 3.0), FIN),
    "t = (x, q); y = first(t)" => _block(PRE, :(t = (x, q)), :(y = first(t)), :(y[1] = 3.0), FIN),
    "t = (x, q); pick(t)[1] = 3" => _block(PRE, :(t = (x, q)), :(pick(t)[1] = 3.0), FIN),
    "t = (x, q); (a, b) = t" => _block(PRE, :(t = (x, q)), :((a, b) = t), :(a[1] = 3.0), FIN),
    "for a in (x, q)" => _block(PRE, :(for a in (x, q); a[1] = 3.0; end), FIN),
    # A function that writes another argument than its first.
    "y = x; map!(abs, y, y)" => _block(PRE, :(y = x), :(map!(abs, y, y)), FIN),
    "map!(abs, x, x)" => _block(PRE, :(map!(abs, x, x)), FIN),
    "map!(x, x) do a" => _block(PRE, :(map!(x, x) do a; abs(a); end), FIN),
    "broadcast!(abs, x, x)" => _block(PRE, :(broadcast!(abs, x, x)), FIN),
    "lmul!(2.0, x)" => _block(PRE, :(lmul!(2.0, x)), FIN),
    "axpy!(1.0, q, x)" => _block(PRE, :(axpy!(1.0, q, x)), FIN),
    "ldiv!(D, x)" => _block(PRE, :(ldiv!(Diagonal([2.0, 4.0]), x)), FIN),
    "fill!.((x,), 0.0)" => _block(PRE, :(fill!.((x,), 0.0)), FIN),
    "foreach(a -> fill!(a, 0.25), (x,))" => _block(PRE, :(foreach(a -> fill!(a, 0.25), (x,))), FIN),
    # A place written in another form.
    "x[1]::Float64 = 3" => _block(PRE, :(x[1]::Float64 = 3.0), FIN),
    "(x[1], n) = (3.0, 2)" => _block(PRE, :((x[1], n) = (3.0, 2)), FIN),
    # A function of the body, which runs where it is called.
    "foreach(i -> (x[i] = 3), 1:2)" => _block(PRE, :(foreach(i -> (x[i] = 3.0), 1:2)), FIN),
    "foreach(1:2) do i" => _block(PRE, :(foreach(1:2) do i; x[i] = 3.0; end), FIN),
    "[x[i] = 3 for i in 1:2]" => _block(PRE, :([x[i] = 3.0 for i in 1:2]), FIN),
    "[a[1] = 3 for a in (x,) if true]" => _block(PRE, :([a[1] = 3.0 for a in (x,) if true]), FIN),
    "reset = () -> (x[1] = 3), called later" => _block(:(x = 2 .* q),
        :(reset = () -> (x[1] = 3.0; nothing)), :(e = exp.(x)), :(reset()), FIN),
    "h = a -> (a[1] = 3); h(x)" => _block(:(h = a -> (a[1] = 3.0; nothing)), PRE, :(h(x)), FIN),
    "function set!(a) … end; set!(x)" => _block(:(function set!(a); a[1] = 3.0; nothing; end), PRE,
        :(set!(x)), FIN),
    "w = x inside a function" => _block(PRE, :(foreach(1:1) do i; w = x; w[i] = 3.0; end), FIN),
    "row = i -> view(x, i:i); r = row(1)" => _block(PRE, :(row = i -> view(x, i:i)), :(r = row(1)),
        :(r[1] = 3.0), FIN),
    # A `let`.
    "let e = exp.(x); d = e; d[1] = 5" => _block(:(x = 2 .* q),
        :(let e = exp.(x); d = e; d[1] = 5.0; sum(log.(e)) end)),
    "let e = exp.(x); e[1] = 5" => _block(:(x = 2 .* q), :(let e = exp.(x); e[1] = 5.0; sum(log.(e)) end)),
    "let x = 2 .* q, e = exp.(x); x[1] = 3" => _block(
        :(let x = 2 .* q, e = exp.(x); x[1] = 3.0; sum(log.(e)) end)),
    "let e = exp.(x); e = 2 .* e" => _block(:(x = 2 .* q), :(let e = exp.(x); e = 2 .* e; sum(log.(e)) end)),
    "let e = exp.(x), z = (y[1] = 3)" => _block(:(x = 2 .* q), :(y = x),
        :(let e = exp.(x), z = (y[1] = 3.0); sum(log.(e)) + z end)),
    # An array made under the same name in a scope of its own is another array.
    "let x = zeros(2); x[1] = 1; end; x[1] = 3, e of y" => _block(:(x = 2 .* q), :(y = x), :(e = exp.(y)),
        :(let x = zeros(2); x[1] = 1.0; end), :(x[1] = 3.0), FIN),
    "(x -> …)(zeros(2)); x[1] = 3, e of y" => _block(:(x = 2 .* q), :(y = x), :(e = exp.(y)),
        :((function (z); x = zeros(2); x[1] = z; nothing; end)(1.0)), :(x[1] = 3.0), FIN),
    "t = (x = zeros(2),); x[1] = 3, e of y" => _block(:(x = 2 .* q), :(y = x), :(e = exp.(y)),
        :(t = (x = zeros(2),)), :(x[1] = 3.0), FIN),
    # What holds the array.
    "ys = fill(x, 2); e of ys[1]" => _block(:(x = 2 .* q), :(ys = fill(x, 2)), :(v = ys[1]), :(e = exp.(v)),
        :(x[1] = 3.0), FIN),
    # A dotted call over what has no dimension gives the entry itself.
    "y = identity.(Ref(x))" => _block(PRE, :(y = identity.(Ref(x))), :(y[1] = 3.0), FIN),
    "r = Ref(x); y = identity.(r)" => _block(PRE, :(r = Ref(x)), :(y = identity.(r)), :(y[1] = 3.0), FIN),
    "y = materialize(broadcasted(identity, Ref(x)))" => _block(PRE,
        :(y = Base.materialize(Base.broadcasted(identity, Ref(x)))), :(y[1] = 3.0), FIN),
    "y = getindex.(Ref(xs), 1)" => _block(LISTS, :(y = getindex.(Ref(xs), 1)), :(y[1] = 3.0), FIN),
    "y = ifelse.(true, Ref(x), Ref(q))" => _block(PRE, :(y = ifelse.(true, Ref(x), Ref(q))), :(y[1] = 3.0), FIN),
    "y = (+).(Ref(x))" => _block(PRE, :(y = (+).(Ref(x))), :(y[1] = 3.0), FIN),
    "y = +x" => _block(PRE, :(y = +x), :(y[1] = 3.0), FIN),
    "y = o .* Ref(x), an operator that gives its operand back" => _block(PRE, :(o = Same()),
        :(y = Ref(o) .* Ref(x)), :(y[1] = 3.0), FIN),
    "y = o * x; x[1] = 3, e of y" => _block(:(x = 2 .* q), :(o = Same()), :(y = o * x), :(e = exp.(y)),
        :(x[1] = 3.0), FIN),
    "y = map(i -> x, 1)" => _block(PRE, :(y = map(i -> x, 1)), :(y[1] = 3.0), FIN),
    "y = broadcast(identity, Ref(x))" => _block(PRE, :(y = broadcast(identity, Ref(x))), :(y[1] = 3.0), FIN),
    # Methods that an author gave to a type of their own.
    "y = sort(x) of a sorted vector" => _block(:(x = Sorted(2 .* q)), :(y = sort(x)), :(e = exp.(x)),
        :(y[1] = 3.0), FIN),
    "y = reverse(x), x written" => _block(:(x = copy(Sorted(2 .* q))), :(y = reverse(x)), :(e = exp.(y)),
        :(x[1] = 3.0), FIN),
    "y = collect(x)" => _block(:(x = Sorted(2 .* q)), :(y = collect(x)), :(e = exp.(x)), :(y[1] = 3.0), FIN),
    "y = vcat(x)" => _block(:(x = Sorted(2 .* q)), :(y = vcat(x)), :(e = exp.(x)), :(y[1] = 3.0), FIN),
    "y = [x;]" => _block(:(x = Sorted(2 .* q)), :(y = [x;]), :(e = exp.(x)), :(y[1] = 3.0), FIN),
    # Entries that are views.
    "v = x[1] of rows; x[1] = q" => _block(:(r = rows_of(2 .* q)), :(x = similar(r)), :(x[1] = 2 .* q),
        :(v = x[1]), :(e = exp.(v)), :(x[1] = q), FIN),
    "v = first(x) of rows; x[1] = q" => _block(:(r = rows_of(2 .* q)), :(x = similar(r)), :(x[1] = 2 .* q),
        :(v = first(x)), :(e = exp.(v)), :(x[1] = q), FIN),
    "for v in x of rows" => _block(:(r = rows_of(2 .* q)), :(x = similar(r)), :(x[1] = 2 .* q), :(t = 0.0),
        :(for v in x; e = exp.(v); x[1] = q; t += sum(log.(e)); end), :(t)),
    "ys = identity.(x) of rows" => _block(:(r = rows_of(2 .* q)), :(x = similar(r)), :(x[1] = 2 .* q),
        :(ys = identity.(x)), :(v = ys[1]), :(e = exp.(v)), :(x[1] = q), FIN),
    # The package's own gather gives a view.
    "y = _lane_gathered(x, 1:2); x[1] = 3" => _block(:(x = zeros(2)), :(x .= 2 .* q),
        :(y = $(GlobalRef(RK, :_lane_gathered))(x, 1:2)), :(e = exp.(y)), :(x[1] = 3.0), FIN),
    "y = first.(Ref((x,)))" => _block(PRE, :(y = first.(Ref((x,)))), :(y[1] = 3.0), FIN),
    # What a `try` was to do may not have been done.
    "y = zeros(2) that a try never reached; catch y[1] = 3" => _block(PRE, :(y = x),
        :(try; error("caught"); y = zeros(2); catch; y[1] = 3.0; end), FIN),
    "y = zeros(2) that a try never reached; y[1] = 3 after it" => _block(PRE, :(y = x),
        :(try; error("caught"); y = zeros(2); catch; end), :(y[1] = 3.0), FIN),
    "finally y[1] = 3" => _block(PRE, :(y = x),
        :(try; try; error("caught"); y = zeros(2); finally; y[1] = 3.0; end; catch; end), FIN),
    # Nor what stands behind a comparison that is already false.
    "0 > 1 > (y = zeros(2))[1]" => _block(PRE, :(y = x), :(0 > 1 > (y = zeros(2))[1]), :(y[1] = 3.0), FIN),
    "0 > 1 && 1 > (y = zeros(2))[1]" => _block(PRE, :(y = x), :(0 > 1 && 1 > (y = zeros(2))[1]), :(y[1] = 3.0),
        FIN),
    # A function of the package that writes its first argument.
    "y = x; ReactiveKernels._scheduled_store!(y, [3.0], 1:1)" => _block(PRE, :(y = x),
        :(ReactiveKernels._scheduled_store!(y, [3.0], 1:1)), FIN),
    # An update of a number, by any operator.
    "x ^= 2" => _block(:(x = q[1]), :(e = exp(x)), :(x ^= 2), :(log(e))),
    "x = exp(q[1]); x ÷= 1.0" => _block(:(x = exp(q[1])), :(x ÷= 1.0), :(log(x))),
    "foreach(i -> (x ^= 2), 1:1)" => _block(:(x = q[1]), :(e = exp(x)), :(foreach(i -> (x ^= 2), 1:1)), :(log(e))),
    # A jump over the statement that makes the array.
    "@goto over y = zeros(2)" => _block(PRE, :(y = x), :(if q[1] > 0; @goto on; end), :(y = zeros(2)),
        :(@label on), :(y[1] = 3.0), FIN),
    "try; error; catch; finally y[1] = 3" => _block(PRE, :(y = x),
        :(try; error("caught"); y = zeros(2); catch; nothing; finally; y[1] = 3.0; end), FIN),
    # A function that writes, named with its module or by a symbol.
    "f = Base.fill!; f(x, 3.0)" => _block(PRE, :(f = Base.fill!), :(f(x, 3.0)), FIN),
    "Base.fill!.((x,), 3.0)" => _block(PRE, :(Base.fill!.((x,), 3.0)), FIN),
    "foreach(Base.reverse!, [x])" => _block(PRE, :(foreach(Base.reverse!, [x])), :(sum(log.(e) .* [1.0, 2.0]))),
    "map(Base.reverse!, [x])" => _block(PRE, :(map(Base.reverse!, [x])), :(sum(log.(e) .* [1.0, 2.0]))),
    "getfield(Base, :fill!)(x, 3.0)" => _block(PRE, :(getfield(Base, :fill!)(x, 3.0)), FIN),
    "the function fill! itself, as a value" => _block(PRE, :(f = $(fill!)), :(f(x, 3.0)), FIN),
    # The copy of a dotted call that is not computed yet gives what the call gives.
    "y = copy(broadcasted(identity, Ref(x)))" => _block(PRE,
        :(y = copy(Base.broadcasted(identity, Ref(x)))), :(y[1] = 3.0), FIN),
    "b = broadcasted(identity, Ref(x)); y = copy(b)" => _block(PRE,
        :(b = Base.broadcasted(identity, Ref(x))), :(y = copy(b)), :(y[1] = 3.0), FIN),
    "b = c = broadcasted(identity, Ref(x)); y = q[1] > 9 ? zeros(2) : copy(b)" => _block(PRE,
        :(c = Base.broadcasted(identity, Ref(x))), :(b = c), :(y = q[1] > 9 ? zeros(2) : copy(b)), :(y[1] = 3.0), FIN),
    "d = deepcopy(broadcasted(identity, Ref(2 .* q))); x = copy(d); y = copy(d)" => _block(
        :(d = deepcopy(Base.broadcasted(identity, Ref(2 .* q)))), :(x = copy(d)), :(e = exp.(x)), :(y = copy(d)),
        :(y[1] = 3.0), FIN),
    "a later pass of a loop copies a broadcasted" => _block(PRE, :(b = zeros(2)),
        :(for i in 1:2; y = copy(b); y[1] = 3.0; b = Base.broadcasted(identity, Ref(x)); end), FIN),
    # The default of a parameter is computed by the call.
    "f(t = (y[1] = 3.0)) = t" => _block(:(x = 2 .* q), :(y = x), :(f(t = (y[1] = 3.0)) = t), :(e = exp.(x)),
        :(f()), FIN),
    "function f(; t = (y[1] = 3.0))" => _block(:(x = 2 .* q), :(y = x),
        :(function f(; t = (y[1] = 3.0)); t; end), :(e = exp.(x)), :(f()), FIN),
    "f = function (t = (y[1] = 3.0))" => _block(:(x = 2 .* q), :(y = x),
        :(f = function (t = (y[1] = 3.0)); t; end), :(e = exp.(x)), :(f()), FIN),
    "f(t = (x = 3.0)) = t, a number" => _block(:(x = q[1]), :(f(t = (x = 3.0)) = t), :(e = exp(x)), :(f()),
        :(log(e))),
    "f() = ((x, z) = (3.0, 1.0)), a number" => _block(:(x = q[1]), :(f() = ((x, z) = (3.0, 1.0); nothing)),
        :(e = exp(x)), :(f()), :(log(e) + x)),
    # Functions that write two arrays.
    "rotate!(z, x, 0.0, 1.0)" => _block(PRE, :(z = q .+ 1), :(rotate!(z, x, 0.0, 1.0)), FIN),
    "reflect!(z, x, 0.0, 1.0)" => _block(PRE, :(z = q .+ 1), :(reflect!(z, x, 0.0, 1.0)), FIN),
    # A write by a function that the statement passes on, read in the same statement.
    "step_of(sum(foreach(…)), sum(log.(e)))" => _block(PRE,
        :(step_of((foreach(reverse!, [x]); 0.0), sum(log.(e) .* [1.0, 2.0])))),
    "step_of(nothing_of(fill!.((x,), 3.0)), sum(log.(e)))" => _block(PRE,
        :(step_of(nothing_of(fill!.((x,), 3.0)), sum(log.(e))))),
    "step_of(nothing_of(foreach(reverse!, [x])), …)" => _block(PRE,
        :(step_of(nothing_of(foreach(reverse!, [x])), sum(log.(e) .* [1.0, 2.0])))),
    # A number that a function of the body assigns.
    "s = 3 inside a function called later" => _block(:(s = 2 * q[1]),
        :(set = () -> (s = 3.0; nothing)), :(e = exp(s)), :(set()), :(log(e))),
    # An assignment inside an assignment gives both names the same array.
    "x = y = 2 .* q; y[1] = 3" => _block(:(x = y = 2 .* q), :(e = exp.(x)), :(y[1] = 3.0), FIN),
    "x = (y = 2 .* q); x[1] = 3, e of y" => _block(:(x = (y = 2 .* q)), :(e = exp.(y)), :(x[1] = 3.0), FIN),
    "x = begin y = 2 .* q end; y[1] = 3" => _block(:(x = begin y = 2 .* q end), :(e = exp.(x)),
        :(y[1] = 3.0), FIN),
    "x = y = z = 2 .* q; z[1] = 3" => _block(:(x = y = z = 2 .* q), :(e = exp.(x)), :(z[1] = 3.0), FIN),
    "a = b = zeros(2); b .+= 1" => _block(:(a = b = zeros(2)), :(a .+= q), :(e = exp.(a)), :(b .+= 1.0), FIN),
    # A parameter of a function of the body under another name.
    "f(a) = (b = a; b[1] = 3); f(x)" => _block(PRE, :(f(a) = (b = a; b[1] = 3.0; nothing)), :(f(x)), FIN),
    "f(a) = (b = view(a, 1:1); b .= 3); f(x)" => _block(PRE,
        :(f(a) = (b = view(a, 1:1); b .= 3.0; nothing)), :(f(x)), FIN),
    "f(as) = for r in as; r[1] = 3; end" => _block(PRE, :(f(as) = for r in as; r[1] = 3.0; end),
        :(f((x, q .+ 1))), FIN),
    "foreach([x]) do a; b = a; b[1] = 3; end" => _block(PRE, :(foreach([x]) do a; b = a; b[1] = 3.0; end), FIN),
    "f = a -> (b = a; b[1] = 3); f(x)" => _block(PRE, :(f = a -> (b = a; b[1] = 3.0; nothing)), :(f(x)), FIN),
    "function f(a); b = vec(a); b[1] = 3; end" => _block(PRE,
        :(function f(a); b = vec(a); b[1] = 3.0; nothing; end), :(f(x)), FIN),
    # A parameter that a function of the body stores outside itself.
    "f(a) = push!(ys, a); f(x); ys[1][1] = 3" => _block(PRE, :(ys = Vector{Float64}[]),
        :(f(a) = (push!(ys, a); nothing)), :(f(x)), :(ys[1][1] = 3.0), FIN),
    "f(a) = (ys[1] = a); f(x); ys[1][1] = 3" => _block(PRE, :(ys = [q .+ 1]),
        :(f(a) = (ys[1] = a; nothing)), :(f(x)), :(ys[1][1] = 3.0), FIN),
    "f(a) = (z = a); f(x); z[1] = 3" => _block(PRE, :(z = q .+ 1), :(f(a) = (z = a; nothing)), :(f(x)),
        :(z[1] = 3.0), FIN),
    "foreach(a -> push!(ys, a), [x]); ys[1][1] = 3" => _block(PRE, :(ys = Vector{Float64}[]),
        :(foreach(a -> push!(ys, a), [x])), :(ys[1][1] = 3.0), FIN),
    "foreach(a -> (c.f = a), (x,)); c.f[1] = 3" => _block(PRE, :(c = Cell(q .+ 1)),
        :(foreach(a -> (c.f = a), (x,))), :(c.f[1] = 3.0), FIN),
    "f(a) = a; y = f(x); y[1] = 3" => _block(PRE, :(f(a) = a), :(y = f(x)), :(y[1] = 3.0), FIN),
    # A pattern on the left assigns its names.
    "(x, z) = (z, x)" => _block(PRE, :(z = q .+ 1), :((x, z) = (z, x)), FIN),
    "(x, z) = (z, x) in a function of the body" => _block(PRE, :(z = q .+ 1),
        :(f() = ((x, z) = (z, x); nothing)), :(f()), FIN),
    "(x, w) = (3 .* q, 1.0)" => _block(PRE, :((x, w) = (3 .* q, 1.0)), FIN),
    "(; x) = (; x = 3 .* q)" => _block(PRE, :((; x) = (; x = 3 .* q)), FIN),
    "x::Vector{Float64} = …, assigned again" => _block(:(x::Vector{Float64} = 2 .* q), :(e = exp.(x)),
        :(x = 3 .* q), FIN),
    "(s, t) = (t, s + t) of numbers" => _block(:(s = q[1]), :(t = q[2]), :(e = exp(s)),
        :((s, t) = (t, s + t)), :(log(e) * 1.0)),
    "(s, t) = (t, s) in a loop" => _block(:(s = q[1]), :(t = 1.0), :(r = 0.0),
        :(for i in 1:2; e = exp(s); (s, t) = (t, s); r += log(e); end), :(r)),
    # A function of the body in the short form runs where it is called, as the others do.
    "g(t) = log(e) + t; s = 2.0; g(1.0)" => _block(:(s = q[1]), :(e = exp(s)), :(g(t) = log(e) + t),
        :(s = 2.0), :(g(1.0))),
    "g(s) = log(e) + s, a parameter with the operand's name" => _block(:(s = q[1]), :(e = exp(s)),
        :(g(s) = log(e) + s), :(g(1.0))),
    "g(t) = sum(log.(e)) + t; x[1] = 3; g(1.0)" => _block(PRE, :(g(t) = sum(log.(e)) + t), :(x[1] = 3.0),
        :(g(1.0))),
    "g(t) = sum(log.(e)) + t; y = x; y[1] = 3; g(1.0)" => _block(PRE, :(y = x),
        :(g(t) = sum(log.(e)) + t), :(y[1] = 3.0), :(g(1.0))),
    "g(x) = sum(log.(e)) + sum(x)" => _block(PRE, :(g(x) = sum(log.(e)) + sum(x)), :(g([1.0, 1.0]))),
    "a generator summed later; x[1] = 3" => _block(PRE, :(g = (log(e[i]) for i in 1:2)), :(x[1] = 3.0),
        :(sum(g))),
    # A lazy broadcast that the author holds reads its operand where it is materialized.
    "g = Base.broadcasted(log, e); x[1] = 3" => _block(PRE, :(g = Base.broadcasted(log, e)), :(x[1] = 3.0),
        :(sum(Base.materialize(g)))),
    "t = (Base.broadcasted(log, e), 1); x[1] = 3" => _block(PRE, :(t = (Base.broadcasted(log, e), 1)),
        :(x[1] = 3.0), :(sum(Base.materialize(t[1])))),
    # A name of the body that also names a function here.
    "similar = same; y = similar(x); y[1] = 3" => _block(PRE, :(similar = same), :(y = similar(x)),
        :(y[1] = 3.0), FIN),
    "copy = same; y = copy.([x]); y[1][1] = 3" => _block(PRE, :(copy = same), :(y = copy.([x])),
        :(y[1][1] = 3.0), FIN),
    # A function that writes, called through a value.
    "g = sort!; g(x)" => _block(PRE, :(g = sort!), :(g(x)), :(sum(log.(e) .* [1.0, 2.0]))),
    "(sort! ∘ vec)(x)" => _block(PRE, :((sort! ∘ vec)(x)), :(sum(log.(e) .* [1.0, 2.0]))),
    "Base.Fix2(fill!, 3.0)(x)" => _block(PRE, :(Base.Fix2(fill!, 3.0)(x)), FIN),
    "foreach(reverse!, [x])" => _block(PRE, :(foreach(reverse!, [x])), :(sum(log.(e) .* [1.0, 2.0]))),
    # A function that writes one argument and gives it back.
    "add!(x, 1)" => _block(PRE, :(add!(x, 1.0)), FIN),
    "add!(add!(x, 1), 1)" => _block(PRE, :(add!(add!(x, 1.0), 1.0)), FIN),
    "add!(same(x), 1)" => _block(PRE, :(add!(same(x), 1.0)), FIN),
    "add!(begin x end, 1)" => _block(PRE, :(add!(begin x end, 1.0)), FIN),
    "y = x; add!(y, 1)" => _block(PRE, :(y = x), :(add!(y, 1.0)), FIN),
    "y = add!(x, 0); y[1] = 3" => _block(PRE, :(y = add!(x, 0.0)), :(y[1] = 3.0), FIN),
    "y = add!(add!(x, 0), 0); y[1] = 3" => _block(PRE, :(y = add!(add!(x, 0.0), 0.0)), :(y[1] = 3.0), FIN),
    "add!(zeros(2), add!(x, 1))" => _block(PRE, :(add!(zeros(2), add!(x, 1.0))), FIN),
    "add!(zeros(2), (x[1] = 3; 1))" => _block(PRE, :(add!(zeros(2), (x[1] = 3.0; 1.0))), FIN),
    "add!(zeros(2), 1), and log.(e) after a write in the same call" => _block(PRE,
        :(sum(add!(add!(zero.(q), (y = x; y[1] = 3.0; 0.0)), log.(e))))),
    "add_to_second!(zero.(q), x)" => _block(PRE, :(add_to_second!(1.0 .+ zero.(q), x)), FIN),
    "y = add_to_second!(zeros(2), x); y[1] = 3" => _block(PRE, :(y = add_to_second!(zeros(2), x)), :(y[1] = 3.0), FIN),
    "y = fill_and_take!(zeros(2), x); y[1] = 3" => _block(PRE, :(y = fill_and_take!(zeros(2), x)), :(y[1] = 3.0), FIN),
    "add! = fill_and_take!; y = add!(zeros(2), x)" => _block(PRE, :(add! = fill_and_take!),
        :(y = add!(zeros(2), x)), :(y[1] = 3.0), FIN),
    "y = add!((zero = same; zero.([x])), 0); y[1][1] = 3" => _block(PRE, :(zero = same), :(y = zero.([x])),
        :(y[1][1] = 3.0), FIN),
    # A write into a new array with a second name ends the definitions made since.
    "c = zeros(2, 2); y = view(c, :, 1); e = exp.(y); c[1, 1] = 3" => _block(:(c = zeros(2, 2)),
        :(y = view(c, :, 1)), :(e = exp.(y)), :(c[1, 1] = 3.0), FIN),
    "xs[1] = c; c[1] = 3, where e = exp.(xs[1]) is made before c" => _block(:(xs = [2 .* q, q .+ 1.0]),
        :(e = exp.(xs[1])), :(c = zeros(2)), :(xs[1] = c), :(c[1] = 3.0), FIN),
    "the same through a second name of the list" => _block(:(xs = [2 .* q, q .+ 1.0]), :(ys = xs),
        :(e = exp.(xs[1])), :(c = zeros(2)), :(ys[1] = c), :(c[1] = 3.0), FIN),
    "the array of the last pass, held by a second name" => _block(:(y = 2 .* q), :(t = 0.0),
        :(for i in 1:2; e = exp.(y); c = zeros(2); z = y; y = c; z[1] = 3.0; t += sum(log.(e)); end), :(t)),
    "the same, written by its own name in the next pass" => _block(:(c = 2 .* q), :(t = 0.0),
        :(for i in 1:2; y = c; e = exp.(y); c[1] = 3.0; c = zeros(2); t += sum(log.(e)); end), :(t)),
    "the parameter gets a view of c" => _block(:(c = zeros(2)), :(q = view(c, 1:2)), :(e = exp.(q)), :(t = 0.0),
        :(for i in 1:2; t += sum(log.(e)); c[1] += 1.0; end), :(t)),
    "one branch makes c new" => _block(PRE, :(c = zeros(2)), :(if q[1] > 0; c = x; end), :(c[1] = 3.0), FIN),
    # The name is read before what stands beside it, which gives it a new array: the write is into `x`.
    "y[(y = zeros(2); z = y; 1)] = 3" => _block(PRE, :(y = x), :(y[(y = zeros(2); z = y; 1)] = 3.0), FIN),
    "y[(y = zeros(2); 1)] += 3" => _block(PRE, :(y = x), :(y[(y = zeros(2); 1)] += 3.0), FIN),
    "y[(y = zeros(2); 1):2] .= 3" => _block(PRE, :(y = x), :(y[(y = zeros(2); 1):2] .= 3.0), FIN),
    "fill!(y, (y = zeros(2); 3))" => _block(PRE, :(y = x), :(fill!(y, (y = zeros(2); 3.0))), FIN),
    "fill!(y, (y = zeros(2); z = y; 3))" => _block(PRE, :(y = x), :(fill!(y, (y = zeros(2); z = y; 3.0))), FIN),
    "fill!(y, (y = 2 .* q; sum(y) + 3))" => _block(PRE, :(y = x), :(fill!(y, (y = 2 .* q; sum(y) + 3.0))), FIN),
    "y .= (y = zeros(2); z = y; 3)" => _block(PRE, :(y = x), :(y .= (y = zeros(2); z = y; 3.0)), FIN),
    "y .+= (y = zeros(2); z = y; 3)" => _block(PRE, :(y = x), :(y .+= (y = zeros(2); z = y; 3.0)), FIN),
    "y[1:2] .= (y = zeros(2); z = y; 3)" => _block(PRE, :(y = x), :(y[1:2] .= (y = zeros(2); z = y; 3.0)), FIN),
    "map!(identity, y, (y = zeros(2); z = y; ones(2)))" => _block(PRE, :(y = x),
        :(map!(identity, y, (y = zeros(2); z = y; ones(2)))), FIN),
    "setindex!(y, (y = zeros(2); z = y; 3), 1)" => _block(PRE, :(y = x),
        :(setindex!(y, (y = zeros(2); z = y; 3.0), 1)), FIN),
    "map!(abs, y, (y = zeros(2); y))" => _block(PRE, :(y = x), :(map!(abs, y, (y = zeros(2); y))), FIN),
    "add!(y, (y = zeros(2); 1))" => _block(PRE, :(y = x), :(add!(y, (y = zeros(2); 1.0))), FIN),
    "add!(add!(y, 1), (y = zeros(2); z = y; 1))" => _block(PRE, :(y = x),
        :(add!(add!(y, 1.0), (y = zeros(2); z = y; 1.0))), FIN),
    "y = add!.(Ref(x), 0); y[1] = 3" => _block(PRE, :(y = add!.(Ref(x), 0.0)), :(y[1] = 3.0), FIN),
    "y = first_given.(Ref(x), 1); y[1] = 3" => _block(PRE, :(y = first_given.(Ref(x), 1.0)), :(y[1] = 3.0), FIN),
    "number_like = first_given; y = number_like.(Ref(x), 1); y[1] = 3" => _block(PRE, :(number_like = first_given),
        :(y = number_like.(Ref(x), 1.0)), :(y[1] = 3.0), FIN),
    "add!(add!(y, (y = zeros(2); z = y; 1)), 1)" => _block(PRE, :(y = x),
        :(add!(add!(y, (y = zeros(2); z = y; 1.0)), 1.0)), FIN),
    # It may hold afterwards what it was given.
    "ys = hold!([zeros(2)], x); ys[1][1] = 3" => _block(PRE, :(ys = hold!([zeros(2)], x)), :(ys[1][1] = 3.0), FIN),
    "y = hold!(Any[0], x)[1]; y[1] = 3" => _block(PRE, :(y = hold!(Any[0.0], x)[1]), :(y[1] = 3.0), FIN),
    "ys = Any[0]; hold!(ys, x); y = ys[1]" => _block(PRE, :(ys = Any[0.0]), :(hold!(ys, x)), :(y = ys[1]),
        :(y[1] = 3.0), FIN),
    # The value of an assignment gives the array a second name before `x` hands it on.
    "handed on after its assignment gave it to another name" => _block(:(h = (x = zeros(2))), :(g = x), :(e = exp.(h)), :(g[1] = 3.0), FIN),
    "the same, handed on after the exponential" => _block(:(h = (x = zeros(2))), :(e = exp.(h)), :(g = x), :(g[1] = 3.0), FIN),
    "the same through a block" => _block(:(h = begin; x = zeros(2); end), :(g = x), :(e = exp.(h)), :(g[1] = 3.0), FIN),
    "the same through an entry" => _block(:(h = [zeros(2)]), :(h[1] = (x = zeros(2))), :(g = x), :(e = exp.(h[1])), :(g[1] = 3.0), FIN),
    "handed on, and given on while it is" => _block(:(x = zeros(2)), :(h = (g = x)), :(e = exp.(h)), :(g[1] = 3.0), FIN),
]

# Nothing between the two writes what the exponential read: the rewrite stays.
const NOTHING_BETWEEN = [
    "a let inside gives its own name another value" => _block(:(x = 2 .* q),
        :(let e = exp.(x); z = (let e = 2.0; e = 3.0; e end); sum(log.(e)) + 0 * z end)),
    "written before the definition" => _block(:(x = 2 .* q), :(y = x), :(y[1] = 3.0), :(e = exp.(x)), FIN),
    "a second name that only reads" => _block(PRE, :(y = x), :(z = zeros(2)), :(z[1] = y[1]), FIN),
    "another array written" => _block(PRE, :(z = zeros(2)), :(z[1] = 3.0), FIN),
    "a copy of a copy and of a view written" => _block(PRE, :(z = copy(x)), :(y = copy(z)), :(y[1] = 3.0),
        :(w = copy(view(x, 1:2))), :(w[1] = 3.0), :(v = copy(x[1:2])), :(v[1] = 3.0), FIN),
    "a function with a default that only reads" => _block(PRE, :(z = zeros(2)), :(z[1] = 3.0),
        :(g(t = 1.0) = t + 1.0), :(sum(log.(e)) + 0 * g())),
    "a slice of another array written" => _block(PRE, :(z = zeros(3)), :(z[2:3] .= 3.0), FIN),
    "a copy written" => _block(PRE, :(y = copy(x)), :(y[1] = 3.0), FIN),
    "the result of a dotted call written" => _block(PRE, :(p = abs.(x)), :(p[1] = 3.0), FIN),
    "map! into another array" => _block(PRE, :(y = similar(x)), :(map!(y, x) do a; 2a; end), FIN),
    "a function that only reads" => _block(PRE, :(n = sum(map(i -> x[i], 1:2))),
        :(sum(log.(e)) + 0 * n)),
    "a function assigns another number" => _block(:(s = 2 * q[1]), :(t = s),
        :(set = () -> (s = 3.0; nothing)), :(e = exp(t)), :(set()), :(log(e))),
    "the result of map over numbers written" => _block(PRE, :(p = map(abs, x)), :(p[1] = 3.0), FIN),
    "a lazy broadcast materialized where it stands" => _block(PRE, :(z = zeros(2)), :(z[1] = 3.0),
        :(sum(Base.materialize(Base.broadcasted(log, e))))),
    "a pattern assigns other names" => _block(PRE, :((a, b) = (1.0, 2.0)), :(z = zeros(2)), :(z[1] = a + b),
        FIN),
    "a function in the short form that only reads" => _block(PRE, :(z = zeros(2)), :(z[1] = 3.0),
        :(g(t) = t + 1.0), :(sum(log.(e)) + 0 * g(1.0))),
    # What was made before an array reads nothing of it, whatever names the array has.
    "an array made later, written beside a view of it" => _block(PRE, :(c = zeros(2, 2)), :(y = view(c, :, 1)),
        :(c[1, 1] = 3.0), :(sum(log.(e)) + 0 * y[1])),
    "a loop that writes one column and reads the last" => _block(PRE, :(c = zeros(2, 3)), :(t = 0.0),
        :(for i in 1:2; y = view(c, :, i); c[:, i + 1] = y .+ i; t += sum(log.(e)) + 0 * y[1]; end), :(t)),
    "an array that each pass of a loop makes" => _block(PRE, :(t = 0.0),
        :(for i in 1:2; c = zeros(2); y = c; c[1] = i; t += sum(log.(e)) + 0 * y[1]; end), :(t)),
    # A generated gradient collects its result so: into an array that it makes in the call.
    "a new array written by a function that gives it back" => _block(PRE, :(y = add!(zero.(q), x)), FIN),
    "the same twice, and its result written" => _block(PRE, :(y = add!(add!(zero.(q), x), 1.0)), :(y[1] = 3.0), FIN),
    "read by the outer of two such calls" => _block(PRE, :(sum(add!(add!(zero.(q), 0.0), log.(e))))),
    "an array of a name written by both" => _block(PRE, :(z = zeros(2)), :(y = add!(add!(z, x), 1.0)), FIN),
    "an array of the numbers that a function says it gives" => _block(PRE, :(y = add!(number_like.(q, 0.0), x)), FIN),
    "the same with a name" => _block(PRE, :(y = number_like.(q, 0.0)), :(y[1] = 3.0), FIN),
    "a new array as the second argument" => _block(PRE, :(add_to_second!(1.0, zero.(q))), FIN),
    "a new array under the name that it is handed on to" => _block(PRE, :(z = zeros(2)), :(y = z), :(y[1] = 3.0), FIN),
]

@testset "the pass: a write between the two" begin
    for (name, body) in WRITTEN_BETWEEN
        @testset "$name" begin
            @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
        end
    end
end

@testset "the pass: the rewrite stays where nothing is written between" begin
    for (name, body) in NOTHING_BETWEEN
        @testset "$name" begin
            rewritten = _rewritten(deepcopy(body))
            @test _joined(rewritten)
            @test _value(rewritten) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
        end
    end
    # A loop that stores each step in an array it reads: the number `phi` is
    # no memory of that array, and `log(phi)` stays `u`, where the plain
    # logarithm of the underflowed exponential is `-Inf`.
    body = _block(:(u = q[1] - 800.0), :(phi = exp(u)), :(mu = zeros(3)), :(mu[1] = 1.0),
        :(for i in 2:3; m = step_of(mu[i - 1], phi); mu[i] = m; end), :(log(phi) + 0 * mu[3]))
    @test _value(:(q -> $(deepcopy(body)))) == -Inf
    @test _value(_rewritten(deepcopy(body))) == -799.5
end

# The value of an assignment can go on to another name, `h`, in many ways, and then a write
# into the array that `x` or `g` got is one into `h`.
@testset "the pass: the value of an assignment given on" begin
    line = LineNumberNode(1, :none)
    typed(a) = Expr(:(=), Expr(:(::), a.args[1], :(Vector{Float64})), a.args[2])
    inside(a) = Expr(:block, nothing, a)   # inside brackets Julia takes an assignment only in a block
    ways = ("itself" => identity, "block" => a -> Expr(:block, a, line), "local" => a -> Expr(:local, a),
        "local in a block" => a -> Expr(:block, Expr(:local, a)), "local of two" => a -> Expr(:local, :(other = 1.0), a),
        "local typed" => a -> Expr(:local, typed(a)), "typed" => a -> Expr(:(::), a, :(Vector{Float64})), "assigned with a type" => typed,
        "a third name" => a -> Expr(:(=), :third, a), "identity" => a -> :(identity($a)), "entry of a list" => a -> Expr(:ref, Expr(:vect, inside(a)), 1),
        # `A` is `Vector{Float64}`, a name of the body: `A[x]` is a list that holds `x`.
        "a type's list" => a -> Expr(:ref, Expr(:ref, :A, inside(a)), 1), "a type's list by getindex" => a -> :(getindex(A, $a)[1]),
        "a list of the type of q" => a -> Expr(:ref, Expr(:ref, :(typeof(q)), inside(a)), 1),
        "a Ref" => a -> :(Ref($a)[]), "&&" => a -> :(true && $a), "if" => a -> :(true ? $a : zeros(2)), "view" => a -> :(view($a, :)), "fill!" => a -> :(fill!($a, 0.25)),
        "copy" => a -> :(copy($a)))
    E, G = :(e = exp.(h)), :(g[1] = 3.0)
    for (name, way) in ways, new in (:(zeros(2)), :(copy(q)), :(2 .* q)),
        statements in ([:(h = $(way(:(x = $new)))), E, :(g = x)], [:(h = $(way(:(x = $new)))), :(g = x), E],
                       [:(x = $new), :(h = $(way(:(g = x)))), E], [:(h = $(way(:(g = $new)))), E])
        body = _block(:(A = Vector{Float64}), statements..., G, FIN)
        @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
    end
    # A name given on in a list, by an update, and as the key of a dictionary.
    for given in ((:(h = $list[1]) for list in (:(A[g]), :(getindex(A, g)), :(typeof(q)[g]), :(Vector{Float64}[g]), :([g]), :((g,))))...,
                  :(h = (g += q)), :(h = (g .+= q)), [:(d = Dict{Any,Any}()), :(d[g] = 1.0), :(h = first(keys(d)))])
        body = _block(:(A = Vector{Float64}), :(g = zeros(2)), given, E, G, FIN)
        @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
    end
end

# `form` with the statement `plant` before each of its parts in turn. Julia does not take
# every such body, but the pass must follow it wherever Julia does: `Vector{(h = g; Int)}`.
function _planted(form, plant)
    places(ex, path) = ex isa Expr ? mapreduce(i -> [[[path; i]]; places(ex.args[i], [path; i])], vcat, eachindex(ex.args); init = Vector{Int}[]) : Vector{Int}[]
    map(places(form, Int[])) do path
        new = deepcopy(form)
        at = foldl((ex, i) -> ex.args[i], path[1:end-1]; init = new)
        at.args[path[end]] = Expr(:block, plant, at.args[path[end]])
        new
    end
end
mutable struct OneField
    f::Any
end
@testset "the pass: an assignment or a write before each part of $(replace(string(form), r"\s+" => " "))" for form in [
        # Types that are computed. Julia computes that of `z::T = v` at each assignment to `z`.
        :(k = Vector{eltype(q)}(undef, 2)), :(k = q::typeof(q)), _block(:(z::typeof(q) = q), :(z = 2 .* q)), :(local z::typeof(q) = q),
        :((a::Float64, b::typeof(q[1])) = q),
        # The ranges of a loop, the names that it binds, and an entry that it writes.
        :(for i in 1:2, j in 1:2; k = i + j; end), :(for (i, a) in enumerate(q); k = a; end), _block(:(i = 0), :(for outer i in 1:2; k = i; end)),
        _block(:(k = zeros(2)), :(for (i, k[1]) in enumerate(q); end)),
        # Functions that run where they stand, and the call that a `do` block belongs to.
        :(k = ((v, w) -> v + w)(q[1], q[2])), :(k = map(q) do v; v + 1; end),
        # Fields, entries and keys.
        :(k = (; a = OneField(q)).a.f), _block(:(r = OneField(1.0)), :(r.f = 2.0)), _block(:(d = Dict{Any,Any}()), :(d[1] = 2)), _block(:(k = zeros(2)), :(k[1:2] .+= q[1])),
        # Quoted code with a value put into it.
        Expr(:(=), :k, Expr(:quote, Expr(:call, :+, 1, Expr(:$, :(q[1])))))]
    ran = 0
    # What a body does before `e = exp.(h)` or after it.
    for (plant, before) in ((:(h = g), true), (:(h = g), false), (:(g[1] = 3.0), false), (:(h[1] = 3.0), false)), planted in _planted(Base.remove_linenums!(deepcopy(form)), plant)
        between = before ? Any[planted, :(e = exp.(h)), :(g[1] = 3.0)] : Any[:(e = exp.(h)), planted]
        body = _block(:(g = zeros(2)), plant == :(g[1] = 3.0) ? :(h = g) : :(h = ones(2)), between, FIN)
        julia = try
            _value(:(q -> $(deepcopy(body))))
        catch
            continue
        end
        ran += 1
        @test _value(_rewritten(deepcopy(body))) ≈ julia rtol = 1e-14
    end
    @test ran > 8
end
@testset "the pass: a loop that binds the name itself" begin
    for loop in (:(for outer h in (zeros(2),); end), :(for i in 1:2, outer h in (g,); end), :(for i in (h = zeros(2); 1:0); end),
                 :(for i in 1:2, j in (h = zeros(2); 1:0); end), :(for i in (h[1] = 3.0; 1:0); end), :(for (h, a) in ((g, 1),); end)),
        between in ([:(e = exp.(h)), loop], [loop, :(e = exp.(h)), :(g[1] = 3.0)])
        body = _block(:(g = zeros(2)), :(h = ones(2)), between, FIN)
        @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
    end
end

# No write into an array changes a number, so a form that reads only numbers stays
# after a write that another name may see. The program asks the types which it is.
given(x) = x
pick(x, c) = c > 0 ? copy(x) : x
const NUMBERS = [
    "after a write into what a function gives" => (_block(:(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0),
        :(log(e))), [-800.0, 1.0], -800.0),
    "after a write into a copy of a parameter" => (_block(:(a = q[1]), :(e = exp(a)), :(y = copy(q)), :(y[1] = 3.0),
        :(log(e))), [-800.0, 1.0], -800.0),
    "a division of an array" => (_block(:(a = q[1]), :(s = exp(a)), :(x = 0.0 .* q), :(y = given(q)), :(y[1] = 3.0),
        :(sum(x ./ s))), [-800.0, 1.0], 0.0),
    "through two definitions" => (_block(:(a = q[1]), :(e = exp(a)), :(c = 1.0 + e), :(y = given(q)), :(y[1] = 3.0),
        :(log(c))), [800.0, 1.0], 800.0),
    "through three, whose operands are entries" => (_block(:(a = q[1]), :(b = q[2]), :(e = exp(a)), :(h = exp(b)), :(c = e + h),
        :(y = given(q)), :(y[1] = 3.0), :(log(c))), [800.0, 799.0], 800 + log1p(exp(-1))),
    "through one made after the write" => (_block(:(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0), :(c = 1.0 + e),
        :(log(c))), [800.0, 1.0], 800.0),
    "in a loop that writes" => (_block(:(a = q[1]), :(e = exp(a)), :(y = given(q)), :(t = 0.0),
        :(for i in 1:2; y[i] = 3.0; t += log(e); end), :(t)), [-800.0, 1.0], -1600.0),
    "an entry read by an index of any type" => (_block(:(x = 2 .* q), :(i = q[2] > 0 ? 1 : 2), :(p = logistic(x[i])), :(x[i] = 0.0),
        :(log(p))), [-400.0, 1.0], -800.0),
    "an entry read in the loop that writes it" => (_block(:(x = 2 .* q), :(t = 0.0),
        :(for i in 1:2; p = logistic(x[i]); x[i] = 0.0; t += log(p); end), :(t)), [-400.0, 400.0], -800.0),
    "a typed local that rounds nothing" => (_block(:(local c::$(Float32)), :(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0f0),
        :(c = 1.0f0 + e), :(log(c))), Float32[100, 1], 100.0f0),
]
const ONLY_JULIA = [
    "a typed local that rounds" => (_block(:(local c::$(Float32)), :(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0),
        :(c = 1.0 + e), :(log(c))), [20.123456789, 1.0]),
    "one made before the write" => (_block(:(local e::$(Float32)), :(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0),
        :(log(e))), [-20.123456789, 1.0]),
    # An array may be written through the other name, and the data decide it.
    "an array that a function gives back" => (_block(PRE, :(y = pick.(Ref(x), q[1])), :(y[1] = 3.0), FIN), [-0.5, 1.0]),
    "an array that it copies" => (_block(PRE, :(y = pick.(Ref(x), q[1])), :(y[1] = 3.0), FIN), [0.5, -400.0]),
    "an entry of the array written" => (_block(:(x = 2 .* q), :(e = exp(x[1])), :(y = given(x)), :(y[1] = 3.0), :(log(e))), [0.5, 1.0]),
    "a view by an index of the author's" => (_block(:(x = 2 .* q), :(e = exp.(x[FirstView()])), :(x[1] = 3.0), FIN), [0.5, 1.0]),
    # The name of a number that gets another value.
    "a number assigned again" => (_block(:(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0), :(a = 7.0), :(log(e) + a)), [0.5, 1.0]),
    "a number that a function assigns" => (_block(:(a = q[1]), :(e = exp(a)), :(g() = (a = 7.0)), :(y = given(q)), :(y[1] = 3.0),
        :(g()), :(log(e))), [0.5, 1.0]),
    "a parameter of the same name" => (_block(:(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0), :(g(a) = log(e) + a),
        :(g(7.0))), [0.5, 1.0]),
    "a `let` of the same name" => (_block(:(a = q[1]), :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0),
        :(let a = 7.0; log(e) + a; end)), [0.5, 1.0]),
    "a jump back over an assignment" => (_block(:(t = 0.0), :(e = 1.0), :(i = 0), :(@label again), :(i += 1), :(t += log(e)), :(a = q[i]),
        :(e = exp(a)), :(y = given(q)), :(y[1] = 3.0), :(i < 2 && @goto again), :(t + log(e))), [0.5, 1.0]),
]
@testset "the pass: a form of numbers stays after a write that another name may see" begin
    run(ex, q) = Base.invokelatest(Core.eval(@__MODULE__, ex), copy(q))
    for (name, (body, q, value)) in NUMBERS
        @testset "$name" begin
            @test !(run(:(q -> $(deepcopy(body))), q) ≈ value)
            @test run(_rewritten(deepcopy(body)), q) ≈ value
        end
    end
    for (name, (body, q)) in ONLY_JULIA
        @testset "$name" begin
            @test isequal(run(_rewritten(deepcopy(body)), q), run(:(q -> $(deepcopy(body))), q))
        end
    end
end

# `prepare_nonallocating` hands a reduction the vector of a step as a view, and beside
# it the step's own dotted call, the same `Expr`, which only gives the axes. As one
# that is computed later the call would lose its form in the step too.
@testset "the pass: the view that a reduction reads at once" begin
    lazy(f, operands...) = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), GlobalRef(Base, f), operands...)
    step(k, operand) = Expr(:call, RK._CACHE_APPLY_ARG, Expr(:ref, :__caches__, k), Expr(:ref, RK._CALLABLES_ARG, k), operand)
    logarithm = lazy(:log, :t)
    ast = RK._stable_rewrites(Expr(:->, Expr(:tuple, RK._CALLABLES_ARG, :__caches__, :x, :y), Expr(:block,
        :(t = $(step(1, lazy(:exp, :x)))), :(z = $(step(2, logarithm))),
        :(s = $(Expr(:call, GlobalRef(Base, :sum), Expr(:call, GlobalRef(RK, :_reduced_broadcast_view), :z, logarithm)))),
        :(y[1] = 3.0), :s)), (RK._MaterializeStep(), RK._MaterializeStep()))
    # No test on types: the form is not one of numbers alone.
    @test count("_rk_log_of", string(ast)) == 2 && !occursin("Number", string(ast))
    q = [-400.0, 1.0]
    julia(b) = Base.invokelatest(Core.eval(@__MODULE__, :(q -> $(deepcopy(b)))), copy(q))
    pass(b) = Base.invokelatest(Core.eval(@__MODULE__, _rewritten(deepcopy(b))), copy(q))
    # `v` is the array that is written.
    kept = _block(:(x = 2 .* q), :(v = $(Expr(:call, GlobalRef(RK, :_reduced_broadcast_view), :x, :(Base.broadcasted(+, x, 1.0))))),
        :(e = exp.(v)), :(x[1] = 3.0), FIN)
    @test julia(kept) == pass(kept) == -Inf
    # A dotted call in the place of the vector is not computed there. No lowering writes this.
    lazy = _block(PRE, :(p = last($(Expr(:call, GlobalRef(RK, :_reduced_broadcast_view), :(Base.broadcasted(log, e)),
        :(Base.broadcasted(identity, q)))).args)), :(y = x), :(y[1] = 3.0), :(sum(p)))
    @test julia(lazy) ≈ pass(lazy) ≈ exp(2)
end

# The lowering fills arrays that it makes itself, between a definition and the
# statement that reads it. Such a write is no write into what `a` was made from.
# `exp(a)` underflows, so the plain logarithm is `-Inf` and the stable form is `a`.
@testset "the lowering's own outputs and buffers keep the rewrite" begin
    ref(name) = GlobalRef(RK, name)
    for made in (:($(ref(:_scan_similar_output))(q, Float64)),
                 :($(ref(:_lane_acquire))(nothing, Float64, axes(q), similar, q)),
                 :($(ref(:_plate_similar_output))(q, Float64, axes(q))))
        for fill in (:(out[1] = out[2] = a), :(for i in 1:2; out[i] = a; end))
            body = _block(:(a = q[1] - 800.0), :(e = exp(a)), :(out = $made), fill, :(sum(out) + log(e)))
            @test _value(:(q -> $(deepcopy(body)))) == -Inf
            @test _value(_rewritten(deepcopy(body))) == 3 * -799.5
        end
    end
    # A second loop after the first, and an output made in every pass of a loop.
    body = _block(:(a = q[1] - 800.0), :(e = exp(a)), :(t = 0.0),
        :(for k in 1:2
            out = $(ref(:_scan_similar_output))(q, Float64)
            for i in 1:2; out[i] = a; end
            t += out[1] + log(e)
        end), :(t))
    @test _value(_rewritten(deepcopy(body))) == 4 * -799.5
    # A scan makes its output ahead of its branches, and each branch takes that one or
    # makes its own.
    output = :($(ref(:_scan_similar_output))(q, Float64))
    ahead(last) = _block(:(a = q[1] - 800.0), :(e = exp(a)), :(spare = !isempty(q) ? $output : nothing),
        :(out = spare === nothing ? $output : $last), :(for i in 1:2; out[i] = a; end), :(sum(out) + log(e)))
    @test _value(:(q -> $(ahead(:spare)))) == -Inf
    @test _value(_rewritten(ahead(:spare))) == 3 * -799.5
    # The other branch gives an array that has another name: the write into `out` is one into `x`.
    body = _block(:(x = 2 .* q), :(e = exp.(x)), :(spare = !isempty(q) ? $output : nothing),
        :(out = spare === nothing ? $output : x), :(out[1] = 3.0), FIN)
    @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
    # A name that is given a value twice, and one whose first branch is no output of the lowering.
    body = _block(:(x = 2 .* q), :(e = exp.(x)), :(spare = !isempty(q) ? $output : nothing), :(spare = x),
        :(out = spare === nothing ? $output : spare), :(out[1] = 3.0), FIN)
    @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
    body = _block(:(x = 2 .* q), :(e = exp.(x)), :(spare = !isempty(q) ? x : nothing),
        :(out = spare === nothing ? $output : spare), :(out[1] = 3.0), FIN)
    @test _value(_rewritten(deepcopy(body))) ≈ _value(:(q -> $(deepcopy(body)))) rtol = 1e-14
end

# The scale is `exp(-800)` and the residuals are 0: as written, the division is `0 / 0`.
@kernel scan_then_scale(q::Vector{Float64}, y::Vector{Float64}) = begin
    noise = exp(q[1])
    x = scan(q[2:end]; init = 0.0) do before, z
        now = 0.5 * before + z
        (now, now)
    end
    lp::Float64 = -sum(((y .- x) ./ noise) .^ 2) / 2 - length(y) * q[1]
end
@testset "the output of a scan keeps the rewrite of a scale" begin
    for prepared in PREPARERS
        @test prepared(scan_then_scale)([-800.0, 0.0, 0.0], zeros(2)) == 1600.0
    end
end

# `prepare_nonallocating` gets the arrays that a body makes and then fills from steps,
# which use their memory again, and may name a step's array before it gives it the
# body's name. Such an array is as new as that of `zeros` and `copy`, so writes into it leave
# the protected division by `w`. Its form reads `a`, of which the program does not say
# that it is a number.
@testset "the pass: the array of a step that a body fills" begin
    step(k, operands...) = Expr(:call, RK._CACHE_APPLY_ARG, Expr(:ref, :__caches__, k), Expr(:ref, RK._CALLABLES_ARG, k), operands...)
    steps = (RK._FillForUpdate(zeros, Val(1), Float64), RK._CopyForUpdate(), RK._CollectStep{Float64,1}(), RK._MaterializeStep())
    scale = (:(if length(q) > 1; a = q[2]; else; a = 0.0; end), :(w = exp(a)))
    fill(g) = :(for k in 1:length(q); r = q[k] / w; $g[k] += r; end)
    protected(statements...) = count("_rk_div_by_of", string(RK._stable_rewrites(Expr(:->,
        Expr(:tuple, RK._CALLABLES_ARG, :__caches__, :(q::Vector{Float64}), :(z::Vector{Float64})), Expr(:block, statements...)), steps)))
    n = :(length(q))
    @test protected(:(g = zeros($n)), scale..., fill(:g), :g) == 1
    for made in (step(1, n, :q), step(2, :z, :q), step(3, n, :q))
        @test protected(:(g = $made), scale..., fill(:g), :g) == 1
        @test protected(:(s = $made), :(g = s), scale..., fill(:g), :g) == 1
        # Made in every pass of a loop.
        @test protected(scale..., :(for j in 1:2; s = $made; g = s; $(fill(:g)); end), :q) == 1
        # `s` is one array in both passes, a second name for it, and an array that the scale reads.
        @test protected(:(s = $made), scale..., :(for j in 1:2; g = s; $(fill(:g)); end), :q) == 0
        @test protected(:(s = $made), :(g = s), :(h = s), scale..., fill(:g), :h) == 0
        @test protected(:(s = $made), :(g = s), :(if length(q) > 1; a = q[2]; else; a = g; end), :(w = exp(a)), fill(:g), :g) == 0
    end
    # The operands of a step stand beside it only to be compared with its memory.
    @test protected(:(g = $(step(1, n))), :(h = $(step(3, n, :g))), scale..., fill(:g), fill(:h), :((g, h))) == 2
    # A dotted call can give back what it was given, and of a step that is not in the table nothing is known.
    @test protected(:(s = $(step(4, :(Base.broadcasted(identity, Ref(z)))))), :(g = s), scale..., fill(:g), :g) == 0
    @test protected(:(g = $(step(5, n))), scale..., fill(:g), :g) == 0
end

# The division of 0 by `exp(-800)`, as written `0 / 0`, beside writes into such an array.
@kernel scale_beside_a_filled_array(q::Vector{Float64}) = begin
    lp::Float64 = begin
        g = zeros(length(q))
        if length(q) > 1
            a = q[2]
        else
            a = 0.0
        end
        w = exp(a)
        for k in eachindex(q)
            r = (k * q[1]) / w
            g[k] += r
        end
        sum(g) + a
    end
end
@testset "a write through a second name: a filled array has none" begin
    for prepared in PREPARERS
        k = prepared === prepare ? prepare(scale_beside_a_filled_array) : prepared(scale_beside_a_filled_array, zeros(2))
        @test k([0.0, -800.0]) == -800.0
        @test k([2.0, 0.5]) ≈ 6exp(-0.5) + 0.5 rtol = 1e-14
    end
end

# The non-allocating lowering writes its lazy broadcasts with Base's
# `broadcasted`, as an author would, and hands each to a step of its own or to
# a function of the package (`src/nonallocating.jl`). Those read it where they
# stand, as a reduction does, so the rewrites still reach it. A lazy broadcast
# that a body with writes in place holds under a name is left as written (`WRITTEN_BETWEEN`).
@testset "a lazy broadcast that a step, a function of the package or a reduction reads on the spot" begin
    lazy(f, operands...) = Expr(:call, GlobalRef(Base.Broadcast, :broadcasted), GlobalRef(Base, f), operands...)
    step(k, operand) = Expr(:call, RK._CACHE_APPLY_ARG, Expr(:ref, :__caches__, k),
                            Expr(:ref, RK._CALLABLES_ARG, k), operand)
    rewritten(recipes, statements...) = RK._stable_rewrites(
        Expr(:->, Expr(:tuple, RK._CALLABLES_ARG, :__caches__, :x, :y), Expr(:block, statements...)), recipes)
    one = RK._MaterializeStep()
    inner = lazy(:log, lazy(:exp, :x))
    @test _joined(rewritten((one,), :(z = $(step(1, inner))), :z))
    @test _joined(rewritten((one, one), :(t = $(step(1, lazy(:exp, :x)))), :(z = $(step(2, lazy(:log, :t)))), :z))
    @test _joined(rewritten((one,), :(z = $(step(1, lazy(:-, :y, inner)))), :z))
    @test _joined(rewritten((), :(z = $(Expr(:call, GlobalRef(Base, :sum), inner))), :z))
    @test _joined(rewritten((), :(z = $(Expr(:call, GlobalRef(RK, :_cell_array_broadcast), inner))), :z))
    @test _joined(rewritten((), :(z = $(Expr(:call, GlobalRef(Base.Broadcast, :materialize), inner))), :z))
end

@testset "a parameter that holds a dotted call that is not computed yet" begin
    # Another statement gave `d` its value: both copies are the array that `d` holds.
    copies = [:(x = copy(d)), :(e = exp.(x)), :(y = copy(d)), :(y[1] = 3.0)]
    given(q) = Base.broadcasted(identity, Ref(2 .* q))
    for (name, body) in (
            "both copies" => _block(copies, FIN),
            "an arm that does not run assigns the name" => _block(:(if length(d) > 1; d = zeros(2); end), copies, FIN),
            "the name is assigned later" => _block(copies, :(d = zeros(2)), :(sum(log.(e)) + sum(d))),
            "a `let` before has a name like it" => _block(:(let d = zeros(2); d[1] = 0.0; end), copies, FIN))
        @testset "$name" begin
            lazy = RK._stable_lazy(RK._stable_view(deepcopy(body), [:d], @__MODULE__))
            rewritten = RK._stable_rewrites(Expr(:->, Expr(:tuple, :d), lazy), ())
            for program in (rewritten, Expr(:->, Expr(:tuple, :d), body))
                @test Base.invokelatest(Core.eval(@__MODULE__, program), given(Q)) ≈ -1.0 rtol = 1e-14
            end
        end
    end
end

@testset "a parameter that is named as a function of Julia" begin
    # `similar` is what the caller passes: here it gives the array itself.
    body = _block(:(x = 2 .* q), :(y = similar(x)), :(e = exp.(x)), :(y[1] = 3.0), FIN)
    lazy = RK._stable_lazy(RK._stable_view(body, [:q, :similar], @__MODULE__))
    rewritten = RK._stable_rewrites(Expr(:->, Expr(:tuple, :q, :similar), lazy), ())
    @test Base.invokelatest(Core.eval(@__MODULE__, rewritten), copy(Q), same) ≈ -1.0 rtol = 1e-14
end

# --- the same through a prepared kernel ----------------------------------------

@kernel shared_through_an_entry(q::Vector{Float64}) = begin
    lp::Float64 = begin
        xs = [2 .* q, q .+ 1.0]
        v = xs[1]
        e = exp.(v)
        w = xs[1]
        w[1] = 3.0
        sum(log.(e))
    end
end
@kernel shared_through_a_field(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        t = (; a = x)
        t.a[1] = 3.0
        sum(log.(e))
    end
end
@kernel written_by_map(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        y = x
        map!(abs, y, y)
        sum(log.(e))
    end
end
@kernel written_in_a_let(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        let e = exp.(x)
            d = e
            d[1] = 5.0
            sum(log.(e))
        end
    end
end

@kernel swapped_by_a_pattern(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        z = q .+ 1.0
        (x, z) = (z, x)
        z[1] = 3.0
        sum(log.(e)) + sum(x)
    end
end
@kernel assigned_twice_at_once(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = y = 2 .* q
        e = exp.(x)
        y[1] = 3.0
        sum(log.(e))
    end
end
@kernel read_by_a_short_function(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        g(t) = sum(log.(e)) + t
        x[1] = 3.0
        g(1.0)
    end
end
@kernel written_through_a_renamed_parameter(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        e = exp.(x)
        f = a -> (b = a; b[1] = 3.0; nothing)
        f(x)
        sum(log.(e))
    end
end

@testset "a write through an entry, a field, `map!` and a `let`: the value Julia gives" begin
    # `Q` is [0.5, -1.0]: `sum(log.(exp.(2 .* Q)))` is -1, and 4 with `x[1] = 3` read instead.
    for (name, kernel, value) in (
            (:shared_through_an_entry, shared_through_an_entry, -1.0),
            (:shared_through_a_field, shared_through_a_field, -1.0),
            (:written_by_map, written_by_map, -1.0), (:written_in_a_let, written_in_a_let, log(5.0) - 2.0),
            (:swapped_by_a_pattern, swapped_by_a_pattern, -1.0 + 1.5),
            (:assigned_twice_at_once, assigned_twice_at_once, -1.0),
            (:read_by_a_short_function, read_by_a_short_function, 0.0),
            (:written_through_a_renamed_parameter, written_through_a_renamed_parameter, -1.0))
        @testset "$name" begin
            @test prepare(kernel)(copy(Q)) ≈ value rtol = 1e-14
            @test prepare(kernel; simplify = false)(copy(Q)) ≈ value rtol = 1e-14
        end
    end
end

end # module
