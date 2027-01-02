module TestJSPrepared

using ReactiveKernels
import ReactiveKernelsJS
using ReactiveKernels.LogExpFunctions: log1pexp, logistic, logit
using Test

# Prepared kernels in JavaScript modules: a kernel prepared with bound data is
# emitted on its own (`js_source(kernel)`) and called from another kernel's
# recipe, its bound data part of the module (snag emit-an-rk-pictu-b9fa64e8).

const NODE = ReactiveKernelsJS.default_node() !== nothing
const V = Vector{Float64}

# Two generated locals share their argument's name, and a third shares
# the name of the helper it calls. All three are live in the result.
twice(x) = 2.0 * x
@generated function generated_locals(x)
    a, b, c = gensym(:x), gensym(:x), gensym(:twice)
    quote
        $a = x + 1.0
        $b = x - 1.0
        $c = twice(x)
        return $a * $b + $c
    end
end
@kernel js_generated_locals(x::Float64) = begin
    y = generated_locals(x)
    return y
end

@kernel js_log_exp(x::Float64, shift::Float64) = begin
    y = log(exp(x + shift))
    return y
end
const LITERAL = prepare(plan(js_log_exp); simplify = false)
const STABLE = prepare(plan(js_log_exp); simplify = true)
@kernel js_calls_both(x::Float64) = begin
    literal = LITERAL(x, 1.0)
    stable = STABLE(x, 1.0)
    return (literal, stable)
end

# A division by `exp(u)` in a branch of a loop that carries a mark for the compiler, as the
# loops of a generated gradient do, reads a factor computed before the loop
# (`_rk_finite_half_scale`), which the module computes too.
macro marked_loops(kernel)
    marked(x) = x
    marked(x::Expr) = x.head === :for ?
        Expr(:for, x.args[1], Expr(:block, map(marked, x.args[2].args)..., ReactiveKernels._GENERATED_LOOP)) :
        Expr(x.head, map(marked, x.args)...)
    esc(marked(kernel))
end
@marked_loops @kernel js_branch_div(u::Float64, x::Vector{Float64}) = begin
    s = exp(u)
    y::Float64 = begin
        t = 0.0
        for i in eachindex(x)
            if x[i] > 0
                t += x[i] / s
            end
        end
        t
    end
end
@marked_loops @kernel js_branch_div_unit(u::Float64, x::Vector{Float64}) = begin
    s = 1.0 * exp(u)
    y::Float64 = begin
        t = 0.0
        for i in eachindex(x)
            if s > 0
                t += x[i] / s
            end
        end
        t
    end
end

# A dotted composition in its stable form: `1 .- exp.(x)` is
# `_rk_one_minus_of.(1, exp, x)`, its function operand in an immutable `Ref`
# (snag js-source-rwfn-b-ca8d18ba). One kernel per helper whose dotted call
# takes a function.
@kernel js_dot_one_minus(x::Vector{Float64}, s::Float64) = begin y = 1 .- exp.(-x ./ s) end
@kernel js_dot_one_minus_logistic(x::Vector{Float64}) = begin y = 1 .- logistic.(x) end
@kernel js_dot_log(x::Vector{Float64}) = begin y = log.(exp.(x)) end
@kernel js_dot_log_unit(x::Vector{Float64}) = begin y = log.(1.0 .* exp.(x)) end
@kernel js_dot_log1p(x::Vector{Float64}) = begin y = log1p.(exp.(x)) end
@kernel js_dot_log1p_neg(x::Vector{Float64}) = begin y = log1p.(.-logistic.(x)) end
@kernel js_dot_log1p_minus(x::Vector{Float64}) = begin y = log1p.(-logistic.(x)) end
@kernel js_dot_log_one_minus(x::Vector{Float64}) = begin y = log.(1 .- logistic.(x)) end
@kernel js_dot_log_one_plus(x::Vector{Float64}) = begin y = log.(1 .+ exp.(x)) end
@kernel js_dot_log_add(x::Vector{Float64}) = begin y = log.(exp.(x) .+ exp.(2.0 .* x)) end
@kernel js_dot_logit(x::Vector{Float64}) = begin y = logit.(logistic.(x)) end
@kernel js_dot_minus_one(x::Vector{Float64}) = begin y = exp.(x) .- 1 end
@kernel js_dot_inv(x::Vector{Float64}) = begin y = inv.(exp.(x)) end
@kernel js_dot_div(x::Vector{Float64}, s::Float64) = begin y = s ./ exp.(x) end
@kernel js_dot_div_unit(x::Vector{Float64}, s::Float64) = begin y = s ./ (1.0 .* exp.(x)) end
@kernel js_dot_pow(x::Vector{Float64}) = begin y = exp.(x) .^ -2 end
@kernel js_dot_sqrt(x::Vector{Float64}) = begin y = sqrt.(exp.(x)) end
# The sum of such an array: a softplus here is a vector loop in Julia's own kernel.
@kernel js_dot_softplus_sum(x::Vector{Float64}) = begin y = sum(log.(logistic.(x))) end
@kernel js_dot_written_sum(x::Vector{Float64}) = begin y = sum(log1p.(-(1 ./ (1 .+ exp.(-x))))) end
# The logistic function written out. A tuple has no undotted minus, so the type of `x` counts.
@kernel js_dot_written(x::Vector{Float64}) = begin y = log.(1 ./ (1 .+ exp.(-x))) end
@kernel js_dot_written_minus(x::Vector{Float64}) = begin y = log1p.(-(1 ./ (1 .+ exp.(x)))) end
@kernel js_dot_written_minus_of_minus(x::Vector{Float64}) = begin y = log1p.(-(1 ./ (1 .+ exp.(-x)))) end
@kernel js_dot_written_minus_of_dotted_minus(x::Vector{Float64}) = begin y = log1p.(-(1 ./ (1 .+ exp.(.-x)))) end
@kernel js_dot_written_minus_named(x::Vector{Float64}) = begin
    p = 1 ./ (1 .+ exp.(1.0 .- 2.0 .* x))
    y = log1p.(-p)
end
@kernel js_dot_written_minus_whole(x::Vector{Int64}) = begin y = log1p.(-(1 ./ (1 .+ exp.(-x)))) end
# The types of the recipe's names do not tell what `u` is; the printer knows.
@kernel js_dot_written_minus_unknown(x::Vector{Float64}) = begin
    y = begin
        u, v = (2.0 .* x, 1.0)
        log1p.(-(1 ./ (1 .+ exp.(u)))) .* v
    end
end
@kernel js_written_minus_tuple(a::Float64, b::Float64) = begin
    y = begin
        q = (a, b)
        sum(log1p.(-(1 ./ (1 .+ exp.(q)))))
    end
end
@kernel js_logistic_minus_tuple(a::Float64, b::Float64) = begin
    y = begin
        q = (a, b)
        sum(log1p.(-logistic.(q)))
    end
end
# The other routes a broadcast takes: a matrix, a reduction, and plate cells
# over numbers and over ragged rows.
@kernel js_dot_matrix(m::Matrix{Float64}, s::Float64) = begin y = s .* (1 .- exp.(m)) end
@kernel js_dot_reduction(x::Vector{Float64}) = begin y = sum(abs2, 1 .- exp.(x)) end
@kernel js_dot_cell(a::Vector{Float64}, d::Vector{Float64}, t::Vector{Float64}, s::Float64) = begin
    y = plate(a, d, t) do ai, di, ti
        ai .- di .* (1 .- exp.(-ti ./ s))
    end
end
@kernel js_dot_ragged_cell(a::Vector{Float64}, d::Vector{Float64}, t::Vector{Vector{Float64}}, s::Float64) = begin
    y = plate(a, d, t) do ai, di, ti
        ai .- di .* (1 .- exp.(-ti ./ s))
    end
end
# A kernel of a log-magnitude (`_rk_log_abs_form`): its dotted call computes
# the part that reads parameters alone once, a value in the same `Ref`.
ReactiveKernels.@_record_source js_log1p_square(nu, z) = log1p(z^2 / nu)
ReactiveKernels.@_record_source js_log1p_square_at(l, nu) = log1pexp(2l - log(nu))
ReactiveKernels._rk_log_abs_form(::typeof(js_log1p_square)) = js_log1p_square_at
ReactiveKernels._rk_log_abs_prepare(::typeof(js_log1p_square), ok::Bool, shift::Real, nu::Real) =
    (ok = ok & (nu > 0), offset = 2shift - (nu > 0 ? log(nu) : zero(nu)))
ReactiveKernels._rk_log_abs_apply(::typeof(js_log1p_square), p::NamedTuple, x::Real) =
    log1pexp(2x + p.offset)
@kernel js_dot_part(x::Vector{Float64}, nu::Float64) = begin y = js_log1p_square.(nu, exp.(x)) end
@kernel js_dot_part_ratio(x::Vector{Float64}, nu::Float64, s::Float64) = begin
    y = js_log1p_square.(nu, (exp.(x) .- 0.0) ./ s)
end
@kernel js_dot_part_matrix(m::Matrix{Float64}, nu::Float64) = begin y = js_log1p_square.(nu, exp.(m)) end
@kernel js_dot_part_sum(x::Vector{Float64}, nu::Float64) = begin y = sum(js_log1p_square.(nu, exp.(x))) end
# The literals lose every digit, or overflow, at the far values.
const DOTTED_X = [-800.0, -40.0, -1.5, -1e-10, 0.0, 0.25, 36.0, 40.0, 300.0]
# `exp(-x)` overflows here while `exp(x)` is not zero.
const DOTTED_TINY = [-709.9, -720.0, -740.0]
const DOTTED_M = [0.1 -0.2 0.3; 1.0 2.0 -30.0]
const DOTTED = [
    (:js_dot_one_minus, "_rk_one_minus_of", [(DOTTED_X, 3.0), ([1.0, 2.0], 3.0), (Float64[], 3.0)]),
    (:js_dot_one_minus_logistic, "_rk_one_minus_of", [(DOTTED_X,)]),
    (:js_dot_log, "_rk_log_of", [(DOTTED_X,)]),
    (:js_dot_log_unit, "_rk_log_unit_of", [(DOTTED_X,)]),
    (:js_dot_log1p, "_rk_log1p_of", [(DOTTED_X,)]),
    (:js_dot_log1p_neg, "_rk_log1p_neg_of", [(DOTTED_X,)]),
    (:js_dot_log1p_minus, "_rk_log1p_neg_of", [(DOTTED_X,)]),
    (:js_dot_softplus_sum, "_rk_log_of", [(DOTTED_X,)]),
    (:js_dot_written_sum, "_rk_log1m_sigmoid", [(DOTTED_X,)]),
    (:js_dot_written, "_rk_log_sigmoid", [(DOTTED_X,)]),
    (:js_dot_written_minus, "_rk_log1m_sigmoid", [(DOTTED_X,)]),
    (:js_dot_written_minus_of_minus, "_rk_log1m_sigmoid", [(DOTTED_X,)]),
    (:js_dot_written_minus_of_dotted_minus, "_rk_log1m_sigmoid", [(DOTTED_X,)]),
    (:js_dot_written_minus_named, "_rk_log1m_sigmoid", [(DOTTED_X,)]),
    (:js_dot_written_minus_whole, "_rk_log1m_sigmoid", [([-40, -1, 0, 3],)]),
    (:js_dot_written_minus_unknown, "_rk_log1m_sigmoid", [(DOTTED_X,)]),
    (:js_dot_log_one_minus, "_rk_log_one_minus_of", [(DOTTED_X,)]),
    (:js_dot_log_one_plus, "_rk_log_one_plus_of", [(DOTTED_X,)]),
    (:js_dot_log_add, "_rk_log_add_of", [(DOTTED_X,)]),
    (:js_dot_logit, "_rk_logit_of", [(DOTTED_X,)]),
    (:js_dot_minus_one, "_rk_minus_one_of", [(DOTTED_X,)]),
    (:js_dot_inv, "_rk_inv_of", [(DOTTED_X,)]),
    (:js_dot_div, "_rk_div_by_of", [(DOTTED_X, 2.5), (DOTTED_TINY, 0.0), (DOTTED_TINY, 1e-5)]),
    (:js_dot_div_unit, "_rk_div_by_unit_of", [(DOTTED_X, 2.5), (DOTTED_TINY, 0.0), (DOTTED_TINY, 1e-5)]),
    (:js_dot_pow, "_rk_pow_of", [(DOTTED_X,)]),
    (:js_dot_sqrt, "_rk_sqrt_of", [(DOTTED_X,)]),
    (:js_dot_matrix, "_rk_one_minus_of", [(DOTTED_M, 2.0), (zeros(0, 3), 2.0)]),
    (:js_dot_reduction, "_rk_one_minus_of", [([-1.5, 0.0, 2.0],), (Float64[],)]),
    (:js_dot_cell, "_rk_one_minus_of", [([1.0, 2.0], [0.5, -1.0], [0.0, 7.0], 3.0)]),
    (:js_dot_ragged_cell, "_rk_one_minus_of",
     [([1.0, 2.0, 3.0], [0.5, -1.0, 2.0], [[0.0, 7.0], Float64[], [1.0]], 3.0)]),
    (:js_dot_part, "_rk_at_exp", [(DOTTED_X, 3.0), (Float64[], 3.0)]),
    (:js_dot_part_ratio, "_rk_at_exp_std", [(DOTTED_X, 3.0, 2.0)]),
    (:js_dot_part_matrix, "_rk_at_exp", [(DOTTED_M, 3.0)]),
    (:js_dot_part_sum, "_rk_at_exp", [([-1.5, 0.0, 2.0], 3.0)]),
]

@kernel js_weighted_residual(x::Vector{Float64}, w::Vector{Float64}, y::Vector{Float64},
                             a::Float64, b::Float64, sigma::Float64) = begin
    mu = muladd.(b, x, a)
    scales = sigma .* w
    cells = plate(y, mu, scales) do yi, mi, si
        si > 0 ? -log(si) - 0.5 * ((yi - mi) / si)^2 : -Inf
    end
    total::Float64 = sum(cells)
    return total
end

@kernel js_weighted(x, scale, weights) = begin
    y = scale .* x .+ weights
    total = sum(y)
    return y
end
const SCALE = 2.0
const WEIGHTS = [0.5, -1.0, 3.0]
const BOUND = (; scale = SCALE, weights = WEIGHTS)
const WEIGHTED = prepare(js_weighted; have = (:x, :scale, :weights), want = :y, bound = BOUND)
const WEIGHTED_PAIR = prepare(js_weighted; have = (:x, :scale, :weights), want = (:y, :total), bound = BOUND)
const WEIGHTED_SHAPED = prepare(js_weighted; have = (:x, :scale, :weights),
                                want = (values = :y, total = :total), bound = BOUND)
const WEIGHTED_EXEMPLAR = prepare(js_weighted; have = (:x, :scale, :weights), want = :total,
                                  bound = BOUND, exemplars = ([1.0, 2.0, 3.0],))

# A bound matrix is a frozen module constant of frozen rows (snag
# js-source-stack-1e1692d1), as a bound vector is.
@kernel js_projected(x, basis) = begin
    y = basis * x
    return y
end
const BASIS = [1.0 0.5; -2.0 0.25; 0.0 3.0]
const PROJECTED = prepare(js_projected; have = (:x, :basis), want = :y, bound = (; basis = BASIS))

# A recipe calling the prepared kernel, twice with the same argument types.
@kernel js_calls_prepared(x, shift) = begin
    y = WEIGHTED(x)
    z = WEIGHTED(x .+ shift) .- y
    return z
end

# An input check (`input_check!`, a function bound to a global name) runs at
# the module function's entry, as at the native kernel's.
function js_check_three(x)
    length(x) == 3 || throw(DimensionMismatch("x needs 3 entries, " * "got $(length(x))"))
    return nothing
end
@kernel js_checked(x) = begin
    y = [v for v in x] .* 2.0
    return y
end
ReactiveKernels.input_check!(js_checked, :x, js_check_three, :x)

# A called kernel checks what each call gives it.
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "fixtures", "called_input_checks.jl"))

# An immutable exception is still a JuliaError. Its inner constructor can
# use Julia message formatting that the record translator doesn't support.
struct WindowSizeError <: Exception
    message::String
    WindowSizeError(message::AbstractString) = new(String(message))
end

function js_check_size(x, n)
    length(x) == n || throw(WindowSizeError("expected $n entries, got $(length(x))"))
    nothing
end
@kernel js_bound_window(x, n, window, settings) = begin
    selected = view(x, window)
    y = plate(selected) do value
        settings.gain * value + settings.offset
    end
    return y
end
ReactiveKernels.input_check!(js_bound_window, :x, js_check_size, :x, :n)

# One bound count selects an arm. In the other one a placeholder stands for what preparation
# would compute, for rows an empty array.
@kernel js_bound_arm(x::Vector{Float64}, n::Int) = begin
    rows = n > 0 ? x .* exp.([0.1 * n, 0.2 * n, 0.3 * n]) : x .+ 1.0
    scale = n >= 0 ? x[1] * log(n + 2.0) : -x[1]
    return (rows, scale)
end

# Vector literals and concatenation (RKPPL's affine coefficients are `vcat([e])`).
@kernel js_literals(x, a, b) = begin
    v = vcat([a, b], x, a)
    return v
end

const CASES = [([1.0, 2.0, 3.0],), ([1.0],), ([1.0, 2.0],), (Float64[],), ([NaN, Inf, -0.0],)]

agree(a::Real, b::Real) = (isnan(a) && isnan(b)) || isapprox(a, b; rtol = 1e-12, atol = 1e-15)
agree(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(agree.(a, b))
agree(a::AbstractMatrix, b::AbstractMatrix) = size(a) == size(b) && all(agree.(a, b))
agree(a::Tuple, b::Tuple) = length(a) == length(b) && all(agree.(a, b))
agree(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && agree(Tuple(a), Tuple(b))
agree(a, b) = false

# Each case's outcome in Node against the native kernel: the same value and
# type, or the same Julia exception type.
function check_against(native, source, entry, cases)
    for vectors in (:array, :float64array)
        for (c, r) in zip(cases, ReactiveKernels.js_run(source, entry, cases; vectors))
            expected = try
                native(c...)
            catch e
                e
            end
            @test !r.inputs_mutated
            if expected isa Exception
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing
                r.error === nothing || continue
                @test typeof(r.value) == typeof(expected)
                @test agree(expected, r.value)
            end
        end
    end
end

@testset "js_source of prepared kernels" begin
    @testset "generated helper locals keep distinct bindings on repeated emission" begin
        kernel = prepare(js_generated_locals)
        source = ReactiveKernels.js_source(kernel; types = (Float64,))
        @test ReactiveKernels.js_source(kernel; types = (Float64,)) == source
        NODE && check_against(kernel, source, :kernel, [(-3.0,), (0.0,), (1.5,)])
    end

    @testset "export uses the rewrite setting of each prepared kernel" begin
        for (k, simplify) in ((LITERAL, false), (STABLE, true))
            @test k(800.0, 1.0) == (simplify ? 801.0 : Inf)
            flat = ReactiveKernels._with_simplify(!simplify) do
                ReactiveKernels.js_source(k)
            end
            NODE && check_against(k, flat, :kernel, [(800.0, 1.0), (2.0, 0.0)])
            for shift in (1.0, 2.0)
                shaped = prepare(js_log_exp; want = (result = :y,), bound = (; shift), simplify)
                source = ReactiveKernels._with_simplify(!simplify) do
                    ReactiveKernels.js_source(shaped)
                end
                NODE && check_against(shaped, source, :kernel, [(800.0,), (2.0,)])
            end
        end
        native = prepare(js_calls_both)
        @test native(800.0) == (Inf, 801.0)
        source = ReactiveKernels.js_source(js_calls_both)
        NODE ? check_against(native, source, :kernel, [(800.0,), (2.0,)]) : @test_skip "no node on the PATH"
    end

    @testset "a dotted stable form: $name, simplify = $simplify" for (name, helper, cases) in DOTTED,
                                                                     simplify in (true, false)
        native = prepare(getfield(@__MODULE__, name); want = :y, simplify)
        # The default program computes the stable form, and so does its module.
        code = string(ReactiveKernels.code_expr(native))
        @test occursin(Regex(helper * "\\b"), code) == simplify
        source = ReactiveKernels.js_source(native)
        NODE ? check_against(native, source, :kernel, cases) : @test_skip "no node on the PATH"
    end

    @testset "a division in a branch of a loop: $name" for (name, factor) in (
            (:js_branch_div, "_rk_finite_half_scale"), (:js_branch_div_unit, "_rk_unit_finite_half_scale"))
        native = prepare(getfield(@__MODULE__, name); want = :y)
        @test occursin(Regex("\\b" * factor * "\\b"), string(ReactiveKernels.code_expr(native)))
        source = ReactiveKernels.js_source(native)
        cases = [(u, x) for u in (-1500.0, -740.0, -1.5, 0.3, 720.0, NaN) for x in ([0.5, -0.25, 1.5], [-1.0], Float64[])]
        NODE ? check_against(native, source, :kernel, cases) : @test_skip "no node on the PATH"
    end

    @testset "a written logistic whose operand's type the recipe does not tell" begin
        native = prepare(js_dot_written_minus_unknown; want = :y)
        @test native([-20.0]) == [-40.0]        # `-Inf` as written
        source = ReactiveKernels.js_source(js_dot_written_minus_unknown; name = :kernel, want = :y)
        NODE ? check_against(native, source, :kernel, [(DOTTED_X,), ([-20.0],)]) : @test_skip "no node on the PATH"
        # Julia has no minus for a tuple, and the module does not get one.
        for kernel in (js_written_minus_tuple, js_logistic_minus_tuple)
            @test_throws MethodError prepare(kernel; want = :y)(0.5, 1.0)
            @test_throws "no `-` of a tuple" ReactiveKernels.js_source(kernel; want = :y)
        end
    end

    @testset "a prepared kernel's module holds its bound data" begin
        source = ReactiveKernels.js_source(WEIGHTED; types = (; x = V), name = :weighted)
        @test occursin("export function weighted(x)", source)
        # Bound arrays and numbers are data stored outside the executable body.
        @test occursin("const _rk_bound_weights = Object.freeze([0.5, -1.0, 3.0]);", source)
        @test occursin("const _rk_bound_scale = 2.0;", source)
        @test occursin("export const INPUTS = [{ name: \"x\", type: \"Vector{Float64}\" }];", source)
        if NODE
            check_against(WEIGHTED, source, :weighted, CASES)
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "a bound matrix is a frozen module constant" begin
        source = ReactiveKernels.js_source(PROJECTED; types = (; x = V), name = :projected)
        @test occursin("const _rk_bound_basis = Object.freeze([Object.freeze([1.0, 0.5]), " *
                       "Object.freeze([-2.0, 0.25]), Object.freeze([0.0, 3.0])]);", source)
        if NODE
            check_against(PROJECTED, source, :projected, [([1.0, 2.0],), ([1.0],), (Float64[],)])
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "tuple and shaped WANTs return as the kernel does" begin
        pair = ReactiveKernels.js_source(WEIGHTED_PAIR; types = (; x = V), name = :pair)
        shaped = ReactiveKernels.js_source(WEIGHTED_SHAPED; types = (; x = V), name = :shaped)
        @test occursin("export const RETURNS = { \"values\": \"y\", \"total\": \"total\" };", shaped)
        if NODE
            check_against(WEIGHTED_PAIR, pair, :pair, CASES)
            check_against(WEIGHTED_SHAPED, shaped, :shaped, CASES)
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "the exemplar types are the default types" begin
        source = ReactiveKernels.js_source(WEIGHTED_EXEMPLAR; name = :exemplar)
        @test occursin("type: \"Vector{Float64}\"", source)
        NODE ? check_against(WEIGHTED_EXEMPLAR, source, :exemplar, CASES) : @test_skip "no node on the PATH"
        # without exemplars, an abstract HAVE type needs `types`
        @test_throws ArgumentError ReactiveKernels.js_source(WEIGHTED)
    end

    @testset "prepared least squares emits its authored rows" begin
        for weights in (repeat([0.5, 1.5], 30), [0.0; ones(59)])
            bound = (; x = sin.(1:60), w = weights, y = cos.(1:60))
            kernel = prepare(js_weighted_residual; bound)
            # A zero scale leaves no usable fit: that binding binds none and
            # is the authored plate alone.
            @test any(s -> s isa ReactiveKernels._LSWeightedStatistics, kernel.constants) ==
                all(>(0), weights)
            source = ReactiveKernels.js_source(kernel; types = (Float64, Float64, Float64), name = :residual)
            if NODE
                check_against(kernel, source, :residual, [(0.2, 0.5, 0.8), (0.1, -0.1, 0.0)])
            else
                @test_skip "no node on the PATH"
            end
        end
    end

    @testset "an input check runs in the module" begin
        source = ReactiveKernels.js_source(js_checked; have = (:x,), want = :y, types = (; x = V), name = :checked)
        @test occursin("js_check_three(x);", source)
        if NODE
            native = prepare(js_checked; have = (:x,), want = :y)
            check_against(native, source, :checked, CASES)
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "every call of a kernel runs its input checks" begin
        (; X, n, ts) = CalledInputChecks.data
        for (name, (spec, _)) in pairs(CalledInputChecks.kernels)
            source = ReactiveKernels.js_source(spec; want = :y, name)
            NODE || continue
            cases = [(X, n, ts), (X, n + 6, ts), ([X; 4.0], n, ts)]
            name === :straight || push!(cases, (X, n + 6, Float64[]))
            @testset "$name" begin
                check_against(prepare(spec; want = :y), source, name, cases)
            end
        end
        NODE || @test_skip "no node on the PATH"
    end

    @testset "vector literals and concatenation" begin
        source = ReactiveKernels.js_source(js_literals; have = (:x, :a, :b), want = :v,
                                           types = (; x = V, a = Float64, b = Float64), name = :literals)
        if NODE
            native = prepare(js_literals; have = (:x, :a, :b), want = :v)
            check_against(native, source, :literals, [([1.0, 2.0], 0.5, -1.0), (Float64[], 3.0, 4.0)])
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "a recipe calling a prepared kernel" begin
        source = ReactiveKernels.js_source(js_calls_prepared; have = (:x, :shift), want = :z,
                                           types = (; x = V, shift = Float64), name = :calls)
        # one function for the kernel, called twice; its data emitted once
        @test count("function _rk_prepared_y(x) {", source) == 1
        @test count("_rk_prepared_y(", source) == 3
        @test count("Object.freeze(", source) == 1
        if NODE
            native = prepare(js_calls_prepared; have = (:x, :shift), want = :z)
            check_against(native, source, :calls, [(c[1], 0.5) for c in CASES])
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "a bound count that selects an arm" begin
        for n in (3, -1)
            native = prepare(js_bound_arm; bound = (; n))
            source = ReactiveKernels.js_source(native; name = :arms)
            NODE ? check_against(native, source, :arms, [([1.0, 2.0, 3.0],), ([-0.5, 0.0, 2.0],)]) :
                @test_skip "no node on the PATH"
        end
    end

    @testset "bound sizes, ranges and record numbers stay in data storage" begin
        sources = String[]
        for (n, window, gain, offset) in ((0, 1:0, 0.5, -1.0), (3, 1:3, 2.0, 0.1), (17, 2:16, -0.5, 7.0))
            native = prepare(js_bound_window; have = (:x, :n, :window, :settings), want = :y,
                bound = (; n, window, settings = (; gain, offset)))
            source = ReactiveKernels.js_source(native; types = (; x = V), name = :windowed)
            push!(sources, source)
            @test_throws WindowSizeError native(ones(n + 1))
            cases = [(collect(1.0:n),), (ones(n + 1),)]
            n > 0 && push!(cases, (ones(n - 1),))
            NODE && check_against(native, source, :windowed, cases)
        end
        bodies = [replace(source, r"(?m)^const _rk_bound_.*\n\n" => "") for source in sources]
        # Fresh kernel closure arguments have fresh names, independent of data.
        # Compare their executable structure up to that alpha-renaming only.
        bodies = map(bodies) do body
            names = Dict{String,String}()
            replace(body, r"\bargument_\d+\b" => name -> get!(names, name) do
                "argument_local_$(length(names))"
            end)
        end
        @test all(==(first(bodies)), bodies)
        @test count("for (let ", first(bodies)) >= 1
    end
end

end
