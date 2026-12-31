module TestJSUnassignedLocals

using ReactiveKernels
import ReactiveKernelsJS
using Test

# A local that the path taken has not assigned has no value: Julia throws
# `UndefVarError` where it is read, and so does the module. It read the value of
# the arm that did not run, or `undefined` (todo `03kumsm`).

one_arm(x) = (if x < 0; b = 1.0; end; b + x)
function two_reads(x); if x < 0; b = 1.0; end; b + b * x; end
function no_final_else(x); if x < 0; b = 1.0; elseif x > 5; b = 2.0; end; b; end
function tuple_of_an_arm(x); if x < 0; t = (x, 2x); end; t[1] + t[2]; end
function vector_of_an_arm(x, q); if x < 0; w = 2 .* q; end; sum(w); end
function function_of_an_arm(x, q); if x < 0; f = y -> y + x; end; sum(map(f, q)); end
function test_of_an_arm(x); if x < 0; c = x < -0.2; end; if c; return 1.0; end; 2.0; end
function after_a_for(q); local b; for v in q; b = v; end; b; end
function after_a_while(x); local b; while x > 1; b = x; x -= 1; end; b; end
function each_pass(q)
    s = 0.0
    for v in q
        local b
        if v > 0; b = v; end
        s += b
    end
    s
end
of_a_cell(v) = (if v > 0; b = v; end; b + 1.0)

# Read only where it has a value.
function same_condition(x, y); if x > 0; b = 2x; end; s = y + 1; x > 0 ? b + s : s; end
function both_arms(x); local b; if x < 0; b = 1.0; else; b = 2.0; end; b + x; end
function returning_arm(x); if x < 0; return -1.0; else; b = x; end; b; end
function throwing_arm(x); if x < 0; throw(DomainError(x)); else; b = x; end; b; end
function assigned_again(q); local b; for v in q; b = v; end; b = 1.0; b; end
function asked(x); if x < 0; b = 1.0; end; @isdefined(b) ? b : -5.0; end
function asked_before(x); local b; d = @isdefined(b); b = x; d ? -1.0 : b; end
function asked_each_pass(q)
    n = 0
    for v in q
        local b
        if v > 0; b = v; end
        n += @isdefined(b)
    end
    n
end

@kernel k_one_arm(x::Float64) = begin y = one_arm(x) end
@kernel k_two_reads(x::Float64) = begin y = two_reads(x) end
@kernel k_no_final_else(x::Float64) = begin y = no_final_else(x) end
@kernel k_tuple(x::Float64) = begin y = tuple_of_an_arm(x) end
@kernel k_vector(x::Float64, q::Vector{Float64}) = begin y = vector_of_an_arm(x, q) end
@kernel k_function(x::Float64, q::Vector{Float64}) = begin y = function_of_an_arm(x, q) end
@kernel k_test(x::Float64) = begin y = test_of_an_arm(x) end
@kernel k_for(q::Vector{Float64}) = begin y = after_a_for(q) end
@kernel k_while(x::Float64) = begin y = after_a_while(x) end
@kernel k_each_pass(q::Vector{Float64}) = begin y = each_pass(q) end
@kernel k_same_condition(x::Float64, z::Float64) = begin y = same_condition(x, z) end
@kernel k_both_arms(x::Float64) = begin y = both_arms(x) end
@kernel k_returning(x::Float64) = begin y = returning_arm(x) end
@kernel k_throwing(x::Float64) = begin y = throwing_arm(x) end
@kernel k_again(q::Vector{Float64}) = begin y = assigned_again(q) end
@kernel k_asked(x::Float64) = begin y = asked(x) end
@kernel k_asked_before(x::Float64) = begin y = asked_before(x) end
@kernel k_asked_each_pass(q::Vector{Float64}) = begin y = asked_each_pass(q) end
# In the kernel itself, a plate and a comprehension.
@kernel k_recipe(x::Float64) = begin y::Float64 = begin local a; if x < 0; a = 1.0; end; a + x end end
@kernel k_recipe_loop(q::Vector{Float64}) = begin
    y::Float64 = begin local a; for i in eachindex(q); a = q[i]; end; a + 1 end
end
@kernel k_recipe_let(x::Float64) = begin y::Float64 = let b; if x < 0; b = 1.0; end; b + x end end
@kernel k_recipe_asked(x::Float64) = begin y::Float64 = begin local b; d = @isdefined(b); b = x; b + d end end
@kernel k_plate(q::Vector{Float64}) = begin
    y = plate(q) do v
        c = of_a_cell(v)
        c
    end
end
@kernel k_comprehension(q::Vector{Float64}) = begin y = [begin local b; if v > 0; b = v; end; b end for v in q] end

const X = ((-0.5,), (0.5,), (3.0,), (6.0,))
const Q = ((Float64[],), ([1.0, 2.0, 3.0],), ([2.0, -1.0, 4.0],))
const XQ = ((-0.5, [1.0, 2.0]), (0.5, [1.0, 2.0]))
const KERNELS = [
    :k_one_arm => (k_one_arm, X), :k_two_reads => (k_two_reads, X), :k_no_final_else => (k_no_final_else, X),
    :k_tuple => (k_tuple, X), :k_vector => (k_vector, XQ), :k_function => (k_function, XQ), :k_test => (k_test, X),
    :k_for => (k_for, Q), :k_while => (k_while, X), :k_each_pass => (k_each_pass, Q),
    :k_recipe => (k_recipe, X), :k_recipe_loop => (k_recipe_loop, Q), :k_recipe_let => (k_recipe_let, X),
    :k_recipe_asked => (k_recipe_asked, X),
    :k_plate => (k_plate, Q), :k_comprehension => (k_comprehension, Q),
    :k_same_condition => (k_same_condition, ((-1.0, 0.25), (1.0, 0.25))), :k_both_arms => (k_both_arms, X),
    :k_returning => (k_returning, X), :k_throwing => (k_throwing, X), :k_again => (k_again, Q),
    :k_asked => (k_asked, X), :k_asked_before => (k_asked_before, X), :k_asked_each_pass => (k_asked_each_pass, Q)]
# The module tests no local of these: every path assigns it before the read.
const UNCHECKED = (:k_both_arms, :k_recipe_asked, :k_returning, :k_throwing, :k_again, :k_asked_before, :k_asked_each_pass)
# These are tested, and their local has a value wherever it is read.
const PASSING = (:k_same_condition, :k_asked)

const NODE = ReactiveKernelsJS.default_node() !== nothing
native(k, xs) = try
    k(xs...)
catch e
    nameof(typeof(e))
end

@testset "a local without a value" begin
@testset "$name" for (name, (spec, inputs)) in KERNELS
    source = ReactiveKernels.js_source(spec; want = :y, name = :kernel)
    @test occursin("\"UndefVarError\"", source) == !(name in UNCHECKED)
    k = prepare(spec; want = :y)
    expected = Any[native(k, xs) for xs in inputs]
    # Julia throws for one of the inputs, or the case shows nothing.
    @test (:UndefVarError in expected) == !(name in UNCHECKED || name in PASSING)
    if NODE
        for (r, e) in zip(ReactiveKernels.js_run(source, :kernel, collect(inputs)), expected)
            if e isa Symbol
                @test r.error == string(e)
            else
                @test r.error === nothing && r.value == e
            end
        end
    else
        @test_skip "no node on the PATH"
    end
end
end

# A read that no assignment comes before is still refused.
@kernel never_assigned(x::Float64) = begin y::Float64 = let a; a + x end end
@test_throws "may be read before it is assigned" ReactiveKernels.js_source(never_assigned; want = :y)

end
