module JAXUnassignedLocalTests
# In Julia `let a` and `local a` make a variable without a value, whatever the scopes around
# it call `a`, and so does an assignment further down in a function, a `let`, a loop or a
# comprehension. A read that comes first throws UndefVarError. The module read the outer `a`,
# or the global of that name, and gave a number. `jax_source` refuses such a read and names the
# variable. It translates each program that Julia runs whatever the data are.
#
# Each program is checked on the device and in `prepare_data`.

using ReactiveKernels, Test
include("jax_python.jl")

const outside = 4.0
const REFUSED, PROGRAMS = Any[], Any[]

# `x` has two entries or more, and `a` or `outside` is the variable that has no value.
macro programs(list, block)
    definitions = Any[]
    for ex in block.args
        ex isa LineNumberNode && continue
        name, body = ex.args
        push!(definitions, :(@traceable $name(x) = $body), :(push!($list, $(QuoteNode(name)))))
    end
    esc(Expr(:block, definitions...))
end

@programs REFUSED begin
    # The reported programs, as helpers. As recipes they are below.
    bare_let = begin a = 3 * x[1]; let a; a + 1; end end
    bare_local = begin a = 3 * x[1]; let; local a; a + 1; end end
    # The declaration is about the whole scope, also above it.
    declared_below = begin a = 3 * x[1]; let; b = a; local a = 2.0; a + b; end end
    second_binding = begin a = 3 * x[1]; let a, b = a; b + 1; end end
    updated = begin a = 3 * x[1]; let a; a += 1; a; end end
    in_a_function = begin a = 3 * x[1]; let a; f = y -> a * y; f(x[1]); end end
    in_an_element = begin a = 3 * x[1]; let a; sum([a * v for v in x]); end end
    of_an_element = begin a = 3 * x[1]; sum([begin local a; a * v; end for v in x]) end
    # One pass does not see the `a` of the pass before it.
    each_for_step = begin a = 3 * x[1]; s = 0.0; for i in 1:2; local a; s += a; a = x[i]; end; s end
    each_while_step = begin a = 3 * x[1]; s = 0.0; i = 1; while i <= 2; local a; s += a; a = x[i]; i += 1; end; s end
    each_row = begin a = 3 * x[1]; y = zeros(length(x)); for i in 1:length(x); local a; y[i] = a + x[i]; end; sum(y) end
    # A loop that may take no step.
    after_a_for = begin a = 3 * x[1]; let a; for i in eachindex(x); a = x[i]; end; a; end end
    after_a_while = begin a = 3 * x[1]; let a; i = 0; while i < length(x); i += 1; a = x[i]; end; a; end end
    # A global of the same name is another variable, with or without a declaration.
    global_let = let outside; outside + x[1]; end
    global_local = begin local outside; outside * x[1] end
    global_assigned_below = begin y = outside * x[1]; outside = 2.0; y + outside end
    global_in_a_let = let; b = outside; outside = 2.0; b + outside * x[1]; end
    global_in_a_loop = begin s = 0.0; for i in 1:2; s += outside; outside = x[i]; end; s end
    global_function = begin exp = exp(x[1]); exp end
end
variable(name) = startswith(String(name), "global_function") ? "exp" : startswith(String(name), "global") ? "outside" : "a"

@programs PROGRAMS begin
    assigned_let = begin a = 3 * x[1]; let a; a = 7.0; a; end; a end
    assigned_local = begin a = 3 * x[1]; let; local a; a = 7.0; a; end; a end
    both_values = begin a = 3 * x[1]; b = let a; a = 7.0; a; end; a + b end
    both_arms = begin a = 3 * x[1]; let a; if x[1] > 0; a = 1.0; else; a = 2.0; end; a + x[2]; end end
    an_arm_with_a_let = begin a = 3 * x[1]; let a; if x[1] < 0; a = 1.0; else; let t = 2.0; a = t; end; end; a + x[2]; end end
    a_throwing_arm = begin a = 3 * x[1]; let a; if x[1] > 0; a = 1.0; else; throw(DomainError(x[1])); end; a + x[2]; end end
    of_a_tuple = begin a = 3 * x[1]; let a, b; a, b = x[1], x[2]; a + 2 * b; end end
    from_an_inner_let = begin local b; let; b = x[2]; end; b + x[1] end
    never_read = begin a = 3 * x[1]; let a; x[2]; end + a end
    # `local` in the scope that has the value already changes nothing.
    same_scope = begin a = 3 * x[1]; local a; a + 1 end
    same_let = let a = x[1]; local a; a + 1; end
    loop_variable = begin s = 0.0; for i in 1:2; local i; s += i * x[i]; end; s end
    each_step = begin a = 3 * x[1]; s = 0.0; for i in 1:2; local a; a = x[i]; s += a; end; s + a end
    each_element = begin a = 3 * x[1]; sum([begin local a; a = 2 * v; a * v; end for v in x]) + a end
    # A range with literal ends takes its first step.
    after_literal_steps = let a; for i in 1:2; a = x[i]; end; a + x[1]; end
    after_one_step = let a; for i in 2:2; a = x[i]; end; a + x[1]; end
    after_nested_steps = let a; for i in 1:2, j in 1:2; a = x[i] * j; end; a + x[1]; end
    after_array_steps = let a; for i in 1:3; a = x .* i; end; sum(a); end
    # The function is called once `a` has its value.
    function_before = begin a = 3 * x[1]; let a; f = y -> a * y; a = 2.0; f(x[1]); end end
    # Outside its scope the name is the global again.
    global_after_let = begin b = let outside; outside = x[1]; outside; end; b + outside end
    global_after_loop = begin s = 0.0; for i in 1:2; local outside; outside = x[i]; s += outside; end; s + outside end
    global_in_the_test = begin s = x[1]; while s < outside; outside = 5.0; s += outside; end; s end
end

# The reported kernels.
@kernel recipe_let(q::Vector{Float64}) = begin
    total::Float64 = begin a = 3 * q[1]; let a; a + 1; end end
end
@kernel recipe_local(q::Vector{Float64}) = begin
    total::Float64 = begin a = 3 * q[1]; let; local a; a + 1; end end
end
@kernel recipe_assigned_let(q::Vector{Float64}) = begin
    total::Float64 = begin a = 3 * q[1]; let a; a = 7.0; a; end; a end
end
@kernel recipe_assigned_local(q::Vector{Float64}) = begin
    total::Float64 = begin a = 3 * q[1]; let; local a; a = 7.0; a; end; a end
end
# Assigned in one arm. On the device a branch carries what both arms leave.
@kernel one_arm(q::Vector{Float64}) = begin
    total::Float64 = begin a = 3 * q[1]; let a; if q[1] > 0; a = 1.0; end; a + q[2]; end end
end

for name in [REFUSED; PROGRAMS]
    @eval @kernel $(Symbol(name, :_device))(q::Vector{Float64}) = begin
        total::Float64 = $name(q)
        return total
    end
    @eval @kernel $(Symbol(name, :_host))(s::Float64, q::Vector{Float64}) = begin
        held::Float64 = $name(q)
        total::Float64 = s * held
        return total
    end
end
kernel_of(name, place) = getglobal(@__MODULE__, Symbol(name, place))
const X = [0.5, -1.0]

function refusal(k; kw...)
    try
        jax_source(k; want = :total, kw...)
        ""
    catch e
        e isa JAXEmissionError || rethrow()
        e.message
    end
end

@testset "$name is refused, as Julia throws" for name in REFUSED
    device, host = kernel_of(name, :_device), kernel_of(name, :_host)
    # Two loops only throw where they take no step.
    q = name in (:after_a_for, :after_a_while) ? nothing : X
    q === nothing || @test_throws UndefVarError prepare(device; want = :total)(q)
    @test occursin("`$(variable(name))`", refusal(device; have = (:q,)))
    @test occursin("`$(variable(name))`", refusal(host; have = (:s, :q), data = (:q,)))
end

@testset "the reported kernels" begin
    for k in (recipe_let, recipe_local)
        @test_throws UndefVarError prepare(k; want = :total)(X)
        @test occursin("`a` may be read before it is assigned", refusal(k; have = (:q,)))
    end
    @test occursin("`a` is assigned on only some paths", refusal(one_arm; have = (:q,)))
    for k in (recipe_assigned_let, recipe_assigned_local)
        @test prepare(k; want = :total)(X) == 1.5
        @test refusal(k; have = (:q,)) == ""
    end
end

const CASES = NamedTuple[]
case(name, kernel, args; have, data = (), grad = true) =
    push!(CASES, (; name, kernel, args, have, data, want = :total, grad))
for name in PROGRAMS
    # JAX has no gradient of a `while` loop.
    case("$name", kernel_of(name, :_device), (X,); have = (:q,), grad = name !== :global_in_the_test)
    case("$name in prepare_data", kernel_of(name, :_host), (2.0, X); have = (:s, :q), data = (:q,))
end
case("the reported `let a`", recipe_assigned_let, (X,); have = (:q,))
case("the reported `local a`", recipe_assigned_local, (X,); have = (:q,))
@testset "a local with a value where it is read" begin
    rk_jax_test_cases(CASES)
end

end
