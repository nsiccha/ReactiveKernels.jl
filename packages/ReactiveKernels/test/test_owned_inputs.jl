# A kernel is a formula (CONTRIBUTING.md, "Pure kernels and generated writes"): preparation
# refuses a call that writes into what the kernel was given or another statement computed, and
# says how to pass a copy. A call may write into an array made for it.
module OwnedInputs

using Test
using ReactiveKernels
using ReactiveKernels.Procedures
using LinearAlgebra: LinearAlgebra, mul!
using Random: MersenneTwister, randn!
import MutatingFunctions

const V = Vector{Float64}
const FORMS = (("prepare", prepare), ("prepare_nonallocating", prepare_nonallocating))

@traceable function bump(x, v)
    x[1] = x[1] + v
    sum(x)
end
@traceable outer(x) = bump(x, 100.0) + 1.0
@traceable function through_view(x)
    part = view(x, 2:3)
    part .= 0.0
    sum(x)
end
@traceable sorts(x) = sort!(x)[1]
@traceable bump_row(rows) = bump(rows[1], 100.0)
@traceable each_bumped(rows) = sum(map(r -> bump(r, 1.0), rows))
@traceable with_keyword(v; into) = bump(into, v)
struct Holder
    x::V
    n::Int
end
@traceable bump_field(r) = bump(r.x, 100.0)
# Without a recorded source: the name says that the first argument is written into.
cleared!(x) = (x[1] = 0.0; sum(x))
@traceable calls_cleared(x) = cleared!(x)
fill_product!(y, A, x) = (for i in eachindex(y); y[i] = sum(A[i, j] * x[j] for j in eachindex(x)); end; y)
@traceable product(A, x) = fill_product!(zeros(size(A, 1)), A, x)
# It writes into the later argument, which nothing but a run can tell.
late!(y, x) = (x[1] = 7.0; y[1] = sum(x); y[1])
unread(x) = x .+ 1.0

# Every input is as it was, on two calls, and the calls agree with `expected`.
function keeps(k, expected, inputs...)
    before = deepcopy(inputs)
    one, two = deepcopy(k(inputs...)), deepcopy(k(inputs...))
    same(a, b) = a isa Holder ? a.x == b.x : a == b
    all(map(same, inputs, before)) && one == two == expected
end
refusal(f) = try
    f()
    "nothing refused"
catch err
    # Thrown while the macro runs, it is wrapped.
    err isa LoadError && (err = err.error)
    err isa ArgumentError || rethrow()
    err.msg
end
warm_bytes(k, args...) = (k(args...); k(args...); @allocated k(args...))

# --- what is refused --------------------------------------------------------

@kernel child(x::V) = s = bump(x, 1.0)
# What the message says to write, and the kernel.
const REFUSED = (
    "an input" => "`bump(copy(x), 1.0)`" => @kernel(k_input(x::V) = s = bump(x, 1.0)),
    "one of several calls" => "`bump(copy(x), 1.0)`" => @kernel(k_sum(x::V) = s = sum(x) + bump(x, 1.0) * 2),
    "through another helper" => "`outer(copy(x))`" => @kernel(k_outer(x::V) = s = outer(x)),
    "through a view" => "`through_view(copy(x))`" => @kernel(k_view(x::V) = s = through_view(x)),
    "by Julia's function" => "`sorts(copy(x))`" => @kernel(k_sorts(x::V) = s = sorts(x)),
    "by name" => "`calls_cleared(copy(x))`" => @kernel(k_cleared(x::V) = s = calls_cleared(x)),
    "what another statement computes" => "`bump(copy(y), 1.0)`" => @kernel(k_computed(x::V) = begin
            y::V = 2.0 .* x
            s = bump(y, 1.0)
            t = sum(y)
            return s, t
        end),
    "a list" => "`bump_row(deepcopy(rows))`" => @kernel(k_row(rows::Vector{V}) = s = bump_row(rows)),
    "each entry of a list" => "`each_bumped(deepcopy(rows))`" => @kernel(k_rows(rows::Vector{V}) = s = each_bumped(rows)),
    "a record" => "`bump_field(deepcopy(r))`" => @kernel(k_field(r::Holder) = s = bump_field(r)),
    "a keyword" => "into = copy(x)" => @kernel(k_keyword(x::V) = s = with_keyword(1.0; into = x)),
    "a branch" => "`bump(copy(x), 1.0)`" => @kernel(k_branch(x::V, f::Bool) = s = f ? bump(x, 1.0) : 0.0),
    "a second name" => "`copy(x)`" => @kernel(k_second(x::V) = s = begin b = x; bump(b, 1.0) end),
    "a called kernel" => "copy(" => @kernel(k_child(x::V) = s = child(x) + sum(x)),
    "a plate" => "`bump(copy(xs), vi)`" => @kernel(k_plate(x::V, v::V) = s = plate(v, Ref(x)) do vi, xs
            bump(xs, vi)
        end),
    "a plate's surroundings" => "`bump(copy(x), vi)`" => @kernel(k_around(x::V, v::V) = s = plate(v) do vi
            bump(x, vi)
        end))

@testset "a call that writes into what the kernel was given" begin
    @testset "$what: $name" for (what, (advice, k)) in REFUSED, (name, form) in FORMS
        msg = refusal(() -> form(k))
        @test occursin("writes into", msg) && occursin(advice, msg)
    end
    k = last(last(first(REFUSED)))
    @test occursin("`bump(x, 1.0)` writes into `x`, which the kernel was given", refusal(() -> prepare(k)))
    @test occursin("`y`, which another statement computes", refusal(() -> prepare(k_computed)))
    # Bound data, a batch and a reactive state.
    @test occursin("writes into `x`", refusal(() -> prepare(k; bound = (; x = [1.0, 2.0]))))
    @test occursin("writes into `x`", refusal(() -> prepare_batched(k; batched = (:x,))))
    for form in (prepare_reactive, prepare_reactive_nonallocating)
        @test occursin("writes into `x`", refusal(() -> form(k; have = (:x,), want = (:s,))))
    end
end
# Correct code whose write goes into an array of its own, or where nothing proves that it goes
# into what the kernel was given.
@traceable as_decimals(x) = (b = float(x); b[1] = 0.5; sum(b))
@traceable distinct(x) = (all = Set(x); union!(all, [1.5]); length(all))
@traceable by_blas(A, x) = (y = zeros(2); LinearAlgebra.BLAS.gemv!('N', 1.0, A, x, 0.0, y); sum(y))
@traceable joined_rows(rows) = first(sort!(reduce(vcat, rows)))
@traceable added_rows(rows) = sum(reduce((a, b) -> (a .+= b; a), rows; init = zeros(2)))
@traceable padded(x) = (y = [x; 0.0]; y[1:2] .= 1.0; sum(y))
@traceable in_workspace(x) = (ws = (; buf = similar(x), x); ws.buf .= 2 .* ws.x; sum(ws.buf))
@traceable in_list(x) = (work = [similar(x) for _ in 1:2]; copyto!(work[1], x); work[1][1] = 5.0; sum(work[1]))
@traceable by_keyword(x) = sort!(collect(1:2); by = Base.Fix1(getindex, x))[1]
@traceable picked_view(x, k) = (w = view(zeros(2), k); w[1] = 3.0; sum(w) + k[1])
@traceable own_if_long(x) = (length(x) > 1 ? (x = copy(x)) : error("too short"); x[1] = 0.5; sum(x))
@traceable repeated(A, x) = (y = x; for _ in 1:2; y = A * y end; y ./= 2; sum(y))
@traceable upper(A) = (F = LinearAlgebra.lu(A); U = F.U; U ./= 2; sum(U))
struct Work; buf::V; end
@traceable spread(x::V) = sum(x)
@traceable spread(w::Work) = (w.buf[1] = 0.0; sum(w.buf))
in_buffer(f, x) = f(similar(x))
@traceable filled_buffer(x) = in_buffer(b -> (b .= 1.0; sum(b)), x)
@traceable counted(c, x) = (c[] += 1; sum(x))
@traceable kept_value(d, v) = (d[:a] = v; d[:a])
struct Slope end
(::Slope)(x) = (1.0, 2 .* x)
const slope = Slope()
@traceable of_slope(x) = (g = slope(x)[2]; g[1] = 9.0; sum(g))
const CORRECT = (
    2.5 => ([3, 2],) => @kernel(c_decimals(x::Vector{Int}) = s = as_decimals(x)),
    3 => ([3.0, 2.0],) => @kernel(c_distinct(x::V) = s = distinct(x)),
    18.0 => ([1.0 2.0; 3.0 4.0], [3.0, 1.0]) => @kernel(c_blas(A::Matrix{Float64}, x::V) = s = by_blas(A, x)),
    1.0 => ([[3.0, 1.0], [2.0, 4.0]],) => @kernel(c_joined(rows::Vector{V}) = s = joined_rows(rows)),
    10.0 => ([[3.0, 1.0], [2.0, 4.0]],) => @kernel(c_added(rows::Vector{V}) = s = added_rows(rows)),
    2.0 => ([3.0, 2.0],) => @kernel(c_padded(x::V) = s = padded(x)),
    10.0 => ([3.0, 2.0],) => @kernel(c_workspace(x::V) = s = in_workspace(x)),
    7.0 => ([3.0, 2.0],) => @kernel(c_list(x::V) = s = in_list(x)),
    2 => ([3.0, 2.0],) => @kernel(c_keyword(x::V) = s = by_keyword(x)),
    5.0 => ([3.0, 2.0], [2, 1]) => @kernel(c_picked(x::V, k::Vector{Int}) = s = picked_view(x, k)),
    5.0 => ([3.0, 2.0],) => @kernel(c_method(x::V) = s = spread(x)),
    2.0 => ([3.0, 2.0],) => @kernel(c_buffer(x::V) = s = filled_buffer(x)),
    13.0 => ([3.0, 2.0],) => @kernel(c_object(x::V) = s = of_slope(x)),
    2.0 => ([3.0, 2.0],) => @kernel(c_untyped(x) = s = padded(x)),
    2.5 => ([3.0, 2.0],) => @kernel(c_arms(x::V) = s = own_if_long(x)),
    10.0 => ([2.0 0.0; 0.0 2.0], [3.0, 2.0]) => @kernel(c_repeated(A::Matrix{Float64}, x::V) = s = repeated(A, x)),
    2.0 => ([2.0 0.0; 0.0 2.0],) => @kernel(c_upper(A::Matrix{Float64}) = s = upper(A)),
    0.0 => ([0.0, 2.0],) => @kernel(c_own_view(x::V) = begin; b::V = x .* 2; c::Matrix{Float64} = reshape(b, 1, :); s = bump(c, -4.0); end),
    13.0 => ([3.0, 2.0], [1.0, 2.0]) => @kernel(c_row(x::V, v::V) = s = sum(plate(v, Ref(x)) do vi, xs; bump(view(copy(xs), 1:2), vi) end)))
@testset "correct code is not refused: $value" for (value, (args, k)) in CORRECT
    given = deepcopy(args)
    for f in (prepare(k), prepare_nonallocating(k, args...)), _ in 1:2
        @test f(args...) == value
        @test args == given
    end
end
@testset "a count that an input holds" begin
    k = @kernel count_up(c::Base.RefValue{Int}, x::V) = s = counted(c, x)
    l = @kernel count_up_untyped(c, x::V) = s = counted(c, x)
    for kernel in (k, l)
        c = Ref(0); f = prepare(kernel)
        @test f(c, [3.0, 2.0]) == f(c, [3.0, 2.0]) == 5.0 && c[] == 2
    end
    # A dictionary is no array, here or in the row of a plate.
    d = Dict(:a => 1.0)
    @test prepare(@kernel keep_value(d, v::Float64) = s = kept_value(d, v))(d, 2.0) == 2.0 && d[:a] == 2.0
    @test prepare(@kernel keep_values(d::Dict{Symbol,Float64}, x::V) = s = sum(plate(x, Ref(d)) do v, e; kept_value(e, v) end))(d, [3.0, 4.0]) == 7.0
end

@testset "a default, a scan or a deferred plate is refused where it is defined" begin
    @test occursin("`bump(copy(xs), vi)`", refusal(() -> @eval @kernel d0(x::V, v::V) = s = scan(v, Ref(x); init = 0.0) do carry, vi, xs
        next = carry + bump(xs, vi)
        (next, next)
    end))
    @test occursin("`bump(copy(x), 1.0)`", refusal(() -> @eval @kernel d1(x::V, s::Float64 = bump(x, 1.0)) = t = s + sum(x)))
    @test occursin("`bump(copy(x), vi)`", refusal(() -> @eval @kernel d2(x::V, v::V, f::Bool) =
        s = f ? sum(plate(v) do vi; bump(x, vi) end) : 0.0))
end

# --- what is allowed --------------------------------------------------------

@kernel copied(x::V) = s = bump(copy(x), 1.0)
@kernel copied_twice(x::V) = begin
    s = bump(copy(x), 1.0)
    t = bump(copy(x), 2.0)
    return s, t
end
@kernel copied_first(x::V) = s = begin b = copy(x); bump(b, 1.0) end
@kernel made_before(x::V) = begin
    c::V = 2.0 .* x
    s = bump(c, 1.0)
    return s
end
@kernel sorted_copy(x::V) = y::V = sort!(copy(x))
@kernel julias_product(A::Matrix{Float64}, x::V) = y::V = mul!(zeros(size(A, 1)), A, x)
@kernel own_product(A::Matrix{Float64}, x::V) = y::V = fill_product!(zeros(size(A, 1)), A, x)
@kernel helped_product(A::Matrix{Float64}, x::V) = y::V = product(A, x)
@kernel of_unread(x::V) = s = bump(unread(x), 1.0)
@kernel copied_list(rows::Vector{V}) = s = bump_row(deepcopy(rows))
@kernel copied_in_branch(x::V, f::Bool) = s = f ? bump(copy(x), 1.0) : 0.0
@kernel copied_cell(x::V, v::V) = y = plate(v, Ref(x)) do vi, xs
    bump(copy(xs), vi)
end
@kernel copied_cell_twice(x::V, v::V) = y = plate(v, Ref(x)) do vi, xs
    a = bump(copy(xs), vi)
    b = bump(copy(xs), 2vi)
    a + b
end
@kernel copied_step(x::V, v::V) = y = scan(v, Ref(x); init = 0.0) do carry, vi, xs
    c = copy(xs)
    next = carry + bump(c, vi)
    (next, next)
end
@kernel deferred_cell(x::V, v::V, f::Bool) = s = f ? sum(plate(v) do vi; bump(copy(x), vi) end) : 0.0
@kernel default_copied(x::V, s::Float64 = bump(copy(x), 1.0)) = t = s + sum(x)

@testset "a call that writes into an array made for it: $name" for (name, form) in FORMS
    x, A, v = [3.0, 1.0, 2.0], [1.0 0.0 2.0; 0.0 1.0 0.0], [1.0, 10.0]
    @test keeps(form(copied), 7.0, x)
    @test keeps(form(copied_twice), (7.0, 8.0), x)
    @test keeps(form(copied_first), 7.0, x)
    @test keeps(form(made_before), 13.0, x)
    @test keeps(form(sorted_copy), [1.0, 2.0, 3.0], x)
    for k in (julias_product, own_product, helped_product)
        @test keeps(form(k), [7.0, 1.0], A, x)
    end
    @test keeps(form(of_unread), 10.0, x)
    @test keeps(form(copied_list), 104.0, [[3.0, 1.0], [5.0]])
    @test keeps(form(copied_in_branch), 7.0, x, true) && keeps(form(copied_in_branch), 0.0, x, false)
    @test keeps(form(copied_cell), [7.0, 16.0], x, v)
    @test keeps(form(copied_cell_twice), [15.0, 42.0], x, v)
    @test keeps(form(copied_step), [7.0, 23.0], x, v)
    @test keeps(form(deferred_cell), 23.0, x, v, true)
    @test keeps(form(default_copied), 13.0, x)
    @test keeps(form(copied; bound = (; x)), 7.0) && x == [3.0, 1.0, 2.0]
end
@testset "such a copy keeps its storage" begin
    x, v = [3.0, 1.0, 2.0], [1.0, 10.0]
    @test warm_bytes(prepare_nonallocating(copied), x) == 0
    @test warm_bytes(prepare_nonallocating(made_before), x) == 0
    @test warm_bytes(prepare_nonallocating(copied_cell), x, v) == 0
end

# --- what cannot be told ----------------------------------------------------

@kernel written_late(x::V) = s = late!(zeros(1), x)
# Without a count, `repeat` returns its argument.
@traceable first_cleared(x, n) = (y = repeat(x; outer = n); y[1] = 0.0; sum(y))
@kernel cleared_repeat(x::V, n) = s = first_cleared(x, n)
# A call may advance a generator that a tuple or an untyped input holds.
mutable struct Steps
    at::Vector{Int}
end
@traceable advance(s) = (s.at[1] += 1; s.at[1])
@traceable advance_held(t) = advance(t[1]) + length(t[2])
step!(s) = (s.at[1] += 1; s.at[1])
@traceable steps_by_name(s) = step!(s)
@kernel held_state(t::Tuple{Steps,V}) = s = advance_held(t)
@kernel untyped_state(t) = s = advance(t)
@kernel named_state(t) = s = steps_by_name(t)
@traceable drawn(rng, out) = randn!(rng, out)
@kernel draws(rng::MersenneTwister, n::Int) = y::V = drawn(rng, zeros(n))
@kernel untyped_draws(rng, n::Int) = y::V = drawn(rng, zeros(n))
@testset "a call may change the state that an input holds: $name" for (name, form) in FORMS
    for (k, given) in ((held_state, t -> (t, [1.0])), (untyped_state, identity), (named_state, identity))
        state = Steps([0])
        call = form(k)
        call(given(state)); call(given(state))
        @test state.at == [2]
    end
    for k in (draws, untyped_draws)
        rng, reference, call = MersenneTwister(1), MersenneTwister(1), form(k)
        @test all(copy(call(rng, 3)) == randn!(reference, zeros(3)) for _ in 1:2)
    end
end
@testset "an argument that a call may write into gets a copy: $name" for (name, form) in FORMS
    @test keeps(form(written_late), 10.0, [3.0, 1.0, 2.0])
    @test keeps(form(cleared_repeat), 9.0, [3.0, 1.0, 2.0], 2) && keeps(form(cleared_repeat), 3.0, [3.0, 1.0, 2.0], nothing)
end

# --- what stays as it is ----------------------------------------------------

@traceable function reads_only(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]
    end
    y[1] = 0.0
    sum(y)
end
@kernel plain(x::V) = s = reads_only(exp.(x)) + reads_only(x)
@testset "a kernel that writes into nothing keeps its program" begin
    p = plan(plain)
    @test ReactiveKernels._owned_inputs(p) === p
    @test !occursin("_owned_copy", string(code_expr(prepare(plain))))
    @test !occursin("_owned_copy", string(code_expr(prepare(made_before))))
    @test keeps(prepare(plain), exp(1.0) + exp(2.0) + 3.0, [3.0, 1.0, 2.0])
end

@testset "a kept copy follows which arrays are one" begin
    into, copied = ReactiveKernels._owned_into, ReactiveKernels._owned_copy
    a, b = [1.0, 2.0], [3.0, 4.0]
    once = copied((a, a))
    @test once == (a, a) && once[1] === once[2]
    two = into(once, (a, b))
    @test two == (a, b) && two[1] !== two[2]
    again = into(two, (b, b))
    @test again == (b, b) && again[1] === again[2]
    @test all(z -> z !== a && z !== b, (once..., two..., again...))
end

@testset "a procedure's meaning is by value" begin
    x, total, plus = [3.0, 1.0, 2.0], FunctionCallee(:sum, sum), FunctionCallee(:plus, +)
    p = Procedure(:p; inputs = [:x => V], outputs = (:u,),
        body = [Call(:s, FunctionCallee(:outer, outer), :x), Call(:t, total, :x), Call(:u, plus, (:s, :t))])
    for run in (x -> interpret(p, x), prepare(KernelSpec(p)), prepare_nonallocating(p))
        @test keeps(run, 113.0, x)
    end
end

end # module
