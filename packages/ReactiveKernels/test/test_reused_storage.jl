module ReusedStorageTest

# A function that keeps the storage of its result and writes over it at its next call, as
# every program of `prepare_nonallocating` does. A kernel that calls it gives what the same
# Julia code gives, also where a value is computed ahead of a loop or at preparation and is
# read after later calls.

using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme, Test
using LogExpFunctions: logistic

const V = Vector{Float64}
@kernel rs_scaled(x::V) = begin y = 2 .* x .+ 0.1 end
const PROGRAM = prepare_nonallocating(rs_scaled)
const BUFFER = zeros(2)
buffered(x) = (BUFFER .= 2 .* x .+ 0.1; BUFFER)
paired(x) = (b = buffered(x); (b, sum(b)))
fresh(x) = 2 .* x .+ 0.1

# Each case with a function as `f`: the kernel for the program and for the function with a
# buffer, and Julia's code for the one that returns a new array.
const CASES = NamedTuple[]
macro reuse_case(name, body)
    with(f, ex = body) = ex === :f ? f : ex isa Expr ? Expr(ex.head, map(a -> with(f, a), ex.args)...) : ex
    kernels = [Symbol(name, :_, f) for f in (:PROGRAM, :buffered)]
    # Statements ahead of a scan are the kernel's own.
    ahead = Meta.isexpr(body, :block) && Meta.isexpr(last(body.args), :do) ? body.args[1:end-1] : Any[]
    isempty(ahead) || (body = last(body.args))
    before(f) = [with(f, ex) for ex in ahead]
    esc(quote
        @kernel $(kernels[1])(q::Vector{Float64}, w::Vector{Float64}, n::Int) = begin $(before(:PROGRAM)...); y = $(with(:PROGRAM)) end
        @kernel $(kernels[2])(q::Vector{Float64}, w::Vector{Float64}, n::Int) = begin $(before(:buffered)...); y = $(with(:buffered)) end
        push!(CASES, (; name = $(string(name)), kernels = ($(kernels...),)))
    end)
end
share(b) = b[1] / sum(b)

@reuse_case rs_scan scan(1:n; init = q) do r, i; a = f(w); s = r .+ a; b = f(s); c = b ./ sum(b); (c, c[1]); end
@reuse_case rs_scan_one_statement scan(1:n; init = q) do r, i; b = f(r .+ f(w)); c = b ./ sum(b); (c, c[1]); end
@reuse_case rs_scan_history scan(1:n; init = q, history = 0.0) do r, i, h; a = f(w); b = f(r .+ a); c = b ./ sum(b); (c, c[1] + (i > 1 ? h[i-1] : 0.0)); end
@reuse_case rs_plate plate(1:n) do i; a = f(w); s = q .* i .+ a; b = f(s); b[1] / sum(b); end
@reuse_case rs_plate_one_statement plate(1:n) do i; b = f(q .* i .+ f(w)); b[1] / sum(b); end
@reuse_case rs_plate_two plate(1:n) do i; a = f(w); c = f(q); b = f(a .* i .+ c); b[1] / sum(b .+ a); end
@reuse_case rs_plate_axes plate(1:n, (1:2)') do i, j; a = f(w .* i); b = f(q .* j .+ a); b[1] / sum(b); end
@reuse_case rs_plate_nested plate(1:n) do i; a = f(w); inner = plate(1:2) do j; b = f(q .* j .+ a .* i); b[1] / sum(b); end; sum(inner); end
# One call for all cells that take the arm.
@reuse_case rs_plate_arm plate(1:n) do i; i > 1 ? (a = f(w); b = f(q .* i .+ a); b[1] / sum(b)) : 0.0; end
# The function is passed to one of Julia's.
@reuse_case rs_plate_piped plate(1:n) do i; a = w |> f; b = f(q .* i .+ a); b[1] / sum(b); end
@reuse_case rs_plate_composed plate(1:n) do i; a = (f ∘ identity)(w); b = f(q .* i .+ a); b[1] / sum(b); end
@reuse_case rs_plate_mapped plate(1:n) do i; a = map(identity ∘ f, (w,))[1]; b = f(q .* i .+ a); b[1] / sum(b); end
@reuse_case rs_scan_mapped scan(1:n; init = q) do r, i; a = map(f, (w,))[1]; s = r .+ a; b = f(s); c = b ./ sum(b); (c, c[1]); end
# The work that all cells share holds a loop, or decides a branch of each cell.
@reuse_case rs_plate_region plate(1:n) do i; t = plate(w) do x; 2x; end; a = f(w); b = f(q .* i .+ a); b[1] / sum(b) + sum(t); end
@reuse_case rs_plate_region_two plate(1:n) do i; a = f(w); c = f(q); t = plate(a) do x; 2x; end; b = f(q .* i .+ a); b[1] / sum(b) + sum(t) + c[1]; end
@reuse_case rs_plate_decided plate(1:n) do i; a = f(w); pos::Bool = a[1] > 0; b = f(q .* i .+ a); pos ? b[1] / sum(b) : 0.0; end
# A stable form (`log.(exp.(x))` is `x`) reads what the copy was made of, which a later call writes over.
@reuse_case rs_plate_log plate(1:n) do i; e = exp.(f(q)); c = f(w .* i); sum(log.(e)) * i + sum(c); end
@reuse_case rs_plate_log_steps plate(1:n) do i; p = 1 ./ (1 .+ exp.(.-f(q))); c = f(w .* i); sum(log.(p)) * i + sum(c); end
@reuse_case rs_plate_log_outside begin u = f(q); plate(1:n) do i; p = logistic.(u); c = f(w .* i); sum(log.(p)) * i + sum(c); end; end
@reuse_case rs_plate_log_given begin u = f(q); plate(1:n) do i; a = map(identity, (u,))[1]; p = logistic.(a); c = f(w .* i); sum(log.(p)) * i + sum(c); end; end
# The same without a copy: a later statement, a later part of a step, an entry of a dotted call.
@reuse_case rs_log_later begin u = f(q); e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_cell_log_later plate(1:n) do i; e = exp.(f(q .* i)); c = f(w .* i); sum(log.(e)) + sum(c); end
@reuse_case rs_scan_log_later scan(1:n; init = 0.0) do r, i; e = exp.(f(q)); c = f(w .* i); t = r + sum(log.(e)) * i + sum(c); (t, t); end
@reuse_case rs_plate_log_entry begin us = f.((q,)); plate(1:1) do i; u = first(us); p = logistic.(u); c = f(w .* i); sum(log.(p)) * i + sum(c); end; end
# What a step or a list keeps of an earlier call. A later step reads what `f` wrote over, in Julia too: one step.
@reuse_case rs_scan_log_carry scan(1:n; init = q) do s, i; e = exp.(s); u = f(w .* i); (u, sum(log.(e)) + u[1]); end
@reuse_case rs_scan_log_shared begin u = f(q); scan(1:1; init = 0.0) do r, i; e = exp.(u .* i .+ r); c = f(w .* i); t = sum(log.(e)) + sum(c); (t, t); end; end
@reuse_case rs_plate_log_plate plate(1:n) do i; us = plate(1:1) do j; f(q .* i .* j); end; u = us[1]; e = exp.(u .* i); c = f(w .* i); sum(log.(e)) + sum(c); end
@reuse_case rs_scan_generators begin gs = [(sum(f(w .* j)) for j in 1:2) for _ in 1:n]; scan(gs; init = 0.0) do s, v; c = f(q); a = sum(v); t = a + c[1] * (s + 1); (t, t); end; end
@reuse_case rs_scan_log_generators begin gs = [(sum(f(w .* j)) for j in 1:2) for _ in 1:1]; c = f(q); scan(gs; init = 0.0) do s, v; p = logistic.(c); l = sum(log.(p)); a = sum(v); b = s < 9.0 ? sum(log.(p) .* (s + 2)) : 0.0; t = a + b + l; (t, t); end; end
@reuse_case rs_scan_carried_generator begin k = (f(w .* j) for j in 1:2); scan(1:n; init = w) do s, i; u = first(k); b = u[1] * i; a = sum(map(sum, s)); (k, a + b); end; end
@reuse_case rs_loop_log_list begin t = zeros(n); h = [q]; for i in 1:n; s = h[1]; e = exp.(s); u = f(w .* i); h[1] = u; t[i] = sum(log.(e)) + u[1]; end; t; end
@reuse_case rs_loop_log_pushed begin t = zeros(n); h = V[]; push!(h, q); for i in 1:n; s = h[end]; e = exp.(s); push!(h, f(w .* i)); t[i] = sum(log.(e)) + h[end][1]; end; t; end
@reuse_case rs_log_copied begin us = copy([f(q)]); u = us[1]; e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_log_of_ref begin u = f.(Ref(q)); e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_log_first_of_ref begin us = [f(q)]; u = first.(Ref(us)); e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_log_filled begin us = fill(f(q)); u = identity.(us); e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_log_copy_in_arm begin a = f(q); u = q[1] > 1 ? copy(a) : a; e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_log_joined begin a = [f(q)]; us = vcat(a, a); u = us[2]; e = exp.(u); c = f(w); fill(sum(log.(e)) + sum(c), n); end
@reuse_case rs_plate_cells plate(1:n) do i; a = f(w .* i); b = f(q .+ a); b[1] / sum(b); end

scanned(q, w, n, out) = (r = q; o = Float64[]; for i in 1:n; b = fresh(r .+ fresh(w)); r = b ./ sum(b); push!(o, out(r, i, o)); end; o)
const JULIA = Dict(
    "rs_scan" => (q, w, n) -> scanned(q, w, n, (r, i, o) -> r[1]),
    "rs_scan_one_statement" => (q, w, n) -> scanned(q, w, n, (r, i, o) -> r[1]),
    "rs_scan_history" => (q, w, n) -> scanned(q, w, n, (r, i, o) -> r[1] + (i > 1 ? o[i-1] : 0.0)),
    "rs_scan_mapped" => (q, w, n) -> scanned(q, w, n, (r, i, o) -> r[1]),
    "rs_plate_arm" => (q, w, n) -> [i > 1 ? share(fresh(q .* i .+ fresh(w))) : 0.0 for i in 1:n],
    "rs_plate_piped" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) for i in 1:n],
    "rs_plate_composed" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) for i in 1:n],
    "rs_plate_mapped" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) for i in 1:n],
    "rs_plate" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) for i in 1:n],
    "rs_plate_one_statement" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) for i in 1:n],
    "rs_plate_two" => (q, w, n) -> [(b = fresh(fresh(w) .* i .+ fresh(q)); b[1] / sum(b .+ fresh(w))) for i in 1:n],
    "rs_plate_axes" => (q, w, n) -> [share(fresh(q .* j .+ fresh(w .* i))) for i in 1:n, j in 1:2],
    "rs_plate_nested" => (q, w, n) -> [sum(share(fresh(q .* j .+ fresh(w) .* i)) for j in 1:2) for i in 1:n],
    "rs_plate_region" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) + sum(2 .* w) for i in 1:n],
    "rs_plate_region_two" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) + 2sum(fresh(w)) + fresh(q)[1] for i in 1:n],
    "rs_plate_decided" => (q, w, n) -> [share(fresh(q .* i .+ fresh(w))) for i in 1:n],
    "rs_plate_log" => (q, w, n) -> [sum(fresh(q)) * i + sum(fresh(w .* i)) for i in 1:n],
    "rs_plate_log_steps" => (q, w, n) -> [-sum(log1p.(exp.(.-fresh(q)))) * i + sum(fresh(w .* i)) for i in 1:n],
    "rs_plate_log_outside" => (q, w, n) -> [-sum(log1p.(exp.(.-fresh(q)))) * i + sum(fresh(w .* i)) for i in 1:n],
    "rs_plate_log_given" => (q, w, n) -> [-sum(log1p.(exp.(.-fresh(q)))) * i + sum(fresh(w .* i)) for i in 1:n],
    "rs_log_later" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_cell_log_later" => (q, w, n) -> [sum(fresh(q .* i)) + sum(fresh(w .* i)) for i in 1:n],
    "rs_scan_log_later" => (q, w, n) -> cumsum([sum(fresh(q)) * i + sum(fresh(w .* i)) for i in 1:n]),
    "rs_scan_log_carry" => (q, w, n) -> [sum(i == 1 ? q : fresh(w .* (i - 1))) + fresh(w .* i)[1] for i in 1:n],
    "rs_scan_log_shared" => (q, w, n) -> [sum(fresh(q)) + sum(fresh(w))],
    "rs_plate_log_plate" => (q, w, n) -> [sum(fresh(q .* i)) * i + sum(fresh(w .* i)) for i in 1:n],
    "rs_scan_generators" => (q, w, n) -> accumulate((s, _) -> sum(sum(fresh(w .* j)) for j in 1:2) + fresh(q)[1] * (s + 1), 1:n; init = 0.0),
    "rs_scan_log_generators" => (q, w, n) -> (l = log.(logistic.(fresh(q)));
        [sum(sum(fresh(w .* j)) for j in 1:2) + 3 * sum(l)]),
    "rs_scan_carried_generator" => (q, w, n) -> [(i == 1 ? sum(w) : sum(sum(fresh(w .* j)) for j in 1:2)) + fresh(w)[1] * i for i in 1:n],
    "rs_loop_log_list" => (q, w, n) -> [sum(i == 1 ? q : fresh(w .* (i - 1))) + fresh(w .* i)[1] for i in 1:n],
    "rs_loop_log_pushed" => (q, w, n) -> [sum(i == 1 ? q : fresh(w .* (i - 1))) + fresh(w .* i)[1] for i in 1:n],
    "rs_log_copied" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_log_of_ref" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_log_first_of_ref" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_log_filled" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_log_copy_in_arm" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_log_joined" => (q, w, n) -> fill(sum(fresh(q)) + sum(fresh(w)), n),
    "rs_plate_log_entry" => (q, w, n) -> [-sum(log1p.(exp.(.-fresh(q)))) + sum(fresh(w))],
    "rs_plate_cells" => (q, w, n) -> [share(fresh(q .+ fresh(w .* i))) for i in 1:n])
const Q, Q2, W, W2 = [0.4, 0.3], [0.1, 0.9], [0.7, 0.4], [0.2, 1.3]
agrees(x, y) = size(x) == size(y) && isapprox(x, y; rtol = 1e-12)

@testset "loops: $(case.name)" for case in CASES
    julia = JULIA[case.name]
    for (kernel, prepared) in zip(case.kernels, (prepare, prepare_nonallocating))
        free, bound = prepared(kernel), prepared(kernel; bound = (; w = W))
        for (q, n) in ((Q, 3), (Q2, 3), (Q, 1), (Q, 3))
            @test agrees(free(q, W, n), julia(q, W, n))
            @test agrees(bound(q, n), julia(q, W, n))
        end
        @test agrees(free(Q, W2, 3), julia(Q, W2, 3))
    end
end

# Which types may hold a function that is not Julia's.
struct Settings; scale::Float64; end
struct Doubling; end
(::Doubling)(x) = (BUFFER .= 2 .* x .+ 0.1; BUFFER)
const DOUBLING, COMPOSED = Doubling(), PROGRAM ∘ identity
@kernel rs_object(q::V, w::V, n::Int) = begin y = plate(1:n) do i; a = w |> DOUBLING; b = buffered(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_named(q::V, w::V, n::Int) = begin y = plate(1:n) do i; a = COMPOSED(w); b = COMPOSED(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_given(q::V, w::V, n::Int, o::@NamedTuple{f::typeof(buffered)}) = begin y = plate(1:n) do i; a = map(o.f, (w,))[1]; b = o.f(q .* i .+ a); b[1] / sum(b); end end
@testset "functions of any type" begin
    others(T) = ReactiveKernels._may_call_others(T)
    @test all(others, (typeof(PROGRAM), typeof(prepare(rs_scaled)), typeof(buffered), typeof(COMPOSED), Doubling, Settings,
        Tuple{Int,typeof(buffered)}, @NamedTuple{f::typeof(buffered)}, Vector{Function}, Function, Union{Nothing,Doubling}))
    @test !any(others, (V, Int, String, Symbol, Nothing, typeof(sum), typeof(sqrt ∘ abs), Matrix{Bool}, UnitRange{Int},
        Tuple{Int,V}, @NamedTuple{a::V, b::Tuple{Int,String}}, Vector{V}, Type{Int}, Union{Nothing,V}, Dict{Symbol,V}))
    @test !ReactiveKernels._brings_functions(W, 1, sum, (W, 2.0)) && ReactiveKernels._brings_functions(W, buffered)
    @test ReactiveKernels._owned_copy_beside(W, 1.0, abs) === W
    @test ReactiveKernels._owned_copy_beside(W, 1.0, buffered) == W !== ReactiveKernels._owned_copy_beside(W, 1.0, buffered)
    want = [share(fresh(Q .* i .+ fresh(W))) for i in 1:3]
    for prepared in (prepare, prepare_nonallocating)
        @test agrees(prepared(rs_object)(Q, W, 3), want)
        @test agrees(prepared(rs_named)(Q, W, 3), want)
        @test agrees(prepared(rs_given)(Q, W, 3, (; f = buffered)), want)
    end
end

# The function is an input of the kernel, or made in it. Inside a cell or step no type of it is known.
@kernel rs_in(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; a = map(g, (w,))[1]; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_direct(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; a = g(w); b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_piped(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; a = w |> g; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_declared(q::V, w::V, n::Int, g::Function) = begin y = plate(1:n) do i; a = map(g, (w,))[1]; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_both(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; a = w |> g; b = (q .* i .+ a) |> g; b[1] / sum(b); end end
@kernel rs_in_lazy(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; s = Iterators.map(g, (w,)); a = first(s); b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_list(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; s = Iterators.map(g, (w,)); a = [x for x in s][1]; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_splat(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; s = Iterators.map(g, (w,)); a = (s...,)[1]; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_parts(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; s = Iterators.map(g, (w,)); (a,) = s; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_dotted(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; s = Iterators.map(g, (w,)); a = vec.(s)[1]; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_arm(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; i > 0 ? (a = w |> g; b = g(q .* i .+ a); b[1] / sum(b)) : 0.0; end end
@kernel rs_in_made(q::V, w::V, n::Int, g) = begin h = g ∘ identity; y = plate(1:n) do i; a = map(h, (w,))[1]; b = h(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_scan(q::V, w::V, n::Int, g) = begin y = scan(1:n; init = q) do r, i; a = map(g, (w,))[1]; b = g(r .+ a); c = b ./ sum(b); (c, c[1]); end end
@kernel rs_in_alias(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; a = let h = g; map(h, (w,))[1]; end; b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_reduced(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; s = Iterators.map(g, (w,)); a = sum(s); b = g(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_in_region(q::V, w::V, n::Int, g) = begin y = plate(1:n) do i; t = plate(w) do x; 0 * x; end; a = map(g, (w,))[1]; b = g(q .* i .+ a); b[1] / sum(b) + sum(t); end end
@testset "a function given to the kernel: $name" for (name, kernel) in pairs((; rs_in, rs_in_direct, rs_in_piped, rs_in_declared,
        rs_in_both, rs_in_lazy, rs_in_list, rs_in_splat, rs_in_parts, rs_in_dotted, rs_in_arm, rs_in_made, rs_in_scan, rs_in_alias, rs_in_reduced, rs_in_region))
    julia(q, w, n) = kernel === rs_in_scan ? scanned(q, w, n, (r, i, o) -> r[1]) : [share(fresh(q .* i .+ fresh(w))) for i in 1:n]
    for prepared in (prepare, prepare_nonallocating), g in (buffered, fresh, PROGRAM)
        g === PROGRAM && kernel === rs_in_declared && continue
        free, data, both = prepared(kernel), prepared(kernel; bound = (; w = W)), prepared(kernel; bound = (; w = W, g))
        for (q, n) in ((Q, 3), (Q2, 2), (Q, 3))
            @test agrees(free(q, W, n, g), julia(q, W, n))
            @test agrees(data(q, n, g), julia(q, W, n))
            @test agrees(both(q, n), julia(q, W, n))
        end
        @test agrees(free(Q, W2, 3, g), julia(Q, W2, 3))
    end
end
# A generator made ahead of the cells calls its function wherever a cell reads it.
@kernel rs_read_dotted(q::V, w::V, n::Int, g) = begin s = Iterators.map(g, (q,)); y = plate(1:n) do i; a = g(w); c = s .* i; a[1] + c[1][1]; end end
@kernel rs_read_sum(q::V, w::V, n::Int, g) = begin s = Iterators.map(g, (q,)); y = plate(1:n) do i; a = g(w); c = sum(s .* i); a[1] + c[1]; end end
@kernel rs_read_list(q::V, w::V, n::Int, g) = begin s = Iterators.map(g, (q,)); y = plate(1:n) do i; a = g(w); c = [x .* i for x in s]; a[1] + c[1][1]; end end
@testset "a generator read in the cells: $name" for (name, kernel) in pairs((; rs_read_dotted, rs_read_sum, rs_read_list)), g in (buffered, fresh, PROGRAM)
    @test agrees(prepare(kernel)(Q, W, 3, g), [fresh(W)[1] + fresh(Q)[1] * i for i in 1:3])
end
# Inputs with the names of Julia's functions.
@kernel rs_in_named(q::V, w::V, n::Int, filter, exp) = begin y = plate(1:n) do i; a = filter(w); c = exp(q); b = filter(q .* i .+ a); b[1] / sum(b) + c[1]; end end
@testset "a function given under the name of one of Julia's" for prepared in (prepare, prepare_nonallocating), g in (buffered, fresh, PROGRAM)
    want = [share(fresh(Q .* i .+ fresh(W))) + fresh(Q)[1] for i in 1:3]
    @test agrees(prepared(rs_in_named)(Q, W, 3, g, g), want)
    @test agrees(prepared(rs_in_named; bound = (; w = W, exp = g))(Q, 3, g), want)
end
# Values that hold no function: the two arrays that all cells share are made once and not copied.
@kernel rs_no_function(w::V, n::Int) = begin y = plate(1:n) do i; a = accumulate(+, w); b = accumulate(max, w); a[i] + b[i]; end end
@testset "no copy without a function" begin
    x = V(1:10_000)
    kernel, julia = prepare(rs_no_function), x -> (accumulate(+, x), accumulate(max, x))
    kernel(x, 3); julia(x)
    @test kernel(x, 3) == [2.0, 5.0, 9.0]
    @test (@allocated kernel(x, 3)) < (@allocated julia(x)) + sizeof(x) / 2
end
# A copy of shared work does not hide what it computes from the forms that keep all digits.
@kernel rs_logistic(a::Float64, b::Float64, x::V) = begin y = plate(x) do xi; p = logistic(a); r = logistic(b); xi * log(p) + log(r); end; total = sum(y) end
scaled(a) = 1.0 * a
@kernel rs_logistic_called(a::Float64, b::Float64, x::V) = begin y = plate(x) do xi; p = logistic(scaled(a)); r = logistic(scaled(b)); xi * log(p) + log(r); end; total = sum(y) end
@testset "stable forms of shared work" begin
    @test prepare(rs_logistic_called)(-800.0, -900.0, [1.0, 2.0]) ≈ -3 * 800.0 - 2 * 900.0
    @test prepare(rs_logistic)(-800.0, -900.0, [1.0, 2.0]) ≈ -3 * 800.0 - 2 * 900.0
end
# The same of arrays, which the cells read through a copy.
@kernel rs_far(w::V, x::V) = begin y = plate(x) do xi; p = logistic.(w); xi * sum(log.(p)); end; end
@kernel rs_far_sums(w::V, x::V) = begin y = plate(x) do xi; v = cumsum(w); p = logistic.(v); xi * sum(log.(p)); end; end
@kernel rs_far_product(w::V, x::V, a::Matrix{Float64}) = begin y = plate(x) do xi; v = a * w; p = logistic.(v); xi * sum(log.(p)); end; end
@kernel rs_far_entries(w::V, x::V, at::Vector{Int}) = begin y = plate(x) do xi; v = w[at]; p = logistic.(v); xi * sum(log.(p)); end; end
@kernel rs_far_outside(w::V, x::V) = begin v = cumsum(w); y = plate(x) do xi; p = logistic.(v); xi * sum(log.(p)); end; end
@kernel rs_far_moved(w::V, x::V, b::Float64) = begin y = plate(x) do xi; p = logistic.(w .+ b); xi * sum(log.(p)) + sum(log1p.(.-p)); end; end
@kernel rs_far_inner(w::V, x::V) = begin y = plate(x) do xi; p = logistic.(w); inner = plate(p) do pk; log(pk); end; xi * sum(inner); end; end
shifted(x) = x .+ 0.0
@kernel rs_far_called(w::V, x::V) = begin u = shifted(w); v = shifted(x); a = logistic.(u); b = logistic.(v); y = sum(log.(a)) + sum(log.(b)) end
@kernel rs_far_cells(w::V, x::V) = begin a::V = shifted(w); b::V = shifted(x); y = plate(a, b) do ai, bi; p = logistic(ai); bi * log(p); end; end
@testset "stable forms of shared arrays" for prep in (prepare, prepare_nonallocating)
    w, x = [-800.0, -1.0], [1.0, 2.0]
    at(v) = sum(v .- log1p.(exp.(v)))
    @test prep(rs_far)(w, x) ≈ at(w) .* x
    @test prep(rs_far_sums)(w, x) ≈ at(cumsum(w)) .* x
    @test prep(rs_far_product)(w, x, [1.0 0.0; 0.0 1.0]) ≈ at(w) .* x
    @test prep(rs_far_entries)(w, x, [2, 1]) ≈ at(w) .* x
    @test prep(rs_far_outside)(w, x) ≈ at(cumsum(w)) .* x
    @test prep(rs_far_moved)(w, x, 0.0) ≈ at(w) .* x .- log1p(exp(-1.0))
    @test prep(rs_far_inner)(w, x) ≈ at(w) .* x
    @test prep(rs_far_called)(w, x) ≈ at(w) + at(x)
    @test prep(rs_far_cells)(w, x) ≈ [-800.0, -2log1p(exp(1.0))]
end

@kernel rs_top(q::V, w::V) = begin a = PROGRAM(w); s = q .+ a; b = PROGRAM(s); y = b[1] / sum(b) end
@kernel rs_top_two(q::V, w::V, v::V) = begin a = buffered(w); c = buffered(v); y = sum(abs2, q .* a .- c) end
@kernel rs_top_pair(q::V, w::V) = begin p = paired(w); s = q .+ p[1]; b = buffered(s); y = b[1] / p[2] end
@testset "without a loop" begin
    for prepared in (prepare, prepare_nonallocating)
        one, two, pair = prepared(rs_top; bound = (; w = W)), prepared(rs_top_two; bound = (; w = W, v = W2)), prepared(rs_top_pair; bound = (; w = W))
        for q in (Q, Q2, Q)
            @test one(q) ≈ share(fresh(q .+ fresh(W))) rtol = 1e-12
            @test two(q) ≈ sum(abs2, q .* fresh(W) .- fresh(W2)) rtol = 1e-12
            @test pair(q) ≈ fresh(q .+ fresh(W))[1] / sum(fresh(W)) rtol = 1e-12
        end
    end
    cache = PreparationCache()
    for w in (W, W2, W), _ in 1:2
        kernel = prepare!(cache, rs_top; bound = (; w))
        buffered(Q)
        @test kernel(Q) ≈ share(fresh(Q .+ fresh(w))) rtol = 1e-12
    end
end

@kernel rs_energy(q::V, w::V, v::V, n::Int) = begin
    z = plate(1:n) do i; a = buffered(w); c = buffered(v); sum(abs2, q .* a .* i .- c); end
    y = sum(z)
end
@testset "gradient" begin
    energy(q) = sum(sum(abs2, q .* fresh(W) .* i .- fresh(W2)) for i in 1:3)
    slope(q) = sum(2 .* fresh(W) .* i .* (q .* fresh(W) .* i .- fresh(W2)) for i in 1:3)
    bound = prepare_ad(prepare(rs_energy; bound = (; w = W, v = W2, n = 3)), AutoEnzyme(; mode = Enzyme.Reverse), Q; active = :q)
    for q in (Q, Q2, Q)
        value, gradient = ad_value_and_gradient(bound, q)
        @test value ≈ energy(q) rtol = 1e-12
        @test gradient ≈ slope(q) rtol = 1e-12
    end
end

# Julia's own functions give a new array at every call, and one call alone is not followed by
# another: nothing is copied there.
@kernel rs_cumulative(q::V, w::V, n::Int) = begin y = plate(1:n) do i; a = cumsum(w); b = cumsum(q .* i .+ a); b[1] / sum(b); end end
@kernel rs_single(w::V, n::Int) = begin y = plate(1:n) do i; a = buffered(w); a[1] * i + a[2]; end end
copies(kernel) = occursin("_owned_copy(", string(code_expr(kernel)))
@testset "no copy without need" begin
    @test !copies(prepare(rs_cumulative))
    @test !copies(prepare(rs_single))
    @test copies(prepare(rs_plate_buffered))
    @test prepare(rs_single)(W, 3) ≈ [fresh(W)[1] * i + fresh(W)[2] for i in 1:3] rtol = 1e-12
end

warm(f, args...) = (f(args...); f(args...); @allocated f(args...))
allocated_after(p::P, args::Vararg{Any,N}) where {P,N} = (p(args...); p(args...); @allocated p(args...))
# Julia's functions and `logistic` keep nothing, so these take no array that the cells do not ask for.
number(x::Float64) = 2x + 0.1
@kernel rs_far_numbers(x::V, w::V) = begin m = number.(x); p = logistic.(m); y = sum(log.(p)) + total_of(x) + total_of(w) end
total_of(x) = sum(x)
@testset "no array for functions of numbers" begin
    w, x = [-800.0, -1.0], [1.0, 2.0]
    for (kernel, args) in ((rs_far, (w, x)), (rs_far_numbers, (w, x)), (rs_far_sums, (w, x)), (rs_far_product, (w, x, [1.0 0.0; 0.0 1.0])),
                           (rs_far_moved, (w, x, 0.0)), (rs_far_entries, (w, x, [1, 2])))
        @test !copies(prepare(kernel))
        @test allocated_after(prepare_nonallocating(kernel), args...) == 0
    end
end
# A step's own parameters have no declared types: what it reads of them alone is computed once, without a copy.
@kernel rs_steps_far(w::V, x::V) = begin
    y = scan(x; init = 0.0) do r, xi; p = logistic.(w); t = r + xi * sum(log.(p)) + maximum(w); (t, t); end
end
@kernel rs_far_scored(u, k) = begin p = logistic.(u); r = k * sum(log.(p)) + maximum(u); end
@kernel rs_steps_calling(w::V, x::V) = begin
    y = scan(x; init = 0.0) do r, xi; t = r + rs_far_scored(w, xi); (t, t); end
end
@kernel rs_steps_carrying(w::V, x::V) = begin
    y = scan(x; init = (0.0, 1.0)) do s, xi
        p = logistic.(w); t = first(s) + xi * sum(log.(p)) + maximum(w); ((t, maximum(s)), t)
    end
end
# `f.(us)` is what `f` gives where `us` has no dimension, which its type can leave open.
@kernel rs_far_open(us::Array{V}, w::V) = begin u = buffered.(us); e = exp.(u); c = buffered(w); y = sum(log.(e)) + sum(c) end
@testset "a dotted call over an array without dimensions" begin
    expected = sum(fresh(Q)) + sum(fresh(W))
    @test prepare(rs_far_open)(fill(Q), W) ≈ expected
    @test prepare_nonallocating(rs_far_open)(fill(Q), W) ≈ expected
end
@testset "a step of numbers computes shared work once" begin
    w = [-800.0, -1.0, 3.0]
    for kernel in (rs_steps_far, rs_steps_calling, rs_steps_carrying),
        prepared in (prepare(kernel), prepare_nonallocating(kernel))

        @test prepared(w, [1.0, 2.0])[1] ≈ -798.361849039092
        grown = allocated_after(prepared, w, collect(1.0:200.0)) - allocated_after(prepared, w, collect(1.0:100.0))
        @test grown < 100 * (8 + 16)    # a number of the result, and less than one allocation, per step
    end
end

@kernel rs_split(q::V, w::V, n::Int, g) = begin
    y = scan(1:n; init = 0.0) do r, i
        a = sum(w)
        v = g(q .* i)
        t = log(a) + v[1] + sum(g(v))
        (t, t)
    end
end
@testset "a read before a call in a split step" for prep in (prepare, prepare_nonallocating)
    step = prep(rs_split)
    q, w = [0.4, 0.3], [0.7, 0.4]
    for g in (buffered, PROGRAM), n in (0, 1, 3)
        expected = Float64[(v = fresh(q .* i); log(sum(w)) + v[1] + sum(fresh(v))) for i in 1:n]
        @test step(q, w, n, g) ≈ expected
    end
    # v[1] throws before g(v) can throw, and neither runs without a step.
    fail_second(x) = isempty(x) ? error("later call") : ()
    @test isempty(step(q, w, 0, fail_second))
    @test_throws BoundsError step(q, w, 1, fail_second)
end

@kernel rs_part(u::V, w::V) = begin
    e = exp.(u)
    c = buffered(w)
    r = sum(log.(e)) + sum(c)
end
@kernel rs_called(q::V, w::V, n::Int) = begin
    y = plate(1:n) do i
        u = buffered(q .* i)
        rs_part(u, w)
    end
end
@kernel rs_half(u::V, w::V, g) = begin
    e = exp.(u)
    c = g(w)
    r = sum(e) / sum(c)
end
@kernel rs_called_varying(q::V, w::V, n::Int, g) = begin
    y = plate(1:n) do i
        u = g(q .* i)
        rs_half(u, w .* i, g)
    end
end
@testset "a child reads the cell's array before the next call" for prep in (prepare, prepare_nonallocating)
    called, varying, direct = prep(rs_called), prep(rs_called_varying), prep(rs_half)
    q, w = [0.4, 0.3], [0.7, 0.4]
    for n in (0, 1, 3)
        @test called(q, w, n) ≈ Float64[sum(fresh(q .* i)) + sum(fresh(w)) for i in 1:n]
        for g in (buffered, PROGRAM)
            expected = Float64[sum(exp.(fresh(q .* i))) / sum(fresh(w .* i)) for i in 1:n]
            @test Float64[direct(g(q .* i), w .* i, g) for i in 1:n] ≈ expected
            @test varying(q, w, n, g) ≈ expected
        end
    end
end

@kernel rs_before(u::V, w::V, g) = begin
    e = log.(u)
    c = g(w)
    r = sum(e) + sum(c)
end
@kernel rs_cell_order(q::V, w, n::Int, g) = begin
    y = plate(1:n) do i
        u = q .* i
        rs_before(u, w, g)
    end
end
@testset "the first error in a plate child" for prep in (prepare, prepare_nonallocating)
    ordered = prep(rs_cell_order)
    fail(x) = error("later call")
    @test isempty(ordered([-1.0], [1.0], 0, fail))
    @test_throws DomainError ordered([-1.0], [1.0], 1, fail)
    @test_throws ErrorException ordered([1.0], [1.0], 1, fail)
end

# What does not read the position is computed once for all positions, in a loop of its own, and cells with
# equal arguments share a call: each position reads the arrays after the calls of every cell.
@kernel rs_position_two(theta, t) = begin
    total = sum(plate(t) do x; a = theta[1] * sum(buffered(x)); a + theta[2] * sum(buffered(x .+ 1)); end)
end
@kernel rs_position_chain(theta, t, s) = begin
    total = sum(plate(t, s) do x, y; v = buffered(x); a = theta[1] * sum(v); a + theta[2] * sum(buffered(v .* y)); end)
end
@kernel rs_position_live(theta, t) = begin
    total = sum(plate(t) do x; a = theta[1] * sum(buffered(x)); a + sum(buffered(theta .* 2)); end)
end
@kernel rs_position_given(theta, t, g) = begin
    total = sum(plate(t) do x; a = theta[1] * sum(g(x)); a + theta[2] * sum(map(g, (x .+ 1,))[1]); end)
end
@kernel rs_position_index(theta, t) = begin
    total = sum(plate(eachindex(t)) do i; v = buffered(t[i]); theta[1] * sum(v) + theta[2] * v[1]; end)
end
@kernel rs_position_record(theta, t) = begin
    total = sum(plate(t) do x; v = (; a = buffered(x), n = 2); theta[1] * sum(v.a) + theta[2] * v.n; end)
end
@kernel rs_position_total(theta, t, one) = begin
    total = sum(plate(t) do x; v = sum(plate(one) do a; buffered(a .* x); end); theta[1] * sum(v) + theta[2] * v[1]; end)
end
@testset "position batching" begin
    thetas = [0.1 0.4 0.7; 0.2 0.5 0.8]
    a, b, c = [1.0, 2.0], [3.0, 5.0], [4.0, 1.0]
    equal, same = [a, b, copy(a), c, copy(b)], [a, b, a, c, b]
    s = [1.0, 2.0, 1.0, 3.0, 2.0]
    two(h, t, _...) = sum(h[1] * sum(fresh(x)) + h[2] * sum(fresh(x .+ 1)) for x in t)
    record(h, t) = sum(h[1] * sum(fresh(x)) + 2h[2] for x in t)
    first_entry(h, t, _...) = sum(h[1] * sum(fresh(x)) + h[2] * fresh(x)[1] for x in t)
    @testset "$name" for (name, kernel, julia, rest) in (
            ("two calls", rs_position_two, two, ()),
            ("a call of a call", rs_position_chain,
             (h, t, s) -> sum(h[1] * sum(fresh(x)) + h[2] * sum(fresh(fresh(x) .* y)) for (x, y) in zip(t, s)), (s,)),
            ("a call that reads the position", rs_position_live,
             (h, t) -> sum(h[1] * sum(fresh(x)) + sum(fresh(h .* 2)) for x in t), ()),
            ("a function given to the kernel", rs_position_given, two, (buffered,)),
            ("cells by index", rs_position_index, first_entry, ()),
            ("a record", rs_position_record, record, ()),
            ("the total of one cell", rs_position_total, first_entry, ([1.0],)))
        for t in (equal, same)
            want = [julia(h, t, rest...) for h in eachcol(thetas)]
            @test [prepare(kernel)(h, t, rest...) for h in eachcol(thetas)] ≈ want
            @test vectorize(prepare(kernel); batched = :theta)(thetas, t, rest...) ≈ want
            @test vectorize(prepare(kernel); batched = :theta, reuse = true)(thetas, t, rest...) ≈ want
        end
        names = Tuple(v.name for v in prepare(kernel).plan.have[2:end])
        bound = NamedTuple{names}((equal, rest...))
        @test vectorize(prepare(kernel; bound); batched = :theta)(thetas) ≈ [julia(h, equal, rest...) for h in eachcol(thetas)]
    end
end
# The same without cells: what reads no position is computed once and read by each of them.
@kernel rs_shared_call(theta, w) = begin a = buffered(w); s = sum(theta .* a); b = buffered(theta .+ 1); y = s + sum(b) end
@kernel rs_shared_record(theta, w) = begin r = (; a = buffered(w), n = 2); s = sum(theta .* r.a); y = s + sum(buffered(theta .+ 1)) end
@kernel rs_shared_mapped(theta, w) = begin a = map(buffered, (w,)); s = sum(theta .* a[1]); y = s + sum(buffered(theta .+ 1)) end
@kernel rs_shared_entry(theta, w) = begin p = plate(w[1:1]) do x; buffered(w .* x); end; s = sum(theta .* p[1]); y = s + sum(buffered(theta .+ 1)) end
@kernel rs_shared_total(theta, w) = begin p = sum(plate(w[1:1]) do x; buffered(w .* x); end); s = sum(theta .* p); y = s + sum(buffered(theta .+ 1)) end
@kernel rs_shared_two(theta, w) = begin (a, n) = (buffered(w), sum(w)); s = sum(theta .* a) + 0 * n; y = s + sum(buffered(theta .+ 1)) end
@kernel rs_shared_pair(theta, w) = begin (a, n) = paired(w); s = sum(theta .* a) + 0 * n; y = s + sum(buffered(theta .+ 1)) end
@testset "position batching without cells: $name" for (name, kernel) in (
        ("a call", rs_shared_call), ("a record", rs_shared_record), ("a function of Julia", rs_shared_mapped),
        ("the entry of one cell", rs_shared_entry), ("the total of one cell", rs_shared_total),
        ("two values", rs_shared_two), ("two values of a call", rs_shared_pair))
    thetas, w = [0.1 0.4 0.7; 0.2 0.5 0.8], [1.0, 2.0]
    want = [sum(h .* fresh(w)) + sum(fresh(h .+ 1)) for h in eachcol(thetas)]
    @test [prepare(kernel)(h, w) for h in eachcol(thetas)] ≈ want
    for options in ((;), (; reuse = true), (; schedule = NativeScheduling(chunk_size = 3, workers = 1)))
        k = vectorize(prepare(kernel); batched = :theta, options...)
        @test k(thetas, w) ≈ want
        @test k(thetas, w) ≈ want
    end
    @test vectorize(prepare(kernel; bound = (; w)); batched = :theta)(thetas) ≈ want
end

# A valid slot can be read again after another call has overwritten its result.
const STATE_BUFFER = zeros(2)
state_buffered(x) = (STATE_BUFFER .= 2 .* x .+ 0.25; STATE_BUFFER)
@kernel rs_state(theta, w) = begin
    a = state_buffered(w)
    s = sum(theta .* a)
    b = state_buffered(theta .+ 1)
    y = s + sum(b)
end
@kernel rs_state_map(theta, w, g) = begin
    a = map(g, (w,))
    s = sum(theta .* a[1])
    y = s + sum(g(theta .+ 1))
end
@testset "reactive slots across calls" for prep in (prepare_reactive, prepare_reactive_nonallocating)
    for (spec, args, offset) in ((rs_state, (), 0.25), (rs_shared_record, (), 0.1),
                                (rs_shared_entry, (), 0.1), (rs_shared_pair, (), 0.1),
                                (rs_state_map, (buffered,), 0.1), (rs_state_map, (PROGRAM,), 0.1))
        p = prep(spec; want = :y)
        x, w = [0.4, 0.5], [1.0, 2.0]
        reference(t) = sum(t .* (2 .* w .+ offset)) + sum(2 .* (t .+ 1) .+ offset)
        for edit in (:set, :mutate, :touch)
            theta = [0.1, 0.2]
            state = p(theta, w, args...)
            @test get!(state, spec.y) ≈ reference(theta)
            if edit === :set
                set!(state, spec.theta, x)
            elseif edit === :mutate
                mutate!(t -> copyto!(t, x), state, spec.theta)
            else
                copyto!(theta, x)
                touch!(state, spec.theta)
            end
            @test get!(state, spec.y) ≈ reference(x)
            @test get!(state, spec.s) ≈ sum(x .* (2 .* w .+ offset))
            if spec === rs_state
                @test get!(state, spec.a) == [2.25, 4.25]
                @test get!(state, spec.b) == 2 .* (x .+ 1) .+ offset
                set!(state, spec.w, [2.0, 3.0])
                @test get!(state, spec.y) ≈ sum(x .* [4.25, 6.25]) + sum(2 .* (x .+ 1) .+ offset)
            end
        end
    end
end
@kernel rs_state_plate(theta, w) = begin
    a = plate(w) do x
        buffered(x)
    end
    s = sum(theta .* a[1])
    b = buffered(theta .+ 1)
    y = s + sum(b)
end
@testset "an indexed update also keeps the cell" for prep in (prepare_reactive, prepare_reactive_nonallocating)
    p = prep(rs_state_plate)
    state = p([0.1, 0.2], [[1.0, 2.0]])
    get!(state, rs_state_plate.y)
    w, x = [0.7, 0.8], [0.4, 0.5]
    mutate!(v -> (v[1] = w), state, rs_state_plate.w, 1)
    @test get!(state, rs_state_plate.b) == fresh([1.1, 1.2])
    set!(state, rs_state_plate.theta, x)
    @test get!(state, rs_state_plate.y) ≈ sum(x .* fresh(w)) + sum(fresh(x .+ 1))
    @test only(get!(state, rs_state_plate.a)) == fresh(w)

    # Multiple indexed writes use the same cell kernel. Each stored entry
    # must survive the other writes, including a repeated index.
    state = p([0.1, 0.2], fill([1., 2.], 3))
    get!(state, rs_state_plate.y)
    rows = [[0.7, 0.8], [1., 2.], [1.2, 0.9]]
    mutate!(state, rs_state_plate.w, [3, 1, 3]) do v
        v[3], v[1] = rows[3], rows[1]
    end
    set!(state, rs_state_plate.theta, x)
    get!(state, rs_state_plate.y)
    @test get!(state, rs_state_plate.a) == fresh.(rows)
end

# The first call supplies the destination of every later update. Even a
# registered destination method must never be handed the function's buffer.
state_registered(x) = buffered(x)
MutatingFunctions.apply!!(dest::V, ::typeof(state_registered), x::V) = (dest .= 2 .* x .+ 0.1; dest)
function rs_update!(state, h, x, a)
    set!(state, h, x)
    get!(state, a)
end
function rs_check_slots(state, h, a, b, expected)
    x = [0.4, 0.5]
    first = get!(state, a)
    last = get!(state, b)
    @test first == expected([1.0, 2.0])
    @test first !== last
    @test first !== BUFFER && last !== BUFFER
    @test rs_update!(state, h, x, a) === first
    @test (@allocated rs_update!(state, h, x, a)) == 0
    @test first == expected(x)
    @test last == expected([3.0, 4.0])
end
@testset "typed reactive destinations" for op in (copy, buffered, state_registered)
    graph = Graph()
    h, w, a, b = (value!(graph, k, V) for k in (:h, :w, :a, :b))
    add!(graph, h => a, op)
    add!(graph, w => b, op)
    p = prepare_reactive_nonallocating(graph; have = (h, w), want = (a, b))
    rs_check_slots(p([1.0, 2.0], [3.0, 4.0]), statevalue(p, h), statevalue(p, a), statevalue(p, b),
                   op === copy ? identity : fresh)
    # A previous destination can itself become a source, even one the
    # recipe about to refill the destination does not read.
    for source in (h, w)
        state = p([1.0, 2.0], [3.0, 4.0])
        prior = get!(state, a)
        saved = copy(prior)
        set!(state, source, prior)
        source === h || set!(state, h, [0.4, 0.5])
        updated = get!(state, a)
        @test get!(state, source) == saved
        @test updated !== get!(state, source)
        @test updated == (op === copy ? identity : fresh)(get!(state, h))
    end
end

@testset "a HAVE can hold another slot's destination through a view" begin
    graph = Graph()
    h, a = value!(graph, :h, V), value!(graph, :a, V)
    w, b = value!(graph, :w, Any), value!(graph, :b, Any)
    add!(graph, h => a, reverse)
    add!(graph, w => b, identity)
    p = prepare_reactive_nonallocating(graph; have = (h, w), want = (a, b))
    for wrap in (identity, x -> view(x, 2:2), x -> (; payload = (view(x, 1:1),)))
        state = p([1.0, 2.0], nothing)
        prior = get!(state, a)
        set!(state, w, wrap(prior))
        set!(state, h, [3.0, 4.0])
        @test get!(state, a) == [4.0, 3.0]
        @test prior == [2.0, 1.0]
        next = get!(state, a)
        set!(state, h, [5.0, 6.0])
        @test get!(state, a) === next
        @test get!(state, a) == [6.0, 5.0]
    end
end

@kernel rs_batched_number(x::Float64, w::V) = begin a = buffered(w); s = x * a[1]; b = buffered(w .* x); y = s + b[2] end
@testset "batched numbers" begin
    xs = [0.1, 0.5, 0.9]
    want = [x * fresh(W)[1] + fresh(W .* x)[2] for x in xs]
    @test prepare_batched(rs_batched_number; batched = :x)(xs, W) ≈ want
    @test vectorize(prepare(rs_batched_number); batched = :x)(xs, W) ≈ want
end
# Each position reads the shared result before calling the same function on its own input.
# Two readers make the scan keep its trajectory. A single reader can run the scan itself.
@kernel rs_shared_scan(theta, w, scale) = begin
    p = scan(w; init = 0.0) do c, x
        (c + x, buffered(x .* w))
    end
    l = p[end]
    n = length(p)
    s = sum(theta .* l) * n
    y = s + scale * sum(buffered(theta))
end
@kernel rs_shared_pipe(theta, w, g) = begin
    p = plate(w[1:1]) do x
        (w .* x) |> g
    end
    s = sum(theta .* p[1])
    y = s + sum(g(theta))
end
@kernel rs_shared_map(theta, w, g) = begin
    p = scan(w; init = 0.0) do c, x
        (c + x, map(g, (w .* x,)))
    end
    l = last(p)
    s = sum(theta .* l[1])
    y = s + sum(theta |> g)
end
@kernel rs_shared_slice(theta, w, g) = begin
    p = scan(w[1:1]; init = w) do c, x
        q = g(c .* x)
        (q, q)
    end
    l = p[1:1]
    s = sum(theta .* l[1])
    y = s + sum(g(theta))
end
@testset "shared entries across positions: $name" for (name, spec, extra, julia) in (
        ("materialized scan", rs_shared_scan, (; scale = 1.5),
            (h, w) -> sum(h .* fresh(last(w) .* w)) * length(w) + 1.5 * sum(fresh(h))),
        ("pipe in a plate", rs_shared_pipe, (; g = buffered),
            (h, w) -> sum(h .* fresh(first(w) .* w)) + sum(fresh(h))),
        ("slice of arrays", rs_shared_slice, (; g = buffered),
            (h, w) -> sum(h .* fresh(first(w) .* w)) + sum(fresh(h))),
        ("map in a scan", rs_shared_map, (; g = buffered),
            (h, w) -> sum(h .* fresh(last(w) .* w)) + sum(fresh(h))))
    theta = [0.1 0.4 0.7; 0.2 0.5 0.8]
    schedule = NativeScheduling(chunk_size = 2, workers = 1)
    for (bound, args) in ((NamedTuple(), values(extra)), (extra, ()))
        scalar = prepare(spec; bound)
        for reuse in (false, true), options in ((;), (; schedule))
            k = vectorize(scalar; batched = :theta, reuse, options...)
            for (positions, w) in ((theta, W), (reverse(theta; dims = 2), W2))
                @test k(positions, w, args...) ≈ [julia(h, w) for h in eachcol(positions)]
            end
        end
    end
    fixed = prepare(spec; bound = (; w = W, extra...))
    k = vectorize(fixed; batched = :theta, reuse = true)
    for positions in (theta, reverse(theta; dims = 2))
        @test k(positions) ≈ [julia(h, W) for h in eachcol(positions)]
    end
end

plus_one(v) = sum(v) + 1.0
@kernel rs_number_slice(theta, w::V) = begin
    p = scan(w; init = 0.0) do c, x
        q = number(0.1c + x)
        (q, q)
    end
    l = p[2:end]
    y = sum(l .* theta[1]) + number(theta[2])
end
@kernel rs_number_broadcast(theta, w::V) = begin
    a = number.(w)
    s = sum(a)
    y = s * theta[1] + sum(logistic.(a .* theta[2]))
end
@kernel rs_number_key(theta, rows) = begin
    y = sum(plate(rows) do row
        v = plate(row) do x
            number(x)
        end
        theta[1] * plus_one(v)
    end)
end
@testset "shared arrays of numbers keep their own storage" begin
    theta = [0.1 0.4 0.7; 0.2 0.5 0.8]
    w = collect(range(0.1, 2.0; length = 2000))
    path = accumulate((c, x) -> number(0.1c + x), w; init = 0.0)
    a = number.(w)
    for (spec, julia) in ((rs_number_slice, h -> sum(path[2:end]) * h[1] + number(h[2])),
                          (rs_number_broadcast, h -> sum(a) * h[1] + sum(logistic.(a .* h[2]))))
        k = vectorize(prepare(spec); batched = :theta, reuse = true)
        @test @inferred(k(theta, w)) ≈ julia.(eachcol(theta))
        @test allocated_after(k, theta, w) < sizeof(w) ÷ 2
        scheduled = vectorize(prepare(spec); batched = :theta, schedule = NativeScheduling(chunk_size = 3, workers = 1))
        @test scheduled(theta, w) ≈ julia.(eachcol(theta))
        @test allocated_after(scheduled, theta, w) < 3 * sizeof(w) ÷ 2
    end
    # Each row of the inner plate keys a shared call. Its loop still runs inline,
    # allocating one array per row plus the table, as it does for plain arithmetic.
    rows = [w[1:50] .+ (i % 3) for i in 1:30]
    k = vectorize(prepare(rs_number_key); batched = :theta, reuse = true)
    @test k(theta, rows) ≈ theta[1, :] .* sum(plus_one(number.(row)) for row in rows)
    @test allocated_after(k, theta, rows) < 3 * sum(sizeof, rows)
end
# A call for a new key needs a copy before another call overwrites the
# buffer. The finished plate can keep those copies, including repeated keys.
const SHARED_BUFFER = zeros(2000)
shared_vector(row) = (SHARED_BUFFER .= row; SHARED_BUFFER)
@kernel rs_shared_vector(theta, rows) = begin
    y = sum(plate(rows) do row
        v = shared_vector(row)
        v[1] * theta[1] + v[2] * theta[2]
    end)
end
@testset "shared entries are copied once per distinct row" begin
    theta = [0.1 0.4 0.7; 0.2 0.5 0.8]
    rows = [[x] for x in repeat([1.0, 2.0, 3.0], 10)]
    k = vectorize(prepare(rs_shared_vector); batched = :theta, reuse = true)
    @test k(theta, rows) ≈ sum(only, rows) .* sum.(eachcol(theta))
    @test allocated_after(k, theta, rows) < 6 * sizeof(SHARED_BUFFER)
end
# One object stands for one value where cells share a call, so a call that reads such an array is computed for
# each of its values.
@kernel rs_read_shared(theta, t, g) = begin c = plate(t) do x; v = g(x); plus_one(v); end; y = theta[1] * sum(c) end
@kernel rs_read_shared_mapped(theta, t, g) = begin c = plate(t) do x; v = map(g, (x,)); plus_one(v[1]); end; y = theta[1] * sum(c) end
@kernel rs_read_shared_record(theta, t, g) = begin c = plate(t) do x; v = (; a = g(x)); plus_one(v.a); end; y = theta[1] * sum(c) end
@kernel rs_read_shared_twice(theta, t, g) = begin c = plate(t) do x; v = g(x); u = plus_one(v); u + sum(v); end; y = theta[1] * sum(c) end
@testset "cells that share a call of an overwritten array: $name" for (name, kernel, cell) in (
        ("a call", rs_read_shared, plus_one), ("a function of Julia", rs_read_shared_mapped, plus_one),
        ("a record", rs_read_shared_record, plus_one), ("two reads", rs_read_shared_twice, v -> plus_one(v) + sum(v)))
    thetas, t = [0.1 0.4 0.7; 0.2 0.5 0.8], [[1.0, 2.0], [3.0, 5.0], [1.0, 2.0], [4.0, 1.0]]
    want = [h[1] * sum(cell(fresh(x)) for x in t) for h in eachcol(thetas)]
    for g in (buffered, fresh, PROGRAM)
        @test [prepare(kernel)(h, t, g) for h in eachcol(thetas)] ≈ want
        for reuse in (false, true)
            k = vectorize(prepare(kernel); batched = :theta, reuse)
            @test k(thetas, t, g) ≈ want
            @test k(thetas, t, g) ≈ want
        end
        @test vectorize(prepare(kernel; bound = (; t, g)); batched = :theta)(thetas) ≈ want
    end
end

# A program that is an argument can read an earlier result of the borrowed batch: as bound
# data, or as a global that its source names. The batch then leaves that array as it is.
const LENT_THETAS, LENT_ROWS = [1.0 2.0; 3.0 4.0], [[1.0, 2.0], [3.0, 5.0]]
const LENT = vectorize(prepare(rs_read_shared); batched = :theta, reuse = true)
const LENT_RESULT = LENT(LENT_THETAS, LENT_ROWS, PROGRAM)
@kernel rs_shifted(x::V, shift::V) = begin y = x .+ shift end
@kernel rs_shifted_by_global(x::V) = begin y = x .+ LENT_RESULT end
@testset "a borrowed result that the next call's program reads" begin
    @test ReactiveKernels._replicated_aliases(PROGRAM(LENT_ROWS[1]), (PROGRAM,))
    @test !ReactiveKernels._replicated_aliases(zeros(2), (PROGRAM,))
    other = copy(LENT)
    bound = other(LENT_THETAS, LENT_ROWS, PROGRAM)
    for (k, previous, program) in (
            (other, bound, prepare_nonallocating(rs_shifted; bound = (; shift = bound))),
            (LENT, LENT_RESULT, prepare_nonallocating(rs_shifted_by_global)))
        # Without such a program, the next call fills the same array.
        @test k(LENT_THETAS, LENT_ROWS, PROGRAM) === previous
        saved = copy(previous)
        result = k(LENT_THETAS, LENT_ROWS, program)
        @test result ≈ LENT_THETAS[1, :] .* sum(plus_one(x .+ saved) for x in LENT_ROWS)
        @test previous == saved && !Base.mightalias(previous, result)
    end
end

# A scan of which only one entry is read gives that entry itself.
@kernel rs_scan_entry(x::V, w::V, s::V, t::Vector{V}) = begin
    y = sum(plate(t) do ti; p = scan(s; init = 0.0) do r, a; (r + a, buffered(a .* w)); end; sum(p[end] .* ti) + sum(buffered(x .* ti)); end)
end
@kernel rs_scan_state(x::V, w::V, s::V, t::Vector{V}) = begin
    y = sum(plate(t) do ti; p = scan(s; init = w) do r, a; q = buffered(a .* w); (q, q); end; l = p[end]; sum(l .* ti) + sum(buffered(x .* ti)); end)
end
@kernel rs_scan_first(x::V, w::V, s::V, t::Vector{V}) = begin
    y = sum(plate(t) do ti; p = scan(s; init = 0.0) do r, a; (r + a, buffered(a .* w)); end; sum(p[1] .* ti) + sum(buffered(x .* ti)); end)
end
# The entries of several steps are one array, in plain Julia too, so the first is read of a scan of one step.
@testset "an entry of a scan in a cell: $name" for (name, kernel, s) in (
        ("the last", rs_scan_entry, [1.5, 0.5, 0.8]), ("the last state", rs_scan_state, [1.5, 0.5, 0.8]), ("the first", rs_scan_first, [1.5]))
    inputs = (; x = [0.4, 0.3], w = W, s, t = [[1.0, 2.0], [3.0, 5.0], [1.0, 2.0]])
    want = sum(sum(fresh(last(s) .* W) .* ti) + sum(fresh(inputs.x .* ti)) for ti in inputs.t)
    for prepared in (prepare, prepare_nonallocating), names in ((), (:t,), (:s,), (:w, :s), (:w, :s, :t), (:x, :w, :s, :t))
        rest = [v for (name, v) in pairs(inputs) if !(name in names)]
        k = prepared(kernel; bound = NamedTuple{names}(inputs))
        @test k(rest...) ≈ k(rest...) ≈ want
    end
end
# With one cell the total of a plate, and its first entry, are the array of that cell.
@kernel rs_one_cell(x::V, w::V, one::V) = begin
    t = sum(plate(one) do a; buffered(a .* x); end)
    y = sum(t .* w) + sum(buffered(w))
end
@kernel rs_one_entry(x::V, w::V, one::V) = begin
    p = plate(one) do a; buffered(a .* x); end
    t = p[1]
    y = sum(t .* w) + sum(buffered(w))
end
@kernel rs_one_cell_inside(x::V, w::V, one::V) = begin
    y = sum(plate(x) do b; t = sum(plate(one) do a; buffered(a .* b .* W2); end); sum(t .* w) + sum(buffered(w .* b)); end)
end
@kernel rs_one_entry_shared(x::V, w::V, one::V) = begin
    y = sum(plate(x) do b; p = plate(one) do a; buffered(a .* w); end; t = p[1]; sum(t .* b) + sum(buffered(w .* b)); end)
end
@testset "a plate of one cell: $name" for (name, kernel, want) in (
        ("its total", rs_one_cell, sum(fresh(1.5 .* Q) .* W) + sum(fresh(W))),
        ("its entry", rs_one_entry, sum(fresh(1.5 .* Q) .* W) + sum(fresh(W))),
        ("its total in a cell", rs_one_cell_inside, sum(sum(fresh(1.5 .* b .* W2) .* W) + sum(fresh(W .* b)) for b in Q)),
        ("its entry for all cells", rs_one_entry_shared, sum(sum(fresh(1.5 .* W) .* b) + sum(fresh(W .* b)) for b in Q)))
    inputs = (; x = Q, w = W, one = [1.5])
    for prepared in (prepare, prepare_nonallocating), names in ((), (:one,), (:x, :one), (:w, :one), (:x, :w, :one))
        rest = [v for (name, v) in pairs(inputs) if !(name in names)]
        k = prepared(kernel; bound = NamedTuple{names}(inputs))
        @test k(rest...) ≈ k(rest...) ≈ want
    end
end
@testset "`prepare_nonallocating` keeps the copy's array" begin
    @test warm(prepare_nonallocating(rs_scan_buffered), Q, W, 3) == 0
    @test warm(prepare_nonallocating(rs_scan_PROGRAM), Q, W, 3) == 0
end

end
