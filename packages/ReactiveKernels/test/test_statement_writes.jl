module StatementWriteTests
# The statements of a kernel are pure: one that writes into an array which another
# statement makes, or which comes from outside a scan step or a plate cell, is
# refused where it is written. Its own arrays a statement may write into.
using ReactiveKernels, LinearAlgebra, Random, Test
const RK = ReactiveKernels
const V = Vector{Float64}

raise!(a, by) = (a[1] += by; sum(a))
raise_by!(by, a) = (a[1] += by; sum(a))    # writes into its second argument
scale_by(a) = b -> a .* b

refusal(definition) = refusal(() -> Core.eval(@__MODULE__, definition))
refusal(build::Function) = try
    build()
    "accepted"
catch e
    e = e isa LoadError ? e.error : e
    e isa ArgumentError ? e.msg : rethrow()
end

# CONTRIBUTING.md, “Pure kernels and generated writes”. Each of the first
# three statements writes v into x in Julia.
@testset "which array a statement writes into" begin
    written(ex) = statement_writes(ex, @__MODULE__, (:x,))
    for ex in (
        :(begin b = copy(x); (b[1], b) = (v, x) end),
        :(begin p = (x, v); fill!(p...) end),
        :(begin b = copy(x); f() = (b = x; v); b[1] = f() end),
        # A call on the right delays the assignment to b until after the store.
        :(begin b = x; (b[1], b) = (v, copy(x)) end),
        :(begin b = copy(x); (b, b[1]) = (x, v) end),
        :(begin p = (abs, x, copy(x)); map!(p...) end),
        :(begin p = (x, v); q = p; fill!(q...) end),
        :(begin p = (copy(x), v); p = (x, v); fill!(p...) end),
        :(begin f() = (b = x; v); b = copy(x); b[1] = f() end),
        :(begin b = copy(x); f(a) = (b = a; v); b[1] = f(x) end),
        :(begin b = copy(x); f = () -> (b = x; v); g = f; b[1] = g() end),
        :(begin b = copy(x); f() = (b = x); f(); b[1] = v end),
    )
        @test written(ex) == [:x]
        k = :(@kernel k(x::V, v::Float64) = begin z = begin $ex; sum(x) end end)
        @test occursin("writes into `x`, an input of the kernel", refusal(k))
    end
    for ex in (
        :(begin b = copy(x); (b[1], b) = (v, identity(x)) end),
        :(begin b = copy(x); (b[1], b, c) = (v, x, b) end),
        :(begin b = copy(x); (b, b[1]) = (copy(x), v) end),
        :(begin p = (copy(x), v); fill!(p...) end),
        :(begin p = (copy(x), x); copyto!(p...) end),
        :(begin p = (x, v); p = (copy(x), v); fill!(p...) end),
        :(begin b = copy(x); f() = (b = x); b[1] = v end),
        :(begin b = copy(x); f(b) = (b = x; v); b[1] = f(x) end),
        :(begin b = copy(x); f() = (local b = x; v); b[1] = f() end),
        :(begin b = copy(x); f(a) = (b = a; v); b[1] = f(copy(x)) end),
    )
        @test isempty(written(ex))
        k = :(@kernel k(x::V, v::Float64) = begin z = begin $ex; sum(x) end end)
        @test macroexpand(@__MODULE__, k) isa Expr
    end
end

@testset "Julia functions that can return or share their argument" begin
    for f in (:(*(reshape(a, 1, :))), :(dropdims(reshape(a, 1, :); dims = 1)))
        for (src, expected) in ((:x, [:x]), (:(copy(x)), Symbol[]))
            ex = :(begin a = $src; b = $f; b[1] = v end)
            @test statement_writes(ex, @__MODULE__, (:x,)) == expected
            k = :(@kernel k(x::V, v::Float64) = begin z = begin $ex; sum(x) end end)
            if isempty(expected)
                @test macroexpand(@__MODULE__, k) isa Expr
            else
                @test occursin("writes into `x`", refusal(k))
            end
        end
    end
    @test isempty(statement_writes(:(begin b = +x; b[1] = v end), @__MODULE__, (:x,)))
    @test isempty(statement_writes(:(begin b = x + x; b[1] = v end), @__MODULE__, (:x,)))
    @test isempty(statement_writes(:(begin b = g(x); b[1] = v end), @__MODULE__, (:x,)))
end

function converted(T, float)
    @kernel k(x::T) = begin
        z = begin b = float(x); b[1] = 0.5; sum(b) end
    end
    k
end
@testset "only a declared type establishes a type-dependent alias" begin
    for (f, shared, separate) in (
        (:float, V, Vector{Int}), (:real, V, Vector{ComplexF64}), (:conj, V, Vector{ComplexF64}),
        (:complex, Vector{ComplexF64}, V), (:permutedims, V, Matrix{Float64}),
        (:(Base.broadcastable), V, Set{Float64}),
        (:(Base.materialize), V, typeof(Base.broadcasted(identity, [1.0]))),
        (:values, V, nothing),
    )
        ex = :(begin b = $f(x); b[1] = v; sum(b) end)
        @test isempty(statement_writes(ex, @__MODULE__, (:x,)))
        def = :(k(x::T, v::Float64) = begin z = $ex end)
        build(T) = KernelSpec(def; mod = @__MODULE__, bindings = (; T))
        @test_throws "writes into `x`, an input of the kernel" build(shared)
        @test build(Any) isa KernelSpec
        if separate !== nothing
            @test build(separate) isa KernelSpec
        end
        fresh = :(k(x::T, v::Float64) = begin z = begin b = $f(copy(x)); b[1] = v; sum(b) end end)
        @test KernelSpec(fresh; mod = @__MODULE__, bindings = (; T = shared)) isa KernelSpec
    end
    @test_throws "writes into `x`" converted(V, float)
    @test converted(V, copy) isa KernelSpec
    counts = [1, 2]
    @test prepare(converted(Vector{Int}, float); want = :z)(counts) == 2.5
    @test counts == [1, 2]
    @kernel matrix_copy(x::V) = begin
        z = begin m = permutedims(reshape(x, 2, :)); m[1, 1] = 0.0; sum(m) end
    end
    x = [1.0, 2.0]
    @test prepare(matrix_copy; want = :z)(x) == 2.0
    @test x == [1.0, 2.0]
end

@testset "a conversion in a loop keeps the same possible alias across passes" begin
    for f in (:float, :(Base.float))
        def = :(k(x::T) = begin
            z = begin
                b = copy(x)
                for i in 1:2
                    b = $f(x)
                end
                b[1] = 0.5
                sum(b)
            end
        end)
        @test_throws "writes into `x`" KernelSpec(def; mod = @__MODULE__, bindings = (; T = V))
        fresh = KernelSpec(def; mod = @__MODULE__, bindings = (; T = Vector{Int}))
        counts = [1, 2]
        @test prepare(fresh; want = :z)(counts) == 2.5
        @test counts == [1, 2]
    end
end

@testset "a name local to the statement hides the outer function" begin
    for body in (
        :(let copy = identity; b = copy(x); b[1] = v; sum(x) end),
        :(let similar = identity; b = similar(x); b[1] = v; sum(x) end),
        :(let copy = Base.copy; copy = identity; b = copy(x); b[1] = v; sum(x) end),
        :(let copy = Base.copy; f() = (copy = identity); f(); b = copy(x); b[1] = v; sum(x) end),
    )
        @test statement_writes(body, @__MODULE__, (:x,)) == [:x]
        k = :(@kernel k(x::V, v::Float64) = begin z = $body end)
        @test occursin("writes into `x`, an input of the kernel", refusal(k))
    end
    for body in (
        :(let copy = Base.copy; b = copy(x); b[1] = v; sum(x) end),
        :(let similar = Base.similar; b = similar(x); b[1] = v; sum(x) end),
        :(let copy = identity; b = Base.copy(x); b[1] = v; sum(x) end),
        :(let g = identity; b = g(x); b[1] = v; sum(x) end),
    )
        @test isempty(statement_writes(body, @__MODULE__, (:x,)))
        k = :(@kernel k(x::V, v::Float64) = begin z = $body end)
        @test macroexpand(@__MODULE__, k) isa Expr
    end
end

module ObjectBindings
using ReactiveKernels
const copy = identity
end
@testset "copy in a kernel object's defaults and methods" begin
    # An indexed assignment excludes the entire method from pure endpoints
    # before the write check. Use a dotted update to reach that check below.
    indexed = :(object(x::Vector{Float64}) = begin
        total(t::Float64)::Float64 = begin
            s = begin b = copy(x); b[1] = t; sum(x) end
            return s
        end
    end)
    @test_throws "requires a pure endpoint for :total" kernel_from_expr(
        indexed; mod = @__MODULE__, bindings = (; copy = identity))
    for definition in (
        :(object(x::Vector{Float64}, s = begin b = copy(x); b[1] = 7.0; sum(x) end) = begin
            total(t::Float64)::Float64 = sum(x) + t + s
        end),
        :(object(x::Vector{Float64}) = begin
            total(t::Float64)::Float64 = begin
                s = begin b = copy(x); b .+= t; sum(x) end
                return s
            end
        end),
    )
        k = :(@kernel $definition)
        @test macroexpand(@__MODULE__, k) isa Expr
        @test_throws "writes into `x`" macroexpand(ObjectBindings, k)
        @test_throws "writes into `x`" kernel_from_expr(definition; mod = @__MODULE__, bindings = (; copy = identity))
    end
end

function captured_copy(copy)
    @kernel k(x::V) = begin
        z = begin b = copy(x); b[1] = 7.0; sum(x) end
    end
    k
end
function captured_similar(similar)
    @kernel k(x::V) = begin
        z = begin b = similar(x); b[1] = 7.0; sum(x) end
    end
    k
end
function rebound_copy(copy)
    k = @kernel begin
        x::V
        z = begin b = copy(x); b[1] = 7.0; sum(x) end
    end
    copy = identity
    k
end
function captured_default(copy)
    @kernel k(x::V, s = begin b = copy(x); b[1] = 7.0; sum(x) end) = begin
        z = sum(x) + s
    end
    k
end
function captured_cell(copy)
    @kernel k(xs::Vector{V}) = begin
        ys = plate(xs) do x
            z = begin b = copy(x); b[1] = 7.0; sum(x) end
            z
        end
    end
    k
end
function explicit_copy(copy)
    @kernel k(x::V) = begin
        z = begin b = Base.copy(x); b[1] = 7.0; sum(x) end
    end
    k
end
@testset "the captured function is checked when the kernel is built" begin
    for make in (captured_copy, captured_similar)
        @test_throws "writes into `x`, an input of the kernel" make(identity)
        @test_throws "writes into `x`, an input of the kernel" make(_ -> error("called the argument"))
    end
    @test_throws "writes into `x`, an input of the kernel" rebound_copy(copy)
    @test_throws "writes into `x`, an argument of the kernel" captured_default(identity)
    @test_throws "writes into `x`, an argument of a plate cell" captured_cell(identity)
    definition = :(k(x::V) = begin z = begin b = copy(x); b[1] = 7.0; sum(x) end end)
    before = RK._construction_evaluations()
    built = KernelSpec(definition; mod = @__MODULE__, bindings = (; copy))
    @test_throws "writes into `x`" KernelSpec(definition; mod = @__MODULE__, bindings = (; copy = identity))
    constructor = RK._stage_build(@__MODULE__, definition, 0)
    staged = RK._replay_build(constructor, @__MODULE__, [])
    @test RK._construction_evaluations() == before
    for k in (captured_copy(copy), captured_similar(similar), explicit_copy(identity), built, staged)
        x = [2.0]
        @test prepare(k; want = :z)(x) == 2.0
        @test x == [2.0]
        @test prepare(k; want = :z, bound = (; x))() == 2.0
        @test x == [2.0]
    end
end

# These authors wrote `b = copy(x)`, so the advice has to name the function, not only a new array.
module ReassignableNames
using ReactiveKernels
copy = Base.copy
end
module OwnCopy
using ReactiveKernels
copy(x) = x
end
@testset "the advice where `$f` may not be Julia's: $what" for (what, f, build) in (
    ("a name of the kernel", :copy, () -> Core.eval(@__MODULE__, :(@kernel k(x::V, copy) = begin
        z = begin b = copy(x); b[1] = 7.0; sum(x) end
    end))),
    ("another function of the module", :copy, () -> Core.eval(OwnCopy, :(@kernel k(x::Vector{Float64}) = begin
        z = begin b = copy(x); b[1] = 7.0; sum(x) end
    end))),
    ("another function around the kernel", :copy, () -> captured_copy(identity)),
    ("a name that the function around the kernel assigns again", :copy, () -> rebound_copy(copy)),
    ("a name that the module can assign again", :copy, () -> Core.eval(ReassignableNames, :(@kernel k(x::Vector{Float64}) = begin
        z = begin b = copy(x); b[1] = 7.0; sum(x) end
    end))),
    ("another function around the kernel", :similar, () -> captured_similar(identity)),
)
    message = refusal(build)
    @test startswith(message, "@kernel: `") && occursin("` writes into `x`, an input of the kernel.", message)
    @test occursin("`$f` is not certain to be Julia's own here", message)
    @test occursin("Write `Base.$f` in place of `$f`.", message)
    @test !occursin("Make the array and write into it", message)
end
@testset "the advice where the module's `copy` is known to return its argument" begin
    message = refusal(() -> Core.eval(ObjectBindings, :(@kernel k(x::Vector{Float64}) = begin
        z = begin b = copy(x); b[1] = 7.0; sum(x) end
    end)))
    @test occursin("for example `y = begin a = Base.copy(x); a[1] = 0.0; sum(a) end`.", message)
end

@testset "refused: $(name)" for (name, written, whose, definition) in (
    ("a write between two reads", :buf, "another statement makes", :(@kernel k(w::V) = begin
        buf = exp.(w)
        s = begin buf[1] += 1.0; sum(buf) end
        y = log.(buf) .+ s
    end)),
    ("in a scan step", :buf, "another statement makes", :(@kernel k(x::V, w::V) = begin
        ys = scan(x, Ref(w); init = 0.0) do c, item, w
            buf = copy(w)
            s = begin buf[1] += item; sum(buf) end
            next = c + s
            (next, next)
        end
    end)),
    ("in a plate cell", :buf, "another statement makes", :(@kernel k(x::V, w::V) = begin
        ys = plate(x, Ref(w)) do item, w
            buf = copy(w)
            s = begin buf[1] += item; sum(buf) end
            s
        end
    end)),
    ("a scan's carry", :c, "an argument of a scan step", :(@kernel k(x::V, w::V) = begin
        ys = scan(x; init = w) do c, item
            s = begin c .+= item; sum(c) end
            (c, s)
        end
    end)),
    ("a shared argument", :w, "an argument of a plate cell", :(@kernel k(x::V, w::V) = begin
        ys = plate(x, Ref(w)) do item, w
            begin w[1] = item; sum(w) end
        end
    end)),
    ("a captured array", :buf, "outside a plate cell", :(@kernel k(x::V, w::V) = begin
        buf = copy(w)
        ys = plate(x) do item
            begin buf[1] = item; sum(buf) end
        end
    end)),
    ("in an @plate loop", :buf, "outside an `@plate for` body", :(@kernel k(x::V, w::V) = begin
        buf = copy(w)
        @plate for i in eachindex(x)
            y[i] = begin buf[1] = x[i]; sum(buf) end
        end
    end)),
    ("an input", :x, "an input of the kernel", :(@kernel k(x::V) = begin
        z = begin x .+= 1; sum(x) end
    end)),
    ("an input's entry", :rows, "an input of the kernel", :(@kernel k(rows::Vector{V}) = begin
        z = begin rows[1][1] = 0.0; sum(rows[1]) end
    end)),
    ("a selected input", :x, "an input of the kernel", :(@kernel chosen(flag::Bool, x::V, w::V) = begin
        y = sort!(ifelse(flag, x, w))
    end)),
    ("while computing the function to call", :x, "an input of the kernel", :(@kernel scaled(x::V, v::Float64) = begin
        y = scale_by(sum(sort!(x)))(v) + sum(x)
    end)),
    ("through a name set while computing the function", :x, "an input of the kernel", :(@kernel alias_sum(x::V) = begin
        y = (a = x; sum)(sort!(a))
    end)),
    ("an input at an integer index", :x, "an input of the kernel", :(@kernel appended(x::Vector{V}, k::Int, z::V) = begin
        before = sum(x[k])
        y = append!(x[k], z)
    end)),
    ("an input in a later pass of a loop", :x, "an input of the kernel", :(@kernel k(x::V) = begin
        z = begin
            y = zeros(length(x))
            for _ in 1:2
                y[1] = 1.0
                y = x
            end
            sum(y)
        end
    end)),
    ("in a branch", :buf, "another statement makes", :(@kernel k(w::V) = begin
        buf = copy(w)
        s = if w[1] > 0
            buf[1] = 0.0
            1.0
        else
            0.0
        end
        y = s + sum(buf)
    end)),
    ("an array that an @plate loop makes", :y, "another statement makes", :(@kernel k(x::V) = begin
        @plate for i in eachindex(x)
            y[i] = 2 * x[i]
        end
        s = begin y[1] = 0.0; sum(y) end
        z = s + sum(y)
    end)),
    ("the carry of an @scan loop", :c, "whose entries the loop makes once each", :(@kernel k(x::V, w::V) = begin
        @scan begin
            c[1] = w
            for i in 2:length(x)
                c[i] = begin c[i - 1] .+= x[i]; copy(c[i - 1]) end
            end
        end
    end)),
    ("the carry of an @scan loop under another name", :c, "whose entries the loop makes once each",
     :(@kernel k(x::V, w::V) = begin
        @scan begin
            c[1] = w
            for i in 2:length(x)
                c[i] = begin v = c[i - 1]; push!(v, x[i]) end
            end
        end
    end)),
    ("an entry of an @plate loop", :a, "whose entries the loop makes once each", :(@kernel k(rows::Vector{V}) = begin
        @plate for i in eachindex(rows)
            a[i] = rows[i]
            b[i] = sum(sort!(a[i]))
        end
    end)),
    ("an entry of an input taken apart", :rows, "an input of the kernel", :(@kernel k(rows::Vector{V}) = begin
        z = begin (a, b) = rows; a[1] = 0.0; sum(a) end
    end)),
    ("a function that names another argument first", :by, "call it in a function whose name has no `!`",
     :(@kernel k(w::V, by) = begin
        z = begin b = copy(w); raise_by!(by, b) end
    end)),
    ("a field taken in a cell", :a, "another statement makes", :(@kernel k(x::V) = begin
        ys = plate(x) do item
            (; a, b) = (a = [item], b = 1.0)
            s = begin a[1] = 0.0; sum(a) end
            s + sum(a) + b
        end
    end)),
    ("an input declared in the body", :a, "an input of the kernel", :(@kernel begin
        a::V
        total = begin a[1] += 1.0; sum(a) end
    end)),
    ("in a method's result", :buf, "endpoint `at` receives", :(@kernel k(w::V) = begin
        buf = copy(w)
        at(x::Float64) = begin
            t = 2x
            return begin buf .+= t; sum(buf) end
        end
    end)),
    ("in a method", :buf, "endpoint `at` receives", :(@kernel k(w::V) = begin
        buf = copy(w)
        at(x::Float64) = begin
            s = begin buf .+= x; sum(buf) end
            return s
        end
    end)),
)
    message = refusal(definition)
    @test occursin("writes into `$written`", message)
    @test occursin(whose, message)
    @test occursin("Make the array and write into it in one statement", message)
end

# CONTRIBUTING.md, “Pure kernels and generated writes” applies to the whole call.
@testset "writes while computing the function to call" begin
    written(ex) = RK._written_values(ex, @__MODULE__, Set((:x, :w)))
    for ex in (
        :(scale_by(first(fill!(x, 2.0)))(v)), :(scale_by(sum(sort!(x))).(w)),
        :(table[first(sort!(x))](v)), :(only(sort!(x)).f(v)), :((sort!(x); sin)(v)),
        :((flag ? scale_by(sum(sort!(x))) : sin)(v)), :((sort!(x); eps)()),
        :((() -> sum(sort!(x)))()), :((a -> sort!(a))(x)),
    )
        @test written(ex) == [:x]
    end
    # Julia computes the function before its arguments, including a do block.
    @test written(:((sort!(x); sum)(sort!(w)))) == [:x, :w]
    @test written(:((a = x; map)(w) do t; t + sum(sort!(a)) end)) == [:x]
    @test isempty(written(:((a = copy(x); sum)(sort!(a)))))
    # Calling a literal function runs its body after its arguments.
    @test written(:((t -> t + sum(sort!(w)))(first(sort!(x))))) == [:x, :w]
    @test isempty(written(:(scale_by(sum(x)).(w))))

    @kernel own_scale(x::V, v::Float64) = begin
        y = scale_by(first(sort!(copy(x))))(v) + first(x)
        return y
    end
    x = [8.0, 1.0, 2.0]
    @test prepare(own_scale)(x, 5.0) == 13.0
    @test x == [8.0, 1.0, 2.0]
end

# Inside a helper the same write is refused when the kernel is prepared (docs/src/inputs.md).
@traceable sort_and_sum(x) = (a = x; sum)(sort!(a))
@traceable sort_and_broadcast(x) = (a = x; identity).(sort!(a))
@testset "a helper names its input while computing the function" begin
    @kernel sorted_sum(x::V) = begin
        y = sort_and_sum(x)
        return y
    end
    @kernel sorted_entries(x::V) = begin
        y = sort_and_broadcast(x)
        return y
    end
    for (kernel, advice) in ((sorted_sum, r"`sort_and_sum\(copy\(x\)\)`"), (sorted_entries, r"`sort_and_broadcast\(copy\(x\)\)`"))
        x = [8.0, 1.0, 2.0]
        @test_throws advice prepare(kernel)
        @test_throws advice prepare(kernel; bound = (; x))
        @test x == [8.0, 1.0, 2.0]
    end
end

# `write` is one statement's body, below `buf = 2 .* w` and `m = [w w]`.
@testset "refused: $write" for write in (
    :(buf[1] = 0.0), :(buf[1] += 1.0), :(buf .= 0.0), :(buf .+= w), :(@. buf = 2.0 * w), :(@inbounds buf[1] = 0.0),
    :(push!(buf, 1.0)), :(raise!(buf, 1.0)), :(raise!(view(buf, 1:1), 1.0)), :(Base.fill!(buf, 0.0)),
    :(map!(abs, buf, w)), :(map!(buf, w) do v; 2v end), :(mul!(buf, m, w[1:2])), :(lmul!(2.0, buf)),
    :(ldiv!(Diagonal(w), buf)), :(axpy!(2.0, w, buf)), :((buf[1], buf[2]) = (buf[2], buf[1])),
    :(begin b = buf; b[1] = 0.0 end), :(begin v = view(buf, 1:2); v .= 0.0 end), :(begin v = @view buf[1:2]; v .= 0.0 end),
    :(@views begin v = buf[1:2]; v .= 0.0 end), :(begin c = reshape(buf, 1, :); c[1, 1] = 0.0 end),
    :(for i in eachindex(buf); buf[i] = 0.0 end), :(for c in eachcol(m); c[1] = 0.0 end),
    :(let b = buf; b[1] = 0.0 end), :(begin b = w[1] > 0 ? buf : copy(buf); b[1] = 0.0 end),
    # A call can return the shared array itself, even under a second name.
    :(begin b = Base.ifelse(w[1] > 0, copy(w), buf); b[1] = 0.0 end),
    :(sort!(oftype(w, buf))), :(sort!(convert(Vector{Float64}, buf))),
    :(sort!(something(nothing, buf))), :(sort!(coalesce(missing, missing, buf))),
    :(sort!((buf, w)[1])), :(sort!(getindex((w, buf), 2))), :(sort!(last((w, buf)))),
    :(sort!(last((; a = w, b = buf)))), :((w, buf)[2][1] = 0.0),
    :(begin t = (buf, copy(w)); sort!(t[1]) end),
    # An unselected entry is evaluated too.
    :(sort!((copy(w), sort!(buf))[1])),
    :(begin b = buf; w[1] > 0 && (b[1] = 0.0) end), :(foreach(i -> buf[i] = 0.0, 1:2)),
    :(begin set(i) = (buf[i] = 0.0); set(1) end), :(sum(sort!(buf))), :(begin L = m'; L[1, 1] = 0.0 end),
    :(begin r = reinterpret(Int64, buf); r[1] = 0 end), :(m[:, 1] .= 0.0),
    # A function of the statement's own, and one passed on, that write into their argument.
    :(begin clear(a) = (a[1] = 0.0); clear(buf) end), :(begin f = a -> (a[1] = 0.0); f(buf) end),
    :(foreach(sort!, eachcol(m))), :(foreach(c -> c[1] = 0.0, eachcol(m))), :(foreach(eachcol(m)) do c; c[1] = 0.0 end),
    # The array comes after a function, or last.
    :(replace!(abs, buf)), :(unique!(abs, buf)), :(get!(buf, 1) do; 2.0 end), :(sum!(abs, buf, m)),
    :(BLAS.gemv!('N', 1.0, m, w, 0.0, buf)),
    # On one of the statement's paths.
    :(begin b = buf; w[1] > 2 && (b = copy(b)); b[1] = 0.0 end), :(for b in (2 .* w, buf); b[1] = 0.0; end),
    :(for (i, c) in enumerate(eachcol(m)); c[i] = 0.0; end),
    :(begin b = zeros(2); for _ in 1:2; b[1] = 1.0; b = buf; end end),
    :(begin a = copy(w); b = copy(w); for _ in 1:3; a[1] = 0.0; a = b; b = buf end end),
    :(begin b = copy(w); for i in 1:2; b[1] = 0.0; if i == 1; b = buf; continue end; b = copy(w) end end),
    :(begin b = copy(w); try; b = buf; catch; end; b[1] = 0.0 end),
    # An entry at a computed index, and one of several arrays in step.
    :(begin i = 1; c = eachcol(m)[i + 1]; c[1] = 0.0 end),
    :(for (c, v) in zip(eachcol(m), w); c[1] = v end), :(for (i, c) in pairs(eachcol(m)); c[i] = 0.0 end),
    # The function writes into the argument that Julia's own one does, and under any name.
    :(foreach(lmul!, w, eachcol(m))), :(sum(c -> c[1] = 0.0, eachcol(m))), :(rand!(buf, [1.0, 2.0])),
    :(begin f = @inline a -> (a[1] = 0.0); f(buf) end), :(begin f(a) = (a[1] = 0.0); g = f; g(buf) end),
    :(begin f(a) = (a[1] = 0.0); f(a, n) = n; f(buf) end),
    # Before the name stands for an array of the statement's own, or where it may not.
    :(begin buf .+= 1; buf = buf ./ 2; sum(buf) end), :(begin if w[1] > 0; buf = copy(buf) end; buf .+= 1.0 end),
    :(begin t = let buf = copy(buf); buf .-= 1.0; sum(buf) end; buf .+= t end),
)
    @test occursin("which another statement makes", refusal(:(@kernel k(w::V) = begin
        buf = 2 .* w
        m = [w w]
        s = begin $write; 0.0 end
        y = s + sum(buf) + sum(m)
    end)))
end

# The entries of `rows = [copy(w), 2 .* w]` are arrays, which `double!` writes into.
double!(a) = (a .*= 2.0; sum(a))
# A function as generated code names it.
named(name) = GlobalRef(name === :double! ? StatementWriteTests : Base, name)
@testset "refused, an entry: $write" for write in (
    :(double!(first(rows))), :(double!(Base.last(rows))),
    :(double!($(named(:getindex))(rows, 1))),
    # A function's parameter counts where it takes the entries of a range.
    :(plate(eachindex(rows)) do i; double!(rows[i]) end), :(plate(i -> double!(rows[i]), eachindex(rows))),
    :(plate(1:length(rows)) do i::Int; double!(rows[i]) end), :(plate(w, axes(rows, 1)) do v, i; v + double!(rows[i]) end),
    :(plate(eachindex(rows)) do i; t = double!(rows[i]); t + 1.0 end),
    :(plate(eachindex(rows)) do i; i > 1 ? double!(rows[i]) : 0.0 end),
    :(scan(eachindex(rows); init = 0.0) do c, i; t = c + double!(rows[i]); (t, t) end),
    :(map(eachindex(rows)) do i; double!(rows[i]) end), :(sum(i -> double!(rows[i]), eachindex(rows))),
    :(map((v, i) -> v + double!(rows[i]), w, 1:2)), :(map(((i, v),) -> v + double!(rows[i]), enumerate(w))),
    # A function named by a GlobalRef or a module, or given itself, is the one a Symbol names.
    :(map($(named(:double!)), rows)), :(map($double!, rows)), :(map(StatementWriteTests.double!, rows)),
    :(foreach($(named(:double!)), rows)), :($(named(:map))(double!, rows)),
    :(double!(rows[$(named(:lastindex))(rows)])), :(double!(rows[Base.lastindex(rows)])),
    :(begin i = 1; double!(rows[$(named(:+))(i, 1)]) end), :(for i in $(named(:(:)))(1, 2); double!(rows[i]) end),
)
    @test occursin(r"writes into `rows`, which (another statement makes|comes from outside a)", refusal(:(@kernel k(w::V) = begin
        rows = [copy(w), 2 .* w]
        s = $write
        y = sum(sum(rows))
    end)))
end
@testset "an input's array: $write" for (write, name) in (
    :(sort!(x[k + 1])) => :x, :(sort!(Base.getindex(x, k))) => :x,
    :(begin i = k; b = x[i]; b[1] += 1.0 end) => :x, :(sort!(only(x))) => :x,
    :(sort!((copy(z), z)[k])) => :z,
)
    message = refusal(:(@kernel indexed(x::Vector{V}, k::Int32, z::V) = begin
        y = $write
    end))
    @test occursin("writes into `$name`, an input of the kernel", message)
end
@testset "a vector index and a copy of one entry leave the inputs alone" begin
    @kernel selected(x::V, at::Vector{Int}, rows::Vector{V}, k::Int) = begin
        a = sort!(x[at])
        b = sort!(getindex(x, at))
        c = sort!(copy(rows[k]))
    end
    x, rows = [2.0, 1.0], [[4.0, 3.0]]
    @test prepare(selected; want = (:a, :b, :c))(x, [1, 2], rows, 1) ==
          ([1.0, 2.0], [1.0, 2.0], [3.0, 4.0])
    @test x == [2.0, 1.0]
    @test rows == [[4.0, 3.0]]
end
@testset "refused, an entry of what another statement of a cell makes" begin
    @test occursin("writes into `own`, which another statement makes", refusal(:(@kernel k(rows::Vector{V}) = begin
        ys = plate(eachindex(rows)) do i
            own = map(copy, rows)
            s = double!(own[i])
            s + sum(own[i])
        end
    end)))
end

@testset "accepted: $write" for (write, value) in (
    # The condition, type example and unselected tuple entries are not the result.
    :(double!(ifelse(mask[2], copy(w), copy(buf)))) => 6.0,
    :(double!(oftype(buf, copy(w)))) => 6.0,
    :(double!((copy(w), buf)[1])) => 6.0,
    :((copy(w), buf)[1][1] = 3.0; sum(w)) => 3.0,
    :(double!(last((buf, copy(w))))) => 6.0,
    :(double!(first(buf, 1)) + double!(last(buf, 1))) => 12.0,
    # Copies of entries, by index and through a GlobalRef, and entries of the statement's own array.
    :(sum(map(i -> double!(copy(rows[i])), eachindex(rows)))) => 18.0,
    :(sum(map($(named(:double!)), map(copy, rows)))) => 18.0,
    :(sum(map($(named(:sum)), rows))) => 9.0,
    :(own = map(copy, rows); sum(map(i -> double!(own[i]), eachindex(own)))) => 18.0,
    # The index is an array, so the entries are a new one.
    :(sum(map(at -> double!(buf[at]), ([1, 2], [2])))) => 20.0,
    # A parameter hides a name that counts.
    :(total = 0.0; for i in 1:2; total += sum(map(i -> double!(buf[i]), ([1], [2]))); end; total) => 24.0,
    # A branch that leaves through a GlobalRef.
    :(b = buf; if length(b) > 1; b = copy(b) else $(named(:error))("too short") end; b[1] = 0.0; sum(b)) => 4.0,
    # A new array under any name, the other statement's included.
    :(b = copy(buf); b[1] = 0.0; sum(b)) => 4.0,
    :(buf = copy(buf); buf[1] = 0.0; sum(buf)) => 4.0,
    :(b = buf; b = copy(b); b[1] = 0.0; sum(b)) => 4.0,
    :(b = buf[1:2]; b .= 1.0; sum(b)) => 2.0,
    :(at = [2, 1]; b = buf[at]; b[1] = 0.0; sum(b)) => 2.0,
    :(b = similar(buf); b .= buf .+ 1.0; sum(b)) => 8.0,
    :(b = zeros(2); copyto!(b, buf); sum(b)) => 6.0,
    :(b = zeros(2); raise!(b, buf[1])) => 2.0,
    :(b = zeros(2); mul!(b, m, buf); sum(b)) => 18.0,
    :(b = zeros(2); map!(abs, b, buf); sum(b)) => 6.0,
    :(b = zeros(2); map!(b, buf) do v; 2v end; sum(b)) => 12.0,
    :(b = [0.0]; let buf = b; buf[1] = 5.0; end; b[1]) => 5.0,
    :(out = Float64[]; add!(v) = push!(out, v); foreach(add!, buf); sum(out)) => 6.0,
    :(out = Float64[]; add!(v) = push!(out, sum(v)); add!(buf); sum(out)) => 6.0,
    :(sum(map(b -> (c = copy(b); c[1] = 0.0; sum(c)), [buf, w]))) => 6.0,
    :(total = 0.0; for v in buf; total += v; end; total) => 6.0,
    :(buf[1] == 2.0 && buf[2] >= 4.0 ? 1.0 : 0.0) => 1.0,
    :(count(.!mask) + sum(buf[.!mask])) => 3.0,
    :(sum(reduce(.+, [buf, w]))) => 9.0,
    :(if w[1] > 0; b = copy(w) else b = zeros(2) end; b[1] = 0.0; sum(b)) => 2.0,
    :(b = buf; if w[1] > 0; b = copy(b) else b = 2 .* b end; b[1] = 0.0; sum(b)) => 4.0,
    :(b = buf; if length(b) > 1; b = copy(b) else error("too short") end; b[1] = 0.0; sum(b)) => 4.0,
    :(b = buf; length(b) > 1 || throw(ArgumentError("too short")); b = copy(b); b[1] = 0.0; sum(b)) => 4.0,
    :(b = copy(w); for v in w; if v > 5; b = buf; break end; end; b = copy(b); b[1] = 0.0; sum(b)) => 2.0,
    :(b = buf; for i in 1:2; b = b .+ 1.0; end; b[1] = 0.0; sum(b)) => 6.0,
    :(b = try; copy(buf) catch; zeros(2) end; b[1] = 0.0; sum(b)) => 4.0,
    # A loop's names, `local` ones and what a pattern leaves are names of their own.
    :(r = zeros(2); for r in eachcol(m); sum(r); end; r[1] = 1.0; sum(r)) => 1.0,
    :(r = zeros(2); for i in 1:2; local r = view(m, :, i); sum(r); end; r[1] = 1.0; sum(r)) => 1.0,
    :((a, rest...) = buf; rest .-= a; sum(rest)) => 2.0,
    :(b = copy(w); (p, q) = (b = buf, n = 2.0); b[1] = 0.0; sum(b) + q) => 4.0,
    # Indices that are arrays take a new array.
    :(total = 0.0; for at in ([1, 2], [2]); b = buf[at]; b .-= 1.0; total += sum(b); end; total) => 7.0,
    :(total = 0.0; for (n, at) in enumerate(([1, 2], [2])); b = buf[at]; sort!(b); total += n * b[1]; end; total) => 10.0,
    :(sum([sort!(buf[at])[1] for at in ([2, 1], [2])])) => 6.0,
    # Functions that write into a later argument, and a number, which nothing writes into.
    :(bs = [copy(w), copy(w)]; foreach(lmul!, buf, bs); sum(sum(bs))) => 18.0,
    :(b = copy(w); raise_by!(by, b)) => 3.5,
    :(b = copy(w); BLAS.scal!(buf[1], b); sum(b)) => 6.0,
    :(b = copy(w); BLAS.axpy!(1.0, buf, b); sum(b)) => 9.0,
    :(b = copy(w); replace!(b, 1.0 => 5.0); sum(b)) => 7.0,
    # Names of other scopes.
    :(b = copy(w); r = (b = buf, n = 2.0); b[1] = 0.0; sum(b) + r.n) => 4.0,
    :(out = Float64[]; add!(v) = push!(out, v); add!.(buf); sum(out)) => 6.0,
    :(clear(a) = (a[1] = 0.0); b = copy(w); clear(b); sum(b)) => 2.0,
    :(f = (n, buf = zeros(2)) -> (buf[1] = n; sum(buf)); f(1.0)) => 1.0,
    :(f = (buf; n = 1.5) -> (buf[1] = n; sum(buf)); f(copy(w))) => 3.5,
    :(let (buf, n) = (copy(w), 5.0); buf[1] = n; sum(buf) end) => 7.0,
)
    statements = Meta.isexpr(write, :block) || Meta.isexpr(write, :toplevel) ? write.args : Any[write]
    k = Core.eval(@__MODULE__, :(@kernel $(gensym(:accepted))(w::V, by::Float64) = begin
        buf = 2 .* w
        m = [w w]
        mask = w .> 1.5
        rows = [copy(w), 2 .* w]
        s = begin $(statements...) end
        y = s + 0.0 * (sum(buf) + sum(m) + sum(mask) + sum(sum(rows)))
    end))
    w = [1.0, 2.0]
    @test Base.invokelatest(prepare(k; want = :s), w, 0.5) == value
    @test w == [1.0, 2.0]
end

# One statement in place of the two that are refused above gives the loop's numbers.
@kernel own_step(x::V, w::V) = begin
    ys = scan(x, Ref(w); init = 0.0) do c, item, w
        s = begin buf = copy(w); buf[1] += item; sum(buf) end
        next = c + s
        (next, next)
    end
end
@kernel own_cell(x::V, w::V) = begin
    ys = plate(x, Ref(w)) do item, w
        if item > 1.0
            buf = copy(w)
            t = raise!(buf, item)
            t + buf[1]
        else
            0.0
        end
    end
end
# Which argument this call writes into is not known: the branch still runs as one statement.
@kernel own_cell_scaled(x::V, w::V) = begin
    ys = plate(x, Ref(w)) do item, w
        if item > 1.0
            buf = copy(w)
            t = BLAS.scal!(2, item, buf, 1)
            sum(buf)
        else
            0.0
        end
    end
end
@testset "an array of the statement's own is new in each step and cell" begin
    @test prepare(own_cell_scaled; want = :ys)([1.0, 3.0, 5.0], [1.0, 2.0]) == [0.0, 9.0, 15.0]
    @test prepare(own_step; want = :ys)([1.0, 3.0], [1.0, 2.0]) == [4.0, 10.0]
    @test prepare(own_cell; want = :ys)([1.0, 3.0, 5.0], [1.0, 2.0]) == [0.0, 10.0, 14.0]
end

# Each input has the name of a function that Base exports. Before Julia 1.12, a
# look at such a name in the author's module leaves it to Base for good.
@testset "the author's module can define a name that a kernel uses for a value" begin
    author = Module(:Author)
    Core.eval(author, :(using ReactiveKernels))
    Core.eval(author, :(@kernel response(position, schedule, step::Float64, only::Vector{Float64}) = begin
        filter = abs(step) .* schedule.times .^ 2
        first = map(abs, only)
        total = sum(position.scale .* filter) + sum(first)
        return total
    end))
    for name in (:position, :schedule, :step, :only, :filter, :first)
        @test Core.eval(author, :($name = 1)) == 1
    end
    @test Core.eval(author, :(prepare(response)((; scale = [2.0]), (; times = [3.0]), -0.5, [-1.0]))) == 10.0
end

# A default argument is computed at a call, an inverse beside its method's statements.
@testset "refused: $(name)" for (name, written, whose, definition) in (
    ("in a default", :x, "an argument of the kernel", :(@kernel k(x::V, s = sum(x .+= 1.0)) = begin y = sum(x) + s end)),
    ("in a keyword's default", :x, "an argument of the kernel", :(@kernel k(x::V; s = begin x[1] = 0.0; 1.0 end) = begin y = sum(x) + s end)),
    ("in a default of an object", :x, "an argument of the kernel", :(@kernel k(x::V, s = sort!(x)) = begin
        total(b::Float64)::Float64 = sum(s) + b
    end)),
    ("in an inverse", :z, "the inverse of endpoint `forward` receives", :(@kernel k(shift::Float64) = begin
        forward(x::V)::V = x .+ shift
        inv(forward, z::V)::V = (z .-= shift)
    end)),
    ("in a method's result", :x, "endpoint `raised` receives", :(@kernel k() = begin
        raised(x::V)::Float64 = sum(x .+= 1.0)
    end)))
    message = refusal(definition)
    @test occursin("writes into `$written`", message) && occursin(whose, message)
end
@kernel with_defaults(x::V, s = begin a = copy(x); a[1] = 0.0; sum(a) end; t::Float64 = 2.0) = begin
    y = sum(x) + s + t
end
@kernel shifted_object(shift::Float64) = begin
    forward(x::V)::V = x .+ shift
    inv(forward, z::V)::V = begin z .- shift end
end
@testset "a default and an inverse may write into arrays of their own" begin
    x = [1.0, 2.0]
    @test prepare(with_defaults)(x) == 7.0 && x == [1.0, 2.0]
    @test prepare(extract(shifted_object; have = (:forward, :shift), want = :x))([5.0, 6.0], 1.0) == [4.0, 5.0]
end

@testset "a declared effect stays the author's" begin
    declared = @kernel begin
        w::V
        buf = copy(w)
        @recipe (effectful = true) s = raise!(buf, 1.0)
    end
    @test declared isa RK.KernelSpec
end
end
