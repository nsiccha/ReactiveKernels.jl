module StatementWriteTests
# The statements of a kernel are pure: one that writes into an array which another
# statement makes, or which comes from outside a scan step or a plate cell, is
# refused where it is written. Its own arrays a statement may write into.
using ReactiveKernels, LinearAlgebra, Test
const RK = ReactiveKernels
const V = Vector{Float64}

raise!(a, by) = (a[1] += by; sum(a))
@kernel raised_input(a::V, by::Float64) = begin
    total = begin a[1] += by; sum(a) end
end

refusal(definition) = try
    Core.eval(@__MODULE__, definition)
    "accepted"
catch e
    e = e isa LoadError ? e.error : e
    e isa ArgumentError ? e.msg : rethrow()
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
    ("an input that is read elsewhere", :x, "an input that another statement reads", :(@kernel k(x::V) = begin
        z = begin x .+= 1; sum(x) end
        y = x .+ z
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
    ("by a child kernel", :buf, "another statement makes", :(@kernel k(w::V) = begin
        buf = copy(w)
        s = raised_input(buf, 1.0)
        y = s + sum(buf)
    end)),
    ("in a method", :buf, "endpoint `at` receives", :(@kernel k(w::V) = begin
        buf = copy(w)
        at(x::Float64) = begin
            s = begin buf[1] = x; sum(buf) end
            return s
        end
    end)),
)
    message = refusal(definition)
    @test occursin("writes into `$written`", message)
    @test occursin(whose, message)
    @test occursin("Make the array and write into it in one statement", message)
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
    :(begin b = buf; w[1] > 0 && (b[1] = 0.0) end), :(foreach(i -> buf[i] = 0.0, 1:2)),
    :(begin set(i) = (buf[i] = 0.0); set(1) end), :(sum(sort!(buf))), :(begin L = m'; L[1, 1] = 0.0 end),
)
    @test occursin("which another statement makes", refusal(:(@kernel k(w::V) = begin
        buf = 2 .* w
        m = [w w]
        s = begin $write; 0.0 end
        y = s + sum(buf) + sum(m)
    end)))
end

@testset "accepted: $write" for (write, value) in (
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
)
    statements = Meta.isexpr(write, :block) || Meta.isexpr(write, :toplevel) ? write.args : Any[write]
    k = Core.eval(@__MODULE__, :(@kernel $(gensym(:accepted))(w::V) = begin
        buf = 2 .* w
        m = [w w]
        s = begin $(statements...) end
        y = s + 0.0 * (sum(buf) + sum(m))
    end))
    w = [1.0, 2.0]
    @test Base.invokelatest(prepare(k; want = :s), w) == value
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
@testset "an array of the statement's own is new in each step and cell" begin
    @test prepare(own_step; want = :ys)([1.0, 3.0], [1.0, 2.0]) == [4.0, 10.0]
    @test prepare(own_cell; want = :ys)([1.0, 3.0, 5.0], [1.0, 2.0]) == [0.0, 10.0, 14.0]
end

@testset "an input that no other statement reads" begin
    @test prepare(raised_input)([1.0, 2.0], 1.0) == 4.0
    # The kernel around it may make the array, or read it.
    made = @kernel begin
        w::V
        a::V = copy(w)
    end
    @test_throws "makes or reads" merge(made, raised_input)
    @test merge((@kernel begin w::V; b = sum(w) end), raised_input) isa RK.KernelSpec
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
