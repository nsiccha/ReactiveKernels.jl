# Writes for which the author has a method of their own, as for a number type of theirs. It may write something else or into
# another entry than Julia's, so the gradient refuses it. The same writes of a type without such a method are taken.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
isdefined(@__MODULE__, :difference) || include("differences.jl")

module OwnWrites
using ReactiveKernels, LinearAlgebra
struct Three <: Real end
struct Four <: Real end
Base.convert(::Type{Float64}, ::Three) = 3.0
Base.convert(::Type{Float64}, ::Four) = 4.0
Base.fill!(x::Array{Float64}, ::Three) = (for i in eachindex(x); x[i] = 50.0; end; x)
Base.setindex!(x::Vector{Float64}, ::Three, i::Int) = (x[1] = 22.0; x)
Base.setindex!(x::Matrix{Float64}, ::Three, i::Int, j::Int) = (x[1] = 22.0; x)
struct Held <: AbstractVector{Float64}; v::Vector{Float64}; end
struct Kept <: AbstractVector{Float64}; v::Vector{Float64}; end
Base.size(h::Union{Held,Kept}) = size(h.v)
Base.getindex(h::Union{Held,Kept}, i::Int) = h.v[i]
Base.copyto!(x::Vector{Float64}, h::Held) = (for i in eachindex(x); x[i] = 10 * h.v[i]; end; x)

# Numbers that Julia's own `+` and `*` take, and those of a type with a `+` and a `*` of the author's.
Base.Float64(::Four) = 4.0
Base.promote_rule(::Type{Four}, ::Type{Float64}) = Float64
struct Five <: Real end
Base.:+(a::Float64, ::Five) = 2a
Base.:-(a::Float64, ::Five) = 3a
Base.:*(a::Float64, ::Five) = 7a
Base.:*(::Five, a::Float64) = 7a
Base.:/(a::Float64, ::Five) = 9a
# Arrays whose dots are the author's, in each way that Julia has for it. All write ten times the entries.
struct Handed <: AbstractVector{Float64}; v::Vector{Float64}; end
struct Styled <: AbstractVector{Float64}; v::Vector{Float64}; end
struct Written <: AbstractVector{Float64}; v::Vector{Float64}; end
struct Dotted <: AbstractVector{Float64}; v::Vector{Float64}; end
const OF_THEIR_OWN = Union{Handed,Styled,Written,Dotted}
Base.size(h::OF_THEIR_OWN) = size(h.v)
Base.getindex(h::OF_THEIR_OWN, i::Int) = h.v[i]
Base.broadcastable(h::Handed) = 10 .* h.v
Base.BroadcastStyle(::Type{Styled}) = Broadcast.ArrayStyle{Styled}()
Base.copyto!(x::AbstractArray, dots::Broadcast.Broadcasted{Broadcast.ArrayStyle{Styled}}) = copyto!(x, 10 .* only(dots.args).v)
Base.Broadcast.materialize!(x, dots::Broadcast.Broadcasted{<:Any,<:Any,typeof(identity),Tuple{Written}}) = copyto!(x, 10 .* only(dots.args).v)
Base.broadcasted(::typeof(identity), h::Dotted) = 10 .* h.v
halved(x) = x / 2
Base.Broadcast.materialize!(x, dots::Broadcast.Broadcasted{<:Any,<:Any,typeof(halved)}) = (x .= 5.0; x)

struct Turned <: AbstractVector{Float64}; v::Vector{Float64}; end
Base.size(h::Turned) = size(h.v)
Base.getindex(h::Turned, i::Int) = h.v[end+1-i]

"The kernel and the plain function with `line` between an array that they make and what reads it."
function of(line, T)
    body = Meta.parse("begin; x = q .* 2; X = q .* y'; $line; sum(x) * q[2] + sum(abs2, X); end")
    kernel = Core.eval(@__MODULE__, :(@kernel $(gensym(:write))(q::Vector{Float64}, y::Vector{Float64}, v::$T) = begin; lp::Float64 = $body; end))
    kernel, Core.eval(@__MODULE__, :((q, y, v) -> $(deepcopy(body))))
end
# Each of these computes with `v` and a number that the gradient flows through.
const STEPS = ["x .+= v", "x .-= v", "x .*= v", "x ./= v", "X .*= v", "x[1] = sum((q[1], v))", "x[1] = q[1] + v", "x[1] += v"]
const WRITES = ["x[2] = v" => :setindex!, "for i in 2:3; x[i] = v; end" => :setindex!, "X[2, 1] = v" => :setindex!, "x .= v" => :fill!, "X .= v" => :fill!]
end

"Test that the gradient `g` has the value of `plain` and its slope by differences."
function is_julias(g, plain, v)
    args = ([0.5, -0.8, 1.5], [1.1, 0.4, -0.6], v)
    value, slope = prepare(g)(args...)
    @test value ≈ Base.invokelatest(plain, args...)
    @test slope ≈ difference((x...) -> Base.invokelatest(plain, x...), args, 1) rtol = 1e-6
end
@testset "a write by a method of the author's is refused: $line" for (line, f) in [OwnWrites.WRITES; "x .= v" => :copyto!]
    kernel, _ = OwnWrites.of(line, f === :copyto! ? OwnWrites.Held : OwnWrites.Three)
    @test_throws "runs a method of yours for `$f` here, which the gradient does not take" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a write whose dots are the author's is refused: $(typeof(v))" for v in (OwnWrites.Handed([1.0, 2.0, 3.0]), OwnWrites.Styled([1.0, 2.0, 3.0]),
        OwnWrites.Written([1.0, 2.0, 3.0]), OwnWrites.Dotted([1.0, 2.0, 3.0]))
    kernel, plain = OwnWrites.of("x .= v", typeof(v))
    x = [0.0, 0.0, 0.0]
    @test (x .= v; x) == [10.0, 20.0, 30.0]
    @test_throws GradientError gradient_kernel(kernel; active = :q, want = :lp)
end
# An array type of the author's that shows another array. Julia does not know that, and writes one entry after the other.
@testset "an array that shows the one it is written into: $line" for (line, taken) in ("w .= Turned(w)" => false, "w .+= Turned(w)" => false,
        "w .= Turned(copy(w))" => true, "w .= view(w, 3:-1:1)" => true, "w .= w" => true)
    kernel, plain = OwnWrites.of("w = copy(y); $line; x[3] += w[1] * q[1] + w[2] * q[2] + w[3] * q[3]", Float64)
    @test Base.invokelatest(plain, [0.5, -0.8, 1.5], [1.1, 0.4, -0.6], 1.0) isa Float64
    if taken
        is_julias(gradient_kernel(kernel; active = :q, want = :lp), plain, 2.0)
    else
        @test_throws "Julia writes one entry after the other" gradient_kernel(kernel; active = :q, want = :lp)
    end
end
@testset "a write of what always throws is refused: $line" for line in ("x .= error(\"never\")", "x .+= error(\"never\")", "if q[1] > 9; x .+= error(\"never\"); end")
    @test_throws GradientError gradient_kernel(first(OwnWrites.of(line, Float64)); active = :q, want = :lp)
end
@testset "a step with a method of the author's is followed or refused: $line" for line in OwnWrites.STEPS
    kernel, plain = OwnWrites.of(line, OwnWrites.Five)
    g = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e isa GradientError || rethrow(); nothing end
    # A write with a dot takes the author's method apart.
    @test g !== nothing || !startswith(line, r"[xX] \.")
    g === nothing || is_julias(g, plain, OwnWrites.Five())
end
@testset "a product with a triangle is refused for a number type of the author's" begin
    kernel, _ = OwnWrites.of("x[1] = sum(v * UpperTriangular(X * X'))", OwnWrites.Five)
    @test_throws GradientError gradient_kernel(kernel; active = :q, want = :lp)
end
# The same method for the dots of another function than `identity`, which no write has to do with.
@testset "a dotted call that a method of the author's runs is refused" begin
    kernel, plain = OwnWrites.of("x .= halved.(q)", Float64)
    @test Base.invokelatest(plain, [0.5, -0.8, 1.5], zeros(3), 1.0) == 15 * -0.8
    @test_throws "is run by the method of" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "a write or a step of what has no such method is taken: $line" for (line, v) in
        [[line => OwnWrites.Four() for line in [first.(OwnWrites.WRITES); OwnWrites.STEPS]]; "x .= v" => OwnWrites.Kept([1.0, 2.0, 3.0])]
    kernel, plain = OwnWrites.of(line, typeof(v))
    is_julias(gradient_kernel(kernel; active = :q, want = :lp), plain, v)
end

# With a method that is not Julia's, `x[i]`, `similar(x, i)` and others can be `x` itself or an array that stays from call to call.
# The author's own `Same` comes in the same way as one of a package that no line of the kernel names.
module HandedBack
using ReactiveKernels
const OF_JULIAS = quote
    struct Same end
    struct Held <: AbstractVector{Float64}; v::Vector{Float64}; end
    Base.size(h::Held) = size(h.v)
    Base.getindex(h::Held, k::Int) = h.v[k]
    # A copy that has other entries.
    Base.copy(h::Held) = 10 .* h.v
    # Without memory, so that dots may read it.
    struct Ramp <: AbstractVector{Float64}; n::Int; end
    Base.size(r::Ramp) = (r.n,)
    Base.getindex(r::Ramp, k::Int) = 1.0k
    Base.copy(r::Ramp) = [10.0k for k in 1:r.n]
    Base.getindex(x::Vector{Float64}, ::Same) = x
    Base.similar(x::Vector{Float64}, ::Same) = x
    Base.:+(x::Vector{Float64}, ::Same) = x
    Base.vec(x::Vector{Float64}, ::Same) = x
end
const Elsewhere = Core.eval(Base.__toplevel__, Expr(:module, true, :HandedBackByAPackage, OF_JULIAS))
@eval module Own
    using ReactiveKernels
    $(OF_JULIAS.args...)
end
const WRITTEN = ["begin; c = copy(y); w = c[i]; c .*= 2.0; sum(q .* w); end", "begin; c = copy(y); w = c[i]; c[1] = 5.0; sum(q .* w); end",
    "begin; c = copy(y); w = c[i]; w .*= 2.0; sum(q .* c); end", "begin; c = copy(y); w = c[i]; w[1] = 5.0; sum(q .* c); end",
    "begin; c = copy(y); w = c[i]; for k in 1:3; w[k] = 2 * w[k]; end; sum(q .* c); end",
    "begin; c = copy(y); w = c[i]; s = sum(q .* c); w .*= 2.0; s + sum(q .* c); end",
    "begin; c = copy(y); w = similar(c, i); w .= 2.0; sum(q .* c); end", "begin; c = copy(y); w = similar(c, i); c .= 2.0; sum(q .* w); end",
    "begin; c = copy(y); w = c + i; c .*= 2.0; sum(q .* w); end", "begin; c = copy(y); w = vec(c, i); c .*= 2.0; sum(q .* w); end",
    "begin; c = copy(y); w = q[1] > 0 ? c[i] : y; c .*= 2.0; sum(q .* w); end", "begin; c = copy(y); w, z = c[i], 1.0; c .*= 2.0; sum(q .* w) * z; end",
    "begin; c = copy(y); s = 0.0; for k in 1:2; w = c[i]; c .*= 2.0; s += sum(q .* w); end; s; end",
    "begin; c = copy(y); sum(q .* c[i] .* (c .*= 2.0; 3.0)); end", "begin; c = copy(y); sum(c[i] .* (c .*= 2.0; q)); end",
    "begin; A = y * y'; s = 0.0; for k in 1:3; c = A[:, k]; w = c[i]; A[1, k] = 7.0; s += sum(q .* w); end; s; end"]
# Nothing is written into what the method hands back.
const READ = ["begin; c = copy(y); w = c[i]; sum(q .* w) + sum(c .* q); end", "sum(q .* y[i])",
    "begin; A = y * y'; s = 0.0; for k in 1:3; c = A[:, k]; w = c[i]; s += sum(q .* w); end; s; end"]
function of(line, i)
    name, body = gensym(:handed_back), Meta.parse(line)
    @eval @kernel $name(q::Vector{Float64}, y::Vector{Float64}, i::$(typeof(i))) = begin
        lp::Float64 = $body
    end
    kernel, plain = @eval ($name, (q, y, i) -> $body)
    # From Julia 1.12 on, code that runs already sees no method and no constant that is made meanwhile.
    kernel, (args...) -> Base.invokelatest(plain, args...)
end
end
@testset "a method that hands back what it is given: $line, $(parentmodule(typeof(i)))" for (taken, lines) in (false => HandedBack.WRITTEN, true => HandedBack.READ),
        line in lines, i in (HandedBack.Own.Same(), HandedBack.Elsewhere.Same())
    kernel, plain = HandedBack.of(line, i)
    args = ([2.0, 0.5, -1.0], [3.0, 1.0, 0.5], i)
    g = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e isa GradientError || rethrow(); nothing end
    # Followed or refused, and taken where nothing is written.
    @test g !== nothing || !taken
    if g !== nothing
        value, slope = prepare(g)(args...)
        @test value ≈ plain(args...)
        @test close_to(slope, difference(plain, args, 1); tolerance = 1e-6)
    end
end
# `x .= i` takes the entries of `i` in Julia, and `copy(i)` what the method for it gives.
@testset "a copy that is not Julia's: $line, $(parentmodule(typeof(i)))" for (taken, line) in (true => "begin; x = copy(i); sum(x .* q); end",
            true => "begin; x = y .* 1.0; s = 0.0; for k in 1:2; s += sum(x .* q); x = copy(i); end; s; end",
            false => "begin; x = q .* 1.0; for k in 1:2; x .+= sum(x); x = copy(i); end; sum(x .* q); end",
            false => "begin; x = zeros(2); x .= i; sum(x .* q); end", false => "begin; x = zeros(2); if q[1] > 0; x .= i; end; sum(x .* q); end",
            false => "begin; x = q .* 1.0; s = 0.0; for k in 1:2; s += sum(x .* q); x .= i; end; s; end"),
        i in (HandedBack.Own.Held([1.0, 2.0]), HandedBack.Elsewhere.Held([1.0, 2.0]))
    kernel, plain = HandedBack.of(line, i)
    args = ([2.0, 0.5], [3.0, 1.0], i)
    g = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e isa GradientError || rethrow(); nothing end
    @test g !== nothing || !taken
    if g !== nothing
        value, slope = prepare(g)(args...)
        @test value ≈ plain(args...)
        @test close_to(slope, difference(plain, args, 1); tolerance = 1e-6)
    end
end
# The slope of all of `x` is the array of data itself, and the way back writes into its own copy of it.
@testset "a slope that starts as $i: $line" for line in ("begin; x = q .* 1.0; x[1] = 2.0 * q[1]; sum(x .* i); end",
            "begin; x = q .* 1.0; for k in 1:2; x[k] = 2.0 * q[k]; end; sum(x .* i); end"),
        i in (HandedBack.Own.Ramp(3), HandedBack.Elsewhere.Ramp(3), 1.0:1.0:3.0, 1:3, [1, 2, 3], BitVector([true, false, true]))
    kernel, plain = HandedBack.of(line, i)
    args = ([2.0, 0.5, -1.0], Float64[], i)
    value, slope = prepare(Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp))(args...)
    @test value ≈ plain(args...)
    @test close_to(slope, difference(plain, args, 1); tolerance = 1e-6)
    @test args[3] == i
end

# Julia writes `literal_pow(^, x, Val(2))` for `x^2`, with the `^` of the module that the function stands in.
module OwnPowers
using ReactiveKernels
module Elsewhere
^(a, n) = n * a
one(q) = q[1]^2 * q[2]
all_of(q) = sum(q .^ 2) * q[2]
end
^(a, n) = n * a
scale(x, n) = x * n
Base.literal_pow(::typeof(scale), x::Float64, ::Val{2}) = 7x
other(x, n) = x * n
Base.broadcasted(::Base.Broadcast.DefaultArrayStyle{1}, ::typeof(Base.literal_pow), ::Base.RefValue{typeof(other)}, x::Vector{Float64}, ::Base.RefValue{Val{2}}) = 7 .* x
added(q) = Base.literal_pow(+, q[1], Val(2)) * q[2]
added_to_all(q) = sum(Base.materialize(Base.broadcasted(Base.literal_pow, +, q, Val(2)))) * q[1]
scaled(q) = sum(Base.materialize(Base.broadcasted(Base.literal_pow, scale, q, Val(4)))) * Base.literal_pow(scale, q[1], Val(3))
own_literal(q) = Base.literal_pow(scale, q[1], Val(2))
own_literals(q) = sum(Base.materialize(Base.broadcasted(Base.literal_pow, scale, q, Val(2))))
own_dots(q) = sum(Base.materialize(Base.broadcasted(Base.literal_pow, other, q, Val(2))))
end
# The loops of the gradient count with Julia's `:`.
module OwnColon
using ReactiveKernels
(:)(a::Int, b::Int) = Base.:(:)(a, b - 1)
end
"The kernel in `q` whose value is `line`, written in the module `M`, and `line` as a plain function."
of_a_line(M, line) = Core.eval(M, Meta.parse("@kernel row_$(string(hash(line); base = 16))(q::Vector{Float64}) = begin; lp::Float64 = $line; end")), Core.eval(M, Meta.parse("q -> $line"))
function is_right_at(kernel, plain, q)
    f(q) = Base.invokelatest(plain, q)
    value, slope = Base.invokelatest(prepare(Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)), q)
    @test value ≈ f(q) rtol = 1e-14
    @test slope ≈ [(f(q .+ 1e-4 .* (1:3 .== j)) - f(q .- 1e-4 .* (1:3 .== j))) / 2e-4 for j in 1:3] rtol = 1e-7
end
@testset "a power or a `:` that is not Julia's: $line" for (M, line) in ((OwnPowers, "Elsewhere.one(q)"), (OwnPowers, "Elsewhere.all_of(q)"), (OwnPowers, "added(q)"),
    (OwnPowers, "added_to_all(q)"), (OwnPowers, "scaled(q)"), (OwnPowers, "q[1]^2 * q[2]"), (OwnPowers, "sum(q .^ 2) * q[2]"), (OwnPowers, "begin; s = 0.0; for a in q; s += a^2; end; s * q[2]; end"),
    (OwnColon, "begin; s = 0.0; for a in q; s += a * a; end; s * q[2]; end"), (OwnColon, "begin; s = 0.0; for i in 1:3; s += q[i]^2; end; s; end"))
    kernel, plain = of_a_line(M, line)
    is_right_at(kernel, plain, [0.5, -0.8, 1.5])
end
@testset "a method of the author's for a power that stands in the code is refused: $line" for (line, why) in ("own_literal(q)" => "a call of `literal_pow`, for which you have a method",
    "own_literals(q)" => "a call of `literal_pow`, for which you have a method", "own_dots(q)" => "is run by a method for `broadcasted` that is not Julia's")
    kernel, _ = of_a_line(OwnPowers, line)
    @test_throws why gradient_kernel(kernel; active = :q, want = :lp)
end

# In the lowered code of a function Julia puts the dots together, then writes, and then works them out.
module LateDots
using ReactiveKernels
times_three(q) = (x = copy(q); z = 3 .* x .+ (x[1] = 2.0); sum(z .* q))
same_of(q) = (x = copy(q); z = identity.(x) .+ (x[1] = 2.0); sum(z) * q[2])
squares(q) = (x = copy(q); z = abs2.(x) .+ (x[1] = 2.0); sum(z .* q))
of_data(q) = (x = [0.5, 1.0, 2.0]; sum(abs2.(x) .* (x[1] = 3.0)) * q[2])
by_setindex(q) = (x = copy(q); z = 3 .* x .+ setindex!(x, 2.0, 1)[1]; sum(z .* q))
in_an_arm(q) = (x = copy(q); z = 3 .* x .+ (q[1] > 0 ? (x[1] = 2.0) : 1.0); sum(z .* q))
second_name(q) = (x = copy(q); t = Base.broadcasted(*, 3, x); u = t; x[1] = 2.0; sum(Base.materialize(u)))
# Nothing is written in between.
beside_arms(q) = (x = copy(q); z = abs2.(x) .+ (q[1] > 0 ? 1.0 : 2.0); sum(z .* q))
named_again(q) = (x = copy(q); z = abs2.(x) .+ (x = 2 .* q); sum(z .* x))
the_array_itself(q) = (x = copy(q); z = x .+ (x[1] = 2.0); sum(z .* q))
end
@testset "a write between dots and the place where Julia works them out is refused: $line" for line in ("times_three(q)", "same_of(q)", "squares(q)", "of_data(q)", "by_setindex(q)", "in_an_arm(q)",
    "second_name(q)", "begin; x = copy(q); t = Base.broadcasted(*, 3, x); x[1] = 2.0; sum(Base.materialize(t)); end")
    kernel, _ = of_a_line(LateDots, line)
    message = try gradient_kernel(kernel; active = :q, want = :lp); "" catch e; e isa GradientError || rethrow(); sprint(showerror, e) end
    # Julia 1.12 lowers the call of `setindex!` to another order, where the write itself is refused.
    @test occursin("and the place where Julia works that out", message) || line == "by_setindex(q)" && occursin("`setindex!` changes what it is given", message)
end
@testset "dots that Julia keeps under a name are taken: $line" for line in ("beside_arms(q)", "named_again(q)", "the_array_itself(q)")
    is_right_at(of_a_line(LateDots, line)..., [0.5, -0.8, 1.5])
end

# Dots inside of dots reach a method for `broadcasted` as a `Broadcasted`.
module OwnDots
using ReactiveKernels
^(x, n) = x * n
Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), x::Base.Broadcast.Broadcasted, ::Val{2}) = Base.broadcasted(*, 7, x)
plus(x, y) = x + y
Base.broadcasted(::typeof(plus), x::Vector{Float64}, y::Base.Broadcast.Broadcasted) = Base.broadcasted(*, 7, y)
twice(x) = 2x
Base.broadcasted(::Base.Broadcast.DefaultArrayStyle{1}, ::typeof(twice), x::Base.Broadcast.Broadcasted) = Base.broadcasted(*, 9, x)
power(q) = sum(abs2.(q) .^ 2)
end
@testset "a method of the author's for dots inside of dots is refused: $line" for line in ("power(q)", "sum(abs2.(q) .^ 2)", "sum(plus.(q, abs2.(q)))", "sum(twice.(abs2.(q)))", "sum(plus.(q, abs2.(q[1])))")
    kernel, _ = of_a_line(OwnDots, line)
    @test_throws "is run by a method for `broadcasted` that is not Julia's" gradient_kernel(kernel; active = :q, want = :lp)
end
@testset "dots inside of dots beside such a method are taken: $line" for line in ("sum(abs2.(q) .^ 4)", "sum(abs2.(q) .* q) + plus(q[1], q[2])")
    is_right_at(of_a_line(OwnDots, line)..., [0.5, -0.8, 1.5])
end

# A statement of data alone is called whole, and there the core works the dots out. They make a new array,
# unless a method of the author's gives back what it is handed.
module DotsOfData
using ReactiveKernels
const V = Vector{Float64}
same(x) = x
Base.broadcasted(::typeof(same), x::V) = x
for (name, made) in ((:one_dot, :(2 .* y)), (:dots_in_dots, :(ifelse.(y .> 0, 3 .* y .+ 1, 0.0))), (:given_back, :(same.(y))))
    @eval @kernel $name(q::V, y::V) = begin
        s::V = begin; x = $made; for i in 1:2; x[i] += y[3]; end; x; end
        lp::Float64 = sum(abs2, q .- s)
    end
end
end
@testset "a write into what dots of data have made is taken: $name" for (name, made) in (:one_dot => [1.4, -0.8, 3.8], :dots_in_dots => [3.1, 0.0, 6.7])
    q, y = [0.5, -0.8, 1.5], [0.7, -0.4, 1.9]
    slope = last(prepare(gradient_kernel(getglobal(DotsOfData, name); active = :q, want = :lp))(q, y))
    @test slope ≈ 2 .* (q .- made .- [1.9, 1.9, 0.0])
    @test y == [0.7, -0.4, 1.9]
end
@testset "a write into what a method of the author's gives back for a dot is refused" begin
    @test_throws "writes into an array it is given" gradient_kernel(DotsOfData.given_back; active = :q, want = :lp)
end

# What only the gradient calls: the slope of `x^6` has `x^5` in it, and that of `sinh` has `cosh`.
module OwnForJulias
using ReactiveKernels, LinearAlgebra
by_entry(x) = sin(x) * x
with_a_square(x, y) = sin(x) * y^2
by_name(x, n) = x^n
@kernel of_few_bits(q::Vector{Float16}) = begin; lp::Float16 = begin; s = one(Float16); for a in q; s = s * a + a * a; end; s; end; end
end
"Runs `check` while there is this `method` for the function `name` of Julia's. It would change every later kernel and test too, so it goes afterwards."
function beside(check, name, method)
    Core.eval(OwnForJulias, method)
    own = only(m for m in methods(getfield(Base, name)) if m.module === OwnForJulias)
    try check() finally Base.delete_method(own) end
end
const TO_THE_FIFTH, TO_THE_SECOND = (:(Base.literal_pow(::typeof(^), x::Float64, ::Val{$n}) = 7x) for n in (5, 2))
a_call_of(f) = "a call of `$f`, for which you have a method"
the_dots_of(f) = "the dots of `$f.`, for which you have a method"
@testset "a method of the author's for what the gradient calls is refused: $line" for (method, name, why, lines) in (
        (TO_THE_FIFTH, :literal_pow, a_call_of("literal_pow"), ("q[1]^5 * q[2]", "sum(q .^ 5) * q[2]", "begin; s = 0.0; for a in q; s += a^5; end; s * q[2]; end", "q[1]^6 * q[2]", "sum(q .^ 6) * q[2]", "exp(-q[1]^6)", "begin; s = 1.0; for a in q; s = s * a + a^6; end; s; end")),
        (TO_THE_SECOND, :literal_pow, a_call_of("literal_pow"), ("atan(q[1]) * q[2]", "sum(atan.(q)) * q[2]", "atan(q[1])", "q[1]^3")),
        # With a name for the exponent Julia calls `^`, and the gradient writes the number.
        (TO_THE_SECOND, :literal_pow, a_call_of("literal_pow"), ("begin; n = 2; q[1]^n; end", "begin; n = 2; sum(q .^ n); end", "by_name(q[1], 2)", "sum(by_name.(q, 2))", "begin; n = 2; s = 0.0; for a in q; s += a^n; end; s; end",
            "begin; n = 2; y = [1.1, 0.4, -0.6]; y[1]^n * q[1]; end", "begin; n = 2; y = [1.1, 0.4, -0.6]; sum(y .^ n) * q[1]; end")),
        (:(Base.cosh(x::Float64) = 7x), :cosh, "`sinh` can call `cosh`, for which you have a method", ("sinh(q[1])", "sum(sinh.(q))")),
        (:(Base.sum(x::Vector{Float64}) = 7.0), :sum, a_call_of("sum"), ("begin; y = [1.1, 0.4, -0.6]; dot(y, q[1] .+ y); end", "begin; y = [1.1, 0.4, -0.6]; sum(y) + dot(y, q[1] .+ y); end")),
        (:(Base.broadcasted(::typeof(cos), x::Vector{Float64}) = Base.broadcasted(*, 7, x)), :broadcasted, the_dots_of("cos"), ("sum(sin.(q))",)),
        (:(Base.broadcasted(::Base.Broadcast.DefaultArrayStyle{1}, ::typeof(cos), x) = Base.broadcasted(*, 7, x)), :broadcasted, the_dots_of("cos"), ("sum(sin.(q)) ", "sum(sin.(2 .* q))")),
        (:(Base.broadcasted(::typeof(cosh), x::Base.Broadcast.Broadcasted) = Base.broadcasted(*, 7, x)), :broadcasted, the_dots_of("cosh"), ("sum(sinh.(2 .* q))",)),
        (:(Base.broadcasted(::typeof(sin), x::Vector{Float64}) = Base.broadcasted(*, 7, x)), :broadcasted, the_dots_of("sin"), ("sum(by_entry.(q))",)),
        (:(Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), x::Vector{Float64}, ::Val{2}) = Base.broadcasted(*, 7, x)), :broadcasted, the_dots_of("literal_pow"),
            ("sum(atan.(q))", "begin; y = [1.1, 0.4, -0.6]; sum(with_a_square.(q, y)); end")),
        (:(Base.broadcasted(::typeof(==), x::Vector{Float64}, z::Float64) = Base.broadcasted(>, x, -Inf)), :broadcasted, the_dots_of("=="), ("sum(sqrt.(q .* q))",)),
        (:(Base.broadcasted(::typeof(ifelse), c, z::Float64, x::Vector{Float64}) = x), :broadcasted, the_dots_of("ifelse"), ("sum(sqrt.(q .* q)) ",)),
        (:(Base.max(x::Float64, y::Float64) = 7.0), :max, "you have a method for `max` of Julia's own numbers", ("sum(log.(exp.(q) .+ exp.(2 .* q)))", "log(1 + exp(q[1]))", "log(exp(q[1]) + exp(q[2]))")),
        (:(Base.broadcasted(::typeof(zero), x::Vector{Float64}) = Base.broadcasted(+, 7, x)), :broadcasted, the_dots_of("zero"), ("q[1] * q[2]",)),
        (:(Base.zeros(::Type{Float64}, n::Int) = fill(7.0, n)), :zeros, a_call_of("zeros"), ("begin; s = 0.0; for a in q; s = sin(s + a); end; s; end", "begin; s = 1.0; for i in 1:3; s = sin(s * q[1]); end; s; end"))), line in lines
    kernel, _ = of_a_line(OwnForJulias, line)
    @test gradient_kernel(kernel; active = :q, want = :lp) isa KernelSpec
    beside(() -> (@test_throws why Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)), name, method)
end
@testset "a product and a sum are not joined where the author has a `muladd`" begin
    text() = string([r.source for r in Base.invokelatest(gradient_kernel, OwnForJulias.of_few_bits; active = :q, want = :lp).graph.recipes])
    @test occursin("muladd", text())
    beside(() -> (@test !occursin("muladd", text())), :muladd, :(Base.muladd(x::Float16, y::Float16, z::Float16) = Float16(7)))
end
# A power of data runs that method in the gradient too, so its sum is not that of the squares.
@testset "a method of the author's for a power of data: $line" for line in ("begin; y = [1.1, 0.4, -0.6]; sum(y .^ 2) * sum(q[1] .* y .* y); end", "inv(q[1]) * q[2]", "begin; y = [1.1, 0.4, -0.6]; y[1]^2 * q[1]; end", "begin; y = [1.1, 0.4, -0.6]; by_name(y[1], 2) * q[1]; end", "begin; y = [1.1, 0.4, -0.6]; x = copy(q); for t in 1:2; x = x .* sin.(x) .+ y .^ 2; end; sum(x); end")
    kernel, plain = of_a_line(OwnForJulias, line)
    beside(() -> is_right_at(kernel, plain, [0.5, -0.8, 1.5]), :literal_pow, TO_THE_SECOND)
end
# Julia calls `literal_pow` for a power of constants too, so it is not worked out ahead with `^` beside such a method.
module OfConstants
using ReactiveKernels
@kernel of_a_constant(q::Vector{Float64}, d::Float64) = begin; lp::Float64 = 3.0^2 * q[1]; end
@kernel of_a_name(q::Vector{Float64}, d::Float64) = begin; lp::Float64 = begin; y = 3.0; y^2 * q[1]; end; end
@kernel of_data(q::Vector{Float64}, d::Float64) = begin; lp::Float64 = d^2 * q[1]; end
@kernel by_its_type(q::Vector{Float64}, d::Float64) = begin; lp::Float64 = begin; y = d^2; (y isa Float64 ? 1.0 : 2.0) * q[1]; end; end
@kernel of_all(q::Vector{Float64}, d::Float64) = begin; lp::Float64 = sum([3.0, 0.0] .^ 2) * q[1]; end
end
# What is asked about such a power, whether it always gives the same and whether it can throw, is asked about `literal_pow`.
module OfPowers
using ReactiveKernels
const SEVEN = Ref(7.0)
@kernel of_a_half(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = 2^(-1) * q[1]; end
@kernel in_an_arm(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = q[1] < 0 ? 3.0^2 : q[1]; end
@kernel gives_a_type(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = ((y[1]^2) === Float32 ? 7.0 : 1.0) * q[1]; end
@kernel unread(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = begin; y .^ 3; q[1]; end; end
@kernel by_a_name(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = begin; n = -1; 2.0^n * q[1]; end; end
@kernel below(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = begin; n = -1; y[1]^n * q[1]; end; end
@kernel dots_by_a_name(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = begin; n = 3; sum(y .^ n) * q[1]; end; end
end
@testset "a power beside a method of the author's, right or refused: $name" for (name, base, method, y, slope) in (
        (:of_a_half, :inv, :(Base.inv(x::Int) = $(OfPowers.SEVEN)[]), [1.0], 7.0),
        # Julia cannot tell which method `3.0^2` runs beside this one, and throws where it comes there.
        (:in_an_arm, :literal_pow, :(Base.literal_pow(::typeof(^), x::Float64, ::Val{p}) where {p} = x + p), [1.0], 1.0),
        (:gives_a_type, :literal_pow, :(Base.literal_pow(::typeof(^), x::Float64, ::Val{2}) = x < 0 ? error("it throws") : Float32), [3.0], 7.0),
        (:gives_a_type, :literal_pow, :(Base.literal_pow(::typeof(^), x::Float64, ::Val{2}) = x < 0 ? error("it throws") : Float32), [-3.0], nothing),
        (:unread, :broadcasted, :(Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), y::Vector{Float64}, ::Val{3}) = isempty(y) ? error("it throws") : Base.broadcasted(*, 7.0, y)), [1.0], 1.0),
        (:unread, :broadcasted, :(Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), y::Vector{Float64}, ::Val{3}) = isempty(y) ? error("it throws") : Base.broadcasted(*, 7.0, y)), Float64[], nothing),
        (:by_a_name, :^, :(Base.:^(x::Float64, p::Int) = 2x), [1.0], 4.0), (:dots_by_a_name, :^, :(Base.:^(x::Float64, p::Int) = 2x), [2.0], 4.0),
        # For `x^-1` in the text Julia computes `inv(x)`, and for a name with this value something else.
        (:below, :inv, :(Base.inv(x::Float64) = 7.0), [2.0], -84.0), (:below, :one, :(Base.one(x::Float64) = 7.0), [2.0], -17.5),
        (:dots_by_a_name, :broadcasted, :(Base.broadcasted(::typeof(^), y::Vector{Float64}, p::Int) = Base.broadcasted(*, 7.0, y)), [2.0], 14.0))
    kernel = getfield(OfPowers, name)
    @test gradient_kernel(kernel; active = :q, want = :lp) isa KernelSpec
    beside(base, method) do
        g = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e isa GradientError ? (return @test true) : rethrow() end
        run(factor) = Base.invokelatest(Base.invokelatest(prepare, g), [3.0], y) == (3 * factor, [factor])
        slope === nothing ? (@test_throws "it throws" run(1.0)) : @test run(slope)
        name === :of_a_half || return
        # The method gives another number later.
        OfPowers.SEVEN[] = 11.0
        try @test run(11.0) finally OfPowers.SEVEN[] = 7.0 end
    end
end
# Julia calls `^` for a power whose exponent has a name, and writes one in the text out. Before Julia 1.12 `z^n` loses the
# sign of a zero for an `n` that is 1 or -1, and `z^1` does not. The last digit can be another one too.
module NamedPowers
using ReactiveKernels
const ALL = Dict{Symbol,Any}()
for (name, body) in (
        (:sign, :(begin n = 1; (signbit(z^n) ? 7.0 : 1.0) * q[1] end)), (:sign_of_inverse, :(begin n = -1; (signbit(z^n) ? 7.0 : 1.0) * q[1] end)),
        (:last_digit, :(begin n = 2; (z^n == z * z ? 1.0 : 7.0) * q[1] end)), (:last_digit_in_the_text, :((z^2 == z * z ? 1.0 : 7.0) * q[1])),
        (:last_digit_under_a_dot, :(begin n = 2; zs = [z, z]; ((zs .^ n)[2] == z * z ? 1.0 : 7.0) * q[1] end)),
        (:last_digit_of_a_constant, :(begin n = 2; (1.32e-153^n == 1.32e-153 * 1.32e-153 ? 1.0 : 7.0) * q[1] end)))
    @eval @kernel $name(q::Vector{Float64}, z) = begin; lp::Float64 = $body; end
    @eval ALL[$(QuoteNode(name))] = ($name, (q, z) -> $body)
end
end
@testset "a power with a name for its exponent has the sign and the last digit that Julia gives it: $name" for (name, (kernel, plain)) in NamedPowers.ALL
    for T in (Float64, Float32)
        gradient = prepare(gradient_kernel(kernel; active = :q, want = :lp, types = (; z = T)))
        for z in T[0.0, -0.0, Inf, 3.0, 1.32e-153, 1.17e307]
            value = plain([3.0], z)
            @test gradient([3.0], z) == (value, [value / 3])
        end
    end
end
# After no pass `s` is still an `Int` in Julia, and a `Float64` in the gradient. The author can have a method for the one.
@testset "a whole number that a loop leaves, beside a method of the author's for it: $line" for (line, name, method) in (
        ("s^2 * q[1]", :literal_pow, :(Base.literal_pow(::typeof(^), x::Int, ::Val{2}) = 7x)), ("s^-1 * q[1]", :literal_pow, :(Base.literal_pow(::typeof(^), x::Int, ::Val{-1}) = 7.0x)),
        ("begin; s = s^2; s * q[1]; end", :literal_pow, :(Base.literal_pow(::typeof(^), x::Int, ::Val{2}) = 7x)), ("sin(s) * q[1]", :sin, :(Base.sin(x::Int) = 7.0x)),
        ("sin.(s) * q[1]", :broadcasted, :(Base.broadcasted(::typeof(sin), x::Int) = Base.broadcasted(*, 7, x))), ("sum([1.0, 2.0] .* sin.(s)) * q[1]", :broadcasted, :(Base.broadcasted(::typeof(sin), x::Int) = Base.broadcasted(*, 7, x))),
        ("s .^ 2 * q[1]", :broadcasted, :(Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), x::Int, ::Val{2}) = Base.broadcasted(*, 7, x))),
        ("sum([1, 2] .* s) * q[1]", :mapreduce, :(Base.mapreduce(f, op, x::Vector{Int}) = 7)), ("sum([1, 2] .* s) * q[1]", :broadcasted, :(Base.broadcasted(::typeof(*), x::Vector{Int}, y::Int) = Base.broadcasted(+, 7, x))))
    body = "begin; s = 1; for i in 1:length(y); s += y[i]; end; $line; end"
    kernel = Core.eval(OfPowers, Meta.parse("@kernel whole_$(string(hash(line); base = 16))(q::Vector{Float64}, y::Vector{Float64}) = begin; lp::Float64 = $body; end"))
    plain = Core.eval(OfPowers, Meta.parse("(q, y) -> $body"))
    function right_or_refused(; or_refused)
        g = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e isa GradientError && or_refused ? (return @test true) : rethrow() end
        for y in (Float64[], [1.0])
            value, slope = Base.invokelatest(Base.invokelatest(prepare, g), [3.0], y)
            factor = Base.invokelatest(plain, [1.0], y)
            @test abs(value - 3 * factor) < 1e-12 && abs(only(slope) - factor) < 1e-12
        end
    end
    right_or_refused(; or_refused = false)
    beside(() -> right_or_refused(; or_refused = true), name, method)
end
@testset "a method of the author's for a power of constants, which gives a $R: $name" for (R, name, plain, own) in (
        (Float64, :of_a_constant, 9.0, 21.0), (Float64, :of_a_name, 9.0, 21.0), (Float64, :of_data, 9.0, 21.0), (Float64, :by_its_type, 1.0, 1.0), (Float64, :of_all, 9.0, 21.0),
        (Float32, :of_a_constant, 9.0, 21.0), (Float32, :of_a_name, 9.0, 21.0), (Float32, :of_data, 9.0, 21.0), (Float32, :by_its_type, 1.0, 2.0), (Float32, :of_all, 9.0, 21.0))
    kernel = getfield(OfConstants, name)
    # The value is `factor * q[1]`. A refusal is right too, but only beside the method.
    function gives(factor; or_refused)
        g = try Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) catch e; e isa GradientError && or_refused ? (return @test true) : rethrow() end
        value, slope = Base.invokelatest(Base.invokelatest(prepare, g), [0.5], 3.0)
        @test value === factor / 2 && slope == [factor]
    end
    gives(plain; or_refused = false)
    beside(() -> gives(own; or_refused = true), :literal_pow, :(Base.literal_pow(::typeof(^), x::Float64, ::Val{2}) = $R(7x)))
end
@testset "taken beside a method of the author's that the gradient does not run: $method" for (line, name, method) in (
        ("begin; y = [1.1, 0.4, -0.6]; sum(y .^ 2) * q[1]; end", :broadcasted, :(Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), x::Vector{Float64}, ::Val{2}) = Base.broadcasted(*, 7, x))),
        ("begin; y = [1.1, 0.4, -0.6]; x = copy(q); for t in 1:2; x = x .* sin.(x) .+ y .^ 2; end; sum(x); end ", :broadcasted, :(Base.broadcasted(::typeof(abs2), x::Vector{Float64}) = Base.broadcasted(*, 7, x))),
        ("begin; A = q * q'; s = 0.0; for j in 1:3; s += sum(sin.(A[:, j])); end; s; end", :view, :(Base.view(A::Matrix{Float64}, ::Colon, j::Int) = 7 .* A[:, j])))
    kernel, plain = of_a_line(OwnForJulias, line)
    beside(() -> is_right_at(kernel, plain, [0.5, -0.8, 1.5]), name, method)
end

# The gradient writes operators of its own, and they are Julia's also where the module of the kernel has others.
module OwnOperators
using ReactiveKernels
module Elsewhere
both(q) = sum(log.(exp.(q) .+ exp.(2 .* q)))
end
-(a, b) = Base.:-(b, a)
+(a, b) = Base.:-(a, b)
end
calls_by_a_bare_name(x) = Symbol[]
calls_by_a_bare_name(x::Expr) = union(x.head === :call && x.args[1] isa Symbol ? [x.args[1]] : Symbol[], map(calls_by_a_bare_name, x.args)...)
@testset "operators of the kernel's module are not the gradient's: $line" for line in ("begin; s = 1.0; for a in q; s = sin(s * a); end; s * q[2]; end", "begin; x = copy(q); for t in 1:3; x = x .* sin.(x); end; sum(x); end",
    "begin; s = 1.0; for a in q; s = max(s * a, 0.3); end; s * q[2]; end", "Elsewhere.both(q)", "sum(log1p.(exp.(q))) * q[2]")
    kernel, plain = of_a_line(OwnOperators, line)
    is_right_at(kernel, plain, [0.5, -0.8, 1.5])
    for recipe in gradient_kernel(kernel; active = :q, want = :lp).graph.recipes, name in calls_by_a_bare_name(recipe.source)
        base = Symbol(lstrip(String(name), '.'))
        @test !isdefined(OwnOperators, base) || !isdefined(Base, base) || getglobal(OwnOperators, base) === getglobal(Base, base)
    end
end

# A line that is one bare call does not say its module, and then the methods of every loaded package count as the author's. The type of
# `loggamma` names the compiled function of its graph, and so a method for that type was taken for one that a `sum` of `loggamma` may run.
module OfARule
using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: loggamma, dirichlet
bare(a, b) = a * b
const Compiled = ReactiveKernels.RuntimeGeneratedFunctions.RuntimeGeneratedFunction
const ALL = [name => Core.eval(@__MODULE__, :(@kernel $name(q::Vector{Float64}, x::Vector{Float64}) = begin; a::Float64 = bare(q[1], q[2]); b::Float64 = $body; lp::Float64 = a + b; end)) =>
        Core.eval(@__MODULE__, :((q, x) -> bare(q[1], q[2]) + $plain)) for (name, body, plain) in (
    (:the_sum, :(sum(loggamma, q)), :(sum(loggamma, q))), (:the_largest, :(maximum(loggamma, q)), :(maximum(loggamma, q))),
    (:in_a_law, :(dirichlet(q).logpdf(x)), :(loggamma(sum(q)) - sum(loggamma, q) + sum((q .- 1) .* log.(x)))))]
@kernel copied(q::Vector{Float64}) = begin; a::Float64 = bare(q[1], q[2]); b::Float64 = sum(deepcopy(q)); lp::Float64 = a + b; end
end
@testset "a function that is a rule is taken in a reduction beside a bare call: $name" for (name, (kernel, plain)) in OfARule.ALL
    q, x = [1.3, 0.7, 2.1], [0.2, 0.3, 0.5]
    try
        # No `sum` of `loggamma` comes to this one.
        Core.eval(OfARule, :(Base._mapreduce(f::Compiled, op, ::IndexLinear, ::Vector{Float64}) = 7.0))
        value, slope = Base.invokelatest(Base.invokelatest(prepare, Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)), q, x)
        @test value ≈ plain(q, x)
        @test slope ≈ difference(plain, (q, x), 1) rtol = 1e-6
        # One for this very function is refused.
        Core.eval(OfARule, :(Base._mapreduce(::typeof(loggamma), op, ::IndexLinear, ::Vector{Float64}) = 7.0))
        @test_throws GradientError Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
    finally
        for f in (Base._mapreduce, Base.deepcopy_internal), w in methods(f)
            w.module === OfARule && Base.delete_method(w)
        end
    end
end
@testset "a copy that is made in the author's way" begin
    Core.eval(OfARule, :(Base.deepcopy_internal(x::Vector{Float64}, ::IdDict) = 3.0 .* x))
    try
        gradient = Base.invokelatest(gradient_kernel, OfARule.copied; active = :q, want = :lp)
        @test Base.invokelatest(Base.invokelatest(prepare, gradient), [1.0, 2.0]) == (11.0, [5.0, 4.0])
    finally
        foreach(w -> w.module === OfARule && w.sig <: Tuple{Any,Vector{Float64},IdDict} && Base.delete_method(w), methods(Base.deepcopy_internal))
    end
end

# A variable of the code around the kernel that this code assigns more than once, in a branch alone or after the kernel stands in a box of Julia's. The kernel reads what is
# in the box; the gradient was given the box itself, and `a isa Number` was false in it: 30.0 for 0.3, without an error.
module AssignedAgain
using ReactiveKernels
held(a) = a isa Number ? 1.0 : 100.0
const ALL = Dict{Symbol,Any}()
for (name, body) in (:multiplied => :(a * sum(q)), :dotted => :(sum(a .* q)), :in_an_arm => :(q[1] > 0 ? a * q[1] : q[2]), :handed_on => :(held(a) * q[1]),
        :asked_for_its_type => :((a isa Number ? 1.0 : 100.0) * q[1]), :in_a_loop => :(begin s = q[1]; for t in eachindex(q); s += a * q[t]; end; s end),
        :set_inside => :(begin a = 3.0 * q[1]; a * q[2]; end), :unread => :(c * sum(q)), :in_a_rule => :(rule(q[1]) + q[2])),
    (kind, set) in (:again => :(a = 1.0; a = 2.0), :once => :(a = 2.0))
    ALL[Symbol(name, :_, kind)] = Core.eval(@__MODULE__, :((function ()
        $set
        c = 2.0
        reads() = a
        @kernel graph(x::Float64) = begin
            y::Float64 = held(a) * x
            dy_dx::Float64 = held(a)
        end
        rule = ReactiveKernels.scalar_derivative_rule(graph; primal = :y, partials = (x = :dy_dx,), name = $(QuoteNode(Symbol(:rule_, kind))))
        @kernel $name(q::Vector{Float64}) = begin
            lp::Float64 = $body
        end
    end)()))
end
in_a_branch(c) = (if c; a = 2.0; end; @kernel of_a_branch(q::Vector{Float64}) = begin; lp::Float64 = a * q[1]; end)
after_the_kernel(c) = (k = @kernel(before_it(q::Vector{Float64}) = begin; lp::Float64 = a * q[1]; end); a = 2.0; k)
either_way(c) = (a = c ? 2.0 : 3.0; @kernel of_either(q::Vector{Float64}) = begin; lp::Float64 = a * q[1]; end)
under_another_name(c) = (a = 1.0; a = 2.0; let b = a; @kernel in_a_let(q::Vector{Float64}) = begin; lp::Float64 = b * q[1]; end; end)
end
@testset "a variable that is assigned more than once around the kernel: $name" for (name, reads_it) in (:multiplied => true, :dotted => true, :in_an_arm => true,
        :handed_on => true, :asked_for_its_type => true, :in_a_loop => true, :in_a_rule => true, :set_inside => false, :unread => false)
    q = [0.3, 0.8]
    for kind in (:once, :again)
        kernel = AssignedAgain.ALL[Symbol(name, :_, kind)]
        if reads_it && kind === :again
            @test_throws GradientError gradient_kernel(kernel; active = :q, want = :lp)
            # The core keeps an operation of a rule that captures such a box as Julia's own closure, without a source.
            why = name === :in_a_rule ? "whose source Julia owns" : "`a` is a variable of the code around the kernel that Julia keeps in a box"
            @test_throws why gradient_kernel(kernel; active = :q, want = :lp)
        else
            plain(z) = only(prepare(kernel)(z))
            value, slope = prepare(gradient_kernel(kernel; active = :q, want = :lp))(q)
            @test value ≈ plain(q)
            @test slope ≈ difference(plain, (q,), 1) rtol = 1e-6
        end
    end
end
@testset "a variable in a box of Julia's, by how it is assigned: $(nameof(f))" for (f, is_taken) in (AssignedAgain.in_a_branch => false, AssignedAgain.after_the_kernel => false,
        AssignedAgain.either_way => true, AssignedAgain.under_another_name => true)
    kernel, q = f(true), [0.3, 0.8]
    if is_taken
        @test prepare(gradient_kernel(kernel; active = :q, want = :lp))(q) == (0.6, [2.0, 0.0])
    else
        @test_throws "in a branch alone, or after the kernel; give it another name in a `let`" gradient_kernel(kernel; active = :q, want = :lp)
    end
end

