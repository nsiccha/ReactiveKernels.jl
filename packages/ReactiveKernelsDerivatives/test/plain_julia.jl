# The value beside the gradient, against the same expression in plain Julia: one row for each
# call that the package writes in a form of its own, over the operands on which such a form can
# differ. Without Enzyme: the slopes are compared with differences of the plain expression, at the
# first of the points, and more closely in the other files.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import MutatingFunctions, ReactiveKernelsJS

module PlainJulia
using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test
include("differences.jl")
const V, M = Vector{Float64}, Matrix{Float64}
turned(c, z) = c * imag(z)
value(f, args) = try Base.invokelatest(f, args...) catch e; e end

"The value in plain Julia and that beside the gradient, of `call` in `q`, `X` and `Y`, for each of `cases`."
function both(call, cases)
    types = map(typeof, first(cases))
    names = (:X, :Y)[1:length(types)-1]
    ports = [:($n::$T) for (n, T) in zip(names, types[2:end])]
    # In plain Julia the cells of a plate are those of `map`.
    in_julia = as_map(call)
    result = @eval (q, $(names...)) -> $in_julia
    map(enumerate(cases)) do (k, args)
        G = value(result, args)
        # Each entry has a weight of its own. A result that Julia does not have gets one weight for all.
        W = G isa AbstractArray ? reshape(collect(1.0:length(G)), size(G)) : G isa Number ? 1.0 : ones(1, 1)
        # Each entry counts between -1.6 and 1.6, and a `NaN` as 2, so that it matters which entries are `NaN`.
        part(x) = G isa Number ? :(ifelse(isnan($x), 2.0, atan($x)) * W) : :(sum(ifelse.(isnan.($x), 2.0, atan.($x)) .* W))
        complex = G isa Union{Complex,AbstractArray{<:Complex}}
        lp = complex ? :($(part(:(real.(G)))) + 2 * $(part(:(imag.(G))))) : part(:G)
        body = :(begin G = $in_julia; $lp end)
        plain = get!(() -> @eval((q, $(names...), W) -> $body), PLAIN, (body, names))
        spec = kernel_of(call, ports, typeof(W), lp)
        theirs = value(plain, (args..., W))
        ours = value((args...) -> Base.invokelatest(gradient_of, spec)(args...), (args..., W))
        # Where an entry is infinite, a slope of 0 times it is `NaN`, and a difference sees no change.
        finite = G isa Union{Number,AbstractArray} && all(isfinite, G) && all(x -> all(isfinite, x), args)
        slopes = finite && args[1] == first(Q) && ours isa Tuple ? Base.invokelatest(difference, plain, (args..., W), 1) : nothing
        (; call, args = (args..., W), theirs, ours, slopes)
    end
end
on_one_line(call) = replace(string(call), r"#=.*?=#" => "", r"\s+" => " ")
as_map(x) = x === :plate ? :map : x isa Expr ? Expr(x.head, map(as_map, x.args)...) : x
const PLAIN = Dict{Any,Any}()
const KERNELS = Dict{Any,Any}()
kernel_of(call, ports, W, lp) = get!(KERNELS, (call, ports, W, lp)) do
    name = Symbol(:row, length(KERNELS))
    @eval @kernel $name(q::V, $(ports...), W::$W) = begin
        G = $call
        lp::Float64 = $lp
    end
end
const GRADIENTS = IdDict{Any,Any}()
gradient_of(spec) = get!(() -> prepare(gradient_kernel(spec; active = :q, want = :lp)), GRADIENTS, spec)

# What Julia throws for some of the operands. Any other error is a mistake in the row.
const Thrown = Union{DimensionMismatch,PosDefException,SingularException,ArgumentError}
function agrees(ours, theirs, slopes)
    (ours isa Exception || theirs isa Exception) && return ours isa Thrown && theirs isa Thrown
    (isequal(ours[1], theirs) || isapprox(ours[1], theirs; rtol = 1e-12, atol = 1e-13)) &&
        (slopes === nothing || isapprox(ours[2], slopes; rtol = 1e-6, atol = 1e-6))
end

const Q = [[2.0, 3.0, 5.0], [0.0, -1.0, 2.0], [Inf, 1.0, 2.0], [NaN, 1.0, 2.0]]
const A, R, Z = [1.0 2 3; 4 5 6; 7 8 10], [1.0 2 3; 4 5 6], ComplexF64[1+2im 3 1; 4im 5-1im 2; 1 1im 2+3im]
const SHAPES = [A, R, collect(R'), zeros(0, 0), zeros(2, 0), zeros(0, 2), fill(2.0, 1, 1), [1.0 Inf; 2 3], [NaN 1.0; Inf -0.0]]
with(data...; q = Q) = [(p, data...) for p in q]
each(all; q = Q) = [(p, x) for p in q for x in all]

# Each row: the call and its cases. `q` is what the gradient is taken in.
const ROWS = Any[
    # Triangles and diagonals of a matrix of any size.
    [f => each(SHAPES) for f in (:(tril(q[1] .* X)), :(triu(q[1] .* X)), :(diag(q[1] .* X)), :(Diagonal(q[1] .* X)))]...
    # The diagonal of complex data.
    [:(q[2] .* $part.($f)) => with(Z) for part in (:real, :imag) for f in (:(diag(X')), :(diag(transpose(X))), :(diag(Hermitian(X))), :(diag(Symmetric(X))))]...
    [:(q[2] * $part(sum($f))) => with(Z) for part in (:real, :imag) for f in (:(Matrix(Diagonal(X'))), :(diag(X')), :(tr(X')), :(X'))]...
    # A matrix with a structure as a plain one, also of small whole numbers.
    [:(q[2] .* $f) => with(X; q = Q[1:1]) for f in (:(Matrix(X)), :(sum(X; dims = 1)), :(maximum(X; dims = 2)), :(cumsum(X; dims = 1)))
        for X in ([true false; true true], UInt8[200 1; 100 100], Int8[100 -128; 3 4]', A', Symmetric(A), Symmetric(A, :L), LowerTriangular(A),
            UnitLowerTriangular(A), Diagonal([1.0, 2, 3]))]...
    [:(q[2] .* imag.($f)) => with(Z'; q = Q[1:1]) for f in (:(Matrix(X)), :(sum(X; dims = 1)))]...
    # Unit matrices: infinite numbers beside the zeros, whole numbers that the entries round.
    [:((q[2] .* X) .+ $s .* Matrix{$E}(I, 3, 3)) => with(A) for s in (:(q[1]), Int8(-1)) for E in (Float64, Float32, Bool, UInt8)]...
    [:(((q[2] .* X) .+ 16777217 .* Matrix{$E}(I, 3, 3)) .- 16777216) => with(A; q = Q[2:2]) for E in (Float64, Float32, Bool, Int)]...
    :((q[2] .* X) .+ q[1] .* Matrix(I, 3, 3)) => with(A)
    [:((q[2] .* X) .+ Matrix{Float64}($s * I, 3, 3)) => with(A) for s in (:(q[1]), Inf)]...
    :(((q[2] .* X) .+ Matrix{Float32}(16777217 * I, 3, 3)) .- 16777216) => with(A; q = Q[2:2])
    [f => with(A) for f in (:(X + q[1] * I), :(X - q[1] * I), :(q[1] * I + X), :((q[2] .* X) + 2I))]...
    # `I(n)` is a diagonal matrix.
    [f => with(A) for f in (:(I(3) * q), :((2.0 * I(3)) * q), :((q[1] * I(3)) * q), :(I(3) .* q[1]), :(X .+ q[1] .* I(3)), :(X + q[1] * I(3)),
        :((q[2] .* X) - I(3)), :((q[2] .* X) .- I(3)), :(q' * I(3)), :(q[1] .* Matrix(I(3))), :(q[1] * sum(I(3))), :(Matrix(q[1] * I(3))),
        :(X * (q[1] * I(3))), :((I(3) + X) * q), :((q[2] * I(3)) \ q), :((q[2] .* X) .* I(3)),
        :(LowerTriangular(q[2] .* X) \ I(3)), :(hcat(q[1] .* X, I(3))), :(vcat(q[1] .* X, I(3))), :((2.0 .* I(3)) * q), :((q[1] .* X) .+ 2.0 .* I(3)),
        :(q[1] .* (1 .- I(3))), :(q[1] .* (I(3) .== 1)), :(q[1] * tr(I(3))), :(q .* diag(2.0 * I(3))), :(I(3) / q[1]), :(X .- q[1] .* I(3)))]...
    :(cholesky(Symmetric(q[2] .* X)) \ I(3)) => with(A'A + I; q = Q[1:1])
    [f => with(A; q = Q[1:2]) for f in (:(cholesky(q[1] * I(3)).L), :(cholesky(Diagonal(q)) \ X), :(cholesky(Symmetric(q[1] * I(3))) \ X[:, 1]),
        :(cholesky(Hermitian(Diagonal(q), :L)) \ X), :(cholesky(Symmetric(2.0 * I(3))) \ q))]...
    # The factor of a diagonal of data and of one that is followed. The first entry that is not above 0 throws.
    [f => each([[2.0, 0.5, 3.0], [2.0, 0.0, 3.0], [1.0, -1.0, 2.0], [NaN, 1.0, 1.0], [1.0, 2.0]]; q = Q[1:2]) for F in (:(cholesky(Diagonal(X))), :(cholesky(Symmetric(Diagonal(q .* X)))))
        for f in (:($F.L * q), :($F.U' \ q), :($F \ q), :(logdet($F) .* q))]...
    # A solve with a diagonal, in which a 0 throws.
    [:(Diagonal(X) \ (q[1] .* Y)) => [(p, D, Y) for p in Q[1:3] for D in ([2.0, 0.5, 3.0], [1.0, 0.0, 2.0], [Inf, NaN, 1.0], [1.0, 2.0])] for Y in (A[:, 1], A)]...
    :(Diagonal(X) \ (q[1] .* Y)) => with([2.0], A)
    [f => with(A) for f in (:(Diagonal(q) \ X), :(Diagonal(q)' \ X[:, 1]), :(cholesky(Diagonal(abs.(q))).L \ X))]...
    # A number and a triangle: what is not stored stays 0.
    [f => with(A) for W in (:LowerTriangular, :UpperTriangular, :UnitLowerTriangular, :UnitUpperTriangular) for f in (:(q[1] * $W(X)), :($W(X) * q[1]), :($W(X) / q[1]), :($W(q[2] .* X) / 0.0))]...
    [f => with(A) for f in (:(q[1] * Diagonal(q)), :(Diagonal(q) / q[1]), :(Diagonal(X[:, 1]) / q[1]), :((LowerTriangular(X) / q[2]) \ q))]...
    # Rows.
    [:(q' * X) => with(X) for X in (A, Float32.(A), [1 2 3; 4 5 6; 7 8 9], Symmetric(A), Diagonal([1.0, 2, 3]), A', Z, Z', [Inf 1 2; 3 4 5; 6 7 8])]...
    [f => with(Z[:, 1]) for f in (:(X' * q), :(transpose(X) * q), :(q' + X'), :(q' * X[1]), :(q' .* imag.(X')), :(q' + imag.(X')), :(q[1] * imag(X' * X[1:3])))]...
    [f => with(A) for f in (:(hcat(q', X[1, :]')), :(hcat(q', 2.0)), :(vcat(q', X)))]...
    :(hcat(q', X)) => with(1.0 + 2im)
    # Factorizations.
    [:(cholesky(Symmetric(X)) \ (q[2] .* Y)) => with(A'A + I, Y; q = Q[1:1]) for Y in (A[:, 1], A, [1, 2, 3], UInt8[1, 2, 255], [true, false, true], zeros(3, 0))]...
    [f => with(A'A + I; q = Q[1:1]) for f in (:(cholesky(Symmetric(q[2] .* X)).L), :(cholesky(Symmetric(q[2] .* X)).U), :(cholesky(Symmetric(q[2] .* X, :L)).U),
        :(cholesky(q[2] .* X).U), :(Hermitian(q[2] .* X, :L)))]...
    :(cholesky(q[2] .* X).U) => each([A, -(A'A), zeros(0, 0)]; q = Q[1:1])
    # Along an axis, also of no entry.
    [:($f(abs, q[2] .* X; dims = $d)) => each(SHAPES; q = Q[1:1]) for f in (:maximum, :minimum) for d in (1, 2)]...
    [:($f(q[1] .* X; dims = $d)) => each(SHAPES) for f in (:sum, :cumsum, :maximum) for d in (1, 2)]...
    # Columns in the cells of a plate.
    [:(plate(eachcol(q[2] .* X), Y) do c, z; $cell; end) => with(A, ComplexF64[1im, 2im, 1 - 1im]; q = Q[1:2])
        for cell in (:(sum(turned.(c, z))), :(c[1] * imag(sum((c .> 0) .* z))), :(sum(c .* imag.((c .> 0) .* z))))]...
    [:(plate(eachcol(q[2] .* X)) do c; $cell; end) => with(A, k; q = Q[1:2]) for cell in (:(c[1] * dot(c .> 0, Y)), :(sum(c) * dot(Y, c .> 0)))
        for k in (UInt8[200, 100, 1], Int8[100, 100, 1], [true, false, true], [0.5, 1, 2])]...
    :(plate(eachcol(q[2] .* X)) do c; c[1] * dot(Int8.(c .> 0) .* Int8(100), Y); end) => with(A, Int8[1, 1, 1]; q = Q[1:2])
    [:(plate(eachcol(q[2] .* X)) do c; $cell; end) => with(A, Z[:, 1]; q = Q[1:2]) for cell in (:(c[1] * imag(dot(Y, c .> 0))), :(c[1] * imag(dot(c .> 0, Y))))]...
]
# Julia leaves out the columns of `X` for which `Y` is 0, and we do not: `NaN` where one holds `Inf`. The slope
# that Julia's form has in that entry of `Y`, 0, is not that of the product. The description of the package says so.
const LEFT_OUT = :(dot(q, X, Y)) => with([1.0 Inf; 2 3; 4 5], [1.0, 0.0]; q = Q[1:1])
# Some versions of Julia solve with the factor of a diagonal as with a full triangle, and 0 times `Inf` makes the other entries `NaN`.
# We divide each entry, as the other versions do. The description of the package says so.
const DIVIDED = :(cholesky(Diagonal(X)) \ q) => with([2.0, 0.5, 3.0]; q = Q[3:3])
# What the package refuses. Julia takes all but the first two, for which it throws as well, and a row that comes off
# this list is a gain. Those with complex numbers are here so that `x'` is compared once a gradient flows through them.
const REFUSED = Set{Any}([[(:(q[2] .* cumsum(X; dims = 1)), (T,)) for T in (Symmetric{Float64,M}, Diagonal{Float64,V})];
    (:(hcat(q', X)), (ComplexF64,));
    [(:($W(q[2] .* X) / 0.0), (M,)) for W in (:UnitLowerTriangular, :UnitUpperTriangular)];
    [(f, (Vector{ComplexF64},)) for f in (:(X' * q), :(transpose(X) * q), :(q' + X'), :(q' * X[1]))];
    [(:(q' * X), (typeof(X),)) for X in (Z, Z')]])

# `+` and `-` without a dot, for every pair of these shapes. No weight stands beside the result, as in
# the rows above: where Julia throws, a weight of another size would throw as well.
const COLUMNS, MATRICES = [[1.0, 2, 4], [3.0], Float64[]], [A, collect(R'), reshape([1.0, 2, 4], 3, 1), [1.0 2 4], fill(3.0, 1, 1), zeros(0, 1)]
as_row(x) = :($x')
const SUMMED = [(identity, COLUMNS), (as_row, COLUMNS), (identity, MATRICES)]
# The gradient in both sides, or in one beside data. The slope of `sum` does not read the result.
const SIDES = Any[((x, y) -> :($f($(x(:(q[1] .* X))), $(y(:(q[2] .* Y))))), :(sum(abs2, G) * W)) for f in (:+, :-)]
push!(SIDES, ((x, y) -> :($(x(:(q[1] .* X))) + $(y(:Y))), :(sum(G) * W)), ((x, y) -> :($(x(:X)) - $(y(:(q[1] .* Y)))), :(sum(G) * W)))
const THREE = [f => [(X, Y) for (X, Y) in ((A, [1.0, 2, 4]), (fill(3.0, 1, 1), [2.0]), ([1.0 2 4], [2.0]))] for f in (:((q[1] .* X) + Y + Y'), :(Y - Y' + q[1] .* X), :(Y' + (q[1] .* X) + Y))]
# The check of a loop's pass and of an arm, which reads no entry of the result on the way back.
const INSIDE = [:(begin; s = 0.0; for t in 1:2; s += sum((q[t] .* X) + Y); end; s; end), :(if q[1] > 0; sum((q[1] .* X) + Y); else; q[2]; end)]
# Left out: two rows without an entry, whose `sum` throws in Julia. The gradient gives 0 for that.
sums_without_a_dot() = Any[
    [(form(x, y), lp, X, Y) for (form, lp) in SIDES for (x, xs) in SUMMED for (y, ys) in SUMMED for X in xs for Y in ys if !(x === y === as_row && isempty(X) && isempty(Y))]
    [(form, lp, X, Y) for (form, cases) in THREE for lp in (:(sum(abs2, G) * W), :(sum(G) * W)) for (X, Y) in cases]
    [(form, :(G * W), X, Y) for form in INSIDE for (X, Y) in ((fill(3.0, 1, 1), [2.0]), (A, [1.0, 2, 4]))]]
const SLOPES = IdDict{Any,Any}()
slope_alone(spec) = get!(() -> prepare(extract(gradient_kernel(spec; active = :q, want = :lp); want = :q_bar)), SLOPES, spec)
function without_a_weight(call, lp, X, Y)
    plain, args = get!(() -> @eval((q, X, Y, W) -> (G = $call; $lp)), PLAIN, (call, lp)), (Q[1], X, Y, 1.0)
    spec = kernel_of(call, [:(X::$(typeof(X))), :(Y::$(typeof(Y)))], Float64, lp)
    theirs, ours = value(plain, args), value((args...) -> Base.invokelatest(gradient_of, spec)(args...), args)
    alone = value((args...) -> Base.invokelatest(slope_alone, spec)(args...), args)
    (; args, theirs, ours, alone, slopes = ours isa Tuple ? Base.invokelatest(difference, plain, args, 1) : nothing)
end
# An array and a number, for which Julia has no method.
const NO_METHOD = [:(q + 2.0), :(2.0 - q), :(q + q + q[1]), :(q' + 2.0), :((q[1] .* X) + 2.0), :(X - q[1])]

# These have buffers of their own.
const NO_BYTES = Any[:(tril(q[1] .* X)) => A, :(triu(q[1] .* X)) => A, :((q[2] .* X) .+ q[1] .* Matrix{Float64}(I, 3, 3)) => A,
    :((2.0 * I(3)) * q) => A, :((q[1] * I(3)) * q) => A, :(LowerTriangular(X) / q[1]) => A,
    :(q[1] .* imag.(diag(X'))) => Z, :(q[1] .* real.(diag(Hermitian(X)))) => Z,
    :(cholesky(Diagonal(X)).L * q) => [2.0, 0.5, 3.0], :(cholesky(Diagonal(X)) \ q) => [2.0, 0.5, 3.0], :(cholesky(Diagonal(q)) \ X) => A, :(Diagonal(q) \ X) => A]
function bytes_of(call, X)
    spec = @eval @kernel $(gensym(:bytes))(q::V, X::$(typeof(X))) = begin lp::Float64 = sum(abs2, $call) end
    args = first(Q), X
    g = Base.invokelatest(gradient_kernel, spec; active = :q)
    reusing = Base.invokelatest(prepare_nonallocating, g, args...)
    foreach(_ -> Base.invokelatest(allocated, reusing, args), 1:2)
    Base.invokelatest(allocated, reusing, args)
end
@kernel factor_of_data(q::V, w::V) = begin lp::Float64 = sum(abs2, cholesky(Diagonal(w)).L * q) end
@kernel factor_followed(q::V, w::V) = begin lp::Float64 = sum(abs2, cholesky(Diagonal(q)).L * w) end
@kernel factor_of_matrix(q::V, w::V) = begin lp::Float64 = sum(abs2, cholesky(q[1] .* Matrix(Diagonal(w))).L * w) end
# What a loop has carried, read after it.
@kernel running_after(q::V, y::V) = begin
    lp::Float64 = begin
        v = q .* 2.0
        for t in 1:length(y)
            v = v .* y[t]
        end
        sum(abs2, cumsum(v))
    end
end
@kernel folded_after(q::V, y::V) = begin
    lp::Float64 = begin
        K = q * q'
        for t in 1:length(y)
            K = K .* y[t]
        end
        sum(abs2, 2.0 .* Symmetric(K))
    end
end
# The two without a loop.
const AFTER = [running_after => (q, y) -> sum(abs2, cumsum(2prod(y) .* q)), folded_after => (q, y) -> 4 * sum(abs2, prod(y) .* q * q')]
end

@testset "as in plain Julia" begin
    refused = Set{Any}()
    for (call, cases) in PlainJulia.ROWS, (; args, theirs, ours, slopes) in PlainJulia.both(call, cases)
        if ours isa GradientError
            push!(refused, (call, typeof.(args[2:end-1])))
        else
            same = PlainJulia.agrees(ours, theirs, slopes)
            same || println("  differs: ", PlainJulia.on_one_line(call), " for ", args[1:end-1], ": Julia ", theirs, slopes === nothing ? "" : " with $slopes", ", ours ", ours)
            @test same
        end
    end
    foreach(((call, types),) -> println("  refused: ", PlainJulia.on_one_line(call), " of ", types), setdiff(refused, PlainJulia.REFUSED))
    @test refused == PlainJulia.REFUSED
    for (call, lp, X, Y) in PlainJulia.sums_without_a_dot()
        (; args, theirs, ours, alone, slopes) = PlainJulia.without_a_weight(call, lp, X, Y)
        same = PlainJulia.agrees(ours, theirs, slopes) && (theirs isa Exception ? alone isa DimensionMismatch : alone ≈ ours[2])
        same || println("  differs: ", PlainJulia.on_one_line(call), " for ", args[2:3], ": Julia ", theirs, ", ours ", ours, ", the slope alone ", alone)
        @test same
    end
    for call in PlainJulia.NO_METHOD
        (; theirs, ours) = only(PlainJulia.both(call, PlainJulia.with(PlainJulia.A; q = PlainJulia.Q[1:1])))
        @test theirs isa MethodError && ours isa GradientError
    end
    (; theirs, ours) = only(PlainJulia.both(PlainJulia.LEFT_OUT...))
    # 2 stands for `NaN`. Julia 1.10.14 gives that too, other versions up to 1.13.2 do not.
    @test ours[1] == 2 >= theirs
    (; theirs, ours) = only(PlainJulia.both(PlainJulia.DIVIDED...))
    # Three entries with the weights 1, 2 and 3: `Inf, 2.0, 2 / 3`. Julia gives either that or `NaN` in each, and it changes
    # between patch versions: 1.13.3 divides, 1.13.4 does not.
    @test ours[1] ≈ atan(Inf) + 2 * atan(2.0) + 3 * atan(2 / 3)
    @test theirs == 2 * (1 + 2 + 3) || theirs ≈ ours[1]
    # A `Diagonal` is factored by its diagonal alone, without a full matrix.
    full_matrix(kernel) = occursin(r"\b(dense|checked_symmetric)\b", string(code_expr(gradient_kernel(kernel; active = :q))))
    @test full_matrix.((PlainJulia.factor_of_data, PlainJulia.factor_followed, PlainJulia.factor_of_matrix)) == (false, false, true)
    for (call, X) in PlainJulia.NO_BYTES
        @test PlainJulia.bytes_of(call, X) == 0
    end
    for (kernel, plain) in PlainJulia.AFTER, passes in 0:2
        args = [0.7, -1.2, 0.4], [1.3, 0.8][1:passes]
        value, slopes = Base.invokelatest(PlainJulia.gradient_of(kernel), args...)
        @test value ≈ plain(args...) rtol = 1e-12
        @test slopes ≈ PlainJulia.difference(plain, args, 1) rtol = 1e-7
    end
end
