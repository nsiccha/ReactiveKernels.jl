using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test
isdefined(@__MODULE__, :difference) || include("differences.jl")

# A value that has another type in the gradient than in Julia, with the same numbers. `S`, `H`, `L`, `D` and `C` are made
# of `q`. Each line gives `x`, whose type is asked for in three ways: `typeof(x) === T`, `x isa T`, and a function that
# Julia chooses by the type of `x`, for which the gradient is refused where it would choose another one.
module Kinds
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
kind(x) = 3.0
kind(x::Symmetric{Float64,M}) = 4.0
kind(x::Union{Hermitian{Float64,M},LowerTriangular{Float64,M},UpperTriangular{Float64,M},Diagonal{Float64,V}}) = 2.0
kind(x::Union{Symmetric,Hermitian}, y) = sum(abs2, x * y)
kind(x::AbstractMatrix, y) = 7.0 * sum(abs2, x * y)
struct Box{T}
    x::T
end
const MADE = "S = Symmetric(q * q' + 3.0I); H = Hermitian(q * q' + 3.0I); L = LowerTriangular(A .* q'); D = Diagonal(q); C = cholesky(S)"
end
const KIND_ARGUMENTS = ([0.7, -0.4, 1.3], [1.5, 0.2, -0.8], [1.1 0.3 -0.7; 0.2 1.9 0.5; -0.4 0.6 1.4])
const KINDS = ("S + S", "S - S", "-S", "S + 2.0I", "S / 2.0", "2.0 * S", "H * 2.0", "H + H", "-H", "D + D", "D + 2.0I", "L + L", "L + D", "L + 2.0I",
    "Hermitian(A .* q', :L)", "cholesky(Symmetric(A .* q' + 9.0I, :L)).U", "C.L", "C.L + C.L", "transpose(C.L)", "q[1] > 0 ? 2.0 * S : 3.0 * S")
const SAME_KIND = ("S", "H", "-D", "-L", "C.U", "2.0 .* S", "Matrix(S)", "L * D", "2.0 * L", "Symmetric(A .* q', :L)")
of_kinds(line) = Base.invokelatest(Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(Kinds.MADE); $line; end")), KIND_ARGUMENTS...)
gradient_in_kinds(line) = Base.invokelatest(gradient_kernel,
    Core.eval(Kinds, Meta.parse("@kernel line_$(hash(line))(q::V, y::V, A::M) = begin; lp::Float64 = begin; $(Kinds.MADE); $line; end; end")); active = :q)
function is_right(line)
    value, slope = Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds(line)), KIND_ARGUMENTS...)
    # Each line is a number that the type decides, times `q[1]`.
    value == of_kinds(line) && slope ≈ [value / KIND_ARGUMENTS[1][1], 0.0, 0.0]
end
@testset "matrix types: the type of $x" for x in (KINDS..., SAME_KIND...)
    T, name = typeof(of_kinds(x)), "Type$(hash(x))"
    Core.eval(Kinds, :(const $(Symbol(name)) = $T))
    # In one kernel. Each answer has a digit of its own.
    asked = ("typeof(x) === $name", "x isa $name", "x isa $(nameof(T))", "x isa Matrix")
    @test is_right("x = $x; ($(join(("($a ? 1.0 : 2.0) * $(10^k)" for (k, a) in enumerate(asked)), " + "))) * q[1]")
    x in KINDS ? (@test_throws GradientError gradient_in_kinds("x = $x; kind(x) * q[1]")) : @test is_right("x = $x; kind(x) * q[1]")
end
@testset "matrix types: a call that Julia chooses by a type which is another one here" begin
    for line in ("kind(2.0 * S, y)", "sum(parent(2.0 * S))", "sum((S + S).data)",
            # One step stands for both here, so its type is that of neither for sure.
            "a = Matrix(S) .* 2.0; b = S .* 2.0; c = 2.0 * S; d = S * 2.0; (typeof(a) === M ? 1.0 : 2.0) * q[1] + kind(c) * q[2] + kind(d) * q[3]")
        @test_throws GradientError gradient_in_kinds(line)
    end
    for line in ("((2.0 * S)' isa Symmetric ? 1.0 : 2.0) * q[1]", "(adjoint(2.0 * S) isa Symmetric ? 1.0 : 2.0) * q[1]", "(C.L' isa UpperTriangular ? 1.0 : 2.0) * q[1]")
        @test is_right(line)
    end
    for line in ("kind((2.0 * S)') * q[1]", "kind(Box(2.0 * S).x) * q[1]", "kind([2.0 * S][1]) * q[1]")
        @test_throws GradientError gradient_in_kinds(line)
    end
    for (method, line) in (:(Base.sum(X::Symmetric{Float64,M}) = 3.0) => "sum(2.0 * S)", :(LinearAlgebra.diag(X::LowerTriangular{Float64,M}) = X.data[:, 1]) => "sum(diag(C.L))",
            :(Base.:*(X::Symmetric{Float64,M}, x::V) = 3.0 .* x) => "sum((2.0 * S) * y)")
        Core.eval(Kinds, method)
        f = Core.eval(Kinds, first(first(method.args).args))
        own = [m for m in methods(f) if m.module === Kinds]
        try
            @test_throws GradientError gradient_in_kinds(line)
        finally
            foreach(Base.delete_method, own)
        end
    end
    value, slope = Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds("kind(S, y)")), KIND_ARGUMENTS...)
    @test value ≈ of_kinds("kind(S, y)")
    @test close_to(slope, difference(q -> sum(abs2, (q * q' + 3.0Kinds.I) * KIND_ARGUMENTS[2]), (KIND_ARGUMENTS[1],), 1); tolerance = 1e-7)
end

@testset "matrix types: the type of a matrix that a loop of $n passes carries" for n in 0:2
    asked = "(X isa Symmetric ? 1.0 : 2.0) * q[1]"
    for line in ("X = 2.0 * S; for k in 1:$n; X = 2.0 * X; end; $asked", "X = 2.0 * S; t = 0.0; for k in 1:$n; X = X + S; t += $asked; end; t + q[1]",
            "X = Matrix(S); for k in 1:$n; X = X * A; end; $asked")
        @test is_right(line)
    end
    # Julia's type depends on the number of passes, or changes between them.
    for start in ("X = 2.0 * S; for k in 1:$n; X = X * A", "X = Matrix(S); for k in 1:$n; X = 2.0 * Symmetric(X)")
        @test_throws GradientError gradient_in_kinds("$start; end; $asked")
        @test_throws GradientError gradient_in_kinds("$start; end; kind(X) * q[1]")
        # At the end of a pass it is always the same.
        @test is_right("$(replace(start, "for" => "t = 0.0; for")); t += $asked; end; t")
        value, slope = Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds("$start; end; sum(abs2, X)")), KIND_ARGUMENTS...)
        plain = Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(Kinds.MADE); $start; end; sum(abs2, X); end"))
        at(q) = Base.invokelatest(plain, q, KIND_ARGUMENTS[2:3]...)
        @test value ≈ at(KIND_ARGUMENTS[1])
        @test close_to(slope, difference(at, (KIND_ARGUMENTS[1],), 1); tolerance = 1e-7)
    end
end

# What is not stored in a triangle or a diagonal matrix takes no part in a product or a solve, also beside `Inf`.
agrees_in_kinds(line) = (at = KIND_ARGUMENTS; plain = Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(Kinds.MADE); $line; end"));
    found = Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds(line)), at...);
    found[1] ≈ Base.invokelatest(plain, at...) && close_to(found[2], difference(q -> Base.invokelatest(plain, q, at[2:3]...), (at[1],), 1); tolerance = 1e-7))
right_beside_inf(line) = (at = (KIND_ARGUMENTS[1], [Inf, 1.0, 2.0], KIND_ARGUMENTS[3]);
    isequal(Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds(line)), at...)[1],
        Base.invokelatest(Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(Kinds.MADE); $line; end")), at...)))
@testset "matrix types: $X beside Inf" for X in ("D + D", "2.0 * D", "-D", "D / 2.0", "D + 2.0I", "L + L", "2.0 * L", "-transpose(L)", "C.L + C.L", "S + S", "S + 2.0I")
    # A solve with a symmetric matrix is refused.
    for used in (startswith(X, "S") ? ("(X * y)[2]",) : ("(X * y)[2]", "(X \\ y)[2]"))
        @test right_beside_inf("X = $X; $used")
        line = "X = $X; $used"
        slope = Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds(line)), KIND_ARGUMENTS...)[2]
        plain = Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(Kinds.MADE); $line; end"))
        @test close_to(slope, difference(q -> Base.invokelatest(plain, q, KIND_ARGUMENTS[2:3]...), (KIND_ARGUMENTS[1],), 1); tolerance = 1e-7)
    end
end
@testset "matrix types: $X and a number beside Inf" for X in ("D + D", "L + L", "-transpose(L)", "C.L + C.L", "S + S"), used in ("y[1] * X", "X * y[1]", "X / (y[2] - 1.0)")
    @test all(right_beside_inf("X = $X; ($used)[$i, $k]") for (i, k) in ((1, 2), (2, 1), (2, 2)))
end
# There is `0.0` beside a triangle, also with a minus.
@testset "matrix types: the sign of a zero of $X" for X in ("-D", "-(2.0 * D)", "-(D + D)", "-L", "-(L + L)", "-C.L", "-transpose(L)", "-UpperTriangular(A)", "-1.0 * D", "D - D", "-S")
    @test all(is_right("X = $X; r = 1 / X[$i, $k]; (r > 0 ? 1.0 : r < 0 ? 2.0 : 3.0) * q[1]") for (i, k) in ((1, 2), (2, 1), (1, 1)))
end
# A loop without a pass gives its `Symmetric`, and one with passes a plain matrix. What is made of it is as open.
@testset "matrix types: a type that a loop or a branch leaves open" begin
    Core.eval(Kinds, quote
        only_plain(x::M) = sum(x)
        of(c::SubArray{Float64,1,<:Symmetric}) = 1.0
        of(c::AbstractVector) = 2.0
    end)
    for X in ("X = 2.0 * S; for k in 1:0; X = X * A; end", "X = q[1] > 0 ? 2.0 * S : Matrix(S)")
        for line in ("Y = 3.0 * X; (Y isa Symmetric ? 1.0 : 2.0) * q[1]", "Y = -X; kind(Y) * q[1]", "only_plain(X)", "only_plain(2.0 * X)")
            @test_throws GradientError gradient_in_kinds("$X; $line")
        end
        for line in ("sum(2.0 * X)", "sum(X * y)", "Y = 3.0 * X; sum(abs2, Y)")
            @test agrees_in_kinds("$X; $line")
        end
    end
    for each in ("eachcol", "eachrow")
        @test_throws GradientError gradient_in_kinds("s = 0.0; for c in $each(2.0 * S); s += of(c); end; s * q[1]")
        @test agrees_in_kinds("s = 0.0; for c in $each(2.0 * S); s += maximum(c) * y[1]; end; s")
    end
    plate_over(name, cell) = Core.eval(Kinds, Meta.parse("@kernel $name(q::V, y::V, A::M) = begin; B = 2.0 * Symmetric(A * q[1]); lp::Float64 = sum(plate(eachcol(B)) do c; $cell; end); end"))
    @test_throws GradientError Base.invokelatest(gradient_kernel, plate_over(:asks_in_a_plate, "of(c) * c[1]"); active = :q)
    value, slope = Base.invokelatest(Base.invokelatest(prepare, Base.invokelatest(gradient_kernel, plate_over(:adds_in_a_plate, "maximum(c) + c[1]"); active = :q)), KIND_ARGUMENTS...)
    of_columns(q) = sum(c -> maximum(c) + c[1], eachcol(2.0 * Symmetric(KIND_ARGUMENTS[3] * q[1])))
    @test value ≈ of_columns(KIND_ARGUMENTS[1]) && close_to(slope, difference(of_columns, (KIND_ARGUMENTS[1],), 1); tolerance = 1e-7)
end
@testset "matrix types: what Julia does not have for the type that a value has there" begin
    Core.eval(Kinds, :(only_plain(x::M) = sum(x)))
    for line in ("sum(cumsum(2.0 * S; dims = 1))", "sum(cumsum(2.0 * D; dims = 2))", "only_plain(2.0 * S)")
        @test_throws Exception of_kinds(line)
        @test_throws GradientError gradient_in_kinds(line)
    end
    for line in ("sum(cumsum(Matrix(S); dims = 1))", "sum(cumsum(L + L; dims = 1))", "only_plain(Matrix(S))", "sum(abs2, sum(2.0 * S; dims = 1))",
            "sum(maximum(2.0 * S; dims = 2))", "sum(abs2, 2.0 * S)", "maximum(abs2, 2.0 * S)", "sum(abs2, 3.0 .* (2.0 * S))")
        value, slope = Base.invokelatest(Base.invokelatest(prepare, gradient_in_kinds(line)), KIND_ARGUMENTS...)
        plain = Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(Kinds.MADE); $line; end"))
        @test value ≈ of_kinds(line)
        @test close_to(slope, difference(q -> Base.invokelatest(plain, q, KIND_ARGUMENTS[2:3]...), (KIND_ARGUMENTS[1],), 1); tolerance = 1e-7)
    end
end
# A form with `dims`, of each column or with a function takes another way in the gradient than in Julia.
Core.eval(Kinds, :(least(x) = minimum(x) + 1.0))
const TAKEN_ANOTHER_WAY = (
    :(Base.broadcasted(::typeof(*), a::Float64, X::Symmetric{Float64,M}) = 7.0) => "sum(3.0 .* (2.0 * S))",
    :(Base.sum(f::Function, X::Symmetric{Float64,M}) = 7.0) => "sum(abs2, 2.0 * S)",
    :(Base.maximum(f::Function, X::Symmetric{Float64,M}) = 7.0) => "maximum(abs2, 2.0 * S)",
    :(Base.sum(X::Symmetric{Float64,M}; dims) = [7.0]) => "sum(sum(2.0 * S; dims = 1))",)
@testset "matrix types: an own method for $line" for (method, line) in TAKEN_ANOTHER_WAY
    @test !(gradient_in_kinds(line) isa Exception)
    f = Core.eval(Kinds, first(first(method.args).args))
    Core.eval(Kinds, method)
    own = [m for m in Base.invokelatest(methods, f) if m.module === Kinds]
    # A method with keywords is two.
    by_keyword = [m for m in Base.invokelatest(methods, Core.kwcall, Tuple{Any,typeof(f),Vararg}) if m.module === Kinds]
    try
        @test length(own) == 1
        @test_throws GradientError gradient_in_kinds(line)
    finally
        foreach(Base.delete_method, [own; by_keyword])
    end
end

Core.eval(Kinds, quote
    const S2 = Symmetric{Float64,M}
    const COLUMN, COLUMNS = typeof(first(eachcol(Symmetric(zeros(2, 2))))), typeof(eachcol(Symmetric(zeros(2, 2))))
    const ROWS = typeof(eachrow(Symmetric(zeros(2, 2))))
    const PLAIN_COLUMN, PLAIN_COLUMNS = typeof(first(eachcol(zeros(2, 2)))), typeof(eachcol(zeros(2, 2)))
end)
# What runs over columns, where the gradient counts them. An index needs no `iterate`.
const RUNS_OVER = (
    :(Base.iterate(X::COLUMNS) = (7.0 .* X[1], 2)) => ("eachcol(2.0 * S)", "enumerate(eachcol(2.0 * S))", "zip(eachcol(2.0 * S), y)"),
    :(Base.iterate(X::COLUMNS, state) = nothing) => ("eachcol(2.0 * S)", "enumerate(eachcol(2.0 * S))", "zip(eachcol(2.0 * S), y)"),
    :(Base.iterate(X::Iterators.Enumerate{COLUMNS}, state) = nothing) => ("enumerate(eachcol(2.0 * S))",),
    :(Base.iterate(X::Iterators.Zip{Tuple{COLUMNS,V}}) = nothing) => ("zip(eachcol(2.0 * S), y)",),
    :(Base.enumerate(X::COLUMNS) = [(7, c) for c in X]) => ("enumerate(eachcol(2.0 * S))",),
    :(Base.zip(X::COLUMNS, y::V) = [(c, 7.0) for c in X]) => ("zip(eachcol(2.0 * S), y)",),
    :(Base.iterate(c::COLUMN, state) = nothing) => ("eachcol(2.0 * S)[1]", "view(2.0 * S, :, 1)"),
    :(Base.getindex(c::COLUMN, k::Int) = 7.0 * parent(c)[1, 1]) => ("eachcol(2.0 * S)[1]",),)
@testset "matrix types: a loop over what an own method runs over: $method" for (method, all_of_them) in RUNS_OVER
    term(over) = startswith(over, "enumerate") ? "for (k, c) in $over; s += k * c[1]; end" : startswith(over, "zip") ? "for (c, v) in $over; s += v * c[1]; end" :
        endswith(over, r"\[1\]|1\)") ? "for v in $over; s += v * v; end" : "for c in $over; s += c[1] * c[2]; end"
    lines = ["s = 0.0; $(term(over)); s" for over in all_of_them]
    @test all(agrees_in_kinds, lines)
    Core.eval(Kinds, method)
    own = [m for f in (iterate, enumerate, zip, getindex) for m in Base.invokelatest(methods, f) if m.module === Kinds]
    try
        @test length(own) == 1
        foreach(line -> (@test_throws r"(iterate|enumerate|zip|getindex|Enumerate|Zip)" gradient_in_kinds(line)), lines)
        only(own).name === :getindex || @test agrees_in_kinds("eachcol(2.0 * S)[1][1]")
    finally
        foreach(Base.delete_method, own)
    end
end

# The same for the column of a plate, whose steps run over all columns at once.
const IN_A_PLATE = (
    :(Base.length(X::SubArray{Float64,1,M}) = 7) => "sum(c) / length(c)",
    :(Base.length(X::SubArray{Float64,1,M}) = 7) => "length(c) * c[1]",
    :(Base.size(X::SubArray{Float64,1,M}) = (7,)) => "c[1] * length(c)",)
plate_in_kinds(cell) = Base.invokelatest(gradient_kernel, Core.eval(Kinds, Meta.parse(
    "@kernel plate_$(hash(cell))(q::V, y::V, A::M) = begin; B = A .* q[1]; lp::Float64 = sum(plate(eachcol(B)) do c; $cell; end); end")); active = :q)
@testset "matrix types: an own method for $cell in a plate over columns" for (method, cell) in IN_A_PLATE
    in_julia(q, y, A) = sum(c -> Base.invokelatest(Core.eval(Kinds, Meta.parse("(c, y) -> $cell")), c, y), eachcol(A .* q[1]))
    agrees(g) = (at = KIND_ARGUMENTS; found = Base.invokelatest(Base.invokelatest(prepare, g), at...);
        found[1] ≈ in_julia(at...) && close_to(found[2], difference(q -> in_julia(q, at[2:3]...), (at[1],), 1); tolerance = 1e-7))
    @test agrees(plate_in_kinds(cell))
    f = Core.eval(Kinds, first(first(method.args).args))
    Core.eval(Kinds, method)
    own = [m for m in Base.invokelatest(methods, f) if m.module === Kinds]
    try
        @test length(own) == 1
        # Refused, or what the method gives.
        g = try plate_in_kinds(cell) catch e; e isa GradientError ? nothing : rethrow() end
        @test g === nothing || agrees(g)
    finally
        foreach(Base.delete_method, own)
    end
end
