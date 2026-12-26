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
# What takes a column or an entry, where the gradient reads the matrix below.
const TAKES_AN_ENTRY = (
    :(Base.getindex(c::COLUMN, k::Int) = 7.0 * parent(c)[1, 1]) => "2.0 * S",
    :(Base.view(X::S2, ::Colon, k::Int) = 7.0 .* X[:, k]) => "2.0 * S",
    :(Base.getindex(X::COLUMNS, k::Int) = 7.0 .* parent(X)[:, k]) => "2.0 * S",
    :(Base.getindex(c::PLAIN_COLUMN, k::Int) = 7.0 * parent(c)[1, 1]) => "A .* q",
    :(Base.view(X::M, ::Colon, k::Int) = 7.0 .* X[:, k]) => "A .* q",
    :(Base.getindex(X::PLAIN_COLUMNS, k::Int) = 7.0 .* parent(X)[:, k]) => "A .* q")
@testset "matrix types: an own method takes an entry: $method" for (method, X) in (TAKES_AN_ENTRY..., :(Base.getindex(X::S2, i::Int, j::Int) = 7.0 * parent(X)[i, j]) => "")
    lines = isempty(X) ? ("X = 2.0 * S; X[1, 1]", "(S + S)[2, 1]") :
        ("s = 0.0; for c in eachcol($X); s += c[1]; end; s", "X = $X; s = 0.0; for c in eachcol(X); s += c[1] * y[2]; end; s", "eachcol($X)[1][1]")
    plate = isempty(X) ? nothing : Core.eval(Kinds, Meta.parse("@kernel an_entry_$(hash(method))(q::V, y::V, A::M) = begin; $(Kinds.MADE); X = $X; lp::Float64 = sum(plate(eachcol(X)) do c; c[1]; end); end"))
    of_the_plate() = Base.invokelatest(gradient_kernel, plate; active = :q, want = :lp)
    @test all(agrees_in_kinds, lines)
    plate === nothing || @test Base.invokelatest(Base.invokelatest(prepare, of_the_plate()), KIND_ARGUMENTS...)[1] ≈ of_kinds("sum(($X)[1, :])")
    Core.eval(Kinds, method)
    own = [m for f in (getindex, view) for m in Base.invokelatest(methods, f) if m.module === Kinds]
    try
        @test length(own) == 1
        foreach(line -> (@test_throws r"(getindex|view)" gradient_in_kinds(line)), lines)
        plate === nothing || @test_throws r"(getindex|view)" of_the_plate()
    finally
        foreach(Base.delete_method, own)
    end
end

# What runs over columns, where the gradient counts them. An index needs no `iterate`.
const RUNS_OVER = (
    :(Base.iterate(X::COLUMNS) = (7.0 .* X[1], 2)) => ("eachcol(2.0 * S)", "enumerate(eachcol(2.0 * S))", "zip(eachcol(2.0 * S), y)"),
    :(Base.iterate(X::COLUMNS, state) = nothing) => ("eachcol(2.0 * S)", "enumerate(eachcol(2.0 * S))", "zip(eachcol(2.0 * S), y)"),
    :(Base.iterate(X::PLAIN_COLUMNS, state) = nothing) => ("eachcol(A .* q)", "enumerate(eachcol(A .* q))"),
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

# A scan and a plate count their positions too.
const COUNTED = (
    :(Base.eachindex(X::ROWS) = size(X, 1):-1:1) => ("scan(eachrow(2.0 * S); init = 0.0) do carry, row; next = carry + row[1]; (next, next); end",),
    :(Base.eachindex(X::ROWS, y::V) = size(X, 1):-1:1) => ("scan(eachrow(2.0 * S), y; init = 0.0) do carry, row, v; next = carry + row[1] * v; (next, next); end",),
    :(Base.eachindex(y::V, X::PLAIN_COLUMNS) = 1:1) => ("scan(y, eachcol(A .* q); init = 0.0) do carry, v, c; next = carry + c[1] * v; (next, next); end",),
    :(Base.axes(X::ROWS) = (Base.OneTo(1),)) => ("scan(eachrow(2.0 * S); init = 0.0) do carry, row; next = carry + row[1]; (next, next); end", "plate(eachrow(2.0 * S)) do row; row[1] * row[2]; end"))
@testset "matrix types: an own method counts the positions: $method" for (method, all_of_them) in COUNTED
    kernels = [Core.eval(Kinds, Meta.parse("@kernel counted_$(hash((method, made)))(q::V, y::V, A::M) = begin; $(Kinds.MADE); s = $made; lp::Float64 = sum(s); end")) for made in all_of_them]
    at = KIND_ARGUMENTS
    gradients() = [Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp) for kernel in kernels]
    for (kernel, g) in zip(kernels, gradients())
        value, slope = Base.invokelatest(Base.invokelatest(prepare, g), at...)
        density = Base.invokelatest(prepare, extract(kernel; want = :lp))
        @test value ≈ Base.invokelatest(density, at...) && close_to(slope, difference((a...) -> Base.invokelatest(density, a...), at, 1); tolerance = 1e-7)
    end
    Core.eval(Kinds, method)
    own = [m for f in (eachindex, axes) for m in Base.invokelatest(methods, f) if m.module === Kinds]
    try
        @test length(own) == 1
        @test_throws r"(eachindex|axes)" gradients()
    finally
        foreach(Base.delete_method, own)
    end
end

# From the last row to the first the outputs are `X[2, 1]` and `X[2, 1] + X[1, 1]`: 16 at `q = [1, 2]`, where counted forward they add up to 20.
@testset "matrix types: a scan from the last row to the first is not taken as one from the first" begin
    Core.eval(Kinds, quote
        @kernel from_the_last(q::V) = begin; X = 2.0 * Symmetric(q * q' + 3.0I); s = scan(eachrow(X); init = 0.0) do carry, row; next = carry + row[1]; (next, next); end; lp::Float64 = sum(s); end
        @kernel two_from_the_last(q::V, y::V) = begin; X = 2.0 * Symmetric(q * q' + 3.0I); s = scan(eachrow(X), y; init = 0.0) do carry, row, v; next = carry + row[1] * v; (next, next); end; lp::Float64 = sum(s); end
    end)
    for (kernel, at, types) in ((Kinds.from_the_last, ([1.0, 2.0],), (Kinds.ROWS,)), (Kinds.two_from_the_last, ([1.0, 2.0], [1.0, 1.0]), (Kinds.ROWS, Kinds.V)))
        gradient() = Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
        @test all(Base.invokelatest(Base.invokelatest(prepare, gradient()), at...) .≈ (20.0, [12.0, 2.0]))
        given = length(types) == 1 ? :((X::ROWS,)) : :((X::ROWS, y::V))
        Core.eval(Kinds, Expr(:(=), Expr(:call, :(Base.eachindex), given.args...), :(size(X, 1):-1:1)))
        own = [m for m in Base.invokelatest(methods, eachindex) if m.module === Kinds]
        try
            @test length(own) == 1
            @test Base.invokelatest(Base.invokelatest(prepare, extract(kernel; want = :lp)), at...) ≈ 16.0
            @test_throws r"eachindex" gradient()
        finally
            foreach(Base.delete_method, own)
        end
    end
end

# The same for the column of a plate, whose steps run over all columns at once.
const IN_A_PLATE = (
    :(Base.length(X::SubArray{Float64,1,M}) = 7) => "sum(c) / length(c)",
    :(Base.length(X::SubArray{Float64,1,M}) = 7) => "length(c) * c[1]",
    :(Base.size(X::SubArray{Float64,1,M}) = (7,)) => "c[1] * length(c)",
    :(Base.getindex(X::SubArray{Float64,1,M}, k::Int) = 7.0) => "c[1] * y[1]",
    :(Base.view(X::M, ::Colon, k::Int) = 7.0 .* X[:, k]) => "c[1] * y[1]")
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

# What a function of the author's or a whole call of Julia's is given, and what a name keeps. Each line is right or refused, never the answer for
# another type. `right` are those that have to be taken.
Core.eval(Kinds, quote
    iswrapped(X) = X isa Symmetric
    turn(q) = q[1] > 0 ? 2.0 * Symmetric(q * q') : Matrix(Symmetric(q * q'))
    count_kind(X) = size(X, 1) * (X isa Symmetric ? 2 : 1)
    by_keyword(X; k = 1) = X isa Symmetric ? k : 0
    named(X) = nameof(typeof(X)) === :Symmetric
    through(X) = iswrapped(X) ? 5.0 : 2.0
    twice(A) = 2.0 * Symmetric(A)
    const A32 = AbstractMatrix{Float32}
    half(x::T) where {T<:AbstractVector} = x ./ 2
    by_parameter(x::T) where {T<:AbstractMatrix} = T === M ? 1.0 : 2.0
    function counted(X)     # A `while` cannot be read.
        n = 0
        while n < 3; n += 1; end
        X isa Symmetric ? n : 0
    end
end)
const ASKS = "(%s ? 5.0 : 2.0) * q[1]"
asking(x) = replace(ASKS, "%s" => x)
const GIVEN_A_KIND = (
    right = (map(asking, ("iswrapped(2.0 * S)", "iswrapped(S)", "iswrapped(2.0 .* S)", "named(2.0 * S)", "(2.0 * S |> iswrapped)", "twice(A .* q') isa Symmetric",
            "eltype(eachcol(2.0 * S)) === typeof(eachcol(2.0 * S)[1])", "issymmetric(2.0 * Symmetric(q * q' + A .* NaN))", "isdiag(D + D)", "istril(L + L)",
            "cumsum(L + L; dims = 1) isa LowerTriangular", "cumsum(L; dims = 1) isa LowerTriangular", "sum(2.0 * S; dims = 1) isa Matrix"))...,
        "count_kind(2.0 * S) * q[1]", "by_keyword(2.0 * S; k = 2) * q[1]", "through(2.0 * S) * q[1]", "x = view(q, 1:2); for k in 1:2; x = half(x); end; sum(x)",
        asking("size(2.0 * S) == (3, 3)"), asking("isempty(2.0 * S)")),
    refused = (asking("turn(q) isa Symmetric"), asking("map(iswrapped, (2.0 * S, S))[1]"), "kind(turn(q)) * q[1]", "counted(2.0 * S) * q[1]", "by_parameter(2.0 * S) * q[1]",
        "s = 0.0; for i in eachindex(2.0 * S); s += (i isa Int ? 1.0 : 2.0) * q[1]; end; s"))
# What a name holds after a write into all of it, and after a declared type.
const KEPT = (
    right = ("X = copy(A); X .= 2.0 * S; " * asking("X isa Matrix"), "X = copy(A); X .= D + D; " * asking("isnan((X * [Inf, 1.0, 2.0])[2])"), "X = copy(A); X .= 2.0 * S; sum(cumsum(X; dims = 1))",
        "P = zeros(3, 3); for k in 1:2; P .= P .+ 2.0 * S; end; " * asking("P isa Matrix"), "P = zeros(3, 3); for k in 1:2; P .= 2.0 * S; end; " * asking("P isa Matrix"),
        "local x::M = 2.0 * S; " * asking("x isa Matrix"), "local x::AbstractMatrix = 2.0 * S; " * asking("x isa Symmetric"),
        "local x::M = 2.0 * S; x[1, 2] = q[1]; sum(x)",
        # A check before it, of the author's or of two sizes, and a type that says less than Julia's keep what it is.
        "X = begin; q[1] > 0 || throw(DomainError(q[1])); 2.0 * S; end; " * asking("X isa Symmetric"), "(X, t) = begin; q[1] > 0 || throw(DomainError(q[1])); (2.0 * D, q[1]); end; (X isa Diagonal ? 5.0 : 2.0) * t",
        "X = begin; z = q + y; t = 1.0; for k in 1:1; t += z[k]; end; t * S; end; " * asking("X isa Symmetric"), "local X::A32 = 2.0 * S; " * asking("X isa Symmetric && eltype(X) === Float32"),
        "local X::A32 = 2.0 * D; " * asking("isnan((X * Float32[1, Inf, 1])[1])")),
    refused = ("X = 2.0 * S; X[1, 2] = q[1]; sum(X)", "X = copy(2.0 * S); X[1, 2] = q[1]; sum(X)", "X = L + L; X[1, 2] = q[1]; sum(X)", "X = 2.0 * D; X .= A .* q[1]; sum(X)",
        "X = 2.0 * S; X .*= 2.0; sum(X)", "X = q[1] > 0 ? 2.0 * S : Matrix(S); sum(cumsum(X; dims = 1))", "X = q[1] > 0 ? A .* q[1] : 2.0 * D; sum(cumsum(X; dims = 2))",
        "X = 2.0 * S; for k in 1:0; X = X * A; end; sum(cumsum(X; dims = 1))", "X = q[1] > 0 ? 2.0 * S : A .* q[2]; local Y::M = X; Y[1, 2] = 10.0 * q[1]; sum(X)", "X = 2.0 * S; q[1] > 0 ? sum(X::M) : sum(X)", "X = 2.0 * S; q[1] > 0 ? sum(X) : sum(X::M)",
        "X = 2.0 * S; z = X \\ y; sum(z)", "X = Matrix(S); X .= 2.0 * S; " * asking("X isa Matrix"), "local x::Symmetric{Float64,M} = 2.0 * S; " * asking("x isa Symmetric")))
both_agree(x, y) = x ≈ y || isnan(x) && isnan(y)
"Whether the gradient of the kernel of these statements has the value and the slope that Julia has for them."
function statements_agree(lines)
    kernel = Core.eval(Kinds, Meta.parse("@kernel statements_$(hash(lines))(q::V, y::V, A::M) = begin; $(join(lines, "; ")); end"))
    plain = Core.eval(Kinds, Meta.parse("(q, y, A) -> begin; $(replace(join(lines, "; "), r"(^|; )(\w+)::" => s"\1local \2::")); lp; end"))
    at = KIND_ARGUMENTS
    value, slope = Base.invokelatest(Base.invokelatest(prepare, Base.invokelatest(gradient_kernel, kernel; active = :q)), at...)
    expected = Base.invokelatest(plain, at...)
    both_agree(value, expected) && (!isfinite(expected) || close_to(slope, difference((a...) -> Base.invokelatest(plain, a...), at, 1); tolerance = 1e-6))
end
const OF_STATEMENTS = (
    ("p::Tuple{A32,Float64} = (2.0 * Symmetric(q * q'), q[1])", "lp::Float64 = (p[1] isa Symmetric ? 5.0 : 2.0) * p[2]"),
    ("X = begin; q[1] > 0 || throw(DomainError(q[1])); 2.0 * Symmetric(q * q'); end", "lp::Float64 = (X isa Symmetric ? 5.0 : 2.0) * q[1]"),
    ("X = begin; z = q + y; t = 1.0; for k in 1:1; t += z[k]; end; t * Symmetric(z * z'); end", "lp::Float64 = (X isa Symmetric ? 5.0 : 2.0) * q[1]"),
    ("X = 2.0 * Symmetric(q * q')", "lp::Float64 = (X isa Symmetric ? 5.0 : 2.0) * q[1]"),
    ("X::M = 2.0 * Symmetric(q * q')", "lp::Float64 = (X isa Matrix ? 5.0 : 2.0) * q[1]"),
    ("X::Symmetric{Float64,M} = 2.0 * Symmetric(q * q')", "lp::Float64 = (X isa Symmetric ? 5.0 : 2.0) * q[1]"),
    ("X::AbstractMatrix{Float64} = 2.0 * Symmetric(q * q')", "lp::Float64 = (X isa Symmetric ? 5.0 : 2.0) * q[1]"),
    ("S = Symmetric(q * q' + A * A')", "X = S + S", "C = cholesky(X)", "lp::Float64 = logdet(C) + sum(abs2, C.L \\ y)"),
    ("S = Symmetric(q * q' + A * A')", "X::M = S + S", "lp::Float64 = sum(X * y)"),
    ("S = Symmetric(q * q' + A * A')", "X::M = 2.0 * S", "Y = X .+ 1.0", "lp::Float64 = sum(abs2, Y)"),
    ("D = Diagonal(q)", "X = 2.0 * D", "lp::Float64 = (isnan((X * [1.0, 2.0, Inf])[1]) ? 5.0 : 2.0) * q[1]"),
    ("D = Diagonal(q)", "X::M = 2.0 * D", "lp::Float64 = (isnan((X * [1.0, 2.0, Inf])[1]) ? 5.0 : 2.0) * q[1]"),
    ("L = LowerTriangular(q * q')", "T = L + L", "z = T \\ y", "lp::Float64 = sum(z)"), ("L = LowerTriangular(q * q')", "T::M = L + L", "lp::Float64 = sum(T) + (T isa Matrix ? q[1] : 0.0)"),
    ("S = Symmetric(q * q')", "X::M = begin; Y = copy(A); Y .= 2.0 * S; Y; end", "lp::Float64 = (X isa Matrix ? 5.0 : 2.0) * sum(X)"),
    ("S = Symmetric(q * q')", "X = 2.0 * S", "s = sum(X; dims = 1)", "lp::Float64 = sum(s) + tr(X)"),
    ("S = Symmetric(q * q')", "X = 2.0 * S", "lp::Float64 = dot(y, X, y) + X[1, 2] + sum(diag(X))"),
    ("S = Symmetric(q * q')", "X = 2.0 * S", "p = (X, q[1])", "lp::Float64 = (p[1] isa Symmetric ? 5.0 : 2.0) * p[2]"),
    ("S = Symmetric(q * q')", "p::Tuple{M,Float64} = (2.0 * S, q[1])", "lp::Float64 = (p[1] isa Matrix ? 5.0 : 2.0) * p[2]"),
    ("C = cholesky(Symmetric(q * q' + A * A'))", "T = 2.0 * C.L", "lp::Float64 = (isnan((T * [1.0, 3.0, Inf])[1]) ? 5.0 : 2.0) * q[1]"))
@testset "matrix types: what a call is given and a name keeps" begin
    for line in (GIVEN_A_KIND.right..., KEPT.right...)
        @test agrees_in_kinds(line)
    end
    for line in (GIVEN_A_KIND.refused..., KEPT.refused...)
        @test_throws GradientError gradient_in_kinds(line)
    end
    for lines in OF_STATEMENTS
        @test statements_agree(lines)
    end
end
# Julia's own `sum` for the matrix calls the `mapreduce` of the author's, by the type that it has there.
@testset "matrix types: an own method inside of Julia's sum" begin
    lines = ("sum(abs2, 2.0 * S)", "sum(sum(abs2, 2.0 * S; dims = 1))")
    @test all(agrees_in_kinds, lines)
    Core.eval(Kinds, :(Base.mapreduce(::typeof(abs2), ::typeof(Base.add_sum), X::Symmetric{Float64,M}; dims = :) = dims === (:) ? 7.0 * X[1, 1] : reshape([7.0 * X[1, 1]], 1, 1)))
    own = [m for f in (mapreduce, Core.kwcall) for m in Base.invokelatest(methods, f) if m.module === Kinds]
    try
        @test !isempty(own)
        foreach(line -> (@test_throws r"method of yours" gradient_in_kinds(line)), lines)
    finally
        foreach(Base.delete_method, own)
    end
end
@testset "matrix types: a check before a matrix still throws" begin
    for line in ("sum(X)", asking("X isa Symmetric"), asking("iswrapped(X)"))
        f = Base.invokelatest(prepare, gradient_in_kinds("X = begin; q[1] > 5 || throw(DomainError(q[1])); 2.0 * S; end; $line"))
        @test_throws DomainError Base.invokelatest(f, KIND_ARGUMENTS...)
    end
    # Also where the question stands in an arm or in a loop, and the check before it, and for a tuple that holds the matrix.
    asked = "(X isa Symmetric ? 5.0 : 2.0) * q[1]"
    for line in ("q[1] > 0 ? $asked : q[2]", "q[1] > 0 ? (q[2] > 0 ? $asked : 1.0) : q[2]", "s = 0.0; for k in 1:2; s += $asked; end; s", "s = 0.0; Y = X; for k in 1:2; s += (Y isa Symmetric ? 5.0 : 2.0) * q[1]; Y = 2.0 * Y; end; s",
            "(X, q[1]) isa Tuple ? 5.0 * q[1] : q[1]", "q[1] > 0 ? ((X, q[1]) isa Tuple ? 5.0 * q[1] : q[1]) : q[2]")
        f = Base.invokelatest(prepare, gradient_in_kinds("X = begin; q[1] > 5 || throw(DomainError(q[1])); 2.0 * S; end; $line"))
        @test_throws DomainError Base.invokelatest(f, KIND_ARGUMENTS...)
        @test agrees_in_kinds("X = 2.0 * S; $line")
    end
    # And for what a plate of data or the cells of a plate have made beside the matrix.
    kept = "X = 2.0 * S; w = plate(y) do yi; z = yi > 0 ? yi : throw(DomainError(yi)); 2.0 * z; end; asked = q[1] * 5.0"
    for (k, body) in enumerate(("$kept; lp::Float64 = q[1] > 0 ? ((X, w) isa Tuple ? asked : 2.0) : q[2]",
            "$kept; lp::Float64 = begin; s = 0.0; for k in 1:2; s += (X, w) isa Tuple ? asked : 2.0; end; s / 2; end",
            "lp::Float64 = sum(plate(y) do yi; v = vec(2.0 * S); n = y[1] > 0 && y[2] > 0 ? q[2] : throw(DomainError(y[1])); (yi > 0.9 ? ((v, n) isa Tuple ? 5.0 : 2.0) : 0.0) * q[1]; end)"))
        kernel = Core.eval(Kinds, Meta.parse("@kernel beside_$k(q::V, y::V) = begin; S = Symmetric(q * q'); $body; end"))
        f = Base.invokelatest(prepare, Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp))
        @test_throws DomainError Base.invokelatest(f, [1.0, 2.0], [1.0, -0.8])
        value, slope = Base.invokelatest(f, [1.0, 2.0], [1.0, 0.8])
        @test value ≈ 5.0
        @test slope ≈ [5.0, 0.0]
    end
end
# What the cells of a plate share comes out of a branch, for the case that there is no cell.
@testset "matrix types: work that the cells of a plate share" begin
    Core.eval(Kinds, :(plain(v::Vector{Float64}) = 5.0; plain(v) = 2.0))
    of_a_plate(line) = Core.eval(Kinds, Meta.parse("@kernel shared_$(hash(line))(q::V, y::V) = begin; S = Symmetric(q * q'); lp::Float64 = sum(plate(y) do yi; v = vec(2.0 * S); $line; end); end"))
    gradient(line) = Base.invokelatest(gradient_kernel, of_a_plate(line); active = :q, want = :lp)
    q, y = [1.0, 2.0], [1.0, 0.5]
    for line in ("(v isa Vector ? 5.0 : 2.0) * yi * q[1]", "(v isa Base.ReshapedArray ? 5.0 : 2.0) * yi * sum(v)")
        value(q) = Base.invokelatest(Base.invokelatest(prepare, of_a_plate(line); want = :lp), q, y)
        found = Base.invokelatest(Base.invokelatest(prepare, gradient(line)), q, y)
        @test found[1] ≈ value(q)
        @test found[2] ≈ [(value(q + h) - value(q - h)) / 2e-5 for h in ([1e-5, 0.0], [0.0, 1e-5])] rtol = 1e-6
    end
    @test_throws r"`plain` is given a" gradient("plain(v) * yi * q[1]")
end
# Of `X = 2.0 * S` for an `S` of 32 bits, so that no value of the kernel has the type of the author's method but by Julia's types.
module OfTheResult
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
const K = Symmetric{Float64,M}
const X = 2.0 * Symmetric([1.0 2.0; 2.0 4.0])
const ALL, COLUMN, COLUMNS = typeof(vec(X)), typeof(view(X, :, 1)), typeof(eachcol(X))
end
of_the_result(line) = Base.invokelatest(gradient_kernel, Core.eval(OfTheResult, Meta.parse("@kernel of_$(hash(line))(q::Vector{Float32}, y::V, A::M) = begin; lp::Float64 = begin; X = 2.0 * Symmetric(q * q'); $line; end; end")); active = :q)
@testset "matrix types: an own method that Julia comes to by the type of a result, $(first(method.args))" for (method, lines) in (
        :(Base.getindex(X::K, i::Int, j::Int) = 7 * parent(X)[min(i, j), max(i, j)]) => ("sum(X .* 2.0)", "sum(log.(X .+ 9.0))", "Z = copy(A); Z .= X; sum(Z)", "sum(LowerTriangular(X))", "sum(X[:, 1])", "sum(X[1:1, 1:2])"),
        :(Base.axes(X::K) = (Base.OneTo(1), Base.OneTo(2))) => ("sum(q[1] .* X)", "Z = copy(A); Z .= X; sum(Z)"),
        :(Base.Broadcast.broadcastable(X::K) = 7 .* parent(X)) => ("sum(X .* 2.0)", "sum(max.(X, 0.5))"),
        :(Base.iterate(X::K, k = 1) = k > 4 ? nothing : (7 * parent(X)[k], k + 1)) => ("Z = copy(A); Z .= X; sum(Z)",),
        :(Base.adjoint(X::K) = Symmetric(7.0 .* parent(X))) => ("y' * X * y",),
        :(Base.sum(x::ALL; init = 0.0) = init + 7 * x[1]) => ("sum(vec(X); init = 0.0)",),
        :(Base.getindex(x::COLUMN, i::Int) = 7.0 * i) => ("sum(eachcol(X)[1] .* y)", "sum(reduce(hcat, eachcol(X)))"),
        :(Base.reduce(::typeof(hcat), x::COLUMNS) = 7 .* parent(parent(x))) => ("sum(reduce(hcat, eachcol(X)))",))
    @test all(line -> of_the_result(line) isa KernelSpec, lines)
    f = Core.eval(OfTheResult, first(first(method.args).args))
    Core.eval(OfTheResult, method)
    own = [m for g in (f, Core.kwcall) for m in Base.invokelatest(methods, g) if m.module === OfTheResult]
    try
        @test !isempty(own)
        foreach(line -> (@test_throws GradientError of_the_result(line)), lines)
    finally
        foreach(Base.delete_method, own)
    end
end
