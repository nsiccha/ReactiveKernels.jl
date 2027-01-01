# The gradient holds some matrices under another type than Julia does, such as `cholesky(S).L` as the transpose of the other triangle. A function of the author's
# can go by the type: with a method for each, with `isa` or `typeof`, by a `where`, or further inside. Such a line gave value and slope of the other method.
# It is refused now. A function that does the same for both types is taken.
module HeldTypes
using Test, LinearAlgebra
using ReactiveKernels, ReactiveKernelsDerivatives
using ReactiveKernelsDerivatives: GradientError
include("verdicts.jl")

const OWN = quote
    const T = LowerTriangular{Float64,Matrix{Float64}}; const M = Matrix{Float64}
    kind(L::T) = 1; kind(L::AbstractMatrix) = 2; outer(A) = kind(A) * sum(A)
    by_parameter(L::LowerTriangular{E,M}) where {E,M} = M === Matrix{Float64} ? sum(L) : 2.0 * sum(L)
    by_isa(L) = L isa T ? sum(L) : 2.0 * sum(L); by_typeof(L) = typeof(L) === T ? sum(L) : 2.0 * sum(L); by_a_wide_isa(L) = L isa AbstractMatrix ? sum(L) : 2.0 * sum(L)
    of_a_tuple(t::Tuple{T,Float64}) = sum(t[1]); of_a_tuple(t::Tuple) = 2.0 * sum(t[1]); any_tuple(t) = sum(t[1]) * t[2]
    in_a_closure(A) = sum(i -> kind(A), 1:2); size_in_a_closure(A) = sum(i -> size(A, 1), 1:2)
    many(Ls::T...) = 10; many(Ls::AbstractMatrix...) = 20; spread(A) = many([A, A]...); hides(A) = (r = Ref{Any}(A); kind(r[]))
    both(A, B) = kind(B) * sum(A); has_data(A) = hasproperty(A, :data) ? 1 : 2; rows(A, w = nothing) = w === nothing ? size(A, 1) : w
    one_method(x) = sum(x .* 2.0) + x[2, 1]; square(x) = x * x; by_generator(A) = sum(size(A, 1) * i for i in 1:3)
    checked(A) = size(A, 1) == size(A, 2) ? sum(A) : throw(DimensionMismatch("not $(size(A))")); with_keyword(x; by = 1.0) = by * sum(x); peek(A) = A.data[1, 2] > 0.1
    of_named(t::NamedTuple{(:l,),Tuple{T}}) = sum(t.l); of_named(t::NamedTuple) = 2.0 * sum(t.l); by_named(t) = t isa NamedTuple{(:l,),Tuple{T}} ? sum(t.l) : 2.0 * sum(t.l)
    of_pair(p::Pair{Symbol,T}) = sum(p.second); of_pair(p::Pair) = 2.0 * sum(p.second); any_named(t) = sum(t.l); any_pair(p) = sum(p.second)
    sum_kw(; l) = sum(l); sum_or(; l = 1.0) = sum(l); two_kw(; l, r) = sum(l) * r; kind_kw(; l) = kind(l) * sum(l)
    of_matrix(A::Matrix{Float64}) = sum(A); of_matrix(A::AbstractMatrix) = 2.0 * sum(A); squares(A) = sum(abs2, A)
    of_vector(v::Vector{Float64}) = sum(v); of_vector(v::AbstractVector) = 2.0 * sum(v)
    by_constructor(A) = sum(typeof(A)([1.0 2.0; 3.0 4.0])); by_nfields(A) = nfields(A); by_isdefined(A) = isdefined(A, :uplo) ? 1.0 : 2.0
    kind_by_turns(L, y) = (n = 0; while n < kind(L); n += 1; end; n * y); rows_by_turns(L, y) = (n = 0; while n < size(L, 1); n += 1; end; n * y)
    declared_inside(x) = (w::M = x; w[1, 1] = 5.0; sum(w)); handed_back(x) = (w::M = x; w)
    count_by_index(x) = (s = 0.0; for i in eachindex(x); s += x[i]; end; s); count_both(v, w) = (s = 0.0; for i in eachindex(v, w); s += v[i] * w[i]; end; s)
    state(D) = ((x, s) = iterate(D); s == 2 ? 2.0 : 1.0); state_of_base(D) = Base.iterate(D)[2] == 2 ? 2.0 : 1.0; state_field(D) = getfield(iterate(D), 2); state_type(D) = iterate(D)[2] isa Int ? 2.0 : 1.0
    rest_at(D) = 1.0 * length(Base.rest(D, 2)); the_rest(D) = ((x, r...) = D; x + 2.0 * sum(r)); entries(D) = (s = 0.0; for x in D; s += x; end; s); numbered(D) = (s = 0.0; for (i, x) in enumerate(D); s += i * x; end; s)
    by_keys(D) = (s = 0.0; for i in keys(D); s += i[1] * D[i]; end; s); by_pairs(D) = (s = 0.0; for (i, x) in pairs(D); s += i[1] * x; end; s)
    one_of(n, D, E, F) = kind(n > 1 ? D : n > 0 ? E : F); alike(A) = 2.0; one_alike(n, D, E, F) = alike(n > 1 ? D : n > 0 ? E : F)
    with_if(D) = sum(x for x in D if x > 0.4); list_with_if(D) = sum([2.0 * x for x in D if x > 0.4]); zip_with_if(D, E) = sum(x * y for (x, y) in zip(D, E) if x > 0.4); filtered(D) = (s = 0.0; for x in Iterators.filter(x -> x > 0.4, D); s += x; end; s)
    place(v::Vector{Float64}) = 1.0; place(v) = 2.0; either_vector(n, y, D) = place(n > 1 ? y[1:2] : view(y, 1:2)) * D[1, 1]; turned(A::Matrix{Float64}) = 1.0; turned(A) = 2.0; or_turned(n, A, D) = turned(n > 1 ? A : A') * D[1, 1]
    by_hand(D) = (t = 0.0; n = iterate(D); while n !== nothing; (x, s) = n; t += x; n = iterate(D, s); end; t); over_either(n, y, D) = (w = n > 1 ? y[1:2] : view(y, 1:2); s = 0.0; for x in w; s += x; end; s + D[1, 1])
    sum_of(D) = sum(x -> x * x, D); sum_do(D) = sum(D) do x; x > 0.4 ? x : 0.5 * x end; sum_along(D) = sum(sum(x -> x * x, D; dims = 1)); sum_from(D) = sum(half, D; init = 1.0); scaled_sum(D) = (a = D[1, 1]; sum(x -> a * x, D))
    folded(D) = mapreduce(x -> x * x, +, D); reduced(D) = reduce((a, b) -> a + b, D); largest(D) = maximum(x -> 2.0 * x, D); smallest(D) = minimum(x -> x - 1.0, D); by_a_vector(D) = (w = [2.0, 3.0]; sum(x -> w[1] * x, D))
    asks_outside(D) = sum(x -> D isa M ? x : 2.0 * x, D); asks_to_add(D) = mapreduce(x -> x, (a, b) -> a + b * kind(D), D); asks_style(D) = sum(x -> IndexStyle(D) isa IndexLinear ? x : 2.0 * x, D); asks_a_column(D) = sum(c -> parent(c) isa M ? 1.0 : 2.0, eachcol(D))
    asks_a_box(D) = (E = D; D[1, 1] > 1.0e9 && (E = E .+ 1.0); sum(x -> E isa M ? x : 2.0 * x, D)); asks_a_ref(D) = (r = Ref{Any}(D); sum(x -> r[] isa M ? x : 2.0 * x, D)); asks_a_list(D) = (l = Any[D]; sum(x -> l[1] isa M ? x : 2.0 * x, D)); asks_each(D) = mapreduce(kind, +, [D, D])
    turned_kind(A::Matrix{Float64}) = 1; turned_kind(A::Adjoint) = 2; turned_kind(A::Transpose) = 3; turned_of(n, D, E, F) = turned_kind(n > 1 ? D : n > 0 ? E : F)
    mapped(D) = sum(map(x -> x * x, D)); kept(D) = sum(filter(x -> x > 0.4, D)); found(D) = length(findall(x -> x > 0.4, D)); dotted(D) = sum(square.(D))
    picked(n, D) = (g = n > 1 ? square : half; sum(g, D)); picked_op(n, D) = mapreduce(square, n > 1 ? (+) : max, D); picked_vector(n, D, y) = sum(square, n > 1 ? D : y); picked_matrix(n, D, K) = sum(square, n > 1 ? D : K)
    picked_closure(n, D) = (a = D[1, 1]; g = n > 1 ? (x -> a * x) : (x -> x + a); sum(g, D)); struct Scaled <: Function; f::Function; end; (s::Scaled)(x) = 2.0 * s.f(x); by_scaled(D) = sum(Scaled(sin), D)
    struct OneOfTwo <: Function; f::Union{typeof(sin),typeof(cos)}; end; (s::OneOfTwo)(x) = 2.0 * s.f(x); by_one_of_two(D) = sum(OneOfTwo(sin), D)
    struct Weighted <: Function; a::Float64; w::Vector{Float64}; end; (s::Weighted)(x) = s.a * s.w[1] * x; by_weighted(D) = sum(Weighted(2.0, [3.0]), D)
    squares_of(D) = sum(square, D); halves_of(D) = sum(half, D); largest_half(D) = maximum(half, D); squares_along(D) = sum(sum(square, D; dims = 1))
    struct Either; A::Union{M,T}; end; in_a_field(D) = kind(Either(D).A)
    half(x) = 0.5 * x; leaky(x) = (y = x > 0.5 ? x : 0.1 * x; half(y))
    @generated same_code(A) = :(size(A, 1) * 1.0); @generated generated(A) = A <: T ? :(1.0) : :(2.0); caught(A) = (r = 0.0; try; r = 1.0 * kind(A); error("x"); catch; end; r)
end
const THERE = "y = [1.1, 0.4, 0.6]; z = [0.3, 0.9, 0.7]; K = y * z' + 1.0 * I; P = y * y' + 2.0 * I; S = q * q' + P; A = K .* q[1]; C = cholesky(S)"
"A module with the author's functions, and `own` with one method for exactly the type that Julia has for the value of `line`, and one for every other."
function a_module_for(line)
    m = a_module(); Core.eval(m, OWN)
    T = typeof(late(Core.eval(m, Meta.parse("q -> ($THERE; $line)")), copy(AT)))
    Core.eval(m, quote own(x::$T) = sum(x); own(x) = 2.0 * sum(x); one(x) = sum(x) end)
    m
end
said(m, line) = (kernel = first(a_kernel(m, "($THERE; $line)")); try gradient_of(kernel); "" catch e; e isa GradientError ? e.message : rethrow() end)

# The gradient has these under another type than Julia.
const HELD_IN_ANOTHER_WAY = ["C.L", "cholesky(Symmetric(S)).L", "C.L'", "LowerTriangular(A) .* 2.0", "UpperTriangular(A) .* 2.0", "LowerTriangular(K) .* 2.0", "LowerTriangular(A) + q[1] * I",
    "LowerTriangular(A) - Diagonal(q)", "-LowerTriangular(A)", "abs.(LowerTriangular(A))", "Hermitian(A, :L)", "q[1] * Symmetric(A)", "Symmetric(A) / 2.0", "Symmetric(K) + q[1] * I",
    "Symmetric(A) + Diagonal(q)", "Diagonal(q) .* 2.0", "Diagonal(y) .* 2.0", "Diagonal(q) + q[1] * I", "sqrt.(Diagonal(q))", "(C.L, 1.0)[1]", "(; l = C.L, r = 2.0).l",
    "(q[1] > 0 ? C.L : cholesky(2.0 * S).L)",
    # Julia does not know beforehand whether this is a triangle or a matrix. A function that tells the two apart is refused, also where it was right.
    "LowerTriangular(A) .+ 1.0"]
# And these under the same.
const HELD_AS_IN_JULIA = ["C.U", "transpose(C.U)", "cholesky(Symmetric(S, :L)).L", "LowerTriangular(A)", "LowerTriangular(A) * q[1]", "Symmetric(A)", "Symmetric(A) .* 2.0", "Diagonal(q)", "Diagonal(q) * 2.0",
    "Diagonal(q) + A", "S[:, 2]", "view(S, :, 2)", "q'", "(1:3) .* q[1]", "[q; y]", "S * q", "(v = q; for t in 1:2; v = v .* 2.0; end; v)", "(v = view(q, 1:3); for t in 1:2; v = v .* 2.0; end; v)"]
@testset "a function with a method for the type that Julia has, and one for others" begin
    for line in HELD_IN_ANOTHER_WAY
        m = a_module_for(line)
        @test (line, contains(said(m, "own($line)"), r"^`own` can go by the type of what it gets, and Julia has a .* where the gradient has a .* Where a plain matrix is meant, write `collect\(…\)` around it$")) == (line, true)
        @test (line, verdict(a_kernel(m, "($THERE; own(collect($line)))")...)) == (line, :right)
        @test (line, verdict(a_kernel(m, "($THERE; one($line))")...)) == (line, :right)
    end
    for line in HELD_AS_IN_JULIA
        m = a_module_for(line)
        @test (line, verdict(a_kernel(m, "($THERE; own($line))")...)) == (line, :right)
    end
end

const REFUSED = ["outer(begin y[1] > 0 || error(\"no\"); C.L end)", "outer(begin y[1] > 0 || error(\"no\"); LowerTriangular(A) .* 2.0 end)", "(R = begin y[1] > 0 || error(\"no\"); Symmetric(A) + q[1] * I end; of_matrix(R))",
    "kind(C.L) * q[1]", "outer(C.L)", "by_parameter(C.L)", "by_isa(C.L)", "by_typeof(C.L)", "of_a_tuple((C.L, 1.0))", "in_a_closure(C.L) * q[1]", "kind(LowerTriangular(K) .* 2.0) * q[1]",
    "spread(LowerTriangular(K) .* 2.0) * q[1]", "hides(LowerTriangular(K) .* 2.0) * q[1]", "both(C.L, LowerTriangular(K) .* 2.0)", "has_data(LowerTriangular(A) .* 2.0) * q[1]", "sum(outer, (C.L, C.L))",
    "(C.L isa T ? 1.0 : 2.0) * q[1]", "(typeof(C.L) === T ? 1.0 : 2.0) * q[1]", "sum(parent(q[1] * Symmetric(K)))", "sum(parent(Symmetric(K) + q[1] * I))", "sum(parent(LowerTriangular(K) .* 2.0)) * q[1]",
    "minimum(parent(Diagonal(q) .* 2.0))", "by_constructor(LowerTriangular(K) .* 2.0) * q[1]", "by_nfields(Symmetric(K) + q[1] * I) * q[1]", "by_isdefined(Symmetric(K) + q[1] * I) * q[1]", "(isdefined(Symmetric(K) + q[1] * I, :uplo) ? 1.0 : 2.0) * q[1]",
    "generated(LowerTriangular(K) .* 2.0) * q[1]", "caught(LowerTriangular(K) .* 2.0) * q[1]",
    # The type of a named tuple or of a pair names those of its parts, and keywords come in one.
    "of_a_tuple((LowerTriangular(K) .* 2.0, 1.0)) * q[1]", "of_named((l = C.L,))", "of_named((l = LowerTriangular(K) .* 2.0,)) * q[1]", "of_named((l = LowerTriangular(A) .* 2.0,))",
    "by_named((l = LowerTriangular(K) .* 2.0,)) * q[1]", "of_pair(:l => C.L)", "of_pair(:l => LowerTriangular(A) .* 2.0)", "kind_kw(; l = LowerTriangular(A) .* 2.0)", "kind_kw(; l = C.L)",
    # A name that is declared as something wider gets what is there, and one of another matrix does not change it.
    "(S::AbstractMatrix = LowerTriangular(A) .* 2.0; of_matrix(S))", "(S = LowerTriangular(A) .* 2.0; R::M = S; of_matrix(S) + sum(R))",
    # Julia hands back the array itself where that is a plain matrix already, and converts where it is a triangle. Which one it is shows only in the run.
    "(S::M = LowerTriangular(A) .* 2.0; of_matrix(S))", "(S::M = LowerTriangular(A) .+ 1.0; of_matrix(S))", "(S::M = q[1] > 0 ? LowerTriangular(A) .* 2.0 : A; of_matrix(S))"]
# These are refused too, by what is known of them already: whether `parent` only reads what it gets, what a call may hand out, and that a function writes into
# what it is given.
const REFUSED_BEFORE = ["(x = LowerTriangular(A) .* 2.0; declared_inside(x) + sum(x))", "sum(first(map(parent, (Symmetric(K) + q[1] * I,))))", "sum(parent(LowerTriangular(LowerTriangular(K) * q[1])))", "spread(C.L) * q[1]", "hides(C.L) * q[1]"]
const STAYS_RIGHT = [
    # A value behind a check is the value itself.
    "(D = begin y[1] > 0 || throw(DomainError(y[1])); cholesky(S) end; logdet(D.L))", "sum(begin y[1] > 0 || error(\"no\"); C.L end)", "of_matrix(begin y[1] > 0 || error(\"no\"); A end)",
    "(R::M = begin y[1] > 0 || error(\"no\"); Symmetric(A) + q[1] * I end; of_matrix(R))", "(R = begin y[1] > 0 || error(\"no\"); (a = A, b = C.L) end; of_matrix(R.a) + sum(R.b))",
    "(s = 0.0; for j in 1:3; R = begin y[j] > 0 || error(\"no\"); A .* z[j] end; s += of_matrix(R); end; s)",
    "(R = begin y[1] > 0 || error(\"no\"); A .* 2.0 end; of_matrix(R) + sum(R))",
    "(S::M = q[1] > 0 ? C.L : cholesky(2.0 * S).L; sum(S))", "(S::M = C.L; R = S; of_matrix(R .* 2.0))",
    # One array under two names shows a write in both. A converted one is another array.
    "(w::M = LowerTriangular(A) .+ q[1]; w[1, 1] = 5.0; sum(w))", "(w::M = LowerTriangular(A) .* 2.0; for i in 1:3; w[i, i] = q[i]; end; sum(w))", "(x = A .* 2.0; w::M = x; x[1, 1] = 5.0; sum(w))",
    "(x = A .* 2.0; w::M = x; w[1, 1] = 5.0; sum(x))", "(x = Symmetric(A) + q[1] * I; w::M = x; w[1, 1] = 5.0; sum(w))", "(x = LowerTriangular(A) .* 2.0; w::M = x; sum(w) + sum(x))",
    "(x = LowerTriangular(A) .* 2.0; w::M = copy(x); x[1, 1] = 5.0; sum(w))", "(x = LowerTriangular(A) .+ q[1]; w::M = copy(x); w[1, 1] = 5.0; sum(x))",
    "one_method(C.L)", "one_method(LowerTriangular(A) .* 2.0)", "by_a_wide_isa(C.L)", "any_tuple((C.L, 1.0))", "size_in_a_closure(C.L) * q[1]", "with_keyword(C.L; by = 2.0)", "rows(C.L) * q[1]",
    "checked(C.L)", "sum(square, C.L)", "by_generator(C.L) * q[1]", "same_code(C.L) * q[1]", "size(C.L, 1) * q[1]", "(eltype(C.L) === Float64 ? 1.0 : 2.0) * q[1]", "tr(C.L)", "logdet(C.L)", "maximum(C.L)", "sum(abs2, C.L)", "kind(LowerTriangular(A)) * q[1]",
    "(v = q; w = 0.0; for t in 1:2; w += of_vector(v); v = v .* 2.0; end; w)",
    # What a sum over an axis and a write into a whole vector give is known too, also in a loop.
    "of_vector(vec(sum(A; dims = 1)))", "of_vector(vec(sum(exp, A; dims = 1)))", "(v = q; for t in 1:2; v = vec(sum(v .+ K; dims = 1)) .- q; end; of_vector(v))",
    "(v = q .* 1.0; w = zeros(3); for t in 1:2; for j in 1:3; w[j] = of_vector(v .+ K[:, j]); end; v .= w; end; of_vector(v))",
    # A function under dots gets numbers. What it gives makes a vector, also where it has a branch.
    "any_named((l = LowerTriangular(A) .* 2.0,))", "any_pair(:l => LowerTriangular(A) .* 2.0)",
    "sum_kw(; l = q)", "sum_kw(; l = A)", "sum_kw(; l = LowerTriangular(A))", "sum_kw(; l = LowerTriangular(A) .* 2.0)", "sum_kw(; l = C.L)", "sum_kw(; l = LowerTriangular(K) .* 2.0) * q[1]", "sum_or(; l = C.L)", "sum_or(; l = LowerTriangular(A) .* 2.0)", "two_kw(; l = A, r = q[2])",
    # The unit matrix has a rule of its own. A name that is declared as a plain matrix holds one, also where Julia has to convert for that.
    "of_matrix(Matrix{Float64}(I, 3, 3)) * q[1]", "of_matrix(exp.(A) + q[2] .* Matrix{Float64}(I, 3, 3))", "(S::M = exp.(A) + q[2] .* Matrix{Float64}(I, 3, 3); of_matrix(S))",
    "of_matrix(A .+ Matrix(q[2] * I, 3, 3))", "of_matrix(A + Matrix(1.0I, 3, 3))", "(S::Matrix = C.L; of_matrix(S))", "of_matrix(collect(LowerTriangular(A) .* 2.0))", "(S::M = collect(LowerTriangular(A) .+ 1.0); of_matrix(S))",
    "(S::M = C.L; of_matrix(S))", "(S::M = Symmetric(A) + q[1] * I; of_matrix(S))",
    "(S = LowerTriangular(A) .* 2.0; R::M = S; sum(S) + squares(R))", "(S = C.L; R::M = S; sum(S) + of_matrix(R))",
    "sum(leaky.(q))", "of_vector(leaky.(q))", "of_vector(leaky.(view(q, 1:2)))", "sum(leaky.(LowerTriangular(A) .* 2.0))", "of_vector(vec(leaky.(A)))"]
# Julia makes a copy for the name with the type where the array is a triangle, and none where it is a matrix. For these it knows only one or the other.
@testset "a write into one of two names: $line" for line in ("(x = LowerTriangular(A) .* 2.0; w::M = x; x[1, 1] = 5.0; sum(w))", "(x = LowerTriangular(A) .* 2.0; w::M = x; w[1, 1] = 5.0; sum(x))",
        "(x = LowerTriangular(A) .+ q[1]; w::M = x; x[1, 1] = 5.0; sum(w))", "(x = LowerTriangular(A) .+ q[1]; w::M = x; w[1, 1] = 5.0; sum(x))", "(x = LowerTriangular(A) .* 2.0; w::M = x; for i in 1:3; x[i, i] = 5.0; end; sum(w))",
        "(x = LowerTriangular(A) .* 2.0; w = handed_back(x); x[1, 1] = 5.0; sum(w))", "(x = LowerTriangular(A) .* 2.0; w::M = x; x .= 1.0; sum(w))")
    m = a_module(); Core.eval(m, OWN)
    @test startswith(said(m, line), r"`lp`: .*a write into `") && (contains(said(m, line), "which another value may share") || endswith(said(m, line), "Where two arrays are meant, write `copy(…)` for one of them"))
end
@testset "other ways to go by a type" begin
    m = a_module(); Core.eval(m, OWN)
    for line in REFUSED
        @test (line, contains(said(m, line), "can go by the type of what it gets, and Julia has a ")) == (line, true)
    end
    for line in REFUSED_BEFORE
        @test (line, said(m, line) != "") == (line, true)
    end
    for line in STAYS_RIGHT
        @test (line, verdict(a_kernel(m, "($THERE; $line)")...)) == (line, :right)
    end
    # Under one type, but Julia stores other numbers in the half that does not count.
    @test contains(said(m, "(peek(LowerTriangular(K) * q[1]) ? 1.0 : 2.0) * q[1]"), r"^`peek` can read what a `.*LowerTriangular\{Float64, Matrix\{Float64\}\}` stores in the half that does not count")
    @test verdict(a_kernel(m, "($THERE; (peek(LowerTriangular(A)) ? 1.0 : 2.0) * q[1])")...) === :right
end

# Functions of Julia's that see how a matrix is stored, or that count its entries: a `Matrix` from 1 on, and a triangle by row and column.
const SEES_HOW_IT_IS_STORED = ["(ismutable(X) ? 1.0 : 2.0) * q[1]", "(isimmutable(X) ? 1.0 : 2.0) * q[1]", "(Base.isstored(X, 1, 2) ? 1.0 : 2.0) * q[1]", "(first(eachindex(X)) == 1 ? 1.0 : 2.0) * q[1]",
    "(first(eachindex(X)) isa Int ? 1.0 : 2.0) * q[1]", "length(size(X[eachindex(X)])) * q[1]"]
@testset "a function of Julia's that sees how a matrix is stored: $X" for X in ("LowerTriangular(K) .* 2.0", "Diagonal(y) .* 2.0", "Symmetric(K) + q[1] * I")
    m = a_module(); Core.eval(m, OWN)
    for line in SEES_HOW_IT_IS_STORED
        line = replace(line, "X" => "D")
        @test (line, contains(said(m, "(D = $X; $line)"), "can go by the type of what it gets, and Julia has a ")) == (line, true)
        @test (line, verdict(a_kernel(m, "($THERE; D = collect($X); $line)")...)) == (line, :right)
    end
end
@testset "what counts the entries of a matrix" begin
    m = a_module(); Core.eval(m, OWN)
    # A loop that only reads the entries is refused with the rest. Julia estimates this number for a triangle, and computes it for a matrix.
    for line in ("(D = LowerTriangular(K) .* 2.0; s = 0.0; for i in eachindex(D); s += D[i]; end; s * q[1])", "count_by_index(LowerTriangular(K) .* 2.0) * q[1]",
            "(s = 0.0; D = LowerTriangular(K) .* 2.0; for i in eachindex(D); s += i[1] * D[i]; end; s * q[1])", "cond(LowerTriangular(K) .* 2.0, 1) * q[1]", "svd(LowerTriangular(K) .* 2.0).U[1, 1] * q[1]",
            # Two vectors are counted by how both are stored.
            "(v = view(LowerTriangular(K) .* 2.0, :, 1); (first(eachindex(v, y)) isa Int ? 1.0 : 2.0) * q[1])", "count_both(view(LowerTriangular(K) .* 2.0, :, 1), y) * q[1]")
        @test (line, contains(said(m, line), "can go by the type of what it gets, and Julia has a ")) == (line, true)
    end
    # Every vector counts from 1 on, and `keys` counts each matrix by row and column.
    for line in ("(D = collect(LowerTriangular(K) .* 2.0); s = 0.0; for i in eachindex(D); s += D[i]; end; s * q[1])", "count_by_index(collect(LowerTriangular(K) .* 2.0)) * q[1]", "cond(collect(LowerTriangular(K) .* 2.0), 1) * q[1]",
            "svd(collect(LowerTriangular(K) .* 2.0)).U[1, 1] * q[1]", "svdvals(LowerTriangular(K) .* 2.0)[1] * q[1]",
            "(D = LowerTriangular(K) .* 2.0; v = D[:, 1]; s = 0.0; for i in eachindex(v); s += v[i]; end; s * q[1])", "count_by_index(view(LowerTriangular(K) .* 2.0, :, 1)) * q[1]", "(s = 0.0; for i in eachindex(q); s += q[i]; end; s)",
            "count_both(collect(view(LowerTriangular(K) .* 2.0, :, 1)), y) * q[1]", "(first(keys(LowerTriangular(K) .* 2.0)) == 1 ? 1.0 : 2.0) * q[1]", "by_keys(LowerTriangular(K) .* 2.0) * q[1]",
            "by_pairs(LowerTriangular(K) .* 2.0) * q[1]", "(first(first(pairs(LowerTriangular(K) .* 2.0))) == CartesianIndex(1, 1) ? 1.0 : 2.0) * q[1]")
        @test (line, verdict(a_kernel(m, "($THERE; $line)")...)) == (line, :right)
    end
end
@testset "the state of an iteration, and one of several matrices" begin
    m = a_module(); Core.eval(m, OWN)
    # The state is a number for a `Matrix`, and a tuple for a triangle. Of the three matrices Julia has two as triangles, and the gradient the last one.
    D, three = "LowerTriangular(K) .* 2.0", "LowerTriangular(K) .* 2.0, K, LowerTriangular(K)"
    for line in ("state($D) * q[1]", "state_of_base($D) * q[1]", "(state_field($D) == 2 ? 2.0 : 1.0) * q[1]", "state_type($D) * q[1]", "rest_at($D) * q[1]", "length(Base.rest($D, 2)) * q[1]", "one_of(2, $three) * q[1]", "in_a_field($D) * q[1]",
            "turned_of(2, -(A'), K, K') * q[1]", "turned_of(2, -transpose(A), K, transpose(K)) * q[1]")
        @test (line, contains(said(m, line), "can go by the type of what it gets, and Julia has a ")) == (line, true)
    end
    # Refused though right: a loop that the author writes with `iterate`, one over a vector that a branch picks, and a matrix or its adjoint. The way out that
    # is named works.
    for line in ("by_hand(X) * q[1]", "over_either(1, y, X) * q[1]", "over_either(2, y, X) * q[1]", "or_turned(1, K, X) * q[1]", "or_turned(2, K, X) * q[1]")
        @test (line, contains(said(m, replace(line, "X" => D)), "Where a plain matrix is meant, write `collect(…)` around it")) == (line, true)
        @test (line, verdict(a_kernel(m, "($THERE; $(replace(line, "X" => "collect($D)")))")...)) == (line, :right)
    end
    # A loop only hands the state back, and so does Julia's code for a sum with an `if`. A vector and a view of one stay what they are.
    for line in ("entries($D) * q[1]", "numbered($D) * q[1]", "the_rest($D) * q[1]", "state(collect($D)) * q[1]", "rest_at(collect($D)) * q[1]", "length(Base.rest(collect($D), 2)) * q[1]", "one_alike(2, $three) * q[1]",
            "with_if($D) * q[1]", "list_with_if($D) * q[1]", "zip_with_if($D, K) * q[1]", "filtered($D) * q[1]", "either_vector(2, y, $D) * q[1]", "either_vector(1, y, $D) * q[1]")
        @test (line, verdict(a_kernel(m, "($THERE; $line)")...)) == (line, :right)
    end
end

@testset "a sum with a function of the author's" begin
    m = a_module(); Core.eval(m, OWN); D = "LowerTriangular(K) .* 2.0"
    # Julia has another method of `sum(f, A)` for a triangle than for a `Matrix`. The function gets the same numbers from both.
    for D in (D, "UpperTriangular(K) .* 2.0", "Diagonal(y) .* 2.0", "Symmetric(P) + 1.5 * I"), f in (:sum_of, :sum_do, :sum_along, :sum_from, :scaled_sum, :folded, :reduced, :largest, :smallest, :by_a_vector, :by_weighted)
        @test (f, D, verdict(a_kernel(m, "($THERE; $f($D) * q[1])")...)) == (f, D, :right)
    end
    # The same where the slope goes through the matrix. A function without a name is not followed there, over a plain matrix neither.
    for D in ("LowerTriangular(A) .* 2.0", "Symmetric(P) + q[1] * I", "cholesky(S).L"), f in (:squares_of, :halves_of, :largest_half, :squares_along)
        @test (f, D, verdict(a_kernel(m, "($THERE; $f($D) * q[1])")...)) == (f, D, :right)
    end
    # It can hold the matrix itself, or get a column of it, and ask for that type.
    for f in (:asks_outside, :asks_to_add, :asks_style, :asks_a_column, :asks_a_list, :asks_each)
        @test (f, contains(said(m, "$f($D) * q[1]"), "`$f` can go by the type of what it gets, and Julia has a ")) == (f, true)
    end
    # The check of what a function writes into comes first for these two.
    for f in (:asks_a_box, :asks_a_ref)
        @test (f, verdict(a_kernel(m, "($THERE; $f($D) * q[1])")...)) == (f, :refused)
    end
    # A function, an `op` or an array that a branch picks has no settled type, and `OneOfTwo` does not tell which function it holds. These are refused though right.
    slope = "LowerTriangular(A) .* 2.0"
    for (f, D, more) in ((:picked, slope, ""), (:picked_op, D, ""), (:picked_vector, D, ", y"), (:picked_vector, slope, ", y"), (:picked_matrix, D, ", K"), (:picked_matrix, slope, ", K")), n in (2, 0)
        @test (f, n, D, contains(said(m, "$f($n, $D$more) * q[1]"), "`$f` can go by the type of what it gets, and Julia has a ")) == (f, n, D, true)
        @test (f, n, D, verdict(a_kernel(m, "($THERE; $f($n, collect($D)$more) * q[1])")...)) == (f, n, D, :right)
    end
    @test contains(said(m, "by_one_of_two($D) * q[1]"), "`by_one_of_two` can go by the type of what it gets, and Julia has a ")
    @test verdict(a_kernel(m, "($THERE; by_one_of_two(collect($D)) * q[1])")...) == :right
    for line in ("picked(2, $D) * q[1]", "picked_closure(2, $D) * q[1]", "picked_op(2, $slope) * q[1]", "by_scaled($D) * q[1]")
        @test (line, verdict(a_kernel(m, "($THERE; $line)")...)) == (line, :refused)
    end
    # The function that adds gets `init` as it is. Only the array itself can be of either type.
    f, op, L, M = typeof(abs2), typeof(+), LowerTriangular{Float64,Matrix{Float64}}, Matrix{Float64}
    alike(As, Bs) = ReactiveKernelsDerivatives.gets_the_same_entries(As, Bs)
    @test alike((f, op, Float64, M, Colon), (f, op, Float64, L, Colon))
    @test !alike((f, op, M, Vector{Float64}, Colon), (f, op, L, Vector{Float64}, Colon))
    @test !alike((Base.Fix1{typeof(+),Base.RefValue{Any}}, op, Float64, M, Colon), (Base.Fix1{typeof(+),Base.RefValue{Any}}, op, Float64, L, Colon))
    @test !alike((f, op, Float64, Vector{M}, Colon), (f, op, Float64, Vector{L}, Colon))
    # Refused though right. The way out that is named works.
    for f in (:mapped, :kept, :found, :dotted)
        @test (f, contains(said(m, "$f($D) * q[1]"), "Where a plain matrix is meant, write `collect(…)` around it")) == (f, true)
        @test (f, verdict(a_kernel(m, "($THERE; $f(collect($D)) * q[1])")...)) == (f, :right)
    end
end

# In the cell of a plate, in the step of a scan, and in a plate over data, which the gradient calls as a whole.
@testset "in a plate and in a scan" begin
    m = a_module(); Core.eval(m, OWN)
    kernel(body) = Core.eval(m, Meta.parse("@kernel row(q::Vector{Float64}) = begin\n$(replace(THERE, "; " => "\n"))\nL = LowerTriangular(K) .* 2.0\n$body\nend"))
    refusal(body) = try gradient_of(kernel(body)); "" catch e; e isa GradientError ? e.message : rethrow() end
    for (body, asks) in ("cells = plate(y) do yi\n ASKS(L) * yi * q[1]\nend\nlp::Float64 = sum(cells)" => "kind", "cells = plate(y) do yi\n ASKS(L) * yi\nend\nlp::Float64 = sum(cells) * q[1]" => "kind",
            "x = scan(y; init = 0.0) do s, yt\n t = s + ASKS(L) * yt * q[1]\n (t, t)\nend\nlp::Float64 = sum(x)" => "kind",
            "x = scan(y; init = 0.0) do s, yt\n t = s + ASKS(L) * yt\n (t, t)\nend\nlp::Float64 = sum(x) * q[1]" => "kind",
            "cells = plate(y) do yi\n M = L * 2.0\n ASKS(M) * yi\nend\nlp::Float64 = sum(cells) * q[1]" => "kind",
            "cells = plate(y) do yi\n inner = plate(z) do zi\n  ASKS(L) * yi * zi\n end\n sum(inner)\nend\nlp::Float64 = sum(cells) * q[1]" => "kind",
            # A function with a `while` is called for each cell.
            "cells = plate(y) do yi\n t = ASKS_by_turns(L, yi)\n t * q[1]\nend\nlp::Float64 = sum(cells)" => "kind")
        @test (body, contains(refusal(replace(body, "ASKS" => asks)), "can go by the type of what it gets, and Julia has a ")) == (body, true)
        @test (body, refusal(replace(body, "ASKS" => "rows"))) == (body, "")
    end
    # What all cells share and one of them makes.
    @test refusal("cells = plate(y) do yi\n w = z .* 2.0\n of_vector(w) * yi * q[1]\nend\nlp::Float64 = sum(cells)") == ""
    # A plate gives a plain vector, also over a part of one.
    @test refusal("w = view(q, 1:2)\ncells = plate(w) do x\n x * 2.0\nend\nlp::Float64 = of_vector(cells)") == ""
end

# A function that has a rule here is not asked. A method of the author's for it and for the type that Julia has is not seen then: Julia runs that, and the
# gradient has the function itself. Where the gradient has the type of Julia's, the method is seen.
@testset "a method of the author's for `logsumexp`" begin
    m = a_module()
    Core.eval(m, :(using ReactiveKernels.LogExpFunctions: LogExpFunctions, logsumexp))
    lines = ["($THERE; logsumexp(C.L))", "($THERE; logsumexp(LowerTriangular(A)))"]
    @test map(line -> verdict(a_kernel(m, line)...), lines) == [:right, :right]
    Core.eval(m, :(LogExpFunctions.logsumexp(L::LowerTriangular{Float64,Matrix{Float64}}) = 2.0 * sum(L)))
    try
        # On 1.14 `gradient_kernel` does not read compiled code yet, and refuses this line.
        @test verdict(a_kernel(m, lines[1])...) in (:right, :refused) broken = VERSION < v"1.14-"
        @test verdict(a_kernel(m, lines[2])...) in (:right, :refused)
    finally
        Base.delete_method(which(Core.eval(m, :logsumexp), Tuple{LowerTriangular{Float64,Matrix{Float64}}}))
    end
end

# A sum over a dotted call is tried as a loop. An array that is a constant of the module cannot be read in one, and then the steps from before that try are put
# back. So are the calls that were asked about.
@testset "a call before a loop that is not taken" begin
    m = a_module()
    Core.eval(m, :(const given = [1.1, 0.4, -0.6]; chosen(a, b) = b > 0 ? b^2 : -b))
    for line in ("sum(chosen.(given, q[1]))", "s = chosen(1.0, q[2]); s * sum(chosen.(given, q[1])) + sum(chosen.(given, s))")
        @test (line, verdict(a_kernel(m, "($line)")...)) == (line, :right)
    end
end

# A call on one side alone. Julia 1.12 ends with a signal where it is asked for the method of no call at all.
@testset "a call that only one of the two makes" begin
    call = Tuple{typeof(sum),Matrix{Float64}}
    @test ReactiveKernelsDerivatives.tells_apart(Tuple{}, call) && ReactiveKernelsDerivatives.tells_apart(call, Tuple{})
    @test !ReactiveKernelsDerivatives.tells_apart(Tuple{}, Tuple{})
end
end
