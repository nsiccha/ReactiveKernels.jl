module DeclaredTypeNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test

@kernel scalar_local(x) = begin
    y::Float64 = x
    z = (y, typeof(y))
end
@kernel array_local(x) = begin
    y::Vector{Float64} = x
end
@kernel fused_local(x) = begin
    y::Vector{Float64} = x .+ 1
    z = sum(y .^ 2)
end
@kernel typed_child(x::Float64, ignored::Float64) = begin
    y = x + 1
end
@kernel parent(x, ignored) = begin
    y = typed_child(x, ignored)
end

@testset "nonallocating products retain authored declarations" begin
    @test prepare_nonallocating(scalar_local)(2) === (2.0, Float64)
    x = [1, 2]
    y = prepare_nonallocating(array_local)(x)
    @test y == [1.0, 2.0] && y isa Vector{Float64} && y !== x
    @test prepare_nonallocating(fused_local)(x) === 13.0
    @test x == [1, 2]
    checked = prepare_nonallocating(parent)
    @test checked(1.0, 2.0) === 2.0
    @test_throws MethodError checked(1, 2.0)
    @test_throws MethodError checked(1.0, 2)
    @test_throws MethodError prepare_nonallocating(typed_child; bound=(ignored=2,))
    writer = prepare_into(array_local)
    @test writer(zeros(2), x) == [1.0, 2.0]
end

# A declared value that a plate's cells read entry by entry, as RKPPL declares
# a response's mean (`mu::AbstractVector = logistic.(eta)`), converts the
# broadcast's value. Where that broadcast materializes (`log` is not total),
# the product fills a buffer of its own for it, as for an undeclared one, so
# more rows allocate nothing more.
@kernel declared_rows(w::AbstractVector{Float64}, y::AbstractVector{Float64}, s::Float64) = begin
    mu::AbstractVector = log.(w)
    scaled = mu .* s
    terms = plate(y, scaled) do yi, si
        yi * si
    end
    total = sum(terms)
end
declared_rows_data(n) = ([1.0 + 0.1i for i in 1:n], [0.5 - 0.01i for i in 1:n])
function declared_rows_bytes(k, n)
    w, y = declared_rows_data(n)
    k(w, y, 0.7); k(w, y, 0.7)
    @allocated k(w, y, 0.7)
end

@testset "a declared broadcast that plate cells read fills a buffer of its own" begin
    k = prepare_nonallocating(declared_rows, declared_rows_data(9)..., 0.7)
    w, y = declared_rows_data(9)
    @test k(w, y, 0.7) ≈ sum(y .* log.(w) .* 0.7)
    @test declared_rows_bytes(k, 8) == declared_rows_bytes(k, 80)
end

# A typed local is assigned the finished value here too, on every call
# (`test_declared_output_types.jl` has the same kernels under `prepare`).
@kernel history_local(xs::Vector{Float64}) = begin
    ys::Vector{Float32} = scan(xs; init = 0.0, history = 0.0) do carry, x, earlier
        next = x + sum(earlier)
        (next, next)
    end
    return ys
end
@kernel history_fill_local(xs::Vector{Float64}) = begin
    ys::Vector{Int} = scan(xs; init = 0.0, history = 0.5) do carry, x, earlier
        (x, x)
    end
    return ys
end
@kernel lone_cell_local(a::Vector{Float64}) = begin
    y::Vector{Float64} = plate(Ref(a)) do v
        2.0 .* v
    end
    return y
end

@testset "nonallocating typed locals are assigned the finished value" begin
    xs = [0.1, 0.2, 0.3, 0.7, 1.1]
    filled = zeros(length(xs))
    for i in eachindex(xs)
        filled[i] = xs[i] + sum(filled)
    end
    for (k, x, expected) in ((history_local, xs, Float32.(filled)),
                             (history_fill_local, [1.0, 2.0, 3.0], [1, 2, 3]),
                             (lone_cell_local, [1.0, 2.0, 3.0], [2.0, 4.0, 6.0]))
        borrowed = prepare_nonallocating(k, x)
        @test borrowed(x) == expected
        @test borrowed(x) == expected
    end
end

@kernel typed_step(xs, start) = begin
    states = scan(xs; init = start) do carry, x
        next::Float64 = carry + x
        (next, next)
    end
    return states
end

@testset "a scan step's typed local types the buffer" begin
    k = prepare_nonallocating(typed_step, [1, 2], 3)
    for xs in ([1, 2], Int[])
        states = k(xs, 3)
        @test states isa AbstractVector{Float64} && states == 3 .+ cumsum(xs)
    end
end

# A reshape of a typed local is read from the array the declaration made. Where the
# reshape has a declared type too, both conversions run: `Float32` entries here, and
# products of them in `Float64`.
@kernel rounded_product(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
@kernel rounded_dotted(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = 0.1 .* (A * x)
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
@kernel rounded_twice(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    W::Matrix{Float64} = reshape(v, 2, :)
    p = W .* W
    y = p .+ W .* W
end
@kernel rounded_renamed(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    u = v
    W::Matrix{Float64} = reshape(u, 2, :)
    y = W .* W
end
@kernel rounded_row(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    r::Matrix{Float64} = permutedims(v)
    y = r .* r
end
@kernel rounded_column(A::Matrix{Float64}, x::Vector{Float64}) = begin
    M::Matrix{Float32} = A .* x
    c::Vector{Float64} = vec(M)
    y = c .* c
end
@kernel rounded_once(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    W = reshape(v, 2, :)
    y = W .* W
end
@kernel kept_types(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float64} = A * x
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end

@testset "nonallocating: a reshape of a converted local converts as declared" begin
    x, A = [0.3, 0.7, 1.1, 1.3], [sin(i + 2j) / 3 for i in 1:4, j in 1:4]
    squares(W) = W .* W
    rounded(v, shape...) = Float64.(reshape(Float32.(v), shape...))
    for (kernel, expected) in ((rounded_product, squares(rounded(A * x, 2, :))),
                               (rounded_dotted, squares(rounded(0.1 .* (A * x), 2, :))),
                               (rounded_twice, 2 .* squares(rounded(A * x, 2, :))),
                               (rounded_renamed, squares(rounded(A * x, 2, :))),
                               (rounded_row, squares(rounded(A * x, 1, :))),
                               (rounded_column, squares(rounded(A .* x, :))),
                               (rounded_once, squares(reshape(Float32.(A * x), 2, :))),
                               (kept_types, squares(reshape(A * x, 2, :))))
        k = prepare_nonallocating(kernel, A, x; have = (:A, :x), want = :y)
        for _ in 1:2
            y = k(A, x)
            @test typeof(y) === typeof(expected) && y == expected
        end
    end
    # A declaration that changes nothing still lets the matrix be read in place.
    k = prepare_nonallocating(kept_types, A, x; have = (:A, :x), want = :y)
    @test occursin("_matrix_reader", string(code_expr(k)))
end

# A recipe with a declared type converts where the name is an input too
# (`test_typed_recipes_of_inputs.jl`), and the caller's own value is checked.
@kernel _nonallocating_typed_recipe(u::Vector{Float64}, W::Matrix{Float64}, x::Vector{Float64}) = begin
    n::Int = length(x)
    @recipe W::Matrix{Float64} = reshape(view(u, 1:(2n)), 2, n)
    @recipe u::Vector{Float64} = vec(W)
    total::Float64 = sum(W * x)
end
@testset "nonallocating: a typed recipe of an input converts its value" begin
    u, x = collect(1.0:6.0), [0.5, -1.0, 2.0]
    packed = prepare_nonallocating(_nonallocating_typed_recipe; have = (:u, :x), want = :total)
    @test packed(u, x) === sum(reshape(u, 2, 3) * x)
    given = prepare_nonallocating(_nonallocating_typed_recipe; have = (:W, :x), want = :total)
    @test given(collect(reshape(u, 2, 3)), x) === sum(reshape(u, 2, 3) * x)
    @test_throws MethodError given(reshape(view(u, 1:6), 2, 3), x)
end

# The array that a typed local makes of a view is a buffer of the kernel.
@kernel _converted_matrix(u::Vector{Float64}, x::Vector{Float64}) = begin
    n::Int = length(x)
    W::Matrix{Float64} = reshape(view(u, 1:(2n)), 2, n)
    total::Float64 = sum(W * x)
end
@kernel _converted_vector(u::Vector{Float64}) = begin
    v::Vector{Float64} = view(u, 2:length(u))
    total::Float64 = sum(v .* v)
end
@kernel _converted_transpose(A::Matrix{Float64}) = begin
    B::Matrix{Float64} = transpose(A)
    total::Float64 = sum(B .* B)
end
@kernel _converted_range(n::Int) = begin
    v::Vector{Int} = 1:n
    total::Int = sum(v .* v)
end
# The entries change their type here, so the assignment stays Julia's.
@kernel _converted_entries(x::Vector{Int}) = begin
    v::Vector{Float64} = view(x, 1:length(x))
    total::Float64 = sum(v)
end
_converted_bytes(k::K, args::Vararg{Any,N}) where {K,N} = (k(args...); k(args...); @allocated k(args...))
@testset "nonallocating: a typed local converts a view into a buffer" begin
    points(n) = (collect(1.0:2n), collect(1.0:n))
    for spec in (_converted_matrix, _nonallocating_typed_recipe)
        k = prepare_nonallocating(spec; have = (:u, :x), want = :total)
        for n in (3, 200, 3, 1)
            u, x = points(n)
            @test k(u, x) ≈ sum(reshape(u, 2, n) * x) rtol = 1e-14
            @test k(2 .* u, x) ≈ 2sum(reshape(u, 2, n) * x) rtol = 1e-14
        end
        @test _converted_bytes(k, points(3)...) == _converted_bytes(k, points(200)...) == 0
    end
    k = prepare_nonallocating(_converted_vector)
    @test k(collect(1.0:4.0)) === 29.0 && k(collect(1.0:3.0)) === 13.0
    @test _converted_bytes(k, collect(1.0:500.0)) == 0
    k = prepare_nonallocating(_converted_transpose)
    @test k([1.0 2.0; 3.0 4.0]) === 30.0
    @test _converted_bytes(k, ones(30, 20)) == 0
    k = prepare_nonallocating(_converted_range)
    @test k(3) === 14 && k(4) === 30
    @test _converted_bytes(k, 300) == 0
    @test prepare_nonallocating(_converted_entries)([1, 2, 3]) === 6.0

    # The array is the declared one, and a result given back as an argument is read first.
    v = prepare_nonallocating(_converted_vector; have = (:u,), want = :v)
    first_result = v([1.0, 2.0, 3.0])
    @test first_result isa Vector{Float64} && first_result == [2.0, 3.0]
    @test v(first_result) == [3.0]
    u = collect(1.0:5.0)
    result = v(u)
    @test result !== u && (result[1] = 9.0; u[2] === 2.0)
end

# An author's array types. Each converts with methods of its own, which halve
# the entries, so a value that skips the conversion is wrong by a factor. Only
# one of them has a method for arrays other than the `Vector` Julia passes, and
# that method quarters them.
struct _Halved <: AbstractVector{Float64}
    data::Vector{Float64}
end
struct _Either <: AbstractVector{Float64}
    data::Vector{Float64}
end
struct _HalvedMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
end
const _Author = Union{_Halved,_Either,_HalvedMatrix}
Base.size(p::_Author) = size(p.data)
Base.getindex(p::_Author, i::Int...) = p.data[i...]
Base.convert(::Type{_Halved}, x::Vector{Float64}) = _Halved(x ./ 2)
Base.convert(::Type{_Either}, x::Vector{Float64}) = _Either(x ./ 2)
Base.convert(::Type{_Either}, x::AbstractVector{Float64}) = _Either(x ./ 4)
Base.convert(::Type{_HalvedMatrix}, x::Matrix{Float64}) = _HalvedMatrix(x ./ 2)
# A number type of the author in an ordinary `Vector`, whose own method again
# takes the `Vector` Julia passes.
struct _HalvedNumber <: Real
    value::Float64
end
Base.convert(::Type{_HalvedNumber}, x::Float64) = _HalvedNumber(x)
Base.convert(::Type{Vector{_HalvedNumber}}, x::Vector{Float64}) = _HalvedNumber.(x ./ 2)
Base.Float64(x::_HalvedNumber) = x.value

# Each statement as a kernel and as the literal Julia function, with `map` for
# `plate`.
_as_map(x) = x === :plate ? :map : x isa Expr ? Expr(x.head, map(_as_map, x.args)...) : x
const _AUTHOR_CASES = Pair{Any,Any}[]
macro _author_case(definition)
    name = definition.args[1].args[1]
    julia = _as_map(definition)
    julia.args[1].args[1] = plain = Symbol(name, :_julia)
    esc(quote
        @kernel $definition
        $julia
        push!(_AUTHOR_CASES, $name => $plain)
    end)
end
const _logistic = ReactiveKernels.LogExpFunctions.logistic
@_author_case _author_read(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = _logistic.(x)
    y = p[1]
end
@_author_case _author_method(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Either = _logistic.(x)
    y = p[1] + p[2]
end
@_author_case _author_log(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Either = _logistic.(x)
    y = log(p[1])
end
@_author_case _author_complement(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = _logistic.(x)
    y = sum(1 .- p)
end
@_author_case _author_alias(x::Vector{Float64}, A::Matrix{Float64}) = begin
    q = _logistic.(x)
    p::_Either = q
    y = p[1] + q[1]
end
@_author_case _author_number(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::Vector{_HalvedNumber} = _logistic.(x)
    y = Float64(p[1])
end
@_author_case _strided_read(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::StridedVector{Float64} = _logistic.(x)
    y = p[1]
end
@_author_case _author_argument(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = x
    y = sum(p .+ 1)
end
@_author_case _author_row(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = A[2, :]
    y = sum(p .+ 1)
end
@_author_case _author_product(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = A * x
    y = sum(p .+ 1)
end
@_author_case _author_matrix(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_HalvedMatrix = A * A'
    y = sum(p .+ 1)
end
@_author_case _author_chain(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = exp.(x)
    q::_Halved = p .+ 1
    y = sum(log.(q)) + q[1]
end
@_author_case _author_cells(x::Vector{Float64}, A::Matrix{Float64}) = begin
    y = plate(1:3) do i
        p::_Either = _logistic.(x .+ i)
        log(p[2])
    end
end
@_author_case _single_sum(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::Vector{Float32} = log.(x .+ 3)
    y = sum(p .+ 1)
end
@_author_case _single_chain(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::Vector{Float32} = exp.(x)
    q = p .* 1.1f0
    y = q .+ p
end
@_author_case _integer_sum(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::Vector{Int} = round.(x .* 4)
    y = sum(p .+ 1)
end
# A selection of a column: the one form whose arguments differ.
@kernel _author_column(A::Matrix{Float64}, rows::Vector{Int}, k::Int) = begin
    p::_Either = A[rows, k]
    y = sum(p .+ 1)
end
function _author_column_julia(A, rows, k)
    p::_Either = A[rows, k]
    sum(p .+ 1)
end
# A scan fills an array of its own: the declared type may have no `setindex!`
# (`_Halved`), and one that has it (`_Filled`) still converts the finished array.
struct _Filled <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(p::_Filled) = size(p.data)
Base.getindex(p::_Filled, i::Int) = p.data[i]
Base.setindex!(p::_Filled, v, i::Int) = p.data[i] = v
Base.convert(::Type{_Filled}, x::Vector{Float64}) = _Filled(x ./ 2)
@kernel _author_scan(x::Vector{Float64}) = begin
    p::_Halved = scan(x; init = 0.0) do total, v
        (total + v, total + v)
    end
    filled::_Filled = scan(x; init = 0.0) do total, v
        (total + v, total + v)
    end
    earlier::_Filled = scan(x; init = 0.0, history = 0.0) do total, v, before
        (total + v, total + v)
    end
    q = plate(filled) do v
        v + 1
    end
    y = sum(p .+ 1)
    z = sum(filled) + earlier[2]
end
function _author_scan_julia(x)
    p::_Halved = accumulate(+, x)
    filled::_Filled = accumulate(+, x)
    earlier::_Filled = accumulate(+, x)
    (; p, y = sum(p .+ 1), z = sum(filled) + earlier[2], q = map(v -> v + 1, filled))
end

@testset "a typed local gets Julia's conversion" begin
    A = [0.1 0.4 -0.7; 1.1 -0.2 0.3; 0.9 0.8 0.5]
    inputs = ([0.5, 1.0, -2.0], [-0.3, 0.0, 1.5])
    @testset "$(nameof(plain))" for (kernel, plain) in _AUTHOR_CASES
        for simplify in (true, false),
            f in (prepare(kernel; simplify), prepare_nonallocating(kernel, first(inputs), A; simplify))
            # The second call finds the first one's buffers.
            for x in inputs
                y, expected = f(x, A), plain(x, A)
                @test typeof(y) === typeof(expected)
                @test y ≈ expected rtol = 8eps(float(eltype(expected)))
            end
        end
    end
    A = reshape(collect(1.0:12.0), 4, 3) ./ 7
    @testset "a selected column" for simplify in (true, false),
        f in (prepare(_author_column; simplify),
              prepare_nonallocating(_author_column, A, [1, 3], 2; simplify))
        for (rows, k) in (([1, 3], 2), ([4, 2, 2], 3), (Int[], 1))
            @test f(A, rows, k) ≈ _author_column_julia(A, rows, k) rtol = 1e-14
        end
    end
    @testset "a scan's result" for simplify in (true, false), want in (:p, :y, :z, :q),
        f in (prepare(_author_scan; want, simplify),
              prepare_nonallocating(_author_scan, first(inputs); want, simplify))
        for x in inputs
            y, expected = f(x), _author_scan_julia(x)[want]
            @test typeof(y) === typeof(expected)
            @test y ≈ expected rtol = 1e-14
        end
    end
end
end
