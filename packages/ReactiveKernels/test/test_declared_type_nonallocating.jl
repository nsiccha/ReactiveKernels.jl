module DeclaredTypeNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test
include(joinpath(@__DIR__, "fixtures", "kept_bytes.jl"))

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

# Every reader of a typed local gets what its declaration made of the value: the
# next step (`cumsum(v)`) as much as a reshape with a declared type of its own.
# With reused arrays the first call could be right and the second wrong.
declared_reads = Pair{Any,Any}[]
@kernel rounded_product(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
push!(declared_reads, rounded_product => function (A, x)
    local v::Vector{Float32} = A * x
    local W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
    y
end)
@kernel rounded_dotted(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = 0.1 .* (A * x)
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
push!(declared_reads, rounded_dotted => function (A, x)
    local v::Vector{Float32} = 0.1 .* (A * x)
    local W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
    y
end)
@kernel rounded_running(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
push!(declared_reads, rounded_running => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    local W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
    y
end)
@kernel rounded_twice(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    W::Matrix{Float64} = reshape(v, 2, :)
    p = W .* W
    y = p .+ W .* W
end
push!(declared_reads, rounded_twice => function (A, x)
    local v::Vector{Float32} = A * x
    local W::Matrix{Float64} = reshape(v, 2, :)
    p = W .* W
    y = p .+ W .* W
    y
end)
@kernel rounded_renamed(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    u = v
    W::Matrix{Float64} = reshape(u, 2, :)
    y = W .* W
end
push!(declared_reads, rounded_renamed => function (A, x)
    local v::Vector{Float32} = A * x
    u = v
    local W::Matrix{Float64} = reshape(u, 2, :)
    y = W .* W
    y
end)
@kernel rounded_row(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    r::Matrix{Float64} = permutedims(v)
    y = r .* r
end
push!(declared_reads, rounded_row => function (A, x)
    local v::Vector{Float32} = A * x
    local r::Matrix{Float64} = permutedims(v)
    y = r .* r
    y
end)
@kernel rounded_column(A::Matrix{Float64}, x::Vector{Float64}) = begin
    M::Matrix{Float32} = A .* x
    c::Vector{Float64} = vec(M)
    y = c .* c
end
push!(declared_reads, rounded_column => function (A, x)
    local M::Matrix{Float32} = A .* x
    local c::Vector{Float64} = vec(M)
    y = c .* c
    y
end)
@kernel rounded_abstract(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::AbstractVector{Float32} = cumsum(x)
    W::AbstractMatrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
push!(declared_reads, rounded_abstract => function (A, x)
    local v::AbstractVector{Float32} = cumsum(x)
    local W::AbstractMatrix{Float64} = reshape(v, 2, :)
    y = W .* W
    y
end)
@kernel rounded_once(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    W = reshape(v, 2, :)
    y = W .* W
end
push!(declared_reads, rounded_once => function (A, x)
    local v::Vector{Float32} = A * x
    W = reshape(v, 2, :)
    y = W .* W
    y
end)
@kernel rounded_step(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    y = cumsum(v)
end
push!(declared_reads, rounded_step => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    y = cumsum(v)
    y
end)
@kernel rounded_steps(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    w = cumsum(v)
    y = cumsum(w)
end
push!(declared_reads, rounded_steps => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    w = cumsum(v)
    y = cumsum(w)
    y
end)
@kernel rounded_product_steps(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = A * x
    w = cumsum(v)
    y = cumsum(w)
end
push!(declared_reads, rounded_product_steps => function (A, x)
    local v::Vector{Float32} = A * x
    w = cumsum(v)
    y = cumsum(w)
    y
end)
@kernel rounded_total(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    y = sum(cumsum(v))
end
push!(declared_reads, rounded_total => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    y = sum(cumsum(v))
    y
end)
@kernel rounded_sorted(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = sort(x)
    y = reverse(v)
end
push!(declared_reads, rounded_sorted => function (A, x)
    local v::Vector{Float32} = sort(x)
    y = reverse(v)
    y
end)
@kernel rounded_copy(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = reverse(x)
    y = copy(v)
end
push!(declared_reads, rounded_copy => function (A, x)
    local v::Vector{Float32} = reverse(x)
    y = copy(v)
    y
end)
@kernel rounded_plate(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    p::Vector{Float32} = plate(v, x) do a, b
        a * b
    end
    y = cumsum(p)
end
push!(declared_reads, rounded_plate => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    local p::Vector{Float32} = v .* x
    y = cumsum(p)
    y
end)
@kernel widened_step(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    w::Vector{Float64} = v
    y = cumsum(w)
end
push!(declared_reads, widened_step => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    local w::Vector{Float64} = v
    y = cumsum(w)
    y
end)
@kernel kept_types(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float64} = A * x
    W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
end
push!(declared_reads, kept_types => function (A, x)
    local v::Vector{Float64} = A * x
    local W::Matrix{Float64} = reshape(v, 2, :)
    y = W .* W
    y
end)

# The same where a scan fills the typed local, inside a scan's step, for a value
# whose type Julia cannot infer, and for other conversions than rounding.
_uninferred(x) = Any[x][1]
@kernel rounded_scan(A::Matrix{Float64}, x::Vector{Float64}) = begin
    h::Vector{Float32} = scan(x; init = 0.0) do c, t
        n = c + t / 3
        (n, n)
    end
    y = cumsum(h)
end
push!(declared_reads, rounded_scan => function (A, x)
    local h::Vector{Float32} = accumulate((c, t) -> c + t / 3, x; init = 0.0)
    y = cumsum(h)
    y
end)
@kernel rounded_scan_abstract(A::Matrix{Float64}, x::Vector{Float64}) = begin
    h::AbstractVector{Float32} = scan(x; init = 0.0) do c, t
        n = c + t / 3
        (n, n)
    end
    y = cumsum(h)
end
push!(declared_reads, rounded_scan_abstract => function (A, x)
    local h::AbstractVector{Float32} = accumulate((c, t) -> c + t / 3, x; init = 0.0)
    y = cumsum(h)
    y
end)
@kernel rounded_scan_uninferred(A::Matrix{Float64}, x::Vector{Float64}) = begin
    h::Vector{Float32} = scan(x; init = 0.0) do c, t
        n = c + t / 3
        (n, _uninferred(n))
    end
    y = cumsum(h)
end
push!(declared_reads, rounded_scan_uninferred => function (A, x)
    local h::Vector{Float32} = accumulate((c, t) -> c + t / 3, x; init = 0.0)
    y = cumsum(h)
    y
end)
@kernel rounded_in_step(A::Matrix{Float64}, x::Vector{Float64}) = begin
    h::Vector{Float32} = scan(x; init = x) do c, t
        v::Vector{Float32} = cumsum(c .+ t)
        w = cumsum(v)
        n = c .+ cumsum(w) ./ 30
        (n, Float64(sum(w)))
    end
    y = cumsum(h)
end
push!(declared_reads, rounded_in_step => function (A, x)
    c, sums = x, Float64[]
    for t in x
        local v::Vector{Float32} = cumsum(c .+ t)
        w = cumsum(v)
        c = c .+ cumsum(w) ./ 30
        push!(sums, sum(w))
    end
    local h::Vector{Float32} = sums
    y = cumsum(h)
    y
end)
@kernel packed_mask(A::Matrix{Float64}, x::Vector{Float64}) = begin
    b::BitVector = map(a -> a > 0.5, x)
    y = reverse(b)
end
push!(declared_reads, packed_mask => function (A, x)
    local b::BitVector = map(a -> a > 0.5, x)
    y = reverse(b)
    y
end)
@kernel complex_step(A::Matrix{Float64}, x::Vector{Float64}) = begin
    z::Vector{ComplexF64} = cumsum(x)
    y = cumsum(z)
end
push!(declared_reads, complex_step => function (A, x)
    local z::Vector{ComplexF64} = cumsum(x)
    y = cumsum(z)
    y
end)
@kernel converted_chain(A::Matrix{Float64}, x::Vector{Float64}) = begin
    v::Vector{Float32} = cumsum(x)
    w::Vector{Float64} = cumsum(v)
    u::Vector{Float32} = cumsum(w)
    y = cumsum(u)
end
push!(declared_reads, converted_chain => function (A, x)
    local v::Vector{Float32} = cumsum(x)
    local w::Vector{Float64} = cumsum(v)
    local u::Vector{Float32} = cumsum(w)
    y = cumsum(u)
    y
end)

@testset "nonallocating: every reader of a typed local gets the converted value" begin
    A = [sin(i + 2j) / 3 + (i == j) for i in 1:4, j in 1:4]
    inputs = ([0.3, 0.7, 1.1, 1.3], [1.7, -0.2, 0.9, 0.4], [0.3, 0.7, 1.1, 1.3])
    for (kernel, plain) in declared_reads
        k = prepare_nonallocating(kernel, A, first(inputs); have = (:A, :x), want = :y)
        for x in inputs
            y, expected = k(A, x), plain(A, x)
            @test typeof(y) === typeof(expected)
            @test y ≈ expected rtol = 4eps(float(real(eltype(expected))))
        end
    end
    # A declaration that changes nothing still lets the matrix be read in place.
    k = prepare_nonallocating(kept_types, A, first(inputs); have = (:A, :x), want = :y)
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

# A declaration that changes one float type into another fills an array that is used
# again, in the loop of the steps and sums beside it.
const _Singles, _Doubles = Vector{Float32}, Vector{Float64}
_float_conversions = Any[]
@kernel _float_step(x::_Doubles, w::_Doubles) = begin
    p::_Singles = x + w
    r = (sum(x .* w), p)
end
push!(_float_conversions, (_float_step, (x, w) -> (sum(x .* w), _Singles(x + w))))
@kernel _float_dotted(x::_Doubles, w::_Doubles) = begin
    p::_Singles = x .* w .+ 1
    r = (sum(p), p)
end
push!(_float_conversions, (_float_dotted, (x, w) -> (p = _Singles(x .* w .+ 1); (sum(p), p))))
@kernel _float_two(x::_Doubles, w::_Doubles) = begin
    p::_Singles = x - w
    q::_Singles = 2 .* x .+ w
    r = (p, q)
end
push!(_float_conversions, (_float_two, (x, w) -> (_Singles(x - w), _Singles(2 .* x .+ w))))
@kernel _float_back(x::_Doubles, w::_Doubles) = begin
    p::_Singles = x
    q::_Doubles = p
    r = (q .+ w, p)
end
push!(_float_conversions, (_float_back, (x, w) -> (_Doubles(_Singles(x)) .+ w, _Singles(x))))
@kernel _float_half(x::_Doubles, w::_Doubles) = begin
    p::Vector{Float16} = x .* w
    q::_Doubles = p
    r = (q .+ w, p)
end
push!(_float_conversions, (_float_half, (x, w) -> (p = Vector{Float16}(x .* w); (_Doubles(p) .+ w, p))))
@kernel _float_matrix(x::_Doubles, w::_Doubles) = begin
    A = x .* w'
    B = x .+ w'
    P::Matrix{Float32} = A + B
    r = (sum(P), P)
end
push!(_float_conversions, (_float_matrix, (x, w) -> (P = Matrix{Float32}(x .* w' + (x .+ w')); (sum(P), P))))
# The cells of a plate read the converted entries, of arithmetic and of a logarithm.
@kernel _float_cells(x::_Doubles, w::_Doubles) = begin
    p::_Singles = x .* w .+ 1
    terms = plate(p, w) do a, b
        a * b
    end
    r::Float64 = sum(terms)
end
push!(_float_conversions, (_float_cells, (x, w) -> sum(_Singles(x .* w .+ 1) .* w)))
@kernel _float_log_cells(x::_Doubles, w::_Doubles) = begin
    p::_Singles = log.(x) .+ 1
    terms = plate(p, w) do a, b
        a * b
    end
    r = (sum(terms), p)
end
push!(_float_conversions, (_float_log_cells, (x, w) -> (p = _Singles(log.(x) .+ 1); (sum(p .* w), p))))
# Cells read the converted entries and those before the conversion.
@kernel _float_both_cells(x::_Doubles, w::_Doubles) = begin
    u = x .* w .+ 1
    p::_Singles = u
    terms = plate(p, u) do a, b
        a - b
    end
    r = (sum(terms), p)
end
# These stay Julia's: whole numbers can throw, and a name with two values has two arrays.
@kernel _whole_step(x::_Doubles, w::_Doubles) = begin
    p::Vector{Int} = x + w
    r = (sum(p), p)
end
@kernel _float_twice(x::_Doubles, w::_Doubles, again::Bool) = begin
    r = begin
        local p::_Singles = x .* w .+ 1
        first_value = p
        again && (p = x - w)
        (first_value, p)
    end
end
# The kernel's last result comes back as an argument, which a later step reads too.
@kernel _float_given(x::_Doubles, w::_Singles) = begin
    p::_Singles = x .+ w
    q = p .* w
    r = (p, q, sum(q))
end
_same_floats(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(_same_floats, a, b))
_same_floats(a::AbstractArray, b::AbstractArray) = typeof(a) === typeof(b) && a == b
_same_floats(a::T, b::T) where {T<:AbstractFloat} = isapprox(a, b; rtol = 1e3eps(T))
_same_floats(a, b) = a === b
@testset "nonallocating: a typed local of another float type is filled again" begin
    points(n) = (Float64[sin(3.0i) + 2 for i in 1:n], Float64[cos(7.0i) for i in 1:n])
    for (spec, plain) in _float_conversions
        k = prepare_nonallocating(spec, points(4)...; want = :r)
        for n in (4, 300, 4, 1, 0)
            x, w = points(n)
            @test _same_floats(k(x, w), plain(x, w))
            @test _same_floats(k(2 .* x, w), plain(2 .* x, w))
        end
        @test kept_bytes(k, points(300)...) == 0
        # There a column and a row make a matrix of any two lengths.
        spec === _float_matrix || @test_throws DimensionMismatch k(ones(3), ones(2))
        spec in (_float_matrix, _float_cells, _float_log_cells) ||
            @test count("_joined_run!", string(code_expr(k))) == 1
    end
    k = prepare_nonallocating(_float_both_cells, points(4)...; want = :r)
    for (x, w) in (points(4), points(300), points(1), points(0))
        u = x .* w .+ 1
        rounded = _Singles(u)
        total, p = k(x, w)
        @test isapprox(total, sum(rounded .- u); atol = 1e-12) && _same_floats(p, rounded)
    end
    @test_throws DimensionMismatch k(ones(3), ones(2))
    k = prepare_nonallocating(_whole_step, [1.0], [2.0]; want = :r)
    @test _same_floats(k([1.0, 2.0], [3.0, 4.0]), (10, [4, 6]))
    @test_throws InexactError k([1.0, 2.0], [3.0, 4.5])
    k = prepare_nonallocating(_float_twice, points(4)..., true; want = :r)
    x, w = points(4)
    @test _same_floats(k(x, w, true), (_Singles(x .* w .+ 1), _Singles(x - w)))
    @test _same_floats(k(x, w, false), (_Singles(x .* w .+ 1), _Singles(x .* w .+ 1)))
    k = prepare_nonallocating(_float_given, x, _Singles(w); want = :r)
    p = first(k(x, _Singles(w)))
    given = copy(p)
    expected = _Singles(x .+ given)
    @test _same_floats(k(x, p), (expected, expected .* given, sum(expected .* given)))
end

# Joining two steps in a writer needs the MutatingFunctions extension.
@kernel rounded_then_shifted(x) = begin
    a = Float32.(x .* x)
    y = a .+ 1
end
@testset "a step that converts between float types" begin
    a = [0.1, -2.3, 4.7]
    write! = prepare_into(rounded_then_shifted, a; want = :y)
    @test writes_directly(write!)
    for x in (a, a .+ 1, a), dst in (zeros(Float32, 3), zeros(3))
        @test write!(dst, x) === dst
        @test dst == Float32.(x .* x) .+ 1
    end
    dst = zeros(Float32, 1000)
    x = collect(1.0:1000.0)
    @test kept_bytes(write!, dst, x) == 0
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
# A logarithm in the assigned expression runs ahead of the loop that the rest of it
# joins, here with `z`. The array of that loop is then converted.
@_author_case _author_joined_log(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = x .* x
    p::_Halved = 2 .* x .- log.(x .+ 3)
    y = sum(p) + sum(z)
end
@_author_case _single_joined_log(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = x .* x
    p::Vector{Float32} = 2 .* x .- log.(x .+ 3)
    y = sum(p) + sum(z)
end
# A call of plain names, such as `x + z` or `cumsum(z)`, is written under the declared
# name itself (`p = step`), anything composed under a name of its own first. A sum that
# reads `p` takes the converted entries, and adds them in their type.
@_author_case _author_plus(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 3 .* x
    p::_Halved = x + z
    y = 2 * sum(p) + sum(x)
end
@_author_case _single_plus(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 0.3 .* x
    p::Vector{Float32} = x + z
    y = 2 * sum(p) + sum(x)
end
@_author_case _single_minus(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 0.3 .* x
    p::Vector{Float32} = x - z
    q = p .* 2.0
    y = sum(q) + sum(p)
end
@_author_case _single_negated(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 0.3 .* x
    p::Vector{Float32} = -z
    y = 2 * sum(p) + sum(x)
end
@_author_case _single_matrix(x::Vector{Float64}, A::Matrix{Float64}) = begin
    B = 0.3 .* A
    P::Matrix{Float32} = A + B
    y = sum(P) + sum(A .* A)
end
@_author_case _single_scan(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 0.3 .* x
    p::Vector{Float32} = cumsum(z)
    q = p .* 2
    y = sum(q) + sum(p)
end
@_author_case _single_sort(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 0.3 .* x
    p::Vector{Float32} = sort(z)
    q = p .* 2
    y = sum(q) + sum(p)
end
@_author_case _author_scanned(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::_Halved = cumsum(x)
    q = p .* 2
    y = sum(q) + sum(p)
end
@_author_case _composed_plus(x::Vector{Float64}, A::Matrix{Float64}) = begin
    p::Vector{Float32} = x - 0.3 * x
    y = 2 * sum(p) + sum(x)
end
# These declarations change nothing, so the step and its sum stay one loop.
@_author_case _same_plus(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 3 .* x
    p::Vector{Float64} = x + z
    y = 2 * sum(p) + sum(x)
end
@_author_case _wide_plus(x::Vector{Float64}, A::Matrix{Float64}) = begin
    z = 3 .* x
    p::AbstractVector = x + z
    y = 2 * sum(p) + sum(x)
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
    for kernel in (_author_joined_log, _single_joined_log)
        k = prepare_nonallocating(kernel, first(inputs), A)
        @test count("_joined_run!", string(code_expr(k))) == 2
    end
    # Sums and elementwise steps over an ordinary array join after its conversion.
    for kernel in (_same_plus, _wide_plus, _single_scan)
        k = prepare_nonallocating(kernel, first(inputs), A)
        @test count("_joined_run!", string(code_expr(k))) == 1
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
