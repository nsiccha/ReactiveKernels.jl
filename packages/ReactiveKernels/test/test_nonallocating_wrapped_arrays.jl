module NonallocatingWrappedArrayTests
# The array of an earlier call or cell can be stored in a `Diagonal`, a `Symmetric` or
# an array type of the user (`src/shared_storage.jl`), and the first result of a step
# can be an array of the caller. Neither is a buffer that a later step may fill.
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, LinearAlgebra, Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))
const REV = AutoEnzyme(; mode = Enzyme.Reverse)

struct Reversed{T,V<:AbstractVector{T}} <: AbstractVector{T}
    data::V
end
Base.size(r::Reversed) = size(r.data)
Base.getindex(r::Reversed, i::Int) = r.data[length(r.data) + 1 - i]

@kernel records(u::Vector{Float64}, rows, wrap) = begin
    held = plate(rows, Ref(wrap)) do row, wrap
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        (; total = sum(scaled), scale = wrap(scaled))
    end
end
@testset "records that hold $(wrap)" for (wrap, rows) in (
        (identity, [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]), (Diagonal, [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]),
        (Reversed, [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]]), (LowerTriangular, [[1.0 2.0; 3.0 4.0], [10.0 20.0; 30.0 40.0]]))
    u = [2.0, 1.0]
    k = prepare_nonallocating(records, u, rows, wrap; want = :held)
    for _ in 1:3
        @test [cell.scale for cell in k(u, rows, wrap)] == [wrap(2.0 .* row .+ 1.0) for row in rows]
    end
end

@traceable function turned(x, n)
    v = copy(x)
    for k in 1:n
        v = Reversed(v) .+ 1.0
    end
    v
end
@traceable function mirrored(x, n)
    m = copy(x)
    for k in 1:n
        m = Symmetric(transpose(m)) .+ 1.0
    end
    m
end
@kernel turned_kernel(x::Vector{Float64}, n::Int) = begin
    out = turned(x, n)
end
@kernel mirrored_kernel(x::Matrix{Float64}, n::Int) = begin
    out = mirrored(x, n)
end
@kernel turned_block(x::Vector{Float64}, n::Int) = begin
    out = begin
        v = copy(x)
        for k in 1:n
            v = Reversed(v) .+ 1.0
        end
        v
    end
end
# The carry of a scan.
@kernel turned_scan(x::Vector{Float64}, steps::Vector{Float64}) = begin
    out = scan(steps; init = x) do state, step
        next = Reversed(state) .+ step
        (next, sum(next .* (1:length(next))))
    end
end
@testset "a loop that reads its array in another order" begin
    x, m = [1.0, 2.0, 3.0], [1.0 2.0; 3.0 4.0]
    for spec in (turned_kernel, turned_block), k in (prepare_nonallocating(spec; want = :out),), n in (1, 2, 3, 4, 3)
        @test k(x, n) == (isodd(n) ? reverse(x) : x) .+ n
    end
    k = prepare_nonallocating(mirrored_kernel; want = :out)
    for n in (1, 2, 3, 4, 3)
        @test k(m, n) == [1.0 3.0; 3.0 4.0] .+ n
    end
    k = prepare_nonallocating(turned_scan; want = :out)
    steps = [1.0, 10.0, 100.0]
    for _ in 1:2
        # The states are [4, 3, 2], [12, 13, 14] and [114, 113, 112].
        @test k(x, steps) == [16.0, 80.0, 676.0]
    end
    @test x == [1.0, 2.0, 3.0] && m == [1.0 2.0; 3.0 4.0]
end

# The gradient has fill loops of its own (`_ad_na_materialize_loop!`). After `n` passes each
# function here gives `x` in another order (`once` below, `n` times), plus `n`.
@traceable function viewed(x, n)
    v = copy(x)
    for k in 1:n
        v = view(v, length(v):-1:1) .+ 1.0
    end
    v
end
@traceable function gathered(x, n, p)
    v = copy(x)
    for k in 1:n
        v = v[p] .+ 1.0
    end
    v
end
@traceable function transposed(x, n)
    m = copy(x)
    for k in 1:n
        m = transpose(m) .+ 1.0
    end
    m
end
@traceable reads_all(i, v) = v[length(v) + 1 - i] + 1.0
@traceable function captured(x, n, p)
    v = copy(x)
    for k in 1:n
        v = reads_all.(p, Ref(v))
    end
    v
end
@traceable function gathered_rows(x, n, p)
    m = copy(x)
    for k in 1:n
        m = m[p, :] .+ 1.0
    end
    m
end
@kernel turned_loss(x::Vector{Float64}, w::Vector{Float64}, n::Int, p::Vector{Int}) = begin
    total::Float64 = sum(w .* turned(x, n))
end
@kernel viewed_loss(x::Vector{Float64}, w::Vector{Float64}, n::Int, p::Vector{Int}) = begin
    total::Float64 = sum(w .* viewed(x, n))
end
@kernel gathered_loss(x::Vector{Float64}, w::Vector{Float64}, n::Int, p::Vector{Int}) = begin
    total::Float64 = sum(w .* gathered(x, n, p))
end
@kernel captured_loss(x::Vector{Float64}, w::Vector{Float64}, n::Int, p::Vector{Int}) = begin
    total::Float64 = sum(w .* captured(x, n, p))
end
@kernel rows_loss(x::Matrix{Float64}, w::Matrix{Float64}, n::Int, p::Vector{Int}) = begin
    total::Float64 = sum(w .* gathered_rows(x, n, p))
end
@kernel transposed_loss(x::Matrix{Float64}, w::Matrix{Float64}, n::Int, p::Vector{Int}) = begin
    total::Float64 = sum(w .* transposed(x, n))
end
# Where such a step makes its new array in one pass and fills the old one in another, registered
# Enzyme 0.13.233 and 0.13.234 give a wrong value and gradient on Julia 1.12, also without
# ReactiveKernels: they lose the pass that makes a new array. The repair on Enzyme's `dogfood`
# line is `noinline_replaced_calls`.
const REQUIRES_NEW_ARRAY = (turned_loss, viewed_loss, gathered_loss, transposed_loss)
@testset "the gradient of a loop that reads its array in another order: $(name)" for (name, spec, p, once) in (
        ("an array type of the user", turned_loss, [1, 2, 3], reverse), ("a view", viewed_loss, [1, 2, 3], reverse),
        ("a gather", gathered_loss, [2, 3, 1], x -> x[[2, 3, 1]]), ("a whole array in each cell", captured_loss, [1, 2, 3], reverse),
        ("rows of a matrix", rows_loss, [2, 1], x -> x[[2, 1], :]), ("a transpose", transposed_loss, [1, 2, 3], permutedims))
    x, w = spec in (transposed_loss, rows_loss) ? ([1.0 2.0; 3.0 5.0], [0.5 -1.0; 2.0 0.25]) : ([1.0, 2.0, 3.5], [0.5, -1.0, 2.0])
    after(x, n) = foldl((x, _) -> once(x), 1:n; init = x)
    # What `x` gets back for `w`: the same way, three or two times round.
    back(w, n) = after(w, spec === gathered_loss ? 2n : n)
    program = prepare_nonallocating(prepare(spec; want = :total), x, w, 2, p)
    reason = spec in (turned_loss, gathered_loss) ? :whole : :shared
    if (NEW_ARRAY_REFUSED || NEW_ARRAY_REPAIRED) && spec in REQUIRES_NEW_ARRAY
        for n in (2, 3)
            reference = (sum(w .* (after(x, n) .+ n)), back(w, n))
            fresh = prepare_nonallocating(prepare(spec; want = :total), x, w, 2, p)
            check_new_array_pushforward(fresh, :x, (x, w, 2, p), (x, w, n, p),
                                        reference, size(x), size(x), reason)
        end
    end
    for (active, slope) in ((:x, n -> back(w, n)), (:w, n -> after(x, n) .+ n))
        ad, gradient = prepare_ad(program, REV, x, w, 2, p; active), zero(x)
        for n in (2, 1, 3, 4, 2)
            if NEW_ARRAY_REFUSED && active === :x && n > 1 && spec in REQUIRES_NEW_ARRAY
                check_new_array_refusal(() -> ad_value_and_gradient!(ad, gradient, x, w, n, p),
                                        size(x), size(x), reason)
            else
                value, = ad_value_and_gradient!(ad, gradient, x, w, n, p)
                @test value ≈ sum(w .* (after(x, n) .+ n)) && gradient ≈ slope(n)
            end
        end
    end
end

# The fill takes any broadcast, also one that reads the whole array through something that is
# no array itself. The kernels above are right without that question, so it is asked directly.
@testset "the gradient's fill and an array that a broadcast reads whole: $(name)" for (name, reads) in (
        ("a `Ref`", v -> Base.broadcasted(reads_all, [1, 2, 3], Ref(v))),
        ("a tuple", v -> Base.broadcasted(+, Base.broadcasted(getindex, (v,), [3, 2, 1]), 1.0)),
        ("a closure", v -> Base.broadcasted(i -> reads_all(i, v), [1, 2, 3])))
    v = [1.0, 2.0, 3.5]
    @test ReactiveKernels._ad_na_materialize_loop!(Ref(v), reads(v)) == [4.5, 3.0, 2.0]
    @test v == [1.0, 2.0, 3.5]
    # An entry read where it is written needs no new array.
    @test ReactiveKernels._ad_na_materialize_loop!(Ref(v), Base.broadcasted(+, v, 1.0)) === v == [2.0, 3.0, 4.5]
end

# Pure methods that return their argument, or the array that it stores.
struct Identity <: AbstractMatrix{Float64}
    n::Int
end
Base.size(E::Identity) = (E.n, E.n)
Base.getindex(::Identity, i::Int, j::Int) = i == j ? 1.0 : 0.0
Base.:*(::Identity, x::Vector{Float64}) = x
struct Window <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(w::Window) = size(w.data)
Base.getindex(w::Window, i::Int) = w.data[i]
Base.getindex(w::Window, r::UnitRange{Int}) = view(w.data, r)
struct Ordered <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(o::Ordered) = size(o.data)
Base.getindex(o::Ordered, i::Int) = o.data[i]
Base.sort(o::Ordered) = o.data

@kernel product(A, x) = begin
    y = A * x
end
@kernel window(w, r) = begin
    y = w[r]
end
@kernel ordered(v) = begin
    y = sort(v)
end
@testset "a first result that is the caller's array: $(name)" for (name, spec, arguments) in (
        ("a product", product, x -> (Identity(length(x)), x)),
        ("a range of entries", window, x -> (Window(x), 1:length(x))),
        ("an order", ordered, x -> (Ordered(x),)))
    numbers = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]
    inputs = deepcopy(numbers)
    k = prepare_nonallocating(spec, arguments([1.0, 2.0, 3.0])...; want = :y)
    for (x, expected) in zip(inputs, numbers)
        @test k(arguments(x)...) == expected
    end
    @test inputs == numbers
end
@testset "a plain product keeps its buffer" begin
    A, x, z = [1.0 2.0; 3.0 4.0], [1.0, 1.0], [2.0, 0.0]
    k = prepare_nonallocating(product, A, x; want = :y)
    kept = k(A, x)
    @test k(A, z) === kept && kept == [2.0, 6.0]
    repeated(k, A, x) = (k(A, x); k(A, x); @allocated k(A, x))
    @test repeated(k, A, x) == 0
end
@testset "a state's slot is no array of the caller" begin
    g = Graph()
    A, x, y = value!(g, :A, Identity), value!(g, :x, Vector{Float64}), value!(g, :y, Vector{Float64})
    add!(g; inputs = (A, x), outputs = y, op = *)
    first_x = [1.0, 2.0, 3.0]
    state = prepare_reactive_nonallocating(g; have = (A, x), want = (y,))(Identity(3), first_x)
    @test get!(state, y) == [1.0, 2.0, 3.0]
    set!(state, x, [4.0, 5.0, 6.0])
    @test get!(state, y) == [4.0, 5.0, 6.0] && first_x == [1.0, 2.0, 3.0]
end

@kernel pulled(w::AbstractVector{Float64}, x::Vector{Float64}) = begin
    y::Vector{Float64} = w .* x
    return y
end
@kernel pulled_product(D::AbstractMatrix{Float64}, x::Vector{Float64}) = begin
    y::Vector{Float64} = D * x
    return y
end
@testset "a borrowed value or a destination inside an argument" begin
    w, x, s = [2.0, 3.0, 5.0, 7.0], [1.0, 10.0, 100.0, 1000.0], [1.0, 0.5, 2.0, -1.0]
    pullback(spec, w) = prepare_ad_pullback(prepare_nonallocating(prepare(spec; want = :y), w, x), REV, s, w, x; active = :x)
    # The pullback of `y = w .* x` for the seed `s` is `w .* s`.
    p = pullback(pulled, Reversed(copy(w)))
    borrowed, _ = ad_value_and_pullback(p, s, Reversed(copy(w)), x)
    entries = reverse(borrowed)
    value, cotangent = ad_value_and_pullback(p, s, Reversed(borrowed), x)
    @test value == entries .* x && cotangent == entries .* s
    d = copy(w)
    value, cotangent = ad_value_and_pullback!(pullback(pulled_product, Diagonal(copy(w))), d, s, Diagonal(d), x)
    @test value == w .* x && cotangent == w .* s
end
end
