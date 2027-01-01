module PrepareIntoTests

using ReactiveKernels
using Test

@kernel step(x, h, g) = begin
    y = x .+ (h / 2) .* g
end
@kernel centered(x) = begin
    y = x .- sum(x)
end
@kernel shifted_by_total(x, g) = begin
    total = sum(g)
    y = x .+ total
end
@kernel keyword_step(x; h = 1) = begin
    y = x .+ h
end
@kernel exponential_step(x, h, g) = begin
    s = exp(h)
    y = x .+ s .* g
end
@kernel shifted_by_zeros(x, n) = begin
    z = zeros(n)
    y = x .+ z
end
@kernel guarded(x, i) = begin
    y = if i == 0
        x
    else
        x .+ x[i]
    end
end
@kernel field_read(record) = begin
    y = record.x
end
const observed = [7., 0., 0.]
read_first(x) = x + observed[1]
@kernel read_before_writing(x) = begin
    y = read_first.(x)
end
@kernel declared_square(x::Vector{Float64}) = begin
    result::Vector{Float64} = x .* x
end
@kernel declared_shift(x, offset) = begin
    result::AbstractArray = x .* x .+ offset
end
@kernel rounded_square(x) = begin
    result::Vector{Float32} = x .* x
end
@kernel rounded_then_shifted(x) = begin
    a = Float32.(x .* x)
    y = a .+ 1
end
@kernel integer_square(x) = begin
    result::Vector{Int} = x .* x
end
@kernel declared_minimum(x, y) = begin
    result::Vector{UInt} = min.(x, y)
end
@kernel declared_read(x) = begin
    result::Vector{Float64} = read_first.(x)
end
@kernel pairwise(x, y) = begin
    result = x .* y
end
@traceable normalize_entries(x) = x ./ sum(x)
@kernel normalized(x) = begin
    y = normalize_entries(x)
end
@kernel normalized_shift(x) = begin
    z = normalize_entries(x)
    y = z .+ x
end

# Only accepts an already evaluated source, which it can retain.
struct KeepsCopy <: AbstractVector{Float64}
    data::Vector{Float64}
    source::Base.RefValue{Vector{Float64}}
end
Base.size(dst::KeepsCopy) = size(dst.data)
function Base.copyto!(dst::KeepsCopy, src::Vector{Float64})
    dst.source[] = src
    copyto!(dst.data, src)
    dst
end

struct Unread <: AbstractVector{Any} end
Base.size(::Unread) = (3,)
Base.getindex(::Unread, i::Int) = error("inactive input was read")

function warm_bytes(f, dst, x, h, g)
    f(dst, x, h, g)
    @allocated f(dst, x, h, g)
end

function check_disjoint_writes(writer, a, b, expected)
    first, second = similar(a), similar(b)
    original = (copy(a), copy(b))
    @test (@inferred writer(first, a)) === first
    saved = copy(first)
    for x in (b, a, b, a)
        call = @timed writer(second, x)
        @test call.bytes == 0
        @test call.value === second
        @test second == expected(x)
    end
    @test (a, b) == original
    @test first == saved == expected(a)
end

@testset "a terminal broadcast respects its declared result" begin
    x = [1., 2.]
    square! = prepare_into(declared_square, x)
    @test writes_directly(square!)
    @test writes_directly(prepare_into(declared_square))
    for n in (0, 2, 1024)
        a = collect(1.0:n)
        check_disjoint_writes(square!, a, a .+ 1, v -> v .* v)
    end
    @test_throws ArgumentError square!(x, x)
    wrong = fill(-1., 3)
    @test_throws DimensionMismatch square!(wrong, x)
    @test wrong == fill(-1., 3)

    offset = fill(0.5f0, 2, 3)
    shift! = prepare_into(declared_shift; bound = (; offset))
    @test writes_directly(prepare_into(declared_shift, similar(offset); bound = (; offset)))
    check_disjoint_writes(shift!, ones(Float32, 2, 3), fill(2f0, 2, 3),
                          v -> v .* v .+ offset)
    @test_throws ArgumentError shift!(offset, copy(offset))

    # A wider destination does not excuse skipping conversion at the local.
    v = [1., 1.1]
    rounded! = prepare_into(prepare(rounded_square))
    @test !writes_directly(prepare_into(rounded_square, v))
    @test writes_directly(prepare_into(rounded_square, Float32.(v)))
    @test rounded!(similar(v), v) == Float32.(v .* v) != v .* v
    dst = fill(-1., 2)
    integer! = prepare_into(integer_square)
    @test_throws InexactError integer!(dst, v)
    @test dst == [-1., -1.]
    @test integer!(dst, [2, 3]) === dst
    @test dst == [4., 9.]
    # A pass may write the same local inside the RHS. The first assignment
    # must still convert, even though the final broadcast would succeed.
    function assign_first(ast)
        body = ast.args[2].args
        name, rhs = body[end-1].args
        store = Expr(:(=), name, Expr(:block, :($name = [0.5]), rhs))
        Expr(:function, ast.args[1], Expr(:block, body[1:end-2]..., store, body[end]))
    end
    passed = prepare(integer_square; passes = (assign_first,))
    @test_throws InexactError passed([2, 3])
    @test_throws InexactError prepare_into(passed)(dst, [2, 3])
    @test dst == [4., 9.]
    integers = fill(-1, 2)
    @test_throws InexactError square!(integers, v)
    @test integers == [-1, -1]

    # Even native min can fail on the second element during promotion.
    unsigned = fill(UInt(9), 2)
    @test_throws InexactError prepare_into(declared_minimum)(unsigned, [1, -1], UInt[2, 2])
    @test unsigned == UInt[9, 9]
    kept = KeepsCopy(similar(x), Ref{Vector{Float64}}())
    @test square!(kept, x) === kept
    @test kept.source[] == kept.data == [1., 4.]
    @test !Base.mightalias(kept.source[], kept.data)
    observed .= (7., 0., 0.)
    input = [1., 2., 3.]
    expected = read_first.(input)
    @test prepare_into(declared_read)(observed, input) == expected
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
    bytes(write!, dst, x) = (write!(dst, x); @allocated write!(dst, x))
    @test bytes(write!, dst, x) == 0
end

@testset "one pass is a property of the whole prepared writer" begin
    x = Vector{Float64}(undef, 5)
    w = prepare_into(pairwise, x, x)
    @test (@inferred writes_directly(w)) === true
    @test writes_directly(prepare_into(pairwise, ComplexF64[], ComplexF64[]))
    @test !writes_directly(prepare_into(pairwise))
    @test !writes_directly(prepare_into(pairwise, 1., 2.))
    @test !writes_directly(prepare_into(normalized, x))
    @test !writes_directly(prepare_into(normalized_shift, x; want = :y))
    @test !writes_directly(prepare_into(shifted_by_total, x, x; want = :y))
    @test !writes_directly(prepare_into(declared_read, x))
    @test !writes_directly(prepare_into(pairwise, Unread(), Unread()))
    a, b = [2., 3.], [-1., 5.]
    @test w(similar(a), a, b) == a .* b
    @test writes_directly(w)
    kw! = prepare_into(keyword_step, a, 2)
    @test writes_directly(kw!)
    @test kw!(similar(a), a; h = 2) == a .+ 2
    # Numbers computed from numbers need no pass. An array of zeros does.
    grow! = prepare_into(exponential_step, a, 0.5, b; want = :y)
    @test writes_directly(grow!)
    @test grow!(similar(a), a, 0.5, b) == a .+ exp(0.5) .* b
    pad! = prepare_into(shifted_by_zeros, a, 2; want = :y)
    @test !writes_directly(pad!)
    @test pad!(similar(a), a, 2) == a
end

@kernel scaled_entry(t, s::Float64) = begin
    a = t[:a]
    y = s .* a[end:-1:1]
    return y
end
first_scaled(set, s) = s .* reverse(first(set))
@kernel scaled_member(set, s::Float64) = begin
    y = first_scaled(set, s)
    return y
end

# Julia 1.14 infers `Core.TypeEgal{T}` where earlier versions infer `Type{T}`. Checks for
# either lost the direct writes above and the reused arrays of `prepare_nonallocating`.
@testset "the type of a known type names it on every Julia version" begin
    named = ReactiveKernels._type_value
    for T in (Float64, Vector{Int}, Vector, Union{Int,Nothing}, Union{})
        @test named(Core.Typeof(T)) === T
        @test named(Type{T}) === T
    end
    @test named(only(Base.return_types(eltype, (Vector{Float64},)))) === Float64
    for X in (Float64, DataType, Type, Type{<:Real}, Any, Union{Type{Int},Type{Float64}}, 1.0)
        @test named(X) === nothing
    end
end

@testset "a destination that a dictionary or a set holds is refused" begin
    for (kernel, port, hold) in (
            (scaled_entry, :t, a -> Dict{Symbol,Vector{Float64}}(:a => a)),
            (scaled_entry, :t, a -> Dict{Symbol,Any}(:a => a)),
            (scaled_entry, :t, a -> IdDict{Any,Any}(:a => a)),
            (scaled_entry, :t, a -> Dict(:a => a, :rows => view(a, 1:2))),
            (scaled_member, :set, a -> Set([a])))
        a = [1.0, 2.0, 3.0]
        held = hold(a)
        bound = NamedTuple{(port,)}((held,))
        for call in (dst -> prepare_into(kernel, held, 2.0)(dst, held, 2.0),
                     dst -> prepare_into(kernel; bound)(dst, 2.0))
            @test call(zeros(3)) == [6.0, 4.0, 2.0]
            @test_throws "destination overlaps an input" call(a)
            @test a == [1.0, 2.0, 3.0]
        end
    end
end

@testset "caller-owned prepared outputs" begin
    x = [1., 2., 4.]
    g = [3., 2., 1.]
    kernel = prepare(step)
    writer = prepare_into(kernel, x, 0.25, g)
    @test writes_directly(writer)
    @test writes_directly(prepare_into(step, x, 0.25; bound = (; g)))
    @test typeof(writer.program.f) === typeof(prepare_into(kernel, zeros(64), 0.5, ones(64)).program.f)
    for n in (0, 1, 5, 8, 16, 64)
        a, b, weights = zeros(n), zeros(n), cos.(1.0:n)
        expected = copy(a)
        for i in 1:9
            h = 0.125 * i
            @test writer(b, a, h, weights) === b
            @test a == expected
            expected = expected .+ (h / 2) .* weights
            @test b == expected
            a, b = b, a
        end
    end
    @test warm_bytes(writer, similar(x), x, 0.125, g) == 0
    # Preparing an existing kernel must preserve passes already applied to it.
    return_x(ast) = Expr(:function, ast.args[1], Expr(:block, :(return x)))
    passed = prepare(step; passes = (return_x,))
    @test !writes_directly(prepare_into(passed, x, 0.25, g))
    @test prepare_into(passed)(similar(x), x, 0.25, g) == passed(x, 0.25, g) == x
    @test_throws ArgumentError writer(x, x, 0.125, g)
    @test_throws ArgumentError writer(g, x, 0.125, g)
    GC.@preserve x begin
        partial = unsafe_wrap(Vector{Float64}, pointer(x, 2), length(x) - 1)
        @test_throws ArgumentError writer(partial, x, 0.125, g)
    end
    @test writer(similar(x), x, 1, g) == kernel(x, 1, g)
    typed = prepare_into(step, x, 0.25, g)
    @test_throws ArgumentError typed(similar(x), x, 1, g)
    wrong = fill(-1., 2)
    @test_throws DimensionMismatch writer(wrong, x, 1., g)
    @test wrong == fill(-1., 2)

    center! = prepare_into(centered)
    store = collect(1.:8.)
    src, dst = view(store, 1:4), view(store, 5:8)
    @test center!(dst, src) === dst
    @test dst == src .- sum(src)
    before = copy(store)
    @test_throws ArgumentError center!(view(store, 3:6), src)
    GC.@preserve store begin
        offset = unsafe_wrap(Vector{Float64}, pointer(store, 3), 6)
        @test_throws ArgumentError center!(view(offset, 1:2:5), view(store, 1:2:5))
    end
    @test store == before
    # Check all conversions before storing any of them.
    integers = fill(9, 2)
    @test_throws InexactError center!(integers, [0.5, 2.])
    @test integers == [9, 9]
    @test center!(integers, [1., 2.]) === integers
    @test integers == [-2,-1]

    for bound! in (prepare_into(step; bound = (; g)),
                   prepare_into(prepare(step; bound = (; g))),
                   prepare_into(plan(step); bound = step.g => g))
        @test bound!(similar(x), x, 0.5) == kernel(x, 0.5, g)
        @test_throws ArgumentError bound!(g, x, 0.5)
        @test g == [3., 2., 1.]
    end
    hoisted! = prepare_into(shifted_by_total; bound = (; g))
    @test hoisted!(similar(x), x) == x .+ sum(g)
    @test_throws ArgumentError hoisted!(g, x)
    source = (; x)
    borrow! = prepare_into(field_read)
    @test borrow!(similar(x), source) == x
    @test_throws ArgumentError borrow!(x, source)
    nested = Any[nothing, g]
    nested[1] = nested
    @test_throws ArgumentError borrow!(g, (; x, nested))
    @test borrow!(similar(x), (; x, nested)) == x
    @test borrow!(similar(x), (; x, inactive = Unread())) == x
    expected = read_first.(x)
    @test prepare_into(read_before_writing)(observed, x) == expected

    kw! = prepare_into(keyword_step)
    @test kw!(similar(x), x) == x .+ 1
    @test kw!(similar(x), x; h = 2) == x .+ 2
    @test_throws ArgumentError kw!(x, x)
    branch! = prepare_into(guarded)
    @test branch!(Float64[], Float64[], 0) == Float64[]
    @test branch!(similar(x), x, 2) == x .+ x[2]
    @test_throws BoundsError branch!(similar(x), x, 4)

    graph = Graph()
    a, b, c = (value!(graph, s, Vector{Float64}) for s in (:a, :b, :c))
    calls = Ref(0)
    add!(graph, a => (b, c), v -> (calls[] += 1; (reverse(v), v)))
    other! = prepare_into(graph; have = (a,), want = (b,))
    @test !writes_directly(other!)
    @test calls[] == 0
    @test other!(similar(x), x) == reverse(x)
    @test calls[] == 1
    @test_throws ArgumentError prepare_into(graph; have = (a,), want = (b,c))
end

end
