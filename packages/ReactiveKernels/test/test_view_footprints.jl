module ViewFootprintTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# Constructing a view reads no entries of its parent: a footprint reports the
# parent positions the view's readers read. A typed local that converts the
# view copies it, which reads every viewed position.
struct ReadVector{T} <: AbstractVector{T}
    data::Vector{T}
    reads::Vector{Int}
end
ReadVector(data::Vector) = ReadVector(data, Int[])
Base.size(x::ReadVector) = size(x.data)
Base.IndexStyle(::Type{<:ReadVector}) = IndexLinear()
Base.getindex(x::ReadVector, i::Int) = (push!(x.reads, i); x.data[i])

# A generated port can start with ## without having a gensym counter.
@kernel transformed(u::AbstractVector{Float64}, rows::Vector{Int}, var"##transform") = begin
    z = view(u, 1:3)
    terms = plate(rows) do i
        var"##transform"(z[i])
    end
    return terms
end
shift(x) = x + 0.25
shift_by(c) = x -> x + c

@testset "a callable input keeps the cell's indexed read" begin
    RK = ReactiveKernels
    port = Symbol("##transform")
    numbered = Symbol("##transform#2")
    # A canonical counter can coincide with a different input's spelling.
    @test RK._spelled_parameter_names([numbered, Symbol("##transform#3")],
        Set([:transform, port, numbered]), ((name = port,), (name = numbered,))) == [port, numbered]
    spec = plate_cell(transformed, :terms; index = :t, locality = :error)
    have = (:u, :rows, port, :t)
    u, rows = [1.0, -2.0, 4.0], [3, 1, 3, 2]
    for fn in (shift, shift_by(0.5), shift_by(-0.25))
        bound = (; rows, var"##transform" = fn)
        q = prepare(spec; have, want = :terms_cell, bound, exemplars = (u, 1))
        fp = partition_footprint_kernel(q)
        @test only(e.reason for e in partition_locality(q) if e.value === :z) === :read_at_rows
        for t in eachindex(rows)
            @test q(u, t) == fn(u[rows[t]])
            @test Base.invokelatest(fp, u, t).u == [rows[t]]
        end
        cell = only(r for r in q.plan.recipes if r.op isa RK._AuthoredPlateCellOp)
        r = only(cell.op.plate.kernel.plan.recipes)
        @test RK.kernel_sourceop_form(r.op) === :portcall
        @test first(RK._recipe_source_names(r)) === port
        @test RK._native_callee_shadowed(port, RK._lane_source_closure(r)[2])
        @test RK._inline_source_form(r, [:f, :v, :i], 1) !== nothing
        ad = prepare_ad(q, AutoEnzyme(; mode = Enzyme.Reverse), u, 1; active = :u)
        value, gradient = ad_value_and_gradient(ad, u, 1)
        @test value == fn(u[3])
        @test gradient == [0.0, 0.0, 1.0]
    end
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 1
    sizes = map((1, 100)) do n
        bound = (; rows = repeat(rows, n), var"##transform" = shift)
        q = prepare(spec; have, want = :terms_cell, bound, exemplars = (u, 1))
        fp = partition_footprint_kernel(q)
        @test Base.invokelatest(fp, -u, length(bound.rows)).u == [2]
        nodes(code_expr(fp))
    end
    @test sizes[1] == sizes[2]
end

# The live parameter shadows a global function that ignores its first argument.
ignore_view(v, x) = 2x
read_view(v, x) = sum(v) + x
@kernel view_call(u::AbstractVector{Float64}, indices::Vector{Vector{Int}}, ignore_view) = begin
    terms = plate(indices) do ix
        v = view(u, ix)
        ignore_view(v, u[1])
    end
    return terms
end

@testset "only a proven unused view drops out of a port call" begin
    u, indices = [2.0, -1.0, 3.0], [[3, 2, 3], Int[], [2]]
    spec = plate_cell(view_call, :terms; index = :t, locality = :error)
    have = (:u, :indices, :ignore_view, :t)
    live = prepare(spec; have, want = :terms_cell, bound = (; indices))
    for fn in (ignore_view, read_view)
        q = prepare(spec; have, want = :terms_cell, bound = (; indices, ignore_view = fn))
        for (t, ix) in pairs(indices)
            tracked = ReadVector(u)
            @test q(tracked, t) == live(u, fn, t) == fn(view(u, ix), u[1])
            @test partition_footprint(q, u, t).u == sort!(unique(tracked.reads))
            @test partition_footprint(live, u, fn, t).u == sort!(unique([1; ix]))
        end
    end
end

ignore_block(block) = 0.0
@kernel ignored(u::AbstractVector{Float64}, ranges::Vector{UnitRange{Int}},
                ks::Vector{Int}) = begin
    terms = plate(ks) do k
        block = view(u, ranges[k])
        return ignore_block(block)
    end
    return terms
end

# The leading arguments of a keyword/vararg wrapper are packed into a tuple
# before the call. Even when the endpoint ignores the block, computing the
# last argument still reads u[1].
@inline forward(fs::Tuple, block, shape, k::Int, args::Vararg{Any,N}; kwargs...) where {N} =
    last(fs)(block, shape, args...; kwargs...)
constant_endpoint(block, shape, args...) = 0.0
eager_endpoint(block, shape, scale) = (block[1]; 0.0)
copy_endpoint(block, shape, scale) = ignore_block(copy(block))
branch_endpoint(block, shape, scale) = scale > 0 ? 0.0 : sum(block)
dispatch_endpoint(block, shape, scale) = 0.0
dispatch_endpoint(block::SubArray, shape, scale) = sum(block)
@kernel forwarded(u::AbstractVector{Float64}, ranges::Vector{UnitRange{Int}},
                  ks::Vector{Int}, fs::Tuple) = begin
    terms = plate(ks) do k
        shape = ranges[k]
        block = view(u, shape)
        scale = u[1]
        return forward(fs, block, shape, k, scale)
    end
    return terms
end

@testset "an unused view contributes no cell reads" begin
    ranges = [2:2, 3:4, 5:7, 8:7]
    ks = collect(eachindex(ranges))
    u = collect(1.0:7.0)
    spec = plate_cell(ignored, :terms; index = :t, locality = :error)
    have = (:u, :ranges, :ks, :t)
    for bound in (NamedTuple(), (; ranges, ks))
        q = prepare(spec; have, want = :terms_cell, bound)
        fp = partition_footprint_kernel(q)
        for k in ks
            args = isempty(bound) ? (ranges, ks, k) : (k,)
            tracked = ReadVector(u)
            @test q(tracked, args...) == 0.0
            @test isempty(tracked.reads)
            @test Base.invokelatest(fp, u, args...).u == Int[]
            @test partition_footprint(q, u, args...).t === :whole
        end
    end
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 1
    sizes = map((1, 100)) do n
        data = (; ranges = repeat(ranges, n), ks = repeat(ks, n))
        q = prepare(spec; have, want = :terms_cell, bound = data)
        fp = partition_footprint_kernel(q)
        @test isempty(Base.invokelatest(fp, u, length(data.ks) - 1).u)
        nodes(code_expr(fp))
    end
    @test sizes[1] == sizes[2]

    spec = plate_cell(forwarded, :terms; index = :t, locality = :error)
    for endpoint in (constant_endpoint, eager_endpoint, copy_endpoint, branch_endpoint,
                     dispatch_endpoint)
        q = prepare(spec; have = (:u, :ranges, :ks, :fs, :t), want = :terms_cell,
                    bound = (; ranges, ks, fs = (identity, endpoint)))
        tracked = ReadVector(u)
        @test q(tracked, 3) == (endpoint === dispatch_endpoint ? sum(u[5:7]) : 0.0)
        support = partition_footprint(q, u, 3).u
        @test support == (endpoint === constant_endpoint ? [1] : [1, 5, 6, 7])
        @test issubset(tracked.reads, support)
        if endpoint === constant_endpoint
            @test tracked.reads == [1]
            ad = prepare_ad(q, AutoEnzyme(; mode = Enzyme.Reverse), u, 3; active = :u)
            value, gradient = ad_value_and_gradient(ad, u, 3)
            @test iszero(value)
            @test all(iszero, gradient)
        elseif endpoint === branch_endpoint
            @test q(-u, 3) == -sum(u[5:7])
            @test partition_footprint(q, -u, 3).u == support
        end
    end
    # One footprint must cover both possible endpoint methods at run time.
    q = prepare(spec; have = (:u, :ranges, :ks, :fs, :t), want = :terms_cell,
                bound = (; ranges, ks))
    fp = partition_footprint_kernel(q)
    for endpoint in (constant_endpoint, dispatch_endpoint)
        @test Base.invokelatest(fp, u, (identity, endpoint), 3).u == [1, 5, 6, 7]
    end
end

# Each cell reads selected entries of its own block of a packed vector.
@kernel selected(u::AbstractVector{Float64}, ranges::Vector{UnitRange{Int}},
                 ks::Vector{Int}, picks::Vector{Vector{Int}},
                 y::Vector{Vector{Float64}}) = begin
    packed = view(u, 1:length(u))
    terms = plate(ks, picks, y) do k, p, yk
        block = view(packed, ranges[k])
        m = block[p]
        return -sum(abs2, yk .- m) / 2
    end
    return terms
end
# The same cells through an opaque reader of the whole block.
@kernel coupled(u::AbstractVector{Float64}, ranges::Vector{UnitRange{Int}},
                ks::Vector{Int}, picks::Vector{Vector{Int}},
                y::Vector{Vector{Float64}}) = begin
    packed = view(u, 1:length(u))
    terms = plate(ks, picks, y) do k, p, yk
        block = view(packed, ranges[k])
        m = cumsum(block)[p]
        return -sum(abs2, yk .- m) / 2
    end
    return terms
end

# Weighted gathers inside one compound expression read the gathered entries.
@kernel weighted(u::AbstractVector{Float64}, ranges::Vector{UnitRange{Int}},
                 ks::Vector{Int}, picks::Vector{Vector{Int}},
                 y::Vector{Vector{Float64}}) = begin
    packed = view(u, 1:length(u))
    terms = plate(ks, picks, y) do k, p, yk
        block = view(packed, ranges[k])
        m = 0.5 .* block[p] .+ block[p] .^ 2
        return -sum(abs2, yk .- m) / 2
    end
    return terms
end

const HAVE = (:u, :ranges, :ks, :picks, :y, :t)

# Scalar generator sums keep their visible parameter gathers, including a
# data-only domain/index helper and a captured source without an inner view.
read_slots(a, r) = eachindex(a[r])
read_coordinate(a, r, j) = a[r][j]
@kernel generator_capture(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        sum(u[read_coordinate(a, r, j)]^2 for j in read_slots(a, r); init = 0.0)
    end
end
@kernel generator_view(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        field = view(u, 2:(length(u) - 1))
        sum(field[a[r][j]]^2 for j in 1:length(a[r]); init = 0.0)
    end
end
@kernel generator_nested(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        sum(sum(sum(u[[a[r][j], a[r][j]]].^2) for k in 1:2; init = 0.0)
            for j in read_slots(a, r) if a[r][j] > 0; init = 0.0)
    end
end
@kernel generator_producer(u::AbstractVector{Float64}, a::Vector{Vector{Int}},
                           picks::Vector{Int}) = begin
    rows = eachindex(a)
    field = view(u, 2:(length(u) - 1))
    values = plate(rows) do r
        sum(field[read_coordinate(a, r, j)]^2 for j in read_slots(a, r); init = 0.0)
    end
    terms = plate(picks) do p
        exp(values[p])
    end
end
@kernel generator_copy(u::AbstractVector{Float64}, a::Vector{Vector{Int}},
                       picks::Vector{Int}) = begin
    rows = eachindex(a)
    field = u[2:9]
    values = plate(rows) do r
        sum(field[read_coordinate(a, r, j)]^2 for j in read_slots(a, r); init = 0.0)
    end
    terms = plate(picks) do p
        exp(values[p])
    end
end
@kernel generator_copy_lanes(u::AbstractVector{Float64}, a::Vector{Vector{Int}},
                             picks::Vector{Int}) = begin
    rows = eachindex(a)
    field = u[2:9]
    scales = exp.(u[1:3])
    values = plate(rows, scales) do r, scale
        scale * sum(field[read_coordinate(a, r, j)]^2 for j in read_slots(a, r); init = 0.0)
    end
    terms = plate(picks) do p
        exp(values[p])
    end
end
# Short-circuit consumers and parameter-dependent indices keep a conservative
# footprint. Evaluating the generator's unconsumed tail would throw.
@kernel generator_short(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        first(u[j] for j in (a[r][1], 100))
    end
end
@kernel generator_dependent(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        sum(u[clamp(round(Int, u[1]), 1, length(u))] for j in a[r]; init = 0.0)
    end
end
@kernel generator_lazy(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        sum(j > 0 ? u[j] : u[100] for j in a[r]; init = 0.0)
    end
end
@kernel capture_lazy(u::AbstractVector{Float64}, a::Vector{Vector{Int}}) = begin
    rows = eachindex(a)
    terms = plate(rows) do r
        exp(r > 0 ? u[a[r][1]] : u[100])
    end
end
@kernel generator_shadow(u::AbstractVector{Float64}, Int::Vector{Vector{Int64}}) = begin
    rows = eachindex(Int)
    terms = plate(rows) do r
        sum(u[Int[r][j]]^2 for j in eachindex(Int[r]); init = 0.0)
    end
end

@testset "scalar generator footprints" begin
    u = collect(0.1:0.1:1.0)
    a = [[3, 1, 3], Int[], [2, 4]]
    saved = deepcopy((u, a))
    for (k, offset, scale) in ((generator_capture, 0, 1),
                              (generator_view, 1, 1), (generator_nested, 0, 4))
        spec = plate_cell(k, :terms; index = :t, locality = :error)
        query = prepare(spec; have = (:u, :a, :rows, :t), want = :terms_cell)
        bound = prepare(spec; have = (:u, :a, :t), want = :terms_cell, bound = (; a))
        ad = prepare_ad(bound, AutoEnzyme(; mode = Enzyme.Reverse), u, 1; active = :u)
        for t in eachindex(a)
            positions = a[t] .+ offset
            expected = scale * sum(abs2, u[positions]; init = 0.0)
            tracked = ReadVector(copy(u))
            @test query(tracked, a, eachindex(a), t) ≈ expected
            reads = sort!(unique(positions))
            @test sort!(unique(tracked.reads)) == reads
            @test partition_footprint(query, u, a, eachindex(a), t).u == reads
            @test partition_footprint(bound, u, t).u == reads
            value, gradient = ad_value_and_gradient(ad, u, t)
            expected_gradient = zeros(length(u))
            for i in positions
                expected_gradient[i] += 2scale * u[i]
            end
            @test value ≈ expected
            @test gradient ≈ expected_gradient
        end
    end
    for k in (generator_short, generator_dependent, generator_lazy, capture_lazy)
        spec = plate_cell(k, :terms; index = :t, locality = :error)
        query = prepare(spec; have = (:u, :a, :t), want = :terms_cell, bound = (; a))
        tracked = ReadVector(copy(u))
        @test isfinite(query(tracked, 1))
        @test partition_footprint(query, u, 1).u === :whole
    end
    filtered = prepare(plate_cell(generator_nested, :terms; index = :t, locality = :error);
        have = (:u, :a, :t), want = :terms_cell, bound = (; a = [[0, 3, 0, 1]]))
    @test filtered(u, 1) ≈ 4sum(abs2, u[[3, 1]])
    @test partition_footprint(filtered, u, 1).u == [1, 3]
    shadow = prepare(plate_cell(generator_shadow, :terms; index = :t, locality = :error);
        have = (:u, :Int, :t), want = :terms_cell, bound = (; Int = a))
    @test shadow(u, 1) ≈ sum(abs2, u[a[1]])
    @test partition_footprint(shadow, u, 1).u == [1, 3]
    @test (u, a) == saved
end

@testset "generator reads through a producer plate" begin
    u = collect(0.1:0.1:1.0)
    a, picks = [[3, 1, 3], Int[], [2, 4]], [3, 1, 3, 2]
    saved = deepcopy((u, a, picks))
    for kernel in (generator_producer, generator_copy)
        spec = plate_cell(kernel, :terms; index = :t, locality = :error)
        query = prepare(spec; have = (:u, :a, :picks, :t), want = :terms_cell,
            bound = (; a, picks))
        ad = prepare_ad(query, AutoEnzyme(; mode = Enzyme.Reverse), u, 1; active = :u)
        for t in eachindex(picks)
            positions = a[picks[t]] .+ 1
            expected = exp(sum(abs2, u[positions]; init = 0.0))
            tracked = ReadVector(copy(u))
            @test query(tracked, t) ≈ expected
            reads = sort!(unique(positions))
            @test sort!(unique(tracked.reads)) == reads
            @test partition_footprint(query, u, t).u == reads
            value, gradient = ad_value_and_gradient(ad, u, t)
            expected_gradient = zeros(length(u))
            for i in positions
                expected_gradient[i] += 2u[i] * expected
            end
            @test value ≈ expected
            @test gradient ≈ expected_gradient
        end
    end
    query = prepare(plate_cell(generator_copy_lanes, :terms; index = :t, locality = :error);
        have = (:u, :a, :picks, :t), want = :terms_cell, bound = (; a, picks))
    ad = prepare_ad(query, AutoEnzyme(; mode = Enzyme.Reverse), u, 1; active = :u)
    for t in eachindex(picks)
        r = picks[t]
        positions = a[r] .+ 1
        square = sum(abs2, u[positions]; init = 0.0)
        expected = exp(exp(u[r]) * square)
        tracked = ReadVector(copy(u))
        @test query(tracked, t) ≈ expected
        reads = sort!(unique([positions; r]))
        @test sort!(unique(tracked.reads)) == reads
        @test partition_footprint(query, u, t).u == reads
        value, gradient = ad_value_and_gradient(ad, u, t)
        expected_gradient = zeros(length(u))
        expected_gradient[r] += expected * exp(u[r]) * square
        for i in positions
            expected_gradient[i] += 2u[i] * expected * exp(u[r])
        end
        @test value ≈ expected
        @test gradient ≈ expected_gradient
    end
    @test (u, a, picks) == saved
end

# The same reads through functions passed as `bindings` of `kernel_from_expr`.
# A binding hides the test module's function of its name.
offset_coordinate(k) = (a, r, j) -> a[r][j] + k
# Read every entry of the field, unlike Base's functions of the bound names.
reading_length(x) = (sum(x); 4)
first_only(terms; init) = isempty(terms) ? init : init + first(terms)
const SUM_SQUARES =
    :(sum(field[read_coordinate(a, r, j)]^2 for j in read_slots(a, r); init = 0.0))
function bound_producer(bindings, cell = SUM_SQUARES; field = :(u[2:9]))
    source = :(bound_producer(u::AbstractVector{Float64}, a::Vector{Vector{Int}},
                              picks::Vector{Int}) = begin
        rows = eachindex(a)
        field = $field
        values = plate(rows) do r
            $cell
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end)
    kernel_from_expr(source; mod = @__MODULE__, bindings)
end
bound_query(kernel, bound) = prepare(plate_cell(kernel, :terms; index = :t, locality = :error);
    have = (:u, :a, :picks, :t), want = :terms_cell, bound)

@testset "generator reads through bound helpers" begin
    u = collect(0.1:0.1:1.0)
    a, picks = [[3, 1, 3], Int[], [2, 4]], [3, 1, 3, 2]
    saved = deepcopy((u, a, picks))
    both = (; read_slots, read_coordinate)
    # The last two have one type and hold different values.
    for (bindings, offset, differentiate) in (((; read_slots), 0, false),
            ((; read_coordinate), 0, false), (both, 0, true),
            ((; read_slots, read_coordinate = offset_coordinate(1)), 1, false),
            ((; read_slots, read_coordinate = offset_coordinate(4)), 4, true))
        for field in (:(u[2:9]), :(view(u, 2:9)))
            query = bound_query(bound_producer(bindings; field), (; a, picks))
            ad = differentiate && field == :(u[2:9]) ?
                prepare_ad(query, AutoEnzyme(; mode = Enzyme.Reverse), u, 1; active = :u) : nothing
            for t in eachindex(picks)
                positions = a[picks[t]] .+ (1 + offset)
                expected = exp(sum(abs2, u[positions]; init = 0.0))
                tracked = ReadVector(copy(u))
                @test query(tracked, t) ≈ expected
                reads = sort!(unique(positions))
                @test sort!(unique(tracked.reads)) == reads
                @test partition_footprint(query, u, t).u == reads
                ad === nothing && continue
                value, gradient = ad_value_and_gradient(ad, u, t)
                expected_gradient = zeros(length(u))
                for i in positions
                    expected_gradient[i] += 2u[i] * expected
                end
                @test value ≈ expected
                @test gradient ≈ expected_gradient
            end
        end
    end
    # Functions that only the bindings name, an index into bound data, and
    # `end` and `begin` of the field itself.
    @test !isdefined(@__MODULE__, :own_slots) && !isdefined(@__MODULE__, :own_coordinate)
    for (bindings, cell, positions) in (
            ((; own_slots = read_slots, own_coordinate = offset_coordinate(1)),
             :(sum(field[own_coordinate(a, r, j)]^2 for j in own_slots(a, r); init = 0.0)), [4, 6]),
            ((; table = a), :(sum(field[table[r][j]] for j in eachindex(table[r]); init = 0.0)), [3, 5]),
            ((; scale = abs2), :(sum(scale(field[end - j]) for j in 1:r; init = 0.0)), [6, 7, 8]),
            ((; scale = abs2), :(sum(scale(field[begin + j]) for j in 1:r; init = 0.0)), [3, 4, 5]),
            ((; back = j -> j - 1), :(sum(field[back(end - j)] for j in 1:r; init = 0.0)), [5, 6, 7]),
            ((;), :(sum(field[end - j]^2 for j in 1:r; init = 0.0)), [6, 7, 8]),
            ((;), :(exp(field[end - r])), [6]))
        kernel = bound_producer(bindings, cell)
        query = bound_query(kernel, (; a, picks))
        full = prepare(kernel; have = (:u, :a, :picks), want = :terms)
        tracked = ReadVector(copy(u))
        @test query(tracked, 1) == full(u, a, picks)[1]
        @test sort!(unique(tracked.reads)) == positions
        @test partition_footprint(query, u, 1).u == positions
    end
    # Reads that depend on `u`, are lazy or take the whole field stay whole.
    # So do those of a bound function that has the name of one of Base's.
    for (bindings, cell) in (
            (both, :(sum((j > 0 ? field[read_coordinate(a, r, j)] : field[100])
                         for j in read_slots(a, r); init = 0.0))),
            ((; pick = x -> 2), :(sum(field[pick(field[1])] for j in a[r]; init = 0.0))),
            ((; total = sum), :(sum(field[j] for j in a[r]; init = 0.0) + total(field))),
            ((; length = reading_length), :(sum(field[length(field) - j] for j in 1:r; init = 0.0))),
            ((; sum = first_only), :(sum(field[j]^2 for j in a[r]; init = 0.0))),
            ((; getindex = (x, i) -> x[i] + x[1]), :(exp(getindex(field, r)))))
        kernel = bound_producer(bindings, cell)
        query = bound_query(kernel, (; a, picks))
        full = prepare(kernel; have = (:u, :a, :picks), want = :terms)
        @test query(u, 1) == full(u, a, [3])[1]
        @test partition_footprint(query, u, 1).u == 2:9
    end
    # A read outside the field fails, as it does with the module's function.
    outside = bound_query(bound_producer((; read_coordinate = offset_coordinate(6))), (; a, picks))
    @test_throws BoundsError outside(u, 1)
    @test (u, a, picks) == saved
end

@testset "a bound helper's program does not grow with the data" begin
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 1
    u = collect(0.1:0.1:1.0)
    kernel = bound_producer((; read_slots, read_coordinate = offset_coordinate(1)))
    sizes = map((1, 200)) do n
        query = bound_query(kernel, (; a = repeat([[3, 1, 3], [2, 4]], n), picks = [2n, 1]))
        @test query(u, 1) ≈ exp(sum(abs2, u[[4, 6]]))
        footprint = partition_footprint_kernel(query)
        @test Base.invokelatest(footprint, u, 1).u == [4, 6]
        (nodes(code_expr(query)), nodes(code_expr(footprint)))
    end
    @test first(sizes) == last(sizes)
end

function cases()
    ((; ranges = [1:3, 4:5], picks = [[1], Int[]]),
     (; ranges = [1:3, 4:5, 6:5], picks = [[3, 1], [2], Int[]]),
     (; ranges = [1:4, 5:5], picks = [[2, 2, 4], [1]]))
end

reference(kind, u, d, t) = begin
    block = u[d.ranges[t]]
    values = kind === :coupled ? cumsum(block) : block
    m = values[d.picks[t]]
    kind === :weighted && (m = 0.5 .* m .+ m .^ 2)
    -sum(abs2, fill(0.1, length(d.picks[t])) .- m; init = 0.0) / 2
end

# A producer's body may also be one call of a function, or one inner plate.
called(a, t) = a * t
@kernel plain_call(x::Vector{Float64}, s::Float64, picks::Vector{Int}) = begin
    values = plate(x, Ref(s)) do a, t
        called(a, t)
    end
    entries = plate(picks) do p
        exp(values[p])
    end
end
@kernel inner_plate(x::Vector{Float64}, s::Float64, picks::Vector{Int}) = begin
    scaled = s .* x
    values = plate(x) do a
        plate(scaled) do b
            a * b
        end
    end
    entries = plate(picks) do p
        sum(values[p])
    end
end
@testset "reads through a producer of one call or one inner plate" begin
    x, s, picks = [0.1, 0.2, 0.3], 2.0, [2, 3, 1]
    for (kernel, value, reads) in ((plain_call, i -> exp(2x[i]), i -> [i]),
                                   (inner_plate, i -> x[i] * 2sum(x), i -> :whole)),
        locality in (:ignore, :error)

        spec = plate_cell(kernel, :entries; index = :row, name = :selected, locality)
        cell = prepare(spec; have = (:x, :s, :picks, :row), want = :selected, bound = (; picks))
        for row in 1:3
            @test cell(x, s, row) ≈ value(picks[row])
            @test partition_footprint(cell, x, s, row).x == reads(picks[row])
        end
    end
end

# Cells that call functions passed in `bindings`. 0.2.411 refused them, failed
# in a call, or read more of the arrays that hold their indices.
near(k, j) = mod1(k + j, 4)
nearest(z) = clamp(round(Int, z), 1, 4)
passed_cell(source, have; bound, locality = :error, bindings = (; near, nearest)) = prepare(
    plate_cell(kernel_from_expr(source; mod = @__MODULE__, bindings), :terms; index = :t, locality);
    have = (have..., keys(bound)..., :t), want = :terms_cell, bound)
@testset "cells that call passed functions" begin
    u, rows, picks = [0.1, 0.2, 0.3, 0.4], [1, 2, 3], [2, 1, 3]
    # An array read only to find an index is read, and computed, at the cell's row.
    found = passed_cell(:(found(u::Vector{Float64}, w::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
        values = plate(rows) do r
            u[near(w[r], 1)] + u[near(w[r], 2)]
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end), (:u, :w); bound = (; rows, picks))
    @test found(u, [1, 2, 3], 1) ≈ exp(u[3] + u[4])
    @test partition_footprint(found, u, [1, 2, 3], 1).w == [2]
    made = passed_cell(:(made(z::Vector{Float64}, table::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
        x = plate(z) do a
            sqrt(a)
        end
        values = plate(rows) do r
            2 * table[nearest(x[r])]
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end), (:z,); bound = (; table = u, rows, picks))
    @test made([1.0, 4.0, -9.0], 1) ≈ exp(2u[2])
    @test partition_footprint(made, [1.0, 4.0, -9.0], 1).z == [2]
    # An array without a row form, which the cell reads whole.
    summed = passed_cell(:(summed(u::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
        field = cumsum(u)
        values = plate(rows) do r
            sum(field[near(r, j)] for j in 1:2; init = 0.0)
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end), (:u,); bound = (; rows, picks))
    @test summed(u, 1) ≈ exp(sum(cumsum(u)[3:4]))
    # A producer over a matrix.
    grid = passed_cell(:(grid(u::Vector{Float64}, R::Matrix{Int}, picks::Vector{Int}) = begin
        v = 2 .* u
        values = plate(R) do r
            v[near(r, 1)] + 1.0
        end
        terms = plate(picks) do p
            exp(values[p, 2])
        end
        return terms
    end), (:u, :R); bound = (; picks), locality = :ignore)
    @test grid(u, [1 2; 2 3; 3 1], 1) ≈ exp(2u[4] + 1)
    # `end` of an outer index inside a generator.
    ending = passed_cell(:(ending(w::Vector{Float64}, q::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
        v = q .+ 0
        values = plate(rows) do r
            sum(w[sum(v[near(k, j)] for k in 1:(end - 2); init = 0)] for j in 1:2; init = 0.0)
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end), (:w, :q); bound = (; rows, picks), locality = :ignore)
    @test ending(u, [1, 0, 1, 1], 1) ≈ exp(u[1] + u[2])
end

# An index program of passed functions is only an addition: whatever is computed
# at rows, prepares and returns without one still does.
@testset "passed functions take no reads away" begin
    u, rows, picks = [0.1, 0.2, 0.3, 0.4], [1, 2, 3], [2, 1, 3]
    sums(x) = :(sum($x for j in 1:2; init = 0.0))
    near_sum = sums(:(v[near(r, j)]))
    function cell_of(setup, body, ports = (:(u::Vector{Float64}),); have = (:u,), bindings = (; near), lanes = :rows, bound = (;))
        passed_cell(:(probe($(ports...), rows::Vector{Int}, picks::Vector{Int}) = begin
            $(setup...)
            values = plate($lanes) do r
                $body
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end), have; bound = (; rows, picks, bound...), bindings)
    end
    whole(cell, name) = only(e.status for e in partition_locality(cell) if e.value === name)
    # Made from an array that has no row form, read whole elsewhere as well, or
    # read by a function: computed whole, and not refused (`locality = :error`).
    chained = cell_of((:(w = cumsum(u)), :(v = 2 .* w)), near_sum)
    @test chained(u, 1) ≈ exp(sum(2 .* cumsum(u)[3:4]))
    @test whole(chained, :v) === :shared
    shared = cell_of((:(v = 2 .* u),), :($near_sum + sum(v)))
    @test shared(u, 1) ≈ exp(2 * (u[3] + u[4]) + 2sum(u))
    # One plate has a program although the other cannot.
    pair = passed_cell(:(pair(u::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
        v = 2 .* u
        w = cumsum(u)
        a = plate(rows) do r
            sum(v[near(r, j)] for j in 1:2; init = 0.0)
        end
        b = plate(rows) do r
            sum(w[near(r, j)] for j in 1:2; init = 0.0)
        end
        terms = plate(picks) do p
            a[p] + b[p]
        end
        return terms
    end), (:u,); bound = (; rows, picks))
    @test pair(u, 1) ≈ 2 * (u[3] + u[4]) + sum(cumsum(u)[3:4])
    @test (whole(pair, :v), whole(pair, :w)) === (:rows, :shared)
    # Two plates that read one array each have one.
    both = passed_cell(:(both(u::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
        v = 2 .* u
        a = plate(rows) do r
            sum(v[near(r, j)] for j in 1:2; init = 0.0)
        end
        b = plate(rows) do r
            v[near(r, 3)] + 1.0
        end
        terms = plate(picks) do p
            a[p] + b[p]
        end
        return terms
    end), (:u,); bound = (; rows, picks))
    @test both(u, 1) ≈ 2 * (u[3] + u[4] + u[1]) + 1
    @test partition_footprint(both, u, 1).u == [1, 3, 4]
    # A lane that is itself computed at the cell's row.
    lane = cell_of((:(x = plate(z) do a
            sqrt(a)
        end), :(v = 2 .* u)), :(2 * v[nearest(x[r])]), (:(z::Vector{Float64}), :(u::Vector{Float64}));
        have = (:z, :u), bindings = (; nearest))
    @test lane([1.0, 4.0, -9.0], u, 1) ≈ exp(4u[2])
    @test partition_footprint(lane, [1.0, 4.0, -9.0], u, 1).z == [2]
    # Tables that are no arrays have no positions to list.
    for (T, table, body) in ((Dict{Int,Float64}, Dict(1:4 .=> u), sums(:(d[near(r, j)]))),
                             (NamedTuple{(:a, :b),NTuple{2,Float64}}, (a = 0.3, b = 0.4), sums(:(d[(:a, :b)[near(j, 0)]]))),
                             (NTuple{4,Float64}, Tuple(u), sums(:(d[near(r, j)]))))
        keyed = cell_of((), :($body + u[r]), (:(u::Vector{Float64}), :(d::$T)); have = (:u, :d))
        @test keyed(u, table, 1) ≈ exp(0.7 + u[2])
        @test partition_footprint(keyed, u, table, 1).d === :whole
    end
    # An array that is not computed has nothing to save: the function is called
    # for the value only.
    calls = Ref(0)
    plain = cell_of((), sums(:(u[counted(r, j)])); bindings = (; counted = (r, j) -> (calls[] += 1; near(r, j))))
    @test plain(u, 1) ≈ exp(u[3] + u[4])
    @test calls[] == 2
    @test partition_footprint(plain, u, 1).u == [3, 4]
    # A kernel prepared with an error policy or passes reads the array whole.
    kernel = kernel_from_expr(:(strict(u::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
        v = 2 .* u
        values = plate(rows) do r
            sum(v[near(r, j)] for j in 1:2; init = 0.0)
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end); mod = @__MODULE__, bindings = (; near))
    for (settings, reads) in (((;), [3, 4]), ((; on_error = :ignore), :whole), ((; passes = (identity,)), :whole))
        cell = prepare(plate_cell(kernel, :terms; index = :t, locality = :error);
                       have = (:u, :rows, :picks, :t), want = :terms_cell, bound = (; rows, picks), settings...)
        @test cell(u, 1) ≈ exp(2 * (u[3] + u[4]))
        @test partition_footprint(cell, u, 1).u == reads
    end
end

# A cell may ask for many entries, by indices of several kinds.
several(r) = [1, r]
@testset "a cell joins what several indices read" begin
    u, rows, picks = [0.1, 0.2, 0.3, 0.4], [1, 2, 3], [2, 1, 3]
    bindings = (; near, several, upto = r -> 1:r)
    each(x) = :(sum($x for j in 1:2; init = 0.0))
    # Integers, vectors and ranges join without a call dispatched at run time.
    for (body, read) in ((:(sum(v[several(r)]) + v[near(r, 1)]), [1, 2, 3]),
                         (:(v[near(r, 1)] * v[r] + sum(v[several(r)])), [1, 2, 3]),
                         (:(sum(v[several(r)]) + sum(v[upto(r)])), [1, 2]),
                         (:($(each(:(v[near(r, j)]))) + v[near(r, 3)]), [1, 3, 4]))
        cell = passed_cell(:(probe(u::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
            v = 2 .* u
            values = plate(rows) do r
                $body
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end), (:u, :rows, :picks); bound = (;), locality = :ignore, bindings)
        ad = prepare_ad(cell, AutoEnzyme(; mode = Enzyme.Reverse), u, rows, picks, 1;
                        active = :u, type_stability = :error)
        value, slope = ad_value_and_gradient(ad, u, rows, picks, 1)
        @test value ≈ cell(u, rows, picks, 1)
        @test findall(!iszero, slope) == read
        @test partition_footprint(cell, u, rows, picks, 1).u == read
    end
    # Rows that a function lists are looked up by bisection, also those that an
    # unsorted index asks for among them: a scan of them for every entry would
    # take quadratic time.
    for (setup, body) in (((:(a = v .+ 1.0),), :(a[near(r, j)] * v[near(r, j + 1)])),
                          ((:(a = v .+ 1.0), :(b = 3.0 .* v)), :(a[near(r, j)] * b[near(r, j + 1)])),
                          ((:(a = v .+ 1.0), :(b = 3.0 .* a)), :(v[near(r, j)] + a[near(r, j)] * b[near(r, j + 1)])),
                          ((:(a = v[ix]),), :(a[near(r, j)])),
                          ((:(a = v[ix] .+ 1.0),), :(a[near(r, j)] * v[near(r, j + 1)])),
                          ((:(a = plate(ix) do i; v[i] + 1.0 end),), :(a[near(r, j)])))
        source = :(probe(u::Vector{Float64}, ix::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
            v = 2 .* u
            $(setup...)
            values = plate(rows) do r
                $(each(body))
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end)
        ix = [3, 1, 4, 1]
        cell = passed_cell(source, (:u, :ix); bound = (; rows, picks), bindings)
        whole = prepare(kernel_from_expr(source; mod = @__MODULE__, bindings);
                        have = (:u, :ix, :rows, :picks), want = :terms)
        @test [cell(u, ix, t) for t in 1:3] ≈ Base.invokelatest(whole, u, ix, rows, picks)
        # Only the plate of one row, which the result reads, is looked up in it.
        text = string(cell.ast)
        @test occursin("_cell_canonical_rows", text)
        @test !occursin(r"_cell_(take|window)_positions\([^()]*, false", text)
        @test count(r"_CellWindow\([^()]*, false\)", text) == 1
    end
end

# A cell computes some rows of a made array and reads them with the authored
# index, of any kind that Base accepts for the whole array.
masked(r) = [i <= r + 1 for i in 1:4]
everywhere(r) = trues(4)
corner(r) = CartesianIndex(r + 1)
downward(r) = (r + 1):-1:r
twice(r) = [r, r + 1, r]
squared(x) = x^2
@testset "a cell reads computed rows with any kind of index" begin
    u, X = [0.1, 0.2, 0.3, 0.4], reshape(collect(0.1:0.1:1.2), 4, 3)
    rows, picks = [1, 2, 3], [2, 1, 3]
    helpers = (; masked, everywhere, corner, downward, twice, near, squared)
    for (T, x, body, reads) in (
            (Vector{Float64}, u, :(sum(v[everywhere(r)])), 1:4),
            (Vector{Float64}, u, :(sum(v[masked(r)])), 1:3),
            (Vector{Float64}, u, :(sum(sum(v[masked(j)]) for j in 1:r; init = 0.0)), 1:3),
            (Vector{Float64}, u, :(v[corner(r)] + 1.0), [3]),
            (Vector{Float64}, u, :(sum(v[downward(r)])), [2, 3]),
            (Vector{Float64}, u, :(sum(v[twice(r)])), [2, 3]),
            (Vector{Float64}, u, :(sum(v[near(r, 3 - j)] * j for j in 1:2; init = 0.0)), [3, 4]),
            (Matrix{Float64}, X, :(squared(sum(v[near(r, 0), 1:2]))), 2:4:10),
            (Matrix{Float64}, X, :(sum(v[near(r, 0), [1, 3]])), 2:4:10),
            (Matrix{Float64}, X, :(sum(v[masked(r), 1])), [1, 2, 3, 5, 6, 7, 9, 10, 11]),
            (Matrix{Float64}, X, :(sum(v[:, near(r, 0)])), 1:12),
            (Matrix{Float64}, X, :(sum(v[downward(r), near(r, 0):3])), [2, 3, 6, 7, 10, 11])),
        bindings in ((;), helpers)

        kernel = kernel_from_expr(:(probe(x::$T, rows::Vector{Int}, picks::Vector{Int}, group::Vector{Int}) = begin
            v = 2 .* x
            values = plate(rows) do r
                $body
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end); mod = @__MODULE__, bindings)
        whole = prepare(kernel; have = (:x, :rows, :picks), want = :terms)(x, rows, picks)
        data = (; rows, picks)
        # Masks found once, with bound data, are read by a cell that computes the
        # whole array: `locality = :error` refuses that.
        for (bound, locality) in ((data, :ignore), ((;), :error))
            cell = prepare(plate_cell(kernel, :terms; index = :t, locality);
                           have = (:x, :rows, :picks, :t), want = :terms_cell, bound)
            live = isempty(bound) ? (x, rows, picks) : (x,)
            @test [cell(live..., t) for t in 1:3] ≈ whole
            isempty(bound) && @test all(in(reads), partition_footprint(cell, live..., 1).x)
        end
        group = [1, 2, 1]
        total = prepare(plate_partition(kernel, :terms; by = :group, index = :g, name = :total, locality = :ignore);
                        have = (:x, :rows, :picks, :group, :g), want = :total, bound = (; data..., group))
        @test [total(x, g) for g in 1:2] ≈ [whole[1] + whole[3], whole[2]]
    end
    # The slope of a read by a mask.
    for bindings in ((;), helpers)
        cell = passed_cell(:(probe(x::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
            v = 2 .* x
            values = plate(rows) do r
                sum(v[masked(r)])
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end), (:x, :rows, :picks); bound = (;), bindings)
        ad = prepare_ad(cell, AutoEnzyme(; mode = Enzyme.Reverse), u, rows, picks, 2; active = :x)
        value, slope = ad_value_and_gradient(ad, u, rows, picks, 2)
        @test value ≈ exp(0.6)
        @test slope ≈ 2exp(0.6) .* [1, 1, 0, 0]
    end
end

# The rows that a cell holds of an array, read as the array itself is.
@testset "a window reads as its whole array does" begin
    X = reshape(collect(1.0:24.0), 4, 3, 2)
    for A in (X[:, 1, 1], X[:, :, 1], X), order in (1:4, [3, 1, 4, 2])
        window = ReactiveKernels._CellWindow(A[order, axes(A)[2:end]...], collect(order), axes(A), order == 1:4)
        later = ndims(A) == 1 ? [()] : ndims(A) == 2 ? [(1,), (1:2,), (:,), ([true, false, true],)] :
            [(1, 2), (1:2, :), (:, 1), ([3, 1], 1:2)]
        for tail in later, first in (2, 1:2, [2, 1], :, trues(4), [true, false, true, false],
                                     CartesianIndex(3), CartesianIndex.([1, 4]), [1 2; 3 4], Any[1, 2])
            @test window[first, tail...] == A[first, tail...]
        end
        @test window[A .> 2] == A[A .> 2]
        @test_throws BoundsError window[5, axes(A)[2:end]...]
        @test_throws BoundsError window[trues(5)]
    end
    # Only some rows are held: a read of another one throws.
    some = ReactiveKernels._CellWindow([10.0, 30.0], [1, 3], (Base.OneTo(4),), true)
    @test some[[true, false, true, false]] == [10.0, 30.0]
    @test_throws BoundsError some[[true, true, false, false]]
end

# `end` and `begin` belong to the brackets around them, wherever the index
# program evaluates the index. A cell computes whole rows of a made matrix.
@testset "ends of indices in an index program" begin
    X, rows, picks = reshape(collect(0.1:0.1:0.8), 4, 2), [1, 2, 3], [2, 1, 3]
    for (body, value, reads) in ((:(M[end - near(r, 0), end] + 1.0), 2X[2, 2] + 1, [2, 6]),
                                 (:(M[begin + near(r, 0), end - 1] + 1.0), 2X[3, 1] + 1, [3, 7]),
                                 (:(M[(r,)..., end] + 1.0), 2X[2, 2] + 1, :whole),
                                 (:(M[[1, r][end], 2] + 1.0), 2X[2, 2] + 1, [2, 6])),
        bindings in ((;), (; near = near))

        cell = passed_cell(:(probe(X::Matrix{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
            M = 2 .* X
            values = plate(rows) do r
                $body
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end), (:X,); bound = (; rows, picks), bindings)
        @test cell(X, 1) ≈ exp(value)
        @test partition_footprint(cell, X, 1).X == reads
    end
end

@testset "cell footprints follow reads through views" begin
    for (kind, k) in ((:selected, selected), (:coupled, coupled), (:weighted, weighted)),
            d in cases()
        u = [0.1 + 0.07i for i in 1:last(last(d.ranges))]
        y = [fill(0.1, length(p)) for p in d.picks]
        ks = collect(eachindex(d.ranges))
        saved = deepcopy((u, d, y))
        spec = plate_cell(k, :terms; index = :t, locality = :error)
        query = prepare(spec; have = HAVE, want = :terms_cell)
        footprint = partition_footprint_kernel(query)
        bound = prepare(spec; have = HAVE, want = :terms_cell, bound = (; d.ranges, ks, d.picks, y))
        ad = prepare_ad(bound, AutoEnzyme(; mode = Enzyme.Reverse), u, 1; active = :u)
        for t in eachindex(d.ranges)
            expected = reference(kind, u, d, t)
            tracked = ReadVector(copy(u))
            @test query(u, d.ranges, ks, d.picks, y, t) ≈ expected
            @test query(tracked, d.ranges, ks, d.picks, y, t) ≈ expected
            read = Base.invokelatest(footprint, u, d.ranges, ks, d.picks, y, t).u
            if kind in (:selected, :weighted)
                @test read == sort!(unique(d.ranges[t][d.picks[t]]))
                @test sort!(unique(tracked.reads)) == read
            else
                @test read == collect(d.ranges[t])
                @test issubset(tracked.reads, read)
            end
            @test partition_footprint(bound, u, t).u == read
            value, gradient = ad_value_and_gradient(ad, u, t)
            @test value ≈ expected
            @test issubset(findall(!iszero, gradient), read)
        end
        @test (u, d, y) == saved
    end
end

# A typed local converts a view whose type is not the declared one. A kernel
# that owns a plate declares its typed outputs (`_declare_typed_output!`).
@kernel typed_copy(u::AbstractVector{Float64}, c::Vector{Float64}) = begin
    head::Vector{Float64} = view(u, 2:4)
    w = plate(c) do x
        return 2x
    end
    second = head[2]
    value = second + sum(w)
    return value
end
@kernel untyped_view(u::AbstractVector{Float64}, c::Vector{Float64}) = begin
    head = view(u, 2:4)
    w = plate(c) do x
        return 2x
    end
    second = head[2]
    value = second + sum(w)
    return value
end
# An abstract declared type the view already has converts it to itself, though
# inference over the abstract port types the view `Any` (RKPPL's packed
# `x::AbstractVector{Float64} = view(unconstrained, …)` beside a plate, snag
# `dotted-cell-late-3789b8ea`). A wider declared type that a copy could also
# satisfy still converts the view to itself.
@kernel typed_view(u::AbstractVector{Float64}, c::Vector{Float64}) = begin
    head::AbstractVector{Float64} = view(u, 2:4)
    w = plate(c) do x
        return 2x
    end
    second = head[2]
    value = second + sum(w)
    return value
end
@kernel wide_typed_view(u::AbstractVector{Float64}, c::Vector{Float64}) = begin
    head::AbstractArray = view(u, 2:4)
    w = plate(c) do x
        return 2x
    end
    second = head[2]
    value = second + sum(w)
    return value
end

# A field of existing storage is existing storage: a cell reads a named
# tuple's vector field at its rows. A property that `getproperty` computes
# would be computed whole, which strict locality refuses.
@kernel fields(u::Vector{Float64}, data, y::Vector{Float64}) = begin
    w = data.weight
    mu = w .* u
    terms = plate(mu, y) do m, yi
        return -(m - yi)^2 / 2
    end
    return terms
end
struct ComputedWeight
    raw::Vector{Float64}
end
Base.getproperty(c::ComputedWeight, s::Symbol) =
    s === :weight ? 2 .* getfield(c, :raw) : getfield(c, s)

@testset "cell reads of storage fields" begin
    u, y = [0.1, 0.4, -0.2], [0.0, 0.3, 0.1]
    data = (; weight = [0.5, 2.0, 1.5])
    spec = plate_cell(fields, :terms; index = :t, locality = :error)
    query = prepare(spec; have = (:u, :data, :y, :t), want = :terms_cell,
        exemplars = (u, data, y, 1))
    tracked = (; weight = ReadVector(copy(data.weight)))
    traced = prepare(spec; have = (:u, :data, :y, :t), want = :terms_cell,
        exemplars = (u, tracked, y, 1))
    for t in 1:3
        empty!(tracked.weight.reads)
        expected = -(data.weight[t] * u[t] - y[t])^2 / 2
        @test query(u, data, y, t) ≈ expected
        @test traced(u, tracked, y, t) ≈ expected
        @test unique(tracked.weight.reads) == [t]
        @test partition_footprint(query, u, data, y, t).u == [t]
    end
    computed = ComputedWeight([0.25, 1.0, 0.75])
    @test_throws PartitionLocalityError prepare(spec; have = (:u, :data, :y, :t),
        want = :terms_cell, exemplars = (u, computed, y, 1))
end

# A view or a read inside a larger expression reads its literal positions.
@kernel stacked_edge(u::AbstractVector{Float64}, c::Float64) = begin
    edge = tanh.(view(u, 2:3:8))
    value = sum(edge) + c
    return value
end
@kernel reversed_edge(u::AbstractVector{Float64}, c::Float64) = begin
    edge = tanh.(view(u, 8:-3:2))
    value = sum(edge) + c
    return value
end
@kernel nested_reads(u::AbstractVector{Float64}, c::Float64) = begin
    value = exp(u[3]) + sum(exp.(view(u, 5:6))) + c
    return value
end
# Any other read of the port in that expression reads it whole.
@kernel bare_beside(u::AbstractVector{Float64}, c::Float64) = begin
    value = sum(view(u, 2:3)) + sum(u) + c
    return value
end
@kernel computed_range(u::AbstractVector{Float64}, c::Float64, k::Int) = begin
    value = sum(exp.(view(u, 1:k))) + c
    return value
end
# An inactive arm may hold an invalid literal, which must not be evaluated.
@kernel inactive_arm(u::AbstractVector{Float64}, c::Float64) = begin
    value = c > 0 ? exp(u[1]) : exp(u[100])
    return value
end

@testset "reads nested in a larger expression" begin
    u, c = collect(0.1:0.1:0.9), 1.5
    for (k, expected) in ((stacked_edge, [2, 5, 8]), (reversed_edge, [2, 5, 8]),
                          (nested_reads, [3, 5, 6]))
        kernel = prepare(k; have = (:u, :c), want = :value)
        tracked = ReadVector(copy(u))
        @test kernel(tracked, c) ≈ kernel(u, c)
        @test sort!(unique(tracked.reads)) == expected
        @test partition_footprint(kernel, u, c).u == expected
    end
    bare = prepare(bare_beside; have = (:u, :c), want = :value)
    @test partition_footprint(bare, u, c).u === :whole
    computed = prepare(computed_range; have = (:u, :c, :k), want = :value)
    @test computed(u, c, 2) ≈ exp(u[1]) + exp(u[2]) + c
    @test partition_footprint(computed, u, c, 2).u === :whole
    arm = prepare(inactive_arm; have = (:u, :c), want = :value)
    @test arm(u, c) ≈ exp(u[1])
    @test partition_footprint(arm, u, c).u === :whole
end

# `a` is computed whole, since `cumsum` needs all of it, from rows of `X` that
# bound data name.
const ROW_BODIES = (:(sum(X[r, :])), :(X[r, 2] + 0.0), :(sum(X[next(r), :])),
    :(X[r] + X[r, 2]), :(X[r] + 0.0), :(r > 2 ? sum(X[r, :]) : u[r]), :(sum(X[ix[r], :])),
    :(sum(log.(X[r, :]))), :(X[r, end] + 0.0), :(u[r] * X[r, 3]), :(sum(Y[r, :, 2])))
next_row(r) = mod1(r + 1, 4)
@testset "a plate computed whole reads the rows its bound indices name" begin
    X, u = reshape(collect(0.1:0.1:1.2), 4, 3), [0.13, 0.27, 0.31, 0.42]
    live = (; u, X, Y = reshape(collect(0.1:0.1:2.4), 4, 3, 2))
    fixed = (; ix = [2, 3, 1, 3], rows = [1, 3], picks = [2, 1])
    for body in ROW_BODIES
        k = kernel_from_expr(:(probe(u::Vector{Float64}, X::Matrix{Float64},
                Y::Array{Float64,3}, ix::Vector{Int}, rows::Vector{Int},
                picks::Vector{Int}) = begin
            a = plate(rows) do r; $body end
            s = cumsum(a)
            terms = plate(picks) do p; s[p] * 1.5 end
            return terms
        end); mod = @__MODULE__, bindings = (; next = next_row))
        cell = prepare(plate_cell(k, :terms; index = :t, locality = :ignore);
            have = (:u, :X, :Y, :ix, :rows, :picks, :t), want = :terms_cell, bound = fixed)
        value(; ports...) = Base.invokelatest(cell, merge(live, (; ports...))..., 1)
        reads = Base.invokelatest(partition_footprint, cell, live..., 1)
        base = value()
        for name in keys(live)
            source = live[name]
            needed = filter(eachindex(source)) do i
                changed = copy(source)
                changed[i] += 1.0
                value(; name => changed) != base
            end
            @test reads[name] === :whole || needed ⊆ vec(reads[name])
        end
        # Entries of `X` that no read names stay out.
        body == :(X[r] + 0.0) && @test reads.X == [1, 3]
        body == :(sum(X[r, :])) && @test reads.X == [1, 3, 5, 7, 9, 11]
    end
end

gathered_place(a, r) = a[r]
gathered_span(a, r) = a[r]:a[r]+1
footprint_entries(entries, x) = entries === :whole ? eachindex(x) : entries
@testset "one read at an index that a function of the module finds" begin
    x, a, rows, picks = [0.5, 1.0, 1.5, 2.0], [2, 3, 1], [1, 2, 3], [2, 1, 3]
    have = (:x, :a, :rows, :picks)
    for (body, reads) in ((:(x[gathered_place(a, r)]), [[3], [2], [1]]),
                          (:(sum(view(x, gathered_span(a, r)))), [[3, 4], [2, 3], [1, 2]]))
        kernel = kernel_from_expr(:(placed(x::Vector{Float64}, a::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
            values = plate(rows) do r
                $body
            end
            terms = plate(picks) do p
                exp(values[p])
            end
            return terms
        end); mod = @__MODULE__)
        whole = prepare(kernel; have, want = :terms)(x, a, rows, picks)
        for bound in ((;), (; a), (; rows, picks), (; a, rows, picks))
            cell = prepare(plate_cell(kernel, :terms; index = :t); have = (have..., :t), want = :terms_cell, bound)
            live = Tuple(n === :x ? x : (; a, rows, picks)[n] for n in have if !haskey(bound, n))
            for t in 1:3
                @test cell(live..., t) ≈ whole[t]
                @test issubset(reads[t], vec(collect(footprint_entries(partition_footprint(cell, live..., t).x, x))))
            end
        end
        # Of a view inside a call the footprint says `:whole`.
        body.head === :ref || continue
        cell = prepare(plate_cell(kernel, :terms; index = :t); have = (have..., :t), want = :terms_cell, bound = (; a, rows, picks))
        @test [partition_footprint(cell, x, t).x for t in 1:3] == reads
    end
    # The same view in a kernel of its own.
    viewed = kernel_from_expr(:(viewed(x::Vector{Float64}, a::Vector{Int}, r::Int) = begin
        part = view(x, gathered_span(a, r))
        total = part[1] * 2
        return total
    end); mod = @__MODULE__)
    single = prepare(viewed; have = (:x, :a, :r), want = :total)
    @test single(x, a, 2) == 3.0
    @test partition_footprint(single, x, a, 2).x == [3]
    # A chain of dotted comparisons has no spelling with its functions' modules.
    chained = prepare(kernel_from_expr(:(chained(x::Vector{Float64}, a::Vector{Int}) = begin
        part = view(x, 1 .<= a .<= 2)
        total = part[1] * 2
        return total
    end); mod = @__MODULE__); have = (:x, :a), want = :total)
    @test chained(x, [4, 3, 1, 2]) == 3.0
    @test partition_footprint(chained, x, [4, 3, 1, 2]).x == [3]
end
@testset "footprints through typed and untyped views" begin
    u, c = collect(0.1:0.1:0.6), [1.0, 2.0]
    for (k, expected) in ((typed_copy, [2, 3, 4]), (untyped_view, [3]),
                          (typed_view, [3]), (wide_typed_view, [3]))
        kernel = prepare(k; have = (:u, :c), want = :value)
        tracked = ReadVector(copy(u))
        @test kernel(tracked, c) ≈ u[3] + 6.0
        @test sort!(unique(tracked.reads)) == expected
        @test partition_footprint(kernel, u, c).u == expected
    end
end
end
