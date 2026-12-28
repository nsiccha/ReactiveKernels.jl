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
