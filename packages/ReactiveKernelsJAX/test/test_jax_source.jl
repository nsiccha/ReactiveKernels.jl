import ReactiveKernelsJAX
using ReactiveKernels
using Test
using LinearAlgebra: dot
using LogExpFunctions: log1mexp, logaddexp, logistic, logsumexp
using SpecialFunctions: besseli, besselix

include(joinpath(@__DIR__, "jax_python.jl"))

# JAX source emission (todo 1l3nni7): the emitted module keeps the program's
# structure, plates, scans, lazy branches and loops, and computes the native
# values; `jax.grad` of it matches the native program's finite differences.

@kernel jax_gaussian(x::Vector{Float64}, mu::Float64, logsigma::Float64) = begin
    sigma = exp(logsigma)
    z = (x .- mu) ./ sigma
    lp = -0.5 * sum(abs2, z) - length(x) * (logsigma + 0.5 * log(2pi))
    return lp
end

@kernel jax_plate_scan(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64,
                       logsigma::Float64) = begin
    sigma = exp(logsigma)
    lp = plate(y, x) do yi, xi
        if sigma > 0
            -0.5 * ((yi - a - b * xi) / sigma)^2 - log(sigma)
        else
            -Inf
        end
    end
    filtered = scan(y; init = 0.0) do acc, yi
        next = 0.9 * acc + b * yi
        (next, next)
    end
    total = sum(lp) + sum(filtered)
    return total
end

@traceable function jax_test_recurrence(R::AbstractVector, rho::Real, kappa::Real)
    T = promote_type(eltype(R), typeof(rho), typeof(kappa))
    W = Vector{T}(undef, length(R))
    C, D = one(T), zero(T)
    recover = 1 - exp(-rho)
    for t in eachindex(R)
        C = C + (1 - C) * recover
        dep = C * (1 - exp(-kappa * R[t]))
        C = C - dep
        W[t] = D + dep
        D = 0.5 * D + dep
    end
    return W
end

@kernel jax_loop(rho::Float64, R::Vector{Float64}, kappa::Float64) = begin
    W = jax_test_recurrence(R, rho, kappa)
    s = sum(abs2, W)
    return s
end

@kernel jax_generators(w::Float64, x::Vector{Float64}) = begin
    s = sum(w * x[i]^2 for i in 1:length(x); init = 0.0)
    v = [exp(w * x[i]) for i in eachindex(x)]
    t = s + sum(v) + sum(x[i] for i in eachindex(x) if x[i] > 0)
    return t
end

# A helper with a counted `while` loop (a `fori_loop`, which `jax.grad`
# reverses) and a branch whose arms assign an outer local.
@traceable function jax_test_traced(x::Real)
    i = 0
    h = one(x)
    while i < 20
        h = h * (1 + x / (i + 1))
        i = i + 1
    end
    result = zero(x)
    if x > 0
        result = h
    else
        result = -h
    end
    return result
end
@kernel jax_traced(x::Float64) = begin
    y = jax_test_traced(x)
    return y
end
# A `while` loop whose trip count is data: `jax.lax.while_loop`.
@traceable function jax_test_doubling(x::Real)
    h = one(x)
    n = 0
    while h < x
        h = 2 * h
        n = n + 1
    end
    return n * h
end
@kernel jax_doubling(x::Float64) = begin
    y = jax_test_doubling(x)
    return y
end

# A tuple or `NamedTuple` local that a loop or a branch carries stays a tuple,
# each element coerced alone (snag jax-source-tuple-6f1e9e4c): rebound by a
# data-dependent conditional, with an integer field, past a ragged row's
# length, assigned in an `if` arm, and carried by a `while` loop.
@traceable function jax_test_tuple_loop(s::Tuple, w::Real, n::Integer, m::Integer)
    s = (s[1] + w, s[2])
    for i in 2:m
        s = i <= n ? (0.9 * s[1] + w * s[2], 0.5 * s[2] + s[1]) : s
    end
    s
end
@kernel jax_tuple_loop(w::Float64, x::Float64, n::Int) = begin
    s = jax_test_tuple_loop((x, 1.0), w, n, 4)
    t = s[1] + 2 * s[2]
    return t
end
@traceable function jax_test_named_loop(w::Real, m::Integer)
    s = (level = w, count = 0)
    for i in 1:m
        s = (level = 0.5 * s.level + w, count = s.count + i)
    end
    s.level * s.count
end
@kernel jax_named_loop(w::Float64) = begin
    t = jax_test_named_loop(w, 3)
    return t
end
@traceable function jax_test_row_loop(r::AbstractVector, a::Real)
    s = (0.0, 1.0)
    for t in eachindex(r)
        s = (s[1] + a * r[t] * s[2], 0.5 * s[2])
    end
    s[1] + s[2]
end
@kernel jax_tuple_rows(a::Float64, R::Vector{Vector{Float64}}) = begin
    lp = plate(R) do r
        jax_test_row_loop(r, a)
    end
    total = sum(lp)
    return total
end
@traceable function jax_test_tuple_branch(x::Real)
    s = (x, 2.0)
    if x > 0
        s = (s[2], s[1])
    end
    k = 0
    while k < 3
        s = (s[1] * 0.5, s[2] + x)
        k = k + 1
    end
    s[1] - s[2]
end
@kernel jax_tuple_branch(x::Float64) = begin
    t = jax_test_tuple_branch(x)
    return t
end
@traceable function jax_test_tuple_while(x::Real)
    h = (one(x), 0)
    while h[1] < x
        h = (2 * h[1], h[2] + 1)
    end
    h[2] * h[1]
end
@kernel jax_tuple_while(x::Float64) = begin
    t = jax_test_tuple_while(x)
    return t
end

# Typed allocations, `hcat`, `permutedims`, a numeric-type broadcast, and a
# postfix on a compound operand (`size(x .- w, 1)`).
@kernel jax_alloc(x::Vector{Float64}, w::Float64) = begin
    n = length(x)
    D = Float64.(hcat(ones(Float64, n), x))
    P = permutedims(D)
    c = fill(w, 2)
    s = sum(D * c) + sum(P .* w) + size(x .- w, 1)
    return s
end

# A loop whose `if` arms end in values of different types (an assignment, a
# destructuring): the branch carries only the locals they assign.
@traceable function jax_test_triangle(z::AbstractVector, k::Integer)
    out = ones(Float64, k)
    i, j, d = 1, 2, 1.0
    for p in 1:length(z)
        d = d * sqrt(1 - z[p]^2)
        if i + 1 < j
            i = i + 1
        else
            out[j] = d
            i, j, d = 1, j + 1, 1.0
        end
    end
    return out
end
@kernel jax_triangle(z::Vector{Float64}) = begin
    v = jax_test_triangle(tanh.(z), 3)
    s = sum(log.(v))
    return s
end

# A scan whose step outputs named numbers, read field by field by a plate.
@kernel jax_named_scan(y::Vector{Float64}, b::Float64) = begin
    rows = scan(y; init = 0.0) do acc, yi
        next = b * acc + yi
        (next, (level = next, step = yi - next))
    end
    level = plate(rows) do row
        row.level
    end
    s = sum(level .^ 2)
    return s
end

# Runtime checks: one under a branch that a vmapped plate cell evaluates for
# every lane (it must hold for lanes that do not take the branch), and ones
# on the data.
@traceable function jax_test_positive_log(xi::Real)
    if xi > 0
        ReactiveKernels._runtime_check(xi > 0, ArgumentError("xi must be positive"))
        log(xi)
    else
        zero(xi)
    end
end
@traceable function jax_test_checked_sum(lp::AbstractVector)
    ReactiveKernels._runtime_check(length(lp) > 0, ArgumentError("lp is empty"))
    m = sum(lp)
    ReactiveKernels._runtime_check(m < 10, ArgumentError("m is too large"))
    return m
end
@kernel jax_checked(x::Vector{Float64}) = begin
    lp = plate(x) do xi
        jax_test_positive_log(xi)
    end
    m = jax_test_checked_sum(lp)
    return m
end

# A throw under a condition that depends on data is a runtime check masked by
# that condition (snag jax-source-refus-05f10f2c, the scale guard of
# ReactiveKernelsDistributionKernels' LogNormal moments): a ternary whose
# other arm is the value, a `||` guard, an `if` arm beside one that assigns,
# and a throw in a vmapped cell under two conditions, which must hold for the
# lanes that take neither.
@traceable function jax_test_checked_log(x::Real)
    x > 0 || throw(DomainError(x, "x must be positive"))
    return log(x)
end
@traceable function jax_test_checked_rate(x::Real, r::Real)
    y = x
    if r > 0
        y = x * r
    else
        throw(ArgumentError("rate must be positive"))
    end
    return y
end
@kernel jax_throw_ternary(x::Vector{Float64}, s::Float64) = begin
    checked = s >= 0 ? s : throw(DomainError(s, "scale must be nonnegative"))
    total = sum(x) * checked + checked^2
    return total
end
@kernel jax_throw_cells(x::Vector{Float64}, r::Float64, s::Float64) = begin
    lp = plate(x) do xi
        xi > 0 ? (xi < 100 ? log(xi) : throw(DomainError(xi, "xi is too large"))) : -xi
    end
    total = sum(lp) + jax_test_checked_log(r) + jax_test_checked_rate(r, s)
    return total
end

# `hypot` of mixed argument types (Base promotes through a tuple), and a scan
# whose sequence is a range of data length, which JAX cannot shape.
@kernel jax_hypot_mixed(x::Float64) = begin
    h = hypot(x + 2, 3)
    return h
end
@kernel jax_data_range(z::Float64) = begin
    n::Int = ceil(Int, 6 + 120 / z)
    path = scan(n:-1:2, Ref(z); init = 1.0) do t, k, z
        next = k / (z + t)
        (next, next)
    end
    t = last(path)
    return t
end

# A plain helper whose source is recorded for `jax_source` as written.
"The logarithm above one, the offset below it."
ReactiveKernels.@_record_source function jax_test_recorded(x)
    result = zero(x)
    if x > 1
        result = log(x)
    else
        result = x - 1
    end
    return result
end
@kernel jax_recorded(x::Float64) = begin
    y = jax_test_recorded(x)
    return y
end

# `clamp` is translated from Base's own straight-line code, whose
# `convert(promote_type(...), x)` passes a type as a value (snag
# `jax-source-clamp-af26e700`). The cell is an HSGP basis function of a
# clamped input; `clamp.(x, 0, 1)` converts integer bounds.
@kernel jax_clamp(x::Vector{Float64}, lo::Float64, hi::Float64, w::Float64) = begin
    v = plate(x) do xi
        sin(sqrt(w) * ((clamp(xi, lo, hi) - 0.5) + 2.0)) / sqrt(2.0)
    end
    c = clamp.(x, 0, 1)
    s = sum(v) + sum(c .^ 2)
    return s
end
@kernel jax_clamp_scalar(t::Float64) = begin
    y = 3.0 * clamp(t, -1.0, 2.0)
    return y
end
# Type arguments that a plain helper's lowered code passes as values: a global
# (`Int`, `Float64`) and a type-level call (`promote_type`).
jax_test_typed(x) = floor(Int, x) * sum(ones(promote_type(typeof(x), Int), 2)) +
                    convert(Float64, 3)
@kernel jax_typed(x::Float64) = begin
    y = jax_test_typed(x)
    return y
end

# A straight-line plain helper, translated from its lowered code: its literal
# powers and `eltype` are type values there (`Val{2}`, `Float64`), which bind
# no Python local.
jax_test_plain(w, x) = zero(eltype(x)) + sum(x) * w^2 + w^-1
@kernel jax_plain(w::Float64, x::Vector{Float64}) = begin
    s = jax_test_plain(w, x)
    return s
end

# A plain helper's lowered code reads module globals (`M.f` is
# `getproperty(M, :f)`), builds `Val` tags, and forwards a Vararg method's
# arguments with a splat (`Core._apply_iterate`). StanBlocks' `@deffun`
# methods do all of it: `StanBlocks.jcall(Val{:f}(), _JuliaCallScope{M}(),
# args...)` finds `f` with `getglobal(M, :f)` and splats the arguments into it
# (snag jax-source-stanb-06917e13).
module JaxTestDispatch
struct Scope{M} end
callee(::Scope{M}, ::Val{name}) where {M,name} = getglobal(M, name)
call(tag::Val, scope::Scope, args::Vararg{Any,N}) where {N} = callee(scope, tag)(args...)
scaled(x, w) = JaxTestDispatch.call(Val{:*}(), Scope{Base}(), x, w)
applied(f, x) = f(x) + x
pair_sum(x, w) = (t = (x, w); +(t...))
end
jax_test_dispatch(w, x) =
    JaxTestDispatch.call(Val{:scaled}(), JaxTestDispatch.Scope{JaxTestDispatch}(), w, sum(x)) +
    JaxTestDispatch.call(Val(:applied), JaxTestDispatch.Scope{JaxTestDispatch}(), sin, w) +
    JaxTestDispatch.pair_sum(w, x[1])
@kernel jax_dispatch(w::Float64, x::Vector{Float64}) = begin
    s = jax_test_dispatch(w, x)
    return s
end

@traceable jax_test_count(x::AbstractVector, n::Integer) = begin
    acc = zero(eltype(x))
    for i in 1:n
        acc += x[i]
    end
    acc
end
@kernel jax_data_count(x::Vector{Float64}, n::Int) = begin
    s = jax_test_count(x, n)
    return s
end

# Guards over values known while JAX traces are decided then: a literal a
# caller passes to a spliced child, a shape, a helper of a literal. Their
# calls are NumPy's, which JAX does not stage (snag jax-source-liter-a9e6219e).
@kernel jax_guarded_shift(x, jitter) = begin
    jit = begin
        isfinite(jitter) && jitter >= 0 ||
            throw(ArgumentError("jitter must be finite and nonnegative, got $jitter"))
        Float64(jitter)
    end
    total = sum(x) + jit
end
@kernel jax_literal_guard(x::Vector{Float64}) = begin
    t = jax_guarded_shift(x, 1.0e-9)
    return t
end
@kernel jax_literal_guard_fails(x::Vector{Float64}) = begin
    t = jax_guarded_shift(x, -1.0)
    return t
end
@kernel jax_static_guards(x::Vector{Float64}) = begin
    scale = begin
        log(length(x)) >= 0 || throw(ArgumentError("x is empty"))
        log(length(x))
    end
    offset = begin
        log1mexp(-1.0) < 0 || throw(ArgumentError("log1mexp(-1) is not negative"))
        log1mexp(-1.0)
    end
    total = scale * sum(x) + offset
    return total
end

# A `:` dimension is the remaining length, also inside a dimension tuple and
# in a plain helper's lowered code (snag jax-source-resha-959acdfb).
jax_test_row(v) = reshape(v, 1, :)
@kernel jax_reshapes(x::Vector{Float64}, a::Float64) = begin
    row = reshape(a .* x, 1, :)
    cols = reshape(a .* x, :, 2)
    rows = reshape(a .* x, (2, :))
    same = reshape(cols, size(rows))
    lowered = jax_test_row(a .* x)
    total = sum(row .* row) + sum(cols[:, 2] .^ 2) + sum(rows[1, :]) + a * sum(same[2, :]) +
            sum(lowered)
    return total
end
@kernel jax_ragged_reshape(R::Vector{Vector{Float64}}, a::Float64) = begin
    cells = plate(R) do r
        sum(reshape(a .* r, 1, :))
    end
    total = sum(cells)
    return total
end
@kernel jax_two_colons(x::Vector{Float64}) = begin
    r = reshape(x, :, :)
    total = sum(r)
    return total
end

# Data preparation whose shapes follow the data's values (decision 1ooufd4):
# with `data`, it is `prepare_data`, host NumPy with Python control flow.
# Helpers with `break`, `continue` or several ranges record their source with
# `@_record_source`, as RKPPL's own preparation helpers do.
ReactiveKernels.@_record_source function jax_prep_codes(x::AbstractVector, levels::AbstractVector)
    codes = Vector{Int}(undef, length(x))
    for (i, v) in enumerate(x)
        c = 0
        for (j, lv) in enumerate(levels)
            if isequal(v, lv)
                c = j
                break
            end
        end
        codes[i] = c
    end
    return codes
end
ReactiveKernels.@_record_source function jax_prep_lanes(y::AbstractVector{<:Integer}, K)
    out = Int[]
    for (i, count) in enumerate(min.(y, K .- 1)), j in 1:count
        push!(out, i)
    end
    return out
end
ReactiveKernels.@_record_source function jax_prep_first(keys::AbstractVector)
    seen = Dict{eltype(keys),Int}()
    codes = zeros(Int, length(keys))
    for i in eachindex(keys)
        haskey(seen, keys[i]) && (codes[i] = seen[keys[i]]; continue)
        codes[i] = get!(seen, keys[i], length(seen) + 1)
    end
    return codes
end
ReactiveKernels.@_record_source function jax_prep_search(x::AbstractVector, target)
    found = 0
    i = 1
    while i <= length(x)
        if x[i] >= target
            found = i
            break
        end
        i += 1
    end
    return found
end
@kernel jax_prep(g::Vector{String}, y::Vector{Int}, theta::Vector{Float64}) = begin
    codes = jax_prep_codes(g, ["a", "b", "c"])
    lanes = jax_prep_lanes(y, 3)
    first = jax_prep_first(g)
    at = jax_prep_search(y, 2)
    total = sum(theta[codes]) + 2 * sum(theta[first]) + sum(lanes) * theta[2] + at * theta[1]
    return total
end
# A ragged value read through a plate, then flattened.
@kernel jax_prep_flat(R::Vector{Vector{Float64}}, a::Float64) = begin
    scaled = plate(R) do r
        a .* r
    end
    flat = reduce(vcat, scaled)
    total = sum(abs2, flat)
    return total
end
# A plate over the group index whose cells read a shared ragged input by it
# and allocate at its rows' lengths, then flattened.
@kernel jax_prep_index(R::Vector{Vector{Float64}}, a::Float64) = begin
    groups = eachindex(R)
    cells = plate(groups, Ref(R)) do i, rows
        (a .* ones(length(rows[i]))) .+ rows[i]
    end
    flat = reduce(vcat, cells)
    total = sum(flat .* flat)
    return total
end
# Data-only comprehensions, do-blocks, lets, short circuits, scans and plates.
@kernel jax_prep_misc(x::Vector{Float64}, theta::Float64) = begin
    positive = [v^2 for v in x if v > 0]
    kept = map(x) do v
        let w = v + 1
            w > 1 && v < 3 ? w : 0.0
        end
    end
    running = scan(x; init = 0.0) do acc, v
        next = acc + v
        (next, next)
    end
    doubled = plate(x) do v
        2 * v
    end
    total = theta * (sum(positive) + sum(kept) + sum(running) + sum(doubled))
    return total
end
# The flattening BRM emits (reactivekernels-use §4c): type tests decided
# while emitting, then `reduce(vcat, cells)`.
@kernel jax_prep_cells(R::Vector{Vector{Float64}}, a::Float64) = begin
    cells = plate(R) do r
        a .* r .+ 1
    end
    flat = eltype(cells) <: Number ? cells : eltype(cells) <: AbstractVector ?
        (isempty(cells) ? eltype(eltype(cells))[] : reduce(vcat, cells)) : cells
    total = sum(flat .* flat) + length(flat)
    return total
end
# Order on the host (snag jax-host-sort-un-0edfe976): the sorted distinct
# values of a data column, built with `push!` and an `isequal` run test, then
# each entry's 1-based position among them.
@traceable function jax_order_levels(x, extra)
    levels = Float64[]
    for j in eachindex(x)
        v = convert(Float64, x[j])
        if isempty(levels) || !isequal(v, last(levels))
            push!(levels, v)
        end
    end
    for j in eachindex(extra)
        push!(levels, extra[j])
    end
    unique!(sort!(levels))
end
@traceable function jax_order_positions(levels, x)
    idx = zeros(Int, length(x))
    for j in eachindex(x)
        idx[j] = searchsortedfirst(levels, x[j])
    end
    idx
end
# Julia's `isless` and `isequal` on signed zeros and NaN, which NumPy's own
# `sort`, `unique` and `searchsorted` do not follow.
@traceable function jax_order_signs(z)
    s = sort(z)
    o = copy(z)
    sort!(o)
    zeros_equal = 0
    for v in z
        if isequal(v, 0.0)
            zeros_equal += 1
        end
    end
    length(unique(z)) + 10 * searchsortedfirst(s, 0.0) + 100 * searchsortedlast(o, 0.0) +
        1000 * zeros_equal + 10000 * length(unique!(sort(z)))
end
@kernel jax_prep_order(x::Vector{Float64}, extra::Vector{Float64}, z::Vector{Float64},
                       theta::Vector{Float64}) = begin
    levels = jax_order_levels(x, extra)
    idx = jax_order_positions(levels, x)
    upto = [searchsortedlast(levels, v) for v in x]
    signs = jax_order_signs(z)
    total = sum(theta[idx]) + sum(levels) + sum(upto) * theta[1] + signs * theta[2]
    return total
end
# `unique!` of a NumPy array, which keeps its length: no host translation, and
# the JAX functions cannot compute the recipe either.
@traceable function jax_order_dedupe(x)
    v = sort(x)
    unique!(v)
end
@kernel jax_prep_unique_array(x::Vector{Float64}, a::Float64) = begin
    d = jax_order_dedupe(x)
    total = a * sum(d)
    return total
end
# The shape of a broadcast of data arrays from their axes: `axes(x)` and
# `Broadcast.broadcast_shape` run in `prepare_data` (snag
# jax-source-of-a-30375424).
@traceable function jax_broadcast_count(x, y)
    shape = Base.Broadcast.broadcast_shape(axes(x), axes(y))
    length(shape[1]) * length(shape[2])
end
@kernel jax_prep_axes(x::Matrix{Float64}, y::Vector{Float64}, a::Float64) = begin
    n = jax_broadcast_count(x, y)
    total = a * n
    return total
end
# A plate over a tuple's positions whose fields differ in type: integer and
# string labels with their levels. Find each label among its sorted levels.
@traceable function jax_tuple_level_positions(labels, source)
    levels = sort(unique(source))
    lookup = Dict{eltype(levels),Int}()
    for k in 1:length(levels)
        lookup[levels[k]] = k
    end
    positions = zeros(Int, length(labels))
    for r in 1:length(labels)
        positions[r] = get(lookup, labels[r], 0)
    end
    positions
end
@kernel jax_tuple_positions(a::Float64, g1::Vector{Int}, g2::Vector{String},
                            l1::Vector{Int}, l2::Vector{String}) = begin
    groups = (g1, g2)
    levels = (l1, l2)
    positions = plate(1:length(groups)) do j
        jax_tuple_level_positions(groups[j], levels[j])
    end
    total = a * sum(positions[1]) + a * a * sum(positions[2])
    return total
end
# The same plate over positions the data give.
@kernel jax_tuple_positions_at(a::Float64, js::Vector{Int}, g1::Vector{Int},
                               g2::Vector{String}, l1::Vector{Int}, l2::Vector{String}) = begin
    groups = (g1, g2)
    levels = (l1, l2)
    positions = plate(js) do j
        jax_tuple_level_positions(groups[j], levels[j])
    end
    total = a * sum(positions[1]) + a * a * sum(positions[end])
    return total
end
# Zero skips the lookup. A tuple bound check belongs inside the else arm.
@kernel jax_guarded_tuple(a::Float64, js::Vector{Int}, g1::Vector{Int}, g2::Vector{String}) = begin
    groups = (g1, g2)
    sizes = plate(js) do j
        if j == 0
            0
        else
            length(groups[j])
        end
    end
    total = a * sum(sizes)
    return total
end

# Group projection: each basis column less the coefficient rows of
# every grouping at its labels' positions. A plate over a data length (the
# columns) whose cell reads no tuple at its own index keeps one cell; the
# coefficient matrices, of different row counts, share one type.
@kernel jax_tuple_projection(a::Float64, X::Matrix{Float64}, g1::Vector{Int},
                             g2::Vector{String}, l1::Vector{Int}, l2::Vector{String},
                             C1::Matrix{Float64}, C2::Matrix{Float64}) = begin
    projection = (; levels = (l1, l2), coefficients = (C1, C2))
    groups = (g1, g2)
    positions = plate(1:length(groups)) do j
        jax_tuple_level_positions(groups[j], projection.levels[j])
    end
    columns = plate(1:size(X, 2)) do b
        offsets = plate(1:length(groups)) do j
            projection.coefficients[j][positions[j], b]
        end
        X[:, b] - sum(offsets)
    end
    total = a * sum(sum(columns))
    return total
end

# Each step writes only its own row of several arrays, using scalar
# helper calls with lazy branches and a runtime check.
@traceable function jax_row_mode(v, t, p)
    t >= 0 || throw(DomainError(t, "negative time"))
    e = t == 0.0 ? 1.0 : exp(-v * t)
    return (e, -t * e, p * e, e * e, -v * e)
end
@traceable function jax_row_partials(ts, p)
    n = length(ts)
    amounts = Vector{Float64}(undef, n)
    jac = Matrix{Float64}(undef, n, 5)
    dt = Vector{Float64}(undef, n)
    for i in eachindex(ts)
        a = jax_row_mode(p, ts[i], 2.0)
        b = jax_row_mode(2p, ts[i], 3.0)
        amounts[i] = a[1] + b[1]
        for j in 1:3
            jac[i, j] = j * (a[1] - b[1]) + a[2] * b[2]
        end
        jac[i, 4] = a[3] + b[3]
        jac[i, 5] = a[4] + b[4]
        dt[i] = a[5] + b[5]
    end
    return amounts, jac, dt
end
@kernel jax_row_steps(p::Float64, ts::Vector{Vector{Float64}}) = begin
    per = plate(ts) do t
        r = jax_row_partials(t, p)
        sum(r[1]) + sum(r[2]) + sum(r[3])
    end
    total = sum(per)
    return total
end
# Each row keeps the second column from the allocation, even though its
# initializer was rebound before the loop.
@traceable function jax_row_partial(ts, p)
    n = length(ts)
    a = p
    rows = fill(a, n, 2)
    a = 2p
    for i in 1:n
        rows[i, 1] = a * ts[i]
    end
    rows
end
@kernel jax_partial_rows(p::Float64, ts::Vector{Vector{Float64}}) = begin
    per = plate(ts) do t
        sum(jax_row_partial(t, p))
    end
    total = sum(per)
    return total
end

# Steps that read another step's row, or carry a scalar, stay in order.
@traceable function jax_row_previous(ts, p)
    n = length(ts)
    amounts = zeros(n)
    for i in 1:n
        amounts[i] = (i > 1 ? amounts[i - 1] : 0.0) + p * ts[i]
    end
    amounts
end
@traceable function jax_row_running(ts, p)
    n = length(ts)
    amounts = zeros(n)
    s = 0.0
    for i in 1:n
        s = s + p * ts[i]
        amounts[i] = s
    end
    amounts
end
@kernel jax_row_dependent(p::Float64, ts::Vector{Vector{Float64}}) = begin
    per = plate(ts) do t
        sum(jax_row_previous(t, p)) + sum(jax_row_running(t, p))
    end
    total = sum(per)
    return total
end

# A plate cell's data-only recipes that only the host computes (snag
# jax-source-cell-a3ec8540): each group's sorted distinct values and each
# entry's position among them, read by a plate over the distinct values with
# a parameter. Over ragged groups, over the group index with gathered rows,
# and over a parameter vector with the data passed whole (once, not per cell).
@kernel jax_cell_order(X::Vector{Vector{Float64}}, Y::Vector{Vector{Float64}}, k::Float64) = begin
    per = plate(X, Y) do x, y
        levels = jax_order_levels(x, x)
        idx = jax_order_positions(levels, x)
        decay = plate(levels) do d
            exp(-k * d)
        end
        sum(abs2, y .- decay[idx])
    end
    total = sum(per)
    return total
end
@kernel jax_cell_order_rows(x::Vector{Float64}, R::Vector{Vector{Int}}, k::Float64) = begin
    per = plate(eachindex(R), Ref(R), Ref(x)) do i, rs, xs
        v = xs[rs[i]]
        levels = jax_order_levels(v, v)
        idx = jax_order_positions(levels, v)
        decay = plate(levels) do d
            exp(-k * d)
        end
        sum(abs2, v .- decay[idx])
    end
    total = sum(per)
    return total
end
@kernel jax_cell_order_shared(theta::Vector{Float64}, x::Vector{Float64}) = begin
    per = plate(theta, Ref(x)) do t, xs
        levels = jax_order_levels(xs, xs)
        t * sum(levels) + t^2 * length(levels)
    end
    total = sum(per)
    return total
end
# The same through a kernel called by another kernel (both spliced into the
# cell), over the group index with the tables passed whole: the distinct
# values' plate and a scan over each group's positions stay in the cell.
@kernel jax_cell_inner(x, w, k) = begin
    levels = jax_order_levels(x, x)
    idx = jax_order_positions(levels, x)
    decay = plate(levels) do d
        exp(-k * d)
    end
    trace = scan(idx, w; init = 0.0) do carry, s, a
        next = carry * decay[s] + a
        (next, next)
    end
    return trace
end
@kernel jax_cell_outer(x, w, k) = begin
    inner = jax_cell_inner(x, w, k)
    return inner
end
@kernel jax_cell_nested(XS::Vector{Vector{Float64}}, WS::Vector{Vector{Float64}},
                        Y::Vector{Vector{Float64}}, k::Float64) = begin
    per = plate(eachindex(XS), Ref(XS), Ref(WS), Ref(Y)) do i, xs, ws, ys
        v = jax_cell_outer(xs[i], ws[i], k)
        sum(abs2, ys[i] .- v)
    end
    total = sum(per)
    return total
end
# A cell recipe neither the host nor the functions compute.
@kernel jax_cell_unique_array(X::Vector{Vector{Float64}}, a::Float64) = begin
    per = plate(X) do x
        d = jax_order_dedupe(x)
        a * sum(d)
    end
    total = sum(per)
    return total
end

# A plate cell reads a shared data integer `H` beside a parameter (snag
# jax-source-refus-206a8219): a range, an allocation and a helper's loop to
# `H`. Each recipe reads `t`, so `prepare_data` cannot compute it; `H` is
# known while tracing in the cell as outside it.
@traceable function jax_shared_tail(t, x, n)
    s = zero(t)
    for i in 2:n
        s += t * x[i]
    end
    s
end
@kernel jax_cell_shared_length(theta::Vector{Float64}, x::Vector{Float64}, H::Int) = begin
    per = plate(theta, Ref(x)) do t, xs
        g = sum(t * xs[i] for i in 2:H)
        v = fill(t, H)
        g + jax_shared_tail(t, xs, H) + sum(v)^2
    end
    total = sum(per)
    return total
end

# A gather through a ragged integer row is padded as the row is, so the
# cell's reduction counts its valid entries only (snag jax-ragged-index-b8420d16):
# by the group index, by the row itself, and through `view` (the call form).
@kernel jax_gather_indexed(x::Vector{Float64}, R::Vector{Vector{Int}}, a::Float64) = begin
    lp = plate(eachindex(R), Ref(R), Ref(x)) do i, rs, xs
        sum(a .* xs[rs[i]] .^ 2)
    end
    total = sum(lp)
    return total
end
@kernel jax_gather_rows(x::Vector{Float64}, R::Vector{Vector{Int}}, a::Float64) = begin
    lp = plate(R, Ref(x), Ref(a)) do r, xs, a
        v = xs[r]
        w = view(xs, r)
        sum(abs2, v) + dot(v, w) + v' * w + a * prod(v) + length(w)
    end
    total = sum(lp)
    return total
end
# Reductions of a ragged row itself that take a function or two operands.
@kernel jax_ragged_row_sums(a::Float64, Y::Vector{Vector{Float64}}) = begin
    lp = plate(Y, Ref(a)) do y, a
        w = a .* y
        sum(abs2, w) + dot(w, y) + w' * y
    end
    total = sum(lp)
    return total
end
# Reductions of padded matrices (snag jax-source-sum-c-bcfa9d53). A ragged
# row after a scalar, broadcast against a row of means, pads the first axis of
# the matrix (a mixture law over a feature vector of any length); reductions
# along it read the row's entries only, along the other axis they keep it.
@kernel jax_padded_matrix_axes(m::Vector{Float64}, Y::Vector{Vector{Float64}}, c::Float64) = begin
    lp = plate(Y, Ref(m), Ref(c)) do y, ms, cs
        x = vcat(cs, y)
        cell = -0.5 .* (x .- ms') .^ 2 .- log.(1.5 .+ ms')
        score = vec(sum(cell; dims = 1))
        peak = maximum(score)
        rows = vec(maximum(cell; dims = 2))
        flat = vec(cell)
        least = minimum(cell; dims = 1)
        across = sum(cell'; dims = 1)
        peak + log(sum(exp.(score .- peak))) + sum(rows) + sum(flat .* flat[end]) +
            sum(least) + sum(across) + sum(cell) + maximum(cell) + sum(abs2, cell)
    end
    total = sum(lp)
    return total
end
# An outer product of a padded vector with itself is padded along both axes.
@kernel jax_padded_matrix_outer(a::Float64, Y::Vector{Vector{Float64}}) = begin
    lp = plate(Y, Ref(a)) do y, as
        x = as .* y
        xx = x * x'
        rows = prod(xx ./ 2 .+ 1; dims = 2)
        sum(sum(xx; dims = 1)) + sum(rows) + sum(vec(xx))
    end
    total = sum(lp)
    return total
end
# Keep the design columns when each group selects its own rows.
@kernel jax_gather_matrix_rows(M::Matrix{Float64}, R::Vector{Vector{Int}}, b::Vector{Float64}) = begin
    lp = plate(R, Ref(M), Ref(b)) do r, Ms, bs
        sum(Ms[r, :] * bs)
    end
    total = sum(lp)
    return total
end
@kernel jax_gather_matrix_contractions(M::Matrix{Float64}, R::Vector{Vector{Int}}, b::Vector{Float64}) = begin
    lp = plate(R, Ref(M), Ref(b)) do r, Ms, bs
        X = view(Ms, r, :)
        w = Ms[r, 1] .+ X * bs
        sum(abs2, X) + sum(X' * w) + sum(w' * X) + sum(permutedims(X) * w) +
            sum(permutedims(X, (2, 1)) * w)
    end
    total = sum(lp)
    return total
end
@kernel jax_gather_matrix_columns(M::Matrix{Float64}, R::Vector{Vector{Int}}) = begin
    terms = plate(R, Ref(M)) do r, Ms
        sum(Ms[:, r])
    end
    total = sum(terms)
    return total
end
@kernel jax_gather_matrix_cartesian(M::Matrix{Float64}, R::Vector{Vector{Int}}) = begin
    terms = plate(R, Ref(M)) do r, Ms
        sum(Ms[r, r])
    end
    total = sum(terms)
    return total
end
# A broadcast `isequal` on the host: its generated scalar helper must not
# take the name of the fixed `_rk_isequal` helper's host twin.
@kernel jax_prep_isequal(g::Vector{String}, theta::Float64) = begin
    hits = isequal.(g, "b")
    total = theta * sum(hits)
    return total
end
# `get!` as a statement: its write runs although its value is discarded.
ReactiveKernels.@_record_source function jax_prep_declared(x::AbstractVector, levels::AbstractVector)
    positions = Dict{eltype(levels),Int}()
    for (j, lv) in enumerate(levels)
        get!(positions, lv, j)
    end
    codes = zeros(Int, length(x))
    for (i, v) in enumerate(x)
        codes[i] = get(positions, v, 0)
    end
    return codes
end
@kernel jax_prep_declared_sum(g::Vector{String}, theta::Vector{Float64}) = begin
    codes = jax_prep_declared(g, ["c", "a", "b"])
    total = sum(theta[codes] .^ 2)
    return total
end
# Data-only reshapes with a `:` dimension (BRM's GP pair locations).
@kernel jax_prep_reshapes(x::Vector{Float64}, a::Float64) = begin
    row = reshape(x, 1, :)
    rows = reshape(x, (2, :))
    total = a * sum(row .* row) + a^2 * sum(rows[1, :])
    return total
end
# A count-then-fill row partition (BRM's): the elements of a list of arrays
# the source allocates are written in place, with no copy.
@traceable function jax_prep_fill(groups::AbstractVector, cells::AbstractVector)
    lookup = Dict{eltype(cells),Int}()
    for k in eachindex(cells)
        lookup[cells[k]] = k
    end
    counts = zeros(Int, length(cells))
    for r in eachindex(groups)
        i = get(lookup, groups[r], 0)
        if i != 0
            counts[i] += 1
        end
    end
    rows = [Vector{Int}(undef, counts[k]) for k in eachindex(cells)]
    for k in eachindex(counts)
        counts[k] = 0
    end
    for r in eachindex(groups)
        i = get(lookup, groups[r], 0)
        if i != 0
            counts[i] += 1
            rows[i][counts[i]] = r
        end
    end
    rows
end
@kernel jax_prep_partition(groups::Vector{String}, cells::Vector{String}, a::Float64) = begin
    rows = jax_prep_fill(groups, cells)
    sizes = plate(rows) do r
        a * length(r) + sum(r)
    end
    total = sum(sizes)
    return total
end
# Elements written in a list whose arrays the source did not allocate itself
# (here arithmetic on an input's rows): the list and its elements are copied
# first, as an input array is before its first write.
@traceable function jax_prep_rescale(R::AbstractVector)
    rows = [2 .* R[k] for k in eachindex(R)]
    for k in eachindex(rows)
        for j in eachindex(rows[k])
            rows[k][j] = rows[k][j] * j
        end
    end
    rows
end
@kernel jax_prep_rescaled(R::Vector{Vector{Float64}}, a::Float64) = begin
    rows = jax_prep_rescale(R)
    cells = plate(rows) do r
        a * sum(r)
    end
    total = sum(cells)
    return total
end
# Conditions decided while emitting (type tests, a tuple's length) take their
# arm alone in an `if`, `elseif`, `? :`, `&&` and `||`: the untaken arms have
# no method for string labels (`Int128` of a string).
@traceable jax_prep_label_span(x::AbstractVector) = Int128(maximum(x)) - Int128(minimum(x))
@traceable function jax_prep_label_count(x::AbstractVector, axes::Tuple)
    if eltype(x) <: Integer
        n = Int(jax_prep_label_span(x)) + length(x)
    elseif length(axes) > 0
        n = Int(jax_prep_label_span(x))
    else
        n = length(x)
    end
    length(axes) > 0 && jax_prep_label_span(x) > 0 && (n = 0)
    wide = eltype(x) <: AbstractString || jax_prep_label_span(x) > 4
    m = eltype(x) <: Integer ? jax_prep_label_span(x) : 2
    n + m + 10 * wide
end
@kernel jax_prep_labels(g::Vector{String}, a::Float64) = begin
    n = jax_prep_label_count(g, ())
    total = a * n
    return total
end
@kernel jax_prep_int_labels(g::Vector{Int}, a::Float64) = begin
    n = jax_prep_label_count(g, ())
    total = a * n
    return total
end

# A derivative rule called from a plate cell: the JAX module computes its
# primal cut, whose operations a lowering's table holds as source records.
@kernel jax_rule_graph(a::Float64, b::Float64) = begin
    s::Float64 = a + b
    e::Float64 = exp(a * b)
    y::Float64 = e + log(s)
    dy_da::Float64 = b * e + 1 / s
    dy_db::Float64 = a * e + 1 / s
    return y, dy_da, dy_db
end
const jax_test_rule = scalar_derivative_rule(jax_rule_graph; primal = :y,
    partials = (a = :dy_da, b = :dy_db), name = :jax_test_rule)
@kernel jax_rule_plate(x::Vector{Float64}, a::Float64) = begin
    lp = plate(x) do xi
        jax_test_rule(a, xi)
    end
    total = sum(lp)
    return total
end
# `view(v, :)` in a plain helper's lowered code (a whole-axis slice).
jax_test_row(v::AbstractVector) = reshape(view(v, :), 1, length(v))
@kernel jax_view_row(x::Vector{Float64}, a::Float64) = begin
    r = jax_test_row(a .* x)
    total = sum(r * transpose(r))
    return total
end

# A kernel object whose method calls its own endpoint in a lazy arm (the
# shape of a location-scale family's CDF): the arm's source captures the
# prepared endpoint, and a cell that reaches it through another branch (a
# censoring bound) calls the generated body that unpacks those captures.
@kernel jax_obj_square() = begin
    logcdf(z::Float64)::Float64 = -z^2
end
@kernel jax_obj_scaled(standard, location::Float64, scale::Float64) = begin
    standardized(x::Float64)::Float64 = (x - location) / scale
    logcdf(x::Float64)::Float64 = begin
        z::Float64 = scale == 0 && x == location ? inv(scale) : standardized(x)
        standard.logcdf(z)
    end
end
@kernel jax_obj_law = jax_obj_scaled(jax_obj_square)
@kernel jax_obj_scores(x::Vector{Float64}, location::Float64, scale::Float64) = begin
    values = plate(x) do xi
        jax_obj_law(location, scale).logcdf(xi)
    end
    total = sum(values)
    return total
end
@kernel jax_obj_bounded(x::Vector{Float64}, location::Float64, scale::Float64, lo::Float64) = begin
    values = plate(x) do xi
        xi <= lo ? jax_obj_law(location, scale).logcdf(lo) : -(xi - location)^2
    end
    total = sum(values)
    return total
end

# A scan's per-step outputs that are tuples or named tuples (held as the
# tuple of their columns), read by a generator, by an element (`out[end]`)
# and by field; a scan seeded by `merge`; a reduction over `dims`.
@kernel jax_scan_tuple(xs::Vector{Float64}, a::Float64) = begin
    out = scan(xs; init = 0.0) do c, x
        n = a * c + x
        (n, (n, n * n))
    end
    total = sum(o[2] for o in out)
    return total
end
@kernel jax_scan_named(xs::Vector{Float64}, a::Float64) = begin
    out = scan(xs; init = 0.0) do c, x
        n = a * c + x
        (n, (level = n, square = n * n))
    end
    total = sum(o.square for o in out) + out[end].level
    return total
end
@kernel jax_scan_merge(xs::Vector{Float64}, a::Float64, u0::Float64) = begin
    init = (u = u0,)
    out = scan(xs; init = merge(init, (b = 0.0,))) do c, x
        n = (u = a * c.u + x, b = c.b + x)
        (n, n.u + n.b)
    end
    total = sum(out)
    return total
end
@kernel jax_dims(M::Matrix{Float64}, a::Float64) = begin
    f = vec(sum(a .* M; dims = 2)) .+ vec(maximum(M; dims = 1))[1]
    total = sum(f .^ 2)
    return total
end
# Straight-line plain helpers, translated from their lowered code: `end` in an
# index (`lastindex`), a dimension a helper returns, and a dotted literal
# power; and `cumsum` along a dimension (snag `jax-source-simpl-249ccdc6`).
jax_test_axis() = 1
jax_test_head(M) = M[1:(end - 1), :]
jax_test_rows(M) = size(M, jax_test_axis())
jax_test_squares(M) = sum(M .^ 2)
@kernel jax_plain_shapes(a::Float64, M::Matrix{Float64}) = begin
    C = cumsum(jax_test_head(a .* M); dims = 1)
    total = jax_test_squares(C) + jax_test_rows(M) * a
    return total
end

# `logsumexp` along each axis of a matrix, which keeps that axis of length
# one (RKPPL's simplex slices normalize each column so).
@kernel jax_lse_dims(a::Float64, M::Matrix{Float64}) = begin
    columns = logsumexp(a .* M; dims = 1)
    rows = logsumexp(M .- a; dims = 2)
    total = sum(columns .^ 2) + sum(rows .* a) + sum(a .* M .- columns)
    return total
end

# RK's tie-exact `logaddexp` (mixture densities) and integer `div` (a mode
# index `div(b - 1, k) % m + 1`).
@kernel jax_tie_div(x::Vector{Float64}, a::Float64, k::Int) = begin
    lse = plate(x) do xi
        ReactiveKernels._tie_exact_logaddexp(a * xi, -xi)
    end
    q = div(length(x) - 1, k) % 3 + 1
    total = sum(lse) + q * a
    return total
end

# Scans whose step reads the outputs so far (`history`): a vector of leading
# entries, and a scalar fill read up to the step's own index.
@kernel jax_history_leading(xs::Vector{Float64}, a::Float64) = begin
    ys = scan(xs; init = 0.0, history = [1.0, 2.0]) do carry, x, earlier
        (carry, a * x + sum(earlier))
    end
    total = sum(ys .^ 2)
    return total
end
@kernel jax_history_indexed(xs::Vector{Float64}, a::Float64) = begin
    ys = scan(xs, eachindex(xs); init = 0.0, history = 0.0) do carry, x, j, earlier
        s = sum(earlier[i] * a for i in 1:j-1; init = 0.0)
        (carry + x, x + s)
    end
    total = sum(ys)
    return total
end

# RK's stable rewrites (`simplify`) on an emitted recipe, as native: an
# authored `log(exp(a))` stays finite where `exp(a)` overflows.
@kernel jax_stable(a::Float64) = begin
    total = log(exp(a)) + log1p(exp(a))
    return total
end
# `log(exp(a) + exp(b))` is the tie-exact log-add-exp, as native.
@kernel jax_stable_add(a::Float64, b::Float64) = begin
    total = log(exp(a) + exp(b))
    return total
end
# Across statements: a statement computing an input of another is its
# definition there, as in native's inlined body.
@kernel jax_stable_across(a::Float64) = begin
    v = exp(a)
    p = logistic(a)
    total = log(v) + 2 * log1p(-p)
    return total
end
# `1 - logistic(a)` as `exp(-softplus(a))`, as native: finite and accurate
# where the written complement cancels to zero.
@kernel jax_stable_complement(a::Float64) = begin
    p = logistic(a)
    total = 1 - p
    return total
end
# The same rules over dotted calls, as a vector program spells them (a
# mean-precision Beta's second shape `(1 .- p) .* k`): a dotted call is read
# at its lazy broadcast node, as native lowers it (snag
# `jax-export-leave-88e5501b`). Across statements, inline, and with a scalar
# definition read by a dotted call.
@kernel jax_stable_dotted_complement(a::Vector{Float64}, k::Vector{Float64}) = begin
    p = logistic.(a)
    q = (1 .- p) .* k
    total = sum(q)
    return total
end
@kernel jax_stable_dotted(a::Vector{Float64}, y::Vector{Float64}) = begin
    total = sum(log.(exp.(a)) .+ log1p.(exp.(a)) .+ y ./ exp.(a)) +
            sum(log.(1 .- logistic.(a))) + log(sum(exp.(a)))
    return total
end
@kernel jax_stable_dotted_powers(a::Vector{Float64}) = begin
    v = exp.(a)
    total = sum(sqrt.(v)) + sum(v .^ -2) + sum(v .- 1)
    return total
end
# Dotted literal integer powers of a float array, of its exponential (which
# keeps the power for exponents above 1), and of an integer array, whose
# negative literal power is a float.
@kernel jax_literal_dotted_powers(a::Vector{Float64}) = begin
    total = sum(a .^ 2) + sum(a .^ 3) + sum(a .^ 5) + sum(a .^ -1) + sum(a .^ -2) +
            sum(exp.(a) .^ 2)
    return total
end
@kernel jax_literal_integer_powers(k::Vector{Int}) = begin
    total = sum(k .^ 2) + sum(k .^ -2) + sum(k .^ 0)
    return total
end
# A lazy arm's read of a value computed before the branch, as native rewrites
# a leaf arm: the arm stays lazy, and reads `a` instead of `p`.
@kernel jax_stable_arm(a::Float64) = begin
    p = logistic(a)
    total = a > 0 ? log1p(-p) : log(p)
    return total
end
# Powers of an exponential: the stable `_rk_pow_of(exp, a, Val(-2))` reads its
# method's `where` parameter `k`; `sqrt(exp(a))` is `exp(a / 2)`, finite at
# a = 800, where `exp(a)` overflows.
@kernel jax_stable_square(a::Float64) = begin
    v = exp(a)
    total = v^-2 + sqrt(v)
    return total
end
@kernel jax_stable_sqrt(a::Float64) = begin
    v = exp(a)
    total = sqrt(v)
    return total
end

# A cell needs both the outer definition for log(exp(a)) and the shared
# prepared length for its allocation. Neither may erase the other.
@kernel jax_stable_static_cell(a::Float64, x::Vector{Float64}, H::Int) = begin
    v = exp(a)
    per = plate(x) do xi
        z = log(v)
        sum(fill(z + xi, H))
    end
    total = sum(per)
    return total
end

# A scan step output with vector fields (a K-state filter's `(lpd, w, m)`):
# each vector field stacks as the (steps, K) array of rows.
@kernel jax_scan_vector_fields(ys::Vector{Float64}, w0::Vector{Float64}, a::Float64) = begin
    K = length(w0)
    steps = scan(ys; init = (m = a .* w0, w = w0)) do st, y
        nm = [0.5 * st.m[k] + a * y * k for k in 1:K]
        raw = [st.w[k] * exp(-0.5 * (y - nm[k])^2) for k in 1:K]
        lp = log(sum(raw))
        nw = [raw[k] / sum(raw) for k in 1:K]
        ((m = nm, w = nw), (lpd = lp, w = nw, m = nm))
    end
    total = sum(s.lpd for s in steps) + sum(steps[end].w .* steps[end].m)
    return total
end

# Recorded `@inline` helpers (`@_record_source`): a shape test with `in` and
# `&&`, decided while tracing, and a fold over a data length, run as a loop.
ReactiveKernels.@_record_source @inline jax_fits(x, n) = ndims(x) <= 2 && size(x, 1) in (1, n)
ReactiveKernels.@_record_source @inline function jax_fold(x, n)
    total = x[1]
    for i in 2:n
        total = ReactiveKernels._tie_exact_logaddexp(total, x[i])
    end
    total
end
@kernel jax_shape_fold(x::Vector{Float64}, a::Float64) = begin
    n = length(x)
    checked = jax_fits(x, n) ? a .* x : throw(DimensionMismatch("x must have n rows"))
    total = jax_fold(checked, n)
    return total
end
# Log-sum-exp terms whose inputs are all -Inf (snag jax-grad-of-the-3dac142a:
# a hidden-Markov state that no move reaches, log weight -Inf): such a term is
# -Inf, the next one absorbs it, and the gradient stays finite, as natively.
# A plate cell with both `logaddexp`s, and the fold above over a data length.
@kernel jax_unreached_cells(x::Vector{Float64}, a::Float64, w::Vector{Float64}) = begin
    cells = plate(eachindex(x)) do i
        unreached = ReactiveKernels._tie_exact_logaddexp(a * x[i] + w[i], w[i])
        also = logaddexp(a * x[i] + w[i], w[i])
        ReactiveKernels._tie_exact_logaddexp(a * x[i], unreached) + logaddexp(-a, also)
    end
    total = sum(cells)
    return total
end
@kernel jax_unreached_fold(x::Vector{Float64}, a::Float64, w::Vector{Float64}) = begin
    terms = a .* x .+ w
    total = logaddexp(-a, jax_fold(terms, length(terms)))
    return total
end
# The same through `logsumexp`: of a plate it reads alone (native streams it)
# and of a broadcast, -Inf when every entry is.
@kernel jax_unreached_lse(x::Vector{Float64}, a::Float64, w::Vector{Float64}) = begin
    cells = plate(eachindex(x)) do i
        a * x[i] + w[i]
    end
    streamed = logsumexp(cells)
    direct = logsumexp(a .* x .+ w)
    total = logaddexp(a, streamed) + logaddexp(-a, direct)
    return total
end
# `logsumexp` of a tuple of candidate log densities, a two-component mixture
# law's: alone, with an integer entry, and per cell of a plate.
@kernel jax_tuple_lse(a::Float64, b::Float64) = begin
    result = logsumexp((a, b))
    return result
end
@kernel jax_tuple_lse_mixed(a::Float64, b::Float64, k::Int) = begin
    result = logsumexp((a, b, k))
    return result
end
@kernel jax_tuple_mixture(mu::Float64, y::Vector{Float64}, nu::Float64, w::Float64) = begin
    lp = plate(y) do yi
        logsumexp((log(w) - 0.5 * (yi - mu)^2, log1p(-w) - 0.5 * (yi - nu)^2))
    end
    total = sum(lp)
    return total
end
# The other reductions of a numeric tuple, of mixed element types too.
@kernel jax_tuple_reductions(a::Float64, b::Float64, n::Int) = begin
    total = sum((a, n)) + maximum((a, b)) + minimum((a, b, n)) + prod((a, b, n))
    return total
end
# Julia's unit indices: past a vector's rank (a literal and a computed one),
# of a number, and `size` past the rank; `dropdims` of a summed axis.
@kernel jax_unit_index(x::Vector{Float64}, a::Float64) = begin
    cells = plate(eachindex(x)) do i
        x[i, 1] * a[1, 1] + x[i, (i - 1) ÷ length(x) + 1] + size(x, 2)
    end
    M = reshape(cells, 2, length(cells) ÷ 2)
    total = sum(dropdims(sum(M; dims = 1); dims = 1) .^ 2)
    return total
end
# `stack` in `prepare_data`: on the host a plate of vectors is a list of
# arrays (BRM's HSGP basis, `raw_basis[:, b]`).
@kernel jax_prep_stack(x::Vector{Float64}, a::Float64) = begin
    rows = plate(x) do xi
        plate(1:3) do b
            xi * b
        end
    end
    M = stack(rows; dims = 1)
    col = M[:, 2]
    total = a * sum(col)
    return total
end
# Program-level kernels a data-only definition calls, as Julia runs it,
# `prepare(spec)(args...)` (snag jax-source-data-ee25db34): a guarded running
# mean, and positions among sorted levels by a plate whose cell calls a
# `@traceable` search.
@kernel jax_kspec_mean(values) = begin
    mean = begin
        isempty(values) && throw(ArgumentError("at least one value"))
        fitted = float(values[1])
        for count in 2:length(values)
            fitted += float(values[count]) / count - fitted / count
        end
        fitted
    end
    return mean
end
@traceable function jax_kspec_position(levels, value)
    lo, hi = 1, length(levels)
    while lo < hi
        mid = (lo + hi) ÷ 2
        if levels[mid] < value
            lo = mid + 1
        else
            hi = mid
        end
    end
    lo
end
@kernel jax_kspec_positions(values, sorted_levels) = begin
    positions = plate(values) do value
        jax_kspec_position(sorted_levels, value)
    end
    return positions
end
@kernel jax_kspec_model(theta::Vector{Float64}, x::Vector{Float64}, xm::Float64,
                        pos::Vector{Int}) = begin
    total = sum(abs2, theta[1] .* (x .- xm) .+ theta[1 .+ pos])
    return total
end

@testset "jax_source: structure" begin
    src = jax_source(jax_plate_scan; have = (:a, :y, :x, :b, :logsigma), want = :total)
    text = string(src)
    @test only(src.functions).name == "kernel"
    @test first.(only(src.functions).inputs) == ["a", "y", "x", "b", "logsigma"]
    @test occursin("jax.vmap(", text)
    @test occursin("jax.lax.scan(", text)
    @test occursin("jax.lax.cond(", text)
    # Nothing iterates in Python: every loop is a JAX loop primitive, so the
    # module is the same program for every data length.
    @test !occursin(r"^\s*for "m, text)
    loop = string(jax_source(jax_loop; have = (:rho, :R, :kappa), want = :s))
    @test occursin("_rk_recurring_rows(position", loop) && occursin("jax.lax.scan(", loop)
    @test !occursin(r"^\s*for "m, loop)
    generators = string(jax_source(jax_generators; have = (:w, :x), want = :t))
    # Elements of one expression are `lambda`s, named nowhere (RK 0.1.246).
    @test occursin("jax.vmap(lambda ", model_code(generators))
    @test !occursin(r"(?m)^\s*def element", generators)
    @test occursin("jnp.where(kept", generators)
    @test !occursin(r"^\s*for "m, generators)
    @test ReactiveKernels._traceable_source(typeof(jax_test_recorded), Float64) !== nothing
    @test occursin("logarithm above one", string(@doc jax_test_recorded))
    checked = string(jax_source(jax_checked; have = (:x,), want = :m))
    @test occursin("jax.debug.callback(", checked)
    @test occursin("_rk_check(jnp.logical_or(", checked)
    traced = string(jax_source(jax_traced; have = (:x,), want = :y))
    @test occursin("jax.lax.fori_loop(", traced)
    @test occursin("jax.lax.cond(", traced)
    @test occursin("jax.lax.while_loop(", string(jax_source(jax_doubling; have = (:x,), want = :y)))
    # A tuple carry enters the loop as a tuple of coerced elements, the
    # structure the body returns, never as one array of the tuple.
    tupled = string(jax_source(jax_tuple_loop; have = (:w, :x, :n), want = :t))
    @test occursin(r"\(\(jnp\.asarray\((\w+)\[0\], dtype=jnp\.float64\), jnp\.asarray\(\1\[1\], dtype=jnp\.float64\)\),\)",
                   tupled)
    @test !occursin(r"jnp\.asarray\(s(?:_\d+)?, ", tupled)
    named = string(jax_source(jax_named_loop; have = (:w,), want = :t))
    @test occursin("jnp.asarray(s[1], dtype=jnp.int64)", named)
    # Past a row's length a step keeps the tuple carry as it is (a lazy
    # branch; `jnp.where` of a tuple would stack it into an array).
    rows = string(jax_source(jax_tuple_rows; have = (:a, :R), want = :total))
    @test occursin("jax.lax.cond(kept, step_body, lambda c: c, carry)", rows)
    @test !occursin("jnp.where(t <= ", rows)
    @test occursin("jax.lax.while_loop(", string(jax_source(jax_tuple_while; have = (:x,), want = :t)))
    plain = string(jax_source(jax_plain; have = (:w, :x), want = :s))
    @test occursin("w * w", plain)
    @test !occursin(r"<[a-z]", plain)
    # Module reads, `Val` tags and Vararg splats resolve while emitting: only
    # the arithmetic they reach is emitted.
    # Each plain helper the call reaches is a named function (`applied(f, x)`
    # with `f = sin`, a translation-time value, takes `x` alone).
    dispatch = string(jax_source(jax_dispatch; have = (:w, :x), want = :s))
    @test occursin("jnp.sin(x)", dispatch)
    @test occursin("def applied(x: ArrayLike)", dispatch)
    @test occursin("applied(w)", dispatch)
    @test !occursin(r"<[a-z]", dispatch)
    # `x[1]` of a vector that may be empty is checked (since `4e7188a10`),
    # which brings the `_rk_check` helper and its own `-> None` and
    # `lambda: None` (`a2f5fefb8`). No translated value is `None`.
    translated = replace(dispatch, r"(?ms)^def _rk_check\(.*?(?=^\S)" => "")
    @test occursin("def applied(x: ArrayLike)", translated)
    @test !occursin("None", translated)
    # Static guards are Python conditionals over NumPy values, not `lax.cond`.
    guarded = string(jax_source(jax_literal_guard; have = (:x,), want = :t))
    @test occursin("np.isfinite(", guarded)
    @test occursin("import numpy as np", guarded)
    @test !occursin("jax.lax.cond(", guarded)
    static = string(jax_source(jax_static_guards; have = (:x,), want = :total))
    @test occursin("np.log(x.size)", static)
    @test occursin("_rk_log1mexp_np(-1.0)", static)
    @test !occursin("jax.lax.cond(", static)
    # A `:` dimension is NumPy's `-1`, and the reshape stays column-major.
    reshaped = string(jax_source(jax_reshapes; have = (:a, :x), want = :total))
    @test occursin("jnp.reshape(a * x, (1, -1), order=\"F\")", reshaped)
    @test occursin("jnp.reshape(a * x, (-1, 2), order=\"F\")", reshaped)
    @test occursin("tuple(-1 if d is None else d for d in (2, None))", reshaped)
    @test !occursin(r"<[a-z]", reshaped)
    ragged = jax_source(jax_ragged_reshape; have = (:a, :R), want = :total)
    @test occursin("jax.vmap", string(ragged))
    if rk_jax_available()
        rows = [[1.0, 2.0], Float64[], [-0.5]]
        result = rk_jax_evaluate(ragged, :kernel, (0.3, rows); grad = true)
        @test result.value ≈ prepare(jax_ragged_reshape; have = (:a, :R), want = :total)(0.3, rows)
        @test result.grad ≈ sum(sum, rows)
    end
    # A module whose functions compute nothing with NumPy does not import it.
    @test !occursin("import numpy", text)
    # Several functions over one boundary, with module constants.
    multi = jax_source(jax_gaussian; have = (:mu, :x, :logsigma),
                       functions = (log_density = :lp, both = (:lp, :sigma),
                                    named = (density = :lp, scale = :sigma)),
                       constants = (DIMENSION = 2, NAMES = ["mu", "logsigma"]))
    @test [f.name for f in multi.functions] == ["log_density", "both", "named"]
    @test occursin("DIMENSION = 2", string(multi))
    @test occursin("return {\"density\": ", string(multi))
    # `clamp` keeps Julia's two `ifelse` selections; `jnp.clip` would give a
    # bound tie half the derivative.
    clamped = string(jax_source(jax_clamp; have = (:x, :lo, :hi, :w), want = :s))
    @test occursin("jnp.where(", clamped)
    @test !occursin("jnp.clip", clamped)
    @test !occursin(r"<[a-z]", clamped)
    typed = string(jax_source(jax_typed; have = (:x,), want = :y))
    @test occursin("jnp.floor(x)", typed)
    @test !occursin(r"<[a-z]", typed)
end

@testset "jax_source: refused constructs" begin
    # Runtime-count loops are covered by test_jax_helper_values.jl. Array
    # outputs still need representable capacities, as the range below checks.
    # refused: Julia itself rejects two `:` dimensions (`DimensionMismatch`).
    @test_throws DimensionMismatch prepare(jax_two_colons; have = (:x,), want = :total)([1.0, 2.0])
    @test_throws "more than one `Colon`" jax_source(jax_two_colons; have = (:x,), want = :total)
    # Column gathers need their extent on the second axis. Two row vectors
    # need Julia's Cartesian product, even when both are the same vector.
    for (k, message) in ((jax_gather_matrix_columns, "beside another kept dimension"),
                         (jax_gather_matrix_cartesian, "several index arrays"))
        @test_throws message jax_source(k; have = (:M, :R), want = :total)
    end
    # refused: a scan over a range whose start is computed from a parameter
    # has no static length; it used to emit a `jnp.arange` of a traced value,
    # which JAX rejects when it traces the module.
    @test prepare(jax_data_range; have = (:z,), want = :t)(3.0) isa Float64
    @test_throws "a range whose length depends on data" jax_source(jax_data_range;
        have = (:z,), want = :t)
end

# Plain helpers translated from their lowered code (`end`, a dimension another
# helper returns, a dotted literal power) and `cumsum` along a dimension (snag
# `jax-source-simpl-249ccdc6`).
@testset "jax_source: plain-helper shapes and cumsum dims" begin
    M = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    src = jax_source(jax_plain_shapes; have = (:a, :M), want = :total)
    text = string(src)
    @test occursin("jnp.cumsum(", text) && occursin(", axis=", text)
    # Base.literal_pow's selected hardware-number method multiplies its
    # operand by itself; arbitrary selected methods keep their own bodies.
    @test occursin(r"return (\w+) \* \1", text)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_plain_shapes; have = (:a, :M), want = :total)
        r = rk_jax_evaluate(src, "kernel", (0.5, M); grad = true)
        @test r.value ≈ native(0.5, M) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), M), [0.5])) rtol = 1e-6
    end
end

@testset "jax_source: logsumexp over dims" begin
    M = [1.0 -2.0 0.5; 3.0 4.0 -1.0]
    src = jax_source(jax_lse_dims; have = (:a, :M), want = :total)
    text = string(src)
    @test occursin("def _rk_logsumexp(", text) && occursin(", 1 - 1)", text) &&
          occursin(", 2 - 1)", text) && !occursin("jsp.logsumexp", text)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_lse_dims; have = (:a, :M), want = :total)
        r = rk_jax_evaluate(src, "kernel", (0.7, M); grad = true)
        @test r.value ≈ native(0.7, M) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), M), [0.7])) rtol = 1e-6
        # Along an axis, each lane takes its own maximum: the values of
        # LogExpFunctions' `logsumexp(v; dims)`, and the derivative 0 in a
        # lane whose entries are all -Inf.
        v = [0.3 -Inf 2.0; -1.2 -Inf 2.0]
        for (axis, d) in ((0, 1), (1, 2))
            program = """
                import jax, numpy as np
                jax.config.update("jax_enable_x64", True)
                import jax.numpy as jnp
                $(ReactiveKernelsJAX.PRELUDE["_rk_logsumexp"])
                v = np.asarray($(_rk_py(v)), dtype=np.float64)
                f = lambda x: jnp.sum(jnp.where(jnp.isfinite(_rk_logsumexp(x, $axis)), _rk_logsumexp(x, $axis), 0.0))
                g = jax.grad(f)(v)
                print(*(repr(float(x)) for x in np.ravel(_rk_logsumexp(v, $axis), order="F")),
                      *(repr(float(x)) for x in np.ravel(g, order="F")))
                """
            out = parse.(Float64, split(read(`$RK_JAX_PYTHON -c $program`, String)))
            expected = logsumexp(v; dims = d)
            value, g = out[1:length(expected)], reshape(out[(length(expected) + 1):end], size(v))
            @test all(isapprox.(value, vec(expected); rtol = 1e-15))
            @test all(isfinite, g)
            d == 1 && @test all(iszero, g[:, 2])
        end
    end
end

@testset "jax_source: values and gradients" begin
    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: JAX value and gradient parity checks skipped"
        @test_skip false
    else
        x = [0.3, -1.2, 0.8, 2.1, -0.4]
        native = prepare(jax_gaussian; have = (:mu, :x, :logsigma), want = :lp)
        src = jax_source(jax_gaussian; have = (:mu, :x, :logsigma), want = :lp)
        r = rk_jax_evaluate(src, "kernel", (0.2, x, -0.3); grad = true)
        @test r.value ≈ native(0.2, x, -0.3) rtol = 1e-12
        @test r.grad ≈ sum((x .- 0.2) ./ exp(-0.3)^2) rtol = 1e-10

        y = [0.5, -0.1, 1.3, 0.2]
        native = prepare(jax_plate_scan; have = (:a, :y, :x, :b, :logsigma), want = :total)
        src = jax_source(jax_plate_scan; have = (:a, :y, :x, :b, :logsigma), want = :total)
        r = rk_jax_evaluate(src, "kernel", (0.1, y, x[1:4], 0.7, -0.2); grad = true)
        f(a) = native(a, y, x[1:4], 0.7, -0.2)
        @test r.value ≈ f(0.1) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> f(only(u)), [0.1])) rtol = 1e-6

        native = prepare(jax_generators; have = (:w, :x), want = :t)
        src = jax_source(jax_generators; have = (:w, :x), want = :t)
        r = rk_jax_evaluate(src, "kernel", (0.4, x); grad = true)
        @test r.value ≈ native(0.4, x) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x), [0.4])) rtol = 1e-6

        native = prepare(jax_traced; have = (:x,), want = :y)
        src = jax_source(jax_traced; have = (:x,), want = :y)
        @test rk_jax_evaluate(src, "kernel", (0.3,)).value ≈ native(0.3) rtol = 1e-12
        @test rk_jax_evaluate(src, "kernel", (-0.3,)).value ≈ native(-0.3) rtol = 1e-12
        @test rk_jax_evaluate(src, "kernel", (0.3,); grad = true).grad ≈
              only(rk_fd_gradient(u -> native(only(u)), [0.3])) rtol = 1e-6
        native = prepare(jax_doubling; have = (:x,), want = :y)
        src = jax_source(jax_doubling; have = (:x,), want = :y)
        @test rk_jax_evaluate(src, "kernel", (37.0,)).value ≈ native(37.0) rtol = 1e-12
        # Tuple carries (snag jax-source-tuple-6f1e9e4c): values and gradients
        # with the conditional taken for some steps, none, and all.
        native = prepare(jax_tuple_loop; have = (:w, :x, :n), want = :t)
        src = jax_source(jax_tuple_loop; have = (:w, :x, :n), want = :t)
        for (x0, n) in ((0.7, 3), (0.7, 1), (1.1, 4))
            r = rk_jax_evaluate(src, "kernel", (0.3, x0, n); grad = true)
            @test r.value ≈ native(0.3, x0, n) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x0, n), [0.3])) rtol = 1e-6
        end
        R = [[1.0, 2.0, 3.0], [0.5], [-1.0, 0.25]]
        for (kernel, have, want, args) in ((jax_named_loop, (:w,), :t, (0.4,)),
                                           (jax_tuple_rows, (:a, :R), :total, (0.6, R)),
                                           (jax_tuple_branch, (:x,), :t, (0.8,)),
                                           (jax_tuple_branch, (:x,), :t, (-0.6,)))
            native = prepare(kernel; have, want)
            src = jax_source(kernel; have, want)
            r = rk_jax_evaluate(src, "kernel", args; grad = true)
            @test r.value ≈ native(args...) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), args[2:end]...), [args[1]])) rtol = 1e-6
        end
        native = prepare(jax_tuple_while; have = (:x,), want = :t)
        src = jax_source(jax_tuple_while; have = (:x,), want = :t)
        @test rk_jax_evaluate(src, "kernel", (37.0,)).value ≈ native(37.0) rtol = 1e-12
        native = prepare(jax_plain; have = (:w, :x), want = :s)
        src = jax_source(jax_plain; have = (:w, :x), want = :s)
        r = rk_jax_evaluate(src, "kernel", (0.7, x); grad = true)
        @test r.value ≈ native(0.7, x) rtol = 1e-12
        @test r.grad ≈ 2 * 0.7 * sum(x) - 0.7^-2 rtol = 1e-10
        native = prepare(jax_dispatch; have = (:w, :x), want = :s)
        src = jax_source(jax_dispatch; have = (:w, :x), want = :s)
        r = rk_jax_evaluate(src, "kernel", (0.7, x); grad = true)
        @test r.value ≈ native(0.7, x) rtol = 1e-12
        @test r.grad ≈ sum(x) + cos(0.7) + 2 rtol = 1e-10
        x6 = [x; 1.5]
        native = prepare(jax_reshapes; have = (:a, :x), want = :total)
        src = jax_source(jax_reshapes; have = (:a, :x), want = :total)
        r = rk_jax_evaluate(src, "kernel", (0.7, x6); grad = true)
        @test r.value ≈ native(0.7, x6) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x6), [0.7])) rtol = 1e-6

        for (kernel, have, want, args) in (
                (jax_alloc, (:x, :w), :s, (x, 0.7)),
                (jax_triangle, (:z,), :s, ([0.3, -0.5, 0.2],)),
                (jax_named_scan, (:y, :b), :s, (y, 0.7)),
                (jax_checked, (:x,), :m, (x,)),
                (jax_recorded, (:x,), :y, (2.0,)), (jax_recorded, (:x,), :y, (0.5,)))
            native = prepare(kernel; have, want)
            src = jax_source(kernel; have, want)
            @test rk_jax_evaluate(src, "kernel", args).value ≈ native(args...) rtol = 1e-12
        end
        # A check that fails on the data raises when the module runs.
        src = jax_source(jax_checked; have = (:x,), want = :m)
        @test_throws "m is too large" rk_jax_evaluate(src, "kernel", ([5e4, 3e5],))

        for (kernel, want) in ((jax_literal_guard, :t), (jax_static_guards, :total))
            native = prepare(kernel; have = (:x,), want)
            src = jax_source(kernel; have = (:x,), want)
            r = rk_jax_evaluate(src, "kernel", (x,); grad = true)
            @test r.value ≈ native(x) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(native, x) rtol = 1e-6
        end
        # A literal that fails its guard raises while JAX traces, as the
        # native kernel raises when called.
        @test_throws "jitter must be finite" prepare(jax_literal_guard_fails; have = (:x,), want = :t)(x)
        src = jax_source(jax_literal_guard_fails; have = (:x,), want = :t)
        @test_throws "jitter must be finite" rk_jax_evaluate(src, "kernel", (x,))

        R = [0.0, 1.2, 0.3, 0.0, 2.5, 0.1]
        native = prepare(jax_loop; have = (:rho, :R, :kappa), want = :s)
        src = jax_source(jax_loop; have = (:rho, :R, :kappa), want = :s)
        r = rk_jax_evaluate(src, "kernel", (0.7, R, 0.3); grad = true)
        g(rho) = native(rho, R, 0.3)
        @test r.value ≈ g(0.7) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> g(only(u)), [0.7])) rtol = 1e-6

        native = prepare(jax_clamp; have = (:x, :lo, :hi, :w), want = :s)
        src = jax_source(jax_clamp; have = (:x, :lo, :hi, :w), want = :s)
        xc = [0.1, -0.3, 0.9, 1.4, 0.25, 0.0, 1.0]
        @test rk_jax_evaluate(src, "kernel", (xc, 0.0, 1.0, 0.7)).value ≈
              native(xc, 0.0, 1.0, 0.7) rtol = 1e-12
        # No entry at a bound, where finite differences are one-sided.
        xg = xc[1:5]
        r = rk_jax_evaluate(src, "kernel", (xg, 0.0, 1.0, 0.7); grad = true)
        @test r.grad ≈ rk_fd_gradient(u -> native(u, 0.0, 1.0, 0.7), xg) rtol = 1e-6
        # At a bound Julia's `clamp` returns `x` (its `ifelse` selects it), so
        # the derivative there is the inner one, 3.
        src = jax_source(jax_clamp_scalar; have = (:t,), want = :y)
        for (t, d) in ((0.5, 3.0), (-1.5, 0.0), (2.5, 0.0), (-1.0, 3.0), (2.0, 3.0))
            r = rk_jax_evaluate(src, "kernel", (t,); grad = true)
            @test r.value ≈ 3.0 * clamp(t, -1.0, 2.0) rtol = 1e-12
            @test r.grad ≈ d rtol = 1e-12
        end
        native = prepare(jax_typed; have = (:x,), want = :y)
        src = jax_source(jax_typed; have = (:x,), want = :y)
        @test rk_jax_evaluate(src, "kernel", (2.7,)).value ≈ native(2.7) rtol = 1e-12
    end
end

@kernel jax_all_prepared(x::Vector{Float64}) = begin
    result = sum(x)
    doubled = 2 * result
    return result, doubled
end

@testset "jax_source: all inputs prepared" begin
    src = jax_source(jax_all_prepared; have = (:x,), want = :result, data = (:x,))
    multiple = jax_source(jax_all_prepared; have = (:x,),
        functions = (total = :result, both = (:result, :doubled)), data = (:x,))
    @test occursin("def kernel(**prepared: ArrayLike)", string(src))
    @test occursin("def total(**prepared: ArrayLike)", string(multiple))
    @test occursin("def both(**prepared: ArrayLike)", string(multiple))
    @test first.(src.functions[1].inputs) == ["x"]
    @test first.(src.functions[2].inputs) == ["result"]

    # Data sizes and values do not change the emitted program, including an
    # empty input. Preparation computes the sum once per dataset on the host.
    datasets = (Float64[], [1.25], collect(-9.0:9.0) .+ 0.25)
    native = prepare(jax_all_prepared; have = (:x,), want = :result)
    for x in datasets
        @test string(jax_source(jax_all_prepared; have = (:x,), want = :result,
                               data = (; x))) == string(src)
    end
    if !rk_jax_available()
        @test_skip false
    else
        mktempdir() do dir
            single_path = joinpath(dir, "all_prepared.py")
            multiple_path = joinpath(dir, "multiple_prepared.py")
            write(single_path, src)
            write(multiple_path, multiple)
            program = """
                import importlib.util, py_compile
                import jax, numpy as np
                def load(path):
                    py_compile.compile(path, doraise=True)
                    spec = importlib.util.spec_from_file_location("prepared_module", path)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    return module
                single = load($(_rk_py(single_path)))
                multiple = load($(_rk_py(multiple_path)))
                for raw, expected in zip($(_rk_py(collect(datasets))), $(_rk_py([native(x) for x in datasets]))):
                    x = np.asarray(raw, dtype=np.float64)
                    original = x.copy()
                    prepared = single.prepare_data(x=x)
                    assert float(single.kernel(**prepared)) == expected
                    assert float(jax.jit(single.kernel)(**prepared)) == expected
                    assert float(jax.grad(lambda p: single.kernel(**p))(prepared)["result"]) == 1.0
                    prepared = multiple.prepare_data(x=x)
                    assert float(jax.jit(multiple.total)(**prepared)) == expected
                    assert tuple(map(float, jax.jit(multiple.both)(**prepared))) == (expected, 2 * expected)
                    np.testing.assert_array_equal(x, original)
                """
            @test rk_jax_passes(`-c $program`)
        end
    end
end

@testset "jax_source: prepare_data" begin
    g = ["b", "a", "c", "a", "b", "b"]
    y = [1, 3, 2, 0, 3, 1]
    src = jax_source(jax_prep; have = (:theta, :g, :y), want = :total, data = (; g, y))
    text = string(src)
    @test [f.name for f in src.functions] == rk_jax_prepared_names("kernel")
    @test first.(src.functions[1].inputs) == ["g", "y"]
    @test first(first.(src.functions[2].inputs)) == "theta"
    # The preparation is host code with real loops; the function is JAX code.
    host_code = text[findfirst("def prepare_data", text).start:end]
    @test occursin(r"^\s*for .* in enumerate\("m, text)
    @test occursin("break", text) && occursin(".append(", text) && occursin(".setdefault(", text)
    @test !occursin("jnp.", split(host_code, "\ndef kernel")[1])
    @test occursin("PREPARED = {", text)
    # Without `data`, the same preparation has no JAX translation.
    @test_throws JAXEmissionError jax_source(jax_prep; have = (:theta, :g, :y), want = :total)
    R = [[0.5, 1.0], [2.0], [0.1, 0.2, 0.3]]
    flat = jax_source(jax_prep_flat; have = (:a, :R), want = :total, data = (; R))
    @test "R_flat" in first.(flat.functions[2].inputs)
    @test occursin(r"flat = _rk_located_entries\(\w+, R_flat, ", string(flat))
    xr = [0.5, -1.0, 2.0, 3.5, 0.2, 1.1]
    reshaped = jax_source(jax_prep_reshapes; have = (:a, :x), want = :total, data = (; x = xr))
    host_reshape = split(split(string(reshaped), "def prepare_data")[2], "\ndef kernel")[1]
    @test occursin("np.reshape(x, (1, -1), order=\"F\")", host_reshape)
    @test !occursin("jnp.", host_reshape)
    # Element writes into a list of arrays (snag jax-host-nested-6a304948):
    # in place where the source allocated the arrays, after a copy otherwise.
    labels_g = ["s2", "s1", "s2", "s3", "s1", "s9", "s2"]
    labels_c = ["s1", "s2", "s3", "s4"]
    partition = jax_source(jax_prep_partition; have = (:a, :groups, :cells), want = :total,
                           data = (; groups = labels_g, cells = labels_c))
    # The partition fills its owned nested row directly. Index conversion
    # may check Julia's lower bound on the way to the NumPy store.
    @test occursin(r"(?m)^ +rows\w*\[.+\]\[.*counts\w*\[.+\].*\] = r\w*$", string(partition))
    @test !occursin("_rk_deepcopy", string(partition))
    rescaled = jax_source(jax_prep_rescaled; have = (:a, :R), want = :total, data = (; R))
    @test occursin(r"rows\w* = _rk_deepcopy_np\(rows\w*\)", string(rescaled))
    # Only the taken arm of a decided condition is translated.
    labels = jax_source(jax_prep_labels; have = (:a, :g), want = :total, data = (; g))
    @test !occursin("label_span", string(labels))
    int_labels = jax_source(jax_prep_int_labels; have = (:a, :g), want = :total,
                            data = (; g = [4, 9, 2]))
    @test occursin("label_span", string(int_labels))
    if !rk_jax_available()
        @test_skip false
    else
        theta = [0.3, -1.2, 2.0]
        native = sum(theta[jax_prep_codes(g, ["a", "b", "c"])]) +
                 2 * sum(theta[jax_prep_first(g)]) + sum(jax_prep_lanes(y, 3)) * theta[2] +
                 jax_prep_search(y, 2) * theta[1]
        r = rk_jax_evaluate(src, "kernel", (theta, g, y); grad = true, prepare = true)
        @test r.value ≈ native rtol = 1e-12
        # The prepared inputs' shapes are static: the function jits with them
        # as arguments.
        @test rk_jax_evaluate(src, "kernel", (theta, g, y); prepare = :arguments).value ≈ native rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(t -> sum(t[jax_prep_codes(g, ["a", "b", "c"])]) +
                 2 * sum(t[jax_prep_first(g)]) + sum(jax_prep_lanes(y, 3)) * t[2] +
                 jax_prep_search(y, 2) * t[1], theta) rtol = 1e-6
        r = rk_jax_evaluate(flat, "kernel", (0.7, R); grad = true, prepare = true)
        @test r.value ≈ sum(abs2, 0.7 .* reduce(vcat, R)) rtol = 1e-12
        @test r.grad ≈ 2 * 0.7 * sum(abs2, reduce(vcat, R)) rtol = 1e-10
        native = prepare(jax_prep_reshapes; have = (:a, :x), want = :total)
        r = rk_jax_evaluate(reshaped, "kernel", (0.7, xr); grad = true, prepare = true)
        @test r.value ≈ native(0.7, xr) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), xr), [0.7])) rtol = 1e-6
        index = jax_source(jax_prep_index; have = (:a, :R), want = :total, data = (; R))
        native = prepare(jax_prep_index; have = (:a, :R), want = :total)
        r = rk_jax_evaluate(index, "kernel", (0.7, R); grad = true, prepare = true)
        @test r.value ≈ native(0.7, R) rtol = 1e-12
        @test rk_jax_evaluate(index, "kernel", (0.7, R); prepare = :arguments).value ≈
              native(0.7, R) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), R), [0.7])) rtol = 1e-6
        x = [0.5, -1.0, 2.0, 3.5]
        misc = jax_source(jax_prep_misc; have = (:theta, :x), want = :total, data = (; x))
        host_part = split(split(string(misc), "def prepare_data")[2], "\ndef kernel")[1]
        @test !occursin("jax.", host_part) && occursin(" if ", host_part)
        native = prepare(jax_prep_misc; have = (:theta, :x), want = :total)
        @test rk_jax_evaluate(misc, "kernel", (0.7, x); prepare = true).value ≈ native(0.7, x) rtol = 1e-12
        cells = jax_source(jax_prep_cells; have = (:a, :R), want = :total, data = (; R))
        native = prepare(jax_prep_cells; have = (:a, :R), want = :total)
        r = rk_jax_evaluate(cells, "kernel", (0.7, R); grad = true, prepare = true)
        @test r.value ≈ native(0.7, R) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), R), [0.7])) rtol = 1e-6
        # A loop whose trip count is data runs on the host.
        counted = jax_source(jax_data_count; have = (:x, :n), want = :s, data = (x = [1.0, 2.0, 4.0], n = 2))
        @test occursin("for i in range(1, n + 1):", string(counted))
        native = prepare(jax_prep_partition; have = (:a, :groups, :cells), want = :total)
        @test rk_jax_evaluate(partition, "kernel", (0.7, labels_g, labels_c); prepare = true).value ≈
              native(0.7, labels_g, labels_c) rtol = 1e-12
        native = prepare(jax_prep_rescaled; have = (:a, :R), want = :total)
        r = rk_jax_evaluate(rescaled, "kernel", (0.7, R); grad = true, prepare = true)
        @test r.value ≈ native(0.7, R) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), R), [0.7])) rtol = 1e-6
        native = prepare(jax_prep_labels; have = (:a, :g), want = :total)
        @test rk_jax_evaluate(labels, "kernel", (0.5, g); prepare = true).value ≈ native(0.5, g) rtol = 1e-12
        native = prepare(jax_prep_int_labels; have = (:a, :g), want = :total)
        @test rk_jax_evaluate(int_labels, "kernel", (0.5, [4, 9, 2]); prepare = true).value ≈
              native(0.5, [4, 9, 2]) rtol = 1e-12
    end
end

# A branch whose condition is traced is a `jax.lax.cond`, whose arms must
# return one structure of one dtype; Julia's arms may differ in type (snag
# jax-ragged-integ-35502154). A Gaussian's guarded scale over a prepared
# integer `s` (`StaticInt` in the module) is `1.0` in one arm and `s` in the
# other; an arm's integer and the other's float; an `if` that assigns a local
# an integer in one arm and a float in the other. Arms that are values already
# bound or literal are selected by `jnp.where`, converted alike.
@kernel jax_int_scale_arms(y::Vector{Float64}, s::Int, a::Float64) = begin
    lp = plate(y) do yi
        z = (yi - a) / (s == 0 && yi == a ? 1.0 : s)
        -0.5 * z^2 - log(s)
    end
    total = sum(lp)
    return total
end
@traceable function jax_mixed_scale(x::Real)
    s = x > 0 ? 2 : 0.5
    return s * x
end
@kernel jax_mixed_arms(x::Float64) = begin
    t = jax_mixed_scale(x)
    return t
end
@traceable function jax_mixed_carried(x::Real, n::Integer)
    k = 0
    v = if x > 0
        k = n
        1.5
    else
        k = 0.5
        n
    end
    return v * x + k * x^2
end
@kernel jax_mixed_carried_kernel(n::Int, x::Float64) = begin
    t = jax_mixed_carried(x, n)
    return t
end

@testset "jax_source: a traced branch's arms return one JAX type" begin
    y = [0.1, -0.3, 0.4]
    scaled = jax_source(jax_int_scale_arms; have = (:a, :y, :s), want = :total, data = (; y, s = 1))
    @test occursin("jnp.where(", string(scaled))
    @test occursin(r"1\.0, jnp\.asarray\(s\w*, dtype=jnp\.float64\)\)", string(scaled))
    mixed = jax_source(jax_mixed_arms; have = (:x,), want = :t)
    @test occursin("condition = x > 0\n    s = jnp.where(condition, jnp.asarray(2, dtype=jnp.float64), 0.5)", string(mixed))
    carried = jax_source(jax_mixed_carried_kernel; have = (:x, :n), want = :t, data = (; n = 3))
    @test occursin("jax.lax.cond(", string(carried))
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_int_scale_arms; have = (:a, :y, :s), want = :total)
        for a in (-0.4, 0.7), s in (1, 3)
            src = jax_source(jax_int_scale_arms; have = (:a, :y, :s), want = :total, data = (; y, s))
            r = rk_jax_evaluate(src, "kernel", (a, y, s); grad = true, prepare = true)
            @test r.value ≈ native(a, y, s) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), y, s), [a])) rtol = 1e-6
            @test rk_jax_evaluate(src, "kernel", (a, y, s); prepare = :arguments).value ≈
                  native(a, y, s) rtol = 1e-12
        end
        native = prepare(jax_mixed_arms; have = (:x,), want = :t)
        for x in (-0.6, 0.8)
            r = rk_jax_evaluate(mixed, "kernel", (x,); grad = true)
            @test r.value ≈ native(x) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u)), [x])) rtol = 1e-6
        end
        native = prepare(jax_mixed_carried_kernel; have = (:x, :n), want = :t)
        for x in (-0.6, 0.8)
            r = rk_jax_evaluate(carried, "kernel", (x, 3); grad = true, prepare = true)
            @test r.value ≈ native(x, 3) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), 3), [x])) rtol = 1e-6
        end
    end
end

# A data-only definition calling a program-level kernel (a binder's
# `x_mean = covariate_mean(x)`): `prepare_data` computes it from the kernel's
# plan, a host function, so the module takes only the raw data (snag
# jax-source-data-ee25db34).
@testset "jax_source: a data-only definition calling a program-level kernel" begin
    x = [0.3, 1.1, 2.4, 0.8, 4.1]
    g = [3.0, 1.0, 2.0, 3.0, 1.0]
    levels = [1.0, 2.0, 3.0]
    have = (:theta, :x, :xm, :pos)
    data = (; x, xm = jax_kspec_mean(x), pos = jax_kspec_positions(g, levels), g, levels)
    definitions = [:xm => :($jax_kspec_mean(x)), :pos => :($jax_kspec_positions(g, levels))]
    src = jax_source(jax_kspec_model; have, want = :total, data, definitions)
    text = string(src)
    @test occursin("UNTRANSLATED = {}", text)
    @test Set(first.(src.functions[1].inputs)) == Set(["x", "g", "levels"])
    host_part = split(split(text, "def prepare_data")[2], "\ndef kernel")[1]
    # Each kernel is a host function of its plan, named after its output.
    @test occursin("def _mean_np(values):", text) && occursin("def _positions_np(values, sorted_levels):", text)
    @test occursin("= _mean_np(x)", host_part) && occursin("= _positions_np(g, levels)", host_part)
    # Called with no arguments, a kernel is a graph view (`spec()`, `extract`),
    # not a value: the definition stays an input, with that reason.
    view_src = jax_source(jax_kspec_model; have, want = :total, data,
                          definitions = [:xm => :($jax_kspec_mean())])
    @test occursin(r"UNTRANSLATED = \{\"xm\": \"the kernel .* is a graph view", string(view_src))
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_kspec_model; have, want = :total)
        theta = [0.6, 0.2, -0.4, 0.7]
        # One module for every dataset: a second one of another length.
        for (xs, gs) in ((x, g), ([1.5, 0.2, 3.3], [2.0, 2.0, 1.0]))
            reference(t) = native(t, xs, jax_kspec_mean(xs), jax_kspec_positions(gs, levels))
            r = rk_jax_evaluate(src, "kernel", (theta, xs, gs, levels); grad = true, prepare = true)
            @test r.value ≈ reference(theta) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(reference, theta) rtol = 1e-6
        end
    end
end

# A data-only statement no side translates (a helper with loops) whose value
# a definition's value reads is replaced by that definition, an input of
# `prepare_data` (RKPPL's test_jax_source.jl covers it, snag
# jax-data-only-hs-ce4e43d3). A kernel's local name can equal a definition's:
# a value that reads a parameter is no definition's, whatever its name, so
# the statement's error stays.
function jax_spliced_levels(x, labels)
    d = Dict{Int,Int}()
    for l in labels
        get!(d, l, length(d) + 1)
    end
    levels = sort!(collect(keys(d)))
    sums = zeros(length(levels))
    for i in eachindex(x)
        sums[searchsortedfirst(levels, labels[i])] += x[i]
    end
    (; levels, sums)
end
@kernel jax_spliced_scaled(theta, x, labels) = begin
    fit = jax_spliced_levels(x, labels)
    w = theta .* fit.sums
    total = sum(w)
    return total
end
@testset "jax_source: a parameter's value is no definition's, whatever its name" begin
    x = [0.3, 1.2, -0.5, 2.0, 0.7]
    labels = [1, 2, 1, 3, 2]
    for definitions in ([:w => :(x .+ 1)], [:u => :(x .+ 1)])
        err = try
            jax_source(jax_spliced_scaled; have = (:theta, :x, :labels), want = :total,
                       data = (; x, labels), types = (; theta = Float64), definitions)
            nothing
        catch e
            e
        end
        @test err isa JAXEmissionError
        @test occursin("the function `jax_spliced_levels` has loops or branches", err.message)
        # It says where the translation of the helper stopped.
        @test occursin("constructing a `Dict{Int64, Int64}` has no JAX translation", err.message)
        @test occursin("`prepare_data` does not compute it on the host either", err.message)
    end
end

# A definition's globals resolve in `definitions_module`, by default `Main`: a
# binder passes the module it evaluates its definitions in, so what it emits
# does not depend on the caller's imports (snag jax-source-stand-a5129478:
# RKPPL's `plate(...) do ... end` step counts were untranslated unless the
# caller's Main had `using ReactiveKernels`).
module JaxDefinitionScope
jax_scope_mean(v) = sum(v) / length(v)
end
@testset "jax_source: definitions resolve their globals in definitions_module" begin
    x = [0.3, 1.1, 2.4, 0.8, 4.1]
    g = [3.0, 1.0, 2.0, 3.0, 1.0]
    levels = [1.0, 2.0, 3.0]
    have = (:theta, :x, :xm, :pos)
    data = (; x, xm = jax_kspec_mean(x), pos = jax_kspec_positions(g, levels), g, levels)
    definitions = [:xm => :(jax_scope_mean(x)), :pos => :($jax_kspec_positions(g, levels))]
    @test !isdefined(Main, :jax_scope_mean)
    unscoped = jax_source(jax_kspec_model; have, want = :total, data, definitions)
    @test occursin("UNTRANSLATED = {\"xm\": \"`jax_scope_mean` is not defined in module `Main`",
                   string(unscoped))
    src = jax_source(jax_kspec_model; have, want = :total, data, definitions,
                     definitions_module = JaxDefinitionScope)
    @test occursin("UNTRANSLATED = {}", string(src))
    @test Set(first.(src.functions[1].inputs)) == Set(["x", "g", "levels"])
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_kspec_model; have, want = :total)
        theta = [0.6, 0.2, -0.4, 0.7]
        reference = native(theta, x, JaxDefinitionScope.jax_scope_mean(x),
                           jax_kspec_positions(g, levels))
        @test rk_jax_evaluate(src, "kernel", (theta, x, g, levels); prepare = true).value ≈
              reference rtol = 1e-12
    end
end

@testset "jax_source: sort, unique and searchsorted in prepare_data" begin
    x = [0.5, 0.5, 2.0, 1.0, 1.0, 0.5]
    extra = [3.0, 1.0]
    z = [0.0, NaN, -0.0, 1.0, NaN, 0.0, -2.0]
    src = jax_source(jax_prep_order; have = (:theta, :x, :extra, :z), want = :total,
                     data = (; x, extra, z))
    host_part = split(split(string(src), "def prepare_data")[2], "\ndef kernel")[1]
    @test !occursin("Computed by the functions", host_part)
    # The host helpers `prepare_data` calls sort, deduplicate and search.
    @test all(h -> occursin(h, string(src)), ("= _rk_sort_np(", "= _rk_unique_np(",
                                              "_rk_searchsorted_np(levels"))
    # The list is rewritten in place, so it stays the list `push!` built; the
    # run test reads its last entry in place, not a copy per pass.
    @test occursin(r"levels\w*\[:\] = _rk_sort_np\(", string(src))
    @test occursin(r"levels\w*\[-1\]", string(src))
    @test !occursin("jnp.", host_part)
    # A NumPy array keeps its length: `unique!` of one is refused on the host,
    # and the functions' error names that reason as well as their own.
    err = try
        jax_source(jax_prep_unique_array; have = (:a, :x), want = :total, data = (; x))
        nothing
    catch e
        e
    end
    @test err isa JAXEmissionError
    @test occursin("`prepare_data` does not compute it on the host either", err.message)
    @test occursin("`unique!` of `v`", err.message)
    if !rk_jax_available()
        @test_skip false
    else
        theta = collect(1.0:6.0) ./ 7
        native = prepare(jax_prep_order; have = (:theta, :x, :extra, :z), want = :total)
        @test jax_order_signs(z) == 5 + 30 + 400 + 2000 + 50000
        r = rk_jax_evaluate(src, "kernel", (theta, x, extra, z); grad = true, prepare = true)
        @test r.value ≈ native(theta, x, extra, z) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(t -> native(t, x, extra, z), theta) rtol = 1e-6
    end
end

@testset "jax_source: a plate over a tuple's positions with mixed fields in prepare_data" begin
    data = (; g1 = [2, 1, 2, 3], g2 = ["b", "a", "c", "a"], l1 = [3, 1, 2], l2 = ["c", "b", "a"])
    names = (:a, :g1, :g2, :l1, :l2)
    src = jax_source(jax_tuple_positions; have = names, want = :total, data)
    host_part = split(split(string(src), "def prepare_data")[2], "\ndef kernel")[1]
    @test !occursin("Computed by the functions", host_part)
    # One cell per position, each with its own element types; the runtime
    # position picks its cell.
    @test occursin(r"position_cells\w* = \(cell\w*, cell\w*,\)", host_part)
    @test occursin("_jax_tuple_level_positions_np(", host_part) &&
          occursin("_jax_tuple_level_positions_np_2(", host_part)
    at = jax_source(jax_tuple_positions_at; have = (:a, :js, names[2:end]...), want = :total,
                    data = (; js = [2, 1, 2], data...))
    @test occursin("raise ValueError(\"BoundsError: tuple index out of bounds\")", string(at))
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_tuple_positions; have = names, want = :total)
        r = rk_jax_evaluate(src, "kernel", (0.7, data...); grad = true, prepare = true)
        @test r.value ≈ native(0.7, data...) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(a -> native(only(a), data...), [0.7])) rtol = 1e-6
        native_at = prepare(jax_tuple_positions_at; have = (:a, :js, names[2:end]...), want = :total)
        # Reuse the same module as the order, repetitions and count change.
        for js in ([2, 1, 2], [1], [1, 2])
            @test rk_jax_evaluate(at, "kernel", (0.7, js, data...); prepare = true).value ≈
                  native_at(0.7, js, data...) rtol = 1e-12
        end
        for js in ([0], [3])
            @test_throws BoundsError native_at(0.7, js, data...)
            @test_throws "BoundsError" rk_jax_evaluate(at, "kernel", (0.7, js, data...); prepare = true)
        end
        guarded_names = (:a, :js, :g1, :g2)
        gd = (; js = [1, 2], g1 = [1, 2], g2 = ["a", "b", "c"])
        guarded = jax_source(jax_guarded_tuple; have = guarded_names, want = :total, data = gd)
        f = prepare(jax_guarded_tuple; have = guarded_names, want = :total)
        for js in ([1, 2], [0, 1, 2], [0])
            args = (0.7, js, gd.g1, gd.g2)
            @test rk_jax_evaluate(guarded, "kernel", args; prepare = true).value ≈ f(args...)
        end
        @test_throws "BoundsError" rk_jax_evaluate(guarded, "kernel", (0.7, [3], gd.g1, gd.g2);
                                                  prepare = true)
    end
    # The projection: three basis columns, more than the tuple's two fields.
    pdata = (; X = [1.0 2.0 0.5; 3.0 4.0 1.5; 5.0 6.0 2.5; 7.0 8.0 3.5], data.g1,
             g2 = ["b", "a", "b", "a"], data.l1, l2 = ["b", "a"],
             C1 = [0.1 0.2 0.0; 0.3 0.4 0.1; 0.5 0.6 0.2], C2 = [1.0 -1.0 0.5; 2.0 -2.0 0.25])
    pnames = (:a, :X, :g1, :g2, :l1, :l2, :C1, :C2)
    projected = jax_source(jax_tuple_projection; have = pnames, want = :total, data = pdata)
    host_part = split(split(string(projected), "def prepare_data")[2], "\ndef kernel")[1]
    @test !occursin("Computed by the functions", host_part)
    @test count("position_cells", host_part) == 2   # the label plate's table and its read
    @test occursin("_rk_sum_arrays_np(", host_part)
    if rk_jax_available()
        native = prepare(jax_tuple_projection; have = pnames, want = :total)
        r = rk_jax_evaluate(projected, "kernel", (0.7, pdata...); grad = true, prepare = true)
        @test r.value ≈ native(0.7, pdata...) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(a -> native(only(a), pdata...), [0.7])) rtol = 1e-6
        # Julia adds arrays of matching shape. A singleton must not
        # broadcast across the longer group.
        mismatch = merge(pdata, (; g2 = ["b"]))
        @test_throws DimensionMismatch native(0.7, mismatch...)
        @test_throws "DimensionMismatch" rk_jax_evaluate(projected, "kernel", (0.7, mismatch...); prepare = true)
    end
end

@testset "jax_source: a loop over a group's positions with independent steps is one vmap" begin
    src = jax_source(jax_row_steps; have = (:p, :ts), want = :total)
    text = string(src)
    # One position function, mapped over the padded positions: the module
    # text does not depend on the data's lengths.
    @test occursin("_rk_mapped_rows(position", text)
    @test count(r"def position\w*\(", text) == 1
    @test !occursin("_rk_prefix_fori(", text)
    partial = jax_source(jax_partial_rows; have = (:p, :ts), want = :total)
    @test occursin("_rk_mapped_rows(position", string(partial))
    @test !occursin("_rk_prefix_fori(", string(partial))
    dependent = jax_source(jax_row_dependent; have = (:p, :ts), want = :total)
    @test !occursin("_rk_mapped_rows(position", string(dependent))
    @test count("_rk_prefix_fori(0", string(dependent)) == 2
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_row_steps; have = (:p, :ts), want = :total)
        # Ragged groups with an empty and a one-entry group, and all empty.
        for ts in ([[0.5, 1.0, 2.0], [0.0], Float64[], [3.0, 0.25]], [Float64[], Float64[]]), p in (0.7, 1.3)
            r = rk_jax_evaluate(src, "kernel", (p, ts); grad = true)
            @test r.value ≈ native(p, ts) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(q -> native(only(q), ts), [p])) rtol = 1e-6 atol = 1e-9
        end
        # A failing check inside a step still raises.
        @test_throws DomainError native(0.7, [[0.5, -1.0], [1.0]])
        @test_throws "negative time" rk_jax_evaluate(src, "kernel", (0.7, [[0.5, -1.0], [1.0]]))
        ts = [[0.5, 1.0, 2.0], [0.0], Float64[], [3.0, 0.25]]
        for (spec, source) in ((jax_row_dependent, dependent), (jax_partial_rows, partial))
            f = prepare(spec; have = (:p, :ts), want = :total)
            r = rk_jax_evaluate(source, "kernel", (0.7, ts); grad = true)
            @test r.value ≈ f(0.7, ts) rtol = 1e-12
            @test r.grad ≈ f(1.0, ts) rtol = 1e-12  # both are linear in p
        end
        # Count occurrences of the row helper's exponential, including
        # nested traces. Neither primal nor gradient should copy that work
        # once per element when the group sizes change.
        mktempdir() do dir
            write(joinpath(dir, "rows.py"), text)
            write(joinpath(dir, "check.py"), raw"""
import collections
import jax
import numpy as np
import rows
def primitives(jaxpr):
    jaxpr = getattr(jaxpr, 'jaxpr', jaxpr)
    names = []
    for eqn in jaxpr.eqns:
        names.append(eqn.primitive.name)
        for child in eqn.params.values():
            for part in child if isinstance(child, (tuple, list)) else (child,):
                if hasattr(part, 'jaxpr') or hasattr(part, 'eqns'):
                    names += primitives(part)
    return names
inventories = []
for lengths in ((3, 2, 4), (17, 5, 9), (41, 23, 2, 9, 30)):
    ts, ts_lengths = rows.pad_ragged([np.linspace(0.1, 2.0, n) for n in lengths])
    inventories.append([collections.Counter(primitives(jax.make_jaxpr(f)(0.7, ts, ts_lengths)))
                        for f in (rows.kernel, jax.grad(rows.kernel))])
for traces in zip(*inventories):
    assert traces[0]['exp'] > 0, traces[0]
    assert all(t['exp'] == traces[0]['exp'] for t in traces), traces
print("ROW_TRACE_OK", [sum(t.values()) for t in inventories[0]])
""")
            output = read(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir), String)
            @test occursin("ROW_TRACE_OK", output)
        end
    end
end

@testset "jax_source: axes tuples and broadcast_shape in prepare_data" begin
    x = [1.0 2.0 3.0; 4.0 5.0 6.0]
    src = jax_source(jax_prep_axes; have = (:a, :x, :y), want = :total,
                     data = (; x, y = [0.5, 1.5]))
    text = string(src)
    host_part = split(split(text, "def prepare_data")[2], "\ndef kernel")[1]
    @test !occursin("Computed by the functions", host_part)
    @test occursin("= _jax_broadcast_count_np(x, y)", host_part)
    # The helper's host twin: the axes tuples and their broadcast shape.
    helper = split(split(text, "def _jax_broadcast_count_np(")[2], "\ndef ")[1]
    @test occursin("_rk_broadcast_shape_np(", helper)
    @test occursin("tuple(range(1, n + 1) for n in np.shape(", helper)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_prep_axes; have = (:a, :x, :y), want = :total)
        # Equal lengths, and a length-1 axis that stretches.
        for y in ([0.5, 1.5], [2.0])
            r = rk_jax_evaluate(src, "kernel", (0.7, x, y); prepare = true)
            @test r.value ≈ native(0.7, x, y)
        end
    end
end

@testset "jax_source: a plate cell's data-only recipes in prepare_data" begin
    X = [[0.5, 1.0, 0.5], [2.0, 1.0, 2.0, 3.0, 0.5], [1.5]]
    Y = [[0.3, 0.2, 0.4], [0.1, 0.25, 0.2, 0.05, 0.6], [0.2]]
    src = jax_source(jax_cell_order; have = (:k, :X, :Y), want = :total, data = (; X, Y))
    text = string(src)
    host_part = split(split(text, "def prepare_data")[2], "\ndef kernel")[1]
    device_part = split(text, "\ndef kernel")[2]
    # `prepare_data` computes them in a loop over the cells; the plate reads
    # each cell's values as ragged inputs of its own.
    @test occursin(r"cell_data\w*\(element\w*, element\w*\) for element\w*, element\w* in _rk_plate_rows_np\(X, Y\)", host_part)
    @test all(n -> haskey(src.prepared, n), (:levels, :idx))
    @test occursin("\"levels_lengths\"", host_part) && occursin("\"idx_lengths\"", host_part)
    @test !occursin("_np(", device_part)
    # One plate for every function of the module, split once.
    both = jax_source(jax_cell_order; have = (:k, :X, :Y), data = (; X, Y),
                      functions = (total = :total, per = :per))
    @test count("def cell_data", string(both)) == 1
    @test [f.name for f in both.functions] == rk_jax_prepared_names("total", "per")
    # Over the group index, the gathered rows: the gather stays in the cell
    # (the host also computes it, for the recipes it feeds).
    x = [0.5, 1.0, 2.0, 3.0, 0.25]
    R = [[1, 2, 1], [3, 2, 3, 4, 1], [5]]
    rows = jax_source(jax_cell_order_rows; have = (:k, :x, :R), want = :total, data = (; x, R))
    @test all(n -> haskey(rows.prepared, n), (:levels, :idx))
    # Data passed whole: computed once, passed whole to every cell.
    shared = jax_source(jax_cell_order_shared; have = (:theta, :x), want = :total, data = (; x))
    @test !occursin(" for element", string(shared))
    @test haskey(shared.prepared, :levels)
    # Through spliced kernels, gathered by the group index.
    XS = [[0.5, 1.0, 0.5], [2.0, 1.0, 2.0, 3.0, 0.5], [1.5], [0.25, 0.25]]
    WS = [[1.0, 0.0, 0.5], [0.0, 2.0, 0.0, 0.0, 1.0], [1.0], [0.3, 0.0]]
    YN = [[0.9, 0.6, 0.7], [0.1, 1.8, 0.4, 0.05, 1.0], [0.8], [0.3, 0.2]]
    nested = jax_source(jax_cell_nested; have = (:k, :XS, :WS, :Y), want = :total,
                        data = (; XS, WS, Y = YN))
    @test all(n -> haskey(nested.prepared, n), (Symbol("inner.levels"), Symbol("inner.idx")))
    @test occursin("jax.lax.scan(", split(string(nested), "\ndef kernel")[2])
    # A cell recipe neither side computes: the error names both reasons.
    err = try
        jax_source(jax_cell_unique_array; have = (:a, :X), want = :total, data = (; X))
        nothing
    catch e
        e
    end
    @test err isa JAXEmissionError
    @test occursin("`prepare_data` does not compute it on the host either", err.message)
    @test occursin("`unique!` of `v`", err.message)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_cell_order; have = (:k, :X, :Y), want = :total)
        for mode in (true, :arguments)
            r = rk_jax_evaluate(src, "kernel", (0.7, X, Y); grad = true, prepare = mode)
            @test r.value ≈ native(0.7, X, Y) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), X, Y), [0.7])) rtol = 1e-6
        end
        native = prepare(jax_cell_order_rows; have = (:k, :x, :R), want = :total)
        r = rk_jax_evaluate(rows, "kernel", (0.7, x, R); grad = true, prepare = true)
        @test r.value ≈ native(0.7, x, R) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x, R), [0.7])) rtol = 1e-6
        native = prepare(jax_cell_nested; have = (:k, :XS, :WS, :Y), want = :total)
        r = rk_jax_evaluate(nested, "kernel", (0.7, XS, WS, YN); grad = true, prepare = true)
        @test r.value ≈ native(0.7, XS, WS, YN) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), XS, WS, YN), [0.7])) rtol = 1e-6
        native = prepare(jax_cell_order_shared; have = (:theta, :x), want = :total)
        theta = [0.3, -0.2, 0.9]
        r = rk_jax_evaluate(shared, "kernel", (theta, x); grad = true, prepare = true)
        @test r.value ≈ native(theta, x) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(t -> native(t, x), theta) rtol = 1e-6
    end
end

# `jax.vmap` passes the cell an argument it does not map unchanged, so the
# `StaticInt` `H` of the prepared data is static in the cell: the range, the
# allocation and the loop have static lengths (snag jax-source-refus-206a8219).
@testset "jax_source: a plate cell reads a shared prepared integer as static" begin
    x = [0.5, -1.0, 2.0, 0.25, 1.5, -0.75]
    src = jax_source(jax_cell_shared_length; have = (:theta, :x, :H), want = :total,
                     data = (; x, H = 5))
    device_part = split(string(src), "\ndef kernel")[2]
    @test occursin(r"_rk_vmap\(\w+_cell\w*, in_axes=\(0, None, None\)\)\(theta, x, H\)", device_part)
    @test occursin(r"jnp\.arange\(2, H\w* \+ 1\)", device_part)
    @test occursin(r"jnp\.full\(\(H\w*,\), t", device_part)
    # The loop belongs to the called authored helper. Follow that call
    # and check its static length parameter, rather than its caller's name.
    @test occursin(r"jax_shared_tail\w*\(t\w*, x\w*, H\w*\)", device_part)
    helper = match(r"(?ms)^def jax_shared_tail\w*\(.*?(?=^def |\z)", string(src))
    @test helper !== nothing
    @test occursin(r"jax\.lax\.fori_loop\(2, n\w* \+ 1, ", helper.match)
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_cell_shared_length; have = (:theta, :x, :H), want = :total)
        theta = [0.3, -0.2, 0.9]
        for mode in (true, :arguments)
            r = rk_jax_evaluate(src, "kernel", (theta, x, 5); grad = true, prepare = mode)
            @test r.value ≈ native(theta, x, 5) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(t -> native(t, x, 5), theta) rtol = 1e-6
        end
    end
end

@testset "jax_source: stable cell rewrites preserve shared static lengths" begin
    bindings = ((x = [0.5, -1.0], H = 2), (x = [0.5, -1.0, 2.0], H = 5))
    sources = [jax_source(jax_stable_static_cell; have = (:a, :x, :H),
                           want = :total, data) for data in bindings]
    @test string(sources[1]) == string(sources[2])
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_stable_static_cell; have = (:a, :x, :H), want = :total)
        for (src, data) in zip(sources, bindings), mode in (true, :arguments)
            r = rk_jax_evaluate(src, "kernel", (800.0, data.x, data.H);
                                grad = true, prepare = mode)
            @test r.value ≈ native(800.0, data.x, data.H) rtol = 1e-12
            @test only(r.grad) ≈ length(data.x) * data.H rtol = 1e-12
        end
    end
end

@testset "jax_source: rule primals, captured endpoints, positional views and statement writes" begin
    x = [0.4, 1.3, 2.2, 0.7]
    rule_src = jax_source(jax_rule_plate; have = (:a, :x), want = :total)
    view_src = jax_source(jax_view_row; have = (:a, :x), want = :total)
    obj_src = jax_source(jax_obj_scores; have = (:location, :x, :scale), want = :total)
    bounded_src = jax_source(jax_obj_bounded; have = (:location, :scale, :x, :lo), want = :total)
    @test occursin("def _standardized(", bounded_src.text)
    @test occursin("Compute `standardized` from its kernel plan.", bounded_src.text)
    @test occursin("standardized = _standardized(", bounded_src.text)
    g = ["b", "c", "a", "b", "a"]
    declared = jax_source(jax_prep_declared_sum; have = (:theta, :g), want = :total, data = (; g))
    iseq = jax_source(jax_prep_isequal; have = (:theta, :g), want = :total, data = (; g))
    @test length(collect(eachmatch(r"^def (\w+)\("m, string(iseq)))) ==
          length(unique(m[1] for m in eachmatch(r"^def (\w+)\("m, string(iseq))))
    @test occursin(".setdefault(", string(declared))
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(jax_rule_plate; have = (:a, :x), want = :total)
        r = rk_jax_evaluate(rule_src, "kernel", (0.3, x); grad = true)
        @test r.value ≈ native(0.3, x) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x), [0.3])) rtol = 1e-6
        native = prepare(jax_view_row; have = (:a, :x), want = :total)
        r = rk_jax_evaluate(view_src, "kernel", (0.3, x); grad = true)
        @test r.value ≈ native(0.3, x) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x), [0.3])) rtol = 1e-6
        native = prepare(jax_obj_scores; have = (:location, :x, :scale), want = :total)
        r = rk_jax_evaluate(obj_src, "kernel", (0.3, x, 1.7); grad = true)
        @test r.value ≈ native(0.3, x, 1.7) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x, 1.7), [0.3])) rtol = 1e-6
        native = prepare(jax_obj_bounded; have = (:location, :scale, :x, :lo), want = :total)
        for lo in (0.5, 3.0)
            r = rk_jax_evaluate(bounded_src, "kernel", (0.3, 1.7, x, lo); grad = true)
            @test r.value ≈ native(0.3, 1.7, x, lo) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), 1.7, x, lo), [0.3])) rtol = 1e-6
        end
        @test rk_jax_evaluate(iseq, "kernel", (0.5, g); prepare = true).value ≈ 1.0
        theta = [0.5, -1.5, 2.5]
        native = prepare(jax_prep_declared_sum; have = (:theta, :g), want = :total)
        r = rk_jax_evaluate(declared, "kernel", (theta, g); grad = true, prepare = true)
        @test r.value ≈ native(theta, g) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(t -> native(t, g), theta) rtol = 1e-6
    end
end

@testset "jax_source: tuple scan outputs, history scans, merge and dims" begin
    xs = [1.0, 2.0, 3.0, -0.5]
    M = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    cases = ((jax_scan_tuple, (:a, :xs), (0.5, xs)), (jax_scan_named, (:a, :xs), (0.5, xs)),
             (jax_history_leading, (:a, :xs), (0.7, xs)), (jax_history_indexed, (:a, :xs), (0.7, xs)),
             (jax_tie_div, (:a, :x, :k), (0.7, xs, 2)),
             (jax_scan_merge, (:a, :xs, :u0), (0.5, xs, 1.0)), (jax_dims, (:a, :M), (0.5, M)),
             (jax_shape_fold, (:a, :x), (0.7, xs)), (jax_unit_index, (:a, :x), (0.7, xs)),
             (jax_scan_vector_fields, (:a, :ys, :w0), (0.7, xs, [0.2, 0.3, 0.5])))
    srcs = [jax_source(k; have, want = :total) for (k, have, _) in cases]
    @test !occursin(".shape[0] - 1][", string(srcs[2]))
    fold = string(srcs[end - 2])
    @test occursin(" in (1, ", fold) && occursin("jax.lax.fori_loop(", fold)
    @test occursin("jnp.squeeze(", string(srcs[end - 1]))
    # Stable rewrites: finite at a = 800 with the native value and gradient;
    # `simplify = false` keeps the literal composition, which overflows.
    stable = jax_source(jax_stable; have = (:a,), want = :total)
    literal = ReactiveKernels._with_simplify(false) do
        jax_source(jax_stable; have = (:a,), want = :total)
    end
    @test occursin("_rk_", string(stable)) || !occursin("jnp.log(jnp.exp(", string(stable))
    @test occursin("jnp.log(jnp.exp(", string(literal))
    if rk_jax_available()
        native = prepare(jax_stable; have = (:a,), want = :total)
        r = rk_jax_evaluate(stable, "kernel", (800.0,); grad = true)
        @test r.value ≈ native(800.0) rtol = 1e-12
        @test only(r.grad) ≈ 2.0 rtol = 1e-12
        @test rk_jax_evaluate(literal, "kernel", (800.0,)).value == Inf
        add = jax_source(jax_stable_add; have = (:a, :b), want = :total)
        native_add = prepare(jax_stable_add; have = (:a, :b), want = :total)
        r = rk_jax_evaluate(add, "kernel", (800.0, 800.0); grad = true)
        @test r.value ≈ native_add(800.0, 800.0) rtol = 1e-12
        @test r.value ≈ 800 + log(2) rtol = 1e-12
        @test only(r.grad) ≈ 0.5 rtol = 1e-12
    end
    across = jax_source(jax_stable_across; have = (:a,), want = :total)
    literal_across = ReactiveKernels._with_simplify(false) do
        jax_source(jax_stable_across; have = (:a,), want = :total)
    end
    @test !occursin("jnp.log1p(-", string(across))
    @test occursin("jnp.log1p(-", string(literal_across))
    complement = jax_source(jax_stable_complement; have = (:a,), want = :total)
    literal_complement = ReactiveKernels._with_simplify(false) do
        jax_source(jax_stable_complement; have = (:a,), want = :total)
    end
    @test !occursin("total = 1 - p", string(complement))
    @test occursin("total = 1 - p", string(literal_complement))
    if rk_jax_available()
        r = rk_jax_evaluate(complement, "kernel", (40.0,); grad = true)
        @test r.value ≈ prepare(jax_stable_complement; have = (:a,), want = :total)(40.0) rtol = 1e-12
        @test r.value ≈ exp(-40.0) / (1 + exp(-40.0)) rtol = 1e-12
        @test only(r.grad) ≈ -exp(-40.0) / (1 + exp(-40.0))^2 rtol = 1e-10
    end
    # Dotted calls: the stable forms act on the arrays themselves, with no
    # wrapper vectorizing a scalar function.
    dotted_complement = jax_source(jax_stable_dotted_complement; have = (:a, :k), want = :total)
    literal_dotted = ReactiveKernels._with_simplify(false) do
        jax_source(jax_stable_dotted_complement; have = (:a, :k), want = :total)
    end
    @test !occursin("(1 - p) * k", string(dotted_complement))
    @test occursin("(1 - p) * k", string(literal_dotted))
    dotted = jax_source(jax_stable_dotted; have = (:a, :y), want = :total)
    dotted_powers = jax_source(jax_stable_dotted_powers; have = (:a,), want = :total)
    for src in (dotted_complement, dotted, dotted_powers)
        @test !occursin("jnp.vectorize(", string(src))
        @test !occursin("<function", string(src))
    end
    @test !occursin("jnp.log(jnp.exp(", string(dotted))
    if rk_jax_available()
        a, k = [40.0, -3.0, 800.0], [2.0, 3.0, 5.0]
        r = rk_jax_evaluate(dotted_complement, "kernel", (a, k); grad = true)
        native = prepare(jax_stable_dotted_complement; have = (:a, :k), want = :total)
        @test r.value ≈ native(a, k) rtol = 1e-12
        @test r.value ≈ 2 / (1 + exp(40.0)) + 3 / (1 + exp(-3.0)) rtol = 1e-12
        @test r.grad ≈ [-2 * exp(-40.0), -3 * exp(-3.0) / (1 + exp(-3.0))^2, 0.0] rtol = 1e-10
        @test rk_jax_evaluate(literal_dotted, "kernel", (a, k)).value ≈
              3 / (1 + exp(-3.0)) rtol = 1e-12
        a, y = [800.0, -3.0, 0.5], [1.0, 2.0, 3.0]
        r = rk_jax_evaluate(dotted, "kernel", (a, y); grad = true)
        @test r.value ≈ prepare(jax_stable_dotted; have = (:a, :y), want = :total)(a, y) rtol = 1e-12
        @test isfinite(r.value) && all(isfinite, r.grad)
        # d/da of a + softplus(a) + y exp(-a) - softplus(a) + logsumexp(a).
        @test r.grad ≈ 1 .- y .* exp.(-a) .+ exp.(a .- 800.0) ./ sum(exp.(a .- 800.0)) rtol = 1e-10
        a = [300.0, -3.0, 0.5]
        r = rk_jax_evaluate(dotted_powers, "kernel", (a,); grad = true)
        @test r.value ≈ prepare(jax_stable_dotted_powers; have = (:a,), want = :total)(a) rtol = 1e-12
        @test r.grad ≈ exp.(a ./ 2) ./ 2 .- 2 .* exp.(-2 .* a) .+ exp.(a) rtol = 1e-10
    end
    # A dotted literal integer power is array code, as a float exponent's is
    # (todo 0fwta4r): `a .^ 2` is `a ** 2`, not a scalar helper vectorized
    # over `a`. An integer base's negative literal power is a float.
    literal_powers = jax_source(jax_literal_dotted_powers; have = (:a,), want = :total)
    integer_powers = jax_source(jax_literal_integer_powers; have = (:k,), want = :total)
    for src in (literal_powers, integer_powers)
        @test !occursin("jnp.vectorize(", string(src))
        @test !occursin("<function", string(src))
    end
    @test occursin("** 2", string(literal_powers))
    if rk_jax_available()
        a = [0.5, -1.25, 2.0, 3.5]
        r = rk_jax_evaluate(literal_powers, "kernel", (a,); grad = true)
        native = prepare(jax_literal_dotted_powers; have = (:a,), want = :total)
        @test r.value ≈ native(a) rtol = 1e-12
        @test r.grad ≈ 2 .* a .+ 3 .* a .^ 2 .+ 5 .* a .^ 4 .- a .^ -2 .- 2 .* a .^ -3 .+
                       2 .* exp.(2 .* a) rtol = 1e-10
        k = [2, -3, 1, 4]
        r = rk_jax_evaluate(integer_powers, "kernel", (k,))
        @test r.value ≈ prepare(jax_literal_integer_powers; have = (:k,), want = :total)(k) rtol = 1e-12
        @test r.value ≈ sum(k .^ 2) + sum(1 ./ k .^ 2) + length(k) rtol = 1e-12
    end
    if rk_jax_available()
        native_across = prepare(jax_stable_across; have = (:a,), want = :total)
        r = rk_jax_evaluate(across, "kernel", (800.0,); grad = true)
        @test r.value ≈ native_across(800.0) rtol = 1e-12
        @test r.value ≈ -800 rtol = 1e-12
        @test only(r.grad) ≈ -1.0 rtol = 1e-12
        arm = jax_source(jax_stable_arm; have = (:a,), want = :total)
        @test occursin("jax.lax.cond(", string(arm))
        native_arm = prepare(jax_stable_arm; have = (:a,), want = :total)
        for (x, slope) in ((800.0, -1.0), (-800.0, 1.0))
            r = rk_jax_evaluate(arm, "kernel", (x,); grad = true)
            @test r.value ≈ native_arm(x) rtol = 1e-12
            @test only(r.grad) ≈ slope rtol = 1e-12
        end
        square = jax_source(jax_stable_square; have = (:a,), want = :total)
        r = rk_jax_evaluate(square, "kernel", (1.0,); grad = true)
        @test r.value ≈ prepare(jax_stable_square; have = (:a,), want = :total)(1.0) rtol = 1e-12
        @test only(r.grad) ≈ -2 * exp(-2.0) + exp(0.5) / 2 rtol = 1e-12
        root = jax_source(jax_stable_sqrt; have = (:a,), want = :total)
        r = rk_jax_evaluate(root, "kernel", (800.0,); grad = true)
        @test r.value ≈ prepare(jax_stable_sqrt; have = (:a,), want = :total)(800.0) rtol = 1e-12
        @test r.value ≈ exp(400.0) rtol = 1e-12
        @test only(r.grad) ≈ exp(400.0) / 2 rtol = 1e-12
    end
    # The whole output, its vector fields stacked.
    @test occursin("jax.lax.scan(", string(jax_source(jax_scan_vector_fields;
                                                      have = (:a, :ys, :w0), want = :steps)))
    stacked = jax_source(jax_prep_stack; have = (:a, :x), want = :total, data = (; x = xs))
    @test occursin("np.stack(", string(stacked))
    if !rk_jax_available()
        @test_skip false
    else
        for ((k, have, args), src) in zip(cases, srcs)
            native = prepare(k; have, want = :total)
            r = rk_jax_evaluate(src, "kernel", args; grad = true)
            @test r.value ≈ native(args...) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), args[2:end]...), [args[1]])) rtol = 1e-6
        end
        native = prepare(jax_prep_stack; have = (:a, :x), want = :total)
        r = rk_jax_evaluate(stacked, "kernel", (0.7, xs); grad = true, prepare = true)
        @test r.value ≈ native(0.7, xs) rtol = 1e-12
    end
end

@testset "jax_source: log-sum-exp whose inputs are all -Inf" begin
    x = [1.0, 2.0, 3.0, -0.5]
    # Each `w` but the last has a cell, a fold step or a log-sum-exp whose
    # inputs are all -Inf; the last has no -Inf at all.
    ws = ([0.0, -Inf, 0.5, -Inf], [-Inf, -Inf, 0.0, -Inf], fill(-Inf, 4), [0.3, -0.2, 0.0, 0.1])
    have = (:a, :x, :w)
    kernels = (jax_unreached_cells, jax_unreached_fold, jax_unreached_lse)
    for k in kernels
        text = string(jax_source(k; have, want = :total))
        # Both `logaddexp`s are the module's `_rk_logaddexp` and `logsumexp`
        # its `_rk_logsumexp`, never `jnp.logaddexp` or `jsp.logsumexp`, whose
        # derivatives there are NaN.
        @test occursin("def _rk_logaddexp(", text) && !occursin("jnp.logaddexp", text)
        @test !occursin("jsp.logsumexp", text)
    end
    @test occursin("def _rk_logsumexp(", string(jax_source(jax_unreached_lse; have, want = :total)))
    if !rk_jax_available()
        @test_skip false
    else
        for k in kernels, w in ws
            src = jax_source(k; have, want = :total)
            native = prepare(k; have, want = :total)
            r = rk_jax_evaluate(src, "kernel", (0.7, x, w); grad = true)
            @test isfinite(r.value)
            @test r.value ≈ native(0.7, x, w) rtol = 1e-12
            @test isfinite(r.grad)
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x, w), [0.7])) rtol = 1e-6 atol = 1e-9
        end
        # `_rk_logsumexp`: the values of LogExpFunctions' `logsumexp`, no
        # entries and non-finite ones included; the softmax at finite entries;
        # when every entry is -Inf, the derivative 0, as native Enzyme's.
        for v in ([0.3, -1.2, 2.0], [0.5, 0.5], [0.0, -Inf], fill(-Inf, 3), Float64[],
                  [Inf, 0.0], [NaN, 0.0])
            program = """
                import jax, numpy as np
                jax.config.update("jax_enable_x64", True)
                import jax.numpy as jnp
                $(ReactiveKernelsJAX.PRELUDE["_rk_logsumexp"])
                v = np.asarray($(_rk_py(v)), dtype=np.float64)
                g = jax.grad(_rk_logsumexp)(v)
                print(repr(float(_rk_logsumexp(v))), *(repr(float(d)) for d in g))
                """
            out = parse.(Float64, split(read(`$RK_JAX_PYTHON -c $program`, String)))
            value, g = out[1], out[2:end]
            expected = logsumexp(v)
            @test isfinite(expected) ? isapprox(value, expected; rtol = 1e-15) :
                  isequal(value, expected)
            if all(isfinite, v)
                @test g ≈ exp.(v .- expected) rtol = 1e-14
            elseif !isempty(v) && all(==(-Inf), v)
                @test all(iszero, g)
            end
        end
        # `_rk_logaddexp`: the values of both `logaddexp`s, non-finite inputs
        # and ties included, and the derivatives of `_tie_exact_logaddexp`:
        # (1/2, 1/2) at a finite tie, (1, 0) at an infinite one.
        same(g, d) = isnan(d) ? isnan(g) : g == d
        for (u, v, du, dv) in ((0.3, 0.3, 0.5, 0.5), (-Inf, -Inf, 1.0, 0.0), (Inf, Inf, 1.0, 0.0),
                               (1.0, -Inf, 1.0, 0.0), (-Inf, 1.0, 0.0, 1.0), (Inf, -Inf, 1.0, 0.0),
                               (2.0, -1.0, 0.0, 0.0), (NaN, 1.0, NaN, NaN))
            program = """
                import jax, numpy as np
                jax.config.update("jax_enable_x64", True)
                import jax.numpy as jnp
                $(ReactiveKernelsJAX.PRELUDE["_rk_logaddexp"])
                u, v = np.float64($(_rk_py(u))), np.float64($(_rk_py(v)))
                g = jax.grad(_rk_logaddexp, argnums=(0, 1))(u, v)
                print(repr(float(_rk_logaddexp(u, v))), repr(float(g[0])), repr(float(g[1])))
                """
            value, gu, gv = parse.(Float64, split(read(`$RK_JAX_PYTHON -c $program`, String)))
            for expected in (logaddexp(u, v), ReactiveKernels._tie_exact_logaddexp(u, v))
                @test isfinite(expected) ? isapprox(value, expected; rtol = 1e-15) :
                      isequal(value, expected)
            end
            if isfinite(u) && isfinite(v) && u != v
                # A finite non-tie: the derivatives of log(exp(u) + exp(v)).
                @test gu ≈ exp(u - value) rtol = 1e-14
                @test gv ≈ exp(v - value) rtol = 1e-14
            else
                @test same(gu, du) && same(gv, dv)
            end
        end
    end
end

@testset "jax_source: reductions of a tuple of numbers" begin
    # `jax.numpy` reductions refuse a Python tuple: the tuple is one array of
    # its entries' promoted type (a float one for `logsumexp`), and a plate's
    # cells stay one `jax.vmap`.
    text = string(jax_source(jax_tuple_lse; have = (:a, :b), want = :result))
    @test occursin("_rk_logsumexp(jnp.asarray((a, b), dtype=jnp.float64))", text)
    mixed = string(jax_source(jax_tuple_lse_mixed; have = (:a, :b, :k), want = :result))
    @test occursin("_rk_logsumexp(jnp.asarray((a, b, k), dtype=jnp.float64))", mixed)
    have = (:mu, :y, :nu, :w)
    plated = string(jax_source(jax_tuple_mixture; have, want = :total))
    @test occursin("jax.vmap", plated) && occursin("_rk_logsumexp(jnp.asarray((", plated)
    reductions = string(jax_source(jax_tuple_reductions; have = (:a, :b, :n), want = :total))
    for f in ("jnp.sum", "jnp.max", "jnp.min", "jnp.prod")
        @test occursin(f * "(jnp.asarray((", reductions)
    end
    if !rk_jax_available()
        @test_skip false
    else
        lse = jax_source(jax_tuple_lse; have = (:a, :b), want = :result)
        native = prepare(jax_tuple_lse; have = (:a, :b), want = :result)
        # Finite entries, a tie, entries whose exponentials overflow or
        # underflow alone, and non-finite ones. The derivative in `a` is its
        # softmax weight; 0 when every entry is -Inf, as `_rk_logsumexp`'s.
        for (a, b) in ((0.3, -1.2), (0.5, 0.5), (700.0, 699.0), (-1000.0, 3.0), (-745.0, -750.0),
                       (2.0, -Inf), (-Inf, 1.0), (-Inf, -Inf), (Inf, 0.0))
            r = rk_jax_evaluate(lse, "kernel", (a, b); grad = true)
            expected = logsumexp((a, b))
            for value in (native(a, b), r.value)
                @test isfinite(expected) ? isapprox(value, expected; rtol = 1e-15) :
                      isequal(value, expected)
            end
            # `a - expected` is exact to about one rounding of `expected`
            # (1e-13 at 700), the weight relative to that.
            if isfinite(expected)
                @test r.grad ≈ exp(a - expected) rtol = 1e-12
            elseif a == b == -Inf
                @test iszero(r.grad)
            end
        end
        lse_mixed = jax_source(jax_tuple_lse_mixed; have = (:a, :b, :k), want = :result)
        r = rk_jax_evaluate(lse_mixed, "kernel", (0.3, -1.2, 2); grad = true)
        expected = logsumexp((0.3, -1.2, 2))
        @test r.value ≈ expected rtol = 1e-15
        @test r.grad ≈ exp(0.3 - expected) rtol = 1e-14
        # The mixture inside a plate: outliers make both components' log
        # densities about -800, whose exponentials underflow unshifted.
        src = jax_source(jax_tuple_mixture; have, want = :total)
        native = prepare(jax_tuple_mixture; have, want = :total)
        for y in ([0.1, -0.7, 1.9, 0.4], [40.0, -41.0, 0.2])
            r = rk_jax_evaluate(src, "kernel", (0.4, y, -1.0, 0.3); grad = true)
            @test isfinite(r.value)
            @test r.value ≈ native(0.4, y, -1.0, 0.3) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), y, -1.0, 0.3), [0.4])) rtol = 1e-6
        end
        src = jax_source(jax_tuple_reductions; have = (:a, :b, :n), want = :total)
        native = prepare(jax_tuple_reductions; have = (:a, :b, :n), want = :total)
        for (a, b, n) in ((0.7, -1.3, 3), (-2.0, 0.5, -4))
            r = rk_jax_evaluate(src, "kernel", (a, b, n); grad = true)
            @test r.value ≈ native(a, b, n) rtol = 1e-14
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), b, n), [a])) rtol = 1e-6
        end
    end
end

@testset "jax_source: reductions of gathers through ragged rows" begin
    # The gathered entries carry the row's lengths: the emitted cell masks.
    direct = string(jax_source(jax_gather_rows; have = (:x, :R, :a), want = :total))
    @test occursin("jnp.where((jnp.arange(", direct)
    @test occursin("jnp.vdot(jnp.where(", direct)
    x = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    Y = [[0.5, 1.0], [2.0], [0.1, 0.2, 0.3]]
    if !rk_jax_available()
        @test_skip false
    else
        # Rows of different lengths, and an empty row (padded with index 0,
        # which reads a valid entry that the mask then drops).
        for R in ([[2, 5], [1, 3, 7], [4]], [[2, 5], [1, 3, 7], [4], Int[]])
            for k in (jax_gather_indexed, jax_gather_rows)
                native = prepare(k; have = (:x, :R, :a), want = :total)
                expected = native(x, R, 1.3)
                fd = rk_fd_gradient(u -> native(u, R, 1.3), x)
                plain = jax_source(k; have = (:x, :R, :a), want = :total)
                r = rk_jax_evaluate(plain, "kernel", (x, R, 1.3); grad = true)
                @test r.value ≈ expected rtol = 1e-12
                @test r.grad ≈ fd rtol = 1e-6 atol = 1e-9
                prepared = jax_source(k; have = (:x, :R, :a), want = :total, data = (; R, a = 1.3))
                r = rk_jax_evaluate(prepared, "kernel", (x, R, 1.3); grad = true, prepare = true)
                @test r.value ≈ expected rtol = 1e-12
                @test r.grad ≈ fd rtol = 1e-6 atol = 1e-9
            end
        end
        native = prepare(jax_ragged_row_sums; have = (:a, :Y), want = :total)
        for src in (jax_source(jax_ragged_row_sums; have = (:a, :Y), want = :total),
                    jax_source(jax_ragged_row_sums; have = (:a, :Y), want = :total, data = (; Y)))
            prep = occursin("def prepare_data", string(src))
            r = rk_jax_evaluate(src, "kernel", (0.7, Y); grad = true, prepare = prep)
            @test r.value ≈ native(0.7, Y) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), Y), [0.7])) rtol = 1e-6
        end
    end
end

@testset "jax_source: leading ragged matrix gathers" begin
    M = [0.2 1.1; -0.6 0.4; 2.3 -1.2; 0.9 1.5]
    b = [0.7, -1.3]
    rows = [[3, 1, 3], Int[], [4]]
    larger = [[2, 4], [1], [2, 3, 3, 1], Int[], [4]]
    for k in (jax_gather_matrix_rows, jax_gather_matrix_contractions)
        have = (:M, :R, :b)
        native = prepare(k; have, want = :total)
        plain = jax_source(k; have, want = :total)
        prepared = jax_source(k; have, want = :total, data = (; R = rows, b))
        @test string(prepared) == string(jax_source(k; have, want = :total, data = (; R = larger, b)))
        if rk_jax_available()
            for R in (rows, larger, [Int[], Int[]])
                expected = native(M, R, b)
                grad = rk_fd_gradient(u -> native(reshape(u, size(M)), R, b), vec(M))
                for (src, mode) in ((plain, false), (prepared, :arguments))
                    result = rk_jax_evaluate(src, "kernel", (M, R, b); grad = true, prepare = mode)
                    @test result.value ≈ expected rtol = 1e-12 atol = 1e-12
                    @test vec(reduce(hcat, result.grad)') ≈ grad rtol = 1e-6 atol = 1e-8
                end
            end
            if k === jax_gather_matrix_rows
                for (src, mode) in ((plain, false), (prepared, :arguments))
                    M0 = zeros(0, size(M, 2))
                    result = rk_jax_evaluate(src, "kernel", (M0, [Int[]], b); grad = true, prepare = mode)
                    @test result.value == native(M0, [Int[]], b) == 0
                    @test isempty(result.grad)
                    @test_throws "cannot gather rows from an empty axis" rk_jax_evaluate(src, "kernel", (M0, [[1]], b); prepare = mode)
                    # A row past a nonempty matrix's end is out of bounds.
                    @test_throws BoundsError native(M, [[size(M, 1) + 1]], b)
                    @test_throws "index outside selected row" rk_jax_evaluate(src, "kernel", (M, [[size(M, 1) + 1]], b); prepare = mode)
                end
            end
        else
            @test_skip false
        end
    end
end

@testset "jax_source: reductions of padded matrices along their padded axes" begin
    # Snag jax-source-sum-c-bcfa9d53: `sum(cell; dims = 1)` of a matrix padded
    # along its first axis raised, and a whole `sum(cell)` read the padding.
    text = string(jax_source(jax_padded_matrix_axes; have = (:m, :Y, :c), want = :total))
    @test occursin("jnp.sum(jnp.where((jnp.arange(", text)
    @test occursin("stable=True", text)
    # No two entries tie in a `maximum` or `minimum` (a kink, whose finite
    # difference averages the two sides).
    m = [0.3, -0.8, 1.05]
    if !rk_jax_available()
        @test_skip false
    else
        # Rows of different lengths, and an empty row (the matrix is the
        # scalar's row alone).
        for Y in ([[0.5, 1.0], [2.0], [0.1, 0.2, 0.3]], [[0.5, 1.0], Float64[], [-0.4]])
            native = prepare(jax_padded_matrix_axes; have = (:m, :Y, :c), want = :total)
            src = jax_source(jax_padded_matrix_axes; have = (:m, :Y, :c), want = :total)
            r = rk_jax_evaluate(src, "kernel", (m, Y, 0.2); grad = true)
            @test r.value ≈ native(m, Y, 0.2) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(u -> native(u, Y, 0.2), m) rtol = 1e-6 atol = 1e-9
            native = prepare(jax_padded_matrix_outer; have = (:a, :Y), want = :total)
            src = jax_source(jax_padded_matrix_outer; have = (:a, :Y), want = :total)
            r = rk_jax_evaluate(src, "kernel", (0.7, Y); grad = true)
            @test r.value ≈ native(0.7, Y) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), Y), [0.7])) rtol = 1e-6
        end
    end
end

# A ragged row stored padded, broadcast beside an unpadded array (todo
# 2026-11-12T20-59-16-594-0smnvvu; sweep todo 2026-12-11T14-19-29-604-1ei0upo,
# decision 0qvzfus): the result takes Julia's broadcast length, a row of
# length one is repeated, and lengths Julia cannot broadcast raise its
# DimensionMismatch instead of returning a number.
@kernel jax_ragged_row_minus_matrix(a::Float64, X::Vector{Vector{Float64}},
                                    M::Matrix{Float64}) = begin
    lp = plate(X, Ref(M)) do xr, Ms
        x = vcat(a, xr)
        sum((x .- Ms) .^ 2)
    end
    total = sum(lp)
    return total
end
@kernel jax_ragged_row_times_vector(a::Float64, X::Vector{Vector{Float64}},
                                    w::Vector{Float64}) = begin
    lp = plate(X, Ref(w)) do xr, ws
        sum(a .* xr .* ws)
    end
    total = sum(lp)
    return total
end

@testset "jax_source: a ragged row beside an unpadded array takes Julia's broadcast length" begin
    M = [0.1 0.2; 0.3 0.4; 0.5 0.6]
    cases = (
        # rows of the matrix's length (3) and of length one
        (jax_ragged_row_minus_matrix, (:a, :X, :M), [[1.0, 2.0], Float64[]], M),
        # rows of length three, one and zero beside a vector of length one
        (jax_ragged_row_times_vector, (:a, :X, :w), [[1.0, 2.0, 3.0], [4.0], Float64[]], [0.5]),
        # rows of length three and one beside a vector of length three
        (jax_ragged_row_times_vector, (:a, :X, :w), [[1.0, 2.0, 3.0], [4.0]], [0.5, -1.0, 2.0]),
    )
    mismatched = (
        # a row of length two beside three matrix rows
        (jax_ragged_row_minus_matrix, (:a, :X, :M), [[1.0, 2.0], [3.0]], M),
        # an empty row beside a vector of length three
        (jax_ragged_row_times_vector, (:a, :X, :w), [[1.0, 2.0, 3.0], Float64[]], [0.5, -1.0, 2.0]),
    )
    for (spec, have, X, A) in (cases..., mismatched...)
        text = string(jax_source(spec; have, want = :total))
        @test occursin("_rk_fit_length(", text)
        @test occursin("DimensionMismatch", text)
    end
    if !rk_jax_available()
        @test_skip false
    else
        for (spec, have, X, A) in cases
            native = prepare(spec; have, want = :total)
            src = jax_source(spec; have, want = :total)
            r = rk_jax_evaluate(src, "kernel", (0.7, X, A); grad = true)
            @test r.value ≈ native(0.7, X, A) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), X, A), [0.7])) rtol = 1e-6
        end
        for (spec, have, X, A) in mismatched
            native = prepare(spec; have, want = :total)
            @test_throws DimensionMismatch native(0.7, X, A)
            src = jax_source(spec; have, want = :total)
            err = try
                rk_jax_evaluate(src, "kernel", (0.7, X, A))
                nothing
            catch e
                e
            end
            @test err !== nothing && occursin("DimensionMismatch", sprint(showerror, err))
        end
    end
end

# Modified Bessel functions of any order (snag jax-source-perio-96f952a3): a
# periodic Hilbert-space GP basis weights harmonic `j` by
# `besselix(j, 1 / rho^2)`, with the harmonics a data value.
@kernel jax_bessel_values(nu::Vector{Float64}, x::Vector{Float64}) = begin
    scaled = besselix.(nu, x)
    plain = besseli.(nu, x)
    return scaled
end
@kernel jax_bessel_scale(rho::Float64, h::Vector{Float64}, sigma::Float64) = begin
    a = 1 / rho^2
    s = sum(log.(sigma .* besselix.(h, a))) + besselix(3, a) + besseli(0, rho) + besseli(2.5, rho)
    return s
end
# A data-only recipe: `prepare_data` computes it with SciPy.
@kernel jax_bessel_prepared(w::Float64, h::Vector{Float64}, x::Vector{Float64}) = begin
    basis = besselix.(h, x)
    s = w * sum(basis)
    return s
end

@testset "jax_source: modified Bessel functions of any order" begin
    values = string(jax_source(jax_bessel_values; have = (:nu, :x), want = :scaled))
    @test occursin("_rk_besselix(nu, x)", values)
    @test occursin("jax.custom_jvp", values)
    plain = string(jax_source(jax_bessel_values; have = (:nu, :x), want = :plain))
    @test occursin("_rk_besseli(nu, x)", plain) && occursin("def _rk_besselix(", plain)
    scale = string(jax_source(jax_bessel_scale; have = (:rho, :h, :sigma), want = :s))
    # A literal order 0 or 1 stays jax.scipy.special's own function.
    @test occursin("jsp.i0(", scale) && occursin("_rk_besselix(3, ", scale)
    prepared = jax_source(jax_bessel_prepared; have = (:w, :h, :x), want = :s,
                          data = (; h = [1.0, 2.0], x = [0.5, 3.0]))
    @test occursin("ssp.ive(", string(prepared))
    @test !occursin("_rk_besselix", string(prepared))
    if !rk_jax_available()
        @test_skip false
    else
        # Orders on both sides of the expansion's order 25 and x on both
        # sides of the series' x = 30; negative x and orders where Julia
        # defines them.
        nus = [0.0, 0.5, 1.0, 2.0, 3.5, 7.0, 12.0, 24.5, 25.0, 40.0, 120.0]
        xs = [1e-6, 0.3, 2.0, 9.0, 29.5, 31.0, 80.0, 400.0, 5e3, 1e6]
        nu = [repeat(nus; inner = length(xs)); 3.0; 4.0; -2.0; -3.0; 0.0]
        x = [repeat(xs; outer = length(nus)); -7.0; -0.4; 2.5; 50.0; 0.0]
        # Unscaled, past x ~ 700 Julia's `besseli` throws on overflow (JAX's is
        # Inf), so it is compared where it is finite.
        finite = abs.(x) .<= 400
        for (want, nu, x) in ((:scaled, nu, x), (:plain, nu[finite], x[finite]))
            native = prepare(jax_bessel_values; have = (:nu, :x), want)(nu, x)
            src = jax_source(jax_bessel_values; have = (:nu, :x), want)
            got = rk_jax_evaluate(src, "kernel", (nu, x)).value
            @test all(isapprox(g, n; rtol = 1e-12) || g == n for (g, n) in zip(got, native))
        end
        native = prepare(jax_bessel_scale; have = (:rho, :h, :sigma), want = :s)
        src = jax_source(jax_bessel_scale; have = (:rho, :h, :sigma), want = :s)
        h = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        for rho in (0.05, 0.3, 0.9, 2.0)
            r = rk_jax_evaluate(src, "kernel", (rho, h, 1.3); grad = true)
            @test r.value ≈ native(rho, h, 1.3) rtol = 1e-12
            @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), h, 1.3), [rho])) rtol = 1e-6
        end
        native = prepare(jax_bessel_prepared; have = (:w, :h, :x), want = :s)
        hp, xp = [0.0, 1.0, 2.5, 30.0], [0.2, 4.0, 45.0, 12.0]
        src = jax_source(jax_bessel_prepared; have = (:w, :h, :x), want = :s, data = (; h = hp, x = xp))
        r = rk_jax_evaluate(src, "kernel", (0.7, hp, xp); grad = true, prepare = true)
        @test r.value ≈ native(0.7, hp, xp) rtol = 1e-12
        @test r.grad ≈ native(1.0, hp, xp) rtol = 1e-12
    end
end

# Keyword calls in a plain helper's lowered code (snag
# jax-source-perio-96f952a3), `Core.kwcall(NamedTuple{names}(values), f,
# args...)`: the call with those keyword arguments, as source spells it. The
# shape of BRM's `hsgp_sqrt_spd`, a spectral scale over a basis' frequencies.
jax_kw_sqrt_spd(lambda, sigma, rho) =
    sigma .* exp.(-0.25 .* (rho * rho) .* vec(sum(lambda; dims = 2)))
@kernel jax_kw_plain(rho::Float64, lambda::Matrix{Float64}) = begin
    scale = jax_kw_sqrt_spd(lambda, 1.3, rho)
    s = sum(scale)
    return s
end
# A keyword call RK has no translation for names the keyword call (BRM's
# periodic basis read "a type applied to a computed parameter").
jax_kw_inner(x, k; anchor = nothing, mask = nothing) = x .* k
jax_kw_outer(x, k) = jax_kw_inner(x, k; anchor = nothing, mask = nothing)
@kernel jax_kw_refused(k::Float64, x::Vector{Float64}) = begin
    b = jax_kw_outer(x, k)
    s = sum(b)
    return s
end

@testset "jax_source: keyword calls in a plain helper" begin
    src = jax_source(jax_kw_plain; have = (:rho, :lambda), want = :s)
    @test occursin("jnp.sum(lambda_, axis=2 - 1, keepdims=True)", string(src))
    @test_throws "keyword arguments to `jax_kw_inner` have no JAX translation" jax_source(
        jax_kw_refused; have = (:k, :x), want = :s)
    if !rk_jax_available()
        @test_skip false
    else
        lambda = [0.1 0.4; 0.9 1.6; 2.5 0.3]
        native = prepare(jax_kw_plain; have = (:rho, :lambda), want = :s)
        r = rk_jax_evaluate(src, "kernel", (0.7, lambda); grad = true)
        @test r.value ≈ native(0.7, lambda) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), lambda), [0.7])) rtol = 1e-6
    end
end

# Python's `*`, `/` and `@` share one precedence level and associate left, and
# floating-point `+` is not associative: an operand after the first keeps its
# parentheses when it is an expression of the operator's own level (snag
# jax-source-drops-410c82c2). With `B` 3×2, `a * B / (1 + s * B) @ w` fails to
# broadcast `a` against `B`; with `y == z` large, `s + y - z` is 0, not `s`.
@kernel jax_grouped(s::Float64, a::Vector{Float64}, B::Matrix{Float64}, w::Vector{Float64},
                    y::Vector{Float64}, z::Vector{Float64}) = begin
    v = a .* ((B ./ (1 .+ s .* B)) * w)
    c = s .+ (y .- z)
    lp = sum(v) + sum(c)
    return lp
end

@testset "jax_source: same-level operands keep their grouping" begin
    src = string(jax_source(jax_grouped; have = (:s, :a, :B, :w, :y, :z), want = :lp))
    @test occursin("a * (B / (1 + s * B) @ w)", src)
    @test occursin("s + (y - z)", src)
    if !rk_jax_available()
        @test_skip false
    else
        a, B, w = [1.0, 2.0, 3.0], [1.0 4.0; 2.0 5.0; 3.0 6.0], [0.5, 0.25]
        y = z = fill(1e20, 3)
        native = prepare(jax_grouped; have = (:s, :a, :B, :w, :y, :z), want = :lp)
        r = rk_jax_evaluate(jax_source(jax_grouped; have = (:s, :a, :B, :w, :y, :z), want = :lp),
                            "kernel", (0.7, a, B, w, y, z); grad = true)
        @test r.value ≈ native(0.7, a, B, w, y, z) rtol = 1e-12
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), a, B, w, y, z), [0.7])) rtol = 1e-6
    end
end

# A throw under a data-dependent condition is a runtime check masked by that
# condition, so it raises exactly where the native kernel throws (snag
# jax-source-refus-05f10f2c). A ternary whose other arm is the value emits no
# `lax.cond`: the check, then that arm.
@testset "jax_source: a throw that depends on data is a masked runtime check" begin
    ternary = string(jax_source(jax_throw_ternary; have = (:x, :s), want = :total))
    @test occursin("_rk_check(s >= 0, \"scale must be nonnegative\")", ternary)
    @test !occursin("jax.lax.cond(", last(split(ternary, "\ndef kernel(")))
    cells = string(jax_source(jax_throw_cells; have = (:x, :r, :s), want = :total))
    # The cell's check holds for lanes that take either outer arm.
    @test occursin("_rk_check(jnp.logical_not(jnp.logical_and(", cells)
    @test occursin("\"xi is too large\"", cells)
    @test occursin("\"x must be positive\"", cells) && occursin("\"rate must be positive\"", cells)
    @test occursin("jnp.hypot(", string(jax_source(jax_hypot_mixed; have = (:x,), want = :h)))
    if !rk_jax_available()
        @test_skip false
    else
        x = [0.5, -1.0, 3.0, -200.0]
        for (kernel, have, args) in ((jax_throw_ternary, (:x, :s), (x, 0.7)),
                                     (jax_throw_ternary, (:x, :s), (x, 0.0)),
                                     (jax_throw_cells, (:x, :r, :s), (x, 0.7, 1.3)))
            native = prepare(kernel; have, want = :total)
            r = rk_jax_evaluate(jax_source(kernel; have, want = :total), "kernel", args; grad = true)
            @test r.value ≈ native(args...) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(u -> native(u, args[2:end]...), args[1]) rtol = 1e-6
        end
        native = prepare(jax_hypot_mixed; have = (:x,), want = :h)
        r = rk_jax_evaluate(jax_source(jax_hypot_mixed; have = (:x,), want = :h), "kernel", (0.7,);
                            grad = true)
        @test r.value ≈ native(0.7) rtol = 1e-14
        @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u)), [0.7])) rtol = 1e-6
        # Each check raises with its message where the native kernel throws.
        src = jax_source(jax_throw_ternary; have = (:x, :s), want = :total)
        @test_throws DomainError prepare(jax_throw_ternary; have = (:x, :s), want = :total)(x, -0.5)
        @test_throws "scale must be nonnegative" rk_jax_evaluate(src, "kernel", (x, -0.5))
        src = jax_source(jax_throw_cells; have = (:x, :r, :s), want = :total)
        native = prepare(jax_throw_cells; have = (:x, :r, :s), want = :total)
        for (args, message, E) in (((vcat(x, 250.0), 0.7, 1.3), "xi is too large", DomainError),
                                   ((x, -0.7, 1.3), "x must be positive", DomainError),
                                   ((x, 0.7, -1.3), "rate must be positive", ArgumentError))
            @test_throws E native(args...)
            @test_throws message rk_jax_evaluate(src, "kernel", args)
        end
    end
end

# A package that generates methods (StanBlocks' `@deffun @juliacompat` writes
# them into its caller's module) keeps each method's source and hands it to
# `jax_source` through a registered provider, since the method's author cannot
# write `@traceable` on it (snag register-generat-a22e2325). The macro stands in
# for such a package: it defines the method and keeps its source.
const JAX_GENERATED_SOURCES = Dict{Any,TraceableSource}()
macro jax_test_generate(def)
    signature, body = def.args
    names = Tuple(a isa Expr ? a.args[1] : a for a in signature.args[2:end])
    source = TraceableSource(names, body, __module__)
    quote
        $(esc(def))
        JAX_GENERATED_SOURCES[$(esc(signature.args[1]))] = $source
    end
end
# A PK-propagator-like method: a loop over a fixed range writing into an
# array, and a branch whose arms assign an outer local.
@jax_test_generate function jax_test_propagator(dt::Real, x::AbstractVector)
    T = promote_type(typeof(dt), eltype(x))
    state = Vector{T}(undef, 3)
    for i in 1:3
        state[i] = x[i] * exp(-i * dt)
    end
    total = zero(T)
    if dt > 0
        total = sum(state) / (1 + dt)
    else
        total = sum(state)
    end
    return total
end
# A method with a `break`, translated on both device and host.
@jax_test_generate function jax_test_first_at(x::AbstractVector, target::Real)
    found = 0
    for i in eachindex(x)
        if x[i] >= target
            found = i
            break
        end
    end
    return found
end
@kernel jax_generated(dt::Float64, x::Vector{Float64}) = begin
    y = jax_test_propagator(dt, x)
    return y
end
@kernel jax_generated_prep(theta::Float64, x::Vector{Float64}) = begin
    at = jax_test_first_at(x, 1.0)
    total = theta * at
    return total
end
# The provider answers by mode, so the refusal without a source and the
# provider's contract are checked in the same process.
const JAX_PROVIDER_MODE = Ref(:off)
jax_test_provider(f, argument_types) =
    JAX_PROVIDER_MODE[] === :off ? nothing :
    JAX_PROVIDER_MODE[] === :wrong_type ? (:x, :(x + 1), @__MODULE__) :
    JAX_PROVIDER_MODE[] === :wrong_arity ? TraceableSource((:x,), :(x + 1), @__MODULE__) :
    get(JAX_GENERATED_SOURCES, f, nothing)
register_source_provider!(jax_test_provider)

@testset "jax_source: a generated method's source from a registered provider" begin
    have = (:dt, :x)
    # No source: the loop and the branch are refused, naming the hook.
    JAX_PROVIDER_MODE[] = :off
    err = try
        jax_source(jax_generated; have, want = :y)
    catch e
        e
    end
    @test err isa JAXEmissionError
    @test occursin("has loops or branches", sprint(showerror, err))
    @test occursin("register_source_provider!", sprint(showerror, err))
    x = [0.2, 0.7, 1.4, 0.3, 2.0]
    try
        JAX_PROVIDER_MODE[] = :on
        text = string(jax_source(jax_generated; have, want = :y))
        # The loop's steps are independent, so they run side by side.
        @test occursin("_rk_mapped_rows(", text)
        @test !occursin("jax.lax.fori_loop(", text)
        @test occursin("jax.lax.cond(", text)
        @test !occursin(r"^\s*for "m, text)
        # A provider's break uses the same device loop exit as @traceable;
        # prepare_data retains the host Python break.
        device = jax_source(jax_generated_prep;
            have = (:theta, :x), want = :total)
        prep = jax_source(jax_generated_prep; have = (:theta, :x), want = :total, data = (; x))
        @test [f.name for f in prep.functions] == rk_jax_prepared_names("kernel")
        # The method is a host helper that `prepare_data` calls.
        text = string(prep)
        helper = split(split(text, "def _jax_test_first_at_np(")[2], "\n\n\n")[1]
        @test occursin("break", helper) && !occursin("jnp.", helper)
        @test occursin("_jax_test_first_at_np(x, 1.0)",
                       split(split(text, "def prepare_data")[2], "\ndef kernel")[1])
        # One module for every data length: the loop stays a loop.
        @test string(jax_source(jax_generated_prep; have = (:theta, :x), want = :total,
                                data = (; x = [x; x; x]))) == text
        # Registering the same provider again changes nothing.
        @test register_source_provider!(jax_test_provider) === jax_test_provider
        @test count(p -> p === jax_test_provider, ReactiveKernels._SOURCE_PROVIDERS) == 1
        if !rk_jax_available()
            @test_skip false
        else
            native = prepare(jax_generated; have, want = :y)
            src = jax_source(jax_generated; have, want = :y)
            x3 = [0.4, -1.1, 0.9]
            for dt in (0.6, -0.3)    # each arm of the branch
                r = rk_jax_evaluate(src, "kernel", (dt, x3); grad = true)
                @test r.value ≈ native(dt, x3) rtol = 1e-12
                @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u), x3), [dt])) rtol = 1e-6
            end
            native = prepare(jax_generated_prep; have = (:theta, :x), want = :total)
            for values in (x, Float64[], [0.2, 0.7])
                got = rk_jax_evaluate(device, "kernel", (0.7, values); grad=true)
                @test got.value ≈ native(0.7, values) rtol=1e-12
                @test got.grad ≈ jax_test_first_at(values, 1.0)
            end
            @test rk_jax_evaluate(prep, "kernel", (0.7, x); prepare = true).value ≈
                  native(0.7, x) rtol = 1e-12
        end
        # A provider returns `nothing` or a `TraceableSource` over the call's
        # arguments; anything else is an error, not a silent fallback.
        JAX_PROVIDER_MODE[] = :wrong_type
        @test_throws "a provider returns `nothing` or a `TraceableSource`" jax_source(jax_generated;
            have, want = :y)
        JAX_PROVIDER_MODE[] = :wrong_arity
        @test_throws "returned a source over 1 arguments" jax_source(jax_generated; have, want = :y)
    finally
        JAX_PROVIDER_MODE[] = :off
    end
    # Native execution never reads the source.
    @test prepare(jax_generated; have, want = :y)(0.6, x) ≈ jax_test_propagator(0.6, x)
    # `TraceableSource` records body-level returns as lazy expressions.
    s = TraceableSource([:x, :n], quote
        y = x * n
        return y
    end, @__MODULE__)
    @test s.argument_names === (:x, :n) && s.mod === @__MODULE__
    @test !occursin("return", string(s.body))
    guarded_source = TraceableSource((:x,),
        quote
            if x > 0
                return x
            end
            -x
        end, @__MODULE__)
    @test !ReactiveKernels._traceable_has_return(guarded_source.body)
    @test_throws "as `Symbol`s" TraceableSource(("x",), :x, @__MODULE__)
    @test_throws "the argument name `x` twice" TraceableSource((:x, :x), :x, @__MODULE__)
end

# A generated method with keyword formals: its provider declares them, and a
# keyword call binds them and runs the omitted defaults.
const JAX_KEYWORD_BODY = quote
    total = zero(x)
    for j in 1:k
        total += x * j / scale
    end
    total
end
@eval jax_test_keywords(x; k::Int, scale = 2.0) = $JAX_KEYWORD_BODY
JAX_GENERATED_SOURCES[jax_test_keywords] = TraceableSource((:x,), JAX_KEYWORD_BODY, @__MODULE__;
    keywords = (:(k::Int), :(scale = 2.0)))
@kernel jax_keywords(x::Float64) = begin
    y = jax_test_keywords(x; k = 3) + jax_test_keywords(x; k = 2, scale = 0.5)
end

@testset "jax_source: a provided method's keyword formals bind a keyword call" begin
    try
        # Without the provider's source, the keyword call has no translation.
        JAX_PROVIDER_MODE[] = :off
        @test_throws "keyword arguments to `jax_test_keywords` have no JAX translation" jax_source(
            jax_keywords; want = :y)
        JAX_PROVIDER_MODE[] = :on
        src = jax_source(jax_keywords; want = :y)
        @test occursin("jax.lax.fori_loop(", string(src))
        if !rk_jax_available()
            @test_skip false
        else
            native = prepare(jax_keywords; want = :y)
            for x in (0.7, -1.3)
                r = rk_jax_evaluate(src, "kernel", (x,); grad = true)
                @test r.value ≈ native(x) ≈ jax_test_keywords(x; k = 3) + jax_test_keywords(x; k = 2, scale = 0.5)
                @test r.grad ≈ only(rk_fd_gradient(u -> native(only(u)), [x])) rtol = 1e-6
            end
        end
    finally
        JAX_PROVIDER_MODE[] = :off
    end
end

# Shape guards must translate their diagnostics without descending into
# Julia's printing internals (snag jax-dimension-gu-a59f4726). Keep the guard
# inside a helper, as generated source providers and ordinary callers do.
@traceable function jax_test_check_dimension(x::Matrix{Float64}, axis::Int,
                                           expected::Int, fname::Symbol, argname::Symbol)
    actual = size(x, axis)
    actual == expected || throw(DimensionMismatch(
        string(fname, ": ", argname, " dimension ", axis, " is ", actual, ", expected ", expected)))
    nothing
end

@traceable function jax_test_guarded_sum(x::Matrix{Float64})
    jax_test_check_dimension(x, 1, 2, :guarded_sum, :x)
    sum(x)
end

@kernel jax_dimension_guard(x::Matrix{Float64}) = begin
    result = jax_test_guarded_sum(x)
    return result
end

# A plain helper's lowered call and a provider's structured body reach the
# same string translation. The expected dimension comes from another input.
jax_test_dimension_message(actual, expected) =
    string(:guarded_sum, ": x has ", actual, " rows, expected ", expected)
@jax_test_generate function jax_test_provider_guard(x::Matrix{Float64}, reference::Matrix{Float64})
    actual, expected = size(x, 1), size(reference, 1)
    actual == expected || throw(DimensionMismatch(jax_test_dimension_message(actual, expected)))
    sum(x)
end

@kernel jax_dimension_prep(a::Float64, x::Matrix{Float64}) = begin
    checked = jax_test_guarded_sum(x)
    result = a * checked
    return result
end

@kernel jax_dimension_provider(a::Float64, x::Matrix{Float64}, reference::Matrix{Float64}) = begin
    checked = jax_test_provider_guard(x, reference)
    result = a * checked
    return result
end

@testset "jax_source: string-built shape-guard diagnostics" begin
    src = jax_source(jax_dimension_guard; have = (:x,), want = :result)
    @test occursin("raise ValueError(", string(src))
    @test !occursin("jax.lax.cond(", string(src))
    native = prepare(jax_dimension_guard; have = (:x,), want = :result)
    have = (:a, :x)
    x = reshape(collect(1.0:6.0), 2, 3)
    prep = jax_source(jax_dimension_prep; have, want = :result, data = (; x))
    @test [f.name for f in prep.functions] == rk_jax_prepared_names("kernel")
    try
        JAX_PROVIDER_MODE[] = :on
        provider = jax_source(jax_dimension_provider; have = (:a, :x, :reference), want = :result)
        native_provider = prepare(jax_dimension_provider; have = (:a, :x, :reference), want = :result)
        for n in (0, 1, 19)
            data = reshape(collect(1.0:(2n)), 2, n)
            # Neither values nor data extents are baked into the module.
            @test string(jax_source(jax_dimension_prep; have, want = :result,
                                    data = (; x = data))) == string(prep)
            @test native(data) == sum(data)
            if rk_jax_available()
                @test rk_jax_evaluate(src, "kernel", (data,)).value == sum(data)
                r = rk_jax_evaluate(prep, "kernel", (0.7, data); grad = true, prepare = :arguments)
                @test r.value ≈ 0.7 * sum(data)
                @test r.grad == sum(data)
                # One provider module also accepts changed expected sizes
                # and empty data, with ordinary JAX AD.
                changed = n == 0 ? data : permutedims(data)
                r = rk_jax_evaluate(provider, "kernel", (0.7, changed, changed); grad = true)
                @test r.value ≈ native_provider(0.7, changed, changed)
                @test r.grad == sum(changed)
            end
        end
        bad = zeros(3, 4)
        message = "guarded_sum: x dimension 1 is 3, expected 2"
        @test_throws message native(bad)
        @test_throws "guarded_sum: x has 3 rows, expected 2" native_provider(0.7, bad, x)
        if rk_jax_available()
            @test_throws message rk_jax_evaluate(src, "kernel", (bad,))
            @test_throws message rk_jax_evaluate(prep, "kernel", (0.7, bad); prepare = true)
            @test_throws "guarded_sum: x has 3 rows, expected 2" rk_jax_evaluate(
                provider, "kernel", (0.7, bad, x))
        else
            @test_skip false
        end
    finally
        JAX_PROVIDER_MODE[] = :off
    end
end

# Declared for any storage, so that a view fits too; the exported program takes a dense array.
@kernel open_storage(w::AbstractVector{Float64}, X::AbstractMatrix{Float64}) = begin
    value = sum(X * w) + w[1]
    return value
end
@kernel open_storage_kind(c::Float64, w::AbstractVector{Float64}) = begin
    scale = w isa Vector ? 2.0 : 1.0
    value = c * scale
end
@kernel open_number(x::Real) = begin value = 2 * x end
@kernel open_elements(x::AbstractVector) = begin value = sum(x) end
@kernel open_real_elements(x::AbstractVector{Real}) = begin value = sum(x) end
const DENSE_STORAGE = (; w = Vector{Float64}, X = Matrix{Float64})

@testset "an input declared for any storage is taken as a dense array" begin
    text(kernel; options...) = string(jax_source(kernel; options...))
    @test text(open_storage) == text(open_storage; types = DENSE_STORAGE)
    # The default storage says nothing about whether Julia received a view.
    original = prepare(open_storage_kind; have = (:c, :w), want = :value)
    w = [1.0, 2.0]
    @test original(3.0, w) == 6.0
    @test original(3.0, view(w, :)) == 3.0
    for data in (nothing, (:w,))
        @test_throws "`isa` cannot be decided" jax_source(open_storage_kind; have = (:c, :w), want = :value, data)
    end
    # Types for some of the inputs leave the others as they are without.
    @test text(open_storage) == text(open_storage; types = (; w = Vector{Float64})) == text(open_storage; types = (; X = Matrix{Float64}))
    # Also where the inputs outside of `data` go into functions of their own.
    data, functions = (; X = [1.0 2.0; 3.0 4.0]), (value = :value,)
    @test text(open_storage; data, functions) == text(open_storage; data, functions, types = (; w = Vector{Float64}))
    for (kernel, type) in ((open_number, "Real"), (open_elements, "AbstractVector"), (open_real_elements, "AbstractVector{Real}"))
        @test_throws "the HAVE value `x` has type `$type`; pass a concrete type with `types`" jax_source(kernel)
    end
end
