module CppDataSplitTests
# `cpp_data_split` (src/cpp_data_split.jl): the values a kernel computes from
# its data inputs alone become a kernel of their own, and the varying kernel
# takes them as inputs (snag `cpp-entry-data-v-c907db3a`). Splits are checked
# by their prepared names, by native evaluation of both halves against the
# whole kernel, and by the compiled entries. The gradient check runs where
# `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin, as in
# test_cpp_gradient_entry.jl.
using ReactiveKernels, ReactiveKernelsCpp, LinearAlgebra, Test, Libdl
import Eigen_jll

# A smooth of one covariate: a basis matrix and a spectral matrix the data
# determine, the second read entry by entry and through its extents.
@kernel ds_smooth(x::Vector{Float64}, m::Int64, beta, amplitude, scale) = begin
    half = 1.5 * maximum(abs, x)
    rates = [(3.0 * j / (2.0 * half))^2 for j in 1:m]
    omega2 = [rates[j] * k for j in 1:m, k in 1:1]
    PHI = [sin(sqrt(rates[j]) * (v + half)) / sqrt(half) for v in x, j in 1:m]
    d = size(omega2, 2)
    weights = [amplitude * scale^d * exp(-0.5 * scale^2 * omega2[j, 1]) for j in axes(omega2, 1)]
    value = PHI * (weights .* beta)
    return value
end
@kernel ds_model(q::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}, m::Int64) = begin
    amplitude = exp(q[1])
    scale = exp(q[2])
    beta = q[3:(m + 2)]
    f = ds_smooth(x, m, beta, amplitude, scale)
    total = sum(abs2, y)
    width = x[end] - x[1]
    shift = 2.0 * width
    n = length(y)
    literal = [0.5, 0.25]
    lp = sum(y .* f) - 0.5 * sum(abs2, f) - 0.5 * total * amplitude + shift * scale +
        n * q[1] + sum(literal) * q[2]
end
const DS_TYPES = (; q = Vector{Float64}, x = Vector{Float64}, y = Vector{Float64}, m = Int64)
ds_split(; kwargs...) = cpp_data_split(ds_model; data = (:x, :y, :m), want = :lp, types = DS_TYPES, kwargs...)
const DS_DATA = ((collect(range(-1.0, 1.0; length = 5)), [1.0, -0.5, 2.0, 0.25, 0.0], 3),
                 (collect(range(-2.0, 0.5; length = 11)), collect(range(-1.0, 1.0; length = 11)), 5))
ds_q(m) = collect(range(0.4, -0.3; length = m + 2))

tupled(x) = x isa Tuple ? x : (x,)
inputs_of(spec) = [v.name for v in plan(spec).have]
recipe_outputs(spec) = [v.name for r in plan(spec).recipes for v in r.outputs]
# Both halves of a split, natively: `varying` on its inputs and the data half's
# outputs.
function natively(split, inputs, data)
    prepared = split.data === nothing ? () : tupled(prepare(split.data)(data...))
    prepare(split.varying)(inputs..., prepared...)
end

@testset "a called kernel's data arrays and the reductions over data are prepared" begin
    split = ds_split()
    @test split isa CppDataSplit
    # `size(omega2, 2)` and `axes(omega2, 1)` are a scalar and a range: the
    # varying kernel computes them, from `omega2`.
    @test split.prepared == [Symbol("f.omega2"), :total, Symbol("f.PHI_index"), Symbol("f.PHI_compact")]
    @test inputs_of(split.varying) == [:q, :x, :y, :m, split.prepared...]
    @test inputs_of(split.data) == [:x, :y, :m]
    @test split.types[Symbol("f.PHI_compact")] == Matrix{Float64} && split.types.total == Float64
    @test split.types.q == Vector{Float64}
    left = recipe_outputs(split.varying)
    @test Symbol("f.d") in left && :shift in left && :literal in left
    @test !(Symbol("f.rates") in left) && !(Symbol("f.PHI") in left)
    for (x, y, m) in DS_DATA
        q = ds_q(m)
        @test natively(split, (q, x, y, m), (x, y, m)) ≈ prepare(ds_model; want = :lp)(q, x, y, m) rtol = 1e-14
    end
    @test occursin("prepared = (f.omega2, total, f.PHI_index, f.PHI_compact)", sprint(show, split))
end

@testset "the split follows from the program and its types" begin
    split, again = ds_split(), ds_split()
    for half in (:data, :varying)
        source(s) = cpp_source(getfield(s, half); types = s.types, name = :half, runtime = :portable)
        @test source(split) == source(again)
    end
    # Positional types, in the order of the inputs.
    @test ds_split(; types = Tuple(DS_TYPES)).prepared == split.prepared
    # `want` with several ports prepares what any of them needs.
    @test ds_split(; want = (:lp, :shift)).prepared == split.prepared
    # A cut with fewer inputs takes the others as they are computed.
    @test cpp_data_split(ds_model; data = :y, have = (:f, :y, :amplitude, :scale, :q, :x), want = :lp,
        types = (; DS_TYPES..., f = Vector{Float64}, amplitude = Float64, scale = Float64)).prepared == [:total]
end

# A check that returns its argument, and views of it, borrow the input.
@traceable function ds_check_length(x, n)
    length(x) == n || throw(DimensionMismatch("no row for (n) entries"))
    return x
end
@kernel ds_pass(q::Float64, x::Vector{Float64}, n::Int64) = begin
    checked = ds_check_length(x, n)
    tail = view(x, 2:n)
    lp = sum(checked .* q) + sum(tail .* q)
end
# One path returns the input, the other a new array.
@kernel ds_centred(q::Float64, x::Vector{Float64}, on::Bool) = begin
    used = on ? x .- x[1] : x
    lp = sum(used .* q)
end
# One statement with several results is computed once, whatever each result is.
@traceable ds_modes(x) = (x .* 2.0, x[1], sum(x))
@kernel ds_multi(q::Float64, x::Vector{Float64}) = begin
    (modes, centre, width) = ds_modes(x)
    lp = sum(modes .* q) + centre * q + width
end
@kernel ds_logs(w::Vector{Float64}) = begin
    logs = log.(w)
    return logs
end
# Values of called kernels without a name of their own, beside a port with the
# name one of them gets.
@kernel ds_twice(q::Float64, w::Vector{Float64}, v::Vector{Float64}) = begin
    a = ds_logs(w)
    b = ds_logs(v)
    lp = sum(a .* q) + sum(b .* q) + sum(ds_logs(w .+ v) .* q)
end
@kernel ds_kinds(q::Float64, x::Vector{Float64}, k::Vector{Int64}) = begin
    above = x .> 0.0
    ordered = sort(x)
    stats = (total = sum(x), n = length(x))
    positions = 1:length(x)
    picks = x[k]
    lp = q * sum(above) + q * ordered[1] + stats.total * q + stats.n +
        sum(i -> x[i] * q, positions) + sum(picks .* q)
end

@testset "what is prepared" begin
    x, v, k = [1.0, 3.0, 0.5], [2.0, 0.25, 4.0], [2, 2, 1]
    agrees(split, spec, inputs, data) =
        natively(split, inputs, data) ≈ prepare(spec; want = :lp)(inputs...)
    pass = cpp_data_split(ds_pass; data = (:x, :n), want = :lp)
    @test isempty(pass.prepared) && pass.data === nothing
    @test inputs_of(pass.varying) == [:q, :x, :n]
    @test agrees(pass, ds_pass, (0.3, x, 3), (x, 3))
    centred = cpp_data_split(ds_centred; data = (:x, :on), want = :lp)
    @test centred.prepared == [:used]
    @test agrees(centred, ds_centred, (0.3, x, true), (x, true)) && agrees(centred, ds_centred, (0.3, x, false), (x, false))
    multi = cpp_data_split(ds_multi; data = :x, want = :lp)
    @test multi.prepared == [:modes, :centre, :width]
    @test agrees(multi, ds_multi, (0.3, x), (x,))
    twice = cpp_data_split(ds_twice; data = (:w, :v), want = :lp)
    @test length(twice.prepared) == 3 && allunique(twice.prepared) && issubset([:a, :b], twice.prepared)
    @test !any(occursin('#', string(n)) for n in twice.prepared)
    @test agrees(twice, ds_twice, (0.3, x, v), (x, v))
    kinds = cpp_data_split(ds_kinds; data = (:x, :k), want = :lp)
    @test Set(kinds.prepared) == Set([:above, :ordered, :stats, :picks])
    @test kinds.types.above == Vector{Bool} && kinds.types.ordered == Vector{Float64}
    @test kinds.types.stats == @NamedTuple{total::Float64, n::Int64}
    @test agrees(kinds, ds_kinds, (0.3, x, k), (x, k))
    # A data-only output of the cut is computed with the rest of the data.
    both = ds_split(; want = (:lp, :total))
    @test :total in both.prepared
    (qx, y, m) = DS_DATA[1]
    @test all(natively(both, (ds_q(m), qx, y, m), (qx, y, m)) .≈ prepare(ds_model; want = (:lp, :total))(ds_q(m), qx, y, m))
end

# An array that only passes a prepared one on is computed from it, never
# prepared a second time (snag `cpp-data-split-k-b23471e7`): a called kernel
# whose declared type differs from the caller's reads the basis through an
# `identity`, and a check returns the array it is given.
@kernel ds_cos_basis(t::Vector{Float64}, m::Int64) = begin
    table = begin
        out = zeros(length(t), m)
        for j in 1:m, i in 1:length(t)
            out[i, j] = cos(t[i] * j)
        end
        out
    end
end
@kernel ds_noise(basis::Matrix{Float64}, b::Vector{Float64}) = begin
    noise = basis * b
end
@kernel ds_basis_model(b::Vector{Float64}, basis::AbstractMatrix{Float64}, t::Vector{Float64}, m::Int64) = begin
    @recipe basis = ds_cos_basis(t, m)
    eta = ds_noise(basis, b)
    lp = sum(eta)
end
# The varying part reads the basis itself as well.
@kernel ds_basis_both(b::Vector{Float64}, basis::AbstractMatrix{Float64}, t::Vector{Float64}, m::Int64) = begin
    @recipe basis = ds_cos_basis(t, m)
    eta = ds_noise(basis, b)
    lp = sum(eta) + sum(basis * b)
end
@kernel ds_checked_twice(q::Float64, x::Vector{Float64}, n::Int64) = begin
    doubled = x .* 2.0
    checked = ds_check_length(doubled, n)
    lp = sum(doubled .* q) + sum(checked .* q)
end

@testset "an array passing a prepared one on is not prepared again" begin
    types = (; b = Vector{Float64}, t = Vector{Float64}, m = Int64)
    t, m, b = collect(range(0.1, 1.0; length = 4)), 3, [0.5, -0.25, 1.0]
    split(spec; kwargs...) = cpp_data_split(spec; data = (:t, :m), have = (:b, :t, :m), want = :lp, types, kwargs...)
    agrees(s, spec) = natively(s, (b, t, m), (t, m)) ≈ prepare(spec; have = (:b, :t, :m), want = :lp)(b, t, m)
    kept = split(ds_basis_model; keep = :basis)
    @test kept.prepared == [:basis]
    @test kept.types == (; types..., basis = Matrix{Float64})
    @test inputs_of(kept.varying) == [:b, :t, :m, :basis]
    @test agrees(kept, ds_basis_model)
    # Unkept, the call's argument check reads the basis as well (`ds_noise`
    # declares a narrower type than the caller): the basis is prepared once.
    unkept = split(ds_basis_model)
    @test unkept.prepared == [:basis]
    @test agrees(unkept, ds_basis_model)
    for keep in ((), :basis)
        both = split(ds_basis_both; keep)
        @test both.prepared == [:basis]
        @test agrees(both, ds_basis_both)
        for half in (:data, :varying)
            @test cpp_source(getfield(both, half); types = both.types, name = :half, runtime = :portable) isa String
        end
    end
    x = [1.0, 3.0, 0.5]
    checked = cpp_data_split(ds_checked_twice; data = (:x, :n), want = :lp)
    @test checked.prepared == [:doubled]
    @test natively(checked, (0.3, x, 3), (x, 3)) ≈ prepare(ds_checked_twice; want = :lp)(0.3, x, 3)
end

# No C++ translation: the split itself still holds, for native kernels.
@noinline ds_opaque(x) = reverse(x) .^ 2
@kernel ds_native(q::Float64, x::Vector{Float64}) = begin
    squares = ds_opaque(x)
    lp = sum(squares .* q)
end
@testset "a data value without a C++ translation" begin
    split = cpp_data_split(ds_native; data = :x, want = :lp)
    @test split.prepared == [:squares] && split.types.squares == Vector{Float64}
    @test natively(split, (0.3, [1.0, 2.0]), ([1.0, 2.0],)) ≈ 1.5
    @test_throws CppEmissionError cpp_entry(split.data; types = split.types, name = :data)
    @test cpp_entry(split.varying; types = split.types, name = :lp) isa CppEntry
end

@testset "keep and the boundary's errors" begin
    @test ds_split(; keep = :shift).prepared == [:shift, ds_split().prepared...]
    # A kept value is an input of the varying kernel even when nothing reads it.
    kept = ds_split(; keep = (:total, :width))
    @test kept.prepared[1:2] == [:total, :width] && allunique(kept.prepared)
    (x, y, m) = DS_DATA[2]
    @test natively(kept, (ds_q(m), x, y, m), (x, y, m)) ≈ prepare(ds_model; want = :lp)(ds_q(m), x, y, m)
    message(; kwargs...) = try
        cpp_data_split(ds_model; want = :lp, types = DS_TYPES, kwargs...)
        "no error"
    catch err
        sprint(showerror, err)
    end
    @test occursin("`data` names no input", message(; data = ()))
    @test occursin("`data` names `total`, which is not an input of this cut", message(; data = :total))
    @test occursin("`data` names a port twice", message(; data = (:x, :x)))
    @test occursin("`keep` names `lp`, which the data inputs do not determine", message(; data = (:x, :y, :m), keep = :lp))
    @test occursin("`keep` names `x`, an input of this cut", message(; data = (:x, :y, :m), keep = :x))
    @test_throws KeyError cpp_data_split(ds_model; data = :nowhere, want = :lp, types = DS_TYPES)
end

@testset "a split's kernels are ordinary kernels" begin
    split = ds_split()
    (x, y, m) = DS_DATA[1]
    q = ds_q(m)
    expected = prepare(ds_model; want = :lp)(q, x, y, m)
    prepared = prepare(split.data)(x, y, m)
    # `extract` to another output, with the same inputs.
    f = extract(split.varying; want = :f)
    @test prepare(f)(q, x, y, m, prepared...) ≈ prepare(ds_model; want = :f)(q, x, y, m)
    # The data as one record.
    record = ReactiveKernels.record_input(split.varying, :data => (:x, :y, :m))
    @test prepare(record)(q, (; x, y, m), prepared...) ≈ expected
    entries = [cpp_entry(split.data; types = split.types, name = :ds_data),
               cpp_entry(split.varying; types = split.types, name = :ds_lp)]
    header = join(cpp_header.(entries), "\n")
    @test occursin("rk_f_PHI_compact;", header) && occursin("rk_f_PHI_index;", header)
    @test occursin("rk_f_omega2;", header) && occursin("double rk_total;", header)
    r = cpp_r_bindings(entries)
    @test occursin("SEXP rk_r_ds_data(SEXP inputs)", r) && occursin("SEXP rk_r_ds_lp(SEXP inputs)", r)
    wasm = cpp_wasm_bindings(entries)
    @test all(occursin(name, string(wasm)) for name in ("ds_data", "ds_lp"))
end

# The records of the two entries, in the order of their headers.
struct DsVector
    data::Ptr{Float64}
    length::Int64
end
struct DsMatrix
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end
struct DsMatrixOut
    data::Ptr{Float64}
    capacity::Int64
    rows::Int64
    cols::Int64
end
struct DsDataInputs
    x::DsVector
    y::DsVector
    m::Int64
end
struct DsDataOutputs
    omega2::DsMatrixOut
    PHI::DsMatrixOut
    total::Float64
end
struct DsInputs
    q::DsVector
    x::DsVector
    y::DsVector
    m::Int64
    omega2::DsMatrix
    PHI::DsMatrix
    total::Float64
end
DsVector(x::Vector{Float64}) = DsVector(pointer(x), length(x))
DsMatrix(x::Matrix{Float64}) = DsMatrix(pointer(x), size(x)...)
DsMatrixOut(x::Matrix{Float64}) = DsMatrixOut(pointer(x), length(x), 0, 0)

# The data entry's outputs: a first call asks for their extents.
function ds_prepare(f, x, y, m)
    GC.@preserve x y begin
        inputs = Ref(DsDataInputs(DsVector(x), DsVector(y), m))
        none = DsMatrixOut(C_NULL, 0, 0, 0)
        outputs = Ref(DsDataOutputs(none, none, NaN))
        @test ccall(f, Cint, (Ref{DsDataInputs}, Ref{DsDataOutputs}), inputs, outputs) == 0
        omega2, PHI = (Matrix{Float64}(undef, o.rows, o.cols) for o in (outputs[].omega2, outputs[].PHI))
        GC.@preserve omega2 PHI begin
            outputs[] = DsDataOutputs(DsMatrixOut(omega2), DsMatrixOut(PHI), NaN)
            @test ccall(f, Cint, (Ref{DsDataInputs}, Ref{DsDataOutputs}), inputs, outputs) == 0
        end
        omega2, PHI, outputs[].total
    end
end
function ds_density(f, q, x, y, m, (omega2, PHI, total); gradient = nothing)
    value = Ref(NaN)
    status = GC.@preserve q x y omega2 PHI gradient begin
        inputs = Ref(DsInputs(DsVector(q), DsVector(x), DsVector(y), m, DsMatrix(omega2), DsMatrix(PHI), total))
        gradient === nothing ? ccall(f, Cint, (Ref{DsInputs}, Ref{Float64}), inputs, value) :
            ccall(f, Cint, (Ref{DsInputs}, Ref{Float64}, Ptr{Float64}), inputs, value, gradient)
    end
    status, value[]
end
# Central differences of the native whole kernel, an independent reference.
function ds_differences(spec, q, data...)
    lp = prepare(spec; want = :lp)
    map(eachindex(q)) do i
        h = 1e-5
        up, down = copy(q), copy(q)
        up[i] += h
        down[i] -= h
        (lp(up, data...) - lp(down, data...)) / 2h
    end
end

# The covariance of the data is factored once. A triangular or symmetric matrix
# crosses as the dense matrix it represents and keeps its type on both sides,
# so `L \ q` stays a triangular solve.
@kernel ds_factor(q::Vector{Float64}, x::Vector{Float64}) = begin
    K = [exp(-0.5 * (a - b)^2) + (a == b ? 1.0 : 0.0) for a in x, b in x]
    L = ReactiveKernels.rk_cholesky_lower(K)
    S = Symmetric(K)
    lp = -0.5 * sum(abs2, L \ q) + sum(L * q) + sum(S * q) * q[1]
end
const DS_FACTOR_DATA = ([1.0, 2.0, 4.0], [0.5, 0.0, -1.0, 3.0, 3.5])
struct DsFactorOutputs
    L::DsMatrixOut
    S::DsMatrixOut
end
struct DsFactorInputs
    q::DsVector
    x::DsVector
    L::DsMatrix
    S::DsMatrix
end
function ds_factor_prepare(f, x)
    n = length(x)
    L, S = Matrix{Float64}(undef, n, n), Matrix{Float64}(undef, n, n)
    GC.@preserve x L S begin
        outputs = Ref(DsFactorOutputs(DsMatrixOut(L), DsMatrixOut(S)))
        @test ccall(f, Cint, (Ref{DsVector}, Ref{DsFactorOutputs}), Ref(DsVector(x)), outputs) == 0
    end
    L, S
end
function ds_factor_density(f, q, x, (L, S); gradient = nothing)
    value = Ref(NaN)
    status = GC.@preserve q x L S gradient begin
        inputs = Ref(DsFactorInputs(DsVector(q), DsVector(x), DsMatrix(L), DsMatrix(S)))
        gradient === nothing ? ccall(f, Cint, (Ref{DsFactorInputs}, Ref{Float64}), inputs, value) :
            ccall(f, Cint, (Ref{DsFactorInputs}, Ref{Float64}, Ptr{Float64}), inputs, value, gradient)
    end
    status, value[]
end

@testset "a factorization of the data is prepared" begin
    split = cpp_data_split(ds_factor; data = :x, want = :lp)
    @test split.prepared == [:L, :S]
    @test split.types == (; L = LowerTriangular{Float64,Matrix{Float64}}, S = Symmetric{Float64,Matrix{Float64}})
    @test recipe_outputs(split.varying) == [:lp]
    for x in DS_FACTOR_DATA
        @test natively(split, (x ./ 3, x), (x,)) ≈ prepare(ds_factor; want = :lp)(x ./ 3, x)
    end
end

@kernel ds_cut(u::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
    a = length(x) * u
    b = a + sum(y)
    return b
end
function ds_enclosing(child)
    @kernel outer(u::Float64, x::Vector{Float64}) = begin
        scaled = child(u, x)
        return scaled
    end
end

# The same two compiled programs handle repeated keys, new extents, a complete
# grid of pairs and a sparse subset. Size the output buffers from the native split.
@kernel ds_rows(x::Vector{Float64}, m::Int, g::Vector{Int},
                w::Vector{Float64}, W::Matrix{Float64}) = begin
    rows = plate(1:length(x)) do i
        values = plate(1:m) do j
            return cos(x[i] * j)
        end
        return values
    end
    D = isempty(rows) ? zeros(0, m) : stack(rows; dims = 1)
    shared = D * w
    weights = W[g, :]
    grouped = vec(sum(D .* weights; dims = 2))
    return (shared, grouped)
end
const DsIndex = Tuple{Ptr{Int64},Int64}
const DsIndexOut = Tuple{Ptr{Int64},Int64,Int64}
const DsRowsData = Tuple{DsVector,Int64,DsIndex}
const DsRowsPrepared = Tuple{DsIndexOut,DsMatrixOut,DsIndexOut,DsIndexOut,DsIndexOut}
const DsRowsVarying = Tuple{DsVector,Int64,DsIndex,DsVector,DsMatrix,DsIndex,DsMatrix,DsIndex,DsIndex,DsIndex}
const DsPredictions = NTuple{2,Tuple{Ptr{Float64},Int64,Int64}}
function ds_predictions(handle, split, x, m, g, ng)
    n = length(x)
    w, W = collect(1.0:m), reshape(collect(1.0:(ng * m)), ng, m)
    prepared = prepare(split.data)(x, m, g)
    actual = map(similar, prepared)
    index(a) = (pointer(a), length(a))
    output(a) = (pointer(a), length(a), 0)
    output(a::Matrix) = DsMatrixOut(a)
    results = (similar(x), similar(x))
    GC.@preserve x g w W actual results begin
        args = (DsVector(x), m, index(g))
        out = Ref(map(output, actual))
        f = Libdl.dlsym(handle, :row_data)
        @test ccall(f, Cint, (Ref{DsRowsData}, Ref{DsRowsPrepared}), args, out) == 0
        @test out[][2].rows == length(unique(x)) && out[][2].cols == m
        @test last(out[][1]) == n && last(out[][5]) == n
        @test all(actual .≈ prepared)
        rows, table, a, b, pairs = actual
        inputs = (args..., DsVector(w), DsMatrix(W), index(rows), DsMatrix(table), index(a), index(b), index(pairs))
        pred = Libdl.dlsym(handle, :row_varying)
        status = ccall(pred, Cint, (Ref{DsRowsVarying}, Ref{DsPredictions}), inputs, Ref(map(output, results)))
        if any(>(ng), g)
            @test status == 3
        else
            @test status == 0
            full = [cos(v * j) for v in x, j in 1:m]
            @test results[1] ≈ full * w && results[2] ≈ vec(sum(full .* W[g, :]; dims = 2))
        end
    end
end

# Row-wise steps after a table: `a` can have one row or a row per entry of `x`,
# and `k` one entry or one per row, as does the Boolean mask `shown`. The waves
# need no plate.
@kernel ds_steps(x::Vector{Float64}, m::Int, a::Matrix{Float64}, k::Vector{Float64}, w::Vector{Float64}) = begin
    rows = plate(1:length(x)) do i
        values = plate(1:m) do j
            return cos(x[i] * j)
        end
        return values
    end
    table = isempty(rows) ? zeros(0, m) : stack(rows; dims = 1)
    shown = k .!= 0
    basis = ifelse.(shown, k .* (table .- a), 0.0)
    harmonics = Float64.(1:m)
    angles = x .* transpose(harmonics)
    waves = hcat(cos.(angles), sin.(angles))
    stepped = basis * w
    both = vcat(w, w)
    turned = waves * both
    return (stepped, turned)
end
const DsStepsData = Tuple{DsVector,Int64,DsMatrix,DsVector}
const DsStepsPrepared = Tuple{DsMatrixOut,DsIndexOut,DsMatrixOut,DsIndexOut}
const DsStepsVarying = Tuple{DsVector,Int64,DsMatrix,DsVector,DsVector,DsMatrix,DsIndex,DsMatrix,DsIndex}
function ds_stepped(handle, split, x, a, k, counts)
    m = size(a, 2)
    n = max(length(x), length(k) == 1 ? size(a, 1) : length(k))
    w = collect(1.0:m)
    prepared = prepare(split.data)(x, m, a, k)
    @test size(prepared[1], 1) == counts[1] && size(prepared[3], 1) == counts[2]
    actual = map(similar, prepared)
    index(v) = (pointer(v), length(v))
    output(v::Vector) = (pointer(v), length(v), 0)
    output(v::Matrix) = DsMatrixOut(v)
    results = (zeros(n), zeros(length(x)))
    GC.@preserve x a k w actual results begin
        args = (DsVector(x), m, DsMatrix(a), DsVector(k))
        out = Ref(map(output, actual))
        @test ccall(Libdl.dlsym(handle, :step_data), Cint, (Ref{DsStepsData}, Ref{DsStepsPrepared}), args, out) == 0
        @test last(out[][4]) == n && last(out[][2]) == length(x)
        @test out[][1].rows == counts[1] && out[][3].rows == counts[2]
        @test all(actual .≈ prepared)
        inputs = (args..., DsVector(w), DsMatrix(actual[1]), index(actual[2]), DsMatrix(actual[3]), index(actual[4]))
        predict = Libdl.dlsym(handle, :step_varying)
        @test ccall(predict, Cint, (Ref{DsStepsVarying}, Ref{DsPredictions}), inputs, Ref(map(output, results))) == 0
    end
    @test all(results .≈ prepare(ds_steps)(x, m, a, k, w))
end

# The same loss with three ways to prepare its table. Repeated observations
# have different y, so the reverse pass must add their contributions.
for (name, steps) in (
    (:ds_plain, quote
        table = [cos(v * j) for v in x, j in 1:m]
    end),
    (:ds_shifted, quote
        full = [cos(v * j) for v in x, j in 1:m]
        table = full .- a
    end),
    (:ds_masked, quote
        full = [cos(v * j) for v in x, j in 1:m]
        shown = k .!= 0
        table = ifelse.(shown, k .* (full .- a), 0.0)
    end))
    @eval @kernel $name(q::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64},
                        m::Int64, a::Matrix{Float64}, k::Vector{Float64}) = begin
        $(steps.args...)
        w = exp(q[1]) .* q
        f = table * w
        lp = sum(y .* f) - 0.5 * sum(abs2, f)
    end
end

function ds_joined_gradient(f, spec, split, x, y, a, k, rows)
    m = size(a, 2)
    q = collect(range(0.4, -0.3; length = m))
    data = (x, y, m, a, k)
    prepared = prepare(split.data)(data...)
    table = only(p for p in prepared if p isa Matrix)
    @test size(table) == (rows, m)
    value, gradient = Ref(NaN), fill(NaN, m)
    # The compact table and the row index can occur in either order.
    record(v::Vector{Int64}) = (pointer(v), length(v))
    record(v::Matrix{Float64}) = DsMatrix(v)
    before = map(copy, (q, x, y, a, k, prepared...))
    status = GC.@preserve q data prepared begin
        inputs = Ref((DsVector(q), DsVector(x), DsVector(y), m, DsMatrix(a), DsVector(k),
                      map(record, prepared)...))
        ccall(f, Cint, (Ptr{Cvoid}, Ref{Float64}, Ptr{Float64}), inputs, value, gradient)
    end
    @test status == 0
    @test isequal((q, x, y, a, k, prepared...), before)
    @test value[] ≈ prepare(spec; want = :lp)(q, data...) rtol = 1e-13
    @test gradient ≈ ds_differences(spec, q, data...) rtol = 1e-7
end

# A called kernel's check of a table with repeated rows.
ds_width(X, n) = size(X, 2) == n ? nothing : throw(DimensionMismatch("X must have n columns"))
@kernel ds_checked_product(X::Matrix{Float64}, w::Vector{Float64}, n::Int) = begin
    out = X * w
    return out
end
ReactiveKernels.input_check!(ds_checked_product, :X, ds_width, :X, :n)
@kernel ds_checked(x::Vector{Float64}, m::Int, n::Int, w::Vector{Float64}) = begin
    table = [cos(v * j) for v in x, j in 1:m]
    result = ds_checked_product(table, w, n)
end
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(ds_width), args)
    C = ReactiveKernelsCpp
    X, n = args
    same = C.call(ctx, ==, Any[C.call(ctx, size, Any[X, C.literal(ctx, 2)]), n])
    C.call(ctx, ReactiveKernels._runtime_check,
           Any[same, C.call(ctx, DimensionMismatch, Any[C.literal(ctx, "X must have n columns")])])
end

@testset "the compiled entries" begin
    # Select the child's inputs before composing it. The original interface
    # (including the unused typed training column) remains available.
    cut = extract(ds_cut; want = :a)
    have = required_input_names(cut)
    @test have == (:u, :x)
    @test inputs_of(cpp_data_split(cut; data = (:x, :y)).varying) == [:u, :x, :y]
    @test [i.port for i in cpp_entry(cut; have).inputs] == [:u, :x]
    outer = ds_enclosing(prepare(cut; have))
    entry = cpp_entry(outer; name = :ds_scaled)
    @test [i.port for i in entry.inputs] == [:u, :x]
    @test !occursin("rk_y", cpp_header(entry))
    # Exercise callers with a fixed, pre-compaction C record layout too.
    split = ds_split(; compact_rows = false)
    @test split.prepared == [Symbol("f.omega2"), Symbol("f.PHI"), :total]
    factor = cpp_data_split(ds_factor; data = :x, want = :lp)
    include_eigen = ["-isystem", joinpath(Eigen_jll.artifact_dir, "include", "eigen3")]
    source(; kwargs...) = join(cpp_source(getfield(s, half); types = s.types, name, runtime = :portable,
                                          (half === :varying ? kwargs : (;))...)
        for (s, half, name) in ((split, :data, :ds_data), (split, :varying, :ds_lp),
                                (factor, :data, :ds_factor_data), (factor, :varying, :ds_factor_lp)))
    rows = cpp_data_split(ds_rows; data = (:x, :m, :g), want = (:shared, :grouped))
    @test rows.prepared == [:D_index, :D_compact, :grouped_rows, :grouped_groups, :grouped_index]
    entries = [cpp_entry(rows.data; types = rows.types, name = :row_data),
               cpp_entry(rows.varying; types = rows.types, name = :row_varying)]
    @test occursin("D_compact", string(cpp_wasm_bindings(entries)))
    steps = cpp_data_split(ds_steps; data = (:x, :m, :a, :k))
    @test steps.prepared == [:basis_compact, :waves_index, :waves_compact, :basis_index]
    checked = cpp_data_split(ds_checked; data = (:x, :m, :n), want = :result)
    @test checked.prepared == [:table]
    checks = [cpp_entry(checked.data; types = checked.types, name = :checked_data),
              cpp_entry(checked.varying; types = checked.types, name = :checked_varying)]
    stepped = [cpp_entry(steps.data; types = steps.types, name = :step_data),
               cpp_entry(steps.varying; types = steps.types, name = :step_varying)]
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the entries"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "split.cpp"), joinpath(dir, "split." * Libdl.dlext)
            write(file, source(), entry.source, (e.source for e in [entries; stepped; checks])...)
            run(`$compiler -std=c++17 -O1 -fPIC -fno-exceptions -shared $include_eigen $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ds_predictions(handle, rows, [1., 2., 1., 2., 1.], 3, [1, 1, 2, 2, 1], 2)
                ds_predictions(handle, rows, [0., -0., 0., 2.], 4, [1, 1, 1, 3], 8)
                ds_predictions(handle, rows, [1., 2., 3.], 1, [1, 1, 1], 1)
                ds_predictions(handle, rows, Float64[], 2, Int[], 2)
                ds_predictions(handle, rows, [1., 1.], 2, [1, 3], 2)
                x = [1., 2., 1., 2.]
                ds_stepped(handle, steps, x, [0.5 0.25], ones(4), (2, 2))
                ds_stepped(handle, steps, x, [0.5 0.25], [1., 1., 0., 1.], (3, 2))
                ds_stepped(handle, steps, x, [0.5 0.25], [0., 0., -0., 0.], (3, 2))
                ds_stepped(handle, steps, x, [0.5 0.25; 0. 1.; 0.5 0.25; 1. 1.], [2.], (3, 2))
                ds_stepped(handle, steps, [2.], [0.5 0.25], [1., 0., 1.], (3, 1))
                ds_stepped(handle, steps, [2.], [0.5 0.25], [1.], (1, 1))
                ds_stepped(handle, steps, Float64[], [0.5 0.25], Float64[], (0, 0))
                # One of the two halves refuses a wrong size.
                for (n, refused) in ((2, 0), (3, 1))
                    table, w, result = zeros(4, 2), [0.3, -0.8], zeros(4)
                    GC.@preserve x table w result begin
                        data = ccall(Libdl.dlsym(handle, :checked_data), Cint,
                            (Ref{Tuple{DsVector,Int64,Int64}}, Ref{Tuple{DsMatrixOut}}),
                            (DsVector(x), 2, n), Ref((DsMatrixOut(table),)))
                        varying = data != 0 ? data : ccall(Libdl.dlsym(handle, :checked_varying), Cint,
                            (Ref{Tuple{DsVector,Int64,Int64,DsVector,DsMatrix}}, Ref{Tuple{Tuple{Ptr{Float64},Int64,Int64}}}),
                            (DsVector(x), 2, n, DsVector(w), DsMatrix(table)), Ref(((pointer(result), 4, 0),)))
                        @test varying == refused
                    end
                    refused == 0 && @test result ≈ [cos(v * j) for v in x, j in 1:2] * w
                end
                scaled = Libdl.dlsym(handle, :ds_scaled)
                for x in (Float64[], [1.0, 2.0, 3.0])
                    result = Ref{Float64}()
                    @test ccall(scaled, Cint, (Float64, Ptr{Float64}, Int64, Ref{Float64}),
                                2.0, x, length(x), result) == 0
                    @test result[] == prepare(outer)(2.0, x) == 2.0 * length(x)
                end
                # One pair of entries serves data sets of different sizes.
                for (x, y, m) in DS_DATA
                    prepared = ds_prepare(Libdl.dlsym(handle, :ds_data), x, y, m)
                    @test all(prepared .≈ prepare(split.data)(x, y, m))
                    q = ds_q(m)
                    status, value = ds_density(Libdl.dlsym(handle, :ds_lp), q, x, y, m, prepared)
                    @test status == 0
                    @test value ≈ prepare(ds_model; want = :lp)(q, x, y, m) rtol = 1e-13
                end
                for x in DS_FACTOR_DATA
                    L, S = ds_factor_prepare(Libdl.dlsym(handle, :ds_factor_data), x)
                    @test istril(L) && L * L' ≈ S && issymmetric(S)
                    status, value = ds_factor_density(Libdl.dlsym(handle, :ds_factor_lp), x ./ 3, x, (L, S))
                    @test status == 0
                    @test value ≈ prepare(ds_factor; want = :lp)(x ./ 3, x) rtol = 1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            models = (plain = ds_plain, shifted = ds_shifted, masked = ds_masked)
            joined = map(s -> cpp_data_split(s; data = (:x, :y, :m, :a, :k), want = :lp), models)
            gradients = join(cpp_source(s.varying; types = s.types, name, runtime = :portable, gradient = :q)
                             for (name, s) in pairs(joined))
            code = source(; gradient = :q) * gradients
            handle = Libdl.dlopen(cpp_library(code; dir, flags = include_eigen))
            try
                for (x, y, m) in DS_DATA
                    prepared = ds_prepare(Libdl.dlsym(handle, :ds_data), x, y, m)
                    q = ds_q(m)
                    gradient = fill(NaN, length(q))
                    status, value = ds_density(Libdl.dlsym(handle, :ds_lp_gradient), q, x, y, m, prepared; gradient)
                    @test status == 0
                    @test value ≈ prepare(ds_model; want = :lp)(q, x, y, m) rtol = 1e-13
                    @test gradient ≈ ds_differences(ds_model, q, x, y, m) rtol = 1e-7
                end
                for x in DS_FACTOR_DATA
                    prepared = ds_factor_prepare(Libdl.dlsym(handle, :ds_factor_data), x)
                    gradient = fill(NaN, length(x))
                    status, _ = ds_factor_density(Libdl.dlsym(handle, :ds_factor_lp_gradient), x ./ 3, x, prepared;
                        gradient)
                    @test status == 0
                    @test gradient ≈ ds_differences(ds_factor, x ./ 3, x) rtol = 1e-7
                end
                @testset "joined rows: $name" for name in keys(joined)
                    s = joined[name]
                    @test Set(s.prepared) == Set((:table_compact, :table_index))
                    f = Libdl.dlsym(handle, Symbol(name, :_gradient))
                    ds_joined_gradient(f, models[name], s, [1., 2., 1., 2.], [0.3, -1., 0.5, 2.],
                                       [0.5 0.25], [1., 0.5, 1., 0.5], 2)
                    # Here only the masked table distinguishes equal x with different k.
                    ds_joined_gradient(f, models[name], s, [1., 2., 1., 2., 1., 2.], [0.3, -1., 0.5, 2., 0.1, -0.4],
                                       [0.5 0.25 -1.], [1., 2., 0., 2., 1., 0.], name == :masked ? 4 : 2)
                    ds_joined_gradient(f, models[name], s, [1., 2., 3.], [0.3, -1., 0.5],
                                       [0.5 0.25], [1., 2., 3.], 3)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The split takes an input declared for any storage as `cpp_source` does.
@kernel ds_open_storage(q::AbstractVector{Float64}, x::AbstractVector{Float64}) = begin
    centred = x .- sum(x) / length(x)
    value = sum(centred .* q[1]) + sum(abs2, centred) * q[2]
    return value
end
@kernel ds_open_number(q::Vector{Float64}, x::AbstractVector) = begin value = q[1] * sum(x) end

@testset "a data split takes an input declared for any storage as a dense array" begin
    dense = (; q = Vector{Float64}, x = Vector{Float64})
    split, named = cpp_data_split(ds_open_storage; data = :x), cpp_data_split(ds_open_storage; data = :x, types = dense)
    @test split.prepared == named.prepared && !isempty(split.prepared)
    @test Dict(pairs(split.types)) == Dict(pairs(named.types)) && split.types.x === Vector{Float64}
    for half in (:data, :varying)
        @test cpp_source(getproperty(split, half); split.types, runtime = :portable) ==
            cpp_source(getproperty(named, half); named.types, runtime = :portable)
    end
    x, q = [1.0, 2.0, 4.0], [0.5, 3.0]
    prepared = prepare(split.data)(x)
    @test prepare(split.varying)(q, x, (length(split.prepared) == 1 ? (prepared,) : prepared)...) ≈ prepare(ds_open_storage)(q, x)
    @test_throws "the data input `x` requires a concrete type" cpp_data_split(ds_open_number; data = :x)
    # The native split asks, because its kernels also take a view or a range.
    @test_throws "the data input `x` requires a concrete type" ReactiveKernels.data_split(ds_open_storage; data = :x)
end

end
