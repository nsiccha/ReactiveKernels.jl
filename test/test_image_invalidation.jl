using ReactiveKernels, Test

# ReactiveKernels caches compiled code for authoring, binding and gradient
# preparation in its package image (`src/precompile.jl`). A method another
# package defines for its own type drops every cached function that called the
# same Base function on a value inference could not type, and the first model of
# each process compiled them again: about a minute with MutatingFunctions and
# Enzyme loaded. `test_preparation_invalidation.jl` loads Enzyme first, so it
# cannot see what loading a package drops. A fresh process here loads the image
# alone, defines each shape for a fresh type and counts what is dropped.
const _PROBE_START = raw"""
# Loading brings extensions of the package's own dependencies, as SpecialFunctions.
const LOADING = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
using ReactiveKernels
ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
""" * "include($(repr(joinpath(@__DIR__, "invalidation_owner.jl"))))\n" * raw"""
for name in ARGS
    Core.eval(Main, :(using $(Symbol(name))))
end
const RK = ReactiveKernels
@assert rk_owned(first(methods(RK.Procedures.Repeat))) && !rk_owned(first(methods(sin)))
# A dropped caller is followed by its depth in the log; the callee whose method
# table changed is not, and it is the package's to extend.
dropped(log) = unique(log[i] for i in 1:length(log)-1 if log[i+1] isa Integer && rk_owned(log[i]))
function count_drops(shapes)
    for (name, definition) in shapes
        log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
        try
            Core.eval(Main, definition)
        finally
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
        end
        println("SHAPE\t", name, "\t", length(dropped(log)))
    end
end
# Loading logs each inserted Method too. Only MethodInstances are compiled code.
instances = unique(x for x in LOADING if x isa Core.MethodInstance)
println("SHAPE\tloading\t", count(rk_owned, instances))
println("SHAPE\tcontrol, loading\t", length(instances))
struct GuardValue end
guard_predicate(x::Int) = x > 0
RK._any_of(guard_predicate, Any[1, 2])
# Positive control: an RK method instance whose call the new method matches.
count_drops(["control" => :(guard_predicate(::GuardValue) = false)])
"""

# What the image holds.
const _IMAGE_PROBE = raw"""
struct GuardMatrix <: AbstractMatrix{Float64} end
struct GuardVector <: AbstractVector{Float64} end
struct GuardTag end
guard_reducer() = 1
const RGF = RK.RuntimeGeneratedFunctions
shapes = Any[
    "SparseArrays _any" => :(Base._any(f, ::GuardMatrix, ::Colon) = false),
    "SparseArrays _all" => :(Base._all(f, ::GuardMatrix, ::Colon) = true),
    "SparseArrays resize!" => :(Base.resize!(x::GuardVector, l) = x),
    "SparseArrays eltype" => :(Base.eltype(::GuardVector) = Float64),
    "LLVM convert(Ptr)" => :(Base.convert(::Type{Ptr{T}}, ::GuardValue) where {T} = Ptr{T}(0)),
    "LLVM convert(String)" => :(Base.convert(::Type{String}, ::GuardValue) = ""),
    "StaticArrays convert(Array)" =>
        :(Base.convert(::Type{Array{T,N}}, ::GuardValue) where {T,N} =
            Array{T,N}(undef, ntuple(_ -> 0, N))),
    "CategoricalArrays convert" =>
        :(Base.convert(::Type{S}, ::GuardValue) where
            {S<:Union{AbstractChar,AbstractString,Number}} = error("no value")),
    "CategoricalArrays similar" =>
        :(Base.similar(A::Vector, ::Type{GuardValue}, d::NTuple{N,Int} = size(A)) where {N} =
            error("no value")),
    "DataStructures zip" => :(Base.zip(a::GuardValue, b::GuardValue...) = a),
    "SparseArrays vcat" =>
        :(Base.vcat(a::Union{GuardMatrix,GuardVector}, b::Union{GuardMatrix,GuardVector}...) = a),
    "OrderedCollections merge" => :(Base.merge(a::GuardValue, b...) = a),
    "Statistics reducer" => :(ReactiveKernels._plate_counted_fold(::typeof(guard_reducer)) = true),
    # RK's own extension points: its SparseArrays extension and
    # ReactiveKernelsPPL add methods to them, which dropped 600 functions.
    "sparse rows" => :(RK._cell_sparse_rows(::GuardMatrix) = nothing),
    "sparse type" => :(RK._cell_sparse_type(::Type{GuardMatrix}) = true),
    "row method" => :(RK._cell_row_method(::typeof(guard_reducer)) = nothing),
    "metadata function" => :(RK._metadata_function(::typeof(guard_reducer)) = guard_reducer),
    "gather call" => :(RK._cell_gather_call(::typeof(guard_reducer)) = true),
    "log gamma" => :(RK._rw_loggamma(::typeof(guard_reducer)) = nothing),
    "nested plate result" => :(RK._nested_plate_result_type(::Base.RefValue{GuardMatrix}) = Any),
    "nonallocating" => :(ReactiveKernels.prepare_nonallocating(::GuardMatrix, exemplars...; kwargs...) = nothing),
    "checked alias" => :(RK._footprint_checked_alias(::typeof(guard_reducer)) = 1),
    "lazy view" => :(RK._cell_lazy_view(::typeof(guard_reducer)) = true),
    "graph constructor" => :(RK._kernel_resolve_graph_constructor(
        ::typeof(guard_reducer), arguments, mod::Module) = nothing),
    # Each package that caches generated functions adds a method like this one.
    "RuntimeGeneratedFunctions tag" =>
        :(RGF.generated_callfunc(f::RGF.RuntimeGeneratedFunction{A,GuardTag,B,C}, args...) where
            {A,B,C} = nothing),
]
count_drops(shapes)
"""

# A kernel whose text a printer writes, and types of another package.
const _TEXT_PROBE = raw"""
struct LaterValue end
struct LaterDict <: AbstractDict{Any,Any} end
struct LaterVector <: AbstractVector{Any} end
struct LaterMatrix <: AbstractMatrix{Float64} end
later_function(x) = x
struct LaterSet{T} <: AbstractSet{T} end
struct LaterStyle <: Base.Broadcast.AbstractArrayStyle{1} end
@kernel guard_text(x::Vector{Float64}, group::Vector{Int64}, scale::Float64) = begin
    centred = plate(x, Ref(scale)) do value, s
        value > 0 ? log1p(value) * s : value^2
    end
    sums = begin
        totals = zeros(4)
        for i in eachindex(group)
            totals[group[i]] += centred[i]
        end
        totals
    end
    total = sum(sums .^ 2) + maximum(centred)
end
"""

# The JAX package compiles its printer on first use, so these
# three texts compile what is tested. A package that defines one of these methods
# must drop none of it.
const _JAX_PROBE = raw"""
import ReactiveKernelsJAX
push!(OWNERS, ReactiveKernelsJAX)
@assert rk_owned(first(methods(ReactiveKernelsJAX._jax_error)))
RK.jax_source(guard_text; want = :total)
# Rows of different lengths and records, with `prepare_data` for the data.
@kernel guard_rows(rows::Vector{Vector{Float64}}, weight::Vector{Float64}, group::Vector{Int64}) = begin
    pairs = plate(rows, group, Ref(weight)) do row, g, w
        (level = sum(row) * w[g], spread = sum(abs2, row))
    end
    path = [p.level - p.spread for p in pairs]
    total = sum(path) + sum([weight[k]^2 for k in 1:length(weight)])
end
RK.jax_source(guard_rows; want = :total, data = (; rows = [[1.0, 2.0], [3.0]], group = [1, 2]))
# A method made of kernels, with a branch in its loop.
using ReactiveKernels.Procedures
@kernel guard_step(x::Vector{Float64}, h::Float64) = begin
    next = x .* (1 - h)
end
guard_method = Procedure(:steps; inputs = [:x => Vector{Float64}, :h => Float64, :go => Bool, :n => Int], outputs = :x,
    body = [Repeat(:n, [If(:go, [Call(:x, KernelCallee(guard_step), (:x, :h))])])])
RK.jax_source(guard_method; static = :n)
count_drops([
    "JAX, DataStructures zip" => :(Base.zip(a::LaterValue, b::LaterValue...) = a),
    "JAX, JSON foreach" => :(Base.foreach(f, ::LaterValue) = nothing),
    "JAX, JSON merge" => :(Base.merge(a::NamedTuple, ::LaterValue) = a),
    "JAX, JSON append!" => :(Base.append!(a::LaterVector, b) = a),
    "JAX, JSON lastindex" => :(Base.lastindex(::LaterVector) = 0),
    "JAX, DataStructures keys" => :(Base.iterate(::Base.KeySet{<:Any,<:LaterDict}, i...) = nothing),
    "JAX, DataStructures resize!" => :(Base.resize!(a::LaterVector, n::Integer) = a),
    "JAX, DataStructures IteratorSize" => :(Base.IteratorSize(::Type{<:LaterSet}) = Base.HasLength()),
    "JAX, DataStructures iterate" => :(Base.iterate(::LaterSet, i...) = nothing),
    "JAX, DataStructures copy" => :(Base.copy(a::LaterSet) = a),
    "JAX, DataStructures ==" => :(Base.:(==)(::LaterSet, ::LaterSet) = true),
    "JAX, DataStructures keytype" => :(Base.keytype(::Type{LaterDict}) = Any),
    "JAX, DataStructures valtype" => :(Base.valtype(::Type{LaterDict}) = Any),
    "JAX, SparseArrays _any" => :(Base._any(f, ::LaterMatrix, ::Colon) = false),
    "JAX, SparseArrays _all" => :(Base._all(f, ::LaterMatrix, ::Colon) = true),
    "JAX, SparseArrays IteratorSize" => :(Base.IteratorSize(::Type{LaterMatrix}) = Base.HasShape{2}()),
    # BayesianRegressionModels names its components so.
    "JAX, nameof" => :(Base.nameof(::typeof(later_function)) = :later),
    "JAX, parentmodule" => :(Base.parentmodule(::typeof(later_function)) = Main),
    "JAX, special function" => :(ReactiveKernelsJAX.elementwise(::typeof(later_function)) = "later"),
    # `ReactiveKernelsJAXStatisticsExt`, which any package that loads Statistics brings.
    "JAX, Statistics quantile" =>
        :(ReactiveKernelsJAX.call(ctx::ReactiveKernelsJAX.Context, ::typeof(later_function), args::Vector{ReactiveKernelsJAX.Operand}, kw) = nothing),
    "JAX, StaticArrays length, by type" => :(Base.length(::Type{LaterVector}) = 0),
    "JAX, StaticArrays convert" => :(Base.convert(::Type{Array{T}}, ::LaterVector) where {T} = T[]),
    "JAX, StaticArrays convert(Array)" =>
        :(Base.convert(::Type{Array{T,N}}, ::LaterVector) where {T,N} = Array{T,N}(undef, ntuple(_ -> 0, N))),
    "JAX, StaticArrays vcat" => :(Base.vcat(a::LaterVector, b::Number...) = a),
    "JAX, StaticArrays vcat, second" => :(Base.vcat(a::Number, b::LaterVector) = b),
    "JAX, StaticArrays all" => :(Base.all(::LaterVector; dims = :) = true),
    "JAX, StaticArrays all of" => :(Base.all(f::Function, ::LaterVector; dims = :) = true),
    "JAX, StaticArrays any of" => :(Base.any(f::Function, ::LaterVector; dims = :) = false),
    "JAX, StaticArrays sum" => :(Base.sum(f::Union{Function,Type}, ::LaterVector; dims = :) = 0),
    "JAX, StaticArrays sum of" => :(Base.sum(f, ::LaterVector; dims = :) = 0),
    "JAX, StaticArrays sum, one argument" => :(Base.sum(::LaterVector; dims = :) = 0),
    "JAX, StaticArrays any" => :(Base.any(::LaterVector; dims = :) = false),
    "JAX, StaticArrays count" => :(Base.count(f, ::LaterVector; dims = :) = 0),
    "JAX, StaticArrays mapreduce" => :(Base.mapreduce(f, op, ::LaterVector, b::LaterVector...; dims = :) = 0),
    "JAX, StaticArrays reduce" => :(Base.reduce(op, ::LaterVector; dims = :) = 0),
    "JAX, StaticArrays in" => :(Base.in(x, ::LaterVector) = false),
    "JAX, StaticArrays broadcast" => :(Base.copy(::Base.Broadcast.Broadcasted{LaterStyle}) = Any[]),
    "JAX, CategoricalArrays ==" => :(Base.:(==)(::LaterValue, ::Union{AbstractString,AbstractChar,Number}) = false),
    "JAX, CategoricalArrays ==, second" =>
        :(Base.:(==)(::Union{AbstractString,AbstractChar,Number}, ::LaterValue) = false),
    "JAX, CategoricalArrays isequal" =>
        :(Base.isequal(::LaterValue, ::Union{AbstractString,AbstractChar,Number}) = false),
    "JAX, CategoricalArrays isequal, second" =>
        :(Base.isequal(::Union{AbstractString,AbstractChar,Number}, ::LaterValue) = false),
    # NLopt compares its status codes with Symbols (`test_symbol_invalidation.jl`).
    # `isequal` calls `==`, so a new `==` drops the callers of both: it comes last.
    "JAX, NLopt isequal" => :(Base.isequal(::LaterValue, ::Symbol) = false),
    "JAX, NLopt isequal, second" => :(Base.isequal(::Symbol, ::LaterValue) = false),
    "JAX, NLopt ==" => :(Base.:(==)(::LaterValue, ::Symbol) = false),
    "JAX, NLopt ==, second" => :(Base.:(==)(::Symbol, ::LaterValue) = false),
    "JAX, CategoricalArrays convert" =>
        :(Base.convert(::Type{S}, ::LaterValue) where
            {S<:Union{AbstractChar,AbstractString,Number}} = error("no value")),
    "JAX, CategoricalArrays similar" =>
        :(Base.similar(A::Vector, ::Type{LaterValue}, d::NTuple{N,Int} = size(A)) where {N} =
            error("no value")),
    # Base's `collect` starts from the range `1:1` where it has no array.
    "JAX, CategoricalArrays similar of a range" =>
        :(Base.similar(A::AbstractRange, ::Type{LaterValue}, d::NTuple{N,Int} = size(A)) where {N} =
            error("no value")),
    "JAX, CategoricalArrays similar, by type" =>
        :(Base.similar(::Type{T}, dims::Dims) where {T<:Array{LaterValue}} = error("no value")),
    # The last one: it takes over Base's own calls.
    "JAX, SparseArrays vcat" =>
        :(Base.vcat(a::Union{Number,AbstractVecOrMat{<:Number}}, b::Union{Number,AbstractVecOrMat{<:Number}}...) =
            invoke(vcat, Tuple{Vararg{Any}}, a, b...)),
])
"""

# The code that prints C++ is compiled by the first text of a process, here. A
# package that prints one in its own image would lose it when JSON or
# DataStructures loads later.
const _CPP_PROBE = raw"""
import ReactiveKernelsCpp
push!(OWNERS, ReactiveKernelsCpp)
RK.cpp_source(guard_text; want = :total)
RK.cpp_source(guard_text; want = :total, runtime = :portable)
count_drops([
    "C++, DataStructures zip" => :(Base.zip(a::LaterValue, b::LaterValue...) = a),
    "C++, JSON foreach" => :(Base.foreach(f, ::LaterValue) = nothing),
    "C++, JSON merge" => :(Base.merge(a::NamedTuple, ::LaterValue) = a),
    "C++, JSON append!" => :(Base.append!(a::LaterVector, b) = a),
    "C++, JSON lastindex" => :(Base.lastindex(::LaterVector) = 0),
    "C++, DataStructures keys" => :(Base.iterate(::Base.KeySet{<:Any,<:LaterDict}, i...) = nothing),
    "C++, DataStructures resize!" => :(Base.resize!(a::LaterVector, n::Integer) = a),
    "C++, DataStructures IteratorSize" => :(Base.IteratorSize(::Type{<:LaterSet}) = Base.HasLength()),
])
"""

# This reads the Julia 1.10 log of dropped method instances, as
# `test_symbol_invalidation.jl` does.
# One set around both: a set of its own that fails ends the file, and the other never runs.
if VERSION < v"1.11-"
@testset "other packages' methods drop no code from the image" begin
@testset "$label" for (label, probe, shapes) in (
        ("the image and JAX texts", _IMAGE_PROBE * _TEXT_PROBE * _JAX_PROBE, 78),
        ("C++ texts", _TEXT_PROBE * _CPP_PROBE, 11))
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
               -e $(_PROBE_START * probe)`
    counts = Dict{String,Int}()
    for line in eachline(pipeline(command; stderr = stderr))
        startswith(line, "SHAPE\t") || continue
        _, name, n = split(line, '\t')
        counts[name] = parse(Int, n)
    end
    @test length(counts) == shapes
    # The count sees RK's own dropped functions at all.
    @test get(counts, "control", 0) > 0
    # The log was on while the package and its dependencies loaded.
    @test get(counts, "control, loading", 0) > 0
    for (name, n) in counts
        startswith(name, "control") && continue
        @test (name, n) == (name, 0)
    end
end
end
end
