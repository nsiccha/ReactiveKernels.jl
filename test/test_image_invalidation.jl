using ReactiveKernels, Test

# ReactiveKernels caches compiled code for authoring, binding and gradient
# preparation in its package image (`src/precompile.jl`). A method another
# package defines for its own type drops every cached function that called the
# same Base function on a value inference could not type, and the first model of
# each process compiled them again: about a minute with MutatingFunctions and
# Enzyme loaded. `test_preparation_invalidation.jl` loads Enzyme first, so it
# cannot see what loading a package drops. A fresh process here loads the image
# alone, defines each shape for a fresh type and counts what is dropped.
const _IMAGE_PROBE = raw"""
using ReactiveKernels
for name in ARGS
    Core.eval(Main, :(using $(Symbol(name))))
end
const RK = ReactiveKernels
# In the package or in a module inside it, as `Procedures`, or in a back end loaded below.
const OWNERS = Module[RK]
rk_owned(mi) = mi isa Core.MethodInstance && mi.def isa Method &&
    any(in((mi.def.module, parentmodule(mi.def.module))), OWNERS)
# A dropped caller is followed by its depth in the log; the callee whose method
# table changed is not, and it is the package's to extend.
dropped(log) = unique(log[i] for i in 1:length(log)-1 if log[i+1] isa Integer && rk_owned(log[i]))
struct GuardMatrix <: AbstractMatrix{Float64} end
struct GuardVector <: AbstractVector{Float64} end
struct GuardValue end
struct GuardTag end
guard_reducer() = 1
guard_predicate(x::Int) = x > 0
RK._any_of(guard_predicate, Any[1, 2])
const RGF = RK.RuntimeGeneratedFunctions
shapes = Any[
    # Positive control: an RK method instance whose call the new method matches.
    "control" => :(guard_predicate(::GuardValue) = false),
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
    "checked alias" => :(RK._footprint_checked_alias(::typeof(guard_reducer)) = 1),
    "lazy view" => :(RK._cell_lazy_view(::typeof(guard_reducer)) = true),
    "graph constructor" => :(RK._kernel_resolve_graph_constructor(
        ::typeof(guard_reducer), arguments, mod::Module) = nothing),
    # Each package that caches generated functions adds a method like this one.
    "RuntimeGeneratedFunctions tag" =>
        :(RGF.generated_callfunc(f::RGF.RuntimeGeneratedFunction{A,GuardTag,B,C}, args...) where
            {A,B,C} = nothing),
]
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
count_drops(shapes)
import ReactiveKernelsCpp
push!(OWNERS, ReactiveKernelsCpp)
# The code that prints JAX and C++ is compiled by the first text of a process,
# here. A package that prints one in its own image would lose it when JSON or
# DataStructures loads later.
struct LaterValue end
struct LaterDict <: AbstractDict{Any,Any} end
struct LaterVector <: AbstractVector{Any} end
struct LaterSet{T} <: AbstractSet{T} end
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
RK.jax_source(guard_text; want = :total)
RK.cpp_source(guard_text; want = :total)
RK.cpp_source(guard_text; want = :total, runtime = :portable)
# A method made of kernels, with a branch in its loop.
using ReactiveKernels.Procedures
@kernel guard_step(x::Vector{Float64}, h::Float64) = begin
    next = x .* (1 - h)
end
guard_method = Procedure(:steps; inputs = [:x => Vector{Float64}, :h => Float64, :go => Bool, :n => Int], outputs = :x,
    body = [Repeat(:n, [If(:go, [Call(:x, KernelCallee(guard_step), (:x, :h))])])])
RK.jax_source(guard_method; static = :n)
count_drops([
    "texts, DataStructures zip" => :(Base.zip(a::LaterValue, b::LaterValue...) = a),
    "texts, JSON foreach" => :(Base.foreach(f, ::LaterValue) = nothing),
    "texts, JSON merge" => :(Base.merge(a::NamedTuple, ::LaterValue) = a),
    "texts, JSON append!" => :(Base.append!(a::LaterVector, b) = a),
    "texts, JSON lastindex" => :(Base.lastindex(::LaterVector) = 0),
    "texts, DataStructures keys" => :(Base.iterate(::Base.KeySet{<:Any,<:LaterDict}, i...) = nothing),
    "texts, DataStructures resize!" => :(Base.resize!(a::LaterVector, n::Integer) = a),
    "texts, DataStructures IteratorSize" => :(Base.IteratorSize(::Type{<:LaterSet}) = Base.HasLength()),
])
"""

# Methods of JSON and DataStructures that still drop a part of the code that prints
# JAX or C++. They reach it through calls whose argument types inference cannot
# know. `IteratorSize` and `keys` reach both printers, the others that of C++. A
# definition before it in the list may have dropped the same code already, so a
# count of zero is no proof that a method of this list is harmless.
const _KNOWN_DROPS = ("texts, DataStructures IteratorSize", "texts, DataStructures keys",
    "texts, JSON append!", "texts, JSON lastindex", "texts, DataStructures resize!")

# This reads the Julia 1.10 log of dropped method instances, as
# `test_symbol_invalidation.jl` does.
if VERSION < v"1.11-"
@testset "other packages' methods drop no code from the image: $label" for (label, packages) in
        ("ReactiveKernels" => String[],)
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
               -e $_IMAGE_PROBE $packages`
    counts = Dict{String,Int}()
    for line in eachline(pipeline(command; stderr = stderr))
        startswith(line, "SHAPE\t") || continue
        _, name, n = split(line, '\t')
        counts[name] = parse(Int, n)
    end
    @test length(counts) == 31
    # The count sees RK's own dropped functions at all.
    @test get(counts, "control", 0) > 0
    for (name, n) in counts
        name == "control" && continue
        if name in _KNOWN_DROPS && n > 0
            println("dropped by ", name, ": ", n)
            @test_broken (name, n) == (name, 0)
        else
            @test (name, n) == (name, 0)
        end
    end
end
end
