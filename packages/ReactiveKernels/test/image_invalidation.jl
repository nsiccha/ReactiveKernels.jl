# For test_image_invalidation.jl and test_nonallocating_image_invalidation.jl:
# how much of the compiled code in a package image is dropped by methods that
# other packages define, by Julia 1.10's log of dropped code.

# The start of a process that has loaded what it tests.
const _PROBE_TOOLS = "include($(repr(joinpath(@__DIR__, "invalidation_owner.jl"))))\n" * raw"""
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
    "CategoricalArrays similar, by type" =>
        :(Base.similar(::Type{T}, dims::Dims) where {T<:Array{GuardValue}} = error("no value")),
    "DataStructures zip" => :(Base.zip(a::GuardValue, b::GuardValue...) = a),
    # An `IdDict` converts what it stores to its value type, and `sum` starts
    # from its first value.
    "FillArrays convert to a range" =>
        :(Base.convert(::Type{S}, ::GuardVector) where {S<:AbstractRange} = error("no range")),
    "FillArrays reduce_first" => :(Base.reduce_first(::typeof(+), x::GuardVector) = x),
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

# Runs `probe`, a script that prints `shapes` counts with those of its controls,
# in a fresh process, and tests that no other package's method drops anything.
function test_image_keeps_code(probe, shapes)
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
               -e $probe`
    counts = Dict{String,Int}()
    for line in eachline(pipeline(command; stderr = stderr))
        startswith(line, "SHAPE\t") || continue
        _, name, n = split(line, '\t')
        counts[name] = parse(Int, n)
    end
    @test length(counts) == shapes
    # The count sees RK's own dropped functions at all.
    @test get(counts, "control", 0) > 0
    for (name, n) in counts
        startswith(name, "control") && continue
        @test (name, n) == (name, 0)
    end
    counts
end
