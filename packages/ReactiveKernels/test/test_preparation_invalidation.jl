using ReactiveKernels, Test

# Preparing a plate kernel's native Enzyme gradient compiles construction code
# that other packages must not invalidate by defining methods for their own
# types. SparseArrays (loaded with Enzyme) extends `_any`/`_all`,
# DataStructures (loaded with Distributions) extends `zip` and its dictionary
# iteration, CategoricalArrays extends `similar` for its element type,
# FillArrays extends `broadcasted`, and BayesianRegressionModels gives its
# components (`Function`s) a `nameof` and a `parentmodule`. StaticArrays extends
# `convert` to a `Vector`, FillArrays `all`, and CategoricalArrays `isequal`
# between a level and a plain value. Tables extends `endswith` for its column
# references. JSON extends `foreach` and `lastindex`, StructUtils
# `hasproperty`, and LMDB `mergewith!` and `merge!`. Each invalidated
# lowering, `build_kernel` and gradient preparation from RK's image, so a
# first small BRM model took minutes to its first gradient (snag
# rkbrmi-small-mod-28bf1629). A fresh process prepares a gradient, then
# defines each shape for a fresh type and names ReactiveKernels' own methods
# with an invalidated instance.
const _INVALIDATION_PROBE = "using ReactiveKernels; include($(repr(joinpath(@__DIR__, "invalidation_owner.jl"))))\n" * raw"""
using ReactiveKernels, DifferentiationInterface, Enzyme
const RK = ReactiveKernels

@kernel guard_objective(q::Vector{Float64}, data::Vector{Float64}) = begin
    pointwise = plate(q, data) do qi, di
        score::Float64 = qi * di - 0.5 * qi^2
        return score
    end
    objective::Float64 = sum(pointwise)
end
q, data = [0.2, -0.4, 0.7], [1.5, -0.5, 0.25]
prepared = prepare_ad(guard_objective, AutoEnzyme(; mode = Enzyme.Reverse), q, data;
    want = :objective, active = :q, type_stability_level = :rk)
ad_value_and_gradient!(prepared, zeros(3), q, data)

# A runtime definition lifts its recipes' read-only generators and lambdas
# (`_constructor_source`), and a per-chain copy of a prepared kernel copies its
# generated program (`_deepcopy_code_fields`). RKPPL does both for its models;
# the gradient above reaches neither (snag rk-constructor-s-72ec396e).
lifted = RK._kernel_eval_definition(Main, :(guard_lifted(x::Vector{Float64},
        y::Vector{Float64}, c::Float64, n::Int) = begin
    products::Float64 = sum(i * j for i in 1:n, j in 1:n)
    scaled::Vector{Float64} = map((a, b) -> a * b + c, x, y)
    total::Float64 = products + sum(scaled)
    return total
end))
Base.invokelatest(prepare(lifted), [1.0, 2.0], [2.0, 3.0], 2.0, 2) == 21.0 ||
    error("the lifted definition computes the wrong total")
copied = deepcopy(prepare(guard_objective))
copied(q, data) == prepare(guard_objective)(q, data) ||
    error("the copied kernel computes the wrong objective")

# Positive control: an RK method instance whose call a new method does match.
guard_predicate(x::Int) = x > 0
RK._any_of(guard_predicate, Any[1, 2])

# `extended`: the function of RK's own that `definition` adds a method to. Its
# fallback's own instance always goes, because the new method now answers some
# of that instance's calls; what counts is that no caller goes with it.
function invalidated(definition, extended = nothing)
    log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    try
        Core.eval(Main, definition)
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    owned = unique(filter(mi -> rk_owned(mi) && mi.def.name !== extended, log))
    join(sort!(unique!(["$(mi.def.module).$(mi.def.name)" for mi in owned])), ", ")
end

shapes = Any[
    "control" => quote
        struct GuardControl end
        guard_predicate(::GuardControl) = false
    end,
    "SparseArrays _any" => quote
        struct GuardSparse <: AbstractMatrix{Float64} end
        Base._any(f, ::GuardSparse, ::Colon) = false
    end,
    "SparseArrays _all" => :(Base._all(f, ::GuardSparse, ::Colon) = true),
    "DataStructures zip" => quote
        struct GuardIntSet end
        Base.zip(s0::GuardIntSet, s::GuardIntSet...; kwargs...) = s0
    end,
    "DataStructures iterate" => quote
        struct GuardDict{K,V} <: AbstractDict{K,V} end
        Base.iterate(v::Union{Base.KeySet{<:Any,<:GuardDict},Base.ValueIterator{<:GuardDict}},
                     state = 0) = nothing
    end,
    "CategoricalArrays similar(A, T, dims)" => quote
        struct GuardLevel{T} end
        Base.similar(A::Vector, ::Type{GuardLevel{T}},
                     dims::NTuple{N,Int} = size(A)) where {T,N} =
            Array{GuardLevel{T},N}(undef, dims)
    end,
    "CategoricalArrays similar(::Type, dims)" =>
        :(Base.similar(::Type{A}, dims::Dims) where {U,A<:Array{GuardLevel{U}}} =
            Array{GuardLevel{U}}(undef, dims)),
    "FillArrays broadcasted" => quote
        struct GuardFill{T,N} <: AbstractArray{T,N} end
        Base.Broadcast.broadcasted(::Base.Broadcast.DefaultArrayStyle{N}, op,
                                   r::GuardFill{T,N}) where {T,N} = r
    end,
    "BayesianRegressionModels nameof" => quote
        struct GuardComponent <: Function end
        Base.nameof(::GuardComponent) = :guard_component
    end,
    "BayesianRegressionModels parentmodule" =>
        :(Base.parentmodule(::GuardComponent) = Main),
    "CategoricalArrays similar(range, T, dims)" =>
        :(Base.similar(A::AbstractRange, ::Type{GuardLevel{T}},
                       dims::NTuple{N,Int} = size(A)) where {T,N} =
            Array{GuardLevel{T},N}(undef, dims)),
    "StaticArrays convert(Vector, A)" => quote
        struct GuardStatic{T} <: AbstractVector{T} end
        Base.convert(::Type{Vector{T}}, ::GuardStatic) where {T} = T[]
    end,
    "DataStructures IteratorSize of a set" => quote
        struct GuardSet{T} <: AbstractSet{T} end
        Base.IteratorSize(::Type{<:GuardSet}) = Base.SizeUnknown()
    end,
    "FillArrays all" => :(Base.all(f::Function, ::GuardFill{T,2}) where {T} = true),
    "CategoricalArrays isequal(value, level)" =>
        :(Base.isequal(::Union{AbstractChar,AbstractString,Number}, ::GuardLevel) = false),
    "CategoricalArrays isequal(level, value)" =>
        :(Base.isequal(::GuardLevel, ::Union{AbstractChar,AbstractString,Number}) = false),
    "Tables endswith(column, suffix)" => quote
        struct GuardColumn end
        Base.endswith(::GuardColumn, ::AbstractString) = false
    end,
    "JSON foreach" => quote
        struct GuardLazy end
        Base.foreach(f, ::GuardLazy) = nothing
    end,
    "JSON lastindex" => :(Base.lastindex(::GuardLazy) = 0),
    "StructUtils hasproperty" => :(Base.hasproperty(::GuardLazy, ::Symbol) = false),
    "LMDB mergewith!" =>
        :(Base.mergewith!(combine, d::GuardDict{K,V}, others::AbstractDict...) where {K,V} = d),
    "LMDB merge!" =>
        :(Base.merge!(d::GuardDict{K,V}, others::AbstractDict...) where {K,V} = d),
    # ReactiveKernels' own functions that its extensions, ReactiveKernelsPPL
    # and ReactiveKernelsDistributionKernels add methods to.
    ("ReactiveKernels " * String(f) =>
        :(RK.$f(::typeof(guard_predicate)) = nothing)
     for f in (:_nested_plate_result_type, :_rw_loggamma, :_rk_log_abs_form,
               :_checked_alias_validator, :_rk_shared_part,
               :_native_function_replacement))...,
    "ReactiveKernels _cell_lazy_rows" =>
        :(RK._cell_lazy_rows(::typeof(guard_predicate), inputs, rows, bind, constant) = nothing),
]
for (name, definition) in shapes
    extended = startswith(name, "ReactiveKernels ") ? Symbol(last(split(name))) : nothing
    println("SHAPE\t", name, "\t", invalidated(definition, extended))
end
"""

@testset "other packages' methods invalidate no gradient preparation code" begin
    julia = Base.julia_cmd()
    command = `$julia --startup-file=no --project=$(Base.active_project()) -e $_INVALIDATION_PROBE`
    output = read(pipeline(command; stderr = stderr), String)
    dropped = Dict{String,String}()
    for line in split(output, '\n')
        startswith(line, "SHAPE\t") || continue
        _, name, methods = split(line, '\t')
        dropped[name] = methods
    end
    @test length(dropped) == 29
    # The probe sees RK's own invalidated method instances at all.
    @test occursin("ReactiveKernels._any_of", get(dropped, "control", ""))
    # CategoricalArrays' `similar` matches a call in Julia's own matrix
    # exponential, and on Julia 1.12 `_expm_builtin(A) = exp(A)` loses its code
    # with it. No code of ours calls `similar` there, so none can keep it.
    # Julia 1.10 and 1.13 keep it.
    expected = Dict{String,String}()
    if v"1.12" <= VERSION < v"1.13-"
        expected["CategoricalArrays similar(A, T, dims)"] = "ReactiveKernels._expm_builtin"
    end
    for (name, methods) in dropped
        name == "control" && continue
        @test (name, methods) == (name, get(expected, name, ""))
    end
end

# The other direction: RK's own methods must not invalidate the packages loaded
# before it. A `hash`, `==` or `isequal` method for a subtype of `Function`
# answers some calls that compare or hash a `Function` or an untyped value, so
# one on the C++ translator's closures invalidated 305 of Enzyme's and
# GPUCompiler's precompiled method instances.
@testset "no equality or hash method on a function type" begin
    owned = [m for f in (hash, ==, isequal) for m in methods(f)
             if Base.moduleroot(m.module) === ReactiveKernels]
    @test !isempty(owned)
    on_functions = filter(owned) do m
        any(T -> T isa Type && T !== Union{} && T <: Function, Base.unwrap_unionall(m.sig).parameters[2:end])
    end
    @test isempty(on_functions)
end
