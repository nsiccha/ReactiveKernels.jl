module ReactiveKernelsSciMLODEExt

import ReactiveKernels: _native_ode_tol, _native_ode_steps_to_outputs,
    _native_ode_controller, ODESolveFailure, _require_loaded_enzyme_repairs
using ReactiveKernels: EnzymeCore
using SciMLBase
using SciMLSensitivity: ForwardDiffSensitivity

# The adapter shared by `rk_ode_bdf_tol` and `rk_ode_rk45_tol`. Each named entry
# lives in the extension of its solver package and passes its algorithm here.
_name(alg) = string("native ", nameof(typeof(alg)))

# Interpolating outputs, as Stan's dense-output RK45 does, keeps the step
# count independent of how many outputs are requested; ending a step at each
# output multiplies it on a dense output grid.
_native_ode_steps_to_outputs(::SciMLBase.AbstractODEAlgorithm) = false

# Owned solver adapter: the numerical integration and its history remain the
# wrapped algorithm's. Stepping explicitly keeps each output budget in local
# scalar state, instead of a mutable callback capture that must also survive
# the library's adjoint. `origin` and `span` map the solver's normalized time
# back to the caller's, for the time a failure reports.
struct OutputBudget{A,T} <: SciMLBase.AbstractODEAlgorithm
    alg::A
    times::T
    limit::Int
    origin::Float64
    span::Float64
end
OutputBudget(alg, times, limit::Integer) = OutputBudget(alg, times, Int(limit), 0.0, 1.0)
SciMLBase.forwarddiffs_model(budget::OutputBudget) = SciMLBase.forwarddiffs_model(budget.alg)
# Forward sensitivities integrate dual-number states and parameters with the
# same solver, so the wrapper accepts the number types its algorithm accepts.
SciMLBase.isautodifferentiable(budget::OutputBudget) = SciMLBase.isautodifferentiable(budget.alg)
SciMLBase.allows_arbitrary_number_types(budget::OutputBudget) =
    SciMLBase.allows_arbitrary_number_types(budget.alg)

function SciMLBase.__solve(prob::ODEProblem, budget::OutputBudget; kwargs...)
    stops = _native_ode_steps_to_outputs(budget.alg) ? budget.times : ()
    integrator = SciMLBase.__init(prob, budget; tstops = stops, kwargs...)
    for output in budget.times
        previous = integrator.stats.naccept
        while integrator.t < output
            step!(integrator)
            integrator.stats.naccept - previous <= budget.limit ||
                _failed(budget, :MaxIters, integrator.t)
            code = integrator.sol.retcode
            (SciMLBase.successful_retcode(code) || code == ReturnCode.Default) ||
                _failed(budget, Symbol(code), integrator.t)
        end
    end
    solve!(integrator)
    integrator.sol
end
# The entry's step-size controller (`_native_ode_controller`). DP5's is its
# default controller passed unresolved, so the solver resolves it once, as it
# sets up the integrator, against the concretely typed list of discontinuity
# problems it builds there. Its `default_controller` would resolve the same
# controller first against an untyped placeholder list (`IntervalNonlinearProblem[]`,
# OrdinaryDiffEqCore 4.10 to at least 4.20), then replace it: no step changes,
# but the placeholder made every preparation at the default
# `type_stability_level = :all` report OrdinaryDiffEqCore's `_ode_init`, and
# `type_stability = :error` refuse it (snag preparing-the-de-e74275a6). FBDF
# keeps the solver's default; its extension says why.
SciMLBase.__init(prob::ODEProblem, budget::OutputBudget; kwargs...) =
    SciMLBase.__init(prob, budget.alg; controller = _native_ode_controller(budget.alg),
        kwargs...)

# A solve the method cannot complete from valid inputs is a numerical failure
# (`ReactiveKernels.ODESolveFailure`), distinct from invalid input and from
# bugs, so a density target can reject the point (Stan's `domain_error`).
@noinline _failed(budget::OutputBudget, retcode::Symbol, s) =
    throw(ODESolveFailure(_name(budget.alg), retcode,
        budget.origin + _primal(s) * budget.span))
# Forward sensitivities may step in dual-number time; report its value.
_primal(s::AbstractFloat) = Float64(s)
_primal(s::Real) = Float64(SciMLBase.value(s))

# Parameter packing. The library's sensitivity differentiates the solution with
# respect to the initial state and the parameter vector `p` only: the RHS
# function it is given is a constant to it, so a value the RHS captures would get
# no derivative. The adapter therefore packs every floating value the RHS reads,
# from `args` and from the fields of `f` itself (a closure's captured variables,
# a callable struct's fields), into `p`, and the RHS reads them back from `p`.
# Every evaluation rebuilds `f` and `args` from `p`, so the problem's RHS holds
# no floating data of its own and the primal and sensitivity solves evaluate the
# same function. Forward sensitivities evaluate it with dual-number `p`, which
# rebuilds `f` around dual numbers.
struct ScalarLayout
    offset::Int
end
struct ArrayLayout{N}
    offset::Int
    dims::NTuple{N,Int}
end
# A value without floating data, used as it is.
struct ConstantLayout{T}
    value::T
end
# An array of non-floating elements that may hold floating data (an array of
# arrays or of named tuples), one layout per element.
struct ElementsLayout{A}
    layouts::A
end
# A struct of type `T`, a closure included, rebuilt from its fields' layouts.
struct StructLayout{T,F}
    fields::F
end
StructLayout{T}(fields::F) where {T,F} = StructLayout{T,F}(fields)
# A closure's box of a reassigned captured variable, rebuilt around its contents.
struct BoxLayout{L}
    contents::L
end
# A value whose type the adapter cannot rebuild around dual numbers;
# `floating` records whether it holds floating data the RHS could read.
struct OpaqueLayout{T}
    value::T
    floating::Bool
end

# Whether a value of type `T` cannot hold floating data, decided from the type.
_float_free(T::Type) = _float_free(T, Any[])
function _float_free(@nospecialize(T::Type), seen::Vector{Any})
    T <: AbstractFloat && return false
    T <: Union{Integer,Symbol,AbstractString,AbstractChar,Nothing,Missing,Type,Module} &&
        return true
    Base.issingletontype(T) && return true
    isconcretetype(T) || return false
    T <: AbstractArray && return _float_free(eltype(T), seen)
    T <: Core.Box && return false
    isprimitivetype(T) && return true
    any(S -> S === T, seen) && return true
    push!(seen, T)
    all(i -> _float_free(fieldtype(T, i), seen), 1:fieldcount(T))
end

# Whether a field declared with type `D` keeps its value's type when its struct
# is rebuilt: a concrete declared type, other than a closure's box.
_fixed(@nospecialize(D)) = isconcretetype(D) && D !== Core.Box

# Whether a value of struct type `T` can be rebuilt around dual numbers: each
# type parameter is the declared type of one of its fields, as for every field
# of a closure, so the rebuilt fields determine the rebuilt type, and no field
# of a fixed type holds floating data, which a dual number could not replace.
function _rebuildable(@nospecialize(T::Type))
    (isconcretetype(T) && isstructtype(T) && fieldcount(T) > 0) || return false
    body = Base.unwrap_unionall(Base.typename(T).wrapper)
    declared = fieldtypes(body)
    all(P -> any(D -> D === P, declared), body.parameters) &&
        all(D -> !_fixed(D) || _float_free(D), declared)
end

# Whether value `x` holds floating data, for a value the adapter cannot rebuild.
_holds_float(x) = _holds_float(x, IdDict{Any,Nothing}())
function _holds_float(x, seen::IdDict{Any,Nothing})
    x isa AbstractFloat && return true
    _float_free(typeof(x)) && return false
    if ismutable(x)
        haskey(seen, x) && return false
        seen[x] = nothing
    end
    if x isa AbstractArray
        for i in eachindex(x)
            isassigned(x, i) && _holds_float(x[i], seen) && return true
        end
        return false
    end
    any(i -> isdefined(x, i) && _holds_float(getfield(x, i), seen), 1:nfields(x))
end

function _pack!(p, x::AbstractFloat)
    push!(p, x)
    ScalarLayout(length(p))
end
function _pack!(p, x::AbstractArray{<:AbstractFloat})
    offset = length(p)
    for v in x
        push!(p, v)
    end
    ArrayLayout(offset, size(x))
end
_pack!(p, x::Integer) = ConstantLayout(x)
_pack!(p, x::AbstractArray{<:Integer}) = ConstantLayout(copy(x))
_pack!(p, x::Tuple) = map(v -> _pack!(p, v), x)
_pack!(p, x::NamedTuple) = map(v -> _pack!(p, v), x)
_pack!(p, x::Core.Box) = isdefined(x, :contents) ?
    BoxLayout(_pack!(p, x.contents)) : OpaqueLayout(x, false)
_pack_elements(p, x::AbstractArray) = map(v -> _pack!(p, v), x)
# Every other value, decided by its type. A field of a fixed type keeps its
# value, which holds no floating data; a closure's fields are all type
# parameters, except the box of a reassigned variable.
@generated function _pack!(p, x::T) where {T}
    _float_free(T) && return :(ConstantLayout(x))
    T <: AbstractArray && return :(ElementsLayout(_pack_elements(p, x)))
    _rebuildable(T) || return :(OpaqueLayout(x, _holds_float(x)))
    declared = fieldtypes(Base.unwrap_unionall(Base.typename(T).wrapper))
    fields = map(1:fieldcount(T)) do i
        _fixed(declared[i]) ? :(ConstantLayout(getfield(x, $i))) :
            :(_pack!(p, getfield(x, $i)))
    end
    :(StructLayout{$T}(($(fields...),)))
end

_unpack(s::ScalarLayout, p) = p[s.offset]
function _unpack(s::ArrayLayout, p)
    n = prod(s.dims)
    reshape(p[(s.offset + 1):(s.offset + n)], s.dims)
end
_unpack(s::ConstantLayout, p) = s.value
_unpack(s::ElementsLayout, p) = map(v -> _unpack(v, p), s.layouts)
_unpack(s::Tuple, p) = map(v -> _unpack(v, p), s)
_unpack(s::NamedTuple, p) = map(v -> _unpack(v, p), s)
_unpack(s::StructLayout{T}, p) where {T} = _rebuild(T, _unpack(s.fields, p))
_unpack(s::BoxLayout, p) = Core.Box(_unpack(s.contents, p))
# Primal parameters read an opaque value as it is. Dual-number parameters, which
# only a sensitivity solve passes, cannot reach its floating data.
_unpack(s::OpaqueLayout, p::AbstractVector{Float64}) = s.value
_unpack(s::OpaqueLayout, p) = s.floating ? _opaque_failure(s.value) : s.value

# Values of the fields, then the type, of struct type `T` rebuilt around `fields`.
@generated function _rebuild(::Type{T}, fields::Tuple) where {T}
    wrapper = Base.typename(T).wrapper
    body = Base.unwrap_unionall(wrapper)
    declared = fieldtypes(body)
    types = fieldtypes(fields)
    parameters = map(P -> types[findfirst(D -> D === P, declared)], body.parameters)
    # A type without parameters, such as a closure whose only field is a box,
    # is itself the rebuilt type.
    R = isempty(parameters) ? T : try
        wrapper{parameters...}
    catch
        return :(_rebuild_failure($T, fields))
    end
    all(i -> types[i] <: fieldtype(R, i), eachindex(types)) ||
        return :(_rebuild_failure($T, fields))
    Expr(:new, R, (:(fields[$i]) for i in eachindex(types))...)
end

@noinline _opaque_failure(value) = throw(ArgumentError(string(
    "the native ODE gradient cannot differentiate the floating data in a value of type ",
    typeof(value), " that the RHS captures or receives in args, because its type ",
    "cannot be rebuilt around dual numbers; pass those values as floating scalars, ",
    "arrays, tuples or named tuples in args, or capture those values themselves")))
@noinline _rebuild_failure(::Type{T}, fields) where {T} = throw(ArgumentError(string(
    "the native ODE gradient cannot rebuild a value of type ", T,
    " around fields of types ", join(map(typeof, fields), ", "),
    "; pass its floating values as floating scalars, arrays, tuples or named tuples ",
    "in args, or capture those values themselves")))

# Whether a layout holds a constant that is not plain bits, which the RHS reads
# as it is: an integer array (`order = [2, 1]`), a `Symbol`, a closure over only
# such values, or a value the adapter cannot rebuild. An array of layouts whose
# element type is not concrete is counted as holding one.
_heap_constants(::Type) = false
_heap_constants(::Type{<:ConstantLayout{T}}) where {T} = !isbitstype(T)
_heap_constants(::Type{<:OpaqueLayout{T}}) where {T} = !isbitstype(T)
_heap_constants(::Type{T}) where {T<:Union{Tuple,NamedTuple}} =
    any(_heap_constants, fieldtypes(T))
_heap_constants(::Type{<:StructLayout{T,F}}) where {T,F} = _heap_constants(F)
_heap_constants(::Type{<:BoxLayout{L}}) where {L} = _heap_constants(L)
_heap_constants(::Type{<:ElementsLayout{A}}) where {A} =
    isconcretetype(eltype(A)) ? _heap_constants(eltype(A)) : true

# The RHS unpacks its layout with a recursive `map` over nested tuples. On Julia
# 1.10, cold inference in Enzyme widens the unpacked values when the layout holds
# a constant that is not plain bits, and a native Enzyme gradient through either
# entry then raises `EnzymeRuntimeActivityError` (registered Enzyme 0.13.221,
# FBDF and DP5, measured cold; Enzyme snag `registered-enzym-dfd26381`). Dogfood
# repair `inference_recursion`, from `ae93676`, keeps them concrete (`enzyme-use`,
# "Julia 1.10: runtime activity after a nested reduction"). Such a gradient asks
# Enzyme for that repair before it computes anything: a dogfood without it is
# refused, and an Enzyme that cannot report its repairs warns once, naming the
# cause. The check receives only types, so no value of the solve enters it, and
# Enzyme does not differentiate it.
@noinline function _check_gradient_repairs(::Type{A}, ::Type{L}) where {A,L}
    _heap_constants(L) && _require_loaded_enzyme_repairs((:inference_recursion,),
        string("native ", nameof(A), " gradients whose RHS reads a constant that is not plain bits"),
        "dogfood ae93676")
    nothing
end
EnzymeCore.EnzymeRules.inactive(::typeof(_check_gradient_repairs), args...) = nothing

struct NormalizedRHS{S}
    layout::S
end
function (r::NormalizedRHS)(du, u, p, s)
    a, b = p[1], p[2]
    width = b - a
    f, args = _unpack(r.layout, p)
    dy = f(a + s * width, u, args...)
    dy isa AbstractVector && length(dy) == length(du) ||
        throw(DimensionMismatch("native ODE RHS must return a state-length vector"))
    for j in eachindex(du)
        du[j] = width * dy[j]
    end
    nothing
end

Base.@noinline function _check(name, y0, t0, ts, rt, at, mx)
    isempty(y0) && throw(ArgumentError(string(name, " initial state is empty")))
    isempty(ts) && throw(ArgumentError(string(name, " output times are empty")))
    isfinite(t0) || throw(DomainError(t0, string(name, " initial time")))
    all(isfinite, y0) || throw(DomainError(y0, string(name, " initial state")))
    isfinite(rt) && rt >= 0 || throw(DomainError(rt, string(name, " relative tolerance")))
    isfinite(at) && at >= 0 || throw(DomainError(at, string(name, " absolute tolerance")))
    rt > 0 || at > 0 || throw(DomainError((rt, at), string(name, " tolerances are both zero")))
    0 < mx <= typemax(Int) || throw(DomainError(mx, string(name, " step limit")))
    previous = t0
    for t in ts
        isfinite(t) && t > previous || throw(DomainError(t, string(name, " output times")))
        previous = t
    end
    isfinite(last(ts) - t0) || throw(DomainError(last(ts), string(name, " time span")))
    nothing
end

# Ordinary cubic Hermite interpolation is evaluated even at saved endpoints.
# An equality fast path returning only the saved states would lose an active
# query time's derivative. This is primal sampling mathematics, not a
# derivative adapter. It takes the solution's saved times and states rather
# than the solution: Julia dispatches a call whose argument is the deeply
# nested solution type dynamically, which Enzyme differentiates by a separate
# runtime compile.
function _sample(saved_t, saved_u, s, rhs, p)
    left = min(searchsortedlast(saved_t, s), length(saved_t) - 1)
    right = left + 1
    h = saved_t[right] - saved_t[left]
    q = (s - saved_t[left]) / h
    u0, u1 = saved_u[left], saved_u[right]
    d0, d1 = similar(u0), similar(u1)
    rhs(d0, u0, p, saved_t[left])
    rhs(d1, u1, p, saved_t[right])
    h00, h10 = 2q^3 - 3q^2 + 1, q^3 - 2q^2 + q
    h01, h11 = -2q^3 + 3q^2, q^3 - q^2
    h00 .* u0 .+ (h10 * h) .* d0 .+ h01 .* u1 .+ (h11 * h) .* d1
end

# Julia does not specialize on a function or vararg argument that the body only
# forwards, so without the type parameters `f` and `args` compile as `Function`
# and `Vararg{Any}`. A caller then reaches this method through a boxed
# `jl_invoke`, which Enzyme differentiates by its runtime generic path: a
# separate derivative compile at the first gradient evaluation for every RHS
# function. Specialized, the call stays static and compiles with its caller.
function _native_ode_tol(alg::SciMLBase.AbstractODEAlgorithm, f::F,
        y0::AbstractVector{<:Real}, t0::Real, ts::AbstractVector{<:Real}, rt::Real,
        at::Real, mx::Integer, args::Vararg{Any,N}) where {F,N}
    name = _name(alg)
    _check(name, y0, t0, ts, rt, at, mx)
    p = Float64[t0, last(ts)]
    rhs = NormalizedRHS(_pack!(p, (f, args)))
    # `within_autodiff` is the constant `false` outside a derivative, so the
    # primal never checks.
    EnzymeCore.within_autodiff() && _check_gradient_repairs(typeof(alg), typeof(rhs.layout))
    # Packing both time endpoints into p exposes the affine domain map to the
    # library's existing parameter sensitivity. Query-time arithmetic below
    # then exposes every observation time to ordinary Reverse as well.
    prob = ODEProblem{true,SciMLBase.FullSpecialize}(rhs, Float64.(y0), (0.0, 1.0), p)
    # In 64 bits the last time is exactly 1, the end of the solve. Rounded in 32
    # bits it could lie above, and the solver then steps past the end.
    times = (Float64.(ts) .- Float64(t0)) ./ (Float64(last(ts)) - Float64(t0))
    # Forward sensitivities solve dual-number states, so the solver's error
    # test covers the sensitivities as well as the states, like CVODES with
    # sensitivity error control. Saving only the requested outputs keeps the
    # primal and dual solves on the same saved times.
    origin, span = Float64(t0), Float64(last(ts) - t0)
    sol = solve(prob, OutputBudget(alg, times, Int(mx), origin, span);
        saveat = times, save_start = true, save_everystep = false,
        maxiters = typemax(Int), reltol = rt, abstol = at,
        sensealg = ForwardDiffSensitivity())
    SciMLBase.successful_retcode(sol) ||
        throw(ODESolveFailure(name, Symbol(sol.retcode), origin + last(sol.t) * span))
    saved_t, saved_u = sol.t, sol.u
    result = Matrix{Float64}(undef, length(ts), length(y0))
    # Outside a derivative an output is the state that the solver saved for it.
    # `_sample` reads the right-hand side at both ends of an interval and
    # multiplies it by zero there, which is `NaN` where it is not finite. The
    # solver saves no second state for an output that falls on the start; then
    # the states after it stand one place earlier, and their times say so.
    for i in eachindex(ts)
        s = (Float64(ts[i]) - Float64(t0)) / (Float64(last(ts)) - Float64(t0))
        u = if !EnzymeCore.within_autodiff() && i < length(saved_t) && saved_t[i + 1] == times[i]
            saved_u[i + 1]
        else
            _sample(saved_t, saved_u, s, rhs, p)
        end
        for j in eachindex(u)
            result[i, j] = u[j]
        end
    end
    result
end

end
