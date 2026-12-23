# What a kernel has that no shader can hold, all of it at once: every step is tried
# alone, with the types of the values that it gets when the kernel runs natively.

"""
    WGSLRefusal

One step that [`wgsl_source`](@ref) refuses: `step`, the names of its results,
`source`, its code, `line`, where the code says it (`nothing` where it does not), and
the `message`.
"""
struct WGSLRefusal
    step::String
    source::String
    line::Union{Nothing,LineNumberNode}
    message::String
end
function Base.show(io::IO, r::WGSLRefusal)
    print(io, r.step)
    r.line === nothing || print(io, " (", r.line.file, ":", r.line.line, ")")
    print(io, ": ", r.message)
    isempty(r.source) || print(io, "\n    ", replace(r.source, "\n" => "\n    "))
end

"""
    WGSLRefusals

What [`wgsl_refusals`](@ref) returns: a vector of [`WGSLRefusal`](@ref)s in the order
of the steps. `steps` is the number of steps tried.
"""
struct WGSLRefusals <: AbstractVector{WGSLRefusal}
    refusals::Vector{WGSLRefusal}
    steps::Int
end
Base.size(r::WGSLRefusals) = size(r.refusals)
Base.getindex(r::WGSLRefusals, k::Int) = r.refusals[k]
function Base.show(io::IO, ::MIME"text/plain", r::WGSLRefusals)
    print(io, length(r), " refused, ", r.steps, " steps tried")
    foreach(x -> print(io, "\n\n", x), r.refusals)
end

function wgsl_refusals end

# A value that one step hands to the next and that is neither a number nor an array, such as
# a range. It never leaves the item, so the shader needs no port for it.
struct Passed{T}
    value::T
end
@inline ProceduresDevice.load(arena::Arena, x::Passed) = x.value
# Where the numbers of such a result go, so that the code that makes them stays.
struct Written{T,P<:Tuple}
    numbers::P
end
@inline ProceduresDevice._on_slot(x::Written, slot) = x
@generated function ProceduresDevice.deliver!(arena::Arena, w::Written{T}, value::T) where {T}
    stores = Any[]
    function walk(F, code)
        Base.issingletontype(F) && return
        ProceduresDevice._is_record(F) && return foreach(k -> walk(fieldtype(F, k), :(getfield($code, $k))), 1:fieldcount(F))
        push!(stores, :(ProceduresDevice._set!(getfield(w.numbers, $(length(stores) + 1)), $code, arena.slot)))
    end
    walk(T, :value)
    Expr(:block, Expr(:meta, :inline), stores..., nothing)
end

# A value of type `T` as an input or a result of a step.
function _step_value(u, ports, key, @nospecialize(T), region)
    given = region === :inputs
    try
        return _port!(u, ports, key, T, region, false)
    catch e
        e isa WGSLEmissionError || rethrow()
    end
    isbitstype(T) || _refuse("its ", given ? "input" : "result", " `", key, "` is of the type `", T, "`, for which an item has no storage")
    if given
        k = 0
        return Passed{T}, Parts(Passed{T}, Any[_shaped(t -> _step_number!(u, string(key, "_", k += 1), t), T, string("the input `", key, "`"))])
    end
    numbers = [_region_value!(u, ports, string(key, "_", k), F, 0, region, false) for (k, F) in enumerate(ProceduresDevice._number_types(T))]
    P = Tuple{first.(numbers)...}
    Written{T,P}, Parts(Written{T,P}, Any[Parts(P, Any[last.(numbers)...])])
end
function _step_number!(u, key, type)
    type === :bool || return _uniform!(u, _plain(key), type, "value", key)
    flag = Symbol("given_", length(u.before) + 1)
    push!(u.before, Assign(flag, _op(:!=, _uniform!(u, _plain(key), :i32, "value", key), 0)))
    u.types[flag] = :bool
    flag
end

# Why the shader of a method is refused for inputs of these types, or `nothing`.
function refusal(p::Procedure, inputs::Tuple)
    try
        types = Dict{Symbol,Any}(v.name => v.type for v in p.variables)
        u, ports = Uniforms(), Port[]
        _uniform!(u, "items", :i32, "items")
        given = [_step_value(u, ports, string(n), typeof(x), :inputs) for (n, x) in zip(p.inputs, inputs)]
        made = [_step_value(u, ports, string(n), types[n], :results) for n in p.outputs]
        buffers, _ = _storage_values(p, u, [T => 1 for T in ProceduresDevice.storage_types(p)])
        item_text(simplify!(_item_code(p, u, buffers, given, made, NamedTuple())))
        nothing
    catch e
        refusal_message(e)
    end
end
# Any other error than a refusal says which it is: it may be a fault of the printer.
function refusal_message(e)
    e isa InterruptException && throw(e)
    e isa WGSLEmissionError ? e.message : string("the step could not be translated, with a `", nameof(typeof(e)), "`: ", sprint(showerror, e))
end
