# Where a kernel loses digits in the 32 bits of WGSL.

"""
    wgsl_precision(kernel, items; have, want, externals = (;), pairs = false) -> WGSLPrecision

How far the results of the WebGPU shader of a kernel or method are from those of 64
bits, and the step where the digits are lost. `items` is the inputs of one item, a
tuple as [`wgsl_source`](@ref ReactiveKernels.wgsl_source) takes them, or a vector of such tuples. Choose them as
extreme as they will be: rates that nearly meet, the longest times. `have` and `want`
choose the inputs and results of a kernel, and `pairs` is that of [`wgsl_source`](@ref ReactiveKernels.wgsl_source).

It needs no browser and no graphics card. It runs the statements the shader is made
of with 32-bit numbers, as a device does, and beside each one with 64. The step that is
named is the one whose error is much larger than that of its operands, such as the
difference of two nearly equal numbers.

A test can ask that `all(r -> r.relative < 1e-5, report.results)`. An item that fails in
64 bits too is only listed in `failures`. If all of them do, that is an error.
"""
wgsl_precision

Emission.emission(target::WGSLTarget, ::typeof(wgsl_precision), p::Procedure, item::Tuple; options...) =
    Emission.emission(target, wgsl_precision, p, [item]; options...)
function Emission.emission(::WGSLTarget, ::typeof(wgsl_precision), p::Procedure, items; externals::NamedTuple = NamedTuple(), pairs::Bool = false)
    all_items = Tuple[Tuple(x) for x in items]
    isempty(all_items) && throw(ProcedureError("no item to check: give a tuple of inputs, or a vector of them"))
    types = map(typeof, first(all_items))
    foreach(x -> map(typeof, x) == types || throw(ProcedureError("the inputs of all items need the same types")), all_items)
    _check_inputs(p, first(all_items), Tuple(p.inputs))
    callees = _device_source_callees(p, externals)
    code, u, ports, held = _one_item(p, first(all_items), Tuple(p.inputs), callees; pairs)
    pairs || simplify!(code; in_place = false)
    run, steps = twin_function(code, [Symbol("u.", n) for n in u.names])
    names, ledger = Names(code, u), Ledger(length(steps))
    described = Dict{Int,Any}()
    describe(k) = get!(() -> step_name(names, steps[k]...), described, k)
    tables, failures = [ResultTable(q) for q in ports if q.region === :results], []
    natively = 0
    for (k, inputs) in enumerate(all_items)
        ledger.item, ledger.parted = k, 0
        wanted = try
            storage = ProceduresDevice._storage_needed(p, inputs, callees, externals)
            results = Procedures.interpret(p, map(deepcopy, inputs)...; externals)
            (Dict{Type,Int}(storage), length(p.outputs) == 1 ? (results,) : Tuple(results))
        catch e
            e isa InterruptException && rethrow()
            # An item that fails in 64 bits too says nothing about 32.
            length(all_items) == 1 && rethrow()
            push!(failures, (; item = k, number = THREW, reason = string("it fails in 64 bits too: ", first(split(sprint(showerror, e), '\n')))))
            continue
        end
        natively += 1
        number, results = _run_twins(run, ledger, code, u, ports, held, p, inputs, wanted...)
        parted = ledger.parted == 0 ? "" : string("the way parts from that of 64 bits at `", first(describe(ledger.parted)), "`")
        number == 0 || push!(failures, (; item = k, number, reason = string("it succeeds in 64 bits", isempty(parted) ? "" : "; ", parted)))
        number == 0 ? foreach(((table, (low, high)),) -> _compare!(table, k, low, high, ledger.parted), zip(tables, results)) :
            foreach(t -> (t.relative = t.absolute = Inf; t.relative_at = t.absolute_at = (k, Int[])), tables)
    end
    natively == 0 && throw(ProcedureError(string("no item succeeds in 64 bits, so nothing was compared. Item 1: ", first(failures).reason)))
    lines = map(eachindex(steps)) do k
        text, value, line = describe(k)
        (; code = text, value, line = line === nothing ? nothing : string(basename(line.file), ":", line.line), relative = ledger.relative[k],
            before = ledger.before[k], relative_item = ledger.relative_item[k], absolute = ledger.absolute[k], absolute_item = ledger.absolute_item[k])
    end
    WGSLPrecision(map(_row, tables), lines, failures, length(all_items))
end

# Runs one item. Gives its number, and for each result its array and that of 64 bits.
function _run_twins(run, ledger, code, u, ports, held, p, inputs, storage, results)
    values = NamedTuple{Tuple(p.inputs)}(map(_packed_input, inputs)), NamedTuple{Tuple(p.outputs)}(results)
    start(q) = at[string(q.region, " ", q.key)]
    of(q) = _port_value(values[q.region === :inputs ? 1 : 2], q.key)
    next, at, sizes = Dict{Tuple{Symbol,Symbol},Int}(), Dict{String,Int}(), Dict{String,Tuple}()
    place(at_key, region, class, n) = (at[at_key] = get(next, (region, class), 0); next[(region, class)] = at[at_key] + n)
    for q in ports
        sizes[q.key] = q.rank == 0 ? () : size(of(q))
        place(string(q.region, " ", q.key), q.region, q.class, prod(sizes[q.key]))
    end
    foreach(((T, class),) -> place(string("storage ", T), :storage, class, storage[T]), held)
    # The second numbers of pairs come after the first ones.
    twice(r) = last(r) === :f32 && any(o -> o == ("low", string(first(r))), u.origins)
    buffers = Dict(r => zeros(_TWINS[last(r)], get(next, r, 0) * (twice(r) ? 2 : 1)) for r in _REGIONS)
    for q in ports
        q.region === :inputs || continue
        x, r = of(q), (:inputs, q.class)
        for (j, y) in enumerate(q.rank == 0 ? (x,) : x)
            buffers[r][start(q)+j] = _given(_TWINS[q.class], y, q.key)
            twice(r) && (buffers[r][next[r]+start(q)+j] = _second(Double(y)))
        end
    end
    entries = Dict(string(T) => n for (T, n) in storage)
    words = (; f32 = Single[], i32 = Int32[], u32 = UInt32[])
    for (n, origin) in zip(u.names, u.origins)
        kind, key = origin[1], length(origin) > 1 ? origin[2] : ""
        x = kind == "items" ? 1 : kind == "size" ? sizes[key][origin[3]] : kind == "at" ? at[string(origin[3], " ", key)] : kind == "storage_at" ? at[string("storage ", key)] :
            kind == "storage_size" ? entries[key] : kind == "low" ? get(next, (Symbol(key), :f32), 0) : _port_value(values[1], key)
        class = u.types[Symbol("u.", n)]
        push!(words[class], kind == "value_low" ? _second(Double(x)) : _given(_TWINS[class], x, key))
    end
    zeros_as_were = get_zero_subnormals()
    # As a device does, also inside the functions of pairs.
    set_zero_subnormals(true)
    counters = zeros(Int32, length(held) + 1)
    number = try
        run(ledger, words..., (buffers[r] for r in _REGIONS)..., counters)
    finally
        set_zero_subnormals(zeros_as_were)
    end
    # As `_shader` does: missing storage counts, and else what failed first.
    before = counters[1]
    Int(before == ProceduresDevice.OUT_OF_STORAGE || before != 0 && number == THREW ? before : number), [(view(buffers[(:results, q.class)], start(q) .+ (1:prod(sizes[q.key]))), q.rank == 0 ? fill(of(q)) : of(q))
        for q in ports if q.region === :results]
end
# A number of an input, which a page would wrap around if it does not fit.
_given(::Type{T}, x, key) where {T} = T(x)
_given(::Type{T}, x, key) where {T<:Union{Int32,UInt32}} = typemin(T) <= x <= typemax(T) ? T(x) :
    throw(ProcedureError(string("the input `", key, "` has the number ", x, ", and the whole numbers of a shader end at ", typemax(T))))
# The number or the array of a port. An array of records has one port for each field, and
# a list of vectors those of `_list_port!`.
_packed_input(x) = x
_packed_input(x::_ListOfVectors) = ProceduresDevice.FlatLists(x)
_packed_input(x::Union{Tuple,NamedTuple}) = map(_packed_input, x)
function _port_value(values, key)
    name, parts... = split(key, ' ')
    x = foldl(split(name, '.'); init = values) do y, k
        n = something(tryparse(Int, k), Symbol(k))
        y isa AbstractArray ? map(r -> getfield(r, n), y) : getfield(y, n)
    end
    isempty(parts) && return x
    first(parts) == "before" && return 0
    first(parts) == "count" && return length(x)
    foldl((lists, part) -> getfield(lists, Symbol(part)), parts; init = x)
end

# A result smaller than this counts as of this size: a factor of it may have been so
# small that a device takes it for 0.
const TINY = 1e-30

mutable struct ResultTable
    port::Port
    relative::Float64
    relative_at::Tuple{Int,Vector{Int}}
    absolute::Float64
    absolute_at::Tuple{Int,Vector{Int}}
    largest::Float64
    lost::Dict{Int,Tuple{Float64,Float64}}
end
ResultTable(q::Port) = ResultTable(q, 0.0, (0, Int[]), 0.0, (0, Int[]), 0.0, Dict{Int,Tuple{Float64,Float64}}())
function _compare!(t::ResultTable, item, low, high, parted)
    for (x, at) in zip(low, CartesianIndices(high))
        # A kernel over `Float32` has no 64 bits of its own: those beside its run do.
        y = high[at] isa Float32 && x isa Twin ? x.high : Float64(high[at])
        value = x isa Twin ? x.low : x
        relative, absolute = _relative(value, y, TINY), _difference(value, y)
        relative > t.relative && ((t.relative, t.relative_at) = (relative, (item, collect(Tuple(at)))))
        absolute > t.absolute && ((t.absolute, t.absolute_at) = (absolute, (item, collect(Tuple(at)))))
        isfinite(y) && (t.largest = max(t.largest, abs(y)))
        # The 64 bits beside the run went its way. If they are off too, the way was another.
        astray = x isa Twin ? _relative(x.high, y, TINY) > relative / 2 : relative > 0
        step, factor = astray && parted != 0 ? (parted, Inf) : x isa Twin ? (Int(x.step), Float64(x.lost)) : (0, 1.0)
        relative > first(get(t.lost, step, (0.0, 1.0))) && (t.lost[step] = (relative, factor))
    end
end
function _row(t::ResultTable)
    place((item, index)) = (; item, index)
    lost = [(; step, relative, factor) for (step, (relative, factor)) in t.lost if step != 0 && relative > 16 * ROUNDING]
    (; name = t.port.key, t.relative, relative_at = place(t.relative_at), t.absolute, absolute_at = place(t.absolute_at), t.largest,
        lost = sort!(lost; by = x -> (-x.relative, x.step)))
end
