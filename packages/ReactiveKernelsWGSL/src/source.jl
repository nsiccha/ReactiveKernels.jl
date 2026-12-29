# A whole shader, and the JavaScript module that runs it.

# The shader's inputs that are single numbers: a uniform buffer of 32-bit words.
# `origin` says where each comes from, as `("size", "times", 1)`.
struct Uniforms
    names::Vector{Symbol}
    types::Dict{Symbol,Symbol}
    origins::Vector{Tuple}
    # What the item works out of them first.
    before::Vector{Assign}
end
Uniforms() = Uniforms(Symbol[], Dict{Symbol,Symbol}(), Tuple[], Assign[])
# An input's name as WGSL can have it: `in_` keeps it from being a word of WGSL.
_plain(key) = string("in_", replace(key, r"[^A-Za-z0-9]" => "_"))
function _uniform!(u::Uniforms, name, type::Symbol, origin...)
    name = Symbol(name)
    while name in u.names
        name = Symbol(name, "_")
    end
    push!(u.names, name)
    symbol = Symbol("u.", name)
    u.types[symbol] = type
    push!(u.origins, map(o -> o isa Integer ? Int(o) : string(o), origin))
    symbol
end

# An input or a result of all items as the shader sees it: a region with the
# items as its last axis, or for a shared one without it.
struct Port
    key::String
    region::Symbol
    class::Symbol
    rank::Int
    shared::Bool
end
function _region_value!(u::Uniforms, ports, key, @nospecialize(T), rank, region, shared)
    if ProceduresDevice._is_record(T)
        # One array per field, by the field's name or place.
        fields = [Base.issingletontype(fieldtype(T, k)) ? (ProceduresDevice.SameEntries{fieldtype(T, k)}, Known(ProceduresDevice.SameEntries{fieldtype(T, k)}())) :
            _region_value!(u, ports, string(key, ".", k), fieldtype(T, k), rank, region, shared) for k in fieldnames(T)]
        sized = findfirst(f -> last(f) isa Parts, fields)
        sized === nothing && _refuse("`", key, "` holds entries of the type `", T, "`, which have no number in them")
        P, n = Tuple{first.(fields)...}, rank + !shared
        dims = _first_dims(last(fields[sized]))
        A = GPURecords{T,n,P}
        return A, Parts(A, Any[Parts(P, Any[last.(fields)...]), dims])
    end
    class = _scalar(T) === :bool ? :i32 : _scalar(T)
    class in (:f32, :i32) || _refuse("`", key, "` holds entries of the type `", T, "`; those of an input, a result or the storage of an item are ",
        "`Float64`, `Float32`, `Int64`, `Int32` or `Bool`")
    name = _plain(key)
    push!(ports, Port(key, region, class, rank, shared))
    dims = Any[_uniform!(u, string(name, "_size", d), :i32, "size", key, d) for d in 1:rank]
    shared || push!(dims, Symbol("u.items"))
    A = GPUArray{T,length(dims),region}
    A, Parts(A, Any[_uniform!(u, string(name, "_at"), :i32, "at", key, region), Parts(NTuple{length(dims),Int}, dims)])
end
# The size of an array, which the shader's names have: the last part of its value.
_first_dims(a::Parts) = last(a.parts)
function _port!(u::Uniforms, ports, key, @nospecialize(T), region, shared)
    if T <: Union{Tuple,NamedTuple}
        parts = [_port!(u, ports, string(key, ".", k), fieldtype(T, k), region, shared) for k in fieldnames(T)]
        P = T <: Tuple ? Tuple{first.(parts)...} : NamedTuple{fieldnames(T),Tuple{first.(parts)...}}
        return P, Parts(P, Any[last.(parts)...])
    elseif T <: _ListOfVectors
        region === :results && _refuse("the result `", key, "` is a list of vectors, and a shader needs the size of a result before it runs. ",
            "Return the vectors joined, `reduce(vcat, ", key, ")`, and their lengths beside them, `length.(", key, ")`")
        return _list_port!(u, ports, key, T, shared)
    elseif region === :results && T <: AbstractArray && !(T <: Array)
        _refuse("the result `", key, "` is a `", T, "`, which has no entries of its own. Write `copy(...)` or `collect(...)` around it")
    elseif T <: Array
        A, value = _region_value!(u, ports, key, eltype(T), ndims(T), region, shared)
        shared || return A, value
        S = ProceduresDevice.Shared{A}
        return S, Parts(S, Any[value])
    elseif shared
        _is_scalar(T) || _refuse("the input `", key, "` of the type `", T, "`")
        T === Bool || return T, _uniform!(u, _plain(key), _scalar(T), "value", key, (T === Float32 ? ("Float32",) : ())...)
        # WGSL has no `bool` in a buffer.
        flag = Symbol("given_", length(u.before) + 1)
        push!(u.before, Assign(flag, _op(:!=, _uniform!(u, _plain(key), :i32, "value", key), 0)))
        u.types[flag] = :bool
        return T, flag
    end
    _region_value!(u, ports, key, T, 0, region, false)
end

"""
    wgsl_source(kernel, inputs...; have, want, name = :kernel, options...) -> WGSLSource
    wgsl_source(procedure, inputs...; shared = (), externals = (;), storage, group = 64, pairs = false) -> WGSLSource

A kernel or method that WebGPU runs for many items at once. `inputs` are those of one
item. For a kernel, `have` and `want` choose its inputs and results, as in
[`KernelCallee`](@ref ReactiveKernels.KernelCallee), and the other options are the same. The inputs give the types, and measure the storage an item needs
(`storage`, as from `storage_needed`). They fix no size and no number. An input
named in `shared` is the same for all items.

For a positional call of a named function without a matching `@traceable`
method, a package can supply its body through `register_source_provider!`.
The provider gets the inferred Julia argument types. A body without keyword
formals uses the same storage for its arrays as an `@traceable` body.

The JavaScript module exports `prepare(device)`, which gives a runner:
`run({ items, inputs, sizes, storage })` takes typed arrays by name, with the
items as the last axis, and gives the results by name and `failures`, 0 for an
item that succeeded. `sizes` gives the size of one item's array for each input
or result that is one, unless it is as in `inputs` here.
`keep(inputs)` names inputs that stay on the device, so that later runs need not
give them. With `results`, a run reads back only those named, with an `AbortSignal`
as `signal` it can be stopped, and `milliseconds` is about how long the device
computes without a pause. `leave` names results that stay on the device: the
runner of another module on the same device takes them as inputs, in the order of a
Julia array with the items as its last axis, and `destroy()` of each gives its memory
back. `release()` gives back the device's memory that the runner holds.

WGSL has numbers of 32 bits. `Float64` and `Int` are computed as those, with
their rounding and their range. A whole number that leaves the range wraps, with
no failure. A driver may ignore infinities and NaN.

With `pairs = true` each `Float64` is computed as the sum of two 32-bit numbers, which
have about 14 digits together. Inputs give them as a `Float64Array` or an ordinary
array; results still have 32 bits. The shader takes longer to run and to compile.
[`wgsl_precision`](@ref ReactiveKernels.wgsl_precision) tells what a kernel needs.
"""
wgsl_source

function Emission.emission(::WGSLTarget, ::typeof(wgsl_source), p::Procedure, inputs...; shared = (), externals::NamedTuple = NamedTuple(), group::Integer = 64,
                     storage = nothing, pairs::Bool = false)
    _check_inputs(p, inputs, shared)
    callees = _device_source_callees(p, externals)
    if storage === nothing
        examples = map((n, x) -> n in shared ? _for_all(x) : x, Tuple(p.inputs), inputs)
        storage = _measured(() -> ProceduresDevice._storage_needed(p, examples, callees, externals))
    end
    code, u, ports, held = _one_item(p, inputs, shared, callees; pairs)
    simplify!(code)
    # Such a shader would only give failures.
    if !any(b -> any(_stores_result, b.code), code.blocks)
        _refuse_hidden(code.code, pairs ? PAIR_METHODS : METHODS)
        _refuse("`", p.name, "` never gets to its results: as Julia's compiler sees it, a step ",
            "throws for all arguments of these types, for example a call that has no method for them")
    end
    entries = Dict{Type,Int}(storage)
    stores = [string("{ type: ", repr(string(T)), ", class: ", repr(string(class)), ", entries: ", entries[T], " }") for (T, class) in held]
    WGSLSource(_shader(p, item_text(code), u, ports, length(held) + 1, group),
        _layout(p, u, ports, stores, Iterators.flatten((zip(p.inputs, inputs), _results(p, inputs, externals)))),
        string(_RUNNER, _LISTS))
end

# What all items share is read where it is, and takes none of an item's storage.
_for_all(x) = x
_for_all(x::AbstractArray) = ProceduresDevice.Shared(x)
_for_all(x::Union{Tuple,NamedTuple}) = map(_for_all, x)

_stores_result(s) = s.target === nothing && s.value.args[1] === :store && first(s.value.args[2]) === :results

function _check_inputs(p, inputs, shared)
    names = collect(Symbol, p.inputs)
    length(names) == length(inputs) || throw(ProcedureError("`", p.name, "` takes ", length(names), " inputs, not ", length(inputs)))
    unknown = setdiff(shared, names)
    isempty(unknown) || throw(ProcedureError("`", p.name, "` has no input `", first(unknown), "`"))
    foreach((n, x) -> _check_input(string(n), typeof(x), n in shared), names, inputs)
end

# The code of one item, the numbers and the arrays it reads and writes, and the
# element types of its storage with their classes.
function _one_item(p::Procedure, inputs::Tuple, shared, callees; pairs = false)
    types = Dict{Symbol,Any}(v.name => v.type for v in p.variables)
    u, ports = Uniforms(), Port[]
    _uniform!(u, "items", :i32, "items")
    buffers, held = _storage_values(p, u)
    given = [_port!(u, ports, string(n), typeof(x), :inputs, n in shared) for (n, x) in zip(p.inputs, inputs)]
    made = [_port!(u, ports, string(n), types[n], :results, false) for n in p.outputs]
    _item_code(p, u, buffers, given, made, callees; pairs), u, ports, held
end

# The storage of all items as the shader sees it.
function _storage_values(p, u)
    held = Pair{Type,Symbol}[]
    buffers = map(ProceduresDevice.storage_types(p)) do T
        A = GPUArray{T,1,:storage}
        class = _scalar(T) === :bool ? :i32 : _scalar(T)
        class in (:f32, :i32) || _refuse("an array of `", T, "`")
        push!(held, T => class)
        A, Parts(A, Any[_uniform!(u, string("storage_", T, "_at"), :i32, "storage_at", T),
            Parts(Tuple{Int}, Any[_uniform!(u, string("storage_", T, "_size"), :i32, "storage_size", T)])])
    end
    buffers, held
end
# The storage as a run on the processor finds it. A function that has no method for an array
# of an item's storage, in whatever it is wrapped, is refused here.
_measured(run) = try run() catch e
    e isa MethodError && e.args isa Tuple && any(x -> ProceduresDevice._has_arena(typeof(x)), e.args) || rethrow()
    types = Any[Core.Typeof(x) for x in e.args]
    _refuse_julias(string("`", _name_of_callee(e.f, types), "` has no method for arguments of the types ", join(map(_julia_type, types), ", "), " that hold one of an item's"))
end
# What needs Julia's own arrays, as the reading of a kernel or the types of a call show.
_or_refuse(print) = try print() catch e; why = ProceduresDevice._why_julias(e); why === nothing ? rethrow() : _refuse_julias(why) end
_refuse_julias(why::String) = _refuse(_why_not_julias(why))
_why_not_julias(why) = string("one of Julia's own arrays, which this code needs: ", why, ". An array in an item's storage is an `AbstractVector` and no `Vector`")
_refuse_julias(callee) = ProceduresDevice._first_within(c -> c isa ProceduresDevice.OnJulias ? _refuse_julias(c.why) : nothing, callee)
# The code of one item. Each of `buffers`, `given` and `made` is a type and a value.
function _item_code(p, u, buffers, given, made, callees; pairs = false)
    together(parts) = (P = Tuple{first.(parts)...}; (P, Parts(P, Any[last.(parts)...])))
    foreach(_refuse_julias, callees)
    f = ProceduresDevice.compiled(ProceduresDevice.device_function(p))
    arguments = Any[(typeof(f), Known(f)), (typeof(callees), _known(callees)), together(buffers), (Int, :slot),
        (Int, Symbol("u.items")), together(made), together(given)]
    code = _or_refuse() do
        item_blocks(item, Any[first(a) for a in arguments], Any[last(a) for a in arguments], merge(u.types, Dict(:slot => :i32)), u.before;
            methods = pairs ? PAIR_METHODS : METHODS)
    end
    pairs && _in_pairs!(code, u)
    code
end
# The numbers as pairs, and the uniforms that say where the second parts are.
function _in_pairs!(code::Item, u::Uniforms)
    # What literals give is worked out in 64 bits first.
    simplify!(code; in_place = false)
    low = Dict{Symbol,Symbol}()
    uniform!(name, type, origin...) = (symbol = _uniform!(u, name, type, origin...); code.types[symbol] = type; symbol)
    # A `Float32` has no second part, whatever a page gives.
    for (name, (kind, key)) in [(n, o) for (n, o) in zip(u.names, u.origins) if first(o) == "value" && length(o) == 2 && u.types[Symbol("u.", n)] === :f32]
        low[Symbol("u.", name)] = uniform!(string(name, "_low"), :f32, "value_low", key)
    end
    for region in (:inputs, :results, :storage)
        any(b -> any(s -> _loads(s.value, region), b.code) || b.last isa Branch && _loads(b.last.condition, region), code.blocks) || continue
        low[region] = uniform!(string(region, "_low"), :i32, "low", region)
    end
    in_pairs!(code, low)
end

# The results of the example, by name: the sizes of those that are arrays.
function _results(p, inputs, externals)
    any(n -> _has_array(p, n), p.outputs) || return ()
    results = Procedures.interpret(p, map(deepcopy, inputs)...; externals)
    zip(p.outputs, length(p.outputs) == 1 ? (results,) : Tuple(results))
end
_has_array(p, name) = (T = only(v.type for v in p.variables if v.name === name); !_is_scalar(T))

# The constant by which a draw's block is known in the text.
const _PARITY = string(0x1BD11BDA % Int, "u")
const _RANDOM123_NOTICE = """
/* RK_WGSL_THIRD_PARTY_NOTICE
The rounds of Threefry2x32 below are generated from Random123.jl.
Copyright (c) 2021: JuliaRandom

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
"""
const _REGIONS = [(r, c) for r in (:inputs, :results, :storage) for c in (:f32, :i32)]
function _shader(p, body, u, ports, counters, group)
    io, functions = IOBuffer(), pair_functions(body)
    println(io, "// Generated by ReactiveKernels.wgsl_source from `", p.name, "`.")
    occursin(_PARITY, body) && print(io, _RANDOM123_NOTICE)
    println(io, "struct Uniforms {\n", join(("  $(n): $(u.types[Symbol("u.", n)]),\n" for n in u.names)), "}")
    println(io, "@group(0) @binding(0) var<uniform> u: Uniforms;")
    for (k, (region, class)) in enumerate(_REGIONS)
        occursin(string(region, "_", class, "["), body) || region === :results && class === :i32 || continue
        println(io, "@group(0) @binding(", k, ") var<storage, ", region === :inputs ? "read" : "read_write", "> ",
            region, "_", class, ": array<", class, ">;")
    end
    println(io, "var<private> counters: array<i32, ", counters, ">;")
    occursin("special(", functions * body) &&
        println(io, "var<private> bits: u32;\n// An infinity or NaN, which WGSL lets no constant be.\nfn special(x: u32) -> f32 {\n  bits = x;\n  return bitcast<f32>(bits);\n}")
    # By the bits: a compiler of WGSL may take it that no number is infinite or NaN.
    occursin("is_nan(", functions * body) && println(io, "fn is_nan(x: f32) -> bool {\n  return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;\n}")
    occursin("is_inf(", functions * body) && println(io, "fn is_inf(x: f32) -> bool {\n  return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u;\n}")
    # No compiler knows that the number of items is not negative.
    occursin("kept(", functions * body) && println(io, "fn kept(x: f32) -> f32 {\n  return bitcast<f32>(bitcast<u32>(x) ^ (bitcast<u32>(u.items) >> 31u));\n}")
    print(io, functions, body)
    println(io, "@compute @workgroup_size(", group, ")\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {")
    println(io, "  let slot = i32(id.x + id.y * ", group, "u * 65535u) + 1i;")
    # An array that found no storage is what the caller can do something about, whatever
    # the step says that it was in. And where Julia throws only because something failed
    # before, the item's number is that of what failed first.
    println(io, "  if (slot <= u.items) {\n    let number = item(slot);\n    let first = counters[0];\n    results_i32[slot - 1i] = select(number, first, first == ",
        ProceduresDevice.OUT_OF_STORAGE, "i || (first != 0i && number == ", THREW, "i));\n  }\n}")
    String(take!(io))
end
function _layout(p, u, ports, stores, examples)
    sizes, lists = String[], String[]
    note(key, x) = x isa _ListOfVectors ? push!(lists, _list_layout(ports, key, x)) :
        x isa AbstractArray && ProceduresDevice._is_record(eltype(x)) ? foreach(k -> note(string(key, ".", k), map(r -> getfield(r, k), x)), filter(k -> !Base.issingletontype(fieldtype(eltype(x), k)), collect(Any, fieldnames(eltype(x))))) :
        x isa AbstractArray ? push!(sizes, string(repr(key), ": [", join(size(x), ", "), "]")) :
        x isa Union{Tuple,NamedTuple} ? foreach(k -> note(string(key, ".", k), x[k]), keys(x)) : nothing
    foreach(((n, x),) -> note(string(n), x), examples)
    port(q) = string("{ key: ", repr(q.key), ", region: ", repr(string(q.region)), ", type: ", repr(string(q.class)),
        ", rank: ", q.rank, ", shared: ", q.shared, " }")
    string("{\n  name: ", repr(string(p.name)), ",\n  uniforms: [", join((string("{ type: ", repr(string(u.types[Symbol("u.", n)])),
        ", from: [", join(map(repr, o), ", "), "] }") for (n, o) in zip(u.names, u.origins)), ", "), "],\n  ports: [", join(map(port, ports), ", "),
        "],\n  storage: [", join(stores, ", "), "],\n  sizes: { ", join(sizes, ", "), " },\n  lists: [", join(lists, ", "), "],\n}")
end

const _RUNNER = raw"""
const REGIONS = ["inputs_f32", "inputs_i32", "results_f32", "results_i32", "storage_f32", "storage_i32"];
const ARRAYS = { f32: Float32Array, i32: Int32Array, u32: Uint32Array };
// A shader that computes with pairs of 32-bit numbers has the second ones after the
// first in a region: `halves` are 2. The second is what the first leaves of a number.
const halves = (name) => LAYOUT.uniforms.some(({ from: [kind, key] }) => kind === "low" && name === key + "_f32") ? 2 : 1;
const low = (x) => Number.isFinite(Math.fround(x)) ? x - Math.fround(x) : 0;
const GROUP = Number(/@workgroup_size\((\d+)\)/.exec(SHADER)[1]);
// The items of a first portion, and the milliseconds that no portion is meant to
// take: Windows takes the device away from a shader that computes for two seconds.
const FIRST = 512, LONGEST = 1500;
// The bytes up to which buffers are made before it is certain that they are needed.
const LITTLE = 2 ** 26;
// An input and a result may have the same name: `id` tells them apart.
const PORTS = LAYOUT.ports.map((p) => ({ ...p, id: p.region + " " + p.key, name: p.region + "_" + p.type }));
const OWN = new Set(PORTS.filter((p) => p.region === "inputs" && !p.shared).map((p) => p.id));
const RESULTS = PORTS.filter((p) => p.region === "results");
// The inputs by name: arrays, and the numbers that all items share.
const INPUTS = PORTS.filter((p) => p.region === "inputs").concat(
  LAYOUT.uniforms.filter((u) => u.from[0] === "value").map((u) => ({ key: u.from[1], type: u.type, single: true })));

// The shader ready to run on a `GPUDevice`.
export async function prepare(device) {
  device.pushErrorScope("validation");
  const module = device.createShaderModule({ code: SHADER });
  const faults = (await module.getCompilationInfo()).messages.filter((m) => m.type === "error");
  if (faults.length > 0) {
    await device.popErrorScope();
    throw new Error(faults.map((m) => `the shader's line ${m.lineNum}, "${SHADER.split("\n")[m.lineNum - 1].trim()}": ${m.message}`).join("\n"));
  }
  const used = REGIONS.map((name, k) => [name, k + 1]).filter(([name]) => SHADER.includes("> " + name + ":"));
  const entries = [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } }].concat(
    used.map(([name, binding]) => ({ binding, visibility: GPUShaderStage.COMPUTE,
      buffer: { type: name.startsWith("inputs") ? "read-only-storage" : "storage" } })));
  const layout = device.createBindGroupLayout({ entries });
  const compiled = device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: "main" } })
    .then((pipeline) => { runner.pipeline = pipeline; }, (fault) => fault);
  // `kept` has the inputs that stay, `buffers` the device's memory by name,
  // `held` which kept inputs stand in it, and `pace` the time that items took.
  const runner = { device, layout, used, kept: {}, buffers: {}, held: {}, pace: {}, pipeline: undefined, lost: undefined };
  device.lost?.then((info) => { runner.lost = info; });
  // While the browser compiles, there is time for the buffers of a first portion.
  const length = Object.fromEntries(PORTS.map((p) => [p.id, (LAYOUT.sizes[p.key] ?? []).reduce((a, b) => a * b, 1)]));
  const { bytes } = places(length, Object.fromEntries(LAYOUT.storage.map((s) => [s.type, s.entries])), FIRST, FIRST);
  const refused = total(bytes) > LITTLE / 4 ? [] : faultsOf(device, () => {
    buffer(runner, "uniforms", 4 * LAYOUT.uniforms.length + 16);
    for (const [name] of used) buffer(runner, name.startsWith("inputs") ? name + " 0" : name, name.startsWith("inputs") ? 2 ** 20 : bytes[name]);
    for (const name of ["results_f32", "results_i32"]) buffer(runner, `read ${name} 0`, bytes[name]);
  });
  const failed = await compiled;
  if ((await Promise.all(refused)).some((e) => e)) release(runner);
  const wrong = (await device.popErrorScope()) ?? failed;
  if (wrong) {
    release(runner);
    throw new Error(wrong.message);
  }
  // The runs share the buffers: one after the other, and the first at once.
  let last;
  const turn = (f) => {
    const mine = last ? last.then(f) : f();
    const ended = mine.then(() => {}, () => {}).then(() => { if (last === ended) last = undefined; });
    last = ended;
    return mine;
  };
  return {
    keep: (inputs) => keep(runner, inputs),
    run: async (given) => {
      const work = plan(runner, given, last !== undefined);
      return turn(() => run(runner, work));
    },
    release: () => turn(async () => release(runner)),
  };
}

// The inputs that later runs take from the device, unless they give their own.
function keep({ kept }, inputs) {
  const flat = flatLists(inputs);
  const now = INPUTS.map((p) => [p, flat[p.key] ?? find(inputs, p.key)]).filter(([, x]) => x !== undefined).map(([p, x]) => [p.key, taken(p, x, true)]);
  for (const name of Object.keys(inputs)) if (!now.some(([key]) => within(key, name))) throw new Error(`there is no input "${name}"`);
  for (const [key, x] of now) kept[key] = x;
}
const within = (key, name) => key === name || key.startsWith(name + ".") || key.startsWith(name + " ");
// A shared number, or `{ array }`: a new object for each array that is given, with
// the second numbers as `lows` where the shader computes with pairs.
function taken({ key, type, single }, x, copied) {
  if (single) {
    if (typeof x !== "number" && typeof x !== "boolean") throw new Error(`"${key}" is one number for all items`);
    return Number(x);
  }
  if (typeof x !== "object") throw new Error(`"${key}" is one ${typeof x}, and an array of numbers is needed`);
  if (onDevice(x)) {
    if (x.type !== type) throw new Error(`"${key}" has the type ${type}, and the result that a run left on the device has the type ${x.type}`);
    return { array: x };
  }
  const now = { array: x instanceof ARRAYS[type] && !copied ? x : new ARRAYS[type](x) };
  if (halves("inputs_" + type) === 2) {
    now.lows = new Float32Array(now.array.length);
    if (!(x instanceof Float32Array)) for (let k = 0; k < x.length; k++) now.lows[k] = low(x[k]);
  }
  return now;
}

// A result that a run left on the device for others to read: `buffer` holds `length`
// numbers. It belongs to who asked for it, and no later run changes it. It is a plain
// object, because the module that takes it is another one than the module that made it.
const onDevice = (x) => x !== null && "buffer" in x && !ArrayBuffer.isView(x);
function leftOn(device, type, length) {
  const buffer = device.createBuffer({ size: Math.max(16, 4 * length), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  return { device, type, length, buffer, destroy() { this.buffer?.destroy(); this.buffer = undefined; } };
}

// What a run needs to know. One that `waits` for another takes copies of its arrays,
// which the caller may change meanwhile.
function plan({ device, kept }, { items, inputs = {}, sizes = {}, storage = {}, results, leave = [], signal, milliseconds = 50 }, waits) {
  if (!(Number.isInteger(items) && items >= 0)) throw new Error(`"items" is the number of items, not ${items}`);
  if (!(milliseconds >= 0)) throw new Error(`"milliseconds" is a time, not ${milliseconds}`);
  const given = {}, flat = flatLists(inputs);
  for (const p of INPUTS) {
    const x = flat[p.key] ?? find(inputs, p.key);
    given[p.key] = x === undefined ? kept[p.key] : taken(p, x, waits);
    if (given[p.key] === undefined) throw new Error(`the input "${p.key}" is missing`);
  }
  const size = sizesOf(items, given, sizes);
  // The entries that one item has in each buffer, and those that all items share.
  const own = { results_i32: 1 }, shared = {}, length = {};
  const add = (counts, name, n) => { counts[name] = (counts[name] ?? 0) + n; };
  for (const p of PORTS) {
    length[p.id] = p.rank ? size(p.key).reduce((a, b) => a * b, 1) : 1;
    add(p.shared ? shared : own, p.name, length[p.id]);
    if (p.region !== "inputs") continue;
    const n = length[p.id] * (p.shared ? 1 : items), found = given[p.key].array.length;
    if (found !== n) throw new Error(`"${p.key}" has ${found} entries, and ${n} are needed`);
  }
  const entries = Object.fromEntries(LAYOUT.storage.map((s) => [s.type, storage[s.type] ?? s.entries]));
  for (const s of LAYOUT.storage) add(own, "storage_" + s.class, entries[s.type]);
  // As many items as the buffers of the device can hold: their inputs, and the
  // results and storage of those that run at once.
  const room = Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 4);
  const most = (names) => Math.min(items, ...names.filter((name) => own[name]).map((name) => Math.floor((room / halves(name) - (shared[name] ?? 0)) / own[name])));
  const held = most(REGIONS.slice(0, 2)), atOnce = most(REGIONS.slice(2));
  const full = Object.keys(shared).find((name) => shared[name] * halves(name) > room);
  if (full) throw new Error(`what all items share, with the lists of vectors of all items, needs ${shared[full] * halves(full)} entries in one buffer, and a buffer of this device holds ${room}: request a device with a larger maxStorageBufferBindingSize and maxBufferSize, or run fewer items at a time`);
  if (items > 0 && Math.min(held, atOnce) < 1)
    throw new Error("one item needs more than a buffer of this device holds: request a device with a larger maxStorageBufferBindingSize and maxBufferSize");
  for (const name of [...results ?? [], ...leave])
    if (!RESULTS.some((p) => within(p.key, name))) throw new Error(`there is no result "${name}": there are ${RESULTS.map((p) => `"${p.key}"`).join(", ")}`);
  const stay = RESULTS.filter((p) => leave.some((name) => within(p.key, name)));
  const asked = RESULTS.filter((p) => !stay.includes(p) && (!results || results.some((name) => within(p.key, name))));
  const large = stay.find((p) => 4 * length[p.id] * items > device.limits.maxBufferSize);
  if (large) throw new Error(`the result "${large.key}" of all items needs ${4 * length[large.id] * items} bytes in one buffer, and a buffer of this device holds ${device.limits.maxBufferSize}: request a device with a larger maxBufferSize, or run fewer items at a time`);
  const stays = INPUTS.some((p) => !p.single && given[p.key] === kept[p.key]);
  // The runs that this one can take the size of its portions from: the time of an
  // item depends most on sizes, and on whole numbers for all items.
  const like = JSON.stringify([milliseconds, length, entries, INPUTS.filter((p) => p.single && p.type === "i32").map((p) => given[p.key])]);
  return { items, given, size, length, entries, held, atOnce, asked, stay, signal, milliseconds, stays, like };
}

async function run(runner, work) {
  const { items, length, held, atOnce, asked, stay, signal, milliseconds, like } = work, { buffers } = runner;
  go(runner, signal);
  const out = { failures: new Int32Array(items) };
  const results = asked.map((p) => [p, new ARRAYS[p.type](length[p.id] * items)]);
  // The first items show how long they take, unless a run like this one has shown it.
  if (runner.pace.like !== like) runner.pace = { like, start: FIRST, once: 0 };
  const { pace } = runner, portions = [];
  Object.assign(pace, { wish: pace.start, last: undefined, other: undefined, since: 0 });
  let left = [], complete = false, reading;
  const refused = Promise.all(faultsOf(runner.device, () => { left = stay.map((p) => [p, leftOn(runner.device, p.type, length[p.id] * items)]); }));
  try {
    // Two buffers to read from take turns, and the larger one comes first.
    for (let done = 0, turn = buffers["read results_f32 1"]?.size > buffers["read results_f32 0"]?.size ? 1 : 0, now; done < items; done += now, turn = 1 - turn) {
      const wish = Math.max(1, Math.floor(pace.wish / GROUP)) * GROUP;
      now = Math.min(wish, atOnce, items - done, held - done % held);
      const start = performance.now(), { begun, computed, read } = portion(runner, work, done, now, turn, out.failures, results, left);
      await check(runner, `keep the results of ${items} items`, refused);
      await check(runner, `run ${now} items at once`, computed);
      // The time without that for new buffers, and at least a quarter of the whole.
      const end = performance.now(), took = Math.max(end - (await begun), (end - start) / 4, 0.5);
      learn(pace, now, took, milliseconds, now < wish);
      portions.push(pace.last);
      // The results of a portion are read while the next one runs.
      await check(runner, `run ${now} items at once`, reading);
      reading = read;
      if (done + now < items) go(runner, signal);
    }
    await check(runner, `run ${items} items`, reading);
    complete = true;
  } finally {
    if (!complete) for (const [, x] of left) x.destroy();
    if (portions.length > 0) begin(pace, portions, milliseconds);
    await reading;
  }
  for (const [p, array] of [...results, ...left]) place(out, p.key, array);
  return out;
}

// How many items a portion has. It may not take so long that the browser stops it,
// or that the display stands still. `wish` is the size of the next portion, `last`
// and `other` are the last two of clearly different sizes with their times, and
// `since` counts the portions since then.
const apart = (a, b) => a && b && Math.max(a.now, b.now) >= 1.5 * Math.min(a.now, b.now);
function learn(pace, now, took, milliseconds, short) {
  const last = { now, took };
  if (apart(pace.last, last)) [pace.other, pace.since] = [pace.last, 0];
  pace.last = last;
  pace.since += 1;
  // What was true of other items may have changed: look again after eight portions.
  const next = following(last, apart(pace.other, last) ? pace.other : undefined, pace.since >= 8, milliseconds);
  // A portion shorter than wished, because no more items were left or fitted, says
  // little against the wish if it went well.
  pace.wish = short && took <= milliseconds ? Math.max(next, Math.min(pace.wish, 5 * milliseconds / took * now)) : next;
}
function following(last, other, again, milliseconds) {
  // `k` times the items take at most `k` times as long, if they are alike.
  const safe = Math.min(milliseconds / last.took, 8) * last.now;
  if (last.took < milliseconds / 2) return safe;
  // Where one item alone takes that long, few items take as long as many, up to as many
  // as the device computes at once, and smaller portions only waste time. A portion of
  // another size shows whether it is so, unless its items were of another kind.
  const { few, many, each, once } = other ? parts(last, other) : {}, alike = other && many.took >= 0.7 * few.took;
  if (!alike || again) {
    if (last.now > GROUP) return Math.min(safe, last.now / 2);
    if (!alike || 2 * last.took <= LONGEST) return 2 * last.now;
  }
  if (2 * once <= few.took) return safe;
  // The items of the two may differ, so the next one has at most twice as many as the last.
  return Math.min(2 * last.now, (longest(once, milliseconds) - once) / each);
}
// The time that two portions share, however many items they have, and that of each item.
function parts(a, b) {
  const [few, many] = a.now < b.now ? [a, b] : [b, a], each = Math.max(0, (many.took - few.took) / (many.now - few.now));
  return { few, many, each, once: Math.max(0, many.took - each * many.now) };
}
// How long a portion may take where one item alone takes `once`.
const longest = (once, milliseconds) => Math.max(milliseconds, Math.min(2 * once, LONGEST), 1.1 * once);
// The next run like this one starts with as many items as the first portions of this
// one show to be right: together they take at most as long as each did, less what they
// share. That holds for as many items as the device computes at once, so the start is
// no larger than one of these portions, or than two if the whole run was short. A
// portion that took less than what they share has items of another kind.
function begin(pace, portions, milliseconds) {
  const [{ now, took: first }] = portions, before = longest(pace.once, milliseconds);
  // A run of a few items that took as long as expected says nothing about many.
  if (portions.length === 1 && now < pace.start && first <= 1.5 * (pace.once + (before - pace.once) * now / pace.start)) return;
  const shared = portions.slice(1).flatMap((p, k) => apart(portions[k], p) ? [parts(portions[k], p).once] : []).sort((a, b) => a - b);
  if (shared.length > 0) pace.once = shared[Math.floor(shared.length / 2)];
  const limit = longest(pace.once, milliseconds);
  let items = 0, took = 0, largest = { now: 0, took: 0 };
  for (const p of portions) {
    const other = p.took < 0.7 * pace.once, more = items ? Math.max(0, p.took - pace.once) : p.took;
    if (other || took + more > limit) {
      const part = other ? 0 : p.now * (limit - took) / more;
      pace.start = Math.min(items + part, Math.max(largest.now, part));
      return;
    }
    items += p.now;
    took += more;
    if (p.now > largest.now) largest = p;
  }
  pace.start = Math.min(items * Math.min(limit / took, 8), 2 * largest.took <= Math.max(LONGEST, milliseconds) ? 2 * largest.now : largest.now);
}

// Throws when a run must not start or go on. One that is complete counts.
function go({ lost }, signal) {
  if (lost) throw Object.assign(new Error(`the device was lost${lost.message ? ` (${lost.message})` : ""}: request an adapter and a device again, and call "prepare" with it`),
    { name: "DeviceLostError", cause: lost });
  signal?.throwIfAborted();
}
// Throws what the device found wrong, once it is known.
async function check(runner, what, faults) {
  const fault = (await faults)?.find((e) => e);
  if (!fault) return;
  release(runner);
  // A lost device ends what waits for it before it says that it is lost.
  await Promise.race([runner.device.lost, new Promise((ok) => setTimeout(ok, 200))]);
  go(runner);
  throw new Error(`the device did not ${what}: ${fault.message || "it is out of memory"}`);
}

// Starts the items `done`, …, `done + now - 1`. `begun` is the time when the device
// has the inputs, `computed` and `read` are the faults up to when it has computed
// the items, and up to when they are in the results.
function portion(runner, work, done, now, turn, failures, results, left) {
  const { device, used } = runner, { items, given, length, entries, held, atOnce, stays } = work;
  // The inputs of a buffer full of items, and the results and storage of these.
  const from = done - done % held, count = Math.min(held, items - from), number = stays ? from / held : 0;
  const { at, bytes } = places(length, entries, count, now);
  const words = new DataView(new ArrayBuffer(Math.ceil(LAYOUT.uniforms.length / 4) * 16));
  LAYOUT.uniforms.forEach(({ type, from: [kind, key, ...more] }, k) => {
    const id = more.at(-1) + " " + key;
    const x = kind === "items" ? now : kind === "size" ? work.size(key)[more[0] - 1] : kind === "storage_at" ? at["storage " + key] :
      kind === "storage_size" ? entries[key] * now : kind === "value" ? given[key] :
      kind === "value_low" ? low(given[key]) : kind === "low" ? at["low " + key] : at[id] + (OWN.has(id) ? (done - from) * length[id] : 0);
    if (type === "f32") words.setFloat32(4 * k, x, true); else words.setInt32(4 * k, x, true);
  });
  // What is read back, one after the other in a buffer for each type of number.
  const read = {}, copies = {};
  const pieces = [{ id: "failures", type: "i32", name: "results_i32", n: 1, into: failures }].concat(results.map(([p, into]) => ({ ...p, n: length[p.id], into })))
    .filter((r) => r.n > 0 && used.some(([name]) => name === r.name));
  for (const r of pieces) {
    r.to = read[r.name] ?? 0;
    read[r.name] = r.to + 4 * r.n * now;
  }
  const names = Object.keys(read);
  let begun, computed, mapped;
  const refused = faultsOf(device, () => {
    const made = Object.fromEntries(used.map(([name]) => [name, buffer(runner, name.startsWith("inputs") ? `${name} ${number}` : name, bytes[name])]));
    const uniforms = buffer(runner, "uniforms", words.byteLength);
    for (const name of names) copies[name] = buffer(runner, `read ${name} ${turn}`, read[name]);
    if (done === from) send(runner, work, from, count, at, number);
    device.queue.writeBuffer(uniforms, 0, words.buffer);
    // An item that fails leaves zeros, and not the numbers of an earlier run.
    const before = device.createCommandEncoder();
    for (const [name] of used) if (name.startsWith("results")) before.clearBuffer(made[name], 0, bytes[name]);
    device.queue.submit([before.finish()]);
    begun = device.queue.onSubmittedWorkDone().then(() => performance.now(), () => 0);
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(runner.pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: runner.layout, entries: [{ binding: 0, resource: { buffer: uniforms } }].concat(
      used.map(([name, binding]) => ({ binding, resource: { buffer: made[name], size: bytes[name] } }))) }));
    const groups = Math.ceil(now / GROUP), wide = 65535;
    pass.dispatchWorkgroups(Math.min(groups, wide), Math.ceil(groups / wide));
    pass.end();
    for (const r of pieces) encoder.copyBufferToBuffer(made[r.name], 4 * at[r.id], copies[r.name], r.to, 4 * r.n * now);
    // What stays has the items one after the other too, whatever the portions are.
    for (const [p, { buffer: to }] of left) if (made[p.name]) encoder.copyBufferToBuffer(made[p.name], 4 * at[p.id], to, 4 * length[p.id] * done, 4 * length[p.id] * now);
    device.queue.submit([encoder.finish()]);
    computed = device.queue.onSubmittedWorkDone();
    mapped = names.map((name) => copies[name].mapAsync(GPUMapMode.READ, 0, read[name]));
    // A large buffer takes longer to make than a few items to compute: those for all
    // items are made meanwhile, if they are not too large to be there in vain.
    const whole = places(length, entries, 0, Math.min(items, atOnce)).bytes;
    if (done === 0 && now < items && total(whole) <= LITTLE) {
      for (const [name] of used) if (!name.startsWith("inputs")) buffer(runner, name, whole[name]);
      for (const name of names) buffer(runner, `read ${name} ${1 - turn}`, read[name] / now * Math.min(items, atOnce));
    }
  });
  const faults = (promises) => Promise.all(promises).catch((e) => [e]);
  return { begun, computed: faults([...refused, computed]), read: faults([Promise.all(mapped).then(() => {
    const ranges = Object.fromEntries(names.map((name) => [name, copies[name].getMappedRange(0, read[name])]));
    for (const r of pieces) r.into.set(new ARRAYS[r.type](ranges[r.name], r.to, r.n * now), done * r.n);
    for (const name of names) copies[name].unmap();
  })]) };
}

// What the device finds wrong with what `f` asks of it. That it is out of memory it
// says only to one that asks.
function faultsOf(device, f) {
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let found;
  try {
    f();
  } finally {
    found = [device.popErrorScope(), device.popErrorScope()].map((fault) => fault.catch(() => null));
  }
  return found;
}

// Where the inputs of `count` items and the results and storage of `now` stand: `at`
// in numbers from the start of their buffer, which has so many `bytes`. The second
// numbers of pairs are `at["low inputs"]` after the first ones.
function places(length, entries, count, now) {
  const at = {}, bytes = Object.fromEntries(REGIONS.map((name) => [name, 0]));
  const put = (name, id, n) => { at[id] = bytes[name] / 4; bytes[name] += 4 * n; };
  put("results_i32", "failures", now);
  for (const p of PORTS) put(p.name, p.id, length[p.id] * (p.shared ? 1 : p.region === "inputs" ? count : now));
  for (const s of LAYOUT.storage) put("storage_" + s.class, "storage " + s.type, entries[s.type] * now);
  for (const name of REGIONS) {
    if (halves(name) === 2) at["low " + name.split("_")[0]] = bytes[name] / 4;
    bytes[name] = Math.max(16, bytes[name] * halves(name));
  }
  return { at, bytes };
}
const total = (bytes) => Object.values(bytes).reduce((a, b) => a + b, 0);

// Writes the inputs of `count` items, except what stands there from an earlier run.
function send({ device, buffers, held, kept }, { given, length }, from, count, at, number) {
  for (const p of INPUTS) {
    const name = `${p.name} ${number}`, n = length[p.id], x = given[p.key];
    if (p.single || !buffers[name]) continue;
    const now = { x, at: at[p.id], from: p.shared ? 0 : n * from, n: p.shared ? n : n * count, low: halves(p.name) === 2 && at["low inputs"] }, left = onDevice(x.array);
    if (left && !x.array.buffer) throw new Error(`"${p.key}" is a result whose memory "destroy" has given back`);
    if (left && x.array.device !== device) throw new Error(`"${p.key}" is a result on another device: both shaders need the same one`);
    const there = held[name], old = there[p.key];
    if (old && Object.keys(now).every((k) => old[k] === now[k])) continue;
    for (const [key, h] of Object.entries(there))
      if (key === p.key || h.at < now.at + now.n && now.at < h.at + h.n) delete there[key];
    if (kept[p.key] === x) there[p.key] = now;
    if (left) {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(x.array.buffer, 4 * now.from, buffers[name], 4 * now.at, 4 * now.n);
      // Such a result has 32 bits, also where this shader computes with pairs.
      if (now.low) encoder.clearBuffer(buffers[name], 4 * (now.at + now.low), 4 * now.n);
      device.queue.submit([encoder.finish()]);
      continue;
    }
    device.queue.writeBuffer(buffers[name], 4 * now.at, x.array, now.from, now.n);
    if (x.lows) device.queue.writeBuffer(buffers[name], 4 * (now.at + now.low), x.lows, now.from, now.n);
  }
}

// The buffer of this name, a new one where the old one is too small.
function buffer({ device, buffers, held }, name, bytes) {
  if (buffers[name]?.size >= bytes) return buffers[name];
  buffers[name]?.destroy();
  delete buffers[name];
  held[name] = {};
  const { STORAGE, UNIFORM, MAP_READ, COPY_SRC, COPY_DST } = GPUBufferUsage;
  const usage = name === "uniforms" ? UNIFORM : name.startsWith("read") ? MAP_READ : name.startsWith("results") ? STORAGE | COPY_SRC : STORAGE;
  return (buffers[name] = device.createBuffer({ size: Math.max(16, bytes), usage: usage | COPY_DST }));
}
function release(runner) {
  for (const b of Object.values(runner.buffers)) b.destroy();
  runner.buffers = {};
  runner.held = {};
}

// The size of one item's array: as given, as the length of a vector's input
// shows, or as in the example that the shader was generated from.
function sizesOf(items, given, sizes) {
  const all = {};
  let asInExample = likeExample(given);
  for (const p of PORTS) {
    if (p.region !== "inputs" || !p.rank) continue;
    if (p.key.includes(" ")) {
      all[p.key] = [given[p.key].array.length];
      continue;
    }
    const n = p.rank === 1 ? given[p.key].array.length / (p.shared ? 1 : items) : undefined;
    all[p.key] = sizes[p.key] ?? (Number.isInteger(n) ? [n] : LAYOUT.sizes[p.key]);
    asInExample &&= String(all[p.key]) === String(LAYOUT.sizes[p.key]);
  }
  return (key) => {
    const s = all[key] ?? sizes[key] ?? (asInExample ? LAYOUT.sizes[key] : undefined);
    if (!s) throw new Error(`"sizes" lacks "${key}": the size of one item's result, for inputs of other sizes than in the example`);
    return s;
  };
}
// The entries of a tuple have numbers for names, from 1 on: they make an array.
function find(inputs, key) {
  return key.split(".").reduce((x, k) => (Array.isArray(x) ? x[Number(k) - 1] : x?.[k]), inputs);
}
function place(out, key, value) {
  const path = key.split(".").map((k) => (/^\d+$/.test(k) ? Number(k) - 1 : k));
  path.slice(0, -1).reduce((x, k, i) => (x[k] ??= typeof path[i + 1] === "number" ? [] : {}), out)[path.at(-1)] = value;
}
"""
