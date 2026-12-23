# A whole shader, and the JavaScript module that runs it.

"""
    WGSLSource

What [`wgsl_source`](@ref) returns. `source.shader` is the WGSL text and
`string(source)` the JavaScript module that holds it.
"""
struct WGSLSource
    shader::String
    layout::String
end
Base.show(io::IO, s::WGSLSource) = print(io, "WGSLSource(", count(==('\n'), s.shader), " lines of WGSL)")
Base.print(io::IO, s::WGSLSource) =
    print(io, "const SHADER = `", _in_backticks(s.shader), "`;\nconst LAYOUT = ", s.layout, ";\n", _RUNNER)
# Text as it stands between the backticks of a JavaScript string.
_in_backticks(text) = replace(text, '\\' => "\\\\", '`' => "\\`", '$' => "\\\$")

# The shader's inputs that are single numbers: a uniform buffer of 32-bit words.
# `origin` says in JavaScript's terms where each comes from.
struct Uniforms
    names::Vector{Symbol}
    types::Dict{Symbol,Symbol}
    origins::Vector{String}
    # What the item works out of them first.
    before::Vector{Assign}
end
Uniforms() = Uniforms(Symbol[], Dict{Symbol,Symbol}(), String[], Assign[])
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
    push!(u.origins, string("[", join((o isa Integer ? string(o) : repr(string(o)) for o in origin), ", "), "]"))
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
    A, Parts(A, Any[_uniform!(u, string(name, "_at"), :i32, "at", key), Parts(NTuple{length(dims),Int}, dims)])
end
# The size of an array, which the shader's names have: the last part of its value.
_first_dims(a::Parts) = last(a.parts)
function _port!(u::Uniforms, ports, key, @nospecialize(T), region, shared)
    if T <: Union{Tuple,NamedTuple}
        parts = [_port!(u, ports, string(key, ".", k), fieldtype(T, k), region, shared) for k in fieldnames(T)]
        P = T <: Tuple ? Tuple{first.(parts)...} : NamedTuple{fieldnames(T),Tuple{first.(parts)...}}
        return P, Parts(P, Any[last.(parts)...])
    elseif T <: Array
        A, value = _region_value!(u, ports, key, eltype(T), ndims(T), region, shared)
        shared || return A, value
        S = ProceduresDevice.Shared{A}
        return S, Parts(S, Any[value])
    elseif shared
        _is_scalar(T) || _refuse("the input `", key, "` of the type `", T, "`")
        T === Bool || return T, _uniform!(u, _plain(key), _scalar(T), "value", key)
        # WGSL has no `bool` in a buffer.
        flag = Symbol("given_", length(u.before) + 1)
        push!(u.before, Assign(flag, _op(:!=, _uniform!(u, _plain(key), :i32, "value", key), 0)))
        u.types[flag] = :bool
        return T, flag
    end
    _region_value!(u, ports, key, T, 0, region, false)
end

"""
    wgsl_source(procedure, inputs...; shared = (), externals = (;), storage, group = 64) -> WGSLSource

A method that WebGPU runs for many items at once. `inputs` are those of one
item: they give the types, and measure the storage an item needs
(`storage`, as from `storage_needed`). They fix no size and no number. An input
named in `shared` is the same for all items.

The JavaScript module exports `prepare(device)`, which gives a runner:
`run({ items, inputs, sizes, storage })` takes typed arrays by name, with the
items as the last axis, and gives the results by name and `failures`, 0 for an
item that succeeded. `sizes` gives the size of one item's array for each input
or result that is one, unless it is as in `inputs` here.

WGSL has numbers of 32 bits. `Float64` and `Int` are computed as those, with
their rounding and their range. A whole number that leaves the range wraps, with
no failure. A driver may ignore infinities and NaN.
"""
function wgsl_source(p::Procedure, inputs...; shared = (), externals::NamedTuple = NamedTuple(), group::Integer = 64,
                     storage = ProceduresDevice.storage_needed(p, inputs...; externals))
    names = collect(Symbol, p.inputs)
    length(names) == length(inputs) || throw(ProcedureError("`", p.name, "` takes ", length(names), " inputs, not ", length(inputs)))
    unknown = setdiff(shared, names)
    isempty(unknown) || throw(ProcedureError("`", p.name, "` has no input `", first(unknown), "`"))
    types = Dict{Symbol,Any}(v.name => v.type for v in p.variables)
    u, ports = Uniforms(), Port[]
    _uniform!(u, "items", :i32, "items")
    buffers, stores = _storage_values(p, u, storage)
    given = [_port!(u, ports, string(n), typeof(x), :inputs, n in shared) for (n, x) in zip(names, inputs)]
    made = [_port!(u, ports, string(n), types[n], :results, false) for n in p.outputs]
    code = _item_code(p, u, buffers, given, made, externals)
    simplify!(code)
    # Such a shader would only give failures.
    any(b -> any(_stores_result, b.code), code.blocks) || _refuse("`", p.name, "` never gets to its results: as Julia's compiler sees it, a step ",
        "throws for all arguments of these types, for example a call that has no method for them")
    WGSLSource(_shader(p, item_text(code), u, ports, length(buffers) + 1, group),
        _layout(p, u, ports, stores, Iterators.flatten((zip(names, inputs), _results(p, inputs, externals)))))
end

_stores_result(s) = s.target === nothing && s.value.args[1] === :store && first(s.value.args[2]) === :results

# The storage of all items as the shader sees it, and what the JavaScript has to know of it.
function _storage_values(p, u, storage)
    stores = String[]
    buffers = map(ProceduresDevice.storage_types(p)) do T
        A = GPUArray{T,1,:storage}
        class = _scalar(T) === :bool ? :i32 : _scalar(T)
        class in (:f32, :i32) || _refuse("an array of `", T, "`")
        entries = Dict{Type,Int}(storage)[T]
        push!(stores, string("{ type: ", repr(string(T)), ", class: ", repr(string(class)), ", entries: ", entries, " }"))
        A, Parts(A, Any[_uniform!(u, string("storage_", T, "_at"), :i32, "storage_at", T),
            Parts(Tuple{Int}, Any[_uniform!(u, string("storage_", T, "_size"), :i32, "storage_size", T)])])
    end
    buffers, stores
end
# The code of one item. Each of `buffers`, `given` and `made` is a type and a value.
function _item_code(p, u, buffers, given, made, externals)
    together(parts) = (P = Tuple{first.(parts)...}; (P, Parts(P, Any[last.(parts)...])))
    callees = ProceduresDevice.device_callees(p; externals)
    f = ProceduresDevice.compiled(ProceduresDevice.device_function(p))
    arguments = Any[(typeof(f), Known(f)), (typeof(callees), _known(callees)), together(buffers), (Int, :slot),
        (Int, Symbol("u.items")), together(made), together(given)]
    item_blocks(item, Any[first(a) for a in arguments], Any[last(a) for a in arguments], merge(u.types, Dict(:slot => :i32)), u.before)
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
    io = IOBuffer()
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
    occursin("special(", body) &&
        println(io, "var<private> bits: u32;\n// An infinity or NaN, which WGSL lets no constant be.\nfn special(x: u32) -> f32 {\n  bits = x;\n  return bitcast<f32>(bits);\n}")
    # By the bits: a compiler of WGSL may take it that no number is infinite or NaN.
    occursin("is_nan(", body) && println(io, "fn is_nan(x: f32) -> bool {\n  return (bitcast<u32>(x) & 0x7fffffffu) > 0x7f800000u;\n}")
    occursin("is_inf(", body) && println(io, "fn is_inf(x: f32) -> bool {\n  return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u;\n}")
    print(io, body)
    println(io, "@compute @workgroup_size(", group, ")\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {")
    println(io, "  let slot = i32(id.x + id.y * ", group, "u * 65535u) + 1i;")
    println(io, "  if (slot <= u.items) {\n    results_i32[slot - 1i] = item(slot);\n  }\n}")
    String(take!(io))
end
function _layout(p, u, ports, stores, examples)
    sizes = String[]
    note(key, x) = x isa AbstractArray && ProceduresDevice._is_record(eltype(x)) ? foreach(k -> note(string(key, ".", k), map(r -> getfield(r, k), x)), filter(k -> !Base.issingletontype(fieldtype(eltype(x), k)), collect(Any, fieldnames(eltype(x))))) :
        x isa AbstractArray ? push!(sizes, string(repr(key), ": [", join(size(x), ", "), "]")) :
        x isa Union{Tuple,NamedTuple} ? foreach(k -> note(string(key, ".", k), x[k]), keys(x)) : nothing
    foreach(((n, x),) -> note(string(n), x), examples)
    port(q) = string("{ key: ", repr(q.key), ", region: ", repr(string(q.region)), ", type: ", repr(string(q.class)),
        ", rank: ", q.rank, ", shared: ", q.shared, " }")
    string("{\n  name: ", repr(string(p.name)), ",\n  uniforms: [", join((string("{ type: ", repr(string(u.types[Symbol("u.", n)])),
        ", from: ", o, " }") for (n, o) in zip(u.names, u.origins)), ", "), "],\n  ports: [", join(map(port, ports), ", "),
        "],\n  storage: [", join(stores, ", "), "],\n  sizes: { ", join(sizes, ", "), " },\n}")
end

const _RUNNER = raw"""
const REGIONS = ["inputs_f32", "inputs_i32", "results_f32", "results_i32", "storage_f32", "storage_i32"];
const ARRAYS = { f32: Float32Array, i32: Int32Array, u32: Uint32Array };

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
  const group = device.createBindGroupLayout({ entries });
  const pipeline = await device.createComputePipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [group] }), compute: { module, entryPoint: "main" } });
  const wrong = await device.popErrorScope();
  if (wrong) throw new Error(wrong.message);
  return { run: (given) => run(device, pipeline, group, used, given) };
}

async function run(device, pipeline, layout, used, { items, inputs, sizes = {}, storage = {} }) {
  if (!(Number.isInteger(items) && items >= 0)) throw new Error(`"items" is the number of items, not ${items}`);
  const size = sizesOf(items, inputs, sizes);
  // The entries that one item has in each buffer, and those that all items share.
  const own = { results_i32: 1 }, shared = {}, length = {}, given = {};
  const add = (counts, name, n) => { counts[name] = (counts[name] ?? 0) + n; };
  for (const p of LAYOUT.ports) {
    length[p.key] = p.rank ? size(p.key).reduce((a, b) => a * b, 1) : 1;
    add(p.shared ? shared : own, p.region + "_" + p.type, length[p.key]);
    if (p.region !== "inputs") continue;
    const x = find(inputs, p.key), n = length[p.key] * (p.shared ? 1 : items);
    if (typeof x !== "object") throw new Error(`"${p.key}" is one ${typeof x}, and an array of numbers is needed`);
    given[p.key] = x instanceof ARRAYS[p.type] ? x : ARRAYS[p.type].from(x);
    if (given[p.key].length !== n) throw new Error(`"${p.key}" has ${given[p.key].length} entries, and ${n} are needed`);
  }
  const entries = Object.fromEntries(LAYOUT.storage.map((s) => [s.type, storage[s.type] ?? s.entries]));
  for (const s of LAYOUT.storage) add(own, "storage_" + s.class, entries[s.type]);
  // As many items at once as the buffers of the device can hold.
  const room = Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 4);
  const most = Math.min(items, ...REGIONS.map((name) => own[name] ? Math.floor((room - (shared[name] ?? 0)) / own[name]) : items));
  if (items > 0 && most < 1)
    throw new Error("one item needs more than a buffer of this device holds: request a device with a larger maxStorageBufferBindingSize and maxBufferSize");
  const out = { failures: new Int32Array(items) };
  const results = LAYOUT.ports.filter((p) => p.region === "results").map((p) => [p, new ARRAYS[p.type](length[p.key] * items)]);
  for (let from = 0; from < items; from += most) {
    const count = Math.min(most, items - from);
    await part({ device, pipeline, layout, used, inputs, size, length, given, entries, own, shared, from, count, out, results });
  }
  for (const [p, array] of results) place(out, p.key, array);
  return out;
}

// The items `from`, …, `from + count - 1`.
async function part({ device, pipeline, layout, used, inputs, size, length, given, entries, own, shared, from, count, out, results }) {
  const next = Object.fromEntries(REGIONS.map((name) => [name, 0])), at = {}, storageAt = {};
  // The first numbers of `results_i32` are the items' failures.
  next.results_i32 = count;
  for (const p of LAYOUT.ports) {
    at[p.key] = next[p.region + "_" + p.type];
    next[p.region + "_" + p.type] += length[p.key] * (p.shared ? 1 : count);
  }
  for (const s of LAYOUT.storage) {
    storageAt[s.type] = next["storage_" + s.class];
    next["storage_" + s.class] += entries[s.type] * count;
  }
  const words = new DataView(new ArrayBuffer(Math.ceil(LAYOUT.uniforms.length / 4) * 16));
  LAYOUT.uniforms.forEach(({ type, from: [kind, key, d] }, k) => {
    const x = kind === "items" ? count : kind === "size" ? size(key)[d - 1] : kind === "at" ? at[key] :
      kind === "storage_at" ? storageAt[key] : kind === "storage_size" ? entries[key] * count : single(inputs, key);
    if (type === "f32") words.setFloat32(4 * k, x, true); else words.setInt32(4 * k, x, true);
  });
  const buffers = [], made = {}, copies = {};
  let faults, mapped;
  const buffer = (bytes, usage) => {
    buffers.push(device.createBuffer({ size: Math.max(16, bytes), usage }));
    return buffers.at(-1);
  };
  // A device that runs out of memory says so only to one that asks.
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  try {
    const uniforms = buffer(words.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(uniforms, 0, words.buffer);
    for (const [name] of used)
      made[name] = buffer(4 * next[name], GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    for (const p of LAYOUT.ports) {
      const n = length[p.key], x = given[p.key];
      if (p.region === "inputs" && made["inputs_" + p.type])
        device.queue.writeBuffer(made["inputs_" + p.type], 4 * at[p.key], p.shared ? x : x.subarray(from * n, (from + count) * n));
    }
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniforms } }].concat(
      used.map(([name, binding]) => ({ binding, resource: { buffer: made[name] } }))) }));
    const groups = Math.ceil(count / GROUP), wide = 65535;
    pass.dispatchWorkgroups(Math.min(groups, wide), Math.ceil(groups / wide));
    pass.end();
    for (const name of ["results_f32", "results_i32"]) {
      if (!made[name]) continue;
      copies[name] = buffer(4 * next[name], GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      encoder.copyBufferToBuffer(made[name], 0, copies[name], 0, 4 * next[name]);
    }
    device.queue.submit([encoder.finish()]);
    mapped = Object.values(copies).map((b) => b.mapAsync(GPUMapMode.READ).then(() => null, (e) => e));
  } finally {
    faults = [device.popErrorScope(), device.popErrorScope()];
    if (!mapped) for (const b of buffers) b.destroy();
  }
  try {
    const fault = (await Promise.all([...faults, ...mapped])).find((e) => e);
    if (fault) throw new Error(`the device did not run ${count} items at once: ${fault.message || "it is out of memory"}`);
    const read = Object.fromEntries(Object.entries(copies).map(([name, b]) => [name, b.getMappedRange()]));
    out.failures.set(new Int32Array(read.results_i32, 0, count), from);
    for (const [p, array] of results)
      if (length[p.key] > 0)
        array.set(new ARRAYS[p.type](read["results_" + p.type], 4 * at[p.key], length[p.key] * count), from * length[p.key]);
  } finally {
    for (const b of buffers) b.destroy();
  }
}

// The size of one item's array: as given, as the length of a vector's input
// shows, or as in the example that the shader was generated from.
function sizesOf(items, inputs, sizes) {
  const all = {};
  let asInExample = true;
  for (const p of LAYOUT.ports) {
    if (p.region !== "inputs" || !p.rank) continue;
    const n = p.rank === 1 ? find(inputs, p.key).length / (p.shared ? 1 : items) : undefined;
    all[p.key] = sizes[p.key] ?? (Number.isInteger(n) ? [n] : LAYOUT.sizes[p.key]);
    asInExample &&= String(all[p.key]) === String(LAYOUT.sizes[p.key]);
  }
  return (key) => {
    const s = all[key] ?? sizes[key] ?? (asInExample ? LAYOUT.sizes[key] : undefined);
    if (!s) throw new Error(`"sizes" lacks "${key}": the size of one item's result, for inputs of other sizes than in the example`);
    return s;
  };
}
const GROUP = Number(/@workgroup_size\((\d+)\)/.exec(SHADER)[1]);
function find(inputs, key) {
  const x = key.split(".").reduce((x, k) => (Array.isArray(x) ? x[Number(k) - 1] : x?.[k]), inputs);
  if (x === undefined) throw new Error(`the input "${key}" is missing`);
  return x;
}
function single(inputs, key) {
  const x = find(inputs, key);
  if (typeof x !== "number" && typeof x !== "boolean") throw new Error(`"${key}" is one number for all items`);
  return Number(x);
}
// The entries of a tuple have numbers for names, from 1 on: they make an array.
function place(out, key, value) {
  const path = key.split(".").map((k) => (/^\d+$/.test(k) ? Number(k) - 1 : k));
  path.slice(0, -1).reduce((x, k, i) => (x[k] ??= typeof path[i + 1] === "number" ? [] : {}), out)[path.at(-1)] = value;
}
"""
