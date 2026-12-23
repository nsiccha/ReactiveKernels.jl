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
end
function _uniform!(u::Uniforms, name, type::Symbol, origin...)
    push!(u.names, Symbol(name))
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
    class = _scalar(T) === :bool ? :i32 : _scalar(T)
    class === nothing && _refuse("`", key, "` holds entries of the type `", T, "`")
    name = replace(key, '.' => '_')
    push!(ports, Port(key, region, class, rank, shared))
    dims = Any[_uniform!(u, string(name, "_size", d), :i32, "size", key, d) for d in 1:rank]
    shared || push!(dims, Symbol("u.items"))
    A = GPUArray{T,length(dims),region}
    A, Parts(A, Any[_uniform!(u, string(name, "_at"), :i32, "at", key), Parts(NTuple{length(dims),Int}, dims)])
end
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
        return T, _uniform!(u, replace(key, '.' => '_'), _scalar(T), "value", key)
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
their rounding and their range. A driver may ignore infinities and NaN.
"""
function wgsl_source(p::Procedure, inputs...; shared = (), externals::NamedTuple = NamedTuple(), group::Integer = 64,
                     storage = ProceduresDevice.storage_needed(p, inputs...; externals))
    names = collect(Symbol, p.inputs)
    length(names) == length(inputs) || throw(ProcedureError("`", p.name, "` takes ", length(names), " inputs, not ", length(inputs)))
    unknown = setdiff(shared, names)
    isempty(unknown) || throw(ProcedureError("`", p.name, "` has no input `", first(unknown), "`"))
    types = Dict{Symbol,Any}(v.name => v.type for v in p.variables)
    u = Uniforms(Symbol[], Dict{Symbol,Symbol}(), String[])
    _uniform!(u, "items", :i32, "items")
    ports, stores = Port[], String[]
    buffers = map(ProceduresDevice.storage_types(p)) do T
        A = GPUArray{T,1,:storage}
        class = _scalar(T) === :bool ? :i32 : _scalar(T)
        entries = Dict{Type,Int}(storage)[T]
        push!(stores, string("{ type: ", repr(string(T)), ", class: ", repr(string(class)), ", entries: ", entries, " }"))
        A, Parts(A, Any[_uniform!(u, string("storage_", T, "_at"), :i32, "storage_at", T),
            Parts(Tuple{Int}, Any[_uniform!(u, string("storage_", T, "_size"), :i32, "storage_size", T)])])
    end
    given = [_port!(u, ports, string(n), typeof(x), :inputs, n in shared) for (n, x) in zip(names, inputs)]
    made = [_port!(u, ports, string(n), types[n], :results, false) for n in p.outputs]
    together(parts) = (P = Tuple{first.(parts)...}; (P, Parts(P, Any[last.(parts)...])))
    callees = ProceduresDevice.device_callees(p; externals)
    f = ProceduresDevice.compiled(ProceduresDevice.device_function(p))
    arguments = Any[(typeof(f), Known(f)), (typeof(callees), _known(callees)), together(buffers), (Int, :slot),
        (Int, Symbol("u.items")), together(made), together(given)]
    code = item_blocks(item, Any[first(a) for a in arguments], Any[last(a) for a in arguments])
    merge!(code.types, u.types, Dict(:slot => :i32))
    WGSLSource(_shader(p, item_text(simplify!(code)), u, ports, length(buffers) + 1, group),
        _layout(p, u, ports, stores, Iterators.flatten((zip(names, inputs), _results(p, inputs, externals)))))
end

# The results of the example, by name: the sizes of those that are arrays.
function _results(p, inputs, externals)
    any(n -> _has_array(p, n), p.outputs) || return ()
    results = Procedures.interpret(p, map(deepcopy, inputs)...; externals)
    zip(p.outputs, length(p.outputs) == 1 ? (results,) : Tuple(results))
end
_has_array(p, name) = (T = only(v.type for v in p.variables if v.name === name); !_is_scalar(T))

const _REGIONS = [(r, c) for r in (:inputs, :results, :storage) for c in (:f32, :i32)]
function _shader(p, body, u, ports, counters, group)
    io = IOBuffer()
    println(io, "// Generated by ReactiveKernels.wgsl_source from `", p.name, "`.")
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
    print(io, body)
    println(io, "@compute @workgroup_size(", group, ")\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {")
    println(io, "  let slot = i32(id.x + id.y * ", group, "u * 65535u) + 1i;")
    println(io, "  if (slot <= u.items) {\n    results_i32[slot - 1i] = item(slot);\n  }\n}")
    String(take!(io))
end
function _layout(p, u, ports, stores, examples)
    sizes = String[]
    note(key, x) = x isa AbstractArray ? push!(sizes, string(repr(key), ": [", join(size(x), ", "), "]")) :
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
  const count = Object.fromEntries(REGIONS.map((name) => [name, 0])), at = {}, length = {};
  // The first numbers of `results_i32` are the items' failures.
  count.results_i32 = items;
  const size = sizesOf(items, inputs, sizes);
  for (const p of LAYOUT.ports) {
    const name = p.region + "_" + p.type;
    length[p.key] = (p.rank ? size(p.key).reduce((a, b) => a * b, 1) : 1) * (p.shared ? 1 : items);
    at[p.key] = count[name];
    count[name] += length[p.key];
  }
  const entriesOf = Object.fromEntries(LAYOUT.storage.map((s) => [s.type, (storage[s.type] ?? s.entries) * items]));
  const storageAt = {};
  for (const s of LAYOUT.storage) {
    storageAt[s.type] = count["storage_" + s.class];
    count["storage_" + s.class] += entriesOf[s.type];
  }
  const words = new DataView(new ArrayBuffer(Math.ceil(LAYOUT.uniforms.length / 4) * 16));
  LAYOUT.uniforms.forEach(({ type, from: [kind, key, d] }, k) => {
    const x = kind === "items" ? items : kind === "size" ? size(key)[d - 1] : kind === "at" ? at[key] :
      kind === "storage_at" ? storageAt[key] : kind === "storage_size" ? entriesOf[key] : Number(find(inputs, key));
    if (type === "f32") words.setFloat32(4 * k, x, true); else words.setInt32(4 * k, x, true);
  });
  const buffers = [], made = {};
  const buffer = (bytes, usage) => {
    const b = device.createBuffer({ size: Math.max(16, bytes), usage });
    buffers.push(b);
    return b;
  };
  try {
    const uniforms = buffer(words.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(uniforms, 0, words.buffer);
    for (const [name] of used)
      made[name] = buffer(4 * count[name], GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    for (const p of LAYOUT.ports) {
      if (p.region !== "inputs" || !made["inputs_" + p.type]) continue;
      const x = find(inputs, p.key), a = x instanceof ARRAYS[p.type] ? x : ARRAYS[p.type].from(x);
      if (a.length !== length[p.key])
        throw new Error(`"${p.key}" has ${a.length} entries, and ${length[p.key]} are needed`);
      device.queue.writeBuffer(made["inputs_" + p.type], 4 * at[p.key], a);
    }
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniforms } }].concat(
      used.map(([name, binding]) => ({ binding, resource: { buffer: made[name] } }))) }));
    const groups = Math.ceil(items / GROUP), most = 65535;
    pass.dispatchWorkgroups(Math.min(groups, most), Math.ceil(groups / most));
    pass.end();
    const copies = {};
    for (const name of ["results_f32", "results_i32"]) {
      if (!made[name]) continue;
      copies[name] = buffer(4 * count[name], GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
      encoder.copyBufferToBuffer(made[name], 0, copies[name], 0, 4 * count[name]);
    }
    device.queue.submit([encoder.finish()]);
    await Promise.all(Object.values(copies).map((b) => b.mapAsync(GPUMapMode.READ)));
    const all = { results_f32: copies.results_f32 && new Float32Array(copies.results_f32.getMappedRange()),
      results_i32: new Int32Array(copies.results_i32.getMappedRange()) };
    const out = { failures: all.results_i32.slice(0, items) };
    for (const p of LAYOUT.ports)
      if (p.region === "results") place(out, p.key, all["results_" + p.type].slice(at[p.key], at[p.key] + length[p.key]));
    return out;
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
  const x = key.split(".").reduce((x, k) => x?.[k] ?? (Array.isArray(x) ? x[Number(k) - 1] : undefined), inputs);
  if (x === undefined) throw new Error(`the input "${key}" is missing`);
  return x;
}
function place(out, key, value) {
  const path = key.split("."), last = path.pop();
  path.reduce((x, k) => (x[k] ??= {}), out)[last] = value;
}
"""
