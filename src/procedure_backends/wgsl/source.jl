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
    print(io, "const SHADER = `", _in_backticks(s.shader), "`;\nconst LAYOUT = ", s.layout, ";\n", _RUNNER, _LISTS)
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
function _port!(u::Uniforms, ports, key, @nospecialize(T), region, shared)
    if T <: Union{Tuple,NamedTuple}
        parts = [_port!(u, ports, string(key, ".", k), fieldtype(T, k), region, shared) for k in fieldnames(T)]
        P = T <: Tuple ? Tuple{first.(parts)...} : NamedTuple{fieldnames(T),Tuple{first.(parts)...}}
        return P, Parts(P, Any[last.(parts)...])
    elseif T <: _ListOfVectors
        region === :results && _refuse("the result `", key, "` is a list of vectors, and a shader needs the size of a result before it runs. ",
            "Return the vectors joined, `reduce(vcat, ", key, ")`, and their lengths beside them, `length.(", key, ")`")
        return _list_port!(u, ports, key, T, shared)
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
`keep(inputs)` names inputs that stay on the device, so that later runs need not
give them. With `results`, a run reads back only those named, with an `AbortSignal`
as `signal` it can be stopped, and `milliseconds` is how long the device computes
without a pause. `release()` gives the device's memory back.

WGSL has numbers of 32 bits. `Float64` and `Int` are computed as those, with
their rounding and their range. A whole number that leaves the range wraps, with
no failure. A driver may ignore infinities and NaN.
"""
function wgsl_source(p::Procedure, inputs...; shared = (), externals::NamedTuple = NamedTuple(), group::Integer = 64,
                     storage = nothing)
    names = collect(Symbol, p.inputs)
    length(names) == length(inputs) || throw(ProcedureError("`", p.name, "` takes ", length(names), " inputs, not ", length(inputs)))
    unknown = setdiff(shared, names)
    isempty(unknown) || throw(ProcedureError("`", p.name, "` has no input `", first(unknown), "`"))
    foreach((n, x) -> _check_input(string(n), typeof(x), n in shared), names, inputs)
    storage === nothing && (storage = ProceduresDevice.storage_needed(p, inputs...; externals))
    types = Dict{Symbol,Any}(v.name => v.type for v in p.variables)
    u = Uniforms()
    _uniform!(u, "items", :i32, "items")
    ports, stores = Port[], String[]
    buffers = map(ProceduresDevice.storage_types(p)) do T
        A = GPUArray{T,1,:storage}
        class = _scalar(T) === :bool ? :i32 : _scalar(T)
        class in (:f32, :i32) || _refuse("an array of `", T, "`")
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
    code = item_blocks(item, Any[first(a) for a in arguments], Any[last(a) for a in arguments], merge(u.types, Dict(:slot => :i32)), u.before)
    simplify!(code)
    # Such a shader would only give failures.
    any(b -> any(_stores_result, b.code), code.blocks) || _refuse("`", p.name, "` never gets to its results: as Julia's compiler sees it, a step ",
        "throws for all arguments of these types, for example a call that has no method for them")
    WGSLSource(_shader(p, item_text(code), u, ports, length(buffers) + 1, group),
        _layout(p, u, ports, stores, Iterators.flatten((zip(names, inputs), _results(p, inputs, externals)))))
end

_stores_result(s) = s.target === nothing && s.value.args[1] === :store && first(s.value.args[2]) === :results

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
    sizes, lists = String[], String[]
    note(key, x) = x isa _ListOfVectors ? push!(lists, _list_layout(ports, key, x)) : x isa AbstractArray ? push!(sizes, string(repr(key), ": [", join(size(x), ", "), "]")) :
        x isa Union{Tuple,NamedTuple} ? foreach(k -> note(string(key, ".", k), x[k]), keys(x)) : nothing
    foreach(((n, x),) -> note(string(n), x), examples)
    port(q) = string("{ key: ", repr(q.key), ", region: ", repr(string(q.region)), ", type: ", repr(string(q.class)),
        ", rank: ", q.rank, ", shared: ", q.shared, " }")
    string("{\n  name: ", repr(string(p.name)), ",\n  uniforms: [", join((string("{ type: ", repr(string(u.types[Symbol("u.", n)])),
        ", from: ", o, " }") for (n, o) in zip(u.names, u.origins)), ", "), "],\n  ports: [", join(map(port, ports), ", "),
        "],\n  storage: [", join(stores, ", "), "],\n  sizes: { ", join(sizes, ", "), " },\n  lists: [", join(lists, ", "), "],\n}")
end

const _RUNNER = raw"""
const INPUT = ["inputs_f32", "inputs_i32"], OUTPUT = ["results_f32", "results_i32", "storage_f32", "storage_i32"], REGIONS = INPUT.concat(OUTPUT);
// Where a part of a buffer may start on every device, and the bytes up to which a
// buffer is made before it is certain that it is needed.
const ALIGNED = 256, LARGE = 2 ** 26;
const ARRAYS = { f32: Float32Array, i32: Int32Array, u32: Uint32Array };
const GROUP = Number(/@workgroup_size\((\d+)\)/.exec(SHADER)[1]);
// The items of a first portion, and the milliseconds up to which a portion may
// grow at once where its time does not depend on its items.
const FIRST = 512, LONGEST = 500;
const RESULTS = LAYOUT.ports.filter((p) => p.region === "results");
// The inputs by name: arrays, and the numbers that all items share.
const INPUTS = LAYOUT.ports.filter((p) => p.region === "inputs").concat(
  LAYOUT.uniforms.filter((u) => u.from[0] === "value").map((u) => ({ key: u.from[1], type: u.type, single: true })));
const OWN_INPUTS = new Set(INPUTS.filter((p) => !p.single && !p.shared).map((p) => p.key));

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
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: "main" } });
  // `kept` has the inputs that stay, `buffers` the device's memory by name,
  // `held` which kept inputs stand in it, and `pace` the time that items took.
  const runner = { device, layout, used, kept: {}, buffers: {}, held: {}, pace: {}, pipeline: undefined, lost: undefined };
  device.lost?.then((info) => { runner.lost = info; });
  // While the browser compiles, there is time for the buffers of a first portion.
  const product = (key) => (LAYOUT.sizes[key] ?? []).reduce((a, b) => a * b, 1);
  const { start, end } = places(Object.fromEntries(LAYOUT.ports.map((p) => [p.key, product(p.key)])), Object.fromEntries(LAYOUT.storage.map((s) => [s.type, s.entries])), FIRST, FIRST);
  const refused = end <= LARGE ? faultsOf(device, () => {
    buffer(runner, "uniforms", 4 * LAYOUT.uniforms.length + 16);
    buffer(runner, "output", end);
    buffer(runner, "read 0", start.storage_f32);
    for (const [name] of used) if (INPUT.includes(name)) buffer(runner, `${name} 0`, 2 ** 20);
  }) : [];
  runner.pipeline = await compiled;
  if ((await Promise.all(refused)).some((e) => e)) release(runner);
  const wrong = await device.popErrorScope();
  if (wrong) throw new Error(wrong.message);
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
// A shared number, or `{ array }`: a new object for each array that is given.
function taken({ key, type, single }, x, copied) {
  if (single) {
    if (typeof x !== "number" && typeof x !== "boolean") throw new Error(`"${key}" is one number for all items`);
    return Number(x);
  }
  if (typeof x !== "object") throw new Error(`"${key}" is one ${typeof x}, and an array of numbers is needed`);
  return { array: x instanceof ARRAYS[type] && !copied ? x : new ARRAYS[type](x) };
}

// What a run needs to know, from the inputs as they are when it is called.
function plan({ device, kept }, { items, inputs = {}, sizes = {}, storage = {}, results, signal, milliseconds = 50 }, waits) {
  if (!(Number.isInteger(items) && items >= 0)) throw new Error(`"items" is the number of items, not ${items}`);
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
  for (const p of LAYOUT.ports) {
    length[p.key] = p.rank ? size(p.key).reduce((a, b) => a * b, 1) : 1;
    add(p.shared ? shared : own, p.region + "_" + p.type, length[p.key]);
    if (p.region !== "inputs") continue;
    const n = length[p.key] * (p.shared ? 1 : items), found = given[p.key].array.length;
    if (found !== n) throw new Error(`"${p.key}" has ${found} entries, and ${n} are needed`);
  }
  const entries = Object.fromEntries(LAYOUT.storage.map((s) => [s.type, storage[s.type] ?? s.entries]));
  for (const s of LAYOUT.storage) add(own, "storage_" + s.class, entries[s.type]);
  // As many items as the buffers of the device can hold: their inputs, and the
  // results and storage of those that run at once.
  const { maxBufferSize, maxStorageBufferBindingSize } = device.limits, room = Math.floor(Math.min(maxBufferSize, maxStorageBufferBindingSize) / 4);
  const most = (names) => Math.min(items, ...names.filter((name) => own[name]).map((name) => Math.floor((room - (shared[name] ?? 0)) / own[name])));
  const held = most(INPUT), whole = OUTPUT.reduce((n, name) => n + (own[name] ?? 0), 0);
  const atOnce = Math.min(most(OUTPUT), Math.floor((maxBufferSize - OUTPUT.length * ALIGNED) / 4 / whole));
  if (items > 0 && Math.min(held, atOnce) < 1)
    throw new Error("one item needs more than a buffer of this device holds: request a device with a larger maxStorageBufferBindingSize and maxBufferSize");
  for (const name of results ?? [])
    if (!RESULTS.some((p) => within(p.key, name))) throw new Error(`there is no result "${name}": there are ${RESULTS.map((p) => `"${p.key}"`).join(", ")}`);
  const asked = RESULTS.filter((p) => !results || results.some((name) => within(p.key, name)));
  const stays = INPUTS.some((p) => !p.single && given[p.key] === kept[p.key]);
  // The runs that this one can take the size of its portions from: the time of an
  // item depends most on sizes, and on whole numbers for all items.
  const like = JSON.stringify([milliseconds, length, entries, INPUTS.filter((p) => p.single && p.type === "i32").map((p) => given[p.key])]);
  return { items, given, size, length, entries, held, atOnce, asked, signal, milliseconds, stays, like };
}

async function run(runner, work) {
  const { items, length, held, atOnce, asked, signal, milliseconds, like } = work;
  go(runner, signal);
  const out = { failures: new Int32Array(items) };
  const results = asked.map((p) => [p, new ARRAYS[p.type](length[p.key] * items)]);
  // The first items of a run show how long they take, unless a run like this one
  // has shown it: as this one can still take longer, it then starts with a fifth.
  if (runner.pace.like !== like) runner.pace = { like, wish: 5 * FIRST };
  const { pace, buffers } = runner;
  let wish = pace.wish / 5, reading;
  try {
    // Two buffers to read from take turns, and the larger one comes first.
    for (let done = 0, turn = buffers["read 1"]?.size > buffers["read 0"]?.size ? 1 : 0, now; done < items; done += now, turn = 1 - turn) {
      now = Math.min(Math.max(1, Math.floor(wish / GROUP)) * GROUP, atOnce, items - done, held - done % held);
      const start = performance.now(), { begun, computed, read } = portion(runner, work, done, now, turn, out.failures, results);
      await check(runner, now, computed);
      // The time without that for new buffers, and at least a quarter of the whole.
      const end = performance.now(), took = Math.max(end - (await begun), (end - start) / 4, 0.5);
      // The results of a portion are read while the next one runs.
      await check(runner, now, reading);
      reading = read;
      wish = Math.max(now < wish - GROUP ? wish : 0, following(now, took, pace.other, milliseconds));
      if (pace.last && pace.last.now !== now) pace.other = pace.last;
      pace.last = { now, took };
      if (done + now < items) go(runner, signal);
    }
    await check(runner, items, reading);
    pace.wish = Math.max(wish, FIRST);
  } finally {
    await reading;
  }
  for (const [p, array] of results) place(out, p.key, array);
  return out;
}
// How many items may follow `now` items that took `took` milliseconds. No portion
// may take so long that the browser stops it, or that the display stands still, and
// `k` times the items take at most `k` times as long. Where one item alone takes
// longer than asked, few items take as long as many: `other` shows it, a portion
// of another size. Then so many follow that they take half of the time.
function following(now, took, other, milliseconds) {
  const wish = now * milliseconds / took;
  if (took <= milliseconds || !other || other.now === now) return wish;
  const each = Math.max(0, (took - other.took) / (now - other.now)), once = took - each * now;
  const most = Math.max(...[{ now, took }, other].map((p) => p.now * Math.max(2, LONGEST / p.took)));
  return Math.min(Math.max(wish, Math.max(milliseconds - once, once) / each), most);
}
// Throws when a run must not start or go on. One that is complete counts.
function go({ lost }, signal) {
  if (lost) throw Object.assign(new Error(`the device was lost${lost.message ? ` (${lost.message})` : ""}: request an adapter and a device again, and call "prepare" with it`),
    { name: "DeviceLostError", cause: lost });
  signal?.throwIfAborted();
}
// Throws what the device found wrong, once it is known.
async function check(runner, items, faults) {
  const fault = (await faults)?.find((e) => e);
  if (!fault) return;
  release(runner);
  // A lost device ends what waits for it before it says that it is lost.
  await Promise.race([runner.device.lost, new Promise((ok) => setTimeout(ok, 200))]);
  go(runner);
  throw new Error(`the device did not run ${items} items at once: ${fault.message || "it is out of memory"}`);
}

// Starts the items `done`, …, `done + now - 1`. `begun` is the time when the device
// has the inputs, `computed` and `read` are the faults up to when it has computed
// the items, and up to when they are in the results.
function portion(runner, work, done, now, turn, failures, results) {
  const { device, used } = runner, { items, given, length, entries, held, atOnce, stays } = work;
  // The inputs of a buffer full of items, and the results and storage of these.
  const from = done - done % held, count = Math.min(held, items - from), number = stays ? from / held : 0;
  const { at, size, start, end } = places(length, entries, count, now);
  const words = new DataView(new ArrayBuffer(Math.ceil(LAYOUT.uniforms.length / 4) * 16));
  LAYOUT.uniforms.forEach(({ type, from: [kind, key, d] }, k) => {
    const x = kind === "items" ? now : kind === "size" ? work.size(key)[d - 1] : kind === "storage_at" ? at["storage " + key] :
      kind === "storage_size" ? entries[key] * now : kind === "value" ? given[key] :
      at[key] + (OWN_INPUTS.has(key) ? (done - from) * length[key] : 0);
    if (type === "f32") words.setFloat32(4 * k, x, true); else words.setInt32(4 * k, x, true);
  });
  // What is read back, one after the other in one buffer.
  let read = 0;
  const pieces = [{ key: "failures", type: "i32", n: 1, into: failures }].concat(results.map(([p, into]) => ({ key: p.key, type: p.type, n: length[p.key], into })))
    .map((r) => ({ ...r, name: "results_" + r.type })).filter((r) => r.n > 0 && used.some(([name]) => name === r.name));
  for (const r of pieces) {
    r.to = read;
    read += 4 * r.n * now;
  }
  let begun, computed, copy, mapped;
  const refused = faultsOf(device, () => {
    const output = buffer(runner, "output", end), uniforms = buffer(runner, "uniforms", words.byteLength);
    const made = Object.fromEntries(used.map(([name]) => [name, INPUT.includes(name) ? buffer(runner, `${name} ${number}`, size[name]) : output]));
    copy = buffer(runner, `read ${turn}`, read);
    if (done === from) send(runner, work, from, count, at, number);
    device.queue.writeBuffer(uniforms, 0, words.buffer);
    // An item that fails leaves zeros, and not the numbers of an earlier run.
    const before = device.createCommandEncoder();
    before.clearBuffer(output, 0, start.storage_f32);
    device.queue.submit([before.finish()]);
    begun = device.queue.onSubmittedWorkDone().then(() => performance.now(), () => 0);
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(runner.pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: runner.layout, entries: [{ binding: 0, resource: { buffer: uniforms } }].concat(
      used.map(([name, binding]) => ({ binding, resource: { buffer: made[name], offset: start[name], size: size[name] } }))) }));
    const groups = Math.ceil(now / GROUP), wide = 65535;
    pass.dispatchWorkgroups(Math.min(groups, wide), Math.ceil(groups / wide));
    pass.end();
    for (const r of pieces) encoder.copyBufferToBuffer(output, start[r.name] + 4 * at[r.key], copy, r.to, 4 * r.n * now);
    device.queue.submit([encoder.finish()]);
    computed = device.queue.onSubmittedWorkDone();
    mapped = copy.mapAsync(GPUMapMode.READ, 0, read);
    // A large buffer takes longer to make than a few items to compute: those for all
    // items are made meanwhile, if they are not too large to be there in vain.
    const all = (bytes) => 4 * Math.ceil(bytes / now / 4 * Math.min(items, atOnce));
    if (done === 0 && now < items && all(end) <= LARGE) {
      buffer(runner, "output", all(end) + OUTPUT.length * ALIGNED);
      buffer(runner, `read ${1 - turn}`, all(read));
    }
  });
  const faults = (promises) => Promise.all(promises).catch((e) => [e]);
  return { begun, computed: faults([...refused, computed]), read: faults([mapped.then(() => {
    const range = copy.getMappedRange(0, read);
    for (const r of pieces) r.into.set(new ARRAYS[r.type](range, r.to, r.n * now), done * r.n);
    copy.unmap();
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

// Where the inputs of `count` items and the results and storage of `now` stand:
// `at` in numbers from the start of their region, which has a `start` and `size` in
// bytes. The results and storage stand in one buffer, of `end` bytes.
function places(length, entries, count, now) {
  const at = {}, start = {}, size = Object.fromEntries(REGIONS.map((name) => [name, 0]));
  const put = (name, key, n) => { at[key] = size[name] / 4; size[name] += 4 * n; };
  put("results_i32", "failures", now);
  for (const p of LAYOUT.ports) put(p.region + "_" + p.type, p.key, length[p.key] * (p.shared ? 1 : p.region === "inputs" ? count : now));
  for (const s of LAYOUT.storage) put("storage_" + s.class, "storage " + s.type, entries[s.type] * now);
  let end = 0;
  for (const name of REGIONS) {
    size[name] = Math.max(16, size[name]);
    start[name] = INPUT.includes(name) ? 0 : end;
    if (OUTPUT.includes(name)) end += Math.ceil(size[name] / ALIGNED) * ALIGNED;
  }
  return { at, start, size, end };
}

// Writes the inputs of `count` items, except what stands there from an earlier run.
function send({ device, buffers, held, kept }, { given, length }, from, count, at, number) {
  for (const p of LAYOUT.ports) {
    const name = `${p.region}_${p.type} ${number}`, n = length[p.key], x = given[p.key];
    if (p.region !== "inputs" || !buffers[name]) continue;
    const now = { x, at: at[p.key], from: p.shared ? 0 : n * from, n: p.shared ? n : n * count };
    const there = held[name], old = there[p.key];
    if (old && Object.keys(now).every((k) => old[k] === now[k])) continue;
    for (const [key, h] of Object.entries(there))
      if (key === p.key || h.at < now.at + now.n && now.at < h.at + h.n) delete there[key];
    if (kept[p.key] === x) there[p.key] = now;
    device.queue.writeBuffer(buffers[name], 4 * now.at, x.array, now.from, now.n);
  }
}

// The buffer of this name, a new one where the old one is too small.
function buffer({ device, buffers, held }, name, bytes) {
  if (buffers[name]?.size >= bytes) return buffers[name];
  buffers[name]?.destroy();
  held[name] = {};
  const { STORAGE, UNIFORM, MAP_READ, COPY_SRC, COPY_DST } = GPUBufferUsage;
  const usage = COPY_DST | (name === "uniforms" ? UNIFORM : name === "output" ? STORAGE | COPY_SRC : name.startsWith("read") ? MAP_READ : STORAGE);
  return (buffers[name] = device.createBuffer({ size: Math.max(16, bytes), usage }));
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
  for (const p of LAYOUT.ports) {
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
