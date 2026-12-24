# Lists of vectors of different lengths as inputs (`device/lists.jl`): what the shader
# gets for one, and the JavaScript that makes it from an array of arrays.

const _ListOfVectors = Vector{<:Vector}

# The arrays of the input `key`: the entries of all vectors, where each ends, and for a
# list of each item's own how many vectors stand before it and how many it has.
function _list_port!(u::Uniforms, ports, key, @nospecialize(T), shared)
    part(name, @nospecialize(E), rank, all) = _region_value!(u, ports, string(key, " ", name), E, rank, :inputs, all)
    E = eltype(eltype(T))
    (A, entries), (P, ends) = part("entries", E, 1, true), part("ends", Int, 1, true)
    F = ProceduresDevice.FlatLists{E,A,P}
    lists = Parts(F, Any[entries, ends])
    S = shared ? ProceduresDevice.Shared{F} : ProceduresDevice.SlotLists{E,F,P}
    S, Parts(S, shared ? Any[lists] : Any[lists, last(part("before", Int, 0, false)), last(part("count", Int, 0, false))])
end

# Asked before the method runs on the example, so that the answer names the input.
function _check_input(key, @nospecialize(T), shared)
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) &&
        return foreach(k -> _check_input(string(key, ".", k), fieldtype(T, k), shared), fieldnames(T))
    # An array of records is an array for each field that has numbers.
    T <: Array && ProceduresDevice._is_record(eltype(T)) && return foreach(fieldnames(eltype(T))) do k
        F = fieldtype(eltype(T), k)
        Base.issingletontype(F) || _check_input(string(key, ".", k), Array{F,ndims(T)}, shared)
    end
    E = T <: _ListOfVectors ? eltype(eltype(T)) : T <: Array ? eltype(T) : T
    _scalar(E) in (:f32, :i32, :bool) || shared && _is_scalar(T) || _refuse("the input `", key, "` is a `", T,
        "`. An input can be a number, an array of numbers, a list of vectors of numbers, an array of records of numbers, or a tuple or a record of these, ",
        "with `Float64`, `Float32`, `Int64`, `Int32` or `Bool` as numbers")
    nothing
end

# What the module has to know of a list, with the lengths in the example.
_list_layout(ports, key, x) = string("{ key: ", repr(key), ", type: ", repr(string(only(p.class for p in ports if p.key == string(key, " entries")))),
    ", shared: ", !any(p -> p.key == string(key, " before"), ports), ", lengths: [", join(map(length, x), ", "), "] }")

const _LISTS = raw"""
// The arrays of each list one after the other, and where each of them ends. If every
// item has a list, also how many arrays stand before an item's, and how many it has.
function flatLists(inputs) {
  const flat = {}, numbers = (x) => ArrayBuffer.isView(x) || (Array.isArray(x) && !x.some((y) => typeof y === "object"));
  for (const { key, type, shared } of LAYOUT.lists) {
    const given = find(inputs, key);
    if (given === undefined) continue;
    const lists = shared ? [given] : given;
    if (!Array.isArray(lists) || !lists.every((l) => Array.isArray(l) && l.every(numbers)))
      throw new Error(`"${key}" is ${shared ? "one array" : "an array with one array for each item, each"} of arrays of numbers`);
    const arrays = lists.flat(), ends = new Int32Array(arrays.length), before = new Int32Array(lists.length);
    arrays.forEach((x, k) => { ends[k] = (k > 0 ? ends[k - 1] : 0) + x.length; });
    // With pairs the entries keep the digits that they have.
    const entries = new (halves("inputs_" + type) === 2 ? Float64Array : ARRAYS[type])(arrays.length > 0 ? ends.at(-1) : 0);
    arrays.forEach((x, k) => entries.set(x, ends[k] - x.length));
    flat[key + " entries"] = entries;
    flat[key + " ends"] = ends;
    if (shared) continue;
    for (let i = 1; i < lists.length; i++) before[i] = before[i - 1] + lists[i - 1].length;
    flat[key + " before"] = before;
    flat[key + " count"] = Int32Array.from(lists, (l) => l.length);
  }
  return flat;
}
// Whether every list has as many arrays as in the example, and of the same lengths.
function likeExample(given) {
  return LAYOUT.lists.every(({ key, shared, lengths }) => {
    const ends = given[key + " ends"].array, n = lengths.length;
    return (shared ? ends.length === n : given[key + " count"].array.every((x) => x === n)) &&
      ends.every((end, k) => end - (k > 0 ? ends[k - 1] : 0) === lengths[k % n]);
  });
}
"""
