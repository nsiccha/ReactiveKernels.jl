# Lists of vectors of different lengths as inputs (`device/lists.jl`): what the shader
# gets for one, and the JavaScript that makes it from an array of arrays.

const _ListOfVectors = Vector{<:Vector}

# One array of ends per level. The entries of all vectors are themselves
# a list until the innermost level, where they are numbers.
function _flat_port!(u, ports, key, @nospecialize(T))
    T <: _ListOfVectors || return _region_value!(u, ports, key, eltype(T), 1, :inputs, true)
    A, entries = _flat_port!(u, ports, key * " entries", eltype(T))
    P, ends = _region_value!(u, ports, key * " ends", Int, 1, :inputs, true)
    F = ProceduresDevice.FlatLists{eltype(A),A,P}
    F, Parts(F, Any[entries, ends])
end
function _list_port!(u::Uniforms, ports, key, @nospecialize(T), shared)
    F, lists = _flat_port!(u, ports, key, T)
    if shared
        S = ProceduresDevice.Shared{F}
        return S, Parts(S, Any[lists])
    end
    # Only the outer list needs a start and count for each item.
    P, before = _region_value!(u, ports, key * " before", Int, 0, :inputs, false)
    _, count = _region_value!(u, ports, key * " count", Int, 0, :inputs, false)
    S = ProceduresDevice.SlotLists{eltype(eltype(F)),F,P}
    S, Parts(S, Any[lists, before, count])
end

# Asked before the method runs on the example, so that the answer names the input.
function _check_input(key, @nospecialize(T), shared)
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) &&
        return foreach(k -> _check_input(string(key, ".", k), fieldtype(T, k), shared), fieldnames(T))
    # The arrays of a list hold numbers, and any other array holds numbers or records of them.
    numbers = if T <: _ListOfVectors
        entry = eltype(T)
        while isconcretetype(entry) && entry <: Vector
            entry = eltype(entry)
        end
        isconcretetype(entry) ? Any[entry] : Any[]
    else
        T <: Array ? ProceduresDevice._number_types(eltype(T)) : Any[T]
    end
    !isempty(numbers) && all(F -> _scalar(F) in (:f32, :i32, :bool), numbers) || shared && _is_scalar(T) ||
        _refuse("the input `", key, "` is a `", T, "`. An input can be a number, an array of numbers or of records of them, ",
            "a nested list of vectors of numbers, or a tuple or a record of these, with `Float64`, `Float32`, `Int64`, `Int32` or `Bool` as numbers")
    nothing
end

# What the module has to know of a list, with the lengths in the example.
function _list_layout(ports, key, x)
    levels, path = String[], key
    while true
        push!(levels, string("[", join(map(length, x), ", "), "]"))
        path *= " entries"
        x isa ProceduresDevice.NestedLists || break
        x = ProceduresDevice._end_to_end(eltype(eltype(x)), x)
    end
    class = only(p.class for p in ports if p.key == path)
    string("{ key: ", repr(key), ", type: ", repr(string(class)), ", shared: ", !any(p -> p.key == key * " before", ports),
        ", levels: [", join(levels, ", "), "] }")
end

const _LISTS = raw"""
// The arrays of each list one after the other, and where each of them ends. If every
// item has a list, also how many arrays stand before an item's, and how many it has.
function flatLists(inputs) {
  const flat = {}, numbers = (x) => ArrayBuffer.isView(x) || (Array.isArray(x) && !x.some((y) => typeof y === "object"));
  for (const { key, type, shared, levels } of LAYOUT.lists) {
    const given = find(inputs, key);
    if (given === undefined) continue;
    const lists = shared ? [given] : given;
    function invalid() {
      const shape = shared ? "one array" : "an array with one array for each item, each";
      throw new Error(`"${key}" is ${shape}${" of arrays".repeat(levels.length)} of numbers`);
    }
    if (!Array.isArray(lists) || !lists.every(Array.isArray)) invalid();
    let path = key, arrays = lists, ends;
    for (let d = 0; d < levels.length; d++) {
      arrays = arrays.flat();
      if (!arrays.every(d + 1 === levels.length ? numbers : Array.isArray)) invalid();
      ends = new Int32Array(arrays.length);
      arrays.forEach((x, k) => { ends[k] = (k > 0 ? ends[k - 1] : 0) + x.length; });
      flat[path + " ends"] = ends;
      path += " entries";
    }
    // With pairs the entries keep the digits that they have.
    const entries = new (halves("inputs_" + type) === 2 ? Float64Array : ARRAYS[type])(arrays.length > 0 ? ends.at(-1) : 0);
    arrays.forEach((x, k) => entries.set(x, ends[k] - x.length));
    flat[path] = entries;
    if (shared) continue;
    const before = new Int32Array(lists.length);
    for (let i = 1; i < lists.length; i++) before[i] = before[i - 1] + lists[i - 1].length;
    flat[key + " before"] = before;
    flat[key + " count"] = Int32Array.from(lists, (l) => l.length);
  }
  return flat;
}
// Whether every list has as many arrays as in the example, and of the same lengths.
function likeExample(given) {
  return LAYOUT.lists.every(({ key, shared, levels }) => {
    const counts = shared ? null : given[key + " count"].array;
    if (counts && !counts.every((n) => n === levels[0].length)) return false;
    let path = key;
    return levels.every((lengths) => {
      const ends = given[path + " ends"].array, n = lengths.length;
      path += " entries";
      return ends.length === n * (shared ? 1 : counts.length) &&
        ends.every((end, k) => end - (k > 0 ? ends[k - 1] : 0) === lengths[k % n]);
    });
  });
}
"""
