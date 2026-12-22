# A procedure for many items at once: every value an item has of its own is
# stacked along a new last axis, and one loop with independent passes runs the
# steps for each item. Many chains of a sampler are the first use.

"""
    batched(procedure; whole = (), count = :items, item = :item, suffix = "_all") -> Procedure

`procedure` applied to every item of a batch. An input named in `whole` is
passed as it is and is the same for all items. Every other input `x` becomes
`x_all`: the values of all items along a new last axis, a vector for numbers.
Every result is stacked the same way and returned under the original result
name. `count` names the new first input, the number of items.

A result that is not an input also becomes an input `x_all`: the array the
results are written into. So every array has its size before the first item
runs, and nothing depends on what a target can find out about sizes.

The steps run once per item in a counted loop whose passes are independent,
so a target may run the items in any order or all at once. Batch after
[`cut_at`](@ref) and before [`update_in_place`](@ref).
"""
function batched(p::Procedure; whole = (), count::Symbol = :items, item::Symbol = :item, suffix = "_all")
    refuse(parts...) = throw(ProcedureError("procedure `", p.name, "` cannot be batched: ", parts...))
    whole = _names(whole)
    _has_storage(p.body) && refuse("it already says where storage is reused; batch first")
    assigned = Set{Symbol}()
    foreach(s -> assigned_in(s, assigned), p.body)
    for n in whole
        n in p.inputs || refuse("`", n, "` is not an input")
        n in assigned && refuse("`", n, "` is assigned, so every item has its own")
    end
    own = [n for n in p.inputs if !(n in whole)]
    results = unique(n for n in p.outputs if !(n in whole))
    isempty(own) && refuse("no input is left that differs between items")
    all_of(n) = Symbol(n, suffix)
    stacked(n) = _stacked_type(type_of(p, n))
    used = Set{Symbol}(v.name for v in p.variables)
    for n in [count; item; map(all_of, union(own, results))]
        n in used && refuse("it already has a value named `", n, "`")
    end
    # An input that no step assigns is returned as it came.
    written = [n for n in results if n in assigned || !(n in p.inputs)]
    body = Step[[ReadSlice(n, all_of(n), item; dimension = ndims(stacked(n))) for n in own];
        p.body;
        [ReplaceSlice(all_of(n), all_of(n), item, n; dimension = ndims(stacked(n))) for n in written]]
    inputs = [count => Int;
        [n in whole ? n => type_of(p, n) : all_of(n) => stacked(n) for n in p.inputs];
        [all_of(n) => stacked(n) for n in results if !(n in p.inputs)]]
    Procedure(Symbol(p.name, :_batched); inputs,
        outputs = [n in whole ? n : all_of(n) for n in p.outputs], output_names = p.output_names,
        body = Step[Repeat(count, body; index = item, independent = true)],
        types = Dict(v.name => v.type for v in p.variables if v.name in assigned || v.name in own))
end
