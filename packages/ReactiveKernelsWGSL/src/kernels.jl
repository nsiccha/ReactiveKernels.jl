# A kernel as a compute shader: as the method whose one step calls it.

"""
    wgsl_source(kernel::KernelSpec, inputs...; have, want, name = :kernel, options...)

The same for a kernel. `have` and `want` choose its inputs and results, as in
[`KernelCallee`](@ref).
"""
function ProceduresWGSL.wgsl_source(spec::KernelSpec, arguments...; have = spec.have_names, want = spec.want_names,
                                    name::Symbol = :kernel, options...)
    ProceduresWGSL.wgsl_source(_one_step(spec, arguments, have, want, name), arguments...; options...)
end
ProceduresWGSL.wgsl_precision(spec::KernelSpec, item::Tuple; options...) = ProceduresWGSL.wgsl_precision(spec, [item]; options...)
function ProceduresWGSL.wgsl_precision(spec::KernelSpec, items; have = spec.have_names, want = spec.want_names, options...)
    isempty(items) && throw(Procedures.ProcedureError("no item to check: give a tuple of inputs, or a vector of them"))
    ProceduresWGSL.wgsl_precision(_one_step(spec, Tuple(first(items)), have, want, :kernel), items; options...)
end
function _one_step(spec::KernelSpec, arguments::Tuple, have, want, name::Symbol)
    have, want = map(names -> names isa Symbol ? (names,) : Tuple(names), (have, want))
    callee = KernelCallee(spec; have, want)
    names = callee.inputs
    length(names) == length(arguments) || throw(Procedures.ProcedureError(
        "the kernel takes ", length(names), " inputs (", join(names, ", "), "), not ", length(arguments)))
    step = Procedures.Call(length(want) == 1 ? only(want) : Tuple(want), callee, names)
    Procedures.Procedure(name; inputs = [n => typeof(a) for (n, a) in zip(names, arguments)], outputs = Tuple(want), body = [step])
end
