# A kernel as a compute shader: as the method whose one step calls it.

"""
    wgsl_source(kernel::KernelSpec, inputs...; have, want, name = :kernel, options...)

The same for a kernel. `have` and `want` choose its inputs and results, as in
[`KernelCallee`](@ref).
"""
function ProceduresWGSL.wgsl_source(spec::KernelSpec, arguments...; have = Tuple(spec.have_names), want = Tuple(spec.want_names),
                                    name::Symbol = :kernel, options...)
    callee = KernelCallee(spec; have = Tuple(have), want = Tuple(want))
    names = callee.inputs
    length(names) == length(arguments) || throw(Procedures.ProcedureError(
        "the kernel takes ", length(names), " inputs (", join(names, ", "), "), not ", length(arguments)))
    step = Procedures.Call(length(want) == 1 ? only(want) : Tuple(want), callee, names)
    p = Procedures.Procedure(name; inputs = [n => typeof(a) for (n, a) in zip(names, arguments)], outputs = Tuple(want), body = [step])
    ProceduresWGSL.wgsl_source(p, arguments...; options...)
end
