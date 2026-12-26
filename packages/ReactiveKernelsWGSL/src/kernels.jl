# A kernel as a compute shader: as the method whose one step calls it.

function Emission.emission(target::WGSLTarget, ::typeof(wgsl_source), spec::KernelSpec, arguments...; have = spec.have_names,
                           want = spec.want_names, name::Symbol = :kernel, options...)
    Emission.emission(target, wgsl_source, _one_step(spec, arguments, have, want, name), arguments...; options...)
end
Emission.emission(target::WGSLTarget, ::typeof(wgsl_precision), spec::KernelSpec, item::Tuple; options...) =
    Emission.emission(target, wgsl_precision, spec, [item]; options...)
function Emission.emission(target::WGSLTarget, ::typeof(wgsl_precision), spec::KernelSpec, items; have = spec.have_names, want = spec.want_names, options...)
    isempty(items) && throw(ProcedureError("no item to check: give a tuple of inputs, or a vector of them"))
    Emission.emission(target, wgsl_precision, _one_step(spec, Tuple(first(items)), have, want, :kernel), items; options...)
end
function _one_step(spec::KernelSpec, arguments::Tuple, have, want, name::Symbol)
    have, want = map(names -> names isa Symbol ? (names,) : Tuple(names), (have, want))
    callee = KernelCallee(spec; have, want)
    names = callee.inputs
    length(names) == length(arguments) || throw(ProcedureError(
        "the kernel takes ", length(names), " inputs (", join(names, ", "), "), not ", length(arguments)))
    step = Procedures.Call(length(want) == 1 ? only(want) : Tuple(want), callee, names)
    Procedures.Procedure(name; inputs = [n => typeof(a) for (n, a) in zip(names, arguments)], outputs = Tuple(want), body = [step])
end
