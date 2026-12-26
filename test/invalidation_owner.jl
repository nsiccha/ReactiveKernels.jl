# Loaded by the fresh processes in which the invalidation tests read Julia's
# log of discarded compiled code.
#
# Whether a method, or the method of a compiled instance, is ReactiveKernels'
# own: defined in the package, in a module inside it (`Procedures`), or in one
# of its extensions, which define for example `prepare_nonallocating`.
# A test that loads a back end's package adds it to `OWNERS`.
const OWNERS = Module[ReactiveKernels]
rk_owned(x) = x isa Core.MethodInstance && rk_owned(x.def)
function rk_owned(m::Method)
    root = m.module
    while root ∉ OWNERS && parentmodule(root) !== root
        root = parentmodule(root)
    end
    root in OWNERS || any(owner -> Base.get_extension(owner, nameof(root)) === root, OWNERS)
end
