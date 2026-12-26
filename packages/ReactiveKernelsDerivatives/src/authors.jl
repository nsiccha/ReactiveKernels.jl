# Whose method is the author's. The rules know what Julia's `+` or `sum` computes, and not a
# method that the author has added to it.

# Where a statement stands. `modules` are those of the kernel's own lines and of the functions
# that the statement is in. A method out of one of the top modules `kernel` counts as the author's.
struct CodeAround
    modules::Vector{Module}
    kernel::Vector{Module}
end
const NOWHERE = CodeAround(Module[], Module[])
# The key of the two for the kernel that is taken apart.
const AUTHORS = :ReactiveKernelsDerivatives_authors

"""
The two for a kernel with these `recipes`. The core keeps no module for a line that is one bare
call, such as `lp = sum(q)` or `lp = q + v`, and none is looked for in a `scan`. It can stand in any module that is loaded, so a method
of each counts then, but those of Julia and of the packages whose methods the rules know.
"""
function authors_of(recipes)
    lines = unique!(Module[m for m in line_modules(recipes) if m !== nothing])
    any(isnothing, line_modules(recipes)) || return CodeAround(lines, unique(roots(lines)))
    CodeAround(union(lines, [Main]), union(roots(lines), filter(m -> !by_convention(m) && !is_known_package(m), Base.loaded_modules_array())))
end
line_modules(recipes) = reduce(vcat, (recipe_kind(r) === :plate ? line_modules(plate_parts(r).cell.recipes) : Any[module_of(r)] for r in recipes); init = Any[])
is_known_package(root) = root in (RK, @__MODULE__) || is_static_arrays(root) ||
    Base.PkgId(root).uuid === Base.UUID("4b169cd9-fc12-43fd-ba39-43e54ed8db7a")  # ReactiveKernelsDistributionKernels

"Where the statement that is written stands: in the kernel, and in the functions it is in."
function code_around(b::Builder)
    lines = get(() -> CodeAround([b.mod], [Base.moduleroot(b.mod)]), task_local_storage(), AUTHORS)::CodeAround
    CodeAround(unique!(Module[b.mod; lines.modules; [home_of(Core.Typeof(first(key))) for key in get(task_local_storage(), OPEN_CALLS, ())]]), lines.kernel)
end
roots(modules) = map(Base.moduleroot, modules)
"The top modules whose methods count as the author's."
own_roots(around::CodeAround) = filter(!by_convention, union(around.kernel, roots(around.modules)))
