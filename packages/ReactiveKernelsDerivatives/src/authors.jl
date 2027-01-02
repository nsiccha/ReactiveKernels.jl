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
The two for lines out of the modules `found`, with `nothing` for one that is not known. The core keeps
no module for a line that is one bare call, such as `lp = sum(q)` or `lp = q + v`, and none is looked
for in a `scan`. It can stand in any module that is loaded, so a method of each counts then, but those
of Julia and of the packages whose methods the rules know.
"""
function authors_of(found)
    lines = unique!(Module[m for m in found if m isa Module])
    own = filter(!by_convention, unique(roots(lines)))
    any(isnothing, found) ? CodeAround(union(lines, [Main]), union(own, possible_authors())) : CodeAround(lines, own)
end
# Asked for once, until another package is loaded: `by_convention` looks for the file of each.
function possible_authors()
    loaded, last_asked = Base.loaded_modules_array(), get(task_local_storage(), :possible_authors, nothing)
    last_asked !== nothing && last_asked[1] == loaded && return last_asked[2]::Vector{Module}
    found = filter(m -> !by_convention(m) && !is_known_package(m), loaded)
    task_local_storage(:possible_authors, (loaded, found))
    found
end
is_known_package(root) = root in (RK, @__MODULE__) || is_static_arrays(root) ||
    Base.PkgId(root).uuid === Base.UUID("4b169cd9-fc12-43fd-ba39-43e54ed8db7a")  # ReactiveKernelsDistributionKernels

"The modules of the lines of the `recipes`, with `nothing` for one that is not known."
function line_modules!(found, recipes)
    for r in recipes
        recipe_kind(r) === :plate && (line_modules!(found, plate_parts(r).cell.recipes); continue)
        mod = module_of(r)
        ismissing(mod) || written_in!(push!(found, mod), r.source)
    end
    found
end
"""
The same for the parts of a line `x` that come from another one. The core writes a kernel that is
called in a loop into the line. Where a line of that is one bare call, the function itself stands
there. Its other lines are operations, which say their module when `operation!` opens them.
"""
function written_in!(found, x)
    x isa QuoteNode && return written_in!(found, x.value)
    x isa GlobalRef && return Base.moduleroot(x.mod) === RK || by_convention(x.mod) ? found : push!(found, x.mod)
    x isa Function && return Base.moduleroot(home_of(Core.Typeof(x))) === RK ? found : push!(found, nothing)
    x isa Expr || return found
    Meta.isexpr(x, :call) && (x.args[1] isa QuoteNode ? x.args[1].value : x.args[1]) isa Type && push!(found, nothing)
    foreach(a -> written_in!(found, a), x.args)
    found
end

kernel_around(b::Builder) = get(() -> CodeAround([b.mod], [Base.moduleroot(b.mod)]), task_local_storage(), AUTHORS)::CodeAround
"""
From here on code out of the modules `found` is taken apart, that of a function, a kernel or a law which a line
calls. It is the author's too, and stays so to the end of the kernel: what the reverse writes, and whether a
value keeps its type in a loop, is asked when that code is closed again.
"""
function reads_on_in!(b::Builder, found)
    mine = filter(m -> m === nothing || !by_convention(m) && !is_known_package(Base.moduleroot(m)), found)
    haskey(task_local_storage(), AUTHORS) && (isempty(found) || !isempty(mine)) || return
    around, inside = kernel_around(b), authors_of(mine)
    task_local_storage(AUTHORS, CodeAround(union(around.modules, inside.modules), union(around.kernel, inside.kernel)))
    nothing
end

"Where the statement that is written stands: in the kernel, and in the functions it is in."
function code_around(b::Builder)
    lines = kernel_around(b)
    CodeAround(unique!(Module[b.mod, lines.modules..., (home_of(Core.Typeof(first(key))) for key in get(task_local_storage(), OPEN_CALLS, ()))...]), lines.kernel)
end
roots(modules) = map(Base.moduleroot, modules)
"The top modules whose methods count as the author's."
own_roots(around::CodeAround) = union(around.kernel, filter(!by_convention, roots(around.modules)))
own_roots(b::Builder) = own_roots(code_around(b))
