# Do the example models still prepare to the same programs?
#
#   julia benchmark/example_programs.jl <before> <after> [--list=<file>] [--only=<text>]
#   julia benchmark/example_programs.jl --write <commit> <directory> [--only=<text>]
#
# `<before>` and `<after>` are commits, or directories that `--write` has made. Write `main`
# once, and compare each branch with that directory. `--only` takes the models whose name
# contains the text.
#
# Each model of ReactiveKernelsPPLExamples with a function `evaluate_..._source` is prepared
# with its own data in five ways:
#   model           as the example does it: 66 of 124 bind their data, 19 bind some of it, and
#                   39 give all of it with each call
#   reused          the same with reused arrays (`prepare_nonallocating`)
#   bound           the density alone with all data bound, as a sampler uses it
#   gradient        the gradient, no data bound
#   bound_gradient  the gradient with all data bound
# The values of the first three are compared to a relative 1e-12.
#
# Each program that differs is printed and is a line of the list, a table with tabs:
#   value     another value
#   program   another program
#   names     the same program but for the numbers in names that Julia generated and the
#             program does not bind, such as the type of a closure
#   stops     an error on one side, or another error
#   missing   no such model on one side
# Programs that stop with the same error on both sides are only counted. The script ends with
# exit code 1 if the list has a line.
#
# Not covered: the models without such a function (`ppl_eight_schools`, `ppl_gibbs`), the
# other example packages, and the JAX, C++, JavaScript and WebGPU exports. `mnist_logistic`
# and `mnist_logistic_optimized` have the few rows of their fixture, not those of their
# benchmark. Not compared: the numbers of a gradient, the contents of bound arrays, and the
# code of the functions that a program calls by name.
#
# In a directory, `<kind>__<model>.txt` is the program as it is compared, `raw/` holds the
# same programs with their own names, and `written.toml` says what was written. Without that
# file a directory is not complete and is refused.

using TOML
const PACKAGES = ("ReactiveKernels", "ReactiveKernelsDerivatives", "ReactiveKernelsPPLExamples")
const FORMAT = 1    # of the files in a directory: raise it when they are written in another way

# --- the programs of one commit, in a process of its own --------------------

function write_programs(out, commit, only)
    @eval using ReactiveKernels, MutatingFunctions, ReactiveKernelsPPLExamples, ReactiveKernelsDerivatives
    Base.invokelatest(write_models, out, commit, only)
end
function write_models(out, commit, only)
    examples, started, sources = ReactiveKernelsPPLExamples, time(), 0
    mkdir(joinpath(out, "raw"))
    for name in sort!(names(examples; all = true); by = string)
        isdefined(examples, name) || continue
        M = getglobal(examples, name)
        M isa Module && M !== examples && parentmodule(M) === examples || continue
        for f in sort!(filter(n -> occursin(r"^evaluate_.*_source$", string(n)), names(M; all = true)); by = string)
            model = replace(string(f), r"^evaluate_|_source$" => "")
            occursin(only, model) || continue
            sources += 1
            write_model(out, model, getglobal(M, f))
        end
    end
    files = filter(endswith(".txt"), readdir(out; join = true))
    stopped = count(f -> startswith(read(f, String), "ERROR"), files)
    versions = Dict(id.name => string(pkgversion(m)) for (id, m) in Base.loaded_modules if pkgversion(m) !== nothing)
    for f in files
        text = read(f, String)
        startswith(text, "ERROR") && println("STOPPED ", chop(basename(f); tail = 4), ": ", first(replace(text, r"\s+" => " "), 200))
    end
    record = Dict("format" => FORMAT, "commit" => commit, "only" => only, "julia" => string(VERSION), "sources" => sources,
        "programs" => length(files) - stopped, "stopped" => stopped, "seconds" => round(Int, time() - started), "versions" => versions)
    write(joinpath(out, "written.toml"), sprint(io -> TOML.print(io, record; sorted = true)))
end
function write_model(out, name, evaluate)
    latest = Base.invokelatest
    made = try latest(evaluate) catch e; e isa InterruptException && rethrow(); e end
    write_one(program, kind) = save(out, kind, name, made isa Exception ? nothing : made.sandbox) do
        made isa Exception && throw(made)
        program()
    end
    called(kernel, args) = (repr(latest(kernel, args...)), kernel)
    write_one("model") do
        called(made.kernel, values(made.inputs))
    end
    write_one("reused") do
        called(latest(prepare_nonallocating, made.kernel, values(made.inputs)...), values(made.inputs))
    end
    write_one("bound") do
        have, data, parameters = latest(inputs_of, made)
        called(latest(prepare, made.model; have, bound = data), values(parameters))
    end
    write_one("gradient") do
        "none", latest(prepare, gradient_of(made.model))
    end
    write_one("bound_gradient") do
        _, data, _ = latest(inputs_of, made)
        "none", latest(prepare, gradient_of(made.model); bound = latest(own_data, made, data))
    end
end
own_inputs(model) = map(v -> v.name, Tuple(Base.invokelatest(plan, model).have))
gradient_of(model) = Base.invokelatest(gradient_kernel, model; active = first(own_inputs(model)))

# The inputs that are parameters. Every other input of an example is data.
const PARAMETERS = (:unconstrained, :μ, :log_τ, :θ, :logit_rate, :log_rate)
# The inputs of the example's kernel, its data and its parameters, from the call in the
# example's source that prepares the kernel.
function inputs_of(made)
    lines = Meta.parseall(made.source).args
    assigned(name) = only(x.args[2] for x in lines if Meta.isexpr(x, :(=), 2) && x.args[1] === name)
    options(x) = Dict(a isa Symbol ? a => a : a.args[1] => a.args[2] for a in only(filter(a -> Meta.isexpr(a, :parameters), x.args)).args)
    call = options(assigned(:docs_example))[:kernel]
    call = call isa Symbol ? assigned(call) : call
    Meta.isexpr(call, :call) && call.args[1] === :prepare && :model in call.args || error("the example's kernel is not made by `prepare(model; ...)`")
    given = Dict(k => Core.eval(made.sandbox, v) for (k, v) in options(call) if k in (:have, :bound))
    have = given[:have] isa Symbol ? (given[:have],) : Tuple(given[:have])
    bound = NamedTuple(pairs(get(given, :bound, (;))))
    live = filter(!in(keys(bound)), have)
    length(live) == length(made.inputs) || error("the example calls its kernel with $(length(made.inputs)) inputs, and it has $live")
    inputs = NamedTuple{live}(Tuple(made.inputs))
    parameters = filter(in(PARAMETERS), live)
    isempty(parameters) && error("no parameter among $live: name it in `PARAMETERS`")
    have, merge(bound, inputs[filter(!in(PARAMETERS), live)]), inputs[parameters]
end
# The data under the names of the model's own inputs, which an example can skip: it gives the
# design matrix, say, and the model is written from a column. The source then has the column.
# An input without data that the density does not read, as for a prediction, stays an input.
function own_data(made, data)
    there, read = names(made.sandbox; all = true), required_input_names(made.model)
    found = Pair{Symbol,Any}[]
    for name in own_inputs(made.model)
        name in PARAMETERS && continue
        haskey(data, name) ? push!(found, name => data[name]) :
            name in there ? push!(found, name => getglobal(made.sandbox, name)) :
            name in read && error("the example has no data for the input `$name` of its model")
    end
    (; found...)
end
function save(program, out, kind, name, sandbox)
    file = string(kind, "__", name, ".txt")
    ispath(joinpath(out, file)) && error("two programs are called ", file)
    texts = try
        value, kernel = program()
        map(shown -> string("VALUE ", value, "\n", sprint(write_kernel, kernel, "program", shown)), (renamed, without_lines))
    catch e
        e isa InterruptException && rethrow()
        text = string("ERROR ", sprint(showerror, e), "\n")
        (text, text)
    end
    # The module in which the example's source ran has a new number in each process.
    same = sandbox === nothing ? texts[1] : replace(texts[1], string(nameof(sandbox)) => replace(string(nameof(sandbox)), r"#\d+$" => "", "#" => ""))
    write(joinpath(out, file), same)
    write(joinpath(out, "raw", file), texts[2])
end

# A program, what it calls or reads by number, and the same for each kernel in that.
is_kernel(x) = nameof(typeof(x)) in (:PreparedKernel, :NonAllocatingKernel)
function write_kernel(io, kernel, label, shown)
    while !is_kernel(kernel) && hasfield(typeof(kernel), :target)
        kernel = getfield(kernel, :target)
    end
    println(io, "# ", label)
    println(io, text_of(shown(code_expr(kernel))))
    inner = collect(Any, ReactiveKernels._cell_kernels(kernel))
    for table in (:callables, :constants), (k, x) in enumerate(values(getfield(kernel, table)))
        x === nothing || println(io, "# ", label, " ", table, "[", k, "] ", what_is(x, shown, inner))
    end
    foreach(((i, k),) -> write_kernel(io, k, string(label, "/", i), shown), enumerate(inner))
end
# A kernel in `x` joins `inner`. An operation in a kernel of a kernel has lost its source: then
# its form, its function and the code that Julia has for that stand here instead.
function what_is(x, shown, inner, depth = 6)
    here(y) = what_is(y, shown, inner, depth - 1)
    fields(y, names) = string("(", join((string(f, " = ", isdefined(y, f) ? here(getfield(y, f)) : "undefined") for f in names), ", "), ")")
    is_kernel(x) && return string("kernel ", length(push!(inner, x)))
    x isa Expr && return text_of(shown(x))
    x isa Union{Number,Symbol,AbstractString,Nothing,Type,Module} && return repr(x)
    x isa AbstractArray && return string(typeof(x), " ", size(x))
    T = typeof(x)
    name = string(parentmodule(T), ".", x isa Function ? nameof(x) : nameof(T))
    x isa Union{KernelSpec,Graph,Plan,Recipe} && return name
    depth > 0 || return string(name, " (its fields are not shown)")
    if x isa ReactiveKernels._KernelSourceOp
        source = getfield(x, :source)
        source isa Union{Nothing,ReactiveKernels._NoKernelSource} && return string("operation", fields(x, (:form, :f, :ignored_throws, :call_identity)))
        return string(text_of(shown(source)), " with ", fields(getfield(x, :f), fieldnames(typeof(getfield(x, :f)))))
    end
    x isa Union{Tuple,NamedTuple} && return fields(x, fieldnames(T))
    code = x isa Function && occursin("#", string(nameof(x))) ? string(" ", join(map(text_of, code_lowered(x; debuginfo = :none)), " ")) : ""
    string(name, isempty(fieldnames(T)) ? "" : fields(x, fieldnames(T)), code)
end
text_of(x) = sprint(print, x; context = (:limit => false, :compact => false))

# `ex` without line numbers, which are those of the checkout. A plate's program inside another
# one is no `Expr`, and its text would hide where its names end.
function without_lines(x)
    x isa ReactiveKernels._PlateProgram && return Expr(:plate_program, without_lines(x.ast), x.axes, x.always_inline)
    x isa ReactiveKernels._PlateBlock && return Expr(:plate_block, without_lines(x.condition), x.axes)
    x isa Expr || return x
    args = x.head === :macrocall ? Any[a isa LineNumberNode ? nothing : a for a in x.args] : filter(a -> !(a isa LineNumberNode), x.args)
    Expr(x.head, Any[without_lines(a) for a in args]...)
end

# `ex` with each name that Julia generated and that `ex` binds replaced by its words and its
# place among them. Two names stay two names. Quoted names, fields, keywords, global names and
# objects stay as they are, and so does a generated name that `ex` does not bind.
function renamed(ex)
    ex = without_lines(ex)
    bound = bound_names!(Set{Symbol}(), ex)
    places = Dict{Symbol,Symbol}()
    name(s) = s in bound ? get!(() -> Symbol(replace(string(s), r"#\d+" => "", "#" => ""), "@", length(places) + 1), places, s) : s
    walk(x) = x isa Symbol ? name(x) : x isa Expr ? Expr(x.head, parts(x)...) : x
    function parts(x)
        x.head in (:quote, :inert) && return x.args
        # The name of a keyword or of a field.
        x.head === :kw && return Any[x.args[1], walk(x.args[2])]
        x.head in (:tuple, :parameters) && return Any[Meta.isexpr(a, :(=), 2) ? Expr(:(=), a.args[1], walk(a.args[2])) : walk(a) for a in x.args]
        Any[walk(a) for a in x.args]
    end
    walk(ex)
end
function bound_names!(bound, x)
    x isa Expr || return bound
    x.head in (:quote, :inert) && return bound
    if x.head in (:function, :->) || x.head === :(=) && Meta.isexpr(x.args[1], (:call, :where))
        bind!(bound, x.args[1])
    elseif x.head === :(=) || x.head === :symboliclabel || x.head === :catch
        bind!(bound, x.args[1])
    elseif x.head === :local
        foreach(a -> bind!(bound, Meta.isexpr(a, :(=)) ? a.args[1] : a), x.args)
    elseif x.head === :let
        foreach(a -> bind!(bound, a), Meta.isexpr(x.args[1], :block) ? x.args[1].args : x.args[1:1])
    elseif x.head === :try && length(x.args) > 1
        bind!(bound, x.args[2])
    end
    fields = x.head in (:tuple, :parameters)
    foreach(a -> bound_names!(bound, fields && Meta.isexpr(a, :(=), 2) ? a.args[2] : a), x.args)
    bound
end
# The names that an assignment to `x` binds, or a definition with the signature `x`.
function bind!(bound, x)
    x isa Symbol && return occursin(r"#\d", string(x)) && push!(bound, x)
    x isa Expr || return
    x.head in (:ref, :.) && return
    x.head in (:(::), :kw, :(=), :..., :where) ? length(x.args) > 0 && bind!(bound, x.args[1]) :
        x.head in (:tuple, :parameters, :call, :block) && foreach(a -> bind!(bound, a), x.args)
    nothing
end

# --- the comparison ---------------------------------------------------------

function record_of(dir)
    file = joinpath(dir, "written.toml")
    isfile(file) || error("$dir has no `written.toml`: it is not complete")
    record = TOML.parsefile(file)
    record["format"] == FORMAT || error("$dir was written by another version of this script. Write it again")
    found = count(endswith(".txt"), readdir(dir))
    found == record["programs"] + record["stopped"] || error("$dir has $found programs, and wrote $(record["programs"] + record["stopped"])")
    record
end
const NUMBER = r"-?\d+\.?\d*(?:[eE][-+]?\d+)?"
function same_value(a, b)
    a == b && return true
    x, y = (parse.(Float64, getfield.(eachmatch(NUMBER, t), :match)) for t in (a, b))
    replace(a, NUMBER => "") == replace(b, NUMBER => "") && length(x) == length(y) &&
        all(((u, v),) -> u == v || abs(u - v) <= 1e-12max(abs(u), abs(v)), zip(x, y))
end
# With every generated name and address by its place: only to tell `names` from `program`.
function by_place(text)
    seen = Dict{String,String}()
    replace(text, r"[\w!#@]*#\d+[\w!#@]*|@0x[0-9a-f]+" => m -> get!(() -> string("@", length(seen) + 1), seen, String(m)))
end
function first_difference(a, b)
    x, y = split(a, '\n'), split(b, '\n')
    at = something(findfirst(i -> x[i] != y[i], 1:min(length(x), length(y))), min(length(x), length(y)) + 1)
    string("line ", at), get(x, at, "the end"), get(y, at, "the end")
end
function compare(before, after, list)
    records = map(record_of, (before, after))
    records[1]["only"] == records[2]["only"] || error("the two directories have other models: `--only` differs")
    println("BEFORE ", records[1]["commit"], "\nAFTER  ", records[2]["commit"])
    for key in ("julia", "versions")
        a, b = (r[key] isa Dict ? r[key] : Dict(key => r[key]) for r in records)
        for name in sort!(collect(union(keys(a), keys(b))))
            startswith(name, "ReactiveKernels") || get(a, name, "") == get(b, name, "") ||
                println("ANOTHER VERSION of ", name, ": ", get(a, name, "none"), " and ", get(b, name, "none"))
        end
    end
    rows, compared, alike = NTuple{6,String}[], Dict{String,Int}(), 0
    for file in sort!(filter!(endswith(".txt"), union(readdir(before), readdir(after))))
        kind, model = String.(split(chop(file; tail = 4), "__"; limit = 2))
        row(what, where, a, b) = push!(rows, (model, kind, what, where, a, b))
        if !all(dir -> isfile(joinpath(dir, file)), (before, after))
            row("missing", "", map(dir -> isfile(joinpath(dir, file)) ? "there" : "missing", (before, after))...)
            continue
        end
        a, b = (read(joinpath(dir, file), String) for dir in (before, after))
        if startswith(a, "ERROR") || startswith(b, "ERROR")
            a == b ? (alike += 1) : row("stops", first_difference(a, b)...)
            continue
        end
        compared[kind] = get(compared, kind, 0) + 1
        (x, p), (y, q) = (split(t, '\n'; limit = 2) for t in (a, b))
        same_value(x, y) || row("value", "", x, y)
        p == q || row(by_place(p) == by_place(q) ? "names" : "program", first_difference(p, q)...)
    end
    short(x) = replace(length(x) > 300 ? string(first(x, 300), " …") : x, '\t' => ' ', '\n' => ' ')
    for (model, kind, what, where, a, b) in rows
        println(uppercase(what), " ", model, " (", kind, isempty(where) ? "" : ", $where", ")")
        println("  before: ", short(a), "\n  after:  ", short(b))
    end
    open(list, "w") do io
        println(io, join(("model", "kind", "what", "where", "before $(records[1]["commit"])", "after $(records[2]["commit"])"), '\t'))
        foreach(r -> println(io, join(short.(r), '\t')), rows)
    end
    println("COMPARED ", isempty(compared) ? "nothing" : join((string(n, " ", kind) for (kind, n) in sort!(collect(compared))), ", "),
        ". Stopped with the same error on both sides: ", alike, ". Different: ", length(unique(first.(rows))), " models. List: ", list)
    isempty(compared) && error("nothing was compared")
    isempty(rows)
end

# --- commits ----------------------------------------------------------------

# The packages of the repository that `PACKAGES` need, with these.
function needed(root)
    found = collect(String, PACKAGES)
    for name in found, d in keys(get(TOML.parsefile(joinpath(root, "packages", name, "Project.toml")), "deps", Dict()))
        d in found || !isdir(joinpath(root, "packages", d)) || push!(found, d)
    end
    found
end
# Writes the programs of each commit into the directory beside it, one commit after the other,
# in environments with the same versions of every other package. A directory appears under its
# name when it is complete.
function write_commits(targets, only)
    root, work = dirname(@__DIR__), mktempdir()
    julia = `$(Base.julia_cmd()) --startup-file=no -t1`
    checkouts, sides = [joinpath(work, string("checkout", i)) for i in eachindex(targets)], ("change", "main")
    foreach(((_, dir),) -> ispath(dir) && error("$dir exists already"), targets)
    try
        commits = [readchomp(`git -C $root rev-parse --verify $(commit * "^{commit}")`) for (commit, _) in targets]
        foreach((c, dir) -> run(`git -C $root worktree add --quiet --detach $dir $c`), commits, checkouts)
        run(`$julia $(joinpath(root, ".github", "ci-test", "environment.jl")) $(joinpath(work, "env")) $(checkouts[1]) $(get(checkouts, 2, "")) $(needed(checkouts[1]))`)
        for (i, (_, dir)) in enumerate(targets)
            part = mkpath(string(rstrip(abspath(dir), '/'), ".part", getpid()))
            try
                run(addenv(`$julia --project=$(joinpath(work, "env", sides[i])) $(@__FILE__) --programs $part $(commits[i]) $only`, "OPENBLAS_NUM_THREADS" => "1"))
                record = record_of(part)
                println("WRITTEN ", commits[i], " from ", record["sources"], " sources: ", record["programs"], " programs, ", record["stopped"], " stopped, ", record["seconds"], " s")
                record["programs"] > 0 || error("no program was written")
                run(`chmod -R a+rX $part`)
                mv(part, dir)
            finally
                rm(part; recursive = true, force = true)
            end
        end
    finally
        foreach(dir -> isdir(dir) && run(`git -C $root worktree remove --force $dir`), checkouts)
    end
end

function main(args)
    option(name, default) = (k = findfirst(startswith("--$name="), args); k === nothing ? default : String(split(args[k], '='; limit = 2)[2]))
    given, only = filter(a -> !startswith(a, "--"), args), option("only", "")
    if "--programs" in args
        write_programs(args[2:4]...)
    elseif "--write" in args
        length(given) == 2 || error("give a commit and a directory")
        write_commits([given[1] => given[2]], only)
    else
        length(given) == 2 || error("give two commits, or directories that `--write` has made")
        work = mktempdir()
        dirs = [isdir(x) ? abspath(x) : joinpath(work, side) for (x, side) in zip(given, ("before", "after"))]
        new = [x => dir for (x, dir) in zip(given, dirs) if !isdir(x)]
        isempty(new) || write_commits(new, only)
        return compare(dirs..., option("list", joinpath(mktempdir(; cleanup = false), "example_programs.tsv")))
    end
    true
end

abspath(PROGRAM_FILE) == @__FILE__() && exit(main(ARGS) ? 0 : 1)
