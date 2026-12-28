module ExecutionSourceTests
using ReactiveKernels, ReactiveKernelsCpp, Enzyme, Test
const RK = ReactiveKernels

@testset "equivalent graphs disambiguate locals independently of value IDs" begin
    kernels = map((0, 7)) do padding
        graph = Graph()
        for i in 1:padding
            value!(graph, Symbol(:unused, i), Float64)
        end
        ports = map(name -> value!(graph, name, Float64), (:a, :a, :a_2, :__callables__))
        output = value!(graph, :a, Float64)
        add!(graph, ports => output, (x, y, z, w) -> 1000x + 100y + 10z + w)
        prepare(graph; have=ports, want=output)
    end
    @test code_expr(kernels[1]) == code_expr(kernels[2])
    @test typeof(kernels[1].f) === typeof(kernels[2].f)
    # The generated-function cache retains the body; the callable is its type.
    @test Base.issingletontype(typeof(kernels[1].f))
    for kernel in kernels
        @test kernel(1.0, 2.0, 3.0, 4.0) == 1234.0
        @test kernel(4.0, 3.0, 2.0, 1.0) == 4321.0
    end
end

@testset "execution shares code while preserving definition provenance" begin
    mod = Module(gensym(:ExecutionSource))
    Core.eval(mod, :(using ReactiveKernels; shift(x) = x + 1.0))
    definition = :(model(x::Float64) = begin
        value::Float64 = shift(x) + 2.0
        return value
    end)
    specs = [RK._kernel_eval_definition(mod, deepcopy(definition)) for _ in 1:2]
    kernels = [prepare(spec) for spec in specs]
    @test typeof(kernels[1].f) === typeof(kernels[2].f)
    @test typeof(kernels[1].callables) === typeof(kernels[2].callables)
    @test typeof(kernels[1].constants) === typeof(kernels[2].constants)
    @test Base.invokelatest(kernels[1], 2.0) == Base.invokelatest(kernels[2], 2.0) == 5.0
    source = [only(filter(r -> r.op isa RK._KernelSourceOp, spec.graph.recipes)) for spec in specs]
    @test RK._kernel_source_token(source[1].op) !== RK._kernel_source_token(source[2].op)
    # The differentiated callable holds only executable state: the callables
    # table holds each source operation's record (`_KernelSource`), never the
    # operation with its token and module, so Enzyme has no heap reference to
    # prove read-only.
    @test isbitstype(typeof(kernels[1].callables))
    @test isbitstype(typeof(kernels[1].constants))
    for (kernel, original) in zip(kernels, source),
            (entry, recipe) in zip(kernel.callables, kernel.lowered_recipes)
        recipe.op isa RK._KernelSourceOp || continue
        @test entry === nothing || entry === recipe.op.f
        @test !(entry isa RK._KernelSourceOp)
        @test RK.kernel_sourceop_token(recipe.op) === RK._kernel_source_token(original.op)
        @test RK._kernel_endpoint_source_module(recipe.op) === mod
        @test RK._source_parameter_names(recipe.op, recipe.source, length(recipe.inputs)) !==
            nothing
    end
    # Generated-source reuse must still observe ordinary Julia method changes.
    Core.eval(mod, :(shift(x) = 3.0x))
    newer = prepare(RK._kernel_eval_definition(mod, deepcopy(definition)))
    @test Base.invokelatest(newer, 2.0) == 8.0
    @test Base.invokelatest(kernels[1], 2.0) == 8.0
end

@testset "a deep copy shares the modules an authored source holds" begin
    # Source that interpolates a module, such as
    # `Core.GlobalRef(<module>, :name)`: the recipe's authored source holds the
    # module itself, which `deepcopy` refuses. Per-chain copies of prepared
    # kernels deep-copy them (snag `prepared-query-h-b7bd890a`).
    holds(x) = x isa Module || (x isa Expr && any(holds, x.args)) ||
        (x isa QuoteNode && holds(x.value))
    mod = Module(gensym(:ExecutionSource))
    Core.eval(mod, :(using ReactiveKernels; arity(refs) = Float64(length(refs))))
    rebuilt = Expr(:call, GlobalRef(Core, :GlobalRef), Base, QuoteNode(:vect))
    definition = :(model(x::Float64) = begin
        value::Float64 = x + arity(($rebuilt,))
        return value
    end)
    spec = RK._kernel_eval_definition(mod, definition)
    sources = [r.source for r in spec.graph.recipes if holds(r.source)]
    @test !isempty(sources)
    kernel = prepare(spec)
    copied = deepcopy(kernel)
    @test Base.invokelatest(copied, 2.0) == Base.invokelatest(kernel, 2.0) == 3.0
    # The copy owns its expressions and shares the module they hold.
    for (original, copy) in zip(sources,
            [r.source for r in deepcopy(spec).graph.recipes if holds(r.source)])
        @test copy == original && copy !== original
    end
    held = [r.source for r in copied.plan.graph.recipes if holds(r.source)]
    @test !isempty(held) && !any(s -> any(o -> o === s, sources), held)
    modules(x) = x isa Module ? Module[x] : x isa Expr ?
        reduce(vcat, map(modules, x.args); init=Module[]) :
        x isa QuoteNode ? modules(x.value) : Module[]
    @test all(s -> modules(s) == [Base], held)
    # A program that inlines the source holds the module too.
    @test copied.ast == kernel.ast && copied.ast !== kernel.ast
    @test !holds(kernel.ast) || modules(copied.ast) == modules(kernel.ast) == [Base]
    reader = vectorize(spec; batched = :x)
    @test Base.invokelatest(deepcopy(reader), [1.0, 2.0]) ==
        Base.invokelatest(reader, [1.0, 2.0]) == [2.0, 3.0]
    # Every type of the package holding a generated program copies it so.
    holders = filter(names(RK; all = true)) do name
        T = isdefined(RK, name) ? getfield(RK, name) : nothing
        T isa Type || return false
        U = Base.unwrap_unionall(T)
        U isa DataType && !isabstracttype(U) && parentmodule(U) === RK &&
            nameof(U) === name && any(t -> t === Expr, fieldtypes(U))
    end
    @test :PreparedKernel in holders
    @test [name for name in holders
           if which(Base.deepcopy_internal, Tuple{getfield(RK, name), IdDict}).module !==
              RK] == Symbol[]
end

@testset "a copied C++ closure shares its module and owns its source" begin
    mod = Module(gensym(:CopySource))
    payload = Expr(:call, :identity, mod)
    body = Expr(:call, :f, :x, QuoteNode(payload))
    original = ReactiveKernelsCpp._CppClosure(Expr(:->, :x, body), [:x], Any[nothing], body,
                              mod, NamedTuple(), [:f], Any[tuple])
    copied = deepcopy(original)
    @test copied.source_module === mod
    @test copied.source == original.source && copied.source !== original.source
    @test copied.body === copied.source.args[2] && copied.body !== body
    quoted = copied.body.args[3].value
    @test quoted !== payload && quoted.args[2] === mod
    quoted.args[1] = :changed
    copied.captures[1] = identity
    @test payload.args[1] === :identity
    @test only(original.captures) === tuple
end

@testset "constructor sources and reverse-run guards own copied expressions" begin
    mod = Module(gensym(:CopySource))
    shared = Expr(:call, :identity, mod)
    source = Expr(:tuple, shared, QuoteNode(mod), shared)
    original = (RK._BuildRecipeSource(source), RK._PRIndexRun(:runs, [:x, :y], source))
    copied_source, copied_run = deepcopy(original)
    @test copied_source.source == source && copied_source.source !== source
    @test copied_run.guard === copied_source.source
    @test copied_source.source.args[1] === copied_source.source.args[3]
    @test copied_source.source.args[1] !== shared
    @test copied_source.source.args[1].args[2] === mod
    @test copied_source.source.args[2].value === mod
    @test copied_run.metadata === :runs
    @test copied_run.operands == [:x, :y] && copied_run.operands !== original[2].operands
    copied_source.source.args[1].args[1] = :changed
    push!(copied_run.operands, :z)
    @test shared.args[1] === :identity
    @test original[2].operands == [:x, :y]
end

@testset "vectorized readers of fresh identical builds share executable types" begin
    # A rebuilt graph's position readers hold the token-free execution copies
    # `prepare` holds, so a rebuild of one program reuses the reader compiled
    # for the first build (snag `compiled-reader-be3cadbb`).
    mod = Module(gensym(:ExecutionSource))
    Core.eval(mod, :(using ReactiveKernels; shift(x) = x + 1.0))
    definition = :(model(position, shared::Float64) = begin
        invariant::Float64 = 2.0 * shared
        result = shift(position) * invariant
        return result
    end)
    specs = [RK._kernel_eval_definition(mod, deepcopy(definition)) for _ in 1:2]
    kernels = [prepare(spec) for spec in specs]
    positions = [1.0, 2.0, 3.0]
    expected = (positions .+ 1.0) .* 3.0
    schedule = NativeScheduling(; chunk_size = 2)
    for options in ((; reuse = false), (; reuse = true), (; reuse = true, schedule))
        readers = [Base.invokelatest(vectorize, kernel; batched = :position, options...)
                   for kernel in kernels]
        @test typeof(readers[1]) === typeof(readers[2])
        for reader in readers
            @test Base.invokelatest(reader, positions, 1.5) == expected
        end
    end
    # Each reader's lowered recipes still name its own definition.
    source = [first(filter(r -> r.op isa RK._KernelSourceOp, kernel.lowered_recipes))
              for kernel in kernels]
    @test RK.kernel_sourceop_token(source[1].op) !== RK.kernel_sourceop_token(source[2].op)
end

@testset "reader construction compiles once, not once per program" begin
    # The type-stability check and the position-reader constructors read only
    # a kernel's plan and fields; specialized on a large program's kernel type
    # they took a third of its first read (snag `compiled-reader-be3cadbb`).
    function reader(scale)
        graph = Graph()
        x = value!(graph, :x, Float64)
        y = value!(graph, :y, Float64)
        add!(graph, (x,) => y, v -> scale * v + Float64(length(string(scale))))
        vectorize(prepare(graph; have = (x,), want = y); batched = :x, reuse = true)
    end
    count_specializations(f) = sum(m -> count(!isnothing, Base.specializations(m)), methods(f))
    copy_method = which(copy, (RK.BorrowedBatchedKernel,))
    count_specializations(::typeof(copy)) = count(!isnothing, Base.specializations(copy_method))
    readers = [reader(2.0), reader(3)]
    @test typeof(readers[1]) !== typeof(readers[2])
    @test readers[1]([1.0, 2.0]) == [5.0, 7.0]
    @test readers[2]([1.0, 2.0]) == [4.0, 7.0]
    copies = map(copy, readers)
    @test copies[1]([1.0, 2.0]) == [5.0, 7.0]
    before = map(count_specializations, (RK._check_uninferred_values, RK._replica_graph,
                                         RK._borrowed_batch, copy))
    readers = [reader(4.0f0), reader(5//1)]
    copies = map(copy, readers)
    @test copies[2]([1.0, 2.0]) == [9.0, 14.0]
    @test map(count_specializations, (RK._check_uninferred_values, RK._replica_graph,
                                      RK._borrowed_batch, copy)) == before
end

@testset "generated code orders values by declaration, not by identity" begin
    # A value's identity orders by the key of the namespace that allocated it,
    # which differs in every process: values a package image made and values
    # made at run time sorted one way while an image was generated and another
    # at run time, so the image's compiled reader did not apply (snag
    # `compiled-reader-be3cadbb`). Generated code takes the plan's order.
    function in_namespace(f, key)
        previous = RK._VALUE_NAMESPACE[]
        RK._VALUE_NAMESPACE[] = RK.ValueNamespace(UInt(key))
        try
            f()
        finally
            RK._VALUE_NAMESPACE[] = previous
        end
    end
    graph = Graph()
    a = in_namespace(() -> value!(graph, :a, Float64), 2)
    b = in_namespace(() -> value!(graph, :b, Float64), 1)
    c = value!(graph, :c, Float64)
    add!(graph, (a, b) => c, +)
    p = plan(graph; have = (a, b), want = c)
    ids = [RK.canon_id(graph, v.id) for v in (c, b, a)]
    @test sort(ids) != ids[[3, 2, 1]]
    @test RK._declaration_order(p, ids) == ids[[3, 2, 1]]
    @test_throws ArgumentError RK._declaration_order(p, [RK.canon_id(graph, value!(graph, :d, Float64).id)])
end

@testset "generated bodies name globals by their owners" begin
    # A lowering module (a program generator's, or an image's scope module
    # standing in for it) qualifies the globals a body reads; naming them by the
    # bindings they resolve to gives one body in every lowering and process
    # (snag `compiled-reader-be3cadbb`).
    named = Module(:LoweringModule)
    Core.eval(named, :(const data = [1.0]; helper(x) = x))
    scope = RK._kernel_scope_module(Module(gensym(:Image)), named,
        :(reshape(view(data, :), 1) .* Float64(helper(1))))
    for (name, owner) in ((:reshape, Base), (:view, Base), (:(:), Base), (:Float64, Core))
        @test RK._canonical_global(GlobalRef(named, name)) == GlobalRef(owner, name)
        @test RK._canonical_global(GlobalRef(scope, name)) == GlobalRef(owner, name)
    end
    for name in (:data, :helper)
        @test RK._canonical_global(GlobalRef(named, name)) == GlobalRef(named, name)
        @test RK._canonical_global(GlobalRef(scope, name)) == GlobalRef(named, name)
    end
end

@testset "a name imported under another name is named by its owner's binding" begin
    # `import X: f as g` binds `g` to X's `f`; X's own `g`, if any, is another
    # binding. RKPPL's generated module imports `cexpexp as _ppl_cexpexp`, and
    # its bodies read `LogExpFunctions._ppl_cexpexp`, which is undefined.
    parent = Module(gensym(:Aliases))
    Core.eval(parent, Expr(:toplevel, (quote
        module A
            f(x) = x
            g(x) = 2x
            const c = 1
            v = [1.0]
        end
        module M
            import ..A: f as g, f as h, c as d, v as w
            using ..A: f as u
        end
    end).args...))
    A, M = (Base.invokelatest(getglobal, parent, n) for n in (:A, :M))
    f = Base.invokelatest(getglobal, A, :f)
    for name in (:g, :h, :u)
        @test RK._canonical_global(GlobalRef(M, name)) == GlobalRef(A, :f)
        @test RK._global_value(M, name) === Some(f)
        @test RK._global_isconst(M, name)
    end
    for name in (:d, :w)
        ref = RK._canonical_global(GlobalRef(M, name))
        @test Base.invokelatest(getglobal, ref.mod, ref.name) ===
            Base.invokelatest(getglobal, M, name)
    end
end

@testset "lowering reads a module's names as Julia resolves them, binding none" begin
    # Before Julia 1.12 the first read of a name a module has only from a
    # `using` binds it to that import for good, and the module can then not
    # define the name (snag `docs-distributio-30373f1f`). Each reader answers
    # what `Base.binding_module` answers in a twin module that binds the name.
    function readers(usings)
        parent = Module(gensym(:Bindings))
        Core.eval(parent, Expr(:toplevel, (quote
            module A
                export f, c, shared, unset
                f(x) = x
                const c = 1
                const shared = 2
            end
            module B
                export c, shared, g
                const c = 3
                const shared = 2
                g = 4
            end
            module Reexport
                using ..A
                export f
            end
            module X
                export h
            end
            module Y
                using ..X
                export h
            end
        end).args...))
        latest(name) = Base.invokelatest(getglobal, parent, name)
        Core.eval(latest(:X), :(using ..Y))
        twins = map((:Reader, :Twin)) do name
            Core.eval(parent, Meta.parse(
                "module $name; using " * join(("..$u" for u in usings), ", ") * "; end"))
        end
        latest(:Reexport), twins...
    end
    # What `name` denotes in `m`, binding it.
    resolve(m, name) = (Base.binding_module(m, name), isdefined(m, name) ?
        Some(getglobal(m, name)) : nothing, isdefined(m, name) && isconst(m, name))
    cases = [
        ((:A,), (:f, :c, :shared, :unset, :g, :absent)),
        ((:A, :B), (:c, :f, :g)),              # `c` is ambiguous
        ((:Reexport,), (:f,)),                 # an export Reexport has only from a `using`
        ((:Reexport, :A), (:f,)),
        ((:X,), (:h,)),                        # imports that cycle without a definition
    ]
    # One constant two imports export; Julia 1.12 names no owner for it.
    VERSION < v"1.12.0-" && push!(cases, ((:A, :B), (:shared,)), ((:B, :A), (:shared,)))
    for (usings, names) in cases, name in names
        reexport, reader, twin = readers(usings)
        owner = RK._binding_owner(reader, name)
        value = RK._global_value(reader, name)
        isconstant = RK._global_isconst(reader, name)
        @static if VERSION < v"1.12.0-"
            @test !Base.isbindingresolved(reader, name)
            @test !Base.isbindingresolved(reexport, :f)
        end
        resolved = redirect_stderr(() -> Base.invokelatest(resolve, twin, name), devnull)
        # A name that denotes no binding answers the module itself.
        @test (owner === reader ? twin : owner) === resolved[1]
        @test value === resolved[2]
        @test isconstant === resolved[3]
        Core.eval(reader, :($name = :own))
        @test RK._global_value(reader, name) === Some(:own)
    end
end

@testset "a constant two imports export as one value reads it" begin
    # Two `using`s export distinct constant bindings of one value (one
    # object: Julia compares the stored values by identity, and a small `Int`
    # is one cached box). Julia 1.10 and 1.11 name the oldest import its
    # owner; from 1.12 `Base.binding_module` throws "Constant binding was
    # imported from multiple modules". A body reading the name reads its
    # value either way.
    parent = Module(gensym(:SharedConstants))
    Core.eval(parent, Expr(:toplevel, (quote
        module A
            export shared
            const shared = 2
        end
        module B
            export shared
            const shared = 2
        end
        module R
            using ..A, ..B
        end
    end).args...))
    R = Base.invokelatest(getglobal, parent, :R)
    Core.eval(R, :(using ReactiveKernels))
    @test RK._global_value(R, :shared) === Some(2)
    @test RK._global_isconst(R, :shared)
    ref = RK._canonical_global(GlobalRef(R, :shared))
    @test Base.invokelatest(getglobal, ref.mod, ref.name) === 2
    Core.eval(R, :(@kernel scaled(x) = begin
        value = shared .* x
        return value
    end))
    kernel = Core.eval(R, :(prepare(scaled; have = (:x,), want = :value)))
    @test Base.invokelatest(kernel, [1.5, -0.5]) == [3.0, -1.0]
end

@testset "a kernel another module lowered leaves this module's names free" begin
    # A docs page prepared the uniform example after another module had lowered
    # the same kernel; comparing the two modules' bindings for its branch
    # closure, which has a parameter `lower`, bound the page's `lower` to the
    # exported `ReactiveKernels.lower`, and `lower = -1.0` then failed (snag
    # `docs-distributio-30373f1f`). The closure is still shared.
    source = :(@kernel bounded(lower::Float64, upper::Float64) = begin
        ccdf(x::Float64)::Float64 =
            x < lower ? 1.0 : (x >= upper ? 0.0 : (upper - x) / (upper - lower))
    end)
    modules = [Module(gensym(:BoundedPage)) for _ in 1:2]
    kernels = map(modules) do mod
        Core.eval(mod, :(using ReactiveKernels))
        Core.eval(mod, deepcopy(source))
        Core.eval(mod, :(prepare(bounded.ccdf; have = (:x, :lower, :upper), want = :ccdf)))
    end
    @test typeof(kernels[1].callables) === typeof(kernels[2].callables)
    for mod in modules
        Core.eval(mod, :(lower = -1.0))
        @test Base.invokelatest(getglobal, mod, :lower) === -1.0
    end
    for kernel in kernels
        @test Base.invokelatest(kernel, 0.5, -1.0, 2.0) == 0.5
        @test Base.invokelatest(kernel, -2.0, -1.0, 2.0) == 1.0
        @test Base.invokelatest(kernel, 3.0, -1.0, 2.0) == 0.0
    end
end

# A macro gives the author's function a generated name. Two kernels whose texts differ only in it
# are two computations, and a closure that Julia lowers takes the type of an earlier one with the
# same text: the second kernel called the function of the first, without an error.
@testset "a function with a generated name is the one the kernel calls" begin
    fresh() = (mod = Module(gensym(:Generated)); Core.eval(mod, :(using ReactiveKernels)); mod)
    function kernel(mod, body, factor; later = false, T = Vector{Float64})
        f, k = gensym(:scaled), gensym(:k)
        define() = Core.eval(mod, :(@noinline $f(x::$T) = $factor * x[1]))
        later || define()
        Core.eval(mod, :(@kernel $k(x::$T) = begin; q::Float64 = $(body(f)); end))
        later && define()
        spec = Base.invokelatest(getglobal, mod, k)
        Base.invokelatest(Base.invokelatest(prepare, spec), T([1.0]))
    end
    attempt(f) = :(try; $f(x); catch; -1.0; end)
    inner(f) = :(begin; h(z) = $f(z) + 0.0; h(x); end)
    # The macro call hides what the text assigns.
    checked(f) = :(begin; h(z) = $f(z) + 0.0; @assert true; h(x); end)
    for body in (attempt, inner, checked), together in (true, false), later in (false, true)
        mod = fresh()
        @test [kernel(together ? mod : fresh(), body, c; later) for c in (2.0, 3.0)] == [2.0, 3.0]
    end
    # The name of the function is also one of the text's own variables.
    renamed(f) = :(let $f = $f; h(z) = $f(z) + 0.0; h(x); end)
    argument(f) = :(begin; h($f) = $f + 0.0; h($f(x)); end)
    default(f) = :(begin; h(z; $f = $f) = $f(z) + 0.0; h(x); end)
    for body in (renamed, argument, default)
        mod = fresh()
        @test [kernel(mod, body, c) for c in (2.0, 3.0)] == [2.0, 3.0]
    end
    mod = fresh()
    @test kernel(mod, inner, 2.0) == 2.0
    @test kernel(mod, inner, 3.0; T = Vector{Float32}) == 3.0

    # In a scan's step, beside a function that writes.
    scanned = map((1.0, 10.0)) do factor
        changes, reads, k = gensym(:changes), gensym(:reads), gensym(:k)
        Core.eval(mod, :(@traceable $changes(x::Vector{Float64}) = (x[1] += 1; $factor * x[1])))
        Core.eval(mod, :(@traceable $reads(x::Vector{Float64}) = 1000 * $factor * x[1]))
        Core.eval(mod, :(@kernel $k(x::Vector{Float64}, y::Vector{Float64}) = begin
            q::Vector{Float64} = scan(y, Ref(x), Ref(y); init = 0.0) do c, yi, x, y
                n = $changes(x) * yi + $reads(x) + sum(v -> v * yi, y)
                (n, n)
            end
        end))
        spec = Base.invokelatest(getglobal, mod, k)
        only(Base.invokelatest(Base.invokelatest(prepare, spec), [1.0], [1.0]))
    end
    @test scanned == (2003.0, 20021.0)

    # A generated keyword reaches the function that is called.
    Core.eval(mod, :(keyword(; given...) = first(keys(given))))
    names = [gensym(:a), gensym(:a)]
    @test map(names) do a
        k = gensym(:k)
        Core.eval(mod, :(@kernel $k(x::Vector{Float64}) = begin; q::Symbol = (h($a) = $a; h(x); keyword(; $a = x[1])); end))
        Base.invokelatest(Base.invokelatest(prepare, Base.invokelatest(getglobal, mod, k)), [1.0])
    end == names

    # So does a generated field.
    @test map(names) do a
        fields, k = gensym(:fields), gensym(:k)
        Core.eval(mod, :(const $fields = NamedTuple{$(Tuple(names))}((1.0, 2.0))))
        Core.eval(mod, :(@kernel $k(x::Vector{Float64}, given) = begin; q::Float64 = (h(z) = ((; $a) = z; $a + 0.0); h(given)); end))
        spec = Base.invokelatest(getglobal, mod, k)
        Base.invokelatest(Base.invokelatest(prepare, spec), [1.0], Base.invokelatest(getglobal, mod, fields))
    end == [1.0, 2.0]

    # Generated names of the text's own variables still give one type for every build.
    for body in ((h, z) -> :(begin; $h($z) = $z[1] + 1.0; $h(x); end),
                 (h, z) -> :(begin; function $h($z)::Float64; $z[1] + 1.0; end; $h(x); end),
                 (h, z) -> :(begin; $h = (y; $z = 1.0) -> y[1] + $z; $h(x); end),
                 (h, z) -> :(begin; $h($z) = @inbounds $z[1] + 1.0; $h(x); end),
                 (h, z) -> :(begin; $h(y) = y + 1.0; ($z = x[1]) > 0 ? $h($z) : 0.0; end))
        types = map(1:2) do _
            k = gensym(:k)
            Core.eval(mod, :(@kernel $k(x::Vector{Float64}) = begin; q::Float64 = $(body(gensym(:h), gensym(:z))); end))
            typeof(Base.invokelatest(prepare, Base.invokelatest(getglobal, mod, k)))
        end
        @test types[1] === types[2]
    end
end

@testset "branch metadata preserves host branch behavior" begin
    call(x, scale) = scale > 0 ? x * log(scale) : -x
    branch = RK._KernelBranch(Val((2,)), Val((1, 2)), Val((1,)), call,
        scale -> scale > 0, (x, scale) -> x * log(scale), x -> -x)
    op = RK._KernelSourceOp(Val(gensym(:branch)), Val(:fused), branch)
    @test RK.kernel_sourceop_token(op) isa Symbol
    @test op.f isa RK._KernelBranch
    @test [op(x, 2.0) for x in (2.0, 3.0)] ≈ [2.0, 3.0] .* log(2.0)
    @test [op(x, -2.0) for x in (2.0, 3.0)] == [-2.0, -3.0]
    # The table holds the metadata, which runs the same.
    @test [branch(x, 2.0) for x in (2.0, 3.0)] ≈ [2.0, 3.0] .* log(2.0)
end

@testset "an embedded branch leaves its arm graphs out" begin
    # An ordinary branch whose arms are calls carries arm graphs
    # (`then_spec`/`else_spec`, `_kernel_expand`). A body that splices the
    # branch's source operation (a censored location-scale observation's lazy
    # arm, say) embeds an execution copy of it. The graphs hold mutable tables
    # and their build's value ids: copied, they reached state, the operation was
    # embedded as it is, and every build of one program compiled that body again
    # (snag `rk-0-1-206-every-58bdc046`).
    definition = :(model(x::Float64, scale::Float64) = begin
        z::Float64 = scale == 0 ? inv(scale) : sqrt(x) / scale
        return z
    end)
    ops = map(1:2) do _
        mod = Module(gensym(:ExecutionSource))
        Core.eval(mod, :(using ReactiveKernels))
        spec = RK._kernel_eval_definition(mod, deepcopy(definition))
        only(r.op for r in spec.graph.recipes
             if r.op isa RK._KernelSourceOp && r.op.f isa RK._KernelBranch)
    end
    @test all(op -> op.f.then_spec !== nothing && op.f.else_spec !== nothing, ops)
    copies = map(ops) do op
        c = RK._ExecutionCopier()
        copied = RK._execution_copy(c, op)
        @test !c.stateful
        copied
    end
    @test all(c -> c.f.then_spec === nothing && c.f.else_spec === nothing, copies)
    # Lowering reads the original operation, which keeps its graphs.
    @test all(op -> op.f.then_spec !== nothing, ops)
    # One body id for both builds, and the copy runs as the original does.
    id(x) = RK.RuntimeGeneratedFunctions.expr_to_id(Expr(:call, QuoteNode(x)))
    @test id(copies[1]) == id(copies[2])
    for args in ((4.0, 2.0), (4.0, 0.0), (0.0, 4.0))
        @test isequal(copies[1](args...), ops[1](args...))
    end
end

@testset "runtime source conversion preserves lexical captures" begin
    function make(offset)
        @kernel captured(x::Float64) = begin
            y::Float64 = x + offset
            return y
        end
    end
    a, b = prepare(make(1.0)), prepare(make(4.0))
    @test typeof(a.callables) === typeof(b.callables)
    @test a(2.0) == 3.0
    @test b(2.0) == 6.0
    function make_ref(offset)
        @kernel captured_ref(x::Float64) = begin
            y::Float64 = x + offset[]
            return y
        end
    end
    offset = Ref(1.0)
    live = prepare(make_ref(offset))
    @test live(2.0) == 3.0
    offset[] = 4.0
    @test live(2.0) == 6.0
    @test only(only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(live),
        Enzyme.Active, Enzyme.Active(2.0)))) == 1.0
end
end

@testset "legacy source wrappers retain their constructor contract" begin
    legacy = ReactiveKernels._KernelSourceOp(Val(:legacy), Val(:fused), identity)
    @test legacy(2) == 2
    @test ReactiveKernels._kernel_source_call(legacy, 2) == 2
    # The legacy constructor has no throw-stripped alternate body.
    @test legacy.ignored_throws === nothing
    @test ReactiveKernels._kernel_ignore_throw_op(legacy) === legacy
end
