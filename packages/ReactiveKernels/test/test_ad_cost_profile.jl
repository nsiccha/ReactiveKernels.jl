using DifferentiationInterface
import Enzyme
import Profile
using ReactiveKernels
using Test

# `ad_cost_profile`: statement scopes in compiled programs, and a profile of
# a prepared program's value and native-Reverse gradient split by statement.

@testset "statement scopes in compiled programs" begin
    RK = ReactiveKernels
    # A scope around each statement that assigns; binding lists, iteration
    # specifications and signatures stay as they are, and a block's last
    # statement, whose value the block returns, stays unwrapped.
    ast = :(function (a, b)
        x = a + 1
        y = let z = x
            w = z * 2
            w + b
        end
        for i in 1:3, j in 1:2
            out[i] = i + j
            print(i)
        end
        var"##plate_term#12" = x
        (p, q) = (x, y)
        r = p + q
    end)
    marked = RK._source_markers(ast)
    names(ex) = (found = String[]; walk(x) = (RK._is_source_scope(x) &&
        push!(found, String(x.args[2])[4:end]); x isa Expr && foreach(walk, x.args));
        walk(ex); found)
    @test names(marked) == ["(other statements)", "x", "y", "w", "out", "plate_term", "p, q"]
    @test marked.args[1] == ast.args[1]
    # Marking is idempotent, and stripping restores the expression.
    @test RK._source_markers(marked) == marked
    @test RK._strip_source_markers(marked) == ast
    # A scoped program computes what the program computes.
    out = zeros(3)
    scoped = Core.eval(@__MODULE__, RK._source_markers(:((a, b, out) -> begin
        x = a + 1
        y = let z = x
            w = z * 2
            w + b
        end
        for i in 1:3, j in 1:2
            out[i] = i + j
        end
        r = y + 1
    end)))
    @test Base.invokelatest(scoped, 1, 2, out) == 7
    @test out == [3.0, 4.0, 5.0]

    # A prepared kernel's compiled program carries scopes; its displayed
    # code and the source the package reads back do not.
    spec = @kernel marked_kernel(theta, x) = begin
        mu = theta[1] .+ theta[2] .* x
        total = sum(abs2, mu)
    end
    k = prepare(spec; have = (:theta, :x), want = :total)
    native = RK._native_generated_function(k.f isa RK._ArrayFunction ? k.f.native : k.f)
    @test RK._has_source_markers(RK.RuntimeGeneratedFunctions.get_expression(native))
    @test !RK._has_source_markers(RK._program_expression(native))
    @test !RK._has_source_markers(code_expr(k))
    @test k([0.5, 2.0], [1.0, -1.0, 3.0]) == sum(abs2, 0.5 .+ 2.0 .* [1.0, -1.0, 3.0])
end

@testset "statement file names count bytes, including rk:" begin
    RK = ReactiveKernels
    file(name) = String(RK._source_scope(name).args[2])
    limit = RK._SOURCE_SCOPE_BYTES
    fits = "a"^(limit - ncodeunits("rk:"))
    @test file(fits) == "rk:" * fits
    @test ncodeunits(file(fits * "b")) <= limit

    # Fewer characters than the limit, but more bytes. A cut through a λ
    # must leave valid UTF-8, and distinct statements must keep distinct names.
    prefix = "λ"^140
    label = file(prefix * "a")
    @test startswith(label, "rk:λ") && occursin("…", label)
    @test isvalid(label) && ncodeunits(label) <= limit <= 255
    @test label == file(prefix * "a")
    @test label != file(prefix * "b")
end

_profile_components(x) = (x^2, 2x, 3x, 4x, 5x, 6x, 7x, 8x)

@testset "reverse gradient with a long statement label" begin
    # The eight names and their separators exceed 255 bytes together.
    spec = @kernel long_statement(x) = begin
        (first_component_before_scaling, second_component_before_scaling,
         third_component_before_scaling, fourth_component_before_scaling,
         fifth_component_before_scaling, sixth_component_before_scaling,
         seventh_component_before_scaling, eighth_component_before_scaling) =
            _profile_components(x)
        total = first_component_before_scaling + second_component_before_scaling +
                third_component_before_scaling + fourth_component_before_scaling +
                fifth_component_before_scaling + sixth_component_before_scaling +
                seventh_component_before_scaling + eighth_component_before_scaling
    end
    k = prepare(spec; have = (:x,), want = :total)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), 2.0; active = :x)
    for x in (2.0, -1.0)
        @test ad_value_and_gradient(ad, x) == (x^2 + 35x, 2x + 35)
    end
end

@testset "sampling budget counts running observations of the calling thread" begin
    # Each retry appends whole blocks so that their stack frames can be read
    # once. A sleeping stack and a running stack on another thread count zero.
    running = Profile.add_fake_meta(UInt[0x110, 0]; threadid = 1)
    other = Profile.add_fake_meta(UInt[0x120, 0]; threadid = 2)
    sleeping = copy(running)
    sleeping[end - Profile.META_OFFSET_SLEEPSTATE] = 2
    kept = UInt[]
    @test ReactiveKernels._append_running_samples!(kept, vcat(sleeping, other), 1) == 0
    for _ in 1:2
        @test ReactiveKernels._append_running_samples!(kept, vcat(other, running, sleeping), 1) == 1
    end
    @test kept == vcat(running, running)

    x = Ref(1.0)
    f() = (x[] = sqrt(1.0 + x[]))
    before = Profile.init()
    profile(; kwargs...) = ad_cost_profile(f, f; allocations = false, kwargs...)
    # A one-nanosecond first window cannot supply eight samples at 100 µs
    # intervals. Reaching the target exercises additional windows for both passes.
    # A pass that reaches its target does not warn.
    p = @test_logs min_level = Base.CoreLogging.Warn profile(;
        seconds = 1e-9, min_samples = 8, max_sample_seconds = 2)
    @test p.primal_samples >= 8 && p.gradient_samples >= 8
    @test sum(part.primal_samples for part in p.parts) == p.primal_samples
    @test sum(part.gradient_samples for part in p.parts) == p.gradient_samples
    @test Profile.init() == before
    # An exhausted cap returns the samples it has, even if the target is
    # unreachable, and each pass that falls short says so with its count.
    capped = @test_logs (:warn, r"the value pass collected \d+ running samples? of its thread") (
        :warn, r"the gradient pass collected \d+ running samples? .*JuliaLang/julia#65482"s) profile(;
        seconds = 0.005, min_samples = typemax(Int), max_sample_seconds = 0.01)
    @test capped.profiled && max(capped.primal_samples, capped.gradient_samples) < typemax(Int)
    @test !profile(; seconds = 0.01, threshold = Inf, min_samples = 8).profiled
    @test_throws ArgumentError profile(; min_samples = -1)
    @test_throws ArgumentError profile(; seconds = 0.1, max_sample_seconds = 0.01)
    @test_throws ArgumentError profile(; seconds = Inf)
    @test_throws ArgumentError profile(; max_sample_seconds = Inf)
    @test_throws ErrorException ReactiveKernels._running_profile_data(
        () -> error("profiled call failed"), 1.0, 8, 1.0)
    @test Profile.init() == before
    @test !Profile.is_running()
end

@testset "sample labels" begin
    RK = ReactiveKernels
    frame(func, file) = Base.StackTraces.StackFrame(Symbol(func), Symbol(file), 1)
    @test RK._sample_label([frame("exp", "special/exp.jl"), frame("macro expansion", "./rk:plate_heavy"),
                            frame("macro expansion", "./rk:total")]) == "plate_heavy"
    @test RK._sample_label([frame("jl_gc_collect", "gc.c"), frame("f", "x.jl")]) ==
        "(garbage collection)"
    @test RK._sample_label([frame("f", "x.jl")]) == "(outside generated code)"
    # A program compiled for a recipe (a rule's `q = exp(-abs(x))`) runs in
    # the statement that calls the rule: its program scope defers to it.
    @test RK._sample_label([frame("exp", "special/exp.jl"),
                            frame("macro expansion", "./rk:(other statements)"),
                            frame("rule", "derivative_rules.jl"),
                            frame("macro expansion", "./rk:plate_value"),
                            frame("macro expansion", "./rk:(other statements)")]) == "plate_value"
    # With no statement around it, a program scope still takes the sample.
    @test RK._sample_label([frame("exp", "special/exp.jl"),
                            frame("macro expansion", "./rk:(other statements)"),
                            frame("f", "x.jl")]) == "(other statements)"
end

# Snag `ad-derivative-re-ad950539`: Julia gave a scope's own location no line,
# and readers that keep only frames with a line (Enzyme's report of a
# derivative) dropped it; native debug info also kept the previous location
# for a line-0 one. A line node without a file after `push_loc` and after
# `pop_loc` gives each scope line 1: one frame per statement.
@noinline traced_frames(x) = (stacktrace(backtrace()), x)
@kernel traced_statements(a::Float64) = begin
    first_frames = traced_frames(a)
    second_frames = traced_frames(a + 1)
    total = (first_frames, second_frames)
end

@testset "statement scopes have a frame with a line" begin
    RK = ReactiveKernels
    ast = :((a, b) -> begin
        x = a + 1
        y = x * b
        y
    end)
    marked = RK._source_markers(ast)
    # Every scope opens and closes with the line node.
    scoped = Tuple{Symbol,Any,Any}[]
    walk(x) = x isa Expr && (x.head === :block && foreach(eachindex(x.args)) do i
            RK._is_source_scope(x.args[i]) || return
            close = findnext(RK._is_scope_end, x.args, i)
            push!(scoped, (x.args[i].args[2], get(x.args, i + 1, nothing),
                           get(x.args, close + 1, nothing)))
        end; foreach(walk, x.args))
    walk(marked)
    @test first.(scoped) == Symbol.(["rk:(other statements)", "rk:x", "rk:y"])
    @test all(s -> s[2] == LineNumberNode(1, nothing), scoped)
    # The program's scope ends the function; a statement's is followed by one.
    @test all(s -> s[3] == LineNumberNode(1, nothing), scoped[2:end])
    @test RK._strip_source_markers(marked) == ast
    @test RK._source_markers(marked) == marked
    # A scope written before its line nodes existed is still read.
    old = Expr(:block, RK._source_scope("x"), :(x = 1), RK._SOURCE_SCOPE_END, :x)
    @test RK._strip_source_markers(old) == Expr(:block, :(x = 1), :x)

    # In a compiled program each statement is one frame at line 1, inside the
    # program's own, and no other statement's frame encloses it.
    k = prepare(traced_statements; have = (:a,), want = :total)
    first_frames, second_frames = first.(k(0.5))
    scopes(frames) = [(RK._marker_label(f), f.line) for f in frames if RK._marker_label(f) !== nothing]
    @test scopes(first_frames) == [("first_frames", 1), ("(other statements)", 1)]
    @test scopes(second_frames) == [("second_frames", 1), ("(other statements)", 1)]
    @test RK._sample_label(second_frames) == "second_frames"
end

@testset "leaving a nested assignment restores the enclosing statement" begin
    RK = ReactiveKernels
    ast = :((a, b) -> begin
        outer = let x = a - b
            inner = $traced_frames(x)
            (inner, $traced_frames(x + b))
        end
        adjacent = $traced_frames(a * b)
        (outer..., adjacent, $traced_frames(b))
    end)
    # Keep the original line nodes, including the ones between assignments.
    marked = RK._generated_scope_lines(RK._source_markers(ast))
    @test RK._strip_source_markers(marked) == ast
    f = RK._compile_as_written(ast)
    @test RK._program_expression(f) == RK._strip_source_markers(RK._stored_expression(f))
    @test !RK._has_source_markers(RK._program_expression(f))
    results = f(3.0, 2.0)
    @test last.(results) == (1.0, 3.0, 6.0, 2.0)
    @test map(r -> RK._sample_label(first(r)), results) ==
          ("inner", "outer", "adjacent", "(other statements)")
end

@testset "plate and literal calls keep the first and last live locations" begin
    RK = ReactiveKernels
    f = RK._compile_as_written(:(a -> begin
        one = $traced_frames(a)
        two = $traced_frames(a + 1)
        (one, two, $traced_frames(a + 2))
    end))
    for results in (RK._PlateCall(f)(3.0), RK._literal_body_call(f, 3.0))
        @test last.(results) == (3.0, 4.0, 5.0)
        @test map(r -> RK._sample_label(first(r)), results) ==
              ("one", "two", "(other statements)")
        for (r, name) in zip(results, ("one", "two"))
            @test [(RK._marker_label(fr), fr.line) for fr in first(r)
                   if RK._marker_label(fr) !== nothing] == [(name, 1), ("(other statements)", 1)]
        end
    end
end

@testset "samples spent managing memory, collecting and in called functions" begin
    RK = ReactiveKernels
    frame(func, file; c = false) =
        Base.StackTraces.StackFrame(Symbol(func), Symbol(file), 1, nothing, c, false, UInt64(0))
    marker(name) = frame("macro expansion", "./rk:" * name)
    # A collection counts as garbage collection even inside a statement: which
    # statement's allocation starts one is not the statement's cost.
    @test RK._sample_info([frame("gc_sweep_page", "gc.c"; c = true),
                           frame("_jl_gc_collect", "gc.c"; c = true),
                           frame("jl_gc_pool_alloc_inner", "gc.c"; c = true), marker("mu")]) ==
        ("(garbage collection)", false, nothing)
    # Allocation alone is not a collection; it is the statement's memory time.
    @test RK._sample_info([frame("jl_gc_pool_alloc_inner", "gc.c"; c = true),
                           frame("ijl_alloc_array_1d", "array.c"; c = true),
                           frame("Array", "boot.jl"), marker("mu")]) == ("mu", true, nothing)
    # The C library's allocator, named or (without its symbols) not.
    @test RK._sample_info([frame("_int_malloc", "/lib/libc.so.6"; c = true),
                           marker("(other statements)")]) == ("(other statements)", true, nothing)
    @test RK._sample_info([frame("", "/lib/x86_64-linux-gnu/libc.so.6"; c = true),
                           frame("", "/lib/x86_64-linux-gnu/libc.so.6"; c = true),
                           marker("inbounds_value")]) == ("inbounds_value", true, nothing)
    @test RK._sample_info([frame("__libc_free", "libc.so.6"; c = true), frame("f", "/x/f.jl")]) ==
        ("(outside generated code)", true, "f (f.jl)")
    # A named C-library function that does not manage memory, and arithmetic,
    # are not memory time.
    @test RK._sample_info([frame("clock_gettime", "/lib/libc.so.6"; c = true), marker("mu")]) ==
        ("mu", false, nothing)
    @test RK._sample_info([frame("exp", "./special/exp.jl"), marker("mu")]) == ("mu", false, nothing)
    # The statement's outermost call into a function neither Julia's nor RK's.
    @test RK._sample_info([frame("fill!", "./array.jl"),
                           frame("step_propagator", "/pkg/PK/src/pk.jl"),
                           frame("jcall", "/pkg/Blocks/src/functions.jl"),
                           frame("pk_propagator", "/pkg/PK/src/pk.jl"),
                           marker("propagators"), marker("(other statements)")]) ==
        ("propagators", false, "pk_propagator (pk.jl)")
    # RK's own source and extensions are not callees; what they call is.
    @test RK._sample_info([frame("model_helper", "/pkg/Model/src/model.jl"),
                           frame("cache_fill!", joinpath(dirname(RK._RK_SOURCE), "ext",
                                                         "ReactiveKernelsMutatingFunctionsExt.jl")),
                           marker("step")]) == ("step", false, "model_helper (model.jl)")
    # The package and an extension can come from images that other folders compiled.
    for own in ("/other/ReactiveKernels/packages/ReactiveKernels/ext/ReactiveKernelsEnzymeExt.jl",
                "/depot/packages/ReactiveKernels/X9gRg/ext/ReactiveKernelsEnzymeExt.jl",
                joinpath(pkgdir(RK), "src", "ad.jl"))
        @test RK._sample_info([frame("model_helper", "/pkg/Model/src/model.jl"), frame("inner", own),
                               marker("step")]) == ("step", false, "model_helper (model.jl)")
        @test RK._sample_info([frame("inner", own), marker("step")]) == ("step", false, nothing)
    end
    # An extension of another package is not RK's, whatever the repository's folder is called.
    @test RK._sample_info([frame("inner", "/w/ReactiveKernels/packages/ReactiveKernelsJAX/ext/ReactiveKernelsJAXFooExt.jl"),
                           marker("step")]) == ("step", false, "inner (ReactiveKernelsJAXFooExt.jl)")
    # An unassigned child call can cross two program frames on Julia 1.14.
    # Only the generated entry of RuntimeGeneratedFunctions is transparent.
    @test RK._sample_info([frame("model_helper", "/pkg/Model/src/model.jl"),
                           marker("(other statements)"),
                           frame("generated_callfunc", pathof(RK.RuntimeGeneratedFunctions)),
                           marker("(other statements)"), marker("child")]) ==
        ("child", false, "model_helper (model.jl)")
    @test RK._sample_info([frame("generated_callfunc", "/pkg/Model/src/model.jl"),
                           marker("child")]) == ("child", false, "generated_callfunc (model.jl)")
    # The display names a callee only when it holds at least half of the part.
    callee(name, g) = (; name, primal_seconds = 0.0, gradient_seconds = g)
    part(callees) = RK.ADCostPart("p", 1.0, 1.0, 1, 1, 0.0, 0.0, 0.0, 0.0, callees)
    @test RK._cost_callee(part([callee("f (f.jl)", 0.91)])) == "f (f.jl) 91%"
    @test RK._cost_callee(part([callee("f (f.jl)", 0.02)])) == ""
    @test RK._cost_callee(part(eltype(part([]).callees)[])) == ""
    @test RK._sample_info([frame("_native_mul", joinpath(RK._RK_SOURCE, "core.jl")),
                           frame("gemm!", "/opt/julia/share/julia/stdlib/v1.10/LinearAlgebra/src/blas.jl"),
                           marker("mu")]) == ("mu", false, nothing)
end

# Snag `ad-memory-outsid-4cc28d28`: `(outside generated code)` named nothing,
# so a profile could not say whether its time was the driver's, and it also
# took derivative code Enzyme left without a scope (on Linux, a buffered
# helper's `log` read as `_log @ log.jl` directly inside `enzyme_call`).
@testset "samples outside the program name where they ran" begin
    RK = ReactiveKernels
    frame(func, file; c = false) =
        Base.StackTraces.StackFrame(Symbol(func), Symbol(file), 1, nothing, c, false, UInt64(0))
    enzyme = "/pkg/Enzyme/src/compiler.jl"
    # The frames around a derivative call, from Enzyme's thunk to the caller.
    around = [frame("macro expansion", enzyme), frame("enzyme_call", enzyme),
              frame("CombinedAdjointThunk", enzyme), frame("autodiff", "/pkg/Enzyme/src/Enzyme.jl"),
              frame("value_and_gradient", "/pkg/DI/ext/reverse_onearg.jl"),
              frame("ad_value_and_gradient", joinpath(RK._RK_SOURCE, "ad.jl")),
              frame("caller", "/work/script.jl")]
    # Derivative code without a scope is the program's, not the driver's.
    @test RK._sample_info(vcat(frame("_log", "./special/log.jl"), around)) ==
        ("(other statements)", false, nothing)
    # A function it calls is named as a statement's callee is.
    @test RK._sample_info(vcat(frame("exp", "./special/exp.jl"), frame("helper", "/pkg/M/src/m.jl"), around)) ==
        ("(other statements)", false, "helper (m.jl)")
    @test RK._sample_info(vcat(frame("_int_free", "/lib/libc.so.6"; c = true),
                               frame("helper", "/pkg/M/src/m.jl"), around)) ==
        ("(other statements)", true, "helper (m.jl)")
    # The thunk's own work (native frames only inside its call) stays outside
    # and names the thunk.
    @test RK._sample_info(vcat(frame("ijl_gc_pool_alloc", "gc.c"; c = true), around)) ==
        ("(outside generated code)", true, "enzyme_call (compiler.jl)")
    @test RK._sample_info(around[2:end]) ==
        ("(outside generated code)", false, "enzyme_call (compiler.jl)")
    # Dispatch in the driver names the driver's function, a native frame only
    # when the stack has no Julia frame.
    @test RK._sample_info(vcat(frame("jl_lookup_generic_", "gf.c"; c = true),
                               frame("ijl_apply_generic", "gf.c"; c = true), around[6:end])) ==
        ("(outside generated code)", false, "ad_value_and_gradient (ad.jl)")
    @test RK._sample_info([frame("_platform_bzero", "libsystem_platform.dylib"; c = true),
                           frame("", "libsystem_malloc.dylib"; c = true)]) ==
        ("(outside generated code)", true, "_platform_bzero (libsystem_platform.dylib)")
    @test RK._sample_info(Base.StackTraces.StackFrame[]) == ("(outside generated code)", false, nothing)
    # Base's work for the driver names the driver; a keyword method's body
    # `#f#12` reads as `f`; Julia's own function only when no package's is on
    # the stack.
    @test RK._sample_info(vcat(frame("jl_f_tuple", "builtins.c"; c = true), frame("Array", "./boot.jl"),
                               frame("getproperty", "./Base.jl"), around[6:end])) ==
        ("(outside generated code)", false, "ad_value_and_gradient (ad.jl)")
    @test RK._sample_info([frame("ijl_apply_generic", "gf.c"; c = true),
                           frame("#ad_value_and_gradient#6760", joinpath(RK._RK_SOURCE, "ad.jl"))]) ==
        ("(outside generated code)", false, "ad_value_and_gradient (ad.jl)")
    @test RK._sample_info([frame("jl_f_tuple", "builtins.c"; c = true), frame("getindex", "./essentials.jl")]) ==
        ("(outside generated code)", false, "getindex (essentials.jl)")
    # macOS fills zeros in `_platform_bzero`: memory time, as `memset` is.
    @test RK._sample_info([frame("_platform_bzero", "libsystem_platform.dylib"; c = true),
                           frame("macro expansion", "./rk:b")]) == ("b", true, nothing)
    # A statement's scope still decides inside a derivative.
    @test RK._sample_info(vcat(frame("_log", "./special/log.jl"),
                               frame("macro expansion", "./rk:c"), around)) == ("c", false, nothing)
    # The display names the part's function when it holds most of its time.
    callee(name, g) = (; name, primal_seconds = 0.0, gradient_seconds = g)
    outside = RK.ADCostPart("(outside generated code)", 0.0, 1.0, 0, 9, 0.0, 0.0, 0.0, 0.0,
                            [callee("ad_value_and_gradient (ad.jl)", 0.8)])
    @test RK._cost_callee(outside) == "ad_value_and_gradient (ad.jl) 80%"
end

# A model helper that allocates, outside RK, so its part names it.
cost_profile_helper(m) = (v = fill(m, 32); sum(abs2, v) / 32)

@testset "ad_cost_profile names memory time and the helper a statement calls" begin
    spec = @kernel cost_profiled_helper(theta, x) = begin
        mu = theta[1] .+ theta[2] .* x
        @plate for i in eachindex(mu)
            term[i] = cost_profile_helper(mu[i])
        end
        total = sum(term)
    end
    x = [sin(0.37i) for i in 1:2_000]
    theta = [0.1, 0.5]
    k = prepare(spec; have = (:theta, :x), want = :total)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), theta, x; active = :theta)
    value, gradient = ad_value_and_gradient(ad, theta, x)
    p = ad_cost_profile(ad, theta, x; seconds = 0.5)
    @test p.profiled
    @test sum(part.gradient_seconds for part in p.parts) ≈ p.gradient_seconds
    @test all(part -> 0 <= part.gradient_memory_seconds <= part.gradient_seconds * (1 + 1e-12) &&
                      0 <= part.primal_memory_seconds <= part.primal_seconds * (1 + 1e-12), p.parts)
    # The statement that calls the helper names it as where its time goes.
    calling = filter(part -> !isempty(part.callees) &&
                             startswith(first(part.callees).name, "cost_profile_helper ("), p.parts)
    @test !isempty(calling)
    # Each cell allocates a vector, in the value and in the gradient.
    @test sum(part.primal_memory_seconds for part in calling) > 0
    @test sum(part.primal_memory_seconds for part in p.parts) > 0
    shown = sprint(show, MIME"text/plain"(), p)
    @test occursin("memory management: gradient", shown)
    @test occursin("cost_profile_helper", shown)
    collection = filter(part -> part.name == "(garbage collection)", p.parts)
    @test all(part -> part.primal_memory_seconds == 0 && part.gradient_memory_seconds == 0, collection)
    @test ad_value_and_gradient(ad, theta, x) == (value, gradient)
end

@testset "ad_cost_profile splits the gradient by statement" begin
    spec = @kernel cost_profiled(theta, x, y) = begin
        a = theta[1]
        b = theta[2]
        s = exp(theta[3])
        mu = a .+ b .* x
        @plate for i in eachindex(y, mu)
            heavy = log1p(exp(mu[i])) * sin(mu[i]) * cos(mu[i]) * atan(mu[i]) *
                    log1p(exp(-mu[i]))
            term[i] = -0.5 * ((y[i] - mu[i] - 0.01 * heavy) / s)^2 - log(s)
        end
        total = sum(term)
    end
    n = 20_000
    x = [sin(0.37i) for i in 1:n]
    y = [0.3 + 0.7x[i] + 0.2cos(1.3i) for i in 1:n]
    theta = [0.1, 0.5, -0.3]
    k = prepare(spec; have = (:theta, :x, :y), want = :total)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), theta, x, y; active = :theta)
    value, gradient = ad_value_and_gradient(ad, theta, x, y)
    # A process that has compiled much code collects fewer samples a second
    # (JuliaLang/julia#65482), so the passes sample until they have enough.
    p = ad_cost_profile(ad, theta, x, y; seconds = 0.5, min_samples = 101,
                        max_sample_seconds = 20)
    @test p isa ADCostProfile
    @test p.profiled
    @test p.ratio ≈ p.gradient_seconds / p.primal_seconds
    @test p.gradient_samples > 100 && p.primal_samples > 100
    @test issorted(p.parts; by = part -> part.gradient_seconds, rev = true)
    # The parts partition the whole.
    @test sum(part.gradient_seconds for part in p.parts) ≈ p.gradient_seconds
    @test sum(part.primal_seconds for part in p.parts) ≈ p.primal_seconds
    @test sum(part.gradient_samples for part in p.parts) == p.gradient_samples
    @test sum(part.primal_samples for part in p.parts) == p.primal_samples
    # Even garbage collection can come first. A part's share of the time
    # should match its share of the samples in each pass.
    @test all(part -> part.primal_seconds / p.primal_seconds ≈
                      part.primal_samples / p.primal_samples, p.parts)
    @test all(part -> part.gradient_seconds / p.gradient_seconds ≈
                      part.gradient_samples / p.gradient_samples, p.parts)
    heavy = only(filter(part -> part.name == "plate_heavy", p.parts))
    @test heavy.primal_samples > 0 && heavy.gradient_samples > 0
    @test all(part -> part.gradient_bytes >= 0 && part.primal_bytes >= 0, p.parts)
    @test occursin("plate_heavy", sprint(show, MIME"text/plain"(), p))
    # Profiling does not change the program.
    @test ad_value_and_gradient(ad, theta, x, y) == (value, gradient)

    # Below the threshold nothing is profiled.
    gated = ad_cost_profile(ad, theta, x, y; seconds = 0.2, threshold = 1.0e6)
    @test !gated.profiled
    @test isempty(gated.parts)
    @test occursin("not profiled", sprint(show, MIME"text/plain"(), gated))
    @test_throws ArgumentError ad_cost_profile(ad, theta, x, y; seconds = 0)
end

# A scalar rule whose recipes are expressions: RK compiles each recipe's
# expression into its own program, with its own program scope.
@kernel cost_profiled_softplus_graph(x::Float64) = begin
    q::Float64 = exp(-abs(x))
    value::Float64 = max(x, 0.0) + log1p(q)
    partial::Float64 = ifelse(x >= 0, 1.0, q) / (1 + q)
    return value, partial
end
const cost_profiled_softplus = scalar_derivative_rule(cost_profiled_softplus_graph;
    primal = :value, partials = (x = :partial,), name = :cost_profiled_softplus)

@testset "ad_cost_profile books a rule's recipe programs on the statement calling it" begin
    spec = @kernel cost_profiled_rule(theta, x) = begin
        eta = theta[1] .* x
        @plate for i in eachindex(eta)
            term[i] = 0.0 - cost_profiled_softplus(eta[i])
        end
        total = sum(term)
    end
    x = [sin(0.37i) for i in 1:20_000]
    theta = [1.5]
    k = prepare(spec; have = (:theta, :x), want = :total)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), theta, x; active = :theta)
    p = ad_cost_profile(ad, theta, x; seconds = 0.5)
    @test p.profiled
    @test sum(part.primal_seconds for part in p.parts) ≈ p.primal_seconds
    # The rule's exp and log1p, in its recipes' own programs, are the plate
    # statement's time, not `(other statements)`.
    other = filter(part -> part.name == "(other statements)", p.parts)
    @test sum(part.primal_seconds for part in other; init = 0.0) < 0.3 * p.primal_seconds
    top = argmax(part -> part.primal_seconds, p.parts)
    @test startswith(top.name, "plate")
    @test top.primal_seconds > 0.5 * p.primal_seconds
end
