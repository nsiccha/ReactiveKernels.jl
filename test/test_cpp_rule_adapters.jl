module CppRuleAdapterTests

# `cpp_source` translates a call of an owned `derivative_rule` into generated
# functions and registers their augmented forward and reverse passes with
# static Enzyme (CONTRIBUTING.md, "Derivative authority": source-emission
# targets generate the adapter from the rule's graph).
#
# The static-Enzyme checks run when RK_CPP_ENZYME_PLUGIN names an LLVM 21
# Enzyme plugin (`LLVMEnzyme-21.so`) and clang++-21 and opt-21 are on PATH;
# RK_CPP_ENZYME_CLANG / RK_CPP_ENZYME_OPT override the two tool names.

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source, derivative_rule, CppEmissionError
include("cpp_test_helpers.jl")

# y = s * sum(w .* x .^ 2), with `w` data-only. Reverse: x̄ = 2 s ȳ w .* x, s̄ = ȳ sum(w .* x .^ 2).
@kernel adapter_wss_graph(x::Vector{Float64}, w::Vector{Float64}, s::Float64, ybar::Float64) = begin
    q::Float64 = begin
        acc = 0.0
        for i in 1:length(x)
            acc += w[i] * x[i]^2
        end
        acc
    end
    y::Float64 = s * q
    x_bar::Vector{Float64} = begin
        g = zeros(length(x))
        for i in 1:length(x)
            g[i] = 2.0 * s * ybar * w[i] * x[i]
        end
        g
    end
    s_bar::Float64 = ybar * q
end
const adapter_wss = derivative_rule(adapter_wss_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, w = nothing, s = :s_bar), name = :adapter_wss)

@kernel adapter_model(q::Vector{Float64}, w::Vector{Float64}, s::Float64) = begin
    lp = adapter_wss(q, w, s) + sum(q) * s
end

# A vector result, real or complex (src/cpp_rules.jl, "Vector results").
# lp = 2 sum(q .^ 2), gradient 4q; the complex lp = |2(q + q i / 2)|^2 summed
# = 5 sum(q .^ 2), gradient 10q.
@kernel adapter_double_graph(x::Vector{Float64}, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = begin
        out = zeros(length(x))
        for i in 1:length(x)
            out[i] = 2.0 * x[i]
        end
        out
    end
    x_bar::Vector{Float64} = begin
        g = zeros(length(ybar))
        for i in 1:length(ybar)
            g[i] = 2.0 * ybar[i]
        end
        g
    end
end
const adapter_double = derivative_rule(adapter_double_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar,), name = :adapter_double)
@kernel adapter_vector_model(q::Vector{Float64}) = begin
    lp = sum(adapter_double(q) .* q)
end
@kernel adapter_cdouble_graph(z::Vector{ComplexF64}, ybar::Vector{ComplexF64}) = begin
    y::Vector{ComplexF64} = 2.0 .* z
    z_bar::Vector{ComplexF64} = 2.0 .* ybar
end
const adapter_cdouble = derivative_rule(adapter_cdouble_graph; primal = :y, covector = :ybar,
    cotangents = (z = :z_bar,), name = :adapter_cdouble)
@kernel adapter_complex_model(q::Vector{Float64}) = begin
    lp = sum(abs2.(adapter_cdouble(Complex.(q, 0.5 .* q))))
end

# A forward-only rule is refused by name.

@kernel adapter_forward_graph(x::Float64, x_dot::Float64) = begin
    y::Float64 = 3.0 * x
    y_dot::Float64 = 3.0 * x_dot
end
const adapter_forward = derivative_rule(adapter_forward_graph; primal = :y,
    directions = (x = :x_dot,), tangent = :y_dot, name = :adapter_forward)
@kernel adapter_forward_model(q::Float64) = begin
    lp = adapter_forward(q)
end

# Cuts that run a plate are one region each (`_rule_region_cut`); their bodies
# are emitted in the generated functions, array outputs included.
# y = a * sum(x .^ 2). Reverse: x̄ = 2 a ȳ x, ā = ȳ sum(x .^ 2).
@kernel adapter_plate_graph(x::Vector{Float64}, a::Float64, bar::Float64) = begin
    sq = plate(x) do x
        x^2
    end
    y = a * sum(sq)
    xbar = plate(x, Ref(a), Ref(bar)) do x, a, bar
        2.0 * a * bar * x
    end
    abar = bar * sum(sq)
    return y, xbar, abar
end
const adapter_plate = derivative_rule(adapter_plate_graph; primal = :y, covector = :bar,
    cotangents = (x = :xbar, a = :abar), name = :adapter_plate)
@kernel adapter_plate_model(q::Vector{Float64}, a::Float64) = begin
    lp = adapter_plate(q, a) + a
end

# The tape (src/cpp_rules.jl, "Lifetimes"): `adapter_twice` reads no residual
# and has none; `adapter_root` reads one scalar, its input, returned by value.
# y = sqrt(x), refused for a negative count. Reverse: x̄ = ȳ / (2 sqrt(x)), which a
# zero tape makes NaN, so the reverse of a failed augmented forward must not run.
@kernel adapter_root_graph(x::Float64, k::Int64, ybar::Float64) = begin
    y::Float64 = k >= 0 ? sqrt(x) : throw(ArgumentError("negative count"))
    x_bar::Float64 = ybar / (2.0 * sqrt(x))
end
const adapter_root = derivative_rule(adapter_root_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, k = nothing), name = :adapter_root)
@kernel adapter_twice_graph(x::Float64, ybar::Float64) = begin
    y::Float64 = 2.0 * x
    x_bar::Float64 = 2.0 * ybar
end
const adapter_twice = derivative_rule(adapter_twice_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar,), name = :adapter_twice)
@kernel adapter_tape_model(q::Float64, k::Int64) = begin
    lp = adapter_twice(q) + adapter_root(q, k)
end
# `adapter_scaled_log` reads three scalar residuals (x, a and log x): a struct
# returned by value. y = a log(x), refused for a negative count. Reverse:
# x̄ = ȳ a / x, ā = ȳ log(x); a zero tape makes x̄ NaN (0 / 0), so here too the
# reverse of a failed augmented forward must not run.
@kernel adapter_scaled_log_graph(x::Float64, a::Float64, k::Int64, ybar::Float64) = begin
    l::Float64 = k >= 0 ? log(x) : throw(ArgumentError("negative count"))
    y::Float64 = a * l
    x_bar::Float64 = ybar * a / x
    a_bar::Float64 = ybar * l
end
const adapter_scaled_log = derivative_rule(adapter_scaled_log_graph; primal = :y,
    covector = :ybar, cotangents = (x = :x_bar, a = :a_bar, k = nothing),
    name = :adapter_scaled_log)
@kernel adapter_struct_model(q::Float64, a::Float64, k::Int64) = begin
    lp = adapter_scaled_log(q, a, k)
end

# Inputs that only the reverse reads, an integer, a number and a vector. The
# optimizer passes an arbitrary value for an argument the primal ignores, before
# Enzyme hands the reverse the same arguments, so the primal has to read them.
# y = sum(x .^ 2) and y = 2x; called with count = length(x), two = 2, ones = 1.
@kernel adapter_reverse_only_graph(x::Vector{Float64}, count::Int64, two::Float64, ones::Vector{Float64},
        ybar::Float64) = begin
    y::Float64 = sum(abs2, x)
    x_bar::Vector{Float64} = begin
        g = zeros(count)
        for i in 1:count
            g[i] = two * ones[i] * x[i] * ybar
        end
        g
    end
end
const adapter_reverse_only = derivative_rule(adapter_reverse_only_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, count = nothing, two = nothing, ones = nothing), name = :adapter_reverse_only)
@kernel adapter_reverse_only_vector_graph(x::Vector{Float64}, count::Int64, two::Float64, ones::Vector{Float64},
        ybar::Vector{Float64}) = begin
    y::Vector{Float64} = 2.0 .* x
    x_bar::Vector{Float64} = begin
        g = zeros(count)
        for i in 1:count
            g[i] = two * ones[i] * ybar[i]
        end
        g
    end
end
const adapter_reverse_only_vector = derivative_rule(adapter_reverse_only_vector_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, count = nothing, two = nothing, ones = nothing), name = :adapter_reverse_only_vector)
# The primal reads the size of `ones` alone, the reverse its entries.
# y = sum(x .^ 2) + length(ones).
@kernel adapter_size_only_graph(x::Vector{Float64}, ones::Vector{Float64}, ybar::Float64) = begin
    y::Float64 = sum(abs2, x) + length(ones)
    x_bar::Vector{Float64} = 2.0 .* ones .* x .* ybar
end
const adapter_size_only = derivative_rule(adapter_size_only_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, ones = nothing), name = :adapter_size_only)
# lp = sum(q .^ 2) + 4 sum(q .^ 2) + sum(q .^ 2) + 3, gradient 12q.
@kernel adapter_reverse_only_model(q::Vector{Float64}, half::Float64, ones::Vector{Float64}) = begin
    lp = adapter_reverse_only(q, length(q), 4.0 * half, ones) +
         sum(abs2, adapter_reverse_only_vector(q, length(q), 4.0 * half, ones)) +
         adapter_size_only(q, ones)
end

const Q = [1.5, -0.5, 2.0]
const W = [0.7, 1.1, 0.3]
const S = 1.3

emit(runtime, name) = cpp_source(adapter_model; have = (:q, :w, :s), want = :lp,
                                 name, runtime)

# Cuts whose conditionals assign a local first in each arm. The primal, the
# staged primal and the reverse cut each have one.
# y = s * x^2 for x > 0, else 3x. x̄ = 2 s ȳ x or 3 ȳ, s̄ = ȳ x^2 or 0.
@kernel adapter_branch_graph(x::Float64, s::Float64, ybar::Float64) = begin
    y::Float64 = begin
        if x > 0.0
            v = x * x
            w = s
        else
            v = x
            w = 3.0
        end
        v * w
    end
    x_bar::Float64 = begin
        if x > 0.0
            d = 2.0 * s * x
        else
            d = 3.0
        end
        d * ybar
    end
    s_bar::Float64 = begin
        if x > 0.0
            e = x * x
        else
            e = 0.0
        end
        e * ybar
    end
end
const adapter_branch = derivative_rule(adapter_branch_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, s = :s_bar), name = :adapter_branch)
@kernel adapter_branch_model(q::Vector{Float64}, s::Float64) = begin
    lp = begin
        acc = 0.0
        for i in 1:length(q)
            acc += adapter_branch(q[i], s)
        end
        acc
    end
end
# The same for a vector result, whose functions are built separately.
@kernel adapter_branch_vector_graph(x::Vector{Float64}, ybar::Vector{Float64}) = begin
    y::Vector{Float64} = begin
        out = zeros(length(x))
        for i in 1:length(x)
            if x[i] > 0.0
                v = x[i] * x[i]
            else
                v = 3.0 * x[i]
            end
            out[i] = v
        end
        out
    end
    x_bar::Vector{Float64} = begin
        g = zeros(length(x))
        for i in 1:length(x)
            if x[i] > 0.0
                d = 2.0 * x[i]
            else
                d = 3.0
            end
            g[i] = d * ybar[i]
        end
        g
    end
end
const adapter_branch_vector = derivative_rule(adapter_branch_vector_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar,), name = :adapter_branch_vector)
@kernel adapter_branch_vector_model(q::Vector{Float64}) = begin
    lp = sum(adapter_branch_vector(q))
end

# `cpp_source` writes a branch local as a token between the bytes 0x01 and
# 0x02 until the function holding it is finished; none may reach the source.
@testset "a rule's conditionals leave no branch token in the source" begin
    for runtime in (:exceptions, :portable), (model, name) in
            ((adapter_branch_model, :branch), (adapter_branch_vector_model, :branch_vector))
        source = cpp_source(model; want = :lp, name, runtime)
        @test !occursin(r"[\x01\x02]", source)
        @test occursin("_reverse(", source)
    end
end

@testset "a rule's conditionals compute Julia's values in C++" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
    else
        q = [0.5, -1.25, 2.0, 0.0]
        scalar, vector = prepare(adapter_branch_model), prepare(adapter_branch_vector_model)
        mktempdir() do dir
            for runtime in (:exceptions, :portable)
                file, library = joinpath(dir, "$runtime.cpp"), joinpath(dir, "$runtime." * Libdl.dlext)
                write(file, cpp_source(adapter_branch_model; want = :lp, name = :branch, runtime) * "\n" *
                            cpp_source(adapter_branch_vector_model; want = :lp, name = :branch_vector, runtime))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    f, g, out = Libdl.dlsym(handle, :branch), Libdl.dlsym(handle, :branch_vector), Ref(0.0)
                    if runtime === :portable
                        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}), q, length(q), 0.7, out) == 0
                        @test out[] ≈ scalar(q, 0.7)
                        @test ccall(g, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), q, length(q), out) == 0
                        @test out[] ≈ vector(q)
                    else
                        @test ccall(f, Cdouble, (Ptr{Cdouble}, Int64, Cdouble), q, length(q), 0.7) ≈ scalar(q, 0.7)
                        @test ccall(g, Cdouble, (Ptr{Cdouble}, Int64), q, length(q)) ≈ vector(q)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "cpp_source derivative_rule adapters" begin
    native = prepare(adapter_model; want = :lp)(Q, W, S)
    @test native ≈ S * sum(W .* Q .^ 2) + S * sum(Q)
    sources = (emit(:exceptions, :rule_exc), emit(:portable, :rule_por))
    for (source, name) in zip(sources, ("rule_exc", "rule_por"))
        primal = only(cpp_registered_rules(source))
        @test occursin("RK_CPP_NOINLINE static void $primal(", source)
        @test occursin("static void* $(primal)_augment(", source)
        @test occursin("static void $(primal)_reverse(", source)
        @test occursin("void* __enzyme_register_gradient_$primal[3] = " *
                       "{(void*)$primal, (void*)$(primal)_augment, (void*)$(primal)_reverse};", source)
        @test !occursin("__RK_CPP_ERROR_RETURN__", source)
    end
    @test cpp_source(adapter_model; have = (:q, :w, :s), want = :lp, name = :rule_exc) ==
          sources[1]
    plate_native = prepare(adapter_plate_model; want = :lp)(Q, S)
    @test plate_native ≈ S * sum(Q .^ 2) + S
    plate_sources = map((:exceptions, :portable), (:plate_exc, :plate_por)) do runtime, name
        cpp_source(adapter_plate_model; have = (:q, :a), want = :lp, name, runtime)
    end
    for (source, name) in zip(plate_sources, ("plate_exc", "plate_por"))
        @test length(cpp_registered_rules(source)) == 1
    end

    # A vector result: a stage and an emit, each registered.
    for runtime in (:exceptions, :portable), (spec, rule) in ((adapter_vector_model, "adapter_double"),
                                                             (adapter_complex_model, "adapter_cdouble"))
        source = cpp_source(spec; have = (:q,), want = :lp, name = :vector_rule, runtime)
        name = only(cpp_registered_rules(source))
        @test occursin("void* __enzyme_register_gradient_$(name)[3]", source) &&
              occursin("void* __enzyme_register_gradient_$(name)_emit[3]", source)
        @test occursin("static void* $(name)_emit_augment(", source)
    end
    forward_error = try
        cpp_source(adapter_forward_model; have = (:q,), want = :lp)
        nothing
    catch e
        e
    end
    @test forward_error isa CppEmissionError
    @test occursin("no reverse branch", sprint(showerror, forward_error))

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the rule adapter values"
    else
        mktempdir() do dir
            # The two runtimes are separate headers: one library each.
            libraries = map(zip(sources, plate_sources, ("exc", "por"))) do (source, plate, name)
                file, library = joinpath(dir, "$name.cpp"), joinpath(dir, "$name." * Libdl.dlext)
                write(file, source * "\n" * plate)
                run(`$compiler -std=c++17 -O1 -fPIC -shared $file -o $library`)
                library
            end
            handles = Libdl.dlopen.(libraries)
            try
                exc = Libdl.dlsym(handles[1], :rule_exc)
                por = Libdl.dlsym(handles[2], :rule_por)
                @test ccall(exc, Cdouble, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble),
                            Q, length(Q), W, length(W), S) ≈ native
                out = Ref(0.0)
                @test ccall(por, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                            Q, length(Q), W, length(W), S, out) == 0
                @test out[] ≈ native
                # The rule's authored length check is the rule's own: here the
                # loop reads `w[i]` for each `x` index, a bounds error (status 3).
                @test ccall(por, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                            Q, length(Q), W, 2, S, out) == 3
                plate_exc = Libdl.dlsym(handles[1], :plate_exc)
                plate_por = Libdl.dlsym(handles[2], :plate_por)
                @test ccall(plate_exc, Cdouble, (Ptr{Cdouble}, Int64, Cdouble), Q, length(Q), S) ≈
                      plate_native
                @test ccall(plate_por, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                            Q, length(Q), S, out) == 0
                @test out[] ≈ plate_native
            finally
                foreach(Libdl.dlclose, handles)
            end
        end
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        # `s` is active and passed to the rule by pointer: its shadow is
        # Enzyme's, and the reverse adds the rule's cotangent to it.
        expected = [2 .* S .* W .* Q .+ S; sum(W .* Q .^ 2) + sum(Q)]
        plate_expected = [2 .* S .* Q; sum(Q .^ 2) + 1]
        driver = """
        #include <cstdio>
        #include <stdexcept>
        extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double f(const double* q, int64_t n, const double* w, double s) { return rule_exc(q, n, w, n, s); }
        static double g(const double* q, int64_t n, double a) { return plate_exc(q, n, a); }
        int main(int argc, char**) {
          double q[3] = {$(join(Q, ", "))}, w[3] = {$(join(W, ", "))}, dq[3] = {0, 0, 0}, dw[3] = {0, 0, 0};
          if (argc == 1) {
            double ds = __enzyme_autodiff((void*)f, enzyme_dup, q, dq, enzyme_const, (int64_t)3, enzyme_const, w, $S);
            std::printf("%.17g %.17g %.17g %.17g\\n", dq[0], dq[1], dq[2], ds);
            dq[0] = dq[1] = dq[2] = 0;
            double da = __enzyme_autodiff((void*)g, enzyme_dup, q, dq, enzyme_const, (int64_t)3, $S);
            std::printf("%.17g %.17g %.17g %.17g\\n", dq[0], dq[1], dq[2], da);
          } else {
            // `w` is data-only in the rule; differentiating it is refused.
            __enzyme_autodiff((void*)f, enzyme_dup, q, dq, enzyme_const, (int64_t)3, enzyme_dup, w, dw, $S);
            std::printf("accepted\\n");
          }
        }
        """
        mktempdir() do dir
            # Both exceptions-runtime exports share one translation unit.
            write(joinpath(dir, "driver.cpp"), sources[1] * "\n" * plate_sources[1] * "\n" * driver)
            run(`$clang -std=c++17 -O2 -S -emit-llvm $(joinpath(dir, "driver.cpp")) -o $(joinpath(dir, "p.ll"))`)
            run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
                         stderr = joinpath(dir, "enzyme.log")))
            # The registrations took effect: the derivatives call the rules'
            # generated passes instead of differentiating their primals.
            ir = read(joinpath(dir, "e.ll"), String)
            for rule in ("rk_rule_exc_rule_adapter_wss", "rk_plate_exc_rule_adapter_plate")
                @test occursin(r"call [^\n]*" * rule * "_augment", ir) &&
                      occursin(r"call [^\n]*" * rule * "_reverse", ir)
            end
            run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
            run(`$clang $(joinpath(dir, "o.bc")) -o $(joinpath(dir, "a.out"))`)
            lines = readlines(`$(joinpath(dir, "a.out"))`)
            @test length(lines) == 2
            @test parse.(Float64, split(lines[1])) ≈ expected
            @test parse.(Float64, split(lines[2])) ≈ plate_expected
            # The exceptions runtime throws from the augmented forward; an
            # exception does not unwind through Enzyme's generated frames, so
            # the refusal ends the process with its message.
            log = joinpath(dir, "refusal.log")
            @test !success(pipeline(`$(joinpath(dir, "a.out")) refuse`; stdout = devnull, stderr = log))
            @test occursin("RK rule adapter_wss: data-only input w is active", read(log, String))
        end
        @testset "inputs only the reverse reads, $optimization" for optimization in ("-O1", "-O2", "-O3")
            source = cpp_source(adapter_reverse_only_model; want = :lp, name = :reverse_only,
                                runtime = :portable, gradient = :q)
            mktempdir() do dir
                file, ll, ad, library = (joinpath(dir, "reverse_only" * e) for e in (".cpp", ".ll", ".bc", "." * Libdl.dlext))
                write(file, source)
                run(`$clang -std=c++17 $optimization -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
                run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $ll -o $ad`;
                             stderr = joinpath(dir, "enzyme.log")))
                run(`$clang -O2 -shared -fPIC $ad -o $library`)
                handle = Libdl.dlopen(library)
                try
                    value, dq = Ref(NaN), fill(NaN, 3)
                    @test ccall(Libdl.dlsym(handle, :reverse_only_gradient), Cint,
                                (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}),
                                Q, 3, 0.5, ones(3), 3, value, dq) == 0
                    @test value[] ≈ 6sum(abs2, Q) + 3 && dq ≈ 12 .* Q
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
        # RK's portable export (an int status, the result through a pointer)
        # is differentiated in split mode. There a custom rule with a constant
        # argument aborted libEnzyme 6290f193 (AdjointGenerator.h
        # `argsInverted[i] == DUP_NONEED`); libEnzyme 1150858c accepts it
        # (Enzyme snag static-enzyme-c-80a1b07f, reproducer
        # benchmark/cpp_export/enzyme_custom_rules/arr_status.cpp).
        portable_driver = """
        #include <cstdio>
        extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...); }
        static double f(const double* q, int64_t n, const double* w, double s) { double out = 0; int st = rule_por(q, n, w, n, s, &out); return st ? 1e300 : out; }
        int main() {
          double q[3] = {$(join(Q, ", "))}, w[3] = {$(join(W, ", "))}, dq[3] = {0, 0, 0};
          __enzyme_autodiff((void*)f, enzyme_dup, q, dq, enzyme_const, (int64_t)3, enzyme_const, w, enzyme_const, $S);
          std::printf("%.17g %.17g %.17g\\n", dq[0], dq[1], dq[2]);
        }
        """
        mktempdir() do dir
            write(joinpath(dir, "driver.cpp"), sources[2] * "\n" * portable_driver)
            run(`$clang -std=c++17 -O2 -S -emit-llvm $(joinpath(dir, "driver.cpp")) -o $(joinpath(dir, "p.ll"))`)
            step = pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
                            stderr = joinpath(dir, "enzyme.log"))
            ok = success(step)
            @test ok
            if ok
                @test occursin(Regex("call [^\n]*" * only(cpp_registered_rules(sources[2])) * "_reverse"),
                               read(joinpath(dir, "e.ll"), String))
                run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
                run(`$clang $(joinpath(dir, "o.bc")) -o $(joinpath(dir, "a.out"))`)
                @test parse.(Float64, split(readchomp(`$(joinpath(dir, "a.out"))`))) ≈ expected[1:3]
            end
        end
    end
end

@testset "cpp_source rule adapter tapes" begin
    native = prepare(adapter_tape_model; want = :lp)
    @test native(2.25, 1) ≈ 6.0
    @test_throws ArgumentError native(2.25, -1)
    native_struct = prepare(adapter_struct_model; want = :lp)
    @test native_struct(2.25, 0.7, 1) ≈ 0.7 * log(2.25)
    @test_throws ArgumentError native_struct(2.25, 0.7, -1)
    sources = map((:exceptions, :portable), (:tape_exc, :tape_por)) do runtime, name
        cpp_source(adapter_tape_model; have = (:q, :k), want = :lp, name, runtime)
    end
    for (source, name) in zip(sources, ("tape_exc", "tape_por"))
        rules = cpp_registered_rules(source)
        @test length(rules) == 2
        twice = only(filter(r -> occursin("static void $(r)_augment(", source), rules))
        root = only(filter(r -> occursin("static double $(r)_augment(", source), rules))
        @test occursin("static void $(twice)_augment(", source)
        @test occursin(Regex("static void $(twice)_reverse\\([^)]*_shadow\\) \\{"), source)
        @test occursin("static double $(root)_augment(", source)
        @test occursin(Regex("static void $(root)_reverse\\([^)]*, double rk_rule_tape[_0-9]*\\) \\{"), source)
        @test !occursin("tape_buffer", source)
    end
    structs = map((:exceptions, :portable), (:struct_exc, :struct_por)) do runtime, name
        cpp_source(adapter_struct_model; have = (:q, :a, :k), want = :lp, name, runtime)
    end
    for (source, name) in zip(structs, ("struct_exc", "struct_por"))
        rule = only(cpp_registered_rules(source))
        @test occursin("struct $(rule)_tape { double r0; double r1; double r2; };", source)
        @test occursin("static $(rule)_tape $(rule)_augment(", source)
        @test occursin(Regex("static void $(rule)_reverse\\([^)]*, $(rule)_tape rk_rule_tape[_0-9]*\\) \\{"), source)
        @test !occursin("tape_buffer", source)
    end
    # A failed portable augmented forward returns a zero struct.
    @test occursin("return " * only(cpp_registered_rules(structs[2])) * "_tape{};", structs[2])

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        # The Enzyme IR (to find the registered reverse) and the printed rows.
        function build(text)
            mktempdir() do dir
                write(joinpath(dir, "driver.cpp"), text)
                run(`$clang -std=c++17 -O2 -S -emit-llvm $(joinpath(dir, "driver.cpp")) -o $(joinpath(dir, "p.ll"))`)
                run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
                             stderr = joinpath(dir, "enzyme.log")))
                run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
                run(`$clang $(joinpath(dir, "o.bc")) -o $(joinpath(dir, "a.out"))`)
                (read(joinpath(dir, "e.ll"), String),
                 [parse.(Float64, split(line)) for line in readlines(`$(joinpath(dir, "a.out"))`)])
            end
        end
        counts = ("{(int64_t)1}", "{(int64_t)1, (int64_t)-1}")
        # d/dq (2q + sqrt(q)) = 2 + 1 / (2 sqrt(q)). A refused count fails the
        # portable call; its gradient is zero, not NaN.
        driver = """
        #include <cstdio>
        extern "C" { extern int enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double f(double q, int64_t k) { CALL }
        int main() {
          for (int64_t k : KS) std::printf("%.17g %.17g\\n", f(2.25, k), __enzyme_autodiff((void*)f, 2.25, enzyme_const, k));
        }
        """
        calls = ("return tape_exc(q, k);",
                 "double out = 0; int st = tape_por(q, k, &out); return st ? 1e300 : out;")
        for (source, call, ks, runtime) in zip(sources, calls, counts, ("exc", "por"))
            ir, rows = build(source * "\n" * replace(driver, "CALL" => call, "KS" => ks))
            for rule in cpp_registered_rules(source)
                @test occursin(Regex("call [^\\n]*$(rule)_reverse"), ir)
            end
            @test length(rows) == (runtime == "por" ? 2 : 1)
            @test rows[1] ≈ [6.0, 2 + 1 / 3]
            runtime == "por" && @test rows[2] == [1e300, 0.0]
        end
        # d/dq a log(q) = a / q and d/da a log(q) = log(q), each with the other
        # input constant. A refused count gives zero gradients, not NaN.
        driver = """
        #include <cstdio>
        extern "C" { extern int enzyme_const; double __enzyme_autodiff(void*, ...); }
        static double f(double q, double a, int64_t k) { CALL }
        int main() {
          for (int64_t k : KS) std::printf("%.17g %.17g %.17g\\n", f(2.25, 0.7, k),
            __enzyme_autodiff((void*)f, 2.25, enzyme_const, 0.7, enzyme_const, k),
            __enzyme_autodiff((void*)f, enzyme_const, 2.25, 0.7, enzyme_const, k));
        }
        """
        calls = ("return struct_exc(q, a, k);",
                 "double out = 0; int st = struct_por(q, a, k, &out); return st ? 1e300 : out;")
        for (source, call, ks, runtime) in zip(structs, calls, counts, ("exc", "por"))
            ir, rows = build(source * "\n" * replace(driver, "CALL" => call, "KS" => ks))
            @test occursin(Regex("call [^\\n]*" * only(cpp_registered_rules(source)) * "_reverse"), ir)
            @test length(rows) == (runtime == "por" ? 2 : 1)
            @test rows[1] ≈ [0.7 * log(2.25), 0.7 / 2.25, log(2.25)]
            runtime == "por" && @test rows[2] == [1e300, 0.0, 0.0]
        end
        # Vector results: the portable gradient entry, and Enzyme's reverse of
        # the exception runtime's entry. Each calls both registered reverses.
        lengths = (1, 2, 5)
        for (spec, rule, scale) in ((adapter_vector_model, "adapter_double", 4.0),
                                    (adapter_complex_model, "adapter_cdouble", 10.0))
            native = prepare(spec; want = :lp)
            mktempdir() do dir
                file, ll, ell = (joinpath(dir, "v" * ext) for ext in (".cpp", ".ll", ".e.ll"))
                source = cpp_source(spec; want = :lp, name = :vector_grad, runtime = :portable, gradient = :q)
                write(file, source)
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
                run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
                             stderr = joinpath(dir, "enzyme.log")))
                ir = read(ell, String)
                registered = only(cpp_registered_rules(source))
                @test occursin(Regex("call [^\\n]*$(registered)_reverse"), ir) &&
                      occursin(Regex("call [^\\n]*$(registered)_emit_reverse"), ir)
                library = joinpath(dir, "v." * Libdl.dlext)
                run(`$clang -shared -fPIC $ell -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fg = Libdl.dlsym(handle, :vector_grad_gradient)
                    for n in lengths
                        q = [0.3 + 0.35 * i for i in 1:n]
                        value, dq = Ref(NaN), fill(NaN, n)
                        @test ccall(fg, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                    q, n, value, dq) == 0
                        @test value[] ≈ native(q) && dq ≈ scale .* q
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
            driver = """
            #include <cstdio>
            extern "C" { extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...); }
            int main() {
              for (int64_t n = 1; n <= 5; n += 2) {
                double q[5], dq[5] = {0, 0, 0, 0, 0};
                for (int64_t i = 0; i < n; ++i) q[i] = 0.3 + 0.35 * double(i + 1);
                __enzyme_autodiff((void*)vector_exc, enzyme_dup, q, dq, enzyme_const, n);
                std::printf("%.17g", vector_exc(q, n));
                for (int64_t i = 0; i < n; ++i) std::printf(" %.17g", dq[i] / q[i]);
                std::printf("\\n");
              }
            }
            """
            ir, rows = build(cpp_source(spec; want = :lp, name = :vector_exc) * "\n" * driver)
            @test occursin(Regex("call [^\\n]*_rule_$(rule)_reverse"), ir)
            @test length(rows) == 3
            for (row, n) in zip(rows, (1, 3, 5))
                @test row[1] ≈ native([0.3 + 0.35 * i for i in 1:n]) && row[2:end] ≈ fill(scale, n)
            end
        end
    end
end

end
