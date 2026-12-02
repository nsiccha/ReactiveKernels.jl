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

# A vector result and a forward-only rule are refused by name.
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
    lp = sum(adapter_double(q))
end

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

const Q = [1.5, -0.5, 2.0]
const W = [0.7, 1.1, 0.3]
const S = 1.3

emit(runtime, name) = cpp_source(adapter_model; have = (:q, :w, :s), want = :lp,
                                 name, runtime)

@testset "cpp_source derivative_rule adapters" begin
    native = prepare(adapter_model; want = :lp)(Q, W, S)
    @test native ≈ S * sum(W .* Q .^ 2) + S * sum(Q)
    sources = (emit(:exceptions, :rule_exc), emit(:portable, :rule_por))
    for (source, name) in zip(sources, ("rule_exc", "rule_por"))
        primal = "rk_$(name)_rule_adapter_wss"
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
        @test occursin("void* __enzyme_register_gradient_rk_$(name)_rule_adapter_plate[3]", source)
    end

    vector_error = try
        cpp_source(adapter_vector_model; have = (:q,), want = :lp)
        nothing
    catch e
        e
    end
    @test vector_error isa CppEmissionError
    @test occursin("adapter_double", sprint(showerror, vector_error)) &&
          occursin("scalar result", sprint(showerror, vector_error))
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
                @test occursin(r"call [^\n]*rk_rule_por_rule_adapter_wss_reverse",
                               read(joinpath(dir, "e.ll"), String))
                run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
                run(`$clang $(joinpath(dir, "o.bc")) -o $(joinpath(dir, "a.out"))`)
                @test parse.(Float64, split(readchomp(`$(joinpath(dir, "a.out"))`))) ≈ expected[1:3]
            end
        end
    end
end

end
