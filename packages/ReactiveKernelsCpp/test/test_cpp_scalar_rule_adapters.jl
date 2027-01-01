module CppScalarRuleAdapterTests
using ReactiveKernels, ReactiveKernelsCpp, Test
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel scalar_graph(x::Real, s::Real) = begin
    y::Real = s * x * x
    dx::Real = 2 * s * x
    ds::Real = x * x
end
const scalar_rule = scalar_derivative_rule(scalar_graph; primal=:y,
    partials=(x=:dx, s=:ds), name=:scalar_square)

@kernel mixed_graph(x::Float64, n::Int64) = begin
    y::Float64 = x * n
    dx::Float64 = Float64(n)
    dn::Float64 = x
end
const mixed_rule = scalar_derivative_rule(mixed_graph; primal=:y,
    partials=(x=:dx, n=:dn), name=:mixed_integer_scale)
@kernel mixed_model(x::Float64, n::Int64) = begin
    y = mixed_rule(x, n)
end

@kernel scalar_model(q::Vector{Float64}, s::Float64) = begin
    y = begin
        v = 0.0
        for i in 1:length(q)
            v += scalar_rule(q[i], s)
        end
        v
    end
end
@kernel scalar_model32(q::Vector{Float32}, s::Float32) = begin
    y = begin
        v = 0.0f0
        for i in 1:length(q)
            v += scalar_rule(q[i], s)
        end
        v
    end
end

# One partial: the tape is that partial by value, in the input's precision.
@kernel cube_graph(x::Real) = begin
    y::Real = x * x * x
    dx::Real = 3 * x * x
end
const cube_rule = scalar_derivative_rule(cube_graph; primal=:y,
    partials=(x=:dx,), name=:scalar_cube)
@kernel cube_model32(q::Vector{Float32}) = begin
    y = begin
        v = 0.0f0
        for i in 1:length(q)
            v += cube_rule(q[i])
        end
        v
    end
end

# Three calls in one function share its result slot (src/cpp_rules.jl, "Result
# slot").
@kernel three_calls(q::Vector{Float64}, s::Float64) = begin
    y = scalar_rule(q[1], s) + scalar_rule(q[2], s) * scalar_rule(q[3], s)
end

# A rule's result that only decides a branch has no cotangent: Enzyme holds its
# slot constant and gives the rule the result itself as the slot's shadow. One
# model per kind of tape: a value, a struct and a heap block (the vector input).
@kernel norm2_graph(x::Vector{Float64}, ybar::Float64) = begin
    y::Float64 = sum(x .* x)
    x_bar::Vector{Float64} = (2 * ybar) .* x
end
const norm2_rule = derivative_rule(norm2_graph; primal=:y, covector=:ybar,
    cotangents=(x=:x_bar,), name=:scalar_norm2)
@kernel compared_value(q::Vector{Float64}, s::Float64) = begin
    y = cube_rule(q[1]) < 1.0 ? q[1] * s : q[1] * q[2]
end
@kernel compared_struct(q::Vector{Float64}, s::Float64) = begin
    y = scalar_rule(q[1], s) < 1.0 ? q[1] * s : q[1] * q[2]
end
@kernel compared_heap(q::Vector{Float64}, s::Float64) = begin
    y = norm2_rule(q) < 10.0 ? q[1] * s : q[1] * q[2]
end

# Three `Float64` partials: on x86-64 the C ABI returns this rule's struct tape
# through memory. In a gradient entry that also allocates an array, static
# Enzyme proves the entry's workspace constant beside such a tape from libEnzyme
# `105f4496` on. Its parent `97e92095` and earlier builds stop with `Mismatched
# activity` at the store of the workspace (snag `cpp-gradient-doc-d33adfd0`).
@kernel bounded_graph(lo::Real, hi::Real, u::Real) = begin
    y::Real = lo + (hi - lo) / (1 + exp(-u))
    dlo::Real = 1 / (1 + exp(u))
    dhi::Real = 1 / (1 + exp(-u))
    du::Real = (hi - lo) * exp(-abs(u)) / (1 + exp(-abs(u)))^2
end
const bounded_rule = scalar_derivative_rule(bounded_graph; primal=:y,
    partials=(lo=:dlo, hi=:dhi, u=:du), name=:bounded_value)
@kernel bounded_model(q::Vector{Float64}, lo::Float64, hi::Float64, x::Vector{Float64}) = begin
    y = begin
        rho = bounded_rule(lo, hi, q[1])
        sum(rho .* x)
    end
end

# Rules whose value never uses one input, as a number and as an integer. Clang passes any
# value for an argument that a function does not read, and Enzyme hands the reverse the
# call's own arguments: every gradient was 0, or the program stopped (todo `1caf313`).
@kernel unused_graph(x::Real, s::Real) = begin
    y::Real = x * x
    dx::Real = 2 * x
    ds::Real = 0 * s
end
const unused_rule = scalar_derivative_rule(unused_graph; primal=:y,
    partials=(x=:dx, s=:ds), name=:unused_number)
@kernel unused_model(q::Vector{Float64}, s::Float64) = begin
    y = unused_rule(q[1], s) + unused_rule(q[2], q[3])
end
@kernel unused_integer_graph(x::Float64, n::Int64) = begin
    y::Float64 = x * x
    dx::Float64 = 2 * x
    dn::Float64 = 0.0 * n
end
const unused_integer_rule = scalar_derivative_rule(unused_integer_graph; primal=:y,
    partials=(x=:dx, n=:dn), name=:unused_integer)
@kernel unused_integer_model(q::Vector{Float64}, s::Float64) = begin
    y = unused_integer_rule(q[1], length(q)) + unused_integer_rule(q[2], 7) + 0.0 * s
end

@testset "C++ gradient entry: a struct tape returned through memory, beside an array" begin
    source = cpp_source(bounded_model; want=:y, name=:bounded, runtime=:portable, gradient=:q)
    rule = only(cpp_registered_rules(source))
    @test occursin("struct $(rule)_tape { double r0; double r1; double r2; };", source)
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            source_text = source * """
            #include <cstdio>
            int main() {
              double q[2]={0.7,9}, x[5]={0.5,-1.25,2,0.125,3}, v=0, dq[2]={7,7};
              rk_cpp_workspace* ws = bounded_workspace_new();
              for (int call = 0; call < 3; ++call) {
                int status = call == 0 ? bounded_gradient(q,2,-1.5,2.5,x,5,&v,dq)
                                       : bounded_gradient_ws(ws,q,2,-1.5,2.5,x,5,&v,dq);
                std::printf("%d %.17g %.17g %.17g",status,v,dq[0],dq[1]);
                for (double e : x) std::printf(" %.17g",e);
                std::puts("");
              }
              bounded_workspace_free(ws);
            }
            """
            program = cpp_program(source_text; dir)
            lines = readlines(`$program`)
            @test length(lines) == 3
            x = [0.5,-1.25,2.0,0.125,3.0]
            logistic = 1 / (1 + exp(-0.7))
            for line in lines
                v = parse.(Float64,split(line))
                @test v[1] == 0
                @test v[2] ≈ sum(x) * (-1.5 + 4 * logistic)
                @test v[3] ≈ sum(x) * 4 * logistic * (1 - logistic)
                @test v[4] == 0
                @test v[5:9] == x
            end
        end
    end
end

@testset "C++ scalar rules: a result that only decides a branch ($runtime)" for runtime in (:exceptions, :portable)
    models = (compared_value=compared_value, compared_struct=compared_struct, compared_heap=compared_heap)
    sources = map((name, model) -> cpp_source(model; want=:y, name, runtime), keys(models), values(models))
    for source in sources
        # Every reverse checks the result's shadow before it reads the shadow.
        @test occursin(r"_reverse\([^{]*\) \{\n  if \(rk_rule_out_shadow == rk_rule_out\) \{ ", source)
    end
    # The heap tape goes back on that path too.
    @test occursin(runtime === :portable ?
        "if (rk_rule_out_shadow == rk_rule_out) { rk_cpp::workspace_give(rk_rule_tape, rk_caller_context.ws); return; }" :
        "if (rk_rule_out_shadow == rk_rule_out) { std::free(rk_rule_tape); return; }", last(sources))
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        # The portable wrapper reads the status, so Enzyme splits the export
        # into an augmented forward and a reverse.
        wrapper(name) = "static double call_$name(const double* q, int64_t n, double s) { " *
            (runtime === :portable ? "double v=0; if ($name(q,n,s,&v)) return 1e300; return v;" :
                                     "return $name(q,n,s);") * " }\n"
        check(name) = """
              { double dq[2]={}; __enzyme_autodiff((void*)call_$name,enzyme_dup,q,dq,enzyme_const,(int64_t)2,enzyme_const,1.3);
                std::printf("%.17g %.17g %.17g\\n",call_$name(q,2,1.3),dq[0],dq[1]); }
        """
        driver = """
        #include <cstdio>
        extern "C" { extern int enzyme_dup, enzyme_const;
          double __enzyme_autodiff(void*, ...); }
        """ * join(wrapper.(keys(models))) * """
        int main() {
          double points[2][2]={{0.75,-2},{3,2}};
          for (double* q : points) {
        """ * join(check.(keys(models))) * "  }\n}\n"
        mktempdir() do dir
            source_text = join(sources) * driver
            program = cpp_program(source_text; dir, exceptions = runtime === :exceptions)
            rows = [parse.(Float64,split(line)) for line in readlines(`$program`)]
            @test length(rows) == 6
            # Below each threshold y = s*q[1], above it y = q[1]*q[2].
            @test all(row -> row ≈ [0.75*1.3, 1.3, 0.0], rows[1:3])
            @test all(row -> row ≈ [6.0, 2.0, 3.0], rows[4:6])
        end
    end
end

@testset "C++ scalar rules: an input that the value never uses ($runtime)" for runtime in (:exceptions, :portable)
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        sources = map((name, model) -> cpp_source(model; want=:y, name, runtime),
                      (:unused_model, :unused_integer_model), (unused_model, unused_integer_model))
        # A caller that reads the status, and one that hands on the value.
        bodies(name) = runtime === :portable ?
            ("double v=0; if ($name(q,n,s,&v)) return 1e300; return v;", "double v=0; $name(q,n,s,&v); return v;") :
            ("return $name(q,n,s);",)
        calls = [body for name in (:unused_model, :unused_integer_model) for body in bodies(name)]
        driver = """
        #include <cstdio>
        extern "C" { extern int enzyme_dup, enzyme_const;
          double __enzyme_autodiff(void*, ...); }
        """ * join("static double call_$k(const double* q, int64_t n, double s) { $body }\n" for (k, body) in enumerate(calls)) *
            "int main() {\n  double q[3]={0.5,-2,1.5};\n" * join("""
          { double dq[3]={}; __enzyme_autodiff((void*)call_$k,enzyme_dup,q,dq,enzyme_const,(int64_t)3,enzyme_const,1.3);
            std::printf("%.17g %.17g %.17g %.17g\\n",call_$k(q,3,1.3),dq[0],dq[1],dq[2]); }
        """ for k in eachindex(calls)) * "}\n"
        mktempdir() do dir
            program = cpp_program(join(sources) * driver; dir, exceptions = runtime === :exceptions)
            rows = [parse.(Float64,split(line)) for line in readlines(`$program`)]
            @test length(rows) == length(calls) && all(row -> row ≈ [4.25, 1.0, -4.0, 0.0], rows)
        end
    end
end

@testset "C++ scalar rule graph adapters" begin
    for runtime in (:exceptions, :portable)
        source = cpp_source(scalar_model; want=:y, name=:scalar64, runtime)
        source32 = cpp_source(scalar_model32; want=:y, name=:scalar32, runtime)
        mixed = cpp_source(mixed_model; want=:y, name=:mixed, runtime)
        cube32 = cpp_source(cube_model32; want=:y, name=:cube32, runtime)
        square, square32, mixed_rule_name, cube = only.(cpp_registered_rules.((source, source32, mixed, cube32)))
        @test occursin("__enzyme_register_gradient_", source)
        @test occursin(square * "_augment", source)
        @test occursin(square * "_reverse", source)
        @test !occursin("__RK_CPP_ERROR_RETURN__", source)
        # The tape (src/cpp_rules.jl, "Lifetimes"): two partials are a struct
        # by value, in the inputs' precision; one partial, the integer input's
        # being dropped, is the value.
        @test occursin("struct $(square)_tape { double r0; double r1; };", source)
        @test occursin("static $(square)_tape $(square)_augment(", source)
        @test occursin("struct $(square32)_tape { float r0; float r1; };", source32)
        @test !occursin("tape_buffer", source) && !occursin("tape_buffer", source32)
        @test occursin("static double $(mixed_rule_name)_augment(", mixed)
        @test !occursin("tape_buffer", mixed)
        @test occursin("static float $(cube)_augment(", cube32)
        @test source == cpp_source(scalar_model; want=:y, name=:scalar64, runtime)
        three = cpp_source(three_calls; want=:y, name=:three, runtime)
        @test count("double rk_rule_result_double{};", three) == 1
        @test count("&rk_rule_result_double);", three) == 3
        @test !occursin("rk_rule_result_float", three)
        @test occursin("float rk_rule_result_float{};", cube32)
        if any(isnothing, cpp_library_tools())
            @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
            continue
        end
        call64 = runtime === :portable ?
            "double v=0; if (scalar64(q,n,s,&v)) return 1e300; return v;" : "return scalar64(q,n,s);"
        call32 = runtime === :portable ?
            "float v=0; if (scalar32(q,n,(float)s,&v)) return 1e30; return v;" : "return scalar32(q,n,(float)s);"
        callmixed = runtime === :portable ?
            "double v=0; if (mixed(x,n,&v)) return 1e300; return v;" : "return mixed(x,n);"
        callcube = runtime === :portable ?
            "float v=0; if (cube32(q,n,&v)) return 1e30; return v;" : "return cube32(q,n);"
        driver = """
        #include <cstdio>
        extern "C" { extern int enzyme_dup, enzyme_const;
          double __enzyme_autodiff(void*, ...); }
        static double f(const double* q, int64_t n, double s) { $call64 }
        static double g(const float* q, int64_t n, double s) { $call32 }
        static double h(double x, int64_t n) { $callmixed }
        static double c(const float* q, int64_t n) { $callcube }
        int main() {
          double q[5]={1,-2,0.5,3,-4}; float p[5]={1,-2,0.5,3,-4};
          for(int64_t n : {0,1,5}) {
            double dq[5]={}; float dp[5]={};
            double ds=__enzyme_autodiff((void*)f,enzyme_dup,q,dq,enzyme_const,n,1.3);
            double dt=__enzyme_autodiff((void*)g,enzyme_dup,p,dp,enzyme_const,n,1.3);
            std::printf("%lld %.17g %.17g",(long long)n,f(q,n,1.3),ds);
            for(int i=0;i<5;++i) std::printf(" %.17g",dq[i]);
            std::printf(" %.9g %.9g",(double)g(p,n,1.3f),(double)dt);
            for(int i=0;i<5;++i) std::printf(" %.9g",(double)dp[i]);
            std::puts("");
          }
          double dq[5]={};
          __enzyme_autodiff((void*)f,enzyme_dup,q,dq,enzyme_const,(int64_t)5,enzyme_const,1.3);
          for(int i=0;i<5;++i) std::printf("%.17g ",dq[i]);
          std::puts("");
          double dx=__enzyme_autodiff((void*)h,1.25,enzyme_const,(int64_t)7);
          std::printf("%.17g %.17g\\n",h(1.25,7),dx);
          float dc[5]={};
          __enzyme_autodiff((void*)c,enzyme_dup,p,dc,enzyme_const,(int64_t)5);
          std::printf("%.9g",c(p,5));
          for(int i=0;i<5;++i) std::printf(" %.9g",(double)dc[i]);
          std::puts("");
        }
        """
        mktempdir() do dir
            source_text = source * source32 * mixed * cube32 * driver
            program = cpp_program(source_text; dir, exceptions = runtime === :exceptions)
            ir=cpp_enzyme_ir(dir)
            @test occursin(Regex("call [^\n]*$(square)_augment"),ir)
            @test occursin(Regex("call [^\n]*$(square)_reverse"),ir)
            lines=readlines(`$program`)
            @test length(lines)==6
            q=[1.0,-2.0,0.5,3.0,-4.0]
            for (line,n) in zip(lines[1:3],(0,1,5))
                v=parse.(Float64,split(line))
                expected=[1.3*sum(abs2,q[1:n]),sum(abs2,q[1:n]),
                    [i<=n ? 2*1.3*q[i] : 0.0 for i in 1:5]...]
                @test v[1]==n
                @test v[2:8] ≈ expected
                @test v[9:15] ≈ expected rtol=2e-6
            end
            @test parse.(Float64,split(lines[4])) ≈ 2*1.3 .* q
            @test parse.(Float64,split(lines[5])) == [8.75,7.0]
            @test parse.(Float64,split(lines[6])) ≈ [sum(q .^ 3); 3 .* q .^ 2] rtol=2e-6
        end
        # The status-reading caller makes Enzyme differentiate the portable
        # export in split mode, which keeps the result slot on the heap until
        # the reverse: once for the function, not once per call. The export's
        # body is `three_ws`, which `three` calls without a workspace.
        runtime === :portable || continue
        callthree = "double v=0; if (three(q,n,s,&v)) return 1e300; return v;"
        mktempdir() do dir
            source_text = three * """
            #include <cstdio>
            extern "C" { extern int enzyme_dup, enzyme_const;
              double __enzyme_autodiff(void*, ...); }
            static double f(const double* q, int64_t n, double s) { $callthree }
            int main() {
              double q[3]={0.5,-2,1.5}, dq[3]={};
              __enzyme_autodiff((void*)f,enzyme_dup,q,dq,enzyme_const,(int64_t)3,enzyme_const,1.3);
              std::printf("%.17g %.17g %.17g %.17g\\n",f(q,3,1.3),dq[0],dq[1],dq[2]);
            }
            """
            program = cpp_program(source_text; dir)
            ir=cpp_enzyme_ir(dir)
            @test occursin("@augmented_three_ws(", ir)
            # A slot per call kept three.
            @test count(r"call [^\n]*@malloc\([^\n]*!enzyme_fromstack", ir) <= 1
            v=parse.(Float64,split(readchomp(`$program`)))
            q, s = [0.5,-2.0,1.5], 1.3
            @test v[1] ≈ s*q[1]^2 + (s*q[2]^2)*(s*q[3]^2)
            @test v[2:4] ≈ [2s*q[1], 2s*q[2]*s*q[3]^2, s*q[2]^2*2s*q[3]]
        end
    end
end
end
