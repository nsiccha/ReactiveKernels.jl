using Test, ReactiveKernels
include("jax_python.jl")

@kernel runtime_alias_sum(raw::Vector{Float64}, scale::Float64) = begin
    left = copy(raw)
    right = left
    total = scale * (sum(left) + 2sum(right))
    return total
end

@testset "emitted runtime alias boundaries" begin
    p = plan(runtime_alias_sum;have=(:left,:right,:scale),want=:total)
    k = prepare(p)
    types = (Vector{Float64},Vector{Float64},Float64)
    @test ReactiveKernels.canon_id(runtime_alias_sum.graph,runtime_alias_sum[:left].id) ==
        ReactiveKernels.canon_id(runtime_alias_sum.graph,runtime_alias_sum[:right].id)
    js = ReactiveKernels.js_source(p;name=:alias_sum,types)
    jax = jax_source(p;name=:alias_sum,types)
    good = [(Float64.(1:n),Float64.(1:n),2.0) for n in (0,1,7,97)]
    bad = [([1.0],[2.0],2.0), ([0.0],[-0.0],2.0), ([1.0],[1.0,2.0],2.0)]
    @test occursin("for (let i = 0; i < a.length; i++)",js)
    @test occursin("jnp.all(equal)",jax.text)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for emitted alias checks"
    else
      for runtime in (:exceptions,:portable)
        cpp = cpp_source(p;name=:alias_sum,runtime,types)
        @test occursin("aliases_equal",cpp)
        mktempdir() do dir
            source, executable = joinpath(dir,"aliases.cpp"), joinpath(dir,"aliases")
            wrapper = runtime === :portable ? "return alias_sum(a,n,b,m,2.0,&out)==0;" :
                "try { out=alias_sum(a,n,b,m,2.0); return true; } catch (const std::invalid_argument&) { return false; }"
            write(source,cpp * "\n#include <vector>\nbool checked(const double* a,int64_t n,const double* b,int64_t m,double& out) { $wrapper }\n" * raw"""
            #include <cassert>
            int main() {
              double result;
              for (int n : {0, 1, 7, 97}) {
                std::vector<double> a(n), b(n);
                for (int i=0; i<n; ++i) a[i]=b[i]=i+1;
                assert(checked(a.data(),n,b.data(),n,result));
                assert(result==3.0*n*(n+1));
              }
              for (int which : {0, 1, 2}) {
                double a[1]={which==1 ? 0.0 : 1.0}, b[2]={which==1 ? -0.0 : 2.0, 3.0};
                assert(!checked(a,1,b,which==2 ? 2 : 1,result));
              }
              double a[1]={NAN}, b[1]={NAN};
              assert(checked(a,1,b,1,result) && std::isnan(result));
            }
            """)
            run(`$compiler -std=c++17 -O1 $source -o $executable`)
            run(`$executable`)
            @test true
        end
      end
    end
    if ReactiveKernels._js_default_node() === nothing
        @test_skip "Node.js is needed for emitted alias checks"
    else
      for vectors in (:array,:float64array)
        outcomes = ReactiveKernels.js_run(js,:alias_sum,[good;bad];vectors)
        for (args,outcome) in zip(good,outcomes)
            @test outcome.error === nothing
            @test !outcome.inputs_mutated
            @test outcome.value ≈ k(args...)
        end
        @test all(outcome -> outcome.julia_error && outcome.error == "ArgumentError",outcomes[length(good)+1:end])
      end
    end
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir,"aliases.py")
            write(path,jax)
            program = """
            import importlib.util, jax, jax.numpy as jnp, numpy as np
            spec = importlib.util.spec_from_file_location('aliases', $(_rk_py(path)))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            counts = []
            for n in (0, 1, 7, 97):
                x = jnp.arange(1, n+1, dtype=jnp.float64)
                value = m.alias_sum(x, x, 2.0)[0]
                assert np.allclose(value, 6*np.sum(np.asarray(x)))
                gradient = jax.grad(lambda z: m.alias_sum(z, z, 2.0)[0])(x)
                assert np.allclose(gradient, np.full(n, 6.0))
                trace = jax.make_jaxpr(m.alias_sum)(x, x, 2.0)
                counts.append(len(trace.jaxpr.eqns))
            # Diagnostic bound: growing the data adds no per-element regions.
            assert max(counts) - min(counts) < 10, counts
            for a, b in (([1.0],[2.0]), ([0.0],[-0.0]), ([1.0],[1.0,2.0])):
                try:
                    np.asarray(m.alias_sum(jnp.array(a), jnp.array(b), 2.0))
                except Exception as e:
                    assert 'conflicting values' in str(e), str(e)
                else:
                    raise AssertionError('alias conflict was accepted')
            assert np.isnan(np.asarray(m.alias_sum(jnp.array([np.nan]),jnp.array([np.nan]),2.0)))
            print('alias JAX values, ordinary gradients, conflicts and trace sizes:', counts)
            """
            errors = joinpath(dir,"stderr.txt")
            try
                run(pipeline(`$RK_JAX_PYTHON -c $program`;stderr=errors))
            catch
                error(join(last(readlines(errors),20),"\n"))
            end
            @test true
        end
    end
end

@testset "JavaScript matrix and ragged alias checks" begin
    if ReactiveKernels._js_default_node() === nothing
        @test_skip "Node.js is needed for emitted alias checks"
    else
        cases = (([Float64[],[1.0,2.0],[3.0]], [Float64[],[1.0,4.0],[3.0]]),
                 (reshape(Float64.(1:6),2,3), zeros(2,3)),
                 (zeros(0,3),zeros(0,4)))
        for (x,bad) in cases
            g = Graph()
            left,right = value!(g,:left,typeof(x)),value!(g,:right,typeof(x))
            g.aliases[right.id] = left.id
            p = plan(g;have=(left,right),want=(left,))
            source = ReactiveKernels.js_source(p;name=:alias_identity)
            for vectors in (:array,:float64array)
                good, conflict = ReactiveKernels.js_run(source,:alias_identity,
                    [(x,deepcopy(x)),(x,bad)];vectors)
                @test good.error === nothing
                @test !good.inputs_mutated
                @test good.value == x
                @test conflict.julia_error && conflict.error == "ArgumentError"
            end
        end
    end
end
