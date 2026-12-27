using Test, ReactiveKernels, ReactiveKernelsCpp
import ReactiveKernelsJS
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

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
    if ReactiveKernelsJS.default_node() === nothing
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
    if ReactiveKernelsJS.default_node() === nothing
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

# Two names of one computed value read by a module of several functions, as two
# BRM walks over one time column give (`cdar_mu_t_t` and `cdar_shared_t_t`, both
# `brm_walk_positions(t, levels)`, which the model's graph joins; snag
# jax-two-cdar-wal-c0007744). Every function reads the names in the same input
# slots, which `prepare_data` computes once for all of them.
@kernel runtime_alias_functions(raw::Vector{Float64}, scale::Float64) = begin
    left = copy(raw)
    right = left
    first_total = scale * sum(left)
    second_total = scale * sum(right) + 1.0
    return first_total, second_total
end

@testset "the functions of one JAX module share their alias input slots" begin
    spec = runtime_alias_functions
    g = getfield(spec, :graph)
    @test ReactiveKernels.canon_id(g, spec[:left].id) == ReactiveKernels.canon_id(g, spec[:right].id)
    have = (:left, :right, :scale)
    functions = (first = :first_total, second = :second_total,
                 both = (first = :first_total, second = :second_total))
    x = [1.0, 2.0, 3.0]
    bound = jax_source(spec; have, functions, data = (left = 2x, right = 2x))
    unbound = jax_source(spec; have, functions,
                         types = (Vector{Float64}, Vector{Float64}, Float64))
    for src in (bound, unbound)
        @test all(f -> occursin("def $f(", src.text), ("first", "second", "both"))
        @test occursin("conflicting values", src.text)
    end
    @test occursin("def prepare_data(", bound.text)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            paths = map(("bound" => bound, "unbound" => unbound)) do (name, src)
                path = joinpath(dir, name * ".py")
                write(path, src)
                path
            end
            program = """
            import importlib.util, jax, numpy as np
            def load(name, path):
                spec = importlib.util.spec_from_file_location(name, path)
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                return m
            bound = load('bound', $(_rk_py(paths[1])))
            unbound = load('unbound', $(_rk_py(paths[2])))
            one = lambda r: r[0] if isinstance(r, (tuple, list)) else r
            for n in (0, 1, 7):
                left = 2 * np.arange(1., n + 1)
                first, second = 2.0 * left.sum(), 2.0 * left.sum() + 1.0
                prepared = bound.prepare_data(left=left, right=left.copy())
                for m, args, kwargs in ((bound, (2.0,), prepared),
                                        (unbound, (left, left.copy(), 2.0), {})):
                    np.testing.assert_allclose(one(jax.jit(m.first)(*args, **kwargs)), first)
                    np.testing.assert_allclose(one(jax.jit(m.second)(*args, **kwargs)), second)
                    both = jax.jit(m.both)(*args, **kwargs)
                    np.testing.assert_allclose(both['first'], first)
                    np.testing.assert_allclose(both['second'], second)
            calls = (lambda: bound.second(2.0, **bound.prepare_data(left=np.array([2.]), right=np.array([4.]))),
                     lambda: unbound.second(np.array([2.]), np.array([4.]), 2.0))
            for call in calls:
                try:
                    np.asarray(one(call()))
                except Exception as e:
                    assert 'conflicting values' in str(e), str(e)
                else:
                    raise AssertionError('alias conflict was accepted')
            print('module alias slots: values of every function, bound and unbound, and conflicts')
            """
            errors = joinpath(dir, "stderr.txt")
            try
                run(pipeline(`$RK_JAX_PYTHON -c $program`; stderr = errors))
            catch
                error(join(last(readlines(errors), 20), "\n"))
            end
            @test true
        end
    end
end
