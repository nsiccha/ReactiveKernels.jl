module CppGradientStatusTests
# A derivative rule that fails in the gradient but not in the primal: the gradient
# entry returns the rule's error, keeps the value and zeroes the derivatives,
# without and with a workspace, and a later call that succeeds is not affected.
using ReactiveKernels, DifferentiationInterface, Enzyme, Test, Libdl
using ReactiveKernels: cpp_source, derivative_rule, ad_value_and_gradient_kernel

const V = Vector{Float64}
# The reverse alone reads entry `k`, which `x` may not have (error 3).
@kernel gs_sum_graph(x::V, k::Int64, ybar::Float64) = begin
    y::Float64 = sum(abs2, x)
    x_bar::V = (2.0 * ybar * (x[k] - x[k] + 1.0)) .* x
end
const gs_sum = derivative_rule(gs_sum_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, k = nothing), name = :gs_sum)
@kernel gs_twice_graph(x::V, k::Int64, ybar::V) = begin
    y::V = 2.0 .* x
    x_bar::V = (2.0 * (ybar[k] - ybar[k] + 1.0)) .* ybar
end
const gs_twice = derivative_rule(gs_twice_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, k = nothing), name = :gs_twice)
@kernel gs_product_graph(x::Float64, table::V, k::Int64, ybar::Float64) = begin
    y::Float64 = x * x + length(table)
    x_bar::Float64 = 2.0 * x * ybar * table[k]
end
const gs_product = derivative_rule(gs_product_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar, table = nothing, k = nothing), name = :gs_product)
# The primal is one plain operation that cannot fail.
@kernel gs_tanh_graph(x::Float64, ybar::Float64) = begin
    y::Float64 = tanh(x)
    x_bar::Float64 = (1.0 - tanh(x)^2) * ybar
end
const gs_tanh = derivative_rule(gs_tanh_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar,), name = :gs_tanh)

# Gradients 2q and 2, for k in 1:length(q).
@kernel gs_scalar_result(q::V, k::Int64) = begin lp = gs_sum(q, k) end
@kernel gs_vector_result(q::V, k::Int64) = begin lp = sum(gs_twice(q, k)) end
# Enzyme does not see that `ones(…)` is constant, so the rule's forward pass
# refuses it (error 1) for every `k`. The rule's primal cannot fail.
@kernel gs_number(q::V, k::Int64) = begin lp = gs_product(q[1], ones(length(q)), k) end
# The rule that fails is not the last one the reverse pass runs.
@kernel gs_both(q::V, k::Int64) = begin lp = gs_sum(q, 1) + sum(gs_twice(gs_twice(q, 1), k)) + gs_sum(q, 1) end
@kernel gs_operation(q::V, k::Int64) = begin lp = gs_tanh(q[2]) + gs_sum(q, k) end
# A rule's reverse calls the gradient of another kernel, after the reverse of
# `gs_sum` has failed.
@kernel gs_cube(z::Float64) = begin f = z * z * z end
const gs_slope = ad_value_and_gradient_kernel(gs_cube, AutoEnzyme(); active = :z, want = :f)
@kernel gs_nested_graph(x::V, ybar::Float64) = begin
    y::Float64 = sum(abs2, x)
    slope = gs_slope(ybar)
    x_bar::V = (2.0 / 3.0 * slope[2]) .* x
end
const gs_nested = derivative_rule(gs_nested_graph; primal = :y, covector = :ybar,
    cotangents = (x = :x_bar,), name = :gs_nested)
@kernel gs_sums(q::V, k::Int64) = begin lp = gs_nested(q) + gs_sum(q, k) end
const gs_sums_gradient = ad_value_and_gradient_kernel(gs_sums, AutoEnzyme(); active = :q, want = :lp)
@kernel gs_outer(q::V, k::Int64) = begin
    both = gs_sums_gradient(q, k)
    lp = sum(both[2])
end
const GRADIENTS = (gs_scalar_result = q -> 2 .* q, gs_vector_result = q -> fill(2.0, length(q)),
    gs_number = nothing, gs_both = q -> 4 .* q .+ 4,
    gs_operation = q -> 2 .* q .+ [0.0, 1 - tanh(q[2])^2, 0.0])
kernels() = (; gs_scalar_result, gs_vector_result, gs_number, gs_both, gs_operation)

@testset "a gradient entry returns a rule's own failure" begin
    sources = map(name -> cpp_source(kernels()[name]; want = :lp, name, runtime = :portable, gradient = :q),
                  keys(GRADIENTS))
    outer = cpp_source(gs_outer; want = :lp, name = :gs_outer, runtime = :portable)
    @test all(contains("rk_cpp::rule_failed(rk_caller_context, rk_context.error);"), sources)
    # A program without a rule needs no workspace of its own.
    @kernel gs_plain(q::V) = begin lp = sum(abs2, q) end
    @test !occursin(".unkept = 1;", cpp_source(gs_plain; want = :lp, runtime = :portable, gradient = :q))

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    mktempdir() do dir
        path(ext) = joinpath(dir, "status" * ext)
        write(path(".cpp"), join([sources...; outer], "\n"))
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -Wall -Werror -S -emit-llvm $(path(".cpp")) -o $(path(".ll"))`)
        run(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $(path(".ll")) -o $(path(".e.ll"))`;
                     stderr = path(".log")))
        run(`$opt -passes=default\<O2\> $(path(".e.ll")) -o $(path(".bc"))`)
        run(`$clang -shared -fPIC $(path(".bc")) -o $(path("." * Libdl.dlext))`)
        handle = Libdl.dlopen(path("." * Libdl.dlext))
        q = [0.5, -1.5, 2.0]
        @testset "$name" for name in keys(GRADIENTS)
            symbol(suffix) = Libdl.dlsym(handle, Symbol(name, suffix))
            workspace = ccall(symbol(:_workspace_new), Ptr{Cvoid}, ())
            function called(ws, k)
                value, dq = Ref(-1.0), fill(7.0, length(q))
                status = ccall(symbol(:_gradient_ws), Cint,
                    (Ptr{Cvoid}, Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}), ws, q, length(q), k, value, dq)
                status, value[], dq
            end
            for ws in (C_NULL, workspace), k in (1, 4, 3, 0, 2)
                status, value, dq = called(ws, k)
                if name === :gs_number
                    @test (status, value, dq) == (1, -1.0, zeros(3))
                elseif k in eachindex(q)
                    @test (status, value) == (0, prepare(kernels()[name]; want = :lp)(q, k))
                    @test dq ≈ GRADIENTS[name](q)
                else
                    @test (status, value, dq) == (3, -1.0, zeros(3))
                end
            end
            ccall(symbol(:_workspace_free), Cvoid, (Ptr{Cvoid},), workspace)
        end
        @testset "a gradient within a rule's reverse" begin
            workspace = ccall(Libdl.dlsym(handle, :gs_outer_workspace_new), Ptr{Cvoid}, ())
            for ws in (C_NULL, workspace), k in (1, 4, 2)
                value = Ref(-1.0)
                status = ccall(Libdl.dlsym(handle, :gs_outer_ws), Cint,
                    (Ptr{Cvoid}, Ptr{Float64}, Int64, Int64, Ref{Float64}), ws, q, length(q), k, value)
                @test k in eachindex(q) ? status == 0 && value[] ≈ 4sum(q) : (status, value[]) == (3, -1.0)
            end
            ccall(Libdl.dlsym(handle, :gs_outer_workspace_free), Cvoid, (Ptr{Cvoid},), workspace)
        end
        Libdl.dlclose(handle)
    end
end
end
