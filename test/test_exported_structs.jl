module TestExportedStructs
# `jax_source` and `cpp_source` translate an immutable struct as the record of
# its fields: constructed from data once, then applied by the methods its
# author wrote (src/records.jl). Values are checked against native Julia and
# derivatives against closed forms.
using ReactiveKernels, Test
import Eigen_jll
include(joinpath(@__DIR__, "jax_python.jl"))

# A plain struct beside arrays, built by Julia's own constructor.
struct Window
    centered::Bool
    weights::Vector{Float64}
    order::Int64
end
@traceable make_window(x, order) = Window(order > 1, x .* 2.0, order)
@traceable apply_window(w::Window, b) = w.centered ? sum(w.weights) * b * w.order : b
@kernel window_model(x::Vector{Float64}, order::Int64, b::Float64) = begin
    w = make_window(x, order)
    y = apply_window(w, b)
end

# A parametric struct with an inner constructor and an outer one that fills in
# a default: neither has recorded source.
struct Scaled{T}
    factor::T
    values::Vector{T}
    Scaled(factor::T, values::Vector{T}) where {T} = new{T}(factor + one(T), values)
end
Scaled(values::Vector{Float64}) = Scaled(2.0, values)
@traceable scaled_total(s::Scaled, b) = s.factor * sum(s.values) * b
@kernel constructor_model(x::Vector{Float64}, b::Float64) = begin
    s = Scaled(x)
    y = scaled_total(s, b)
end

# A lazily scaled matrix with its own product.
struct RowScaled <: AbstractMatrix{Float64}
    scale::Float64
    values::Matrix{Float64}
end
@traceable Base.size(A::RowScaled) = size(A.values)
@traceable function Base.getindex(A::RowScaled, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    A.scale * A.values[i, j]
end
@traceable Base.:*(A::RowScaled, b::AbstractVector{Float64}) = A.scale .* (A.values * b)
@kernel product_model(scale::Float64, V::Matrix{Float64}, b::Vector{Float64}) = begin
    A = RowScaled(scale, V)
    f = A * b
    y = sum(abs2, f)
end

# A matrix whose author wrote only `size` and `getindex`: every other method
# is Julia's, over the entries these give.
struct Outer <: AbstractMatrix{Float64}
    left::Vector{Float64}
    right::Vector{Float64}
end
@traceable Base.size(A::Outer) = (length(A.left), length(A.right))
@traceable Base.getindex(A::Outer, i::Int, j::Int) = A.left[i] * A.right[j] + 1.0
@kernel entries_model(u::Vector{Float64}, v::Vector{Float64}, b::Vector{Float64}) = begin
    A = Outer(u, v)
    f = A * b
    total = sum(A)
    corner = A[end, 1] + A[1, end]
    shape = size(A, 1) + 10 * size(A, 2) + 100 * length(A)
    y = sum(f) + total + corner + shape + sum(A .* 2.0) + sum(A[:, 1])
end

# The same record contributes its entries as an axis and its fields as a shared value.
@kernel record_plate(u::Vector{Float64}, v::Vector{Float64}) = begin
    A = Outer(u, v)
    cells = plate(A, Ref(A)) do entry, table
        entry + table.left[1]
    end
    y = sum(cells)
end

const V = [0.5 -1.0; 2.0 0.25; -0.75 1.5]
const B = [1.5, -0.4]
const U = [0.3, -0.2, 0.9]

# Compile `source` with a `main` whose body prints numbers, and read them.
const CXX = Sys.which(get(ENV, "CXX", "c++"))
const EIGEN_INCLUDE = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end
# Static Enzyme, for the gradient entries: an LLVM 21 plugin and its tools.
const ENZYME = let plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", ""),
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")),
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    isempty(plugin) || clang === nothing || opt === nothing ? nothing : (; plugin, clang, opt)
end
function run_cpp(sources, body; flags = `-O1`, enzyme = nothing)
    mktempdir() do dir
        file = joinpath(dir, "check.cpp")
        check = joinpath(dir, "check")
        write(file, join(sources, "\n"), """
#include <cstdio>
#include <cstring>
#include <vector>
static void show(double v) { std::printf("%.17g\\n", v); }
int main() {
$body
    return 0;
}
""")
        if enzyme === nothing
            run(`$CXX -std=c++17 $flags -fno-exceptions -isystem $EIGEN_INCLUDE $file -o $check`)
        else
            ll, differentiated, optimized = (joinpath(dir, "check" * ext) for ext in (".ll", ".e.ll", ".bc"))
            run(`$(enzyme.clang) -std=c++17 -O2 -fno-exceptions -isystem $EIGEN_INCLUDE -S -emit-llvm $file -o $ll`)
            run(`$(enzyme.opt) -load-pass-plugin=$(enzyme.plugin) -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $differentiated`)
            run(`$(enzyme.opt) -passes=default\<O2\> $differentiated -o $optimized`)
            run(`$(enzyme.clang) $optimized -o $check`)
        end
        parse.(Float64, split(readchomp(`$check`)))
    end
end
cpp_array(x) = isempty(x) ? "{}" : "{" * join(repr.(Float64.(vec(x))), ", ") * "}"
portable(spec, name; kwargs...) = cpp_source(spec; want = :y, name, runtime = :portable, kwargs...)

@testset "cpp_source constructs and applies immutable structs" begin
    window = portable(window_model, :window)
    constructed = portable(constructor_model, :constructed)
    product = portable(product_model, :product)
    entries = portable(entries_model, :entries)
    if CXX === nothing
        @test_skip "C++ execution requires a C++ compiler"
    else
        for order in (0, 1, 3)
            values = run_cpp([window], """
    const std::vector<double> x = $(cpp_array(U));
    double y;
    if (window(x.data(), x.size(), $order, 1.25, &y) != 0) return 1;
    show(y);""")
            @test only(values) ≈ prepare(window_model; want = :y)(U, order, 1.25)
        end
        values = run_cpp([constructed], """
    const std::vector<double> x = $(cpp_array(U));
    double y;
    if (constructed(x.data(), x.size(), 1.25, &y) != 0) return 1;
    show(y);""")
        @test only(values) ≈ 3.0 * sum(U) * 1.25
        values = run_cpp([product], """
    const std::vector<double> v = $(cpp_array(V)), b = $(cpp_array(B));
    product_inputs in{1.5, {v.data(), 3, 2}, {b.data(), 2}};
    product_outputs out{};
    if (product(&in, &out) != 0) return 1;
    show(out.rk_y);""")
        @test only(values) ≈ sum(abs2, 1.5 .* (V * B))
        dense = U * B' .+ 1.0
        values = run_cpp([entries], """
    const std::vector<double> u = $(cpp_array(U)), v = $(cpp_array(B)), b = $(cpp_array(B));
    double y;
    if (entries(u.data(), 3, v.data(), 2, b.data(), 2, &y) != 0) return 1;
    show(y);""")
        @test only(values) ≈ sum(dense * B) + sum(dense) + dense[end, 1] + dense[1, end] +
            3 + 20 + 600 + 2sum(dense) + sum(dense[:, 1])
    end
end

@testset "a plate iterates a struct matrix and shares it through Ref" begin
    source = portable(record_plate, :record_plate)
    @test count(r"for \(int64_t rk_plate_index", source) == 2
    if CXX === nothing
        @test_skip "C++ execution requires a C++ compiler"
    else
        # The empty plate must skip the read of left[1]. One entry handles every size.
        cases = ((U, B), (U[1:1], B), (Float64[], B), (U, Float64[]), (repeat(U, 17), B))
        driver = join(("""
    {
        const std::vector<double> u = $(cpp_array(u)), v = $(cpp_array(v));
        double y;
        if (record_plate(u.data(), u.size(), v.data(), v.size(), &y) != 0) return 1;
        show(y);
    }""" for (u, v) in cases), "\n")
        native = prepare(record_plate; want = :y)
        @test run_cpp([source], driver) ≈ [native(u, v) for (u, v) in cases]
    end
end

# Run a driver that imports the emitted modules, and report whether it passed.
const JAX_PRELUDE = """
import jax
jax.config.update('jax_enable_x64', True)
import numpy as np
close = lambda a, b: np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-10, atol=1e-10)
"""
function run_jax(modules, driver)
    mktempdir() do dir
        foreach(name -> write(joinpath(dir, "$name.py"), string(modules[name])), keys(modules))
        check = joinpath(dir, "check.py")
        write(check, JAX_PRELUDE, driver)
        success(pipeline(`$RK_JAX_PYTHON $check`; stderr))
    end
end

const JAX_DRIVER = """
import window, constructed, product, product_prepared, entries
U, V, B = np.array([0.3, -0.2, 0.9]), np.array([[0.5, -1.0], [2.0, 0.25], [-0.75, 1.5]]), np.array([1.5, -0.4])
for order in (0, 1, 3):
    data = window.prepare_data(x=U, order=order)
    value, slope = jax.jit(jax.value_and_grad(lambda b: window.kernel(b=b, **data)))(1.25)
    expected = 2 * U.sum() * order if order > 1 else 1.0
    close(value, expected * 1.25)
    close(slope, expected)
close(jax.jit(constructed.kernel)(U, 1.25), 3.75 * U.sum())
close(jax.grad(constructed.kernel)(U, 1.25), np.full(3, 3.75))

W = 1.5 * V
prepared = product_prepared.prepare_data(scale=1.5, V=V)
for f in (lambda b: product.kernel(1.5, V, b), lambda b: product_prepared.kernel(b=b, **prepared)):
    value, slope = jax.jit(jax.value_and_grad(f))(B)
    close(value, np.sum((W @ B) ** 2))
    close(slope, 2 * W.T @ (W @ B))

A = np.outer(U, B) + 1.0
value, slope = jax.jit(jax.value_and_grad(entries.kernel, argnums=2))(U, B, B)
close(value, (A @ B).sum() + 3 * A.sum() + A[-1, 0] + A[0, -1] + 623 + A[:, 0].sum())
close(slope, A.sum(axis=0))
"""

@testset "jax_source constructs and applies immutable structs" begin
    modules = (
        window = jax_source(window_model; want = :y, data = (:x, :order)),
        constructed = jax_source(constructor_model; want = :y),
        product = jax_source(product_model; want = :y),
        product_prepared = jax_source(product_model; want = :y, data = (:scale, :V)),
        entries = jax_source(entries_model; want = :y),
    )
    # Construction from data alone is `prepare_data`'s; the function applies.
    @test occursin("def prepare_data(", string(modules.product_prepared))
    if !rk_jax_available()
        @test_skip "JAX execution requires RK_JAX_PYTHON"
    else
        @test run_jax(modules, JAX_DRIVER)
    end
end

# A method without source names what the author has to write, and an entry that
# cannot be read says which method is missing.
struct Unrecorded <: AbstractMatrix{Float64}
    values::Matrix{Float64}
end
Base.size(A::Unrecorded) = size(A.values)
Base.getindex(A::Unrecorded, i::Int, j::Int) = A.values[i, j]
Base.:*(A::Unrecorded, b::AbstractVector{Float64}) = A.values * b
@kernel unrecorded_model(V::Matrix{Float64}, b::Vector{Float64}) = begin
    y = Unrecorded(V) * b
end

@testset "a method without recorded source" begin
    error = try
        portable(unrecorded_model, :unrecorded)
        nothing
    catch err
        err
    end
    @test error isa CppEmissionError
    @test occursin("@traceable function Base.:*", sprint(showerror, error))
    # JAX translates straight-line code that is not recorded.
    @test occursin("@", string(jax_source(unrecorded_model; want = :y)))
end

# A struct holding a FourierTools chirp-z plan (`plan_czt`, FourierTools 0.5.2,
# not registered yet), where the environment provides it.
if Base.find_package("FourierTools") === nothing
    @testset "a struct holding a chirp-z plan" begin
        @test_skip "FourierTools with `plan_czt` is not in this environment"
    end
else
    include(joinpath(@__DIR__, "exported_structs_czt.jl"))
end
end
