module ValueAndGradientTests
# `ad_value_and_gradient_kernel(kernel, backend; active, want)`: a scalar
# sub-kernel's value and gradient as a callable a kernel body calls, whose
# derivative each backend's own AD supplies (natively DifferentiationInterface,
# `jax_source` `jax.value_and_grad`, `cpp_source(runtime = :portable)` static
# Enzyme). The gradients are checked against `prepare_ad` and against their
# closed forms. The compiled checks run only when `RK_CPP_ENZYME_PLUGIN` names
# an LLVM 21 Enzyme plugin (`RK_CPP_BOOST_INCLUDE`: Boost's headers for
# `digamma`), the exported-C check only when `RK_CPP_CBE` names llvm-cbe, and
# the JAX checks only when `RK_JAX_PYTHON` names a Python with jax
# (`jax_python.jl`).
using ReactiveKernels, DifferentiationInterface, Enzyme, SpecialFunctions, Test, Libdl
import ReactiveKernelsJS
import Eigen_jll
include("jax_python.jl")
# A portable source with a matrix-vector product includes <Eigen/Core>
# (`src/cpp_matvec.jl`), as the record-matrix sub-kernel's does.
const EIGEN_INCLUDE = joinpath(Eigen_jll.artifact_dir, "include", "eigen3")

# The sub-kernel: a record of constants beside the active vector.
@kernel vg_model(q::Vector{Float64}, control::NamedTuple{(:scale, :weights),Tuple{Float64,Vector{Float64}}},
                 n::Int64) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += control.weights[i] * loggamma(q[i] + 3.0) - control.scale * n * q[i] * q[i]
        end
        s
    end
end
vg_value(q, scale, weights, n) = sum(weights[i] * loggamma(q[i] + 3) - scale * n * q[i]^2 for i in eachindex(q))
vg_gradient(q, scale, weights, n) = [weights[i] * digamma(q[i] + 3) - 2scale * n * q[i] for i in eachindex(q)]
const VG = ad_value_and_gradient_kernel(vg_model, AutoEnzyme(); active = :q, want = :lp)

# Sub-kernels whose recipes that read the data record alone size a range: a
# helper's loop over it, and a plate over it (RKPPL's plate argument of an
# HSGP, `1:prod(modes)`). With `d` prepared data, `jax_source` computes those
# recipes in `prepare_data` and differentiates the rest (snag
# jax-source-data-fec7a3b9).
@traceable function vg_range_squares(x, r)
    s = 0.0
    for i in r
        s += x[i]^2
    end
    s
end
@kernel vg_range_model(x, d) = begin
    modes = d.modes
    r = 1:prod(modes)
    lp = vg_range_squares(x, r)
end
@kernel vg_count_model(x, d) = begin
    modes = d.modes
    m = prod(modes)
    r = 1:m
    lp = vg_range_squares(x, r) * d.y[1]
end
@kernel vg_plate_model(x, d) = begin
    modes = d.modes
    r = 1:prod(modes)
    cells = plate(r) do i
        x[i]^2 * d.y[2]
    end
    lp = sum(cells)
end
const VG_RANGE = ad_value_and_gradient_kernel(vg_range_model, AutoEnzyme(); active = :x, want = :lp)
const VG_COUNT = ad_value_and_gradient_kernel(vg_count_model, AutoEnzyme(); active = :x, want = :lp)
const VG_PLATE = ad_value_and_gradient_kernel(vg_plate_model, AutoEnzyme(); active = :x, want = :lp)
@kernel vg_range(x, d) = begin
    res = VG_RANGE(x, d)
    lp = res[1]
    gx = res[2]
end
@kernel vg_count(x, d) = begin
    res = VG_COUNT(x, d)
    lp = res[1]
    gx = res[2]
end
@kernel vg_plate(x, d) = begin
    res = VG_PLATE(x, d)
    lp = res[1]
    gx = res[2]
end

# One call, its value and gradient as two WANTs.
@kernel vg_outer(q::Vector{Float64}, scale::Float64, weights::Vector{Float64}, n::Int64) = begin
    control = (scale = scale, weights = weights)
    vg = VG(q, control, n)
    value = vg[1]
    gradient = vg[2]
end
# Calls in a loop of the caller, each at the point the previous step moved to.
@kernel vg_steps(q0::Vector{Float64}, scale::Float64, weights::Vector{Float64}, n::Int64,
                 steps::Int64, eps::Float64) = begin
    final = begin
        control = (scale = scale, weights = weights)
        q = copy(q0)
        total = 0.0
        for step in 1:steps
            vg = VG(q, control, n)
            total += vg[1]
            q = q .+ eps .* vg[2]
        end
        total + sum(q)
    end
end
# A sub-kernel whose reverse pass needs every iterate of a recurrence: Enzyme
# keeps them in memory of its own, which `-enzyme-pool-allocations` pools.
@kernel vg_recurrence(q::Vector{Float64}, n::Int64) = begin
    lp = begin
        s = 0.5
        for k in 1:n
            for i in 1:length(q)
                s = sin(s * q[i])
            end
        end
        s
    end
end
const VG_RECURRENCE = ad_value_and_gradient_kernel(vg_recurrence, AutoEnzyme(); active = :q, want = :lp)
@kernel vg_recurrence_outer(q::Vector{Float64}, n::Int64) = begin
    vg = VG_RECURRENCE(q, n)
    total = vg[1] + sum(vg[2])
end
# Its value plus the sum of its gradient, by forward differentiation.
function vg_recurrence_total(q, n)
    s, ds = 0.5, zeros(length(q))
    for _ in 1:n, i in eachindex(q)
        c = cos(s * q[i])
        ds = c .* q[i] .* ds
        ds[i] += c * s
        s = sin(s * q[i])
    end
    s + sum(ds)
end
# A scalar active port.
@kernel vg_scalar(x::Float64, y::Float64) = begin
    f = x * x * y + sin(x)
end
const VG_SCALAR = ad_value_and_gradient_kernel(vg_scalar, AutoEnzyme(); active = :x, want = :f)
# A WANT the active port does not reach: its gradient is zero.
@kernel vg_two(q::Vector{Float64}, s::Float64) = begin
    lp = -s * sum(abs2, q)
    c = 2.0 * s
end
@kernel vg_scalar_outer(x::Float64, y::Float64) = begin
    vg = VG_SCALAR(x, y)
    d = vg[2]
end
# `vg_outer`'s call in a child that a caller applies under a lazy arm, as
# ReactiveKernelMethods' methods apply model kernels: the child calls `VG` by
# its bare name, and the inlined arm calls that object (snag
# ad-kernel-by-bar-10aff382).
@kernel vg_child(q::Vector{Float64}, scale::Float64, weights::Vector{Float64}, n::Int64) = begin
    control = (scale = scale, weights = weights)
    vg = VG(q, control, n)
    gradient = vg[2]
end
@kernel vg_arm(q::Vector{Float64}, scale::Float64, weights::Vector{Float64}, n::Int64,
               flag::Bool) = begin
    armed = flag ? vg_child(q, scale, weights, n) : zeros(length(q))
end
# A sub-kernel that writes arrays it allocates: the broadcast and `zeros` are
# arrays the sub-kernel owns, and a loop writes one from the other. Compiled
# at -O2 with the allocation's call out of line, clang freezes such an array's
# {data, length} pair, which static Enzyme before libEnzyme cb5597b1 cannot
# differentiate through.
# lp = -2 Σ w q², so its gradient is -4 w q and a step multiplies q by 1 - 4 eps w.
@kernel vg_owned(q::Vector{Float64}, w::Vector{Float64}) = begin
    lp = begin
        c = q .* 2.0
        out = zeros(length(c))
        for k in 1:length(c)
            out[k] = w[k] * c[k] * c[k]
        end
        -0.5 * sum(out)
    end
end
const VG_OWNED = ad_value_and_gradient_kernel(vg_owned, AutoEnzyme(); active = :q, want = :lp)
@kernel vg_owned_steps(q0::Vector{Float64}, w::Vector{Float64}, steps::Int64, eps::Float64) = begin
    moved = begin
        q = copy(q0)
        for step in 1:steps
            vg = VG_OWNED(q, w)
            q = q .+ eps .* vg[2]
        end
        q
    end
end
owned_steps_closed_form(q0, w, steps, eps) = q0 .* (1 .- 4eps .* w) .^ steps
# The text of `root` and of every generated function it calls, transitively.
function reached_functions(source, root)
    text, seen = root, Set{String}()
    while true
        names = setdiff(Set(m.captures[1] for m in eachmatch(r"\b(rk_\w+)\(rk_context\b", text)), seen)
        isempty(names) && return text
        union!(seen, names)
        for name in names
            definition = match(Regex("static [^\\n(]+ " * name * "\\(rk_cpp::context& rk_context.*?\\n}\\n", "s"), source)
            definition === nothing || (text *= definition.match)
        end
    end
end
# More inactive operands than cross one by one (`_AD_UNPACKED_OPERANDS`):
# they cross as one packed constant, and the call stays inferred.
const MANY = Tuple(Symbol(:a, i) for i in 1:(ReactiveKernels._AD_UNPACKED_OPERANDS + 4))
@eval @kernel vg_many(q::Vector{Float64}, $((:($a::Float64) for a in MANY)...)) = begin
    lp = -$(Expr(:call, :+, MANY...)) * sum(abs2, q)
end
const VG_MANY = ad_value_and_gradient_kernel(vg_many, AutoEnzyme(); active = :q, want = :lp)
@eval @kernel vg_many_outer(q::Vector{Float64}, $((:($a::Float64) for a in MANY)...)) = begin
    vg = VG_MANY(q, $(MANY...))
    gradient = vg[2]
end

# A record of constant data holding a matrix, beside the active vector, and two
# calls on the same (x, data). The record crosses to the sub-kernel's Enzyme
# entry as one `enzyme_const` pointer; its matrix must stay unchanged.
@traceable function vg_mat_chain(M, x)
    u = copy(x)
    for _ in 1:2
        v = M * u
        u2 = copy(u)
        for i in 1:length(u)
            u2[i] = u[i] + 0.1 * v[i]
        end
        u = u2
    end
    M * u
end
@kernel vg_record_matrix(x, data) = begin
    v = vg_mat_chain(data.M, x)
    s = data.a1 + data.a2 + data.v1[1] + data.v2[1]
    loss = sum(v .* v) + 0.0 * s
end
const VG_RECORD_MATRIX = ad_value_and_gradient_kernel(vg_record_matrix, AutoEnzyme(); active = :x, want = :loss)
@traceable function vg_record_matrix_twice_values(x, data)
    r1 = VG_RECORD_MATRIX(x, data)
    r2 = VG_RECORD_MATRIX(x, data)
    out = zeros(2)
    out[1] = r1[1]
    out[2] = r2[1]
    out
end
@kernel vg_record_matrix_twice(x, data) = begin
    vals = vg_record_matrix_twice_values(x, data)
end
const RECORD_MATRIX = [1.0 2.0 3.0; -0.5 0.25 1.5; 0.7 -1.2 0.4; 2.1 0.3 -0.8]
const RECORD_X = [0.4, -0.7, 0.2]
record_matrix_data(M) = (; a1 = 1.0, a2 = 2.0, a3 = 3.0, a4 = 4.0, a5 = 5.0,
    b1 = 1, b2 = 2, b3 = 3, b4 = 4, b5 = 5,
    v1 = [1.0, 2.0], v2 = [3.0, 4.0], v3 = [5.0, 6.0], v4 = [7.0, 8.0],
    i1 = [1, 2], i2 = [3, 4], i3 = [5, 6], i4 = [7, 8],
    f1 = true, f2 = false, M)
# Fills the entry's input record as `record_matrix_data` does, with `M` the
# caller's buffer, and calls the entry once.
const RECORD_MATRIX_DRIVER = raw"""
extern "C" int vgm_check(double* M, double* vals) {
  double x[3] = {0.4, -0.7, 0.2};
  double v1[2] = {1.0, 2.0}, v2[2] = {3.0, 4.0}, v3[2] = {5.0, 6.0}, v4[2] = {7.0, 8.0};
  int64_t i1[2] = {1, 2}, i2[2] = {3, 4}, i3[2] = {5, 6}, i4[2] = {7, 8};
  vgm_inputs in{};
  in.rk_x = {x, 3};
  in.rk_data.rk_a1 = 1.0; in.rk_data.rk_a2 = 2.0; in.rk_data.rk_a3 = 3.0; in.rk_data.rk_a4 = 4.0; in.rk_data.rk_a5 = 5.0;
  in.rk_data.rk_b1 = 1; in.rk_data.rk_b2 = 2; in.rk_data.rk_b3 = 3; in.rk_data.rk_b4 = 4; in.rk_data.rk_b5 = 5;
  in.rk_data.rk_v1 = {v1, 2}; in.rk_data.rk_v2 = {v2, 2}; in.rk_data.rk_v3 = {v3, 2}; in.rk_data.rk_v4 = {v4, 2};
  in.rk_data.rk_i1 = {i1, 2}; in.rk_data.rk_i2 = {i2, 2}; in.rk_data.rk_i3 = {i3, 2}; in.rk_data.rk_i4 = {i4, 2};
  in.rk_data.rk_f1 = true; in.rk_data.rk_f2 = false;
  in.rk_data.rk_M = {M, 4, 3};
  vgm_outputs out{};
  out.rk_vals = {vals, 2, 0};
  return vgm(&in, &out);
}
"""

function steps_reference(prepared, q0, scale, weights, n, steps, eps)
    q, total = copy(q0), 0.0
    for _ in 1:steps
        v, g = ad_value_and_gradient(prepared, q, (; scale, weights), n)
        total += v
        q = q .+ eps .* g
    end
    total + sum(q)
end

const q, scale, weights, n = [0.5, 1.5, -0.25], 0.75, [2.0, 1.0, 0.5], 3

# Values and gradients of a compiled library against native, an error's status,
# and the loop.
function check_library(library)
    handle = Libdl.dlopen(library)
    try
        control = (; scale, weights)
        reference = VG(q, control, n)
        value = Ref(NaN)
        @test ccall(Libdl.dlsym(handle, :vgv), Cint,
            (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Int64, Ref{Float64}),
            q, 3, scale, weights, 3, n, value) == 0
        @test value[] ≈ reference[1] rtol = 1e-14
        gradient, count = fill(NaN, 3), Ref(Int64(-1))
        @test ccall(Libdl.dlsym(handle, :vgg), Cint,
            (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Int64, Ptr{Float64}, Int64, Ref{Int64}),
            q, 3, scale, weights, 3, n, gradient, 3, count) == 0
        @test count[] == 3
        @test gradient ≈ reference[2] rtol = 1e-13
        # The sub-kernel's error is the caller's status: log-gamma of -0.5 has
        # a negative gamma.
        @test ccall(Libdl.dlsym(handle, :vgv), Cint,
            (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Int64, Ref{Float64}),
            [-3.5, 1.0, 1.0], 3, scale, weights, 3, n, value) == 4
        total = Ref(NaN)
        @test ccall(Libdl.dlsym(handle, :vgr), Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}), q, 3, 4, total) == 0
        @test total[] ≈ vg_recurrence_total(q, 4) rtol = 1e-13
        final = Ref(NaN)
        @test ccall(Libdl.dlsym(handle, :vgs), Cint,
            (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Int64, Int64, Float64, Ref{Float64}),
            q, 3, scale, weights, 3, n, 4, 0.01, final) == 0
        prepared = prepare_ad(vg_model, AutoEnzyme(), q, control, n; active = :q, want = :lp)
        @test final[] ≈ steps_reference(prepared, q, scale, weights, n, 4, 0.01) rtol = 1e-12
        d = Ref(NaN)
        @test ccall(Libdl.dlsym(handle, :vgd), Cint, (Float64, Float64, Ref{Float64}), 0.3, 2.0, d) == 0
        @test d[] ≈ 2 * 0.3 * 2.0 + cos(0.3) rtol = 1e-14
        # The lazy arm's inlined call, taken and not taken.
        for flag in (true, false)
            armed, count = fill(NaN, 3), Ref(Int64(-1))
            @test ccall(Libdl.dlsym(handle, :vga), Cint,
                (Ptr{Float64}, Int64, Float64, Ptr{Float64}, Int64, Int64, Bool, Ptr{Float64}, Int64, Ref{Int64}),
                q, 3, scale, weights, 3, n, flag, armed, 3, count) == 0
            @test count[] == 3
            @test armed ≈ (flag ? reference[2] : zeros(3)) rtol = 1e-12
        end
    finally
        Libdl.dlclose(handle)
    end
end

function owned_steps_reference(prepared, q0, w, steps, eps)
    q = copy(q0)
    for _ in 1:steps
        q = q .+ eps .* ad_gradient(prepared, q, w)
    end
    q
end

# The owned-array sub-kernel's steps, compiled, against native.
function check_owned_library(library, expected)
    handle = Libdl.dlopen(library)
    try
        moved, count = fill(NaN, 3), Ref(Int64(-1))
        @test ccall(Libdl.dlsym(handle, :vgo), Cint,
            (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Int64, Float64, Ptr{Float64}, Int64, Ref{Int64}),
            q, 3, weights, 3, 4, 0.01, moved, 3, count) == 0
        @test count[] == 3
        @test moved ≈ expected rtol = 1e-12
    finally
        Libdl.dlclose(handle)
    end
end

@testset "ad_value_and_gradient_kernel" begin
    control = (; scale, weights)
    prepared = prepare_ad(vg_model, AutoEnzyme(), q, control, n; active = :q, want = :lp)
    reference = ad_value_and_gradient(prepared, q, control, n)
    owned_prepared = prepare_ad(vg_owned, AutoEnzyme(), q, weights; active = :q, want = :lp)
    owned_native = prepare(vg_owned_steps; want = :moved)(q, weights, 4, 0.01)
    record_value = sum(abs2, vg_mat_chain(RECORD_MATRIX, RECORD_X))
    @testset "native" begin
        @test VG(q, control, n) == reference
        @test @inferred(VG(q, control, n)) == reference
        @test reference[1] ≈ vg_value(q, scale, weights, n) rtol = 1e-14
        @test reference[2] ≈ vg_gradient(q, scale, weights, n) rtol = 1e-13
        # A call prepares nothing, so tasks on several threads share one.
        @test all(==(reference), fetch.([Threads.@spawn(VG(q, control, n)) for _ in 1:8]))
        # In a body the call's type is inferred and its call into the backend
        # is dispatched statically, with a concrete result: no warning at
        # `:rk`. `:all` also audits the backend's own code, which Enzyme.jl's
        # dogfood line dispatches at run time on a derivative's first call.
        outer = @test_logs min_level = Base.CoreLogging.Warn prepare(vg_outer; want = (:value, :gradient),
                                                                     type_stability_level = :rk)
        @test (@test_logs min_level = Base.CoreLogging.Warn outer(q, scale, weights, n)) == reference
        steps = prepare(vg_steps; want = :final)
        @test steps(q, scale, weights, n, 4, 0.01) == steps_reference(prepared, q, scale, weights, n, 4, 0.01)
        @test prepare(vg_scalar_outer; want = :d)(0.3, 2.0) ≈ 2 * 0.3 * 2.0 + cos(0.3)
        armed = prepare(vg_arm; want = :armed)
        @test armed(q, scale, weights, n, true) == reference[2]
        @test armed(q, scale, weights, n, false) == zeros(3)
        @test_throws ArgumentError ad_value_and_gradient_kernel(vg_model, AutoEnzyme();
                                                                active = :n2, want = :lp)
        @test_throws ArgumentError VG(q, control)
        constant = ad_value_and_gradient_kernel(vg_two, AutoEnzyme(); active = :q, want = :c)
        @test constant(q, 0.5) == (1.0, zeros(3))
        # A sub-kernel writing arrays it allocates, also in a caller's loop.
        @test VG_OWNED(q, weights) == ad_value_and_gradient(owned_prepared, q, weights)
        @test VG_OWNED(q, weights)[2] ≈ -4 .* weights .* q rtol = 1e-14
        @test owned_native == owned_steps_reference(owned_prepared, q, weights, 4, 0.01)
        @test owned_native ≈ owned_steps_closed_form(q, weights, 4, 0.01) rtol = 1e-14
        # Packed inactive operands: inferred, also in a body.
        many = Tuple(i / 10 for i in eachindex(MANY))
        many_prepared = prepare_ad(vg_many, AutoEnzyme(), q, many...; active = :q, want = :lp)
        @test @inferred(VG_MANY(q, many...)) == ad_value_and_gradient(many_prepared, q, many...)
        @test VG_MANY(q, many...)[2] ≈ -2 * sum(many) .* q rtol = 1e-14
        many_outer = @test_logs min_level = Base.CoreLogging.Warn prepare(vg_many_outer; want = :gradient,
                                                                          type_stability_level = :rk)
        @test (@test_logs min_level = Base.CoreLogging.Warn many_outer(q, many...)) ==
              VG_MANY(q, many...)[2]
        # A constant record holding a matrix: both calls give the value, and the
        # matrix is unchanged.
        record_data = record_matrix_data(copy(RECORD_MATRIX))
        record_values = prepare(vg_record_matrix_twice; want = :vals)(RECORD_X, record_data)
        @test record_values[1] ≈ record_value rtol = 1e-14
        @test record_values[2] == record_values[1]
        @test record_data.M == RECORD_MATRIX
    end

    sources = (value = cpp_source(vg_outer; want = :value, name = :vgv, runtime = :portable),
               gradient = cpp_source(vg_outer; want = :gradient, name = :vgg, runtime = :portable),
               steps = cpp_source(vg_steps; want = :final, name = :vgs, runtime = :portable),
               scalar = cpp_source(vg_scalar_outer; want = :d, name = :vgd, runtime = :portable),
               armed = cpp_source(vg_arm; want = :armed, name = :vga, runtime = :portable),
               recurrence = cpp_source(vg_recurrence_outer; want = :total, name = :vgr, runtime = :portable))
    owned_source = cpp_source(vg_owned_steps; want = :moved, name = :vgo, runtime = :portable)
    record_matrix_source = cpp_source(vg_record_matrix_twice; have = (:x, :data), want = :vals, name = :vgm,
        types = (; x = Vector{Float64}, data = typeof(record_matrix_data(RECORD_MATRIX))), runtime = :portable)
    @testset "C++ emission" begin
        # The sub-kernel is its own internal function with a static Enzyme
        # entry: the active vector duplicated, the record and count constant.
        for source in sources
            @test occursin("__enzyme_autodiff_rk_gradient(", source)
        end
        # Both callers share the same private primal/gradient definition.
        value_helper = match(r"static int (rk_shared_[a-f0-9]+)\(", sources.value)
        gradient_helper = match(r"static int (rk_shared_[a-f0-9]+)\(", sources.gradient)
        @test value_helper !== nothing && gradient_helper !== nothing
        @test value_helper.captures == gradient_helper.captures
        @test occursin(r"enzyme_dup, rk_q\w*_data, rk_q\w*_gradient, enzyme_const, rk_q\w*_size, enzyme_const, rk_control\w*_pointer, enzyme_const, rk_n\w*_pointer",
                       sources.value)
        # Enzyme's derivative of the sub-kernel's `lgamma` calls `digamma`.
        @test occursin("static double digamma(double x)", sources.value)
        @test sources.steps == cpp_source(vg_steps; want = :final, name = :vgs, runtime = :portable)
        # The owned sub-kernel allocates its arrays itself: in its own body or
        # in the function of a body it calls (`_cpp_function_call`).
        owned_function = match(r"static int rk_shared_[a-f0-9]+\(.*?\n}\n"s, owned_source)
        @test owned_function !== nothing
        @test occursin(r"rk_cpp::(?:filled|uninitialized)<double>\(", reached_functions(owned_source, owned_function.match))
        @test_throws CppEmissionError cpp_source(vg_outer; want = :value, runtime = :exceptions)
        # Enzyme would differentiate a nested Enzyme call.
        @test_throws CppEmissionError cpp_source(vg_outer; want = :value, runtime = :portable, gradient = :q)
    end
    @testset "JavaScript refuses" begin
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(vg_outer; want = :value)
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        mktempdir() do dir
            file = joinpath(dir, "vg.cpp")
            write(file, join(sources))
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $flags -S -emit-llvm $file -o $(joinpath(dir, "p.ll"))`)
            ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
                stderr = joinpath(dir, "enzyme.log")))
            ok || error("static Enzyme failed:\n" * read(joinpath(dir, "enzyme.log"), String))
            ir = read(joinpath(dir, "e.ll"), String)
            @test !occursin(r"call [^\n]*@__enzyme_autodiff", ir)
            @test !occursin(r"declare [^\n]*@digamma\(", ir)
            run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
            library = joinpath(dir, "vg." * Libdl.dlext)
            run(`$clang -shared -fPIC $(joinpath(dir, "o.bc")) -o $library`)
            check_library(library)
            cbe = get(ENV, "RK_CPP_CBE", "")
            if isempty(cbe)
                @test_skip "the exported-C check needs RK_CPP_CBE (llvm-cbe)"
            else
                # The maintained exporter's plain C needs no Enzyme to compile.
                export_py = joinpath(@__DIR__, "..", "benchmark", "cpp_export", "export.py")
                out = joinpath(dir, "export")
                run(`python3 $export_py $file $out --clang $clang --opt $opt --enzyme $plugin --cbe $cbe $(isempty(boost) ? String[] : ["--isystem", boost])`)
                cc = something(Sys.which("clang-21"), Sys.which("cc"))
                exported = joinpath(dir, "exported." * Libdl.dlext)
                run(`$cc -O2 -fPIC -shared $(joinpath(out, "kernel.c")) -lm -o $exported`)
                check_library(exported)
                # --enzyme-option reaches the plugin: libEnzyme e1fb0f5d's pool
                # of Enzyme's own memory, whose C calls glibc (cpp-gradient.md).
                # `vgr`'s reverse pass keeps its recurrence's iterates there.
                # The other sub-kernels give Enzyme nothing to allocate since
                # their stored value is `__restrict` (0.1.595).
                help = read(ignorestatus(`$opt -load-pass-plugin=$plugin --help-hidden`), String)
                if !Sys.islinux() || !occursin("-enzyme-pool-allocations", help)
                    @test_skip "the pooled export needs Linux and libEnzyme e1fb0f5d or later"
                else
                    pooled = joinpath(dir, "export-pool")
                    run(`python3 $export_py $file $pooled --clang $clang --opt $opt --enzyme $plugin --cbe $cbe --enzyme-option=-enzyme-pool-allocations $(isempty(boost) ? String[] : ["--isystem", boost])`)
                    @test occursin("\"enzyme_options\": [\n    \"-enzyme-pool-allocations\"\n  ]",
                        read(joinpath(pooled, "manifest.json"), String))
                    @test occursin("__enzyme_pool1_alloc(", read(joinpath(pooled, "kernel.c"), String))
                    exported_pool = joinpath(dir, "exported_pool." * Libdl.dlext)
                    run(`$cc -O2 -fPIC -shared $(joinpath(pooled, "kernel.c")) -lm -o $exported_pool`)
                    check_library(exported_pool)
                end
            end
        end
        # `vg_owned_steps`, in a translation unit of its own. At -O2 clang
        # freezes the {data, length} pair `rk_cpp::filled` returns when the
        # call stays out of line and the loop writing the array vectorizes.
        # In a large sub-kernel, one with dozens of allocations, the call stays
        # out of line at clang's default inline threshold (225), which inlines
        # it into this small one; -mllvm -inline-threshold=25 keeps it out of
        # line here too. With clang 21.1.8 this unit has the freeze at
        # thresholds up to 90 since 0.1.565 made `filled` one allocation (up
        # to 150 before), so the freeze check below fails if a runtime change
        # moves that edge below 25. libEnzyme before cb5597b1 aborts on that
        # freeze (`cannot find deal with ptr that isnt arg`); the backend-only
        # reproducer is benchmark/repro_enzyme_frozen_owned_pair.ll.
        mktempdir() do dir
            file = joinpath(dir, "vgo.cpp")
            write(file, owned_source)
            run(`$clang -std=c++17 -O2 -mllvm -inline-threshold=25 -fPIC -fno-exceptions -S -emit-llvm $file -o $(joinpath(dir, "p.ll"))`)
            @test occursin("freeze { ptr, i64 }", read(joinpath(dir, "p.ll"), String))
            ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
                stderr = joinpath(dir, "enzyme.log")))
            log = read(joinpath(dir, "enzyme.log"), String)
            if !ok && occursin("cannot find deal with ptr that isnt arg", log)
                @test_broken ok
            else
                ok || error("static Enzyme failed:\n" * log)
                run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
                library = joinpath(dir, "vgo." * Libdl.dlext)
                run(`$clang -shared -fPIC $(joinpath(dir, "o.bc")) -o $library`)
                check_owned_library(library, owned_native)
            end
        end
        # The record-matrix sub-kernel, called twice from one entry (snag
        # `ad-vg-record-mat-eb39ffd0`). Its entry passes the record as one
        # `enzyme_const` pointer. libEnzyme before 8a4cb8fc holds clang's copy
        # of the record's matrix view active and fills the copy's shadow from
        # the record itself, so the reverse pass adds the derivative with
        # respect to the matrix into the caller's matrix, and the second call
        # reads the changed one (Enzyme snag `static-reverse-s-ca12c41c`;
        # backend-only reproducer
        # benchmark/repro_enzyme_const_record_matrix_view.md).
        mktempdir() do dir
            file = joinpath(dir, "vgm.cpp")
            write(file, record_matrix_source * RECORD_MATRIX_DRIVER)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -isystem $EIGEN_INCLUDE -S -emit-llvm $file -o $(joinpath(dir, "p.ll"))`)
            ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "p.ll")) -o $(joinpath(dir, "e.ll"))`;
                stderr = joinpath(dir, "enzyme.log")))
            ok || error("static Enzyme failed:\n" * read(joinpath(dir, "enzyme.log"), String))
            run(`$opt -passes=default\<O2\> $(joinpath(dir, "e.ll")) -o $(joinpath(dir, "o.bc"))`)
            library = joinpath(dir, "vgm." * Libdl.dlext)
            run(`$clang -shared -fPIC $(joinpath(dir, "o.bc")) -o $library`)
            handle = Libdl.dlopen(library)
            try
                M, vals = copy(RECORD_MATRIX), fill(NaN, 2)
                @test ccall(Libdl.dlsym(handle, :vgm_check), Cint, (Ptr{Float64}, Ptr{Float64}), M, vals) == 0
                @test vals[1] ≈ record_value rtol = 1e-14
                @test M == RECORD_MATRIX
                @test vals[2] == vals[1]
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    if rk_jax_available()
        @testset "JAX" begin
            for (want, expected) in ((:value, reference[1]), (:gradient, reference[2]))
                src = jax_source(vg_outer; want)
                @test occursin("jax.value_and_grad(", string(src))
                @test rk_jax_evaluate(src, :kernel, (q, scale, weights, n)).value ≈ expected rtol = 1e-12
            end
            src = jax_source(vg_steps; want = :final)
            @test rk_jax_evaluate(src, :kernel, (q, scale, weights, n, 4, 0.01)).value ≈
                steps_reference(prepared, q, scale, weights, n, 4, 0.01) rtol = 1e-12
            @test rk_jax_evaluate(jax_source(vg_scalar_outer; want = :d), :kernel, (0.3, 2.0)).value ≈
                2 * 0.3 * 2.0 + cos(0.3) rtol = 1e-14
            src = jax_source(vg_arm; want = :armed)
            @test occursin("jax.value_and_grad(", string(src))
            @test rk_jax_evaluate(src, :kernel, (q, scale, weights, n, true)).value ≈ reference[2] rtol = 1e-12
            @test all(iszero, rk_jax_evaluate(src, :kernel, (q, scale, weights, n, false)).value)
        end
    else
        @test_skip "JAX parity needs RK_JAX_PYTHON"
    end
end

@testset "ad_value_and_gradient_kernel: jax_source computes the sub-kernel's data-only recipes in prepare_data" begin
    T = (; x = Vector{Float64}, d = typeof((modes = [2, 3], y = [1.0, 2.0])))
    have, want = (:x, :d), (:lp, :gx)
    kernels = (vg_range, vg_count, vg_plate)
    sources = [jax_source(k; have, want, types = T, data = (:d,)) for k in kernels]
    for src in sources
        text = string(src)
        @test occursin("jax.value_and_grad(", text)
        # `prepare_data` computes the range, from a function of the
        # sub-kernel's data-only recipes; the functions take it prepared.
        @test occursin("np.arange(1, ", text)
        @test !occursin("jnp.arange(", text)
    end
    # Without `data` the range stays in the sub-kernel, where it has no
    # translation.
    @test_throws JAXEmissionError jax_source(vg_range; have, want, types = T)
    if rk_jax_available()
        for (k, src) in zip(kernels, sources)
            f = prepare(k; have, want)
            # Lengths 6, 20 and 0 (an empty range) of one module.
            for modes in ([2, 3], [4, 5], [0, 3])
                n = prod(modes)
                x = collect(range(0.1, 2.0; length = n + 2))
                d = (; modes, y = [1.5, 2.5])
                lp, gx = rk_jax_evaluate(src, :kernel, (x, d); prepare = true).value
                expected = f(x, d)
                @test lp ≈ expected[1] rtol = 1e-12
                @test gx ≈ expected[2] rtol = 1e-12
                @test count(!iszero, gx) == n
            end
        end
        # The traced program does not grow with the range's length.
        mktempdir() do dir
            write(joinpath(dir, "vg_range_module.py"), first(sources))
            write(joinpath(dir, "check.py"), raw"""
import jax
import numpy as np
import vg_range_module as m
def primitives(jaxpr):
    jaxpr = getattr(jaxpr, 'jaxpr', jaxpr)
    names = []
    for eqn in jaxpr.eqns:
        names.append(eqn.primitive.name)
        for child in eqn.params.values():
            for part in child if isinstance(child, (tuple, list)) else (child,):
                if hasattr(part, 'jaxpr') or hasattr(part, 'eqns'):
                    names += primitives(part)
    return names
counts = []
for modes in ([2, 3], [8, 9]):
    n = int(np.prod(modes))
    prepared = m.prepare_data(d={"modes": np.array(modes), "y": np.array([1.5, 2.5])})
    x = np.linspace(0.1, 2.0, n + 2)
    counts.append(len(primitives(jax.make_jaxpr(lambda u: m.kernel(u, **prepared))(x))))
assert counts[0] == counts[1], counts
print("TRACE_SIZE_OK")
""")
            output = read(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir), String)
            @test occursin("TRACE_SIZE_OK", output)
        end
    else
        @test_skip "JAX parity needs RK_JAX_PYTHON"
    end
end

end
