module RecordInputTests
# `ReactiveKernels.record_input(spec, name => fields)`: a kernel whose listed
# inputs are the fields of one named-tuple input. A program's data can then
# cross as one record however many names it has, as ReactiveKernelsPPL's
# `entry_kernel` passes a model's data (snag `rkppl-public-cpp-a03c1520`, user
# pick on decision `1yzknqt`). Each port reads its field as a kernel body's
# `record.field`, so native evaluation, differentiation through
# `ad_value_and_gradient_kernel`, `cpp_source` and `jax_source` see the reads
# a hand-written kernel would make. The compiled C++ check needs a C++17
# compiler, the JAX check `RK_JAX_PYTHON` (`jax_python.jl`).
using ReactiveKernels, ReactiveKernelsCpp, DifferentiationInterface, Enzyme, Test, Libdl
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@kernel ri_model(q::Vector{Float64}, scale::Float64, weights::Vector{Float64}, n::Int64) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += weights[i] * q[i] - scale * n * q[i] * q[i]
        end
        s
    end
    shifted = q .+ scale
end
ri_value(q, scale, weights, n) = sum(weights[i] * q[i] - scale * n * q[i]^2 for i in eachindex(q))
ri_gradient(q, scale, weights, n) = [weights[i] - 2scale * n * q[i] for i in eachindex(q)]

# The record's fields: `w` feeds the port `weights`, the others their namesakes.
const RI = ReactiveKernels.record_input(ri_model, :control => (:scale, :w => :weights, :n))
const RI_VG = ad_value_and_gradient_kernel(RI, AutoEnzyme(); active = :q, want = :lp)

# A kernel calling the record kernel's value and gradient, as an online entry
# calls a model's.
@kernel ri_outer(q::Vector{Float64}, control) = begin
    vg = RI_VG(q, control)
    value = vg[1]
    gradient = vg[2]
end

@testset "record_input: native values" begin
    q, scale, weights, n = [0.3, -0.2, 0.5], 0.7, [1.0, 2.0, -0.5], 3
    control = (; scale, w = weights, n)
    @test RI.have_names == [:q, :control]
    @test RI.want_names == [:lp, :shifted]
    @test prepare(RI)(q, control) == prepare(ri_model)(q, scale, weights, n)
    @test prepare(RI; have = (:q, :control), want = :lp)(q, control) ≈
          ri_value(q, scale, weights, n) rtol = 1e-14
    # A record may carry fields the kernel does not read, in any order.
    wider = (; n, extra = "unused", w = weights, scale)
    @test prepare(RI)(q, wider) == prepare(RI)(q, control)
    # The record's place among the inputs is its first read port's.
    k = ReactiveKernels.record_input(ri_model, :control => (:n, :weights))
    @test k.have_names == [:q, :scale, :control]
    @test prepare(k)(q, scale, (; weights, n)) == prepare(ri_model)(q, scale, weights, n)
    # The reads are graph values, so other cuts see them as the model's.
    @test prepare(RI; have = (:q, :scale, :weights, :n), want = :lp)(q, scale, weights, n) ==
          prepare(ri_model; have = (:q, :scale, :weights, :n), want = :lp)(q, scale, weights, n)
end

# Inputs that the kernel can also compute, as the values `cpp_data_split` prepares.
@kernel ri_prepared(q::Float64, x::Vector{Float64}) = begin
    total = sum(x)
    low, high = extrema(x)
    lp = q * total + low + 10 * high
end

@testset "record_input: a listed port has no source but its field" begin
    x, q = [1.0, 2.0], 2.0
    cut = extract(ri_prepared; have = (:q, :x, :total, :low), want = :lp)
    k = ReactiveKernels.record_input(cut, :data => (:x, :total, :low))
    # Fields that differ from what the kernel would compute: they are what it reads.
    @test prepare(k)(q, (; x, total = 7.0, low = 0.5)) == prepare(cut)(q, x, 7.0, 0.5) == 34.5
    @test !any(r -> r.op === sum, kernel_graph(k).recipes)
    # What else a recipe with a listed output computes is still there.
    @test prepare(k; want = :high)(q, (; x, total = 7.0, low = 0.5)) == 2.0
    # The kernel it came from still computes them.
    @test prepare(cut; have = (:q, :x), want = :lp)(q, x) == 2.0 * 3 + 1 + 20
end

@testset "record_input: the input kernel is unchanged" begin
    ports = copy(ri_model.port_order)
    have = copy(ri_model.have_names)
    recipes = length(kernel_graph(ri_model).recipes)
    ReactiveKernels.record_input(ri_model, :control => (:scale,))
    @test ri_model.port_order == ports
    @test ri_model.have_names == have
    @test length(kernel_graph(ri_model).recipes) == recipes
    @test !haskey(ri_model, :control)
end

@testset "record_input: value and gradient with respect to the other inputs" begin
    q, scale, weights, n = [0.3, -0.2, 0.5], 0.7, [1.0, 2.0, -0.5], 3
    control = (; scale, w = weights, n)
    value, gradient = prepare(ri_outer; have = (:q, :control), want = (:value, :gradient))(q, control)
    @test value ≈ ri_value(q, scale, weights, n) rtol = 1e-14
    @test gradient ≈ ri_gradient(q, scale, weights, n) rtol = 1e-14
end

# The input record `cpp_header` declares for `ri_lp`, field for field.
struct RIVector
    data::Ptr{Cdouble}
    length::Int64
end
struct RIControl
    scale::Cdouble
    w::RIVector
    n::Int64
end
struct RIInputs
    q::RIVector
    control::RIControl
end

@testset "record_input: cpp_source reads the record's fields" begin
    q, scale, weights, n = [0.3, -0.2, 0.5], 0.7, [1.0, 2.0, -0.5], 3
    control = (; scale, w = weights, n)
    types = (; q = Vector{Float64}, control = typeof(control))
    source = cpp_source(RI; have = (:q, :control), want = :lp, types, name = :ri_lp,
                        runtime = :portable)
    header = cpp_header(source)
    # The record crosses as one C struct with the model's field names.
    @test occursin("rk_scale", header) && occursin("rk_w", header) && occursin("rk_n", header)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "ri.cpp"), joinpath(dir, "ri." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                value = Ref(NaN)
                status = GC.@preserve q weights ccall(Libdl.dlsym(handle, :ri_lp), Cint,
                    (Ref{RIInputs}, Ref{Cdouble}),
                    RIInputs(RIVector(pointer(q), length(q)),
                             RIControl(scale, RIVector(pointer(weights), length(weights)), n)),
                    value)
                @test status == 0
                @test value[] ≈ ri_value(q, scale, weights, n) rtol = 1e-14
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The record with the array field `w`, which the module reads by a traced
# index: it converts a record's array fields on entry (todo `06u353d`).
@testset "record_input: jax_source reads the record's fields" begin
    q, scale, weights, n = [0.3, -0.2, 0.5], 0.7, [1.0, 2.0, -0.5], 3
    control = (; scale, w = weights, n)
    types = (; q = Vector{Float64}, control = typeof(control))
    source = jax_source(RI; have = (:q, :control), want = :lp, types, name = :ri_lp)
    @test occursin("def ri_lp", string(source))
    if rk_jax_available()
        # A named-tuple input crosses to the module as a tuple in field order,
        # its array fields as NumPy arrays; called as it is and jitted.
        for jit in (false, true)
            r = rk_jax_evaluate(source, :ri_lp, (q, Tuple(control)); grad = true, jit)
            @test r.value ≈ ri_value(q, scale, weights, n) rtol = 1e-12
            @test r.grad ≈ ri_gradient(q, scale, weights, n) rtol = 1e-12
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@testset "record_input: refusals" begin
    # refused: the record replaces inputs; a port that is no input has no
    # caller-supplied value to read (decision `1yzknqt`).
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model, :control => (:lp,))
    # refused: an unknown port is a caller error, as in `rename`.
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model, :control => (:zeta,))
    # refused: one port cannot read two fields; the kernel would have two
    # producers of one input.
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model,
        :control => (:a => :scale, :b => :scale))
    # refused: one field cannot feed two ports under one record schema, since a
    # record cannot carry two values under one field name.
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model,
        :control => (:a => :scale, :a => :n))
    # refused: the record's input name would collide with an existing port.
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model, :lp => (:scale,))
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model, :control => ())
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model, :control => (1,))
    @test_throws ArgumentError ReactiveKernels.record_input(ri_model, "control" => (:scale,))
end
end
