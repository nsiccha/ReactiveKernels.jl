module TestBackendPlanRules

# The rules every lowering of a plan shares, followed from one small graph to
# each target: a typed local converts where it is assigned (`_assigned_type`),
# a plate gathers through an index, and a reduction folds its cells. Each
# result is compared with the plain Julia function beside its kernel (for a
# stable rewrite, the form it documents), so a target (native included) that
# drops or moves a rule fails here.

using ReactiveKernels, Test, Libdl
import ReactiveKernels as RK
include("jax_python.jl")

@kernel scalar_local(n::Int64) = begin
    y::Float64 = n
    z = y * y
    return z
end
scalar_local_julia(n) = (y::Float64 = n; y * y)

@kernel integer_local(x::Float64) = begin
    y::Int64 = x
    z = y / 2
    return z
end
integer_local_julia(x) = (y::Int64 = x; y / 2)

@kernel vector_local(n::Vector{Int64}) = begin
    v::Vector{Float64} = n
    z = sum(v .* v)
    return z
end
vector_local_julia(n) = (v::Vector{Float64} = n; sum(v .* v))

@traceable neighbours(n::Int64) = (n, n + 1)
@kernel joint_locals(n::Int64) = begin
    a::Float64, b::Float64 = neighbours(n)
    z = a * b
    return z
end
joint_locals_julia(n) = (local a::Float64, b::Float64; (a, b) = neighbours(n); a * b)

# The conversion inside a plate's cell, where the cells' type follows it.
@kernel cell_local(n::Vector{Int64}) = begin
    cells = plate(n) do k
        a::Float64 = k
        a * a
    end
    z = sum(cells)
    return z
end
cell_local_julia(n) = sum(map(k -> (a::Float64 = k; a * a), n))

# A gather and a scale every cell shares, computed from a typed local.
@kernel gathered_plate(x::Vector{Float64}, g::Vector{Int64}, b::Vector{Float64}, n::Int64) = begin
    s::Float64 = n
    cells = plate(x, g) do xi, gi
        (xi - b[gi]) / (s * s)
    end
    z = sum(cells)
    return z
end
gathered_plate_julia(x, g, b, n) = (s::Float64 = n; sum((x .- b[g]) ./ (s * s)))

# The sum of a plate's array reads the cells its typed local converted, so it
# is an integer here, and a cell that is none is an error.
@kernel converted_cells(x::Vector{Float64}) = begin
    cells::Vector{Int64} = plate(x) do xi
        xi * 2.0
    end
    z = sum(cells)
    return z
end
function converted_cells_julia(x)
    cells::Vector{Int64} = x .* 2.0
    sum(cells)
end

# A stable rewrite reads the definition of a value another statement computed:
# `log(v)` of `v = exp(a)` is `a`, where the overflowed `exp` would give `Inf`.
@kernel composed_statements(a::Float64, b::Float64) = begin
    v = exp(a + b)
    z = log(v)
    return z
end
composed_statements_stable(a, b) = a + b

# It reads no definition through a local that rounds the value: `log(v)` is
# computed from what `v` holds, as in Julia. A local that keeps the value keeps
# the stable form.
@kernel rounded_statements(a::Float64, b::Float64) = begin
    v::Float32 = exp(a + b)
    z = Float64(log(v))
    return z
end
rounded_statements_julia(a, b) = (v::Float32 = exp(a + b); Float64(log(v)))
@kernel integer_statements(a::Float64) = begin
    v::Int64 = exp(a)
    z = log(v)
    return z
end
integer_statements_julia(a) = (v::Int64 = exp(a); log(v))
@kernel kept_statements(a::Float64, b::Float64) = begin
    v::Float64 = exp(a + b)
    z = log(v)
    return z
end
@kernel kept_single(a::Float32) = begin
    v::Float32 = exp(a)
    z = log(v)
    return z
end
kept_single_stable(a) = a

# The steps of a `history =` scan read the outputs they wrote; the typed local
# converts the finished vector.
@kernel converted_history(x::Vector{Float64}) = begin
    ys::Vector{Float32} = scan(x; init = 0.0, history = 0.0) do carry, xi, earlier
        next = xi + sum(earlier)
        (next, next)
    end
    z = Float64(ys[4])
    return z
end
function converted_history_julia(x)
    ys = zeros(length(x))
    for i in eachindex(x)
        ys[i] = x[i] + sum(ys)
    end
    Float64(Float32(ys[4]))
end

const LARGE = 2^40 # `LARGE * LARGE` overflows an `Int64`
const CASES = [
    (:scalar_local, scalar_local, scalar_local_julia, (; n = LARGE)),
    (:integer_local, integer_local, integer_local_julia, (; x = 6.0)),
    (:vector_local, vector_local, vector_local_julia, (; n = [LARGE, 3])),
    (:joint_locals, joint_locals, joint_locals_julia, (; n = LARGE)),
    (:cell_local, cell_local, cell_local_julia, (; n = [LARGE, 3])),
    (:gathered_plate, gathered_plate, gathered_plate_julia,
     (; x = [1.0, 2.0, 4.0], g = [2, 1, 2], b = [0.5, -1.0], n = 2^33)),
    (:converted_cells, converted_cells, converted_cells_julia, (; x = [1.0, 2.5])),
    (:composed_statements, composed_statements, composed_statements_stable,
     (; a = 1000.0, b = 0.5)),
    (:kept_statements, kept_statements, composed_statements_stable, (; a = 1000.0, b = 0.5)),
]
# `js_source` takes no `Float32`.
const SINGLE_CASES = [
    (:rounded_statements, rounded_statements, rounded_statements_julia, (; a = 0.07, b = 0.03)),
    (:overflowed_statements, rounded_statements, rounded_statements_julia, (; a = 99.0, b = 1.0)),
    (:kept_single, kept_single, kept_single_stable, (; a = 100f0)),
    (:converted_history, converted_history, converted_history_julia, (; x = [0.1, 0.2, 0.3, 0.7, 1.1])),
]
types(args) = map(typeof, args)

# One argument of a portable entry as `ccall` passes it.
c_types(::Type{T}) where {T} = (T,)
c_types(::Type{Vector{T}}) where {T} = (Ptr{T}, Int64)
c_values(x) = (x,)
c_values(x::Vector) = (x, length(x))
# The status of a portable entry and its result, of type `R`.
function portable_call(handle, name, args, ::Type{R}) where {R}
    out = Ref(zero(R))
    signature = Any[T for a in args for T in c_types(typeof(a))]
    operands = Any[v for a in args for v in c_values(a)]
    status = @eval ccall($(Libdl.dlsym(handle, name)), Cint, ($(signature...), Ref{$R}),
                         $(operands...), $out)
    status, out[]
end

# FlatPPL has no conversion to emit, so a local that would change its value is
# refused, and one that keeps it leaves no trace: here an integer that becomes
# the same real number.
@kernel same_type_local(x::Vector{Float64}, g::Vector{Int64}, b::Vector{Float64}) = begin
    y::Vector{Float64} = x
    z = plate(y, g) do xi, gi
        e::Float64 = xi - b[gi]
        e * e
    end
    return z
end
@kernel no_local(x::Vector{Float64}, g::Vector{Int64}, b::Vector{Float64}) = begin
    z = plate(x, g) do xi, gi
        e = xi - b[gi]
        e * e
    end
    return z
end
@kernel widened_half(n::Int64) = begin
    y::Float64 = n
    z = y / 2
    return z
end
@kernel half(n::Int64) = begin
    z = n / 2
    return z
end

# One set over every target, so that a target that fails hides no other.
@testset "a plan's shared rules across targets" begin
    @testset "natively" begin
        for (name, kernel, julia, args) in [CASES; SINGLE_CASES]
            value = prepare(kernel; have = keys(args), want = :z)(values(args)...)
            @testset "$name" begin
                @test value === julia(values(args)...)
            end
        end
        @test_throws InexactError prepare(integer_local; want = :z)(2.5)
        @test_throws InexactError prepare(converted_cells; want = :z)([1.25])
        @test_throws InexactError prepare(integer_statements; want = :z)(1.0)
        @test prepare(integer_statements; want = :z)(0.0) === integer_statements_julia(0.0)
    end

    @testset "in JavaScript" begin
        if RK._js_default_node() === nothing
            @test_skip "Node.js is needed to run the emitted module"
        else
            evaluate(kernel, args) = only(RK.js_run(RK.js_source(kernel; have = keys(args), want = :z,
                types = types(args)), :kernel, [values(args)]))
            for (name, kernel, julia, args) in CASES
                @testset "$name" begin
                    @test evaluate(kernel, args).value ≈ julia(values(args)...) rtol = 1e-14
                end
            end
            @test evaluate(integer_local, (; x = 2.5)).error == "InexactError"
            @test evaluate(converted_cells, (; x = [1.25])).error == "InexactError"
            @test evaluate(integer_statements, (; a = 1.0)).error == "InexactError"
        end
    end

    @testset "in JAX" begin
        if rk_jax_available()
            evaluate(kernel, args) = rk_jax_evaluate(jax_source(kernel; have = keys(args), want = :z,
                types = types(args)), :kernel, values(args)).value
            for (name, kernel, julia, args) in [CASES; SINGLE_CASES]
                @testset "$name" begin
                    expected = julia(values(args)...)
                    @test evaluate(kernel, args) ≈ expected rtol = expected isa Float32 ? 1f-6 : 1e-14
                end
            end
            @test_throws ErrorException evaluate(integer_local, (; x = 2.5))
            @test_throws ErrorException evaluate(converted_cells, (; x = [1.25]))
        else
            @test_skip "RK_JAX_PYTHON names no Python with jax"
        end
    end

    @testset "in C++" begin
        sources = [cpp_source(kernel; have = keys(args), want = :z, types = types(args),
                              name = Symbol(:rules_, name), runtime = :portable)
                   for (name, kernel, _, args) in [CASES; SINGLE_CASES]]
        for (name, kernel, _, args) in [CASES; SINGLE_CASES]
            @test cpp_source(kernel; have = keys(args), want = :z, types = types(args)) isa String
        end
        compiler = Sys.which("c++")
        if compiler === nothing
            @test_skip "a C++17 compiler is needed to run the emitted source"
        else
            mktempdir() do dir
                path, library = joinpath(dir, "rules.cpp"), joinpath(dir, "rules." * Libdl.dlext)
                write(path, join(sources, "\n"))
                run(`$compiler -std=c++17 -O1 -fPIC -shared $path -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, _, julia, args) in [CASES; SINGLE_CASES]
                        @testset "$name" begin
                            expected = julia(values(args)...)
                            status, value = portable_call(handle, Symbol(:rules_, name), values(args), typeof(expected))
                            @test status == 0
                            @test value ≈ expected rtol = 1e-14
                        end
                    end
                    # Status 7: an inexact conversion.
                    @test first(portable_call(handle, :rules_integer_local, (2.5,), Float64)) == 7
                    @test first(portable_call(handle, :rules_converted_cells, ([1.25],), Int64)) == 7
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end

    @testset "in FlatPPL" begin
        data = (; x = [1.0, 2.0, 4.0], g = [2, 1, 2], b = [0.5, -1.0])
        @test RK.flatppl_source(same_type_local, data).text == RK.flatppl_source(no_local, data).text
        @test RK.flatppl_source(widened_half, (; n = 5)).text == RK.flatppl_source(half, (; n = 5)).text
        keeps = RK._FlatPPL.keeps_value
        @test keeps(Vector{Int64}, Vector{Float64}) && keeps(typeof(view([1.0], 1:1)), Vector{Float64})
        @test !keeps(Vector{Float64}, Vector{Int64}) && !keeps(Float64, Float32)
        @test_throws "local conversion of y" RK.flatppl_source(integer_local, (; x = 2.0))
        @test_throws "local conversion of cells" RK.flatppl_source(converted_cells, (; x = [1.0, 2.5]))
    end
end

end # module
