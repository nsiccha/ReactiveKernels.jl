module JAXPreparedScalarTests
using ReactiveKernels, Test, Enzyme
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# A prepared integer scalar that the functions read only in arithmetic is a
# runtime input: `prepare_data` packs it with the other numbers, and one jitted
# function serves every value. A use that needs it while JAX traces (a slice,
# an allocation, a loop's trip count, a plate's extent, a branch, a comparison,
# a helper's argument) keeps it a `StaticInt`, so its value sets that shape.
@kernel arithmetic_integer(q::Float64, n::Int) = begin
    total = q * n
    total
end
@kernel arithmetic_mix(q::Float64, n::Int, k::Int32, u::UInt8, flag::Bool) = begin
    total = q * n + (n - 1) * q^2 / 2 + q * flag + k * q + u * q * q + log(n + 1) * q +
        q * float(div(n, 2)) + Float64(k) * abs(q)
    total
end
@traceable function triangular(q, n)
    s = 0.0
    for i in 1:n
        s += q * i
    end
    s
end
@kernel sliced(q::Float64, x::Vector{Float64}, n::Int) = begin
    total = sum(q .* x[1:n])
    total
end
@kernel allocated(q::Float64, n::Int) = begin
    total = sum(q .* ones(n))
    total
end
@kernel scanned(q::Float64, n::Int) = begin
    total = triangular(q, n)
    total
end
@kernel shared_extent(q::Float64, n::Int) = begin
    a = plate(1:n, Ref(q)) do i, s
        s * i
    end
    b = plate(1:n, Ref(q)) do i, s
        s / i
    end
    total = sum(a) + sum(b)
    total
end
# A shape tuple built from `n` (a tuple literal, which is no call).
@kernel tupled(q::Float64, x::Vector{Float64}, n::Int) = begin
    total = q * (size(x) == (n,))
    total
end
@kernel branched(q::Float64, flag::Bool) = begin
    total = flag ? q : 2q
    total
end
@kernel compared(q::Float64, n::Int) = begin
    total = q * (n > 2)
    total
end
# One key traced, another static: each prepared scalar is classified by its
# own uses.
@kernel mixed(q::Float64, x::Vector{Float64}, n::Int, m::Int) = begin
    total = q * n + sum(q .* x[1:m])
    total
end
# Two functions of one module share `prepare_data`: a scalar one of them needs
# while tracing is a `StaticInt` for both.
@kernel two_uses(q::Float64, x::Vector{Float64}, n::Int) = begin
    a = q * n
    b = sum(q .* x[1:n])
    total = a + b
    total
end

# How `prepare_data` returns a key: a traced NumPy scalar or a `StaticInt`.
function entry(src, name)
    m = match(Regex("\"" * name * "\": (StaticInt|np\\.asarray)\\("), string(src))
    m === nothing ? nothing : m.captures[1]
end

@testset "prepared integer scalars: traced in arithmetic, static where a shape needs them" begin
    mktempdir() do dir
        write(joinpath(dir, "arithmetic.py"),
              jax_source(arithmetic_integer; have = (:q, :n), want = :total, data = (:n,)))
        mix = jax_source(arithmetic_mix; have = (:q, :n, :k, :u, :flag), want = :total,
                         data = (:n, :k, :u, :flag))
        write(joinpath(dir, "mix.py"), mix)
        for key in ("n", "k", "u", "flag")
            @test entry(mix, key) == "np.asarray"
        end
        @test !occursin("StaticInt", string(mix))
        native = prepare(arithmetic_mix; have = (:q, :n, :k, :u, :flag), want = :total)
        mix_cases = [(2, Int32(-3), UInt8(4), true), (7, Int32(5), UInt8(250), false)]
        records = String[]
        for (n, k, u, flag) in mix_cases
            value = native(1.3, n, k, u, flag)
            grad = Enzyme.autodiff(Reverse, native, Active, Active(1.3), Const(n), Const(k),
                                   Const(u), Const(flag))[1][1]
            push!(records, "(" * join(_rk_py.((n, Int(k), Int(u), flag, value, grad)), ", ") * ")")
        end
        write(joinpath(dir, "mix_cases.py"), "CASES = [" * join(records, ", ") * "]\n")
        # Without x64 (`float_type = Float32`) JAX narrows a traced 64-bit
        # integer silently (2^33 + 5 becomes 5): `n::Int` stays a StaticInt,
        # which int32 must hold or the call raises; the narrower integers and
        # `Bool` are traced.
        mix32 = jax_source(arithmetic_mix; have = (:q, :n, :k, :u, :flag), want = :total,
                           data = (:n, :k, :u, :flag), float_type = Float32)
        @test entry(mix32, "n") == "StaticInt"
        @test all(entry(mix32, key) == "np.asarray" for key in ("k", "u", "flag"))
        write(joinpath(dir, "mix32.py"), mix32)
        write(joinpath(dir, "mix32_case.py"),
              "VALUE = " * _rk_py(native(1.3, 7, Int32(-3), UInt8(4), true)) * "\n")
        # Static controls: the entry stays a StaticInt and its value sets a
        # shape. A plate's extent is consumed by `prepare_data`, whose plate
        # arguments then have that length.
        static_cases = String[]
        for (name, spec, have, data, inputs, kind) in (
                (:sliced, sliced, (:q, :x, :n), (:x, :n), n -> ([0.5, 1.5, 2.5, 3.5, 4.5], n), "StaticInt"),
                (:allocated, allocated, (:q, :n), (:n,), n -> (n,), "StaticInt"),
                (:scanned, scanned, (:q, :n), (:n,), n -> (n,), "StaticInt"),
                (:shared_extent, shared_extent, (:q, :n), (:n,), n -> (n,), nothing),
                (:compared, compared, (:q, :n), (:n,), n -> (n,), "StaticInt"),
                (:tupled, tupled, (:q, :x, :n), (:x, :n), n -> ([0.5, 1.5, 2.5, 3.5], n), "StaticInt"))
            src = jax_source(spec; have, want = :total, data)
            @test entry(src, "n") == kind
            write(joinpath(dir, string(name, ".py")), src)
            f = prepare(spec; have, want = :total)
            for n in (2, 4)
                args = inputs(n)
                value = f(1.3, args...)
                grad = Enzyme.autodiff(Reverse, f, Active, Active(1.3), map(Const, args)...)[1][1]
                push!(static_cases, "(" * join(_rk_py.((string(name), [string.(data)...], [args...],
                                                        value, grad)), ", ") * ")")
            end
        end
        branch = jax_source(branched; have = (:q, :flag), want = :total, data = (:flag,))
        @test entry(branch, "flag") == "StaticInt"
        write(joinpath(dir, "branched.py"), branch)
        for flag in (true, false)
            push!(static_cases, "(" * join(_rk_py.(("branched", ["flag"], [flag], flag ? 1.3 : 2.6,
                                                    flag ? 1.0 : 2.0)), ", ") * ")")
        end
        write(joinpath(dir, "static_cases.py"), "CASES = [" * join(static_cases, ",\n") * "]\n")
        # A value `keep` names is read by the caller outside the functions
        # (RKPPL's `dimension(prepared)` sizes a vector): it stays static.
        kept = jax_source(arithmetic_integer; have = (:q, :n), want = :total, data = (:n,),
                          keep = (:n,))
        @test entry(kept, "n") == "StaticInt"
        both = jax_source(mixed; have = (:q, :x, :n, :m), want = :total, data = (:x, :n, :m))
        @test entry(both, "n") == "np.asarray" && entry(both, "m") == "StaticInt"
        write(joinpath(dir, "mixed.py"), both)
        shared = jax_source(two_uses; have = (:q, :x, :n), functions = (scaled = :a, summed = :b),
                            data = (:x, :n))
        @test entry(shared, "n") == "StaticInt"
        write(joinpath(dir, "two_uses.py"), shared)
        if rk_jax_available()
            driver = joinpath(@__DIR__, "jax_prepared_scalars.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end
end
