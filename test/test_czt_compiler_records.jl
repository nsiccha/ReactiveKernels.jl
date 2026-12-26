module CZTCompilerRecordTests
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@traceable function complex_copy(x)
    y = zeros(eltype(x), length(x))
    for i in eachindex(x)
        y[i] = complex(real(x[i]), imag(x[i]))
    end
    y
end
@kernel copy32(x::Vector{ComplexF32}) = begin
    y = complex_copy(x)
end
@kernel copy64(x::Vector{ComplexF64}) = begin
    y = complex_copy(x)
end

@kernel selected(v::Vector{Float64}, i::Int) = begin
    tuple_value = (v[1],v[2],v[3])
    record = (value=tuple_value[i], optional=nothing)
    y = isnothing(record.optional) ? record.value : 0.0
end

@traceable function choose(flag, x)
    flag ? x : -x
end
@kernel choices(x::Float64, flag::Bool) = begin
    y = choose(true,x) + 2choose(false,x) + 3choose(flag,x)
end
@kernel fresh_row(x::Float64) = begin
    y = begin
        if x > 0
            row = zeros(1)
            row[1] = x
        else
            row = zeros(1)
            row[1] = -x
        end
        sum(row)
    end
end

@testset "CZT compiler record prerequisites" begin
    source = cpp_source(selected;want=:y,runtime=:portable,name=:selected)
    mktempdir() do dir
        file, library = joinpath(dir,"records.cpp"),joinpath(dir,"records."*Libdl.dlext)
        write(file,source)
        compiler=Sys.which(get(ENV, "CXX", "c++"))
        if compiler === nothing
            @test_skip "C++ record execution requires a C++ compiler"
        else
            run(`$compiler -std=c++17 -O2 -fno-exceptions -fPIC -shared $file -o $library`)
            h=Libdl.dlopen(library)
            try
                f=Libdl.dlsym(h,:selected)
                for v in ([0.1,2.0,-0.5],[-3.0,7.0,1.0]), i in 0:4
                    y=Ref(NaN)
                    status=ccall(f,Cint,(Ptr{Float64},Int64,Int64,Ref{Float64}),v,3,i,y)
                    @test status == (1 <= i <= 3 ? 0 : 3)
                    @test 1 <= i <= 3 ? y[] == v[i] : isnan(y[])
                end
            finally
                Libdl.dlclose(h)
            end
        end
    end
    # Literal specializations must stay distinct, and an actual input Bool
    # must still select its arm when the same compiled function is reused.
    choice_source=jax_source(choices;want=:y)
    row_source=jax_source(fresh_row;want=:y)
    if !rk_jax_available()
        @test_skip "JAX record execution requires RK_JAX_PYTHON"
    else
        mktempdir() do dir
            write(joinpath(dir,"choices.py"),choice_source)
            write(joinpath(dir,"rows.py"),row_source)
            for (name,kernel) in (("copy32",copy32),("copy64",copy64))
                write(joinpath(dir,name*".py"),jax_source(kernel;want=:y))
                write(joinpath(dir,name*"_prepared.py"),jax_source(kernel;want=:y,data=(:x,)))
            end
            driver=joinpath(dir,"check.py")
            write(driver,"""
import jax
jax.config.update('jax_enable_x64', True)
import choices, rows
import copy32, copy64, copy32_prepared, copy64_prepared
import numpy as np
choose = jax.jit(choices.kernel)
row = jax.jit(jax.value_and_grad(rows.kernel))
for x in (-2.0, 0.5, 3.0):
    assert float(choose(x, True)) == 2*x
    assert float(choose(x, False)) == -4*x
    value, derivative = row(x)
    assert float(value) == abs(x)
    assert float(derivative) == (1 if x > 0 else -1)
for live, prepared, dtype in ((copy32, copy32_prepared, np.complex64),
                              (copy64, copy64_prepared, np.complex128)):
    call = jax.jit(live.kernel)
    for n in (0, 1, 7):
        x = np.empty(n, dtype=dtype)
        x.real = np.arange(n)
        x.imag = np.arange(n) + 1
        data = prepared.prepare_data(x=x)
        assert 'y' in data
        for result in (call(x), prepared.kernel(**data)):
            assert result.dtype == dtype
            np.testing.assert_array_equal(result, x)
    wrong = np.ones(3, dtype=np.complex128 if dtype == np.complex64 else np.complex64)
    try:
        call(wrong)
    except ValueError:
        pass
    else:
        raise AssertionError('declared complex precision must be checked')
""")
            @test rk_jax_passes(`$driver`)
        end
    end
end
end
