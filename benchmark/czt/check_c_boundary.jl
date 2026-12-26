module CZTCBoundaryChecks
using ReactiveKernels, ReactiveKernelsCpp, FourierTools, Test
include("check_integration.jl")

function check(dir)
    mkpath(dir)
    # A native plan's FFTW handles have no portable representation. Its
    # mathematical factors are sufficient for the compiled FFT provider.
    native = plan_czt(zeros(ComplexF64, 7), (1.0,), (1,), (13,);
        a=cis(-0.7), w=cis(-0.43), src_center=(1,), dst_center=(1,))
    preparation = cpp_source(CZTIntegrationChecks.reusable;
        have=(:template,:phase,:step,:n), want=:p, name=:czt_prepare, runtime=:portable)
    application = cpp_source(CZTIntegrationChecks.reusable;
        have=(:p,:x), want=:y, types=(typeof(native),Vector{ComplexF64}),
        name=:czt_apply, runtime=:portable)
    write(joinpath(dir,"kernel.cpp"), preparation * "\n" * application)
    write(joinpath(dir,"kernel.h"), cpp_header(preparation) * "\n" * cpp_header(application))
    # The application reads retained factors; it cannot recompute phase or
    # step, which are absent from this cut's inputs.
    @test occursin("rk_cpp::complex_power(", preparation)
    @test !occursin("rk_cpp::complex_power(", application)
    host = joinpath(@__DIR__,"czt_boundary_host.c")
    run(`cc -std=c11 -O1 -Wall -Wextra -Werror -pthread -I$dir -c $host -o $dir/host.o`)
    run(`c++ -std=c++17 -O1 -fno-exceptions -c $dir/kernel.cpp -o $dir/kernel.o`)
    run(`c++ -pthread $dir/host.o $dir/kernel.o -o $dir/check`)
    @test occursin("CZT C boundary checks passed",read(`$dir/check`,String))
    println("CZT_C_BOUNDARY_PASSED preparation_bytes=",ncodeunits(preparation),
        " application_bytes=",ncodeunits(application))
end
end
