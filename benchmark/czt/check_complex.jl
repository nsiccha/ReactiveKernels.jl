module CZTComplexChecks
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl

@kernel powers(re::Float64, im_part::Float64, p::Float64) = begin
    z = complex(re, im_part)
    value = z^p
    inverse = inv(z)
    pr = real(value)
    pi = imag(value)
    ir = real(inverse)
    ii = imag(inverse)
end
@kernel phase_power(h::Float64, p::Float64) = begin
    value = imag(cis(h)^p)
end

same(a, b) = isequal(a, b) || isapprox(a, b; atol=2e-12, rtol=2e-12)
function values(dir)
    source = join([cpp_source(powers;want, name=want, runtime=:portable)
                   for want in (:pr,:pi,:ir,:ii)], "\n")
    file, library = joinpath(dir,"complex.cpp"),joinpath(dir,"complex.so")
    write(file,source)
    run(`clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -shared $file -o $library`)
    h=Libdl.dlopen(library)
    try
        @testset "Complex primitive values" begin
            for z in (0.0+0im,1.0+0im,-1.0+0im,0.3+0.7im,-2.0-0.1im,
                      1e-300+2e-300im,1e300+2e300im,ComplexF64(Inf,0)),
                p in (-3.0,-0.5,0.0,0.5,2.0,3.0)
                expected=(real(z^p),imag(z^p),real(inv(z)),imag(inv(z)))
                for (symbol,reference) in zip((:pr,:pi,:ir,:ii),expected)
                    result=Ref(NaN)
                    status=ccall(Libdl.dlsym(h,symbol),Cint,
                        (Float64,Float64,Float64,Ref{Float64}),real(z),imag(z),p,result)
                    @test status == 0
                    @test same(result[],reference)
                end
            end
        end
    finally
        Libdl.dlclose(h)
    end
end

function derivatives(dir,plugin)
    source=cpp_source(phase_power;want=:value,name=:phase_power,runtime=:portable,gradient=(:h,:p))
    file,primal,reverse,library,log=(joinpath(dir,"complex_ad"*s) for s in (".cpp",".ll",".e.ll",".so",".log"))
    write(file,source)
    run(`clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
    ok=success(pipeline(`opt-21 -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;stdout=log,stderr=log))
    ok || error(read(log,String))
    run(`clang++-21 -O2 -fPIC -shared $reverse -o $library`)
    h=Libdl.dlopen(library)
    try
        @testset "Ordinary C++ reverse of complex phase powers" begin
            f=Libdl.dlsym(h,:phase_power_gradient)
            for phase in (0.0,-0.3,0.7), p in (-3.0,-0.5,0.0,0.5,2.0,3.0)
                value,dh,dp=Ref(NaN),Ref(NaN),Ref(NaN)
                status=ccall(f,Cint,(Float64,Float64,Ref{Float64},Ref{Float64},Ref{Float64}),phase,p,value,dh,dp)
                @test status == 0
                @test same(value[],sin(phase*p))
                @test same(dh[],p*cos(phase*p))
                @test same(dp[],phase*cos(phase*p))
            end
        end
    finally
        Libdl.dlclose(h)
    end
end
end
