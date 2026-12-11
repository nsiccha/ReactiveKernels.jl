# Include check_integration.jl first. The plugin must be an LLVM21 build of
# native Enzyme aab4671e or later on its dogfood line, matching clang/opt 21.
module CZTCppDerivativeChecks
using ReactiveKernels, Test, Libdl
using ..CZTIntegrationChecks: transform, direct_sum

function check(dir,plugin)
    source=cpp_source(transform;want=:loss,name=:czt_loss,runtime=:portable,
                      gradient=(:x,:xi,:phase,:step))
    file,primal,reverse,library,log=(joinpath(dir,"czt_ad"*s) for s in (".cpp",".ll",".e.ll",".so",".log"))
    write(file,source)
    run(`clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
    ok=success(pipeline(`opt-21 -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;stdout=log,stderr=log))
    ok || error("Static Enzyme failed; retained diagnostic: "*log)
    run(`clang++-21 -O2 -fPIC -shared $reverse -o $library`)
    handle=Libdl.dlopen(library)
    try
        @testset "Ordinary portable C++ CZT gradients" begin
            f=Libdl.dlsym(handle,:czt_loss_gradient)
            for m in (0,1,7,11), n in (0,1,5,13), phase in (0.0,0.7), step in (-0.43,0.0,0.17,7.3)
                x,xi=sin.(Float64.(1:m)),cos.(Float64.(1:m))
                value,da,dh=Ref(NaN),Ref(NaN),Ref(NaN)
                dx,di=fill(NaN,m),fill(NaN,m)
                status=ccall(f,Cint,
                    (Ptr{Float64},Int64,Ptr{Float64},Int64,Float64,Float64,Int64,
                     Ref{Float64},Ptr{Float64},Ptr{Float64},Ref{Float64},Ref{Float64}),
                    x,m,xi,m,phase,step,n,value,dx,di,da,dh)
                A=[cis(k*(phase+j*step)) for j in 0:n-1,k in 0:m-1]
                y=A*complex.(x,xi)
                dc=2A'*y
                dA=im.*A.*reshape(0:m-1,1,:)
                expected_a=2real(sum(conj.(y).*(dA*complex.(x,xi))))
                expected_h=2real(sum(conj.(y).*((reshape(0:n-1,:,1).*dA)*complex.(x,xi))))
                @test status == 0
                @test value[] ≈ sum(abs2,y) atol=2e-8 rtol=2e-9
                @test dx ≈ real.(dc) atol=2e-8 rtol=2e-9
                @test di ≈ imag.(dc) atol=2e-8 rtol=2e-9
                @test da[] ≈ expected_a atol=2e-8 rtol=2e-9
                @test dh[] ≈ expected_h atol=2e-8 rtol=2e-9
            end
        end
    finally
        Libdl.dlclose(handle)
    end
end
end
