# Include check_integration.jl first. Match the plugin to clang/opt 21.
# See README.md for the plugin versions tested on each entry.
module CZTCppDerivativeChecks
using ReactiveKernels, ReactiveKernelsCpp, FourierTools, Test, Libdl
using ..CZTIntegrationChecks: transform

function with_library(test, dir, plugin, stem, source)
    file,primal,reverse,library,log=(joinpath(dir,stem*s) for s in (".cpp",".ll",".e.ll",".so",".log"))
    write(file,source)
    run(`clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
    ok=success(pipeline(`opt-21 -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $primal -o $reverse`;stdout=log,stderr=log))
    ok || error("Static Enzyme failed; retained diagnostic: "*log)
    run(`clang++-21 -O2 -fPIC -shared $reverse -o $library`)
    handle=Libdl.dlopen(library)
    try
        test(handle)
    finally
        Libdl.dlclose(handle)
    end
end

function check(dir,plugin)
    source=cpp_source(transform;want=:loss,name=:czt_loss,runtime=:portable,
                      gradient=(:x,:xi,:phase,:step))
    with_library(dir, plugin, "czt_ad", source) do handle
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
    end
end

@kernel plan_loss(phase::Float64, step::Float64, n_in::Int64, n_out::Int64, u::Vector{Float64}) = begin
    plan = FourierTools.plan_czt(zeros(ComplexF64, n_in), (1.0,), (1,), (n_out,);
        a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    y = imag.(plan * complex.(u, 0.0))
    loss = sum(abs2, y)
end

# These public entries share a plan builder, so Clang can leave it out of line.
function check_shared(dir, plugin)
    entries = (:first_czt, :second_czt)
    source = join((cpp_source(plan_loss; want=:loss, name, runtime=:portable, gradient=(:u,))
                   for name in entries), "\n")
    with_library(dir, plugin, "czt_shared", source) do handle
        @testset "Shared portable C++ plan builder" begin
            for name in entries
                check_plan_gradient(Libdl.dlsym(handle, Symbol(name, :_gradient)))
            end
        end
    end
end

function check_plan_gradient(f)
    for m in (0,1,7,11), n in (0,1,5,13), phase in (0.0,0.7), step in (-0.43,0.0,0.17,7.3)
        u = sin.(Float64.(1:m))
        old = copy(u)
        value, du = Ref(NaN), fill(NaN,m)
        status = ccall(f, Cint,
            (Float64, Float64, Int64, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
            phase, step, m, n, u, m, value, du)
        A = [sin(k*(phase+j*step)) for j in 0:n-1, k in 0:m-1]
        y = A*old
        @test status == 0
        @test u == old
        @test value[] ≈ sum(abs2,y) atol=2e-8 rtol=2e-9
        @test du ≈ 2A'*y atol=2e-8 rtol=2e-9
    end
end
end
