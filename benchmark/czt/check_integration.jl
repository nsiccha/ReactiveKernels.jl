# Develop both the RK and FourierTools candidate checkouts in the environment.
# This remains a candidate acceptance harness until both dependencies land.
module CZTIntegrationChecks
import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp, FourierTools, Test, Libdl

@kernel transform(x::Vector{Float64}, xi::Vector{Float64}, phase::Float64, step::Float64, n::Int) = begin
    c = complex.(x, xi)
    z = czt(c, (1.0,), (1,), (n,); a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    re = real.(z)
    im_part = imag.(z)
    loss = sum(abs2.(z))
end

@kernel reusable(template::Vector{ComplexF64}, phase::Float64, step::Float64, n::Int, x::Vector{ComplexF64}) = begin
    p = plan_czt(template, (1.0,), (1,), (n,); a=cis(-phase), w=cis(step), src_center=(1,), dst_center=(1,))
    y = p * x
end

function direct_sum(c, phase, step, n)
    y = zeros(ComplexF64, n)
    for j in 1:n, k in eachindex(c)
        y[j] += c[k] * cis((k-1) * (phase + (j-1)*step))
    end
    y
end

function native_reuse()
    @testset "Graph-visible frozen CZT preparation" begin
        template = zeros(ComplexF64, 7)
        bound = (;template, phase=0.7, step=-0.43, n=11)
        apply = prepare(reusable; want=:y, bound)
        x = complex.(sin.(1:7), cos.(1:7))
        saved = copy(x)
        y = apply(x)
        keep = copy(y)
        @test y ≈ direct_sum(x, bound.phase, bound.step, bound.n)
        @test apply(2x) ≈ 2keep
        @test y == keep && x == saved && template == zeros(ComplexF64, 7)
        rebound = prepare(reusable; want=:y, bound=(; bound..., step=0.0, n=3))
        @test rebound(x) ≈ direct_sum(x, bound.phase, 0.0, 3)
        @test apply(x) ≈ keep
        calls = [Threads.@spawn(apply(i*x)) for i in 1:4]
        @test all(fetch(calls[i]) ≈ i*keep for i in eachindex(calls))
    end
end

function cpp_values(dir)
    source = join([cpp_source(transform; want, name, runtime=:portable) for
                   (want,name) in ((:re,:czt_re),(:im_part,:czt_im))], "\n")
    file, library = joinpath(dir,"czt.cpp"), joinpath(dir,"czt."*Libdl.dlext)
    write(file, source)
    run(`clang++-21 -std=c++17 -O2 -fno-exceptions -fPIC -shared $file -o $library`)
    h = Libdl.dlopen(library)
    try
        @testset "Portable C++ complex CZT vectors" begin
            for m in (0,1,7,11), n in (0,1,5,13), step in (-0.43,0.0,0.17,7.3)
                x, xi = sin.(Float64.(1:m)), cos.(Float64.(1:m))
                reference = direct_sum(complex.(x,xi), 0.7, step, n)
                originals = (copy(x),copy(xi))
                for (symbol, part) in ((:czt_re,real),(:czt_im,imag))
                    result = fill(NaN,n)
                    count = Ref(Int64(-1))
                    status = ccall(Libdl.dlsym(h,symbol),Cint,
                        (Ptr{Float64},Int64,Ptr{Float64},Int64,Float64,Float64,Int64,Ptr{Float64},Int64,Ref{Int64}),
                        x,m,xi,m,0.7,step,n,result,n,count)
                    @test status == 0 && count[] == n
                    @test result ≈ part.(reference) atol=5e-11 rtol=5e-11
                end
                @test (x,xi) == originals
            end
        end
    finally
        Libdl.dlclose(h)
    end
    println("C++ source bytes: ",ncodeunits(source))
end

function emit_jax(dir)
    source = jax_source(transform; functions=(values=(:re,:im_part),loss=:loss),data=(:n,))
    write(joinpath(dir,"czt.py"),source)
    println("JAX source bytes: ",ncodeunits(source.text))
    frozen = jax_source(reusable; want=:y, data=(:template,:phase,:step,:n))
    write(joinpath(dir,"czt_frozen.py"),frozen)
end

function check_integration(dir; native=true, cpp=true, jax=true)
    mkpath(dir)
    native && native_reuse()
    cpp && cpp_values(dir)
    jax && emit_jax(dir)
end
end
