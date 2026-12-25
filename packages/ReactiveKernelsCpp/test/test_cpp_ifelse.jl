module CppIfelseTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl

@kernel selection(flag::Bool, left::Float64, right::Float64) = begin
    result = ifelse(flag, left, right)
end
@kernel mixed_selection(flag::Bool, left::Float64, right::Int64) = begin
    result = ifelse(flag, left, right)
end
@kernel eager_order(flag::Bool) = begin
    result = begin
        state = zeros(1)
        selected = ifelse((state[1] = 1.0; flag),
            (state[1] = 10.0 * state[1] + 2.0; state[1]),
            (state[1] = 10.0 * state[1] + 3.0; state[1]))
        selected + 1000.0 * state[1]
    end
end
@kernel index_first(flag::Bool, x::Vector{Float64}, y::Float64) = begin
    result = begin
        ifelse(flag, x[1], log(y))
    end
end
@kernel domain_first(flag::Bool, x::Vector{Float64}, y::Float64) = begin
    result = begin
        ifelse(flag, log(y), x[1])
    end
end
@kernel selected_sum(x::Vector{Float64}) = begin
    result = begin
        total = 0.0
        for i in eachindex(x)
            total += ifelse(x[i] > 0.0, x[i] * x[i], exp(x[i]))
        end
        total
    end
end
@kernel bounded_log_jacobian(u::Float64, lower::Float64, upper::Float64) = begin
    result = log(upper - lower) - rk_log1pexp(-u) - rk_log1pexp(u)
end
@kernel float64_value(x::Float64) = begin result = float(x) end
@kernel float32_value(x::Float32) = begin result = float(x) end
@kernel int64_value(x::Int64) = begin result = float(x) end
@kernel int32_value(x::Int32) = begin result = float(x) end
@kernel bool_value(x::Bool) = begin result = float(x) end

@testset "C++ eager ifelse and owned bounded transform" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            @test_throws CppEmissionError cpp_source(mixed_selection; want = :result, runtime)
            specs = ((selection, :eager_selection), (eager_order, :eager_order),
                (index_first, :eager_index_first), (domain_first, :eager_domain_first),
                (selected_sum, :eager_sum), (bounded_log_jacobian, :eager_transform),
                (float64_value, :float64_value), (float32_value, :float32_value),
                (int64_value, :int64_value), (int32_value, :int32_value), (bool_value, :bool_value))
            sources = [cpp_source(spec; want = :result, name, runtime) for (spec, name) in specs]
            # A single emitted runtime loop serves empty and changed input sizes.
            @test occursin("for (", sources[5])
            mktempdir() do dir
                source = joinpath(dir, "ifelse.cpp")
                library = joinpath(dir, "ifelse." * Libdl.dlext)
                wrappers = runtime === :portable ? "" : raw"""
                extern "C" int checked_index_first(bool flag, const double* x, int64_t n, double y, double* out) {
                  try { *out = eager_index_first(flag,x,n,y); return 0; }
                  catch (const std::out_of_range&) { return 3; }
                  catch (const std::domain_error&) { return 4; }
                }
                extern "C" int checked_domain_first(bool flag, const double* x, int64_t n, double y, double* out) {
                  try { *out = eager_domain_first(flag,x,n,y); return 0; }
                  catch (const std::out_of_range&) { return 3; }
                  catch (const std::domain_error&) { return 4; }
                }
                """
                write(source, join(sources, "\n") * wrappers)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
                handle = Libdl.dlopen(library)
                try
                    select = Libdl.dlsym(handle, :eager_selection)
                    order = Libdl.dlsym(handle, :eager_order)
                    out = Ref(123.0)
                    for flag in (false, true), (left, right) in ((-0.0, 0.0), (NaN, 2.0), (3.0, Inf))
                        actual = if runtime === :portable
                            @test ccall(select, Cint, (Bool,Cdouble,Cdouble,Ref{Cdouble}), flag,left,right,out) == 0
                            out[]
                        else
                            ccall(select, Cdouble, (Bool,Cdouble,Cdouble), flag,left,right)
                        end
                        @test isequal(actual, ifelse(flag,left,right))
                    end
                    for flag in (false, true)
                        expected = prepare(eager_order; want = :result)(flag)
                        @test expected == (flag ? 123012.0 : 123123.0)
                        actual = if runtime === :portable
                            @test ccall(order, Cint, (Bool,Ref{Cdouble}), flag,out) == 0
                            out[]
                        else
                            ccall(order, Cdouble, (Bool,), flag)
                        end
                        @test actual == expected
                    end
                    first_index = Libdl.dlsym(handle, runtime === :portable ? :eager_index_first : :checked_index_first)
                    first_domain = Libdl.dlsym(handle, runtime === :portable ? :eager_domain_first : :checked_domain_first)
                    for flag in (false, true), (x,y,index_status,domain_status) in
                            ((Float64[], -1.0, 3, 4), ([2.0], -1.0, 4, 4), (Float64[], 1.0, 3, 3))
                        for (ptr, status) in ((first_index,index_status),(first_domain,domain_status))
                            out[] = 123.0
                            @test ccall(ptr, Cint, (Bool,Ptr{Cdouble},Int64,Cdouble,Ref{Cdouble}), flag,x,length(x),y,out) == status
                            @test out[] == 123.0
                        end
                    end
                    @test_throws BoundsError prepare(index_first; want = :result)(true,Float64[],-1.0)
                    @test_throws DomainError prepare(domain_first; want = :result)(false,Float64[],-1.0)
                    @test_throws DomainError prepare(index_first; want = :result)(true,[2.0],-1.0)
                    @test_throws BoundsError prepare(index_first; want = :result)(false,Float64[],1.0)
                    # After error cleanup, the same exported function must recover.
                    @test ccall(first_index, Cint, (Bool,Ptr{Cdouble},Int64,Cdouble,Ref{Cdouble}), true,[2.0],1,1.0,out) == 0
                    @test out[] == 2.0
                    sumfn = Libdl.dlsym(handle, :eager_sum)
                    for n in (0,1,3,30)
                        x = [(-1.0)^i * i/10 for i in 1:n]
                        before = copy(x)
                        actual = if runtime === :portable
                            @test ccall(sumfn, Cint, (Ptr{Cdouble},Int64,Ref{Cdouble}), x,n,out) == 0
                            out[]
                        else
                            ccall(sumfn, Cdouble, (Ptr{Cdouble},Int64), x,n)
                        end
                        @test actual ≈ prepare(selected_sum; want = :result)(x)
                        @test x == before
                    end
                    transform = Libdl.dlsym(handle, :eager_transform)
                    for u in (-1000.0,-38.0,-1.0,-0.619,-eps(),0.0,eps(),1.0,34.0,1000.0)
                        actual = if runtime === :portable
                            @test ccall(transform, Cint, (Cdouble,Cdouble,Cdouble,Ref{Cdouble}), u,0.0,60.0,out) == 0
                            out[]
                        else
                            ccall(transform, Cdouble, (Cdouble,Cdouble,Cdouble), u,0.0,60.0)
                        end
                        @test actual ≈ prepare(bounded_log_jacobian; want = :result)(u,0.0,60.0)
                    end
                    for (name, values) in ((:float64_value, (-0.0, NaN, Inf, 2.0)),
                            (:float32_value, (-0.0f0, NaN32, Inf32, 2.0f0)),
                            (:int64_value, (typemin(Int64), typemax(Int64), Int64(3))),
                            (:int32_value, (typemin(Int32), typemax(Int32), Int32(3))),
                            (:bool_value, (false, true)))
                        ptr = Libdl.dlsym(handle, name)
                        for x in values
                            if runtime === :portable
                                out32 = Ref{Float32}(0)
                                status = if x isa Float64
                                    ccall(ptr,Cint,(Cdouble,Ref{Cdouble}),x,out)
                                elseif x isa Float32
                                    ccall(ptr,Cint,(Cfloat,Ref{Cfloat}),x,out32)
                                elseif x isa Int64
                                    ccall(ptr,Cint,(Int64,Ref{Cdouble}),x,out)
                                elseif x isa Int32
                                    ccall(ptr,Cint,(Int32,Ref{Cdouble}),x,out)
                                else
                                    ccall(ptr,Cint,(Bool,Ref{Cdouble}),x,out)
                                end
                                @test status == 0
                                @test isequal(x isa Float32 ? out32[] : out[], float(x))
                            else
                                actual = if x isa Float64
                                    ccall(ptr,Cdouble,(Cdouble,),x)
                                elseif x isa Float32
                                    ccall(ptr,Cfloat,(Cfloat,),x)
                                elseif x isa Int64
                                    ccall(ptr,Cdouble,(Int64,),x)
                                elseif x isa Int32
                                    ccall(ptr,Cdouble,(Int32,),x)
                                else
                                    ccall(ptr,Cdouble,(Bool,),x)
                                end
                                @test isequal(actual, float(x))
                            end
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end # module
