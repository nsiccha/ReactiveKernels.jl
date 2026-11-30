module CppDeclarationTests

using ReactiveKernels, Test, Libdl

@kernel declared(x::Float64) = begin
    y = x + 1.0
end
@kernel unused(x::Float64) = begin
    y = 3.0
end
@kernel vector_argument(x::Vector{Float64}) = begin
    y = sum(x)
end
@kernel abstract_argument(x::Real) = begin
    y = x + 1
end
@kernel untyped_argument(x) = begin
    y = x + 1
end
@kernel bad_call(x::Int64) = begin
    y = unused(x)
end
@kernel produced_bad_argument(x::Float64) = begin
    a = 1
    y = unused(a) + x
end
@kernel guarded_call(x::Float64, active::Bool) = begin
    y = active ? unused(log(x)) : x * x
end
@kernel incompatible_guard(x::Int64, active::Bool) = begin
    y = active ? unused(x) : Float64(x)
end
@kernel shape_checked(x::Vector{Float64}) = begin
    y = sum(x)
    independent = 2.0
end
function require_pair(x)
    length(x) == 2 || throw(DimensionMismatch("expected two elements"))
    nothing
end
ReactiveKernels.input_check!(shape_checked, :x, require_pair, :x)
@kernel conversion_graph(x::Real) = begin
    y::Float64 = x
    dy::Float64 = 1.0
    return y, dy
end
const conversion_rule = scalar_derivative_rule(conversion_graph;
    primal=:y, partials=(x=:dy,), name=:cpp_declared_conversion)
@kernel rule_consumer(x::Int64) = begin
    y = conversion_rule(x)
end

@testset "C++ authored argument contracts" begin
    for runtime in (:exceptions, :portable)
        @test cpp_source(declared; want=:y, runtime) isa String
        @test cpp_source(unused; have=(:x,), want=:y, runtime) isa String
        @test_throws CppEmissionError cpp_source(declared; want=:y, types=(Int64,), runtime)
        @test_throws CppEmissionError cpp_source(unused; have=(:x,), want=:y, types=(Int64,), runtime)
        @test_throws CppEmissionError cpp_source(vector_argument; want=:y, types=(Vector{Int64},), runtime)
        @test_throws CppEmissionError cpp_source(bad_call; want=:y, runtime)
        @test_throws CppEmissionError cpp_source(produced_bad_argument; want=:y, runtime)
        @test_throws CppEmissionError cpp_source(incompatible_guard; want=:y, runtime)
        @test_throws CppEmissionError cpp_source(shape_checked; want=:y, runtime)
        @test cpp_source(shape_checked; have=(:x,), want=:independent, runtime) isa String
        @test cpp_source(bad_call; have=(:y,), want=:y, types=(Float64,), runtime) isa String
        @test cpp_source(rule_consumer; want=:y, runtime) isa String
        for T in (Int64, Float64)
            @test cpp_source(abstract_argument; want=:y, types=(T,), runtime) isa String
            @test cpp_source(untyped_argument; want=:y, types=(T,), runtime) isa String
        end
    end
    @test_throws MethodError prepare(bad_call; want=:y)(2)
    @test_throws MethodError prepare(produced_bad_argument; want=:y)(2.0)
    native = prepare(guarded_call; want=:y)
    @test native(-2.0, false) == 4.0
    @test_throws DomainError native(-2.0, true)

    # The declared child does not read its argument, but calling it must
    # evaluate log(x) first, and only in the selected arm.
    source = cpp_source(guarded_call; want=:y, name=:checked_call, runtime=:portable)
    vector_source = cpp_source(vector_argument; want=:y, name=:checked_vector, runtime=:portable)
    rule_source = cpp_source(rule_consumer; want=:y, name=:checked_rule, runtime=:portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for contract execution checks"
    else
        mktempdir() do dir
            path = joinpath(dir, "checks.cpp")
            library = joinpath(dir, "checks." * Libdl.dlext)
            write(path, source * "\n" * vector_source * "\n" * rule_source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared $path -o $library`)
            handle = Libdl.dlopen(library)
            try
                call = Libdl.dlsym(handle, :checked_call)
                vector = Libdl.dlsym(handle, :checked_vector)
                rule = Libdl.dlsym(handle, :checked_rule)
                out = Ref(123.0)
                @test ccall(rule, Cint, (Int64, Ref{Cdouble}), 9007199254740993, out) == 0
                @test out[] === conversion_rule(9007199254740993)
                @test ccall(call, Cint, (Cdouble, Bool, Ref{Cdouble}), -2.0, false, out) == 0
                @test out[] == 4.0
                out[] = 123.0
                @test ccall(call, Cint, (Cdouble, Bool, Ref{Cdouble}), -2.0, true, out) == 4
                @test out[] == 123.0
                @test ccall(call, Cint, (Cdouble, Bool, Ref{Cdouble}), 2.0, true, out) == 0
                @test out[] == native(2.0, true)
                for x in (Float64[], [1.0], collect(1.0:20.0))
                    @test ccall(vector, Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), x, length(x), out) == 0
                    @test out[] == sum(x)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
