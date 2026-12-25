module CppDeclarationTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl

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
@kernel source_local(x::Float64, n::Int64) = begin
    y = let
        total = n
        local total::Float64
        for i in 1:n
            total += x
        end
        total
    end
end
@kernel local_conversion(x::Float64, active::Bool) = begin
    y = if active
        let
            local narrowed::Int64
            narrowed = x
            Float64(narrowed)
        end
    else
        x * x
    end
end
@kernel local_shadow(x::Float64) = begin
    y = let a = x
        inner = let a = a + 1.0
            a
        end
        a + inner
    end
end
@kernel loop_local_shadow(x::Float64, n::Int64) = begin
    y = let saved = x
        for i in 1:n
            local saved = 2.0
        end
        i = 0
        while i < n
            local saved = 3.0
            i += 1
        end
        saved
    end
end
@kernel declared_let_binding(x::Float64) = begin
    y = let saved = x
        local saved::Float64
        saved
    end
end
@kernel precise_local(n::Int64) = begin
    binder = let a = n
        local a::Float64
        a
    end
    nested = let
        a = n
        b = begin
            local a::Float64
            a + 1
        end
        Float64(b)
    end
    assigned = let
        local a::Float64
        b = (a = n)
        Float64(b + 1)
    end
    repeated = let a = n, a = a + 1
        local a::Float64
        a
    end
end
@kernel uninitialized_header(n::Int64) = begin
    y = let a = n, b = a + 1
        local a::Float64
        a
    end
end
@kernel typed_iterator(n::Int64) = begin
    y = let result = 0.0
        for i in 1:n
            local i::Float64
            result = i
        end
        result
    end
end
@kernel local_error_order(x::Float64) = begin
    y = let a = x
        local a::Int64
        log(-1.0) + a
    end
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
    @test_throws UndefVarError prepare(uninitialized_header; want=:y)(2)
    @test_throws CppEmissionError cpp_source(uninitialized_header; want=:y)
    native = prepare(guarded_call; want=:y)
    @test native(-2.0, false) == 4.0
    @test_throws DomainError native(-2.0, true)

    # The declared child does not read its argument, but calling it must
    # evaluate log(x) first, and only in the selected arm.
    source = cpp_source(guarded_call; want=:y, name=:checked_call, runtime=:portable)
    vector_source = cpp_source(vector_argument; want=:y, name=:checked_vector, runtime=:portable)
    rule_source = cpp_source(rule_consumer; want=:y, name=:checked_rule, runtime=:portable)
    local_source = cpp_source(source_local; want=:y, name=:checked_local, runtime=:portable)
    conversion_source = cpp_source(local_conversion; want=:y, name=:checked_conversion, runtime=:portable)
    shadow_source = cpp_source(local_shadow; want=:y, name=:checked_shadow, runtime=:portable)
    loop_source = cpp_source(loop_local_shadow; want=:y, name=:checked_loop_shadow, runtime=:portable)
    binding_source = cpp_source(declared_let_binding; want=:y, name=:checked_let_binding, runtime=:portable)
    precision_sources = [cpp_source(precise_local; want, name=Symbol("checked_",want), runtime=:portable)
                         for want in (:binder, :nested, :assigned, :repeated)]
    iterator_source = cpp_source(typed_iterator; want=:y, name=:checked_iterator, runtime=:portable)
    order_source = cpp_source(local_error_order; want=:y, name=:checked_order, runtime=:portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for contract execution checks"
    else
        mktempdir() do dir
            path = joinpath(dir, "checks.cpp")
            library = joinpath(dir, "checks." * Libdl.dlext)
            write(path, join((source, vector_source, rule_source, local_source,
                             conversion_source, shadow_source, loop_source, binding_source,
                             precision_sources..., iterator_source, order_source), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared $path -o $library`)
            handle = Libdl.dlopen(library)
            try
                call = Libdl.dlsym(handle, :checked_call)
                vector = Libdl.dlsym(handle, :checked_vector)
                rule = Libdl.dlsym(handle, :checked_rule)
                local_call = Libdl.dlsym(handle, :checked_local)
                conversion = Libdl.dlsym(handle, :checked_conversion)
                shadow = Libdl.dlsym(handle, :checked_shadow)
                loop_shadow = Libdl.dlsym(handle, :checked_loop_shadow)
                let_binding = Libdl.dlsym(handle, :checked_let_binding)
                iterator = Libdl.dlsym(handle, :checked_iterator)
                order = Libdl.dlsym(handle, :checked_order)
                out = Ref(123.0)
                for want in (:binder, :nested, :assigned, :repeated)
                    point = Libdl.dlsym(handle, Symbol("checked_",want))
                    expected = prepare(precise_local; want)(9007199254740993)
                    @test ccall(point, Cint, (Int64, Ref{Cdouble}), 9007199254740993, out) == 0
                    @test out[] === expected
                end
                @test ccall(iterator, Cint, (Int64, Ref{Cdouble}), 2, out) == 0
                @test out[] === prepare(typed_iterator; want=:y)(2) === 2.0
                @test_throws InexactError prepare(local_error_order; want=:y)(2.5)
                out[] = 123.0
                @test ccall(order, Cint, (Cdouble, Ref{Cdouble}), 2.5, out) == 7
                @test out[] == 123.0
                native_local = prepare(source_local; want=:y)
                for n in (0, 1, 19), x in (-0.75, 2.5)
                    @test ccall(local_call, Cint, (Cdouble, Int64, Ref{Cdouble}), x, n, out) == 0
                    @test out[] === native_local(x, n)
                end
                @test ccall(shadow, Cint, (Cdouble, Ref{Cdouble}), 3.0, out) == 0
                @test out[] == prepare(local_shadow; want=:y)(3.0) == 7.0
                for n in (0, 3)
                    @test ccall(loop_shadow, Cint, (Cdouble, Int64, Ref{Cdouble}), 5.0, n, out) == 0
                    @test out[] == prepare(loop_local_shadow; want=:y)(5.0, n) == 5.0
                end
                @test ccall(let_binding, Cint, (Cdouble, Ref{Cdouble}), 5.0, out) == 0
                @test out[] == prepare(declared_let_binding; want=:y)(5.0) == 5.0
                @test ccall(conversion, Cint, (Cdouble, Bool, Ref{Cdouble}), 2.5, false, out) == 0
                @test out[] == 6.25
                @test_throws InexactError prepare(local_conversion; want=:y)(2.5, true)
                out[] = 123.0
                @test ccall(conversion, Cint, (Cdouble, Bool, Ref{Cdouble}), 2.5, true, out) == 7
                @test out[] == 123.0
                @test ccall(conversion, Cint, (Cdouble, Bool, Ref{Cdouble}), 2.0, true, out) == 0
                @test out[] == 2.0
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
