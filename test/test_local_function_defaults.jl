module LocalFunctionDefaultTests
# A function that a kernel's source defines and calls, `g(a, p = 2a; q = 1.0) = …`. Julia
# fills in a default at the call, from the arguments before it and from the variables
# around the definition. JAX, on the device and in `prepare_data`, and C++ give Julia's
# values. What they do not translate is refused, with the function's signature.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

const PROGRAMS, REFUSED = Symbol[], Symbol[]
macro program(list, definition)
    name = definition.args[1].args[1]
    esc(quote
        @traceable $definition
        push!($list, $(QuoteNode(name)))
    end)
end

# A function with a name of its own, without defaults.
@program PROGRAMS named(x, n) = begin g(a, p) = a * p; g(x[1], 2.0) + g(x[2], 3.0) end
@program PROGRAMS long_form(x, n) = begin function g(a, p); return a * p; end; g(x[1], x[2]) end
@program PROGRAMS returns_in_arms(x, n) = begin function g(a); if a > 1; return 2a; else; return a^2; end; end; g(x[1]) + g(x[2]) end
@program PROGRAMS reads_a_new_value(x, n) = begin c = x[1]; g(a) = a * c; c = 10 * x[2]; g(3.0) end
@program PROGRAMS given_to_a_function(x, n) = begin g(a) = 2a; sum(map(g, x)) end
# Defaults.
@program PROGRAMS positional(x, n) = begin g(a, p = 2.0) = a * p; g(x[1]) + g(x[2], 3.0) end
@program PROGRAMS keyword(x, n) = begin g(a; p = 2.0) = a * p; g(x[1]) + g(x[2]; p = 3.0) + g(x[2], p = 4.0) end
@program PROGRAMS reads_an_argument(x, n) = begin g(a, p = 2a) = a * p; g(x[1]) + g(x[2], 1.0) end
@program PROGRAMS both(x, n) = begin
    g(a, p = 2a, q = a + p; r = p * q, s = r + 1) = a + 2p + 3q + 4r + 5s
    g(x[1]) + g(x[1], x[2]) + g(x[1], 1.0; s = x[2]) + g(x[1], 1.0, 2.0; s = 5.0, r = x[2]) + g(x[2]; r = 3.0)
end
@program PROGRAMS same_name_around(x, n) = begin p = x[2]; g(a, p = p) = a * p; g(x[1]) + p end
@program PROGRAMS later_name_around(x, n) = begin p = x[2]; g(a = p, p = 3.0) = a * p; g() + g(x[1]) end
@program PROGRAMS default_after_a_change(x, n) = begin c = x[1]; g(a, p = c) = a * p; c = 10 * x[2]; g(3.0) end
@program PROGRAMS declared(x, n) = begin g(a::Float64, k::Int = 2) = a * k; g(x[1]) + g(x[2], n) end
@program PROGRAMS calls_another(x, n) = begin h(a, k = 1.0) = a + k; g(a, p = h(a)) = p * h(a, 5.0); g(x[1]) + h(x[2]) end
@program PROGRAMS in_a_loop(x, n) = begin g(a, p = 2.0) = a * p; s = 0.0; for i in 1:n; s += g(x[i]) + g(s, 0.5); end; s end
@program PROGRAMS in_a_function(x, n) = begin g(a, p = 2.0) = a * p; sum(map(t -> g(t) + g(t, t), x)) end
@program PROGRAMS for_each_entry(x, n) = begin g(a, p = 2a) = a * p; sum(g.(x)) + sum(g.(x, 3.0)) end
@program PROGRAMS in_a_dotted_expression(x, n) = begin g(a, p = 2a) = a * p; sum(exp.(g.(x)) .+ g.(x .* 0.5, x)) end
@program PROGRAMS of_an_array(x, n) = begin g(a, w = 2 .* a) = sum(a .* w); g(x) + g(x, x) end

@program REFUSED calls_itself(x, n) = begin g(k, s = 0.0) = k == 0 ? s : g(k - 1, s + k); x[1] * g(3) end
@program REFUSED two_definitions(x, n) = begin g(a, p = 2.0) = a * p; g(a::Int) = 0.0; g(x[1]) end
@program REFUSED used_as_a_value(x, n) = begin g(a, p = 2.0) = a * p; sum(map(g, x)) end
@program REFUSED splatted(x, n) = begin g(a, p = 2.0) = a * p; g((x[1], x[2])...) end

const DEVICE, HOST = Dict{Symbol,Any}(), Dict{Symbol,Any}()
for f in [PROGRAMS; REFUSED]
    DEVICE[f] = @eval @kernel $(Symbol(f, :_device))(x::Vector{Float64}, n::Int) = begin total = $f(x, n) end
    HOST[f] = @eval @kernel $(Symbol(f, :_host))(s::Float64, x::Vector{Float64}, n::Int) = begin
        q = $f(x, n)
        total = s * q
    end
end
# The function in a kernel's own source, which `@kernel` reads.
@kernel in_a_kernel(x::Vector{Float64}, n::Int) = begin
    total = let
        g(a, p = 2a; q = p + 1) = a * p + q
        g(x[1]) + g(x[2], 3.0) + g(x[2]; q = 1.0)
    end
end
# `@kernel` rewrites the dotted calls of its own source.
@kernel dotted_in_a_kernel(x::Vector{Float64}, n::Int) = begin
    total = let
        g(a, p = 2a) = a * p
        sum(g.(x)) + sum(exp.(g.(x, 3.0)) .+ 1.0)
    end
end

const X = [0.5, 1.5, -0.25, 2.0]
const CASES = NamedTuple[]
case(name, kernel, args; have, data) = push!(CASES, (; name, kernel, args, have, data, want = :total, grad = true))
for f in PROGRAMS
    case("$f", DEVICE[f], (X, 3); have = (:x, :n), data = (:n,))
    case("$f in prepare_data", HOST[f], (2.0, X, 3); have = (:s, :x, :n), data = (:x, :n))
end
case("in a kernel", in_a_kernel, (X, 3); have = (:x, :n), data = (:n,))
case("dotted in a kernel", dotted_in_a_kernel, (X, 3); have = (:x, :n), data = (:n,))

@testset "JAX: a local function and its defaults" begin
    rk_jax_test_cases(CASES)
end

# The C++ source of `spec`, or the error that refuses it.
refusal_or_source(spec, name) = try
    string(cpp_source(spec; want = :total, name, runtime = :portable))
catch e
    e isa ReactiveKernels.CppEmissionError || rethrow()
    e
end
refusal(emit) = try
    emit()
    "translated"
catch e
    e isa Union{JAXEmissionError,ReactiveKernels.CppEmissionError} || rethrow()
    sprint(showerror, e)
end
@testset "JAX refuses $f" for f in REFUSED
    text = refusal(() -> jax_source(DEVICE[f]; have = (:x, :n), want = :total, data = (:n,)))
    @test occursin("the local function `g(", text) && occursin("has no JAX translation. One has if", text)
end

@testset "C++: a local function and its defaults" begin
    programs = [[f => DEVICE[f] for f in PROGRAMS]; :in_a_kernel => in_a_kernel; :dotted_in_a_kernel => dotted_in_a_kernel]
    # C++ refuses a function that is used as a value of its own in other words.
    @testset "$f is refused" for f in REFUSED
        @test refusal(() -> cpp_source(DEVICE[f]; want = :total, name = :entry)) != "translated"
    end
    sources = Dict(name => refusal_or_source(spec, name) for (name, spec) in programs)
    @testset "$name is translated" for (name, _) in programs
        @test sources[name] isa AbstractString
    end
    compiler = Sys.which("c++")
    compiler === nothing && return @test_skip "a C++17 compiler is needed for numerical checks"
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join((s for s in values(sources) if s isa AbstractString), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            @testset "$name" for (name, spec) in programs
                sources[name] isa AbstractString || continue
                out = Ref(NaN)
                status = ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}), X, length(X), 3, out)
                @test status == 0 && isapprox(out[], prepare(spec; want = :total)(X, 3); rtol = 1e-14)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end # module
