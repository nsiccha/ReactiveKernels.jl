import ReactiveKernelsCpp

# Read the registered primal names from the emitted ABI rather than depending
# on private names (portable helpers are named by their complete definitions).
cpp_registered_rules(source) = unique([m.captures[1] for m in
    eachmatch(r"\b__enzyme_register_gradient_(\w+)\[3\]", source)
    if !endswith(m.captures[1], "_emit")])

# The C++ compiler `name` of this host, or `nothing`. A clang for the MSVC target
# does not count: it refuses `-fPIC`, the libraries it links export no entry unless
# told its name, and Visual Studio's headers refuse a clang older than they want.
function cpp_compiler(name)
    path = Sys.which(name)
    path === nothing && return nothing
    Sys.iswindows() && occursin("msvc", readchomp(`$path -dumpmachine`)) ? nothing : path
end

# Each distinct C++ compiler of this host among `c++` and `clang++`.
cpp_compilers() = unique(realpath, filter(!isnothing, cpp_compiler.(["c++", "clang++"])))

# The header that emitted code includes for `digamma`, and so for the derivative
# of `loggamma` and for `logrising`.
const DIGAMMA_HEADER = "boost/math/special_functions/digamma.hpp"

# The compiler flags for Boost's headers and whether `header` compiles with
# them. `RK_CPP_BOOST_INCLUDE` names the directory; without it the compiler's
# own include path is searched. A host with neither skips what needs Boost. A
# set `RK_CPP_BOOST_INCLUDE` that does not provide `header` is an error, since
# the headers are expected there (todo 1jcw2n7).
function cpp_boost(header; compiler = Sys.which("c++"))
    dir = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    flags = isempty(dir) ? String[] : ["-isystem", dir]
    compiler === nothing && return (flags, false)
    found = mktempdir() do tmp
        probe = joinpath(tmp, "probe.cpp")
        write(probe, "#include <$header>\nint main() { return 0; }\n")
        success(pipeline(`$compiler -std=c++17 -fsyntax-only $flags $probe`; stdout = devnull, stderr = devnull))
    end
    found || isempty(dir) || error("RK_CPP_BOOST_INCLUDE=$dir does not provide <$header>")
    (flags, found)
end
cpp_boost_skip(header) = "a C++17 compiler and Boost's <$header> are needed; RK_CPP_BOOST_INCLUDE can name Boost's include directory"

# The program of `source`, which has a `main`: `cpp_library`'s build, linked as a
# program. Both leave the IR after Enzyme's pass in `dir`, which `cpp_enzyme_ir` reads.
cpp_program(source; options...) = ReactiveKernelsCpp._cpp_build(source, "program"; options...)
cpp_enzyme_ir(dir; name = "kernel") = read(joinpath(dir, name * ".enzyme.ll"), String)

"""
    cpp_call_scalar(fn, entry, inputs; initial = nothing) -> (status, value)

Call the portable primal at `fn = Libdl.dlsym(handle, entry.name)`. Keep the
library open during the call. Supply scalar and vector inputs by port name,
e.g. `(; data..., unconstrained = u)`. The scalar result starts at `initial`
(zero by default). Read it back even on failure to test that it was untouched.
"""
function cpp_call_scalar(fn::Ptr{Cvoid}, entry::ReactiveKernelsCpp.CppEntry, inputs; initial = nothing)
    fn == C_NULL && throw(ArgumentError("null C++ entry pointer"))
    T = entry.result
    entry.record === nothing && ReactiveKernelsCpp._cpp_abi_scalar(T) ||
        throw(ArgumentError("$(entry.name) needs a scalar result and scalar or vector inputs"))
    args = (convert(i.T, inputs[i.port])::i.T for i in entry.inputs)
    out = Ref{T}(isnothing(initial) ? zero(T) : initial)
    status = _cpp_call_scalar(fn, out, args...)
    status, out[]
end

# Only the argument types are static. Pass vectors directly to ccall so Julia
# keeps the converted storage alive, and read their lengths on every call.
@generated function _cpp_call_scalar(fn, out::Ref{T}, args...) where {T}
    types, values = Any[], Any[]
    for (i, A) in enumerate(args)
        if A <: Vector
            push!(types, Ptr{eltype(A)}, Int64)
            push!(values, :(args[$i]), :(Int64(length(args[$i]))))
        else
            push!(types, A)
            push!(values, :(args[$i]))
        end
    end
    :(ccall(fn, Cint, ($(types...), Ref{$T}), $(values...), out))
end

# The flags of the sanitizers the compiler can build and run a program with.
function cpp_sanitizers(; compiler = Sys.which("c++"))
    flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    mktempdir() do dir
        file, probe = joinpath(dir, "probe.cpp"), joinpath(dir, "probe")
        write(file, "int main() { return 0; }\n")
        ok = success(pipeline(`$compiler $flags $file -o $probe`; stderr = devnull)) &&
            success(pipeline(`$probe`; stderr = devnull))
        ok ? flags : String[]
    end
end

# The status that stands for a Julia error in the portable runtime, and for the
# exception of the other runtime in `cpp_outcomes`.
const CPP_STATUS = (ArgumentError => 1, DimensionMismatch => 1, BoundsError => 3, DomainError => 4,
                    InexactError => 7, OverflowError => 8)
# What Julia does: a status and, where that is 0, the value.
function native_outcome(f, args)
    try
        (0, Float64(f(args...)))
    catch err
        i = findfirst(pair -> err isa first(pair), CPP_STATUS)
        i === nothing && rethrow()
        (last(CPP_STATUS[i]), nothing)
    end
end

_cpp_literal_text(x::AbstractFloat) = string(typeof(x) === Float32 ? "float" : "double", "(", x, ")")
_cpp_literal_text(x::Bool) = string(x)
_cpp_literal_text(x::Int64) = "static_cast<int64_t>(UINT64_C($(reinterpret(UInt64, x))))"

"""
    cpp_outcomes(kernels, cases; runtime, want = name -> :result) -> Dict(name => outcomes)

Run the C++ of each kernel in `kernels`, pairs of a name and a kernel, at each of
`cases`, which hold a value for each port by name. `want(name)` is the scalar WANT.
An outcome is what
[`native_outcome`](@ref) gives for Julia. The program is built with the sanitizers
the compiler has, and each kernel runs in a process of its own: a sanitizer ends
it, and its outcomes are then `missing`.
"""
function cpp_outcomes(kernels, cases; runtime, want = _ -> :result, flags = cpp_sanitizers())
    portable = runtime === :portable
    io = IOBuffer()
    for (name, spec) in kernels
        println(io, ReactiveKernels.cpp_source(spec; want = want(name), name, runtime))
    end
    println(io, """
        #include <cstdio>
        #include <cstdlib>
        #include <stdexcept>
        static void report(int status, double value) { std::printf("%d %.17g\\n", status, status ? 0.0 : value); }
        """, portable ? "" : """
        template<class F> void report(F f) {
          try { report(0, static_cast<double>(f())); }
          catch (const std::invalid_argument&) { report(1, 0); }
          catch (const std::out_of_range&) { report(3, 0); }
          catch (const std::domain_error&) { report(4, 0); }
          catch (const std::overflow_error&) { report(8, 0); }
        }
        """, "int main(int, char** args) {\n  const int kernel = std::atoi(args[1]);")
    for (i, (name, spec)) in enumerate(kernels)
        println(io, "  if (kernel == $i) {")
        ports = [v.name for v in ReactiveKernels.plan(spec; want = want(name)).have]
        for case in cases
            println(io, "    {")
            arguments = String[]
            for port in ports
                value = case[port]
                if value isa AbstractVector
                    T = eltype(value) === Float64 ? "double" : "int64_t"
                    # Storage of its own, so that a read past its end is seen.
                    println(io, "      $T* $port = new $T[$(length(value))]{", join(_cpp_literal_text.(value), ", "), "};")
                    push!(arguments, string(port), string(length(value)))
                else
                    push!(arguments, _cpp_literal_text(value))
                end
            end
            if portable
                T = ReactiveKernelsCpp._cpp_type(ReactiveKernels.cpp_entry(spec; want = want(name), name).result)
                println(io, "      $T value{}; const int status = $name(", join([arguments; "&value"], ", "), "); report(status, double(value));")
            else
                println(io, "      report([&] { return $name(", join(arguments, ", "), "); });")
            end
            foreach(port -> case[port] isa AbstractVector && println(io, "      delete[] $port;"), ports)
            println(io, "    }")
        end
        println(io, "  }")
    end
    println(io, "}")
    mktempdir() do dir
        file, program = joinpath(dir, "outcomes.cpp"), joinpath(dir, "outcomes")
        write(file, String(take!(io)))
        run(`$(Sys.which("c++")) -std=c++17 -O1 $flags $(portable ? ["-fno-exceptions"] : String[]) $file -o $program`)
        Dict(map(enumerate(kernels)) do (i, (name, _))
            out = IOBuffer()
            success(pipeline(`$program $i`; stdout = out)) || return name => missing
            name => map(split(chomp(String(take!(out))), '\n')) do line
                status, value = split(line)
                (parse(Int, status), status == "0" ? parse(Float64, value) : nothing)
            end
        end)
    end
end
