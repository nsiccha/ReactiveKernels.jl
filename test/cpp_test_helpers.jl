import ReactiveKernelsCpp

# Read the registered primal names from the emitted ABI rather than depending
# on private names (portable helpers are named by their complete definitions).
cpp_registered_rules(source) = unique([m.captures[1] for m in
    eachmatch(r"\b__enzyme_register_gradient_(\w+)\[3\]", source)
    if !endswith(m.captures[1], "_emit")])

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
