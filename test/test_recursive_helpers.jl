# Exports of kernels whose helper calls itself. An export writes the code of
# every call it meets, so a recursion that only a value of the running program
# ends has no translation. It is refused with an error that names the helper and
# the kernel's statement; it neither runs without end nor overflows the stack.
# `test_js_functions.jl` has the JavaScript cases.
module RecursiveHelperTests
using ReactiveKernels, Test
const RK = ReactiveKernels

# Larger argument types at every call, and the same ones; recorded and plain.
@traceable nested(x, acc, n) = n == 0 ? x : nested(x, (n, acc), n - 1)
nested_plain(x, acc, n) = n == 0 ? x : nested_plain(x, (n, acc), n - 1)
@traceable countdown(x, n) = n == 0 ? x : countdown(2.0 * x, n - 1)
@kernel nests(x::Float64, n::Int) = begin
    total::Float64 = nested(x, (), n)
end
@kernel nests_plain(x::Float64, n::Int) = begin
    total::Float64 = nested_plain(x, (), n)
end
# Two helpers that call each other.
@traceable ping(x, acc, n) = n == 0 ? x : pong(x, (n, acc), n - 1)
@traceable pong(x, acc, n) = n == 0 ? -x : ping(x, (n, acc), n - 1)
@kernel volleys(x::Float64, n::Int) = begin
    total::Float64 = ping(x, (), n)
end
@kernel counts(x::Float64, n::Int) = begin
    total::Float64 = countdown(x, n)
end
# The argument types end these recursions: fewer arguments, or a shorter tuple,
# at every call. JAX writes the second one, C++ and FlatPPL the first.
@traceable fewer(x) = x
@traceable fewer(x, a, rest...) = 0.5 * fewer(x, rest...) + a
@kernel ends_fewer(x::Float64) = begin
    total::Float64 = fewer(x, 1.25, 2.25, 3.25, 4.25, 5.25, 6.25)
end
@traceable shorter(x, ::Tuple{}) = x
@traceable shorter(x, t::Tuple) = 0.5 * shorter(x, Base.tail(t)) + first(t)
@kernel ends_shorter(x::Float64) = begin
    total::Float64 = shorter(x, (1.25, 2.25, 3.25, 4.25, 5.25, 6.25))
end

const EXPORTS = (
    cpp = spec -> cpp_source(spec; want = :total),
    cpp_portable = spec -> cpp_source(spec; want = :total, runtime = :portable),
    jax = spec -> string(jax_source(spec; want = :total)),
    flatppl = spec -> RK.flatppl_source(spec, spec === ends_fewer ? (; x = 0.3) : (; x = 0.3, n = 2); want = :total).text)
function refusal(emit, spec)
    try
        emit(spec)
        ""
    catch e
        sprint(showerror, e)
    end
end

@testset "$name refuses a recursion without an end" for (name, emit) in pairs(EXPORTS)
    for (spec, helper) in ((nests, "nested"), (nests_plain, "nested_plain"), (volleys, "ping"))
        text = refusal(emit, spec)
        @test occursin(helper, text) && occursin("argument types that grow at every call", text)
        # The place is the kernel's statement, not every call inside it.
        @test length(text) < 1500
    end
    text = refusal(emit, counts)
    @test occursin("countdown", text)
    @test occursin(name === :flatppl ? "recursive helper" : "the same argument types", text)
    @test length(text) < 1500
end

@testset "$name writes a recursion that its types end" for (name, emit) in pairs(EXPORTS)
    text = emit(name === :jax ? ends_shorter : ends_fewer)
    # FlatPPL reads the six numbers from its bound data, so there count the helpers.
    written = name === :flatppl ? k -> "kernel_helper$k(" : k -> "$k.25"
    @test all(k -> occursin(written(k), text), 1:6)
end
end
