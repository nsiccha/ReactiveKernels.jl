# A helper that calls itself: the program has no functions of its own, so it would hold the
# code of every call. A recursion that only a value ends is refused; the core package's
# `test_recursive_helpers.jl` has the cases of the other back ends.
module FlatPPLRecursiveHelperTests
using ReactiveKernels, ReactiveKernelsFlatPPL, Test

@traceable nested(x, acc, n) = n == 0 ? x : nested(x, (n, acc), n - 1)
nested_plain(x, acc, n) = n == 0 ? x : nested_plain(x, (n, acc), n - 1)
@kernel nests(x::Float64, n::Int) = begin
    total::Float64 = nested(x, (), n)
end
@kernel nests_plain(x::Float64, n::Int) = begin
    total::Float64 = nested_plain(x, (), n)
end
@traceable ping(x, acc, n) = n == 0 ? x : pong(x, (n, acc), n - 1)
@traceable pong(x, acc, n) = n == 0 ? -x : ping(x, (n, acc), n - 1)
@kernel volleys(x::Float64, n::Int) = begin
    total::Float64 = ping(x, (), n)
end
@traceable countdown(x, n) = n == 0 ? x : countdown(2.0 * x, n - 1)
@kernel counts(x::Float64, n::Int) = begin
    total::Float64 = countdown(x, n)
end
# One argument less at every call ends this one.
@traceable fewer(x) = x
@traceable fewer(x, a, rest...) = 0.5 * fewer(x, rest...) + a
@kernel ends_fewer(x::Float64) = begin
    total::Float64 = fewer(x, 1.25, 2.25, 3.25, 4.25, 5.25, 6.25)
end

function refusal(spec)
    try
        flatppl_source(spec, (; x = 0.3, n = 2); want = :total)
        ""
    catch e
        sprint(showerror, e)
    end
end

@testset "flatppl_source: helpers that call themselves" begin
    for (spec, helper) in ((nests, "nested"), (nests_plain, "nested_plain"), (volleys, "ping"))
        text = refusal(spec)
        @test occursin(helper, text) && occursin("argument types that grow at every call", text)
        # The place is the kernel's statement, not every call inside it.
        @test length(text) < 1500
    end
    text = refusal(counts)
    @test occursin("countdown", text) && occursin("recursive helper", text)
    @test length(text) < 1500
    # The program reads the six numbers from its bound data, so count the helpers.
    text = flatppl_source(ends_fewer, (; x = 0.3); want = :total).text
    @test all(k -> occursin("kernel_helper$k(", text), 1:6)
end
end
