# `kept_bytes`, with which the other files ask for calls without bytes, sees what a call allocates also where the caller
# could leave the work out.
using Test
include("kept_bytes.jl")

module Counted
@inline new_object(x) = Ref(x + 1)
@inline new_array(x) = fill(x, 100)
@inline number(x) = 2x
struct Holds
    slope::Vector{Float64}
end
# The form of a gradient that reuses its arrays: a number and an array that it holds.
@inline (h::Holds)(x) = (h.slope .= x; (2x, h.slope))
end

@testset "the bytes of a call whose result is kept" begin
    @test kept_bytes(Counted.new_object, 1.0) == 16
    @test 800 <= kept_bytes(Counted.new_array, 1.0) <= 1000
    @test kept_bytes(Counted.number, 1.0) == 0
    @test kept_bytes(Counted.Holds(zeros(3)), 1.0) == 0
end
