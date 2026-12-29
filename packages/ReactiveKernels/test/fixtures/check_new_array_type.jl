# One call in a fresh process. Both buffers have backing storage on
# either side so that a regression can be detected even with exact scalars.
using ReactiveKernels, Test
import Enzyme
include("enzyme_new_lengths.jl")

const Slot = Ref{Union{Vector{Float32},Vector{Float64}}}
scaled(b, r, slot) =
    sum(ReactiveKernels._ad_na_materialize_loop!(slot, Base.broadcasted(*, b[1], r)))

function derivative(mode, b, r, slot, shadow)
    if mode == "forward"
        return Enzyme.autodiff(Enzyme.ForwardWithPrimal, Enzyme.Const(scaled),
            Enzyme.Duplicated(b, [1.0, 0.0, 0.0]), Enzyme.Const(r), Enzyme.Duplicated(slot, shadow))
    end
    @assert mode == "reverse"
    db = zero(b)
    _, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(scaled), Enzyme.Active,
        Enzyme.Duplicated(b, db), Enzyme.Const(r), Enzyme.Duplicated(slot, shadow))
    db[1], value
end

function check(mode)
    b = [1.5, 2.0, -1.0]
    r = [1.0 + 2.0^(-26), 0.0, -1.0]
    expected = 3 * 2.0^(-27)
    marks = fill(-98765.25f0, 131)
    marks[65:67] .= 0
    a, d = copy(marks), copy(marks)
    GC.@preserve a d begin
        # 64 spare entries on each side. The two owners outlive the wrappers.
        original = unsafe_wrap(Vector{Float32}, pointer(a, 65), 3)
        delta = unsafe_wrap(Vector{Float32}, pointer(d, 65), 3)
        slot, shadow = Slot(original), Slot(delta)
        @test scaled(b, r, slot) == expected
        @test a == d == marks
        if NEW_ARRAY_REFUSED
            check_new_array_refusal(() -> derivative(mode, b, r, slot, shadow),
                                    (3,), (3,), :eltype)
        else
            @test NEW_ARRAY_REPAIRED
            slope, value = derivative(mode, b, r, slot, shadow)
            @test value == expected
            @test slope == 2.0^(-26)
        end
        @test slot[] === original && shadow[] === delta
        @test a == marks
        @test d == marks
    end
end

mode, expected, enzyme_path = ARGS
@assert realpath(pathof(Enzyme)) == realpath(enzyme_path)
@assert (NEW_ARRAY_REFUSED, NEW_ARRAY_REPAIRED) == (expected == "refusal", expected == "repaired")
println("Enzyme ", pkgversion(Enzyme), " from ", pathof(Enzyme), ", ", mode, ", ", expected)
@testset "element type, $mode" begin
    check(mode)
end
