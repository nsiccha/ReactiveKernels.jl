# Backend-only reduction of the runtime-K stratified continuation failure.
# No RK/PPL imports, runtime activity, custom rules or type-analysis switches.
# The related Enzyme repair is union-ref-fill-o-cf1748eb; its original
# LLVM15 control fills with 1.0, while this zero fill lowers to llvm.memset.
# Run in an environment containing the declared Enzyme dogfood checkout:
# julia --startup-file=no --project=<env> benchmark/repro_enzyme_union_ref_zero_fill.jl
using Enzyme, Test
@assert !isdefined(Main, :ReactiveKernels)

function zero_fill_square(x, slot)
    out = fill!(slot[], 0.0)
    out[2] = x[1]^2
    out[2]
end
function one_fill_square(x, slot)
    out = fill!(slot[], 1.0)
    out[2] = x[1]^2
    out[2]
end

function check_fill(f, slot)
    x = [0.1]
    dx = zeros(1)
    shadow = Enzyme.make_zero(slot)
    value = f(x, slot)
    finite_difference = (f(x .+ 1e-6, slot) - f(x .- 1e-6, slot)) / 2e-6
    @test finite_difference ≈ 0.2 atol=1e-10
    result = try
        Enzyme.autodiff(Enzyme.ReverseWithPrimal, f, Enzyme.Active,
            Enzyme.Duplicated(x, dx), Enzyme.Duplicated(slot, shadow))
    catch err
        println("FILL_ERROR function=", nameof(f), " slot=", typeof(slot), " type=", typeof(err))
        if hasfield(typeof(err), :msg)
            for line in split(unsafe_string(err.msg), '\n')
                occursin("Cannot deduce", line) && println(line)
            end
        end
        nothing
    end
    println("FILL_RESULT function=", nameof(f), " slot=", typeof(slot), " value=", value,
        " gradient=", dx, " shadow=", shadow[])
    @test result !== nothing
    result === nothing && return
    @test result[2] == value
    @test dx == [0.2]
    @test shadow[] == zeros(2)
    @test x == [0.1]
end

println("Julia ", VERSION, " commit=", Base.GIT_VERSION_INFO.commit,
    "; Enzyme ", pkgversion(Enzyme), " path=", pkgdir(Enzyme))
println(Enzyme.dogfood_libenzyme())
@test Enzyme.dogfood_libenzyme().matches
@testset "zero and one fill through concrete and union references" begin
    for f in (zero_fill_square, one_fill_square), slot in
            (Ref(zeros(2)), Ref{Union{Nothing,Vector{Float64}}}(zeros(2)))
        @testset "$(nameof(f)) $(typeof(slot))" begin
            check_fill(f, slot)
        end
    end
end
