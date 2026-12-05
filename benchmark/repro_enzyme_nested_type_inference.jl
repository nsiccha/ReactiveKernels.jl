# Backend-only reduction of nested computed-input guard inference (todo 04jz9jo).
# Run with Enzyme and EnzymeCore from the same dogfood checkout:
#   julia --startup-file=no --project=ENV benchmark/repro_enzyme_nested_type_inference.jl
# No ReactiveKernels dependency, activity rules, or runtime-activity mode.
# Runtime tuple lengths are deliberately heterogeneous. The guard computes
# return-type metadata with `Base._return_type`. Enzyme dogfood repairs this as
# `:return_type_results` (snag nested-tuple-gua-ae92b745, dogfood 93fe0bca):
# earlier dogfood raises EnzymeRuntimeActivityError for `ragged_tuples` and
# `empty_tuples`. The script does not require the repair, so it still
# reproduces the failure on an unrepaired build; it prints whether one is loaded.
using Enzyme, Test

@inline function tuple_element(::Type{T}) where {T}
    if T <: Tuple && isconcretetype(T) && fieldcount(T) > 0
        firsttype = fieldtype(T, 1)
        for i in 2:fieldcount(T)
            fieldtype(T, i) === firsttype || return Any
        end
        return firsttype
    end
    Any
end
function return_type_body(N)
    arguments = Any[:(getfield(types, $index)) for index in 1:N]
    bottom = foldr((argument, rest) -> :($argument === Union{} || $rest), arguments; init=false)
    quote
        $bottom && return Union{}
        Base._return_type(f, Core.apply_type(Tuple, $(arguments...)))
    end
end
@inline @generated return_type(f, types::Vararg{Type,N}) where {N} = return_type_body(N)
function inferred_loop(mu, sigma, groups)
    total = 0.0
    for group in groups
        shifted = mu + 0.25
        T = tuple_element(typeof(group))
        centered_type = return_type(-, T, typeof(shifted))
        y_type = return_type(x -> x + 0.25, centered_type, )
        z_type = return_type((y, mu, sigma) -> (y-mu)/sigma, y_type, Float64, Float64)
        if isconcretetype(y_type) && y_type <: Float64
            for y in group
                z = ((y-shifted)+0.25)/sigma
                total += -0.5*log(2*pi)-log(sigma)-0.5*z^2
            end
        else
            for y in group
                v = (y-shifted)+0.25
                v isa Float64 || throw(MethodError(inferred_loop, (v,)))
                z = v/sigma
                total += -0.5*log(2*pi)-log(sigma)-0.5*z^2
            end
        end
    end
    total
end


function reference(mu, sigma, groups)
    n = sum(length, groups; init=0)
    residual = sum(g -> sum(y -> y-mu, g; init=0.0), groups; init=0.0)
    sq = sum(g -> sum(y -> (y-mu)^2, g; init=0.0), groups; init=0.0)
    value = -0.5*n*log(2*pi) - n*log(sigma) - 0.5*sq/sigma^2
    (value, (residual/sigma^2, -n/sigma + sq/sigma^3))
end

println("Julia ", VERSION, " commit=", Base.GIT_VERSION_INFO.commit_short)
println("Enzyme ", pkgversion(Enzyme), " source=", pathof(Enzyme))
println("libEnzyme ", Enzyme.dogfood_libenzyme())
println("return_type_results repair: ", isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:return_type_results))
@assert Enzyme.dogfood_libenzyme().matches
@testset "nested type-inference metadata under ordinary reverse" begin
    cases = (
        :ragged_vectors => [[0.25, 0.9], Float64[], [0.7]],
        :ragged_tuples => Tuple{Vararg{Float64}}[(0.25, 0.9), (), (0.7,)],
        :empty_tuples => Tuple{Vararg{Float64}}[(), ()],
    )
    for (name, groups) in cases
        @testset "$name" begin
            mu, sigma = 0.1, 1.3
            original = deepcopy(groups)
            value, gradient = reference(mu, sigma, groups)
            @test inferred_loop(mu, sigma, groups) ≈ value
            @test groups == original
            result = Enzyme.autodiff(ReverseWithPrimal, inferred_loop, Active,
                                    Active(mu), Active(sigma), Const(groups))
            @test result[2] ≈ value
            @test result[1][1] ≈ gradient[1]
            @test result[1][2] ≈ gradient[2]
            @test groups == original
        end
    end
end
