module EndpointPortTypeTests
using ReactiveKernels, DifferentiationInterface, Test
import Distributions, Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: poisson, negative_binomial2

@kernel count_choice(value, code, mu, phi) =
    code == 1 ? poisson(mu).logpdf(value) : negative_binomial2(mu, phi).logpdf(value)
@kernel typed_count_choice(value::Int64, code::Int64, mu::Float64, phi::Float64) =
    code == 1 ? poisson(mu).logpdf(value) : negative_binomial2(mu, phi).logpdf(value)
@kernel reversed_count_choice(value, code, mu, phi) =
    code == 2 ? negative_binomial2(mu, phi).logpdf(value) : poisson(mu).logpdf(value)
@kernel count_plate(values, codes, mu, phi) = begin
    terms = plate(values, codes) do value, code
        code == 1 ? poisson(mu).logpdf(value) : negative_binomial2(mu, phi).logpdf(value)
    end
    total = sum(terms)
    return total
end

reference(value, code, mu, phi) = Distributions.logpdf(
    code == 1 ? Distributions.Poisson(mu) : Distributions.NegativeBinomial(phi, phi / (phi + mu)),
    value)

@testset "count endpoints preserve explicit caller types" begin
    for spec in (count_choice, typed_count_choice, reversed_count_choice)
        @test ReactiveKernels.valtype(spec[:value]) ===
            (spec === typed_count_choice ? Int64 : Real)
        kernel = prepare(spec)
        for value in (-1, 0, 1, 7, 100), code in (1, 2), (mu, phi) in ((0.4, 0.7), (4.0, 2.5))
            @test kernel(value, code, mu, phi) ≈ reference(value, code, mu, phi)
        end
        # A non-positive dispersion belongs only to the unselected NB2 arm.
        @test kernel(3, 1, 2.0, -1.0) ≈ reference(3, 1, 2.0, 1.0)
        bound = prepare(spec; bound = (; value = 3, code = 2))
        @test bound(2.0, 1.5) ≈ reference(3, 2, 2.0, 1.5)
    end
    # The explicit input annotation checks, rather than converts, observations.
    @test_throws MethodError prepare(typed_count_choice)(3.0, 1, 2.0, 1.5)
    @test_throws MethodError prepare(typed_count_choice; bound = (; value = 3.0))
end

@kernel real_reader() = begin
    read(x::Real)::Float64 = log(x)
end
@kernel integer_reader() = begin
    read(x::Integer)::Float64 = log(-x)
end
@kernel selected_reader(x, positive) =
    positive ? real_reader.read(x) : integer_reader.read(x)
@kernel second_real_reader() = begin
    read(x::Real)::Float64 = log(2x)
end
@kernel typed_real_choice(x::Int64, flag::Bool) =
    flag ? real_reader.read(x) : second_real_reader.read(x)
@kernel reversed_typed_real_choice(x::Int64, flag::Bool) =
    flag ? second_real_reader.read(x) : real_reader.read(x)
@kernel wide_real_choice(x::Union{Real,Missing}, flag::Bool) =
    flag ? real_reader.read(x) : 0.0
@kernel typed_local_choice(value, flag::Bool) = begin
    x::Int64 = value
    result = flag ? real_reader.read(x) : second_real_reader.read(x)
    return result
end

@testset "lazy endpoint checks preserve caller declarations" begin
    for (spec, factors) in ((typed_real_choice, (1, 2)),
                            (reversed_typed_real_choice, (2, 1)))
        @test ReactiveKernels.valtype(spec[:x]) === Int64
        kernel = prepare(spec)
        for (flag, factor) in zip((true, false), factors)
            @test kernel(3, flag) ≈ log(3factor)
            @test prepare(spec; bound = (; x = 3))(flag) ≈ log(3factor)
            @test_throws MethodError kernel(3.0, flag)
        end
        @test_throws MethodError prepare(spec; bound = (; x = 3.0))
    end
    # A wider caller remains legal; only the selected endpoint checks Real.
    @test ReactiveKernels.valtype(wide_real_choice[:x]) === Union{Real,Missing}
    wide = prepare(wide_real_choice)
    @test wide(3.0, true) ≈ log(3.0)
    @test wide(missing, false) === 0.0
    @test_throws MethodError wide(missing, true)
    @test prepare(wide_real_choice; bound = (; x = missing, flag = false))() === 0.0
    @test_throws MethodError prepare(wide_real_choice; bound = (; x = missing, flag = true))()
    # An authored local still converts; endpoint inference does not replace it.
    local_kernel = prepare(typed_local_choice)
    @test ReactiveKernels.valtype(typed_local_choice[:x]) === Int64
    @test local_kernel(3.0, true) ≈ log(3)
    @test local_kernel(3.0, false) ≈ log(6)
    @test_throws InexactError local_kernel(3.5, true)
end

# These overlapping unions have a common type even though neither is a subtype
# of the other. The reconciliation must not depend on call order.
@kernel optional_reader() = begin
    read(x::Union{Int64,Nothing})::Int64 = x === nothing ? 0 : x
end
@kernel missing_reader() = begin
    read(x::Union{Int64,Missing})::Int64 = x === missing ? 0 : x
end
@kernel overlapping(x) = optional_reader.read(x) + missing_reader.read(x)
@kernel overlapping_reversed(x) = missing_reader.read(x) + optional_reader.read(x)
@kernel string_reader() = begin
    read(x::AbstractString)::Int64 = length(x)
end

@testset "endpoint constraints intersect without changing lazy evaluation" begin
    @test ReactiveKernels.valtype(selected_reader[:x]) === Integer
    selected = prepare(selected_reader)
    @test selected(2, true) ≈ log(2)
    @test selected(-3, false) ≈ log(3)
    # Inferred port metadata does not add an annotation to the caller's source.
    @test selected(2.5, true) ≈ log(2.5)
    @test_throws MethodError selected(-2.5, false)
    for spec in (overlapping, overlapping_reversed)
        @test ReactiveKernels.valtype(spec[:x]) === Int64
        @test prepare(spec)(4) === 8
    end
    # No value can satisfy both Real and AbstractString at this shared port.
    refused = try
        macroexpand(@__MODULE__, :(@kernel disjoint(x, flag) =
            flag ? real_reader.read(x) : string_reader.read(x)))
        nothing
    catch err
        err
    end
    @test refused isa ArgumentError
    @test occursin("incompatible endpoint types", sprint(showerror, refused))
end

nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1
@testset "count plate lengths and ordinary reverse" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    kernel = prepare(typed_count_choice)
    ad = prepare_ad(kernel, backend, 3, 1, 2.0, 1.5; active = (:mu, :phi))
    for value in (0, 3, 17), code in (1, 2), (mu, phi) in ((0.4, 0.7), (4.0, 2.5))
        # Independent derivatives of the Poisson/NB2 log mass.
        expected_mu = code == 1 ? value / mu - 1 : value / mu - (value + phi) / (mu + phi)
        expected_phi = code == 1 ? 0.0 :
            sum(inv(phi + j) for j in 0:(value - 1); init = 0.0) +
            log(phi / (mu + phi)) + 1 - (value + phi) / (mu + phi)
        @test collect(ad_gradient(ad, value, code, mu, phi)) ≈ [expected_mu, expected_phi] atol = 2e-12
    end
    programs = Any[]
    for n in (0, 3, 17)
        values = [i % 5 for i in 1:n]
        codes = [isodd(i) ? 1 : 2 for i in 1:n]
        originals = (copy(values), copy(codes))
        plate_kernel = prepare(count_plate; exemplars = (values, codes, 2.0, 1.5))
        @test plate_kernel(values, codes, 2.0, 1.5) ≈
            sum(reference(v, c, 2.0, 1.5) for (v, c) in zip(values, codes); init = 0.0)
        @test (values, codes) == originals
        push!(programs, code_expr(plate_kernel))
    end
    @test allequal(nodes.(programs))
end
end
