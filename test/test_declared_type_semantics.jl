using ReactiveKernels, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: lognormal

@kernel _decl_unused(x::Float64, ignored::Float64) = begin
    y = x + 1
    return y
end
@kernel _decl_default(x::Float64 = 1.0; scale::Float64 = 2.0) = begin
    y = x * scale
    return y
end
@kernel _decl_local(x) = begin
    y::Float64 = x
    z = (y, typeof(y))
    return z
end
@kernel _decl_array(x) = begin
    y::Vector{Float64} = x
    return y
end
@kernel _decl_child(x::Real, ignored::Float64) = begin
    y = x + 1
    return y
end
@kernel _decl_parent(x, ignored) = begin
    y = _decl_child(x, ignored)
    return y
end
@kernel _decl_identity(x::Float64) = x
@kernel _decl_identity_parent(x) = _decl_identity(x)
@kernel _decl_constant(x::Float64) = 3
@kernel _decl_constant_parent(x) = _decl_constant(x)
@kernel _decl_computed_parent(x) = begin
    internal = x + 1
    y = _decl_identity(internal)
    return y
end
const _DECL_DEFAULT_CALLS = Ref(0)
_decl_default_value() = (_DECL_DEFAULT_CALLS[] += 1; 2.0)
@kernel _decl_order(x::Float64, y::Float64 = _decl_default_value()) = x + y

@testset "authored declarations preserve Julia argument and assignment semantics" begin
    @test _decl_unused(1.0, 2.0) == 2.0
    @test_throws MethodError _decl_unused(1, 2.0)
    @test_throws MethodError _decl_unused(1.0, 2)
    @test_throws MethodError prepare(_decl_unused)(1.0, 2)
    @test_throws MethodError prepare(_decl_unused; bound = (; ignored = 2))
    @test prepare(_decl_unused; bound = (; ignored = 2.0))(1.0) == 2.0
    defaults = prepare(_decl_default)
    @test defaults() == 2.0
    @test defaults(3.0; scale = 4.0) == 12.0
    @test_throws MethodError defaults(3)
    @test_throws TypeError defaults(; scale = 4)
    @test _decl_local(2) === (2.0, Float64)
    a = [1, 2]
    b = _decl_array(a)
    @test b == [1.0, 2.0] && b isa Vector{Float64} && b !== a
    @test _decl_parent(2, 3.0) == 3
    @test_throws MethodError _decl_parent(2, 3)
    @test _decl_identity_parent(2.0) == 2.0
    @test_throws MethodError _decl_identity_parent(2)
    @test _decl_constant_parent(2.0) == 3
    @test_throws MethodError _decl_constant_parent(2)
    @test_throws MethodError _decl_computed_parent(2)
    @test _decl_computed_parent(2.0) == 3.0
    _DECL_DEFAULT_CALLS[] = 0
    @test_throws MethodError _decl_order(1)
    @test _DECL_DEFAULT_CALLS[] == 0
    @test _decl_order(1.0) == 3.0
    @test _DECL_DEFAULT_CALLS[] == 1
    error = try _decl_unused(1.0, 2); nothing catch err; err end
    @test occursin("ignored", sprint(showerror, error))
    renamed = ReactiveKernels.rename(_decl_local, :x => :input, :z => :output)
    @test prepare(renamed)(3) === (3.0, Float64)
    g = Graph()
    x = value!(g, :metadata_only, Float64)
    @test prepare(g; have = (x,), want = (x,))(2) === 2
end

@kernel _decl_alternative(x) = begin
    y = _decl_identity(x)
    @recipe (cost = 0) y = 7
    return y
end
const _DECL_ARGUMENT_CALLS = Ref(0)
const _DECL_BODY_CALLS = Ref(0)
_decl_argument(x) = (_DECL_ARGUMENT_CALLS[] += 1; x)
_decl_body() = (_DECL_BODY_CALLS[] += 1; error("typed child body"))
@kernel _decl_throwing_child(x::Float64) = _decl_body()
@kernel _decl_ordered_parent(x) = begin
    argument = _decl_argument(x)
    y = _decl_throwing_child(argument)
    return y
end
@testset "typed child checks follow selected invocation and argument order" begin
    @test _decl_alternative(2) == 7
    @test _decl_alternative(2.0) == 7
    _DECL_ARGUMENT_CALLS[] = 0
    _DECL_BODY_CALLS[] = 0
    @test_throws MethodError _decl_ordered_parent(2)
    @test _DECL_ARGUMENT_CALLS[] == 1
    @test _DECL_BODY_CALLS[] == 0
    @test_throws ErrorException _decl_ordered_parent(2.0)
    @test _DECL_ARGUMENT_CALLS[] == 2
    @test _DECL_BODY_CALLS[] == 1
end

@kernel _decl_fragment_local(x) = begin
    mid::Float64 = x
    return mid
end
@kernel _decl_fragment_reader(mid::Float64) = begin
    out = mid + 1
    return out
end
_decl_native_defaults(x::Float64 = 1, y = error("later default")) = x + y
@kernel _decl_bad_defaults(x::Float64 = 1, y = error("later default")) = x + y
_decl_native_keywords(; x::Float64 = 1, y = error("later keyword")) = x + y
@kernel _decl_bad_keywords(; x::Float64 = 1, y = error("later keyword")) = x + y
_decl_exception_type(f) = try f(); Nothing catch err; typeof(err) end
@testset "composition and default evaluation preserve source semantics" begin
    for fragments in ((_decl_fragment_reader, _decl_fragment_local),
                      (_decl_fragment_local, _decl_fragment_reader))
        combined = compose(fragments...)
        @test prepare(combined; have = :x, want = :out)(2) === 3.0
        @test_throws MethodError prepare(combined; have = :mid, want = :out)(2)
    end
    @test _decl_exception_type(prepare(_decl_bad_defaults)) ==
          _decl_exception_type(_decl_native_defaults)
    @test _decl_exception_type(prepare(_decl_bad_keywords)) ==
          _decl_exception_type(_decl_native_keywords)
end

@kernel _decl_arithmetic_child(x::Float64) = x + 1
@kernel _decl_cost_alternative(x) = begin
    y = _decl_arithmetic_child(x)
    @recipe (cost = 1.5) y = 9
    return y
end
@testset "argument guards preserve authored planning costs" begin
    @test _decl_cost_alternative(2.0) == 3.0
    @test plan(_decl_cost_alternative).cost == 1.0
    @test_throws MethodError _decl_cost_alternative(2)
end

module DeclaredCustomConversionTest
using ReactiveKernels, Test
struct Payload
    value::Int
end
Base.convert(::Type{Payload}, x::Payload) = Payload(x.value + 1)
function native(x::Payload)
    y::Payload = x
    y.value
end
@kernel lowered(x::Payload) = begin
    y::Payload = x
    result = y.value
    return result
end
@testset "typed locals preserve caller-owned conversion semantics" begin
    @test prepare(lowered)(Payload(4)) == native(Payload(4))
end
end

# A caller port declared wider than an object endpoint's typed argument
# (`s::Union{Float64,Missing}` read as `lognormal`'s `scale::Float64`) keeps
# its declaration. The spliced call checks the value when it runs, as Julia's
# call would; it used to be refused as a redeclaration of `s`.
@kernel _decl_wide_endpoint(x::Float64, s::Union{Float64,Missing}) = begin
    lp = lognormal(0.0, s).logpdf(x)
    return lp
end

@testset "a declared port passed to a typed endpoint argument keeps its declaration" begin
    @test ReactiveKernels.valtype(_decl_wide_endpoint[:s]) == Union{Float64,Missing}
    kernel = prepare(_decl_wide_endpoint)
    @test kernel(1.3, 0.5) ≈ -log(1.3) - log(0.5) - log(2π) / 2 - log(1.3)^2 / (2 * 0.5^2)
    @test_throws MethodError kernel(1.3, missing)
end

# A declaration no value of the argument's type satisfies could only fail when
# the call runs, so it is refused when the kernel is defined, naming the port
# and both types (`test_kernel_objects.jl` "constructed endpoint diagnostics").
@testset "a declared port disjoint from a typed endpoint argument is refused" begin
    refused = try
        @eval @kernel _decl_disjoint_endpoint(x::Float64, s::String) = begin
            lp = lognormal(0.0, s).logpdf(x)
            return lp
        end
        nothing
    catch error
        error
    end
    @test refused isa ArgumentError
    @test occursin("kernel port :s is declared String", sprint(showerror, refused))
    @test occursin("of type Float64", sprint(showerror, refused))
end
