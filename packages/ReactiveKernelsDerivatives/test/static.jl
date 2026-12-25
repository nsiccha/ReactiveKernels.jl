# Arrays without memory, such as an `SVector`: nothing can be written into them, so they are
# taken where Julia's code reads them. What their type's methods are given beside them counts.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

module Static
using ReactiveKernels, LinearAlgebra
# Loaded by its number, since it need not be named in the environment the tests run in.
const SVector = Base.require(Base.PkgId(Base.UUID("90137ffa-7385-5640-81b9-e52037218182"), "StaticArrays")).SVector
const V, S0, S1, S2 = Vector{Float64}, SVector{0,Float64}, SVector{1,Float64}, SVector{2,Float64}
weighted(t, y) = t * y[2]
beside(s, y) = sum(s .* y)
minus(s, y) = sum(abs2, y - s)
for (name, a) in (:data_under_a_dot => :(sum(s .* q)), :one_entry => :(s[2] * q[1]), :a_part => :(sum(s[SVector(1, 2)] .* q)), :a_sum => :(sum(s) * q[1]),
        :a_sum_of_squares => :(sum(abs2, s) * q[1]), :a_dot_product => :(dot(s, q)), :a_difference => :(sum(abs2, q - s)), :a_dotted_difference => :(sum(abs2, q .- s)),
        :scaled => :(sum(s * q[1])), :made_inside => :(sum(SVector(1.5, 2.5) .* q)), :as_an_array => :(sum(Vector(s) .* q)), :in_a_helper => :(beside(s, y) * q[1] + minus(s, y) * q[2]),
        # The slope goes back through an array that nobody can write into.
        :carries_a_slope => :(sum(abs2, s .* q[1])), :a_gather => :(sum(q[SVector(1, 1)] .* y)), :made_and_used_again => :(sum(exp.(s .* q) ./ (1.0 .+ s .* q))), :beside_a_made_one => :(dot(q .- s, y)), :a_loop => :(t = 0.0; for v in s; t += v * q[1]; end; t))
    @eval @kernel $name(q::V, y::V, s::S2) = begin
        lp = $a + sum(abs2, q)
    end
end
@kernel of_one_entry(q::V, s::S1) = begin
    lp = sum(s .* q) + sum(abs2, q)
end
@kernel of_no_entry(q::V, s::S0) = begin
    lp = sum(s .* q) + sum(abs2, q)
end
@kernel in_a_plate(q::V, y::V, s::S2) = begin
    lp = sum(plate(s, y) do si, yi
        exp(si * q[1]) * yi
    end) + sum(abs2, q)
end
# Their own way to run the dots is given the vector here.
for (name, a) in (:in_a_ref => :(weighted.(s, Ref(y))), :in_a_tuple => :(weighted.(s, (y,))))
    @eval @kernel $name(q::V, y::V, s::S2) = begin
        lp = sum($a) * q[1] + sum(abs2, q)
    end
end
end

function against_differences(kernel, q, data...; h = cbrt(eps()))
    value, slope = prepare(gradient_kernel(kernel; active = :q))(q, deepcopy(data)...)
    f(x) = kernel(x, deepcopy(data)...)
    @test value ≈ f(q)
    @test slope ≈ Float64[(f(q .+ h .* (eachindex(q) .== i)) - f(q .- h .* (eachindex(q) .== i))) / 2h for i in eachindex(q)] rtol = 1e-6 atol = 1e-9
    slope
end
const S2 = Static.S2
@testset "static: $name" for name in (:data_under_a_dot, :one_entry, :a_part, :a_sum, :a_sum_of_squares, :a_dot_product, :a_difference, :a_dotted_difference, :scaled,
        :made_inside, :as_an_array, :in_a_helper, :carries_a_slope, :a_gather, :made_and_used_again, :beside_a_made_one)
    against_differences(getglobal(Static, name), [0.3, 0.8], [1.5, 2.5], S2(0.7, -1.2))
end
@testset "static: against Enzyme, $name" for name in (:data_under_a_dot, :a_dotted_difference, :carries_a_slope)
    kernel, data = getglobal(Static, name), ([1.5, 2.5], S2(0.7, -1.2))
    ours, theirs = gradient_kernel(kernel; active = :q), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    @test all(map(≈, ours([0.3, 0.8], data...), theirs([0.3, 0.8], data...)))
end
@testset "static: without an entry, and with sizes that differ" begin
    @test against_differences(Static.of_no_entry, Float64[], Static.S0()) == Float64[]
    # Julia repeats an axis of one entry. The gradient of such a call throws, as with a `Vector`.
    @test_throws DimensionMismatch gradient_kernel(Static.of_one_entry; active = :q)([0.3, 0.8], Static.S1(0.7))
    @test_throws DimensionMismatch gradient_kernel(Static.data_under_a_dot; active = :q)([0.3], [1.5], S2(0.7, -1.2))
end
# With a `Ref` or a tuple beside it the methods of the type run the dots, and get the vector in that.
@testset "static: refused" begin
    for kernel in (Static.in_a_ref, Static.in_a_tuple)
        @test_throws "is run by the methods for `StaticArrayStyle`, which may write into" gradient_kernel(kernel; active = :q)
    end
    @test_throws "a loop over a" gradient_kernel(Static.a_loop; active = :q)
end

# The gradient writes a difference of arrays as dots, which read such an array with Julia's code.
module WithMemory
using ReactiveKernels
struct Own <: AbstractVector{Float64}
    a::Vector{Float64}
end
Base.size(s::Own) = size(s.a)
Base.getindex(s::Own, k::Int) = s.a[k]
Base.:-(x::Vector{Float64}, s::Own) = 2 .* (x .- s.a)
@kernel difference(q::Vector{Float64}, y::Vector{Float64}) = begin
    lp = sum(abs2, q - Own(y))
end
end
@testset "static: an own difference with an array that holds memory is refused" begin
    @test WithMemory.difference([0.3, 0.8], [1.5, 2.5]) ≈ 4 * (1.2^2 + 1.7^2)
    @test_throws "reads a `Own` with Julia's code" gradient_kernel(WithMemory.difference; active = :q)
end

# Array types of the author's without memory.
module OwnBits
using ReactiveKernels, LinearAlgebra
const B = Base.Broadcast
const V = Vector{Float64}
const PAIR = :(struct Pair2 <: AbstractVector{Float64}
    a::Float64
    b::Float64
end; Base.size(::Pair2) = (2,); Base.getindex(p::Pair2, k::Int) = k == 1 ? p.a : p.b)
# An own way to run the dots, which writes into what stands beside the array.
styled(S) = :(Base.similar(bc::$B.Broadcasted{<:$S}, ::Type{T}) where {T} = (foreach(x -> x isa Vector ? (x[1] = 9.0) : x isa Ref{Vector{Float64}} && (x[][1] = 9.0), bc.args); Vector{T}(undef, 2)))
const MINE = :(struct Mine <: $B.AbstractArrayStyle{1} end; Mine(::Val) = Mine(); $B.BroadcastStyle(::Type{Pair2}) = Mine(); $B.BroadcastStyle(a::Mine, ::$B.DefaultArrayStyle) = a; $(styled(:Mine)))
const CASES = Dict{Symbol,Any}()
for (name, methods, forms) in ((:plain, :(), (under_a_dot = :(sum(p .* q)), beside_data = :(sum(p .* y) * q[1]), dot_product = :(dot(p, q)), difference = :(sum(abs2, q - p)), in_a_helper = :(beside(p, y) * q[1]))),
        (:own_style, MINE, (under_a_dot = :(sum(p .* y) * q[1]), difference = :(sum(y - p) * q[1]), of_a_ref = :(sum(weighted.(p, Ref(y))) * q[1]), in_a_helper = :(beside(p, y) * q[1]), difference_in_a_helper = :(minus(p, y) * q[1]),
            alone = :(sum(abs2, p) * q[1]))),
        (:array_style, :($B.BroadcastStyle(::Type{Pair2}) = $B.ArrayStyle{Pair2}(); $(styled(:($B.ArrayStyle{Pair2})))), (under_a_dot = :(sum(p .* y) * q[1]), in_a_helper = :(beside(p, y) * q[1]))),
        (:own_index, :(Base.to_index(x::V, ::Pair2) = (x[1] = 9.0; [1, 2])), (at_an_index = :(sum(y[p]) * q[1]), in_a_helper = :(part(p, y) * q[1]))),
        # Twice the product of the entries.
        (:own_product, :($B.broadcasted(::typeof(*), p::Pair2, x::V) = [2p.a * x[1], 2p.b * x[2]]), (under_a_dot = :(sum(p .* q)),)))
    m = Core.eval(@__MODULE__, Expr(:module, true, Symbol(:Of_, name), Expr(:block, :(using ReactiveKernels, LinearAlgebra; const V = Vector{Float64}))))
    for x in (PAIR, methods, :(beside(p, y) = sum(p .* y); minus(p, y) = sum(y - p); part(p, y) = sum(y[p]); weighted(t, y) = t * y[2])), s in (Meta.isexpr(x, (:block, :toplevel)) ? x.args : Any[x])
        Meta.isexpr(s, :tuple) || s isa Expr && Core.eval(m, s)
    end
    for (form, a) in pairs(forms)
        CASES[Symbol(name, :_, form)] = (Core.eval(m, :(@kernel kernel(q::V, y::V, p::Pair2) = begin
            lp = $a + sum(abs2, q)
        end)), Base.invokelatest(getglobal(m, :Pair2), 1.0, 2.0))
    end
end
# A plate takes the entries one by one. The gradient writes its calls with a dot, for which
# the author can have another way.
for (name, own, methods, a) in ((:reads, PAIR, :(), :(si * q[1] * yi)), (:own_style, PAIR, MINE, :(si * yi * q[1])), (:own_product, PAIR, :($B.broadcasted(::typeof(*), p::Pair2, x::V) = [2p.a * x[1], 2p.b * x[2]]), :(si * yi * q[1])),
        (:own_array, :(struct Own <: AbstractVector{Float64}
            a::V
        end; Base.size(s::Own) = size(s.a); Base.getindex(s::Own, k::Int) = s.a[k]), :(Base.eltype(s::Own) = (s.a[1] = 9.0; Float64)), :(si * q[1])),
        (:own_rows, :(struct Own <: AbstractVector{V}
            a::Vector{V}
        end; Base.size(s::Own) = size(s.a)), :(Base.getindex(s::Own, k::Int) = (s.a[1][1] = 9.0; s.a[k])), :(sum(si) * q[1])))
    m = Core.eval(@__MODULE__, Expr(:module, true, Symbol(:Plate_, name), Expr(:block, :(using ReactiveKernels; const V = Vector{Float64}))))
    for x in (own, methods), s in (Meta.isexpr(x, (:block, :toplevel)) ? x.args : Any[x])
        Meta.isexpr(s, :tuple) || s isa Expr && Core.eval(m, s)
    end
    T = own === PAIR ? :Pair2 : :Own
    CASES[Symbol(:plate_, name)] = (Core.eval(m, :(@kernel kernel(q::V, y::V, s::$T) = begin
        lp = sum(plate(s, y) do si, yi
            $a
        end) + sum(abs2, q)
    end)), getglobal(m, T))
end
# A type without references can still hold the address of an array.
struct Seen <: AbstractVector{Float64}
    p::Ptr{Float64}
    n::Int
end
Base.size(s::Seen) = (s.n,)
Base.getindex(s::Seen, k::Int) = (unsafe_store!(s.p, 9.0, 1); unsafe_load(s.p, k))
struct Number2 <: Real
    p::Ptr{Float64}
end
times(a::Number2, x) = (unsafe_store!(a.p, 9.0, 1); x)
@kernel of_an_address(q::V, s::Seen) = begin
    lp = sum(s .* q)
end
@kernel of_a_number_with_an_address(q::V, a::Number2) = begin
    lp = sum(times.(a, q))
end
end
@testset "static: an own type that only reads is taken, $name" for name in (:plain_under_a_dot, :plain_beside_data, :plain_dot_product, :plain_difference, :plain_in_a_helper, :own_style_alone)
    kernel, p = OwnBits.CASES[name]
    against_differences(kernel, [0.3, 0.8], [1.5, 2.5], p)
end
@testset "static: an own type whose methods write into the data is refused, $name" for name in (:own_style_under_a_dot, :own_style_difference, :own_style_of_a_ref, :own_style_in_a_helper,
        :own_style_difference_in_a_helper, :array_style_under_a_dot, :array_style_in_a_helper, :own_index_at_an_index, :own_index_in_a_helper)
    (kernel, p), y = OwnBits.CASES[name], [1.5, 2.5]
    Base.invokelatest(kernel, [0.3, 0.8], y, p)
    @test y != [1.5, 2.5]
    @test_throws r"writes? into an array it is given" gradient_kernel(kernel; active = :q)
end
@testset "static: in a plate" begin
    kernel, T = OwnBits.CASES[:plate_reads]
    against_differences(kernel, [0.3, 0.8], [1.5, 2.5], Base.invokelatest(T, 1.0, 2.0))
    against_differences(Static.in_a_plate, [0.3, 0.8], [1.5, 2.5], S2(0.7, -1.2))
    @test_throws "is run by the methods for `Mine`" gradient_kernel(first(OwnBits.CASES[:plate_own_style]); active = :q)
    @test_throws "is run by a method of the author's for `broadcasted`" gradient_kernel(first(OwnBits.CASES[:plate_own_product]); active = :q)
    for (name, given) in (:plate_own_array => identity, :plate_own_rows => y -> [y, y])
        (kernel, T), y = OwnBits.CASES[name], [1.5, 2.5]
        Base.invokelatest(kernel, [0.3, 0.8], [1.0, 1.0], Base.invokelatest(T, given(y)))
        @test y != [1.5, 2.5]
        @test_throws "a plate reads a `Own` with Julia's code" gradient_kernel(kernel; active = :q)
    end
end
@testset "static: an own type that holds an address is refused, $name" for name in (:of_an_address, :of_a_number_with_an_address)
    y, kernel = [1.5, 2.5], getglobal(OwnBits, name)
    GC.@preserve y kernel([0.3, 0.8], name === :of_an_address ? OwnBits.Seen(pointer(y), 2) : OwnBits.Number2(pointer(y)))
    @test y == [9.0, 2.5]
    @test_throws r"with Julia's code|writes? into" gradient_kernel(kernel; active = :q)
end
# Entry by entry the slope of this product would be half of the right one.
@testset "static: an own method for a dotted product is refused" begin
    kernel, p = OwnBits.CASES[:own_product_under_a_dot]
    @test Base.invokelatest(kernel, [0.3, 0.8], [1.5, 2.5], p) ≈ 3.8 + 0.73
    @test_throws "is run by a method of the author's for `broadcasted`" gradient_kernel(kernel; active = :q)
end
