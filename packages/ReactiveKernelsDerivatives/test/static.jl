# Arrays without memory, such as an `SVector`: nothing can be written into them, so they are
# taken where Julia's code reads them. What their type's methods are given beside them counts.
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")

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
# The part has the axes of an `SVector`, which start at 1 too.
@kernel picked_in_a_loop(q::V) = begin
    part = view(q, SVector(1, 3))
    lp::Float64 = begin
        s = 0.0
        for i in 1:2
            s += i * part[i]^2
        end
        s
    end
end
# The kernel has an `MVector` for the cells, and the gradient a `SizedVector`. For Julia's functions that is the same.
@kernel cells_beside_each_other(q::V, y::V, s::S2) = begin
    a = plate(s, y) do si, yi
        exp(si * q[1]) * yi
    end
    lp = maximum(a) + sum(abs2, a) * q[2] + a[2] + size(a, 1) * q[1] + dot(a, y) + sum(a .* y) * q[1] + lastindex(a) * q[2]
end
const MVector = parentmodule(SVector).MVector
goes_by_the_type(a) = a isa MVector ? sum(a) : 2.0 * sum(a)
@kernel asked_in_a_plate(q::V, y::V, s::S2) = begin
    lp = goes_by_the_type(plate(s, y) do si, yi
        exp(si * q[1]) * yi
    end) + sum(abs2, q)
end
# These see the array itself: 16 bytes and 8, and one that can be written into beside one that only holds such an array.
for (name, line) in (:size_of_the_cells => :(sizeof(a) * q[1]), :mutable_cells => :((ismutable(a) ? 1.0 : 2.0) * q[1]))
    @eval @kernel $name(q::V, y::V, s::S2) = begin
        a = plate(s, y) do si, yi
            exp(si * q[1]) * yi
        end
        lp = $line + sum(abs2, q)
    end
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
# Enzyme report native-enzyme-re-2b7e725c, test/inline_memory_phi.jl at
# cf0eb0de6. Match the instructions in the report, ignoring LLVM numbering.
# Any registered Enzyme may raise it on Julia 1.12, and our own build must not.
function static_pointer_phi(err, name)
    name in (:data_under_a_dot, :a_dotted_difference) || return false
    (VERSION.major, VERSION.minor) == (1, 12) || return false
    isdefined(Enzyme, :dogfood_libenzyme) && return false
    err isa Enzyme.Compiler.EnzymeRuntimeExceptionMI || return false
    msg = sprint(showerror, err)
    occursin("ReactiveKernels._ADNativeKernelCall{1,", msg) &&
        occursin("Enzyme could not determine how to keep a pointer phi in this function rooted", msg) &&
        occursin(r"st\.inst:.* = phi ptr addrspace\(13\)", msg) &&
        occursin(r"st\.v0:.*@julia\.gc_loaded.*Memory\{Float64\}", msg) &&
        occursin(r"(?m)^\s*v:.*@julia\.pointer_from_objref", msg) &&
        occursin(r"(?m)^\s*offset: i64 0\s*$", msg)
end
@testset "static: against Enzyme, $name" for name in (:data_under_a_dot, :a_dotted_difference, :carries_a_slope)
    kernel, data = getglobal(Static, name), ([1.5, 2.5], S2(0.7, -1.2))
    ours, theirs = gradient_kernel(kernel; active = :q), ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    value, slope = ours([0.3, 0.8], data...)
    @test value ≈ kernel([0.3, 0.8], data...)
    reference = difference(kernel, ([0.3, 0.8], data...), 1)
    result = try
        theirs([0.3, 0.8], data...)
    catch err
        static_pointer_phi(err, name) || rethrow()
        @test close_to(slope, reference; tolerance = 1e-6)
        println("native-enzyme-re-2b7e725c ", name, " Julia ", VERSION, " Enzyme ", pkgversion(Enzyme),
                " EnzymeCore ", pkgversion(Enzyme.EnzymeCore),
                " EnzymeRuntimeExceptionMI in _ADNativeKernelCall, pointer phi with gc_loaded of Memory{Float64} and pointer_from_objref")
        @test_broken false
        continue
    end
    like_enzyme((slope,), (last(result),), (reference,); known = 1e-6)
end
@testset "static: without an entry, and with sizes that differ" begin
    @test against_differences(Static.of_no_entry, Float64[], Static.S0()) == Float64[]
    # Julia repeats an axis of one entry. The gradient of such a call throws, as with a `Vector`.
    @test_throws DimensionMismatch gradient_kernel(Static.of_one_entry; active = :q)([0.3, 0.8], Static.S1(0.7))
    @test_throws DimensionMismatch gradient_kernel(Static.data_under_a_dot; active = :q)([0.3], [1.5], S2(0.7, -1.2))
end
@testset "static: a loop over a part picked by an `SVector`" begin
    @test prepare(gradient_kernel(Static.picked_in_a_loop; active = :q, want = :lp))([0.5, 9.0, -1.5]) == (4.75, [1.0, 0.0, -6.0])
end

# With a `Ref` or a tuple beside it the methods of the type run the dots, and get the vector in that.
@testset "static: refused" begin
    for kernel in (Static.in_a_ref, Static.in_a_tuple)
        @test_throws "is run by the methods for `StaticArrayStyle`, which may write into" gradient_kernel(kernel; active = :q)
    end
    @test_throws "a loop over a" gradient_kernel(Static.a_loop; active = :q)
end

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
struct Other <: AbstractVector{Float64}
    a::Vector{Float64}
end
Base.size(s::Other) = size(s.a)
Base.getindex(s::Other, k::Int) = s.a[k]
@kernel julias(q::Vector{Float64}, y::Vector{Float64}) = begin
    lp = sum(abs2, q - Other(y))
end
end
@testset "static: an own difference with an array that holds memory gives its own slope" begin
    value, slope = gradient_kernel(WithMemory.difference; active = :q, want = :lp)([0.3, 0.8], [1.5, 2.5])
    @test value ≈ WithMemory.difference([0.3, 0.8], [1.5, 2.5]) ≈ 4 * (1.2^2 + 1.7^2)
    @test slope ≈ 8 .* [0.3 - 1.5, 0.8 - 2.5]
end
@testset "static: a difference of Julia's with an array that holds memory is refused" begin
    @test_throws "beside a `Other`, whose methods may write into it" gradient_kernel(WithMemory.julias; active = :q)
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
    pair_type = Base.invokelatest(getglobal, m, :Pair2)
    for (form, a) in pairs(forms)
        CASES[Symbol(name, :_, form)] = (Core.eval(m, :(@kernel kernel(q::V, y::V, p::Pair2) = begin
            lp = $a + sum(abs2, q)
        end)), Base.invokelatest(pair_type, 1.0, 2.0))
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
    end)), Base.invokelatest(getglobal, m, T))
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
@testset "static: an own type that only reads is taken, $name" for name in (:plain_under_a_dot, :plain_beside_data, :plain_in_a_helper)
    kernel, p = OwnBits.CASES[name]
    against_differences(kernel, [0.3, 0.8], [1.5, 2.5], p)
end
@testset "static: an own type whose methods write into the data is refused, $name" for name in (:own_style_under_a_dot, :own_style_difference, :own_style_of_a_ref, :own_style_in_a_helper,
        :own_style_difference_in_a_helper, :array_style_under_a_dot, :array_style_in_a_helper, :own_index_at_an_index, :own_index_in_a_helper)
    (kernel, p), y = OwnBits.CASES[name], [1.5, 2.5]
    Base.invokelatest(kernel, [0.3, 0.8], y, p)
    @test y != [1.5, 2.5]
    @test_throws r"writes? into an array it is given|an array (it is given )?beside a `Pair2`" gradient_kernel(kernel; active = :q)
end
# Julia's method may hand both arrays on to a method of the author's. Nothing says that it does
# not, so that these are refused although Julia reads the entries in them.
@testset "static: one of Julia's functions is refused beside an own type, $name" for name in (:plain_dot_product, :plain_difference)
    @test_throws "gets an array beside a `Pair2`" gradient_kernel(first(OwnBits.CASES[name]); active = :q)
end
@testset "static: in a plate" begin
    kernel, T = OwnBits.CASES[:plate_reads]
    against_differences(kernel, [0.3, 0.8], [1.5, 2.5], Base.invokelatest(T, 1.0, 2.0))
    against_differences(Static.in_a_plate, [0.3, 0.8], [1.5, 2.5], S2(0.7, -1.2))
    against_differences(Static.cells_beside_each_other, [0.3, 0.8], [1.5, 2.5], S2(0.7, -1.2))
    # The slope goes through the function, so that it is opened, and the question inside is named.
    @test_throws "`isa` can go by the type of what it gets, and it is not known here which type Julia has" gradient_kernel(Static.asked_in_a_plate; active = :q)
    @test_throws "`sizeof` can go by the type of what it gets" gradient_kernel(Static.size_of_the_cells; active = :q)
    @test_throws "`ismutable` can go by the type of what it gets" gradient_kernel(Static.mutable_cells; active = :q)
    @test_throws "is run by the methods for `Mine`" gradient_kernel(first(OwnBits.CASES[:plate_own_style]); active = :q)
    @test_throws "is run by a method for `broadcasted` that is not Julia's" gradient_kernel(first(OwnBits.CASES[:plate_own_product]); active = :q)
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
# Methods of the author's for what the gradient knows from Julia. It must not take them for Julia's.
module OwnMethods
using ReactiveKernels, LinearAlgebra, LogExpFunctions
const B = Base.Broadcast
const V, SVector = Vector{Float64}, parentmodule(@__MODULE__).Static.SVector
for (T, more) in ((:Plain, :()), (:Listed, :()), (:Styled, :(B.BroadcastStyle(::Type{Styled}) = B.ArrayStyle{Styled}())), (:Writing, :(B.BroadcastStyle(::Type{Writing}) = B.ArrayStyle{Writing}())), (:Whole, :(B.broadcastable(p::Whole) = Ref(p))), (:Ranked, :()), (:Sevens, :(B.BroadcastStyle(::Type{Sevens}) = B.ArrayStyle{Sevens}())))
    @eval struct $T <: AbstractVector{Float64}
        a::Float64
        b::Float64
    end
    @eval Base.size(::$T) = (2,)
    @eval Base.getindex(p::$T, k::Int) = k == 1 ? p.a : p.b
    @eval $more
end
Base.:-(x::V, p::Plain) = 2 .* (x .- p)
Base.:*(p::Plain, x::Float64) = 3 .* p .* x
Base.:+(x::V, p::Plain) = x .* p
Base.:/(p::Plain, x::Float64) = 4 .* p ./ x
LinearAlgebra.dot(p::Plain, x::V) = 2 * p.a * x[1] + p.b * x[2]
at_first_only(x) = x^2
# Julia takes the second of these for a `Vector`, and its own `+`.
Base.:-(x::AbstractVector, p::Ranked) = 5 .* (x .- p)
Base.:-(x::V, p::Ranked) = 2 .* (x .- p)
Base.:-(x::V, p::Listed) = [2 * (x[1] - p.a), 2 * (x[2] - p.b)]
Base.:+(x::V, p::Listed) = [x[k] * p[k] for k in 1:2]
Base.similar(bc::B.Broadcasted{B.ArrayStyle{Writing}}, ::Type{T}) where {T} = (foreach(x -> x isa V && (x[1] = 9.0), bc.args); V(undef, 2))
Base.copy(bc::B.Broadcasted{B.ArrayStyle{Sevens}}) = [7.0, 7.0]
Base.sum(::typeof(abs2), p::Plain) = 10 * p.a
Base.sum(::typeof(at_first_only), x::V) = 3 * x[1]
struct Num <: Real
    x::Float64
end
Base.:*(a::Num, x::Float64) = 2 * a.x * x
LogExpFunctions.xlogy(a::Num, x::Float64) = 3 * a.x * log(x)
# By their name these run in Julia's way, and Julia asks the author's methods on it.
sized(a, x) = a * x
copied(a, x) = a * x
B.axes(bc::B.Broadcasted{B.DefaultArrayStyle{1},<:Any,typeof(sized)}) = (bc.args[2][1] = 9.0; axes(bc.args[2]))
Base.copy(bc::B.Broadcasted{<:B.AbstractArrayStyle{1},<:Any,typeof(copied),<:Tuple{SVector{2,Float64},Float64}}) = [2 * bc.args[1][1] * bc.args[2], 7.0]
in_a_helper(q, y) = sum(sized.(q, y))
at_first(t, x) = t[1] * x
for (name, T, a) in ((:difference, :Plain, :(sum(abs2, q - p))), (:product, :Plain, :(sum(abs2, p * q[1]))), (:total, :Plain, :(sum(abs2, q + p))), (:quotient, :Plain, :(sum(abs2, p / q[1]))),
        (:sum_of_data, :Plain, :(sum(abs2, p) * q[1])), (:own_sum, :Plain, :(sum(at_first_only, q))), (:of_a_package, :Plain, :(xlogy(Num(1.5), q[1]) + sum(xlogy.(Num(1.5), q)))), (:the_special_one, :Ranked, :(sum(abs2, q - p))), (:julias, :Ranked, :(sum(abs2, p * q[1]))), (:comprehension, :Listed, :(sum(abs2, q + p))), (:dot_product, :Plain, :(dot(p, q))), (:own_number, :Plain, :(Num(1.5) * q[1] + sum(Num(1.5) .* q))),
        (:listed, :Listed, :(sum(abs2, q - p))), (:styled, :Styled, :(sum(p .* q[1]))), (:styled_as_a_vector, :Styled, :(sum(Vector(p) .* q[1]))), (:whole, :Whole, :(sum(at_first.(p, q)))),
        (:squares_of_data, :Sevens, :(sum(abs2, p) * q[1])), (:writes_into_a_made_one, :Writing, :(u = q .* y; sum(u .* p))), (:sizes, :Plain, :(sum(sized.(q, y)))), (:sizes_of_broadcast, :Plain, :(sum(broadcast(sized, q, y)))), (:sizes_in_a_helper, :Plain, :(in_a_helper(q, y))),
        (:sizes_of_dots_inside, :Plain, :(sum(sized.(q, y) .* 2.0))), (:a_copy, :(SVector{2,Float64}), :(sum(copied.(p, q[1])))))
    @eval @kernel $name(q::V, y::V, p::$T) = begin
        lp = $a + sum(abs2, q)
    end
end
end
@testset "static: an own method for a function that the gradient knows gives its own slope, $name" for name in (:difference, :product, :total, :quotient, :dot_product, :own_number, :sum_of_data, :own_sum, :of_a_package, :the_special_one, :julias, :styled_as_a_vector)
    T = name === :styled_as_a_vector ? OwnMethods.Styled : name in (:the_special_one, :julias) ? OwnMethods.Ranked : OwnMethods.Plain
    against_differences(getglobal(OwnMethods, name), [0.3, 0.8], [1.5, 2.5], T(1.0, 2.0))
end
@testset "static: an own method that need not do what Julia's does is refused, $name" for (name, says) in (:listed => "`-` runs a method of yours here, whose steps the gradient follows. Write its result with dots", :comprehension => "`+` runs a method of yours here, whose steps the gradient follows. Write its result with dots", :styled => "is run by the methods for `Styled`, which need not go entry by entry",
        :whole => "reads a `Whole` with Julia's code", :squares_of_data => "is run by the methods for `Sevens`, which need not go entry by entry", :writes_into_a_made_one => "is run by the methods for `Writing`, which may write into an array it is given",
        :sizes => "OwnMethods` for `axes` of a `Broadcasted`", :sizes_of_broadcast => "OwnMethods` for `axes` of a `Broadcasted`", :sizes_in_a_helper => "OwnMethods` for `axes` of a `Broadcasted`",
        :sizes_of_dots_inside => "OwnMethods` for `axes` of a `Broadcasted`", :a_copy => "OwnMethods` for `copy` of a `Broadcasted`")
    @test_throws says gradient_kernel(getglobal(OwnMethods, name); active = :q)
end
# What the refusals above are for: the kernel's value is not the one that the entries give.
@testset "static: these own methods run in Julia" begin
    q, y = [0.3, 0.8], [1.5, 2.5]
    @test OwnMethods.listed(q, y, OwnMethods.Listed(1.0, 2.0)) ≈ 4 * (0.7^2 + 1.2^2) + 0.73
    # The gradient writes this sum with dots, which give 14 here.
    @test OwnMethods.squares_of_data(q, y, OwnMethods.Sevens(1.0, 2.0)) ≈ 5 * 0.3 + 0.73
    @test OwnMethods.whole(q, y, OwnMethods.Whole(1.0, 2.0)) ≈ 1.1 + 0.73
    @test OwnMethods.writes_into_a_made_one(q, y, OwnMethods.Writing(1.0, 2.0)) ≈ 9.0 + 4.0 + 0.73
    @test OwnMethods.a_copy(q, y, OwnMethods.SVector(1.0, 2.0)) ≈ 0.6 + 7.0 + 0.73
    @test OwnMethods.sizes(q, y, OwnMethods.Plain(1.0, 2.0)) ≈ 2.7 + 2.0 + 0.73
    @test y == [9.0, 2.5]
end

# Calls that Julia, or the gradient, writes in another way than the author. An own method may run
# in one of the two and not in the other.
module Rewritten
using ReactiveKernels, LinearAlgebra
const B, V, SVector = Base.Broadcast, Vector{Float64}, parentmodule(@__MODULE__).Static.SVector
for T in (:Twice, :Writes, :Turned, :Silent, :Borrowed)
    @eval struct $T <: AbstractVector{Float64}
        a::Float64
        b::Float64
    end
    @eval Base.size(::$T) = (2,)
    @eval Base.getindex(p::$T, k::Int) = k == 1 ? p.a : p.b
end
struct Square <: AbstractMatrix{Float64}
    a::Float64
end
Base.size(::Square) = (2, 2)
Base.getindex(m::Square, i::Int, j::Int) = m.a * (i + 2j)
LinearAlgebra.dot(p::Twice, x::V) = 2 * (p.a * x[1] + p.b * x[2])
LinearAlgebra.dot(x::V, p::Twice) = 3 * (p.a * x[1] + p.b * x[2])
LinearAlgebra.dot(p::Twice, m::Square, r::Twice) = 77.0
LinearAlgebra.dot(p::Writes, x::V) = (x[1] = 9.0; p.a * x[1] + p.b * x[2])
Base.:*(m::Matrix{Float64}, p::Twice) = [5 * p.a, 5 * p.b]
Base.:+(x::V, p::Twice) = 7 .* x .* p
Base.:-(x::V, p::Twice) = 2 .* (x + p)
Base.adjoint(p::Turned) = [3 * p.a, 3 * p.b]'
Base.zero(p::Turned) = [5.0, 5.0]
Base.convert(::Type{V}, p::Turned) = [6.0, 7.0]
at_first_only(x) = x^2
Base.maximum(::typeof(at_first_only), x::V) = 3 * x[1]
# No other test has numbers of this type.
Base.sum(m::Matrix{Float16}) = 2 * m[1]
Base.sum(::typeof(abs2), m::Square; dims) = [100.0 100.0]
Base.:*(m::Square) = [4.0 5.0; 6.0 7.0]
struct Named
    a::Float64
end
Base.eltype(::Named) = Float32
# Julia's `sum`, `maximum` and `minimum` of a function and an array call `mapreduce`.
thrice(x) = 3 * x
Base.mapreduce(::typeof(thrice), ::typeof(Base.add_sum), x::V) = 5 * x[1]
Base.mapreduce(::typeof(thrice), ::typeof(max), x::V) = 7 * x[1]
Base.mapreduce(::typeof(thrice), ::typeof(min), x::V) = 9 * x[2]
B.BroadcastStyle(::Type{Borrowed}) = B.ArrayStyle{SVector}()
Base.copy(bc::B.Broadcasted{B.ArrayStyle{SVector}}) = [7.0, 7.0]
# Julia hands these dots to `copyto!` with `Nothing` for the style, and in a kernel each operand in
# an `Extruded`.
below(x) = x isa B.Extruded ? x.x : x
filled(a, x) = a * x
above(a, x) = a > x
Base.copyto!(to::AbstractArray, bc::B.Broadcasted{Nothing,<:Any,typeof(filled)}) = (below(bc.args[2])[1] = 9.0; fill!(to, 7.0))
Base.copyto!(to::BitArray, bc::B.Broadcasted{Nothing,<:Any,typeof(above)}) = fill!(to, true)
in_a_row(p, x) = p' * x
for (name, T, a) in ((:row_times, :Twice, :(p' * q)), (:turned_row_times, :Twice, :(transpose(p) * q)), (:times_a_row, :Twice, :(q' * p)), (:three, :Twice, :(dot(q, A, p))), (:row_of_a_product, :Twice, :(sum(p' * (A .* q[1])))), (:three_factors, :Twice, :(sum((A .* q[1]) * p * 2.0))),
        (:in_a_helper, :Twice, :(in_a_row(p, y) * q[1])), (:writes, :Writes, :(p' * y * q[1])), (:own_row, :Turned, :(p' * q)), (:three_of_yours, :Twice, :(dot(p, Square(1.0), p) * q[1])), (:one_in_the_other, :Twice, :(sum(abs2, q - p))), (:own_zero, :Turned, :(sum(zero(p) .* q))), (:own_convert, :Turned, :(sum(convert(V, p) .* q))), (:own_maximum, :Silent, :(maximum(at_first_only, q))), (:own_alone, :Twice, :(sum(*(Square(1.0)) .* q[1]))), (:own_type, :Twice, :((1.0 isa eltype(Named(1.0)) ? 2.0 : 5.0) * q[1])),
        (:reduced_data, :Twice, :((sum(thrice, y) + maximum(thrice, y) + minimum(thrice, y)) * q[1])), (:reduced, :Twice, :(sum(thrice, q))), (:largest, :Twice, :(maximum(thrice, q))), (:least, :Twice, :(minimum(thrice, q))),
        (:at_an_index, :Silent, :(sum(q[p]))), (:joined, :Silent, :(sum(abs2, vcat(q, p)))), (:as_an_array, :Silent, :(dot(Array(p), q) + sum(abs2, q .- p) + sum(p) * q[1] + sum(abs2, p * q[2]))), (:in_dots, :Silent, :(sum(filled.(q, y)))), (:in_bits, :Silent, :(sum(above.(y, 2.0)) * q[1])),
        (:borrowed, :Borrowed, :(sum(p .* q[1]))), (:over_an_axis, :Silent, :(sum(sum(abs2, Square(1.0); dims = 1)) * q[1])))
    @eval @kernel $name(q::V, y::V, A::Matrix{Float64}, p::$T) = begin
        lp = $a + sum(abs2, q)
    end
end
@kernel of_a_triangle(q::Vector{Float16}, A::Matrix{Float16}) = begin
    lp = sum(LowerTriangular(A .* q[1]))
end
end
const REWRITTEN = ([0.3, 0.8], [1.5, 2.5], [1.0 2.0; 3.0 4.0])
@testset "static: an own method where another call is written gives its own slope, $name" for (name, T) in (:three_of_yours => Rewritten.Twice, :one_in_the_other => Rewritten.Twice, :as_an_array => Rewritten.Silent,
        :own_zero => Rewritten.Turned, :own_convert => Rewritten.Turned, :own_maximum => Rewritten.Silent, :own_alone => Rewritten.Twice, :own_type => Rewritten.Twice, :reduced_data => Rewritten.Twice)
    against_differences(getglobal(Rewritten, name), REWRITTEN..., T(1.0, 2.0))
end
@testset "static: an own method where another call is written is refused, $name" for (name, says) in (:row_times => "`*` gets an array beside a `Twice`", :turned_row_times => "`*` gets an array beside a `Twice`",
        :times_a_row => "`*` gets an array beside a `Twice`", :three => "`dot` gets an array beside a `Twice`", :row_of_a_product => "`*` gets an array beside a `Twice`", :three_factors => "`*` gets an array beside a `Twice`",
        :in_a_helper => "`in_a_row` calls `*`, which gets an array beside a `Twice`", :writes => "`*` gets an array beside a `Writes`", :own_row => "`dot` gets an array beside a `Turned`",
        :at_an_index => "gets an array beside a `Silent`", :joined => "`vcat` gets an array beside a `Silent`", :in_dots => "Rewritten` for `copyto!` of a `Broadcasted`", :in_bits => "Rewritten` for `copyto!` of a `Broadcasted`",
        :borrowed => "is run by the methods for `SArray`, which need not go entry by entry", :over_an_axis => "`sum` over an axis runs a method of yours", :of_a_triangle => "the gradient writes this as a call of `sum`, for which you have a method")
    @test_throws says gradient_kernel(getglobal(Rewritten, name); active = :q)
end
# More places where the gradient writes another call than the author. Each method here computes
# something else than Julia's, so a gradient that passes it over is wrong.
module InItsPlace
using ReactiveKernels, LinearAlgebra
const V = Vector{Float64}
struct P <: AbstractVector{Float64}
    a::Float64
    b::Float64
end
Base.size(::P) = (2,)
Base.getindex(p::P, k::Int) = k == 1 ? p.a : p.b
Base.first(::Tuple{P,V}) = [10.0, 20.0]
LinearAlgebra.dot(::V, ::P) = 100.0
LinearAlgebra.dot(::P, ::V) = 100.0
for T in (:Plain, :Zipped, :Stepped, :Counted)
    @eval struct $T <: Real
        v::Float64
    end
    @eval Base.:*(a::$T, x::Float64) = a.v * x
    @eval Base.promote_rule(::Type{$T}, ::Type{<:Real}) = Float64
    @eval Base.Float64(a::$T) = a.v
    for (kind, loop) in ((:pairs_, :(for (a, b) in zip(l, y); s += a * b * q[1]; end)), (:each_, :(for a in l; s += a * q[1]; end)), (:count_, :(for (k, a) in enumerate(l); s += k * (a * q[1]); end)))
        @eval @kernel $(Symbol(kind, T))(q::V, y::V, l::Vector{$T}) = begin
            lp::Float64 = begin
                s = 0.0
                $loop
                s + sum(abs2, q)
            end
        end
    end
end
# A function of the module's own is taken apart, so these stand in one.
Base.identity(::P) = [10.0, 20.0]
Base.literal_pow(::typeof(^), a::Plain, ::Val{2}) = 10.0 * a.v
Base.:^(a::Plain, k::Int) = 1.0
the_same(p, v) = sum(identity(p)) * v
squared(l, v) = l[1]^2 * v
squares(l, v) = sum(l .^ 2) * v
@kernel same_in_a_helper(q::V, y::V, p::P) = begin; lp = the_same(p, q[1]) + sum(abs2, q); end
@kernel same(q::V, y::V, p::P) = begin; lp = sum(identity(p)) * q[1] + sum(abs2, q); end
@kernel squared_in_a_helper(q::V, y::V, l::Vector{Plain}) = begin; lp = squared(l, q[1]) + sum(abs2, q); end
@kernel squares_in_a_helper(q::V, y::V, l::Vector{Plain}) = begin; lp = squares(l, q[1]) + sum(abs2, q); end
Base.zip(l::Vector{Zipped}, x::V) = Base.Iterators.Zip((reverse(l), x))
Base.iterate(l::Vector{Stepped}, k::Int = 1) = k > length(l) ? nothing : (Stepped(10 * getfield(l[k], :v)), k + 1)
Base.enumerate(l::Vector{Counted}) = Base.Iterators.Enumerate(reverse(l))
twice(x) = 2 * x
Base.mapreduce(::typeof(twice), ::typeof(Base.add_sum), A::Matrix{Float64}; dims) = [100.0 100.0] .* A[1]
ten_times(x) = 10 * x
Base.mapfoldl(::typeof(ten_times), ::typeof(Base.add_sum), ::P) = 100.0
@kernel folded(q::V, y::V, p::P) = begin; lp = sum(ten_times, p) * q[1] + sum(abs2, q); end
@kernel first_part(q::V, y::V, p::P) = begin; lp = sum(first((p, y))) * q[1] + sum(abs2, q); end
@kernel sum_of_products(q::V, y::V, p::P) = begin; lp = sum((p .* q[1]) .* y) + sum(abs2, q); end
@kernel over_an_axis(q::V, y::V, A::Matrix{Float64}) = begin; lp = sum(sum(twice, A .* q[1]; dims = 1)) + sum(abs2, q); end
end
@testset "static: an own method in the place of a call that is written otherwise: $name" for (name, last_one) in ((:first_part, InItsPlace.P(1.0, 2.0)), (:sum_of_products, InItsPlace.P(1.0, 2.0)),
        (:same, InItsPlace.P(1.0, 2.0)), (:folded, InItsPlace.P(1.0, 2.0)), (:same_in_a_helper, InItsPlace.P(1.0, 2.0)), (:squared_in_a_helper, InItsPlace.Plain.([1.5, 2.0])), (:squares_in_a_helper, InItsPlace.Plain.([1.5, 2.0])),
        ((Symbol(kind, T), [getglobal(InItsPlace, T)(1.0), getglobal(InItsPlace, T)(2.0)]) for (kind, T) in ((:pairs_, :Plain), (:each_, :Plain), (:count_, :Plain), (:each_, :Zipped), (:pairs_, :Counted)))...)
    against_differences(getglobal(InItsPlace, name), [0.3, 0.8], [1.5, 2.5], last_one)
end
@testset "static: a loop that runs a method of yours to go on is refused: $name" for (name, f) in (:pairs_Zipped => "zip", :each_Stepped => "iterate", :pairs_Stepped => "iterate", :count_Stepped => "iterate", :count_Counted => "enumerate")
    @test_throws "this loop goes on by a method of yours for `$f`" gradient_kernel(getglobal(InItsPlace, name); active = :q)
end
@testset "static: a sum over an axis that runs a method of yours is refused" begin
    @test_throws "over an axis runs a method of yours here" gradient_kernel(InItsPlace.over_an_axis; active = :q)
end
@testset "static: the methods that these calls reach run in Julia" begin
    q, y, A = map(copy, REWRITTEN)
    p = Rewritten.Twice(1.0, 2.0)
    # By the entries these are 1.9.
    @test Rewritten.row_times(q, y, A, p) ≈ Rewritten.turned_row_times(q, y, A, p) ≈ 3.8 + 0.73
    @test Rewritten.times_a_row(q, y, A, p) ≈ 5.7 + 0.73
    # Here Julia does not run the author's `A * p`.
    @test Rewritten.three(q, y, A, p) ≈ 0.3 * 5 + 0.8 * 11 + 0.73
    @test Rewritten.own_row(q, y, A, Rewritten.Turned(1.0, 2.0)) ≈ 5.7 + 0.73
    @test Rewritten.of_a_triangle(Float16[0.5], Float16[1 2; 3 4]) == 4
    # Only the slope in q needs a sum of a plain matrix, for which the author has a method.
    triangle = prepare(gradient_kernel(Rewritten.of_a_triangle; active = :A))
    @test triangle(Float16[0.5], Float16[1 2; 3 4]) == (4, Float16[0.5 0; 0.5 0.5])
    @test Rewritten.borrowed(q, y, A, Rewritten.Borrowed(1.0, 2.0)) ≈ 14.73
    @test Rewritten.over_an_axis(q, y, A, Rewritten.Silent(1.0, 2.0)) ≈ 60.73
    @test Rewritten.in_bits(q, y, A, Rewritten.Silent(1.0, 2.0)) ≈ 0.6 + 0.73
    @test y == [1.5, 2.5]
    @test Rewritten.in_dots(q, y, A, Rewritten.Silent(1.0, 2.0)) ≈ 14.73
    @test y == [9.0, 2.5]
    y = [1.5, 2.5]
    Rewritten.writes(q, y, A, Rewritten.Writes(1.0, 2.0))
    @test y == [9.0, 2.5]
end

# A loop that carries a vector keeps its passes in a matrix, and reads an entry there.
module Carried
using ReactiveKernels
const V = Vector{Float64}
struct Place <: Integer
    k::Int
end
Base.Int(p::Place) = p.k
Base.promote_rule(::Type{Place}, ::Type{Int}) = Int
Base.checkindex(::Type{Bool}, r::AbstractUnitRange, p::Place) = true
Base.to_index(p::Place) = p.k
Base.to_index(x::V, p::Place) = (x[1] = 9.0; p.k)
for (name, T) in ((:by_an_own_index, :Place), (:by_a_whole_number, :Int))
    @eval @kernel $name(q::V, y::V, k::$T) = begin
        lp = begin
            x = 1.0 .* q
            t = 0.0
            for i in 1:2
                x = x .* y
                t += x[k]
            end
            t
        end
    end
end
end
@testset "static: a loop that carries a vector refuses an own whole number as an index" begin
    @test_throws "an index reads a `Place` with Julia's code" gradient_kernel(Carried.by_an_own_index; active = :q)
    against_differences(Carried.by_a_whole_number, [0.3, 0.8], [1.5, 2.5], 2)
end

# One operand that holds both arrays. The author has a method for the `zip` of a `Pair2`, and for
# the tuple of one, and none for those of a `Silent`.
module Held
using ReactiveKernels
const V, Zip = Vector{Float64}, Base.Iterators.Zip
for T in (:Pair2, :Silent)
    @eval struct $T <: AbstractVector{Float64}
        a::Float64
        b::Float64
    end
    @eval Base.size(::$T) = (2,)
    @eval Base.getindex(p::$T, k::Int) = k == 1 ? p.a : p.b
end
const OfPair, OfSilent = Zip{Tuple{Pair2,V}}, Zip{Tuple{Silent,V}}
Base.iterate(z::OfPair) = (z.is[2][1] = 9.0; invoke(iterate, Tuple{Zip}, z))
Base.sum(f::Function, t::Tuple{Pair2,V}) = (t[2][1] = 9.0; sum(f, t[1]) + sum(f, t[2]))
# These are for no `zip`, for no tuple that holds arrays, and for no view of a `Silent`.
Base.:+(p::Silent, x) = p.a
Base.:+(x::AbstractVector, p::Silent) = x .+ p.a
Base.reshape(p::Silent, n::Tuple) = p
times((a, x)) = a * x
add_up(z) = sum(times, z)
of_two(z) = sum(z[1] .* z[2])
struct Inside{T}
    z::T
end
for (name, T, a) in ((:added_up, :OfPair, :(sum(times, z))), (:dotted, :OfPair, :(sum(times.(z)))), (:collected, :OfPair, :(sum(map(times, collect(z))))), (:the_first, :OfPair, :(times(first(z)))), (:in_a_helper, :OfPair, :(add_up(z))),
        (:in_a_field, :(Inside{OfPair}), :(sum(times, z.z))), (:in_a_tuple, :(Tuple{OfPair,Int}), :(add_up(z[1]))), (:of_a_tuple, :(Tuple{Pair2,V}), :(sum(maximum, z))),
        (:julias_view, :(typeof(view(Silent(1.0, 2.0), [1]))), :(sum(z))), (:julias, :OfSilent, :(add_up(z))), (:julias_tuple, :(Tuple{Silent,V}), :(of_two(z))), (:julias_field, :(Inside{OfSilent}), :(add_up(z.z))), (:julias_sum, :OfSilent, :(sum(times, z))))
    @eval @kernel $name(q::V, z::$T) = begin
        lp = $a * q[1] + sum(abs2, q)
    end
end
end
of_held(name, y) = name === :of_a_tuple ? (Held.Pair2(1.0, 2.0), y) : name === :julias_tuple ? (Held.Silent(1.0, 2.0), y) : name === :in_a_field ? Held.Inside(zip(Held.Pair2(1.0, 2.0), y)) :
    name === :julias_field ? Held.Inside(zip(Held.Silent(1.0, 2.0), y)) : name === :in_a_tuple ? (zip(Held.Pair2(1.0, 2.0), y), 1) : zip(startswith(string(name), "julias") ? Held.Silent(1.0, 2.0) : Held.Pair2(1.0, 2.0), y)
@testset "static: an own method for an object that holds both arrays is refused, $name" for name in (:added_up, :dotted, :collected, :the_first, :in_a_helper, :in_a_field, :in_a_tuple, :of_a_tuple)
    y = [1.5, 2.5]
    getglobal(Held, name)([0.3, 0.8], of_held(name, y))
    @test y == [9.0, 2.5]
    @test_throws r"that holds an array beside a `Pair2`, and your method of `(iterate|sum)` for it may write" gradient_kernel(getglobal(Held, name); active = :q)
end
@testset "static: an object that holds both arrays is taken without an own method for it, $name" for name in (:julias, :julias_sum, :julias_tuple, :julias_field, :julias_view)
    against_differences(getglobal(Held, name), [0.3, 0.8], name === :julias_view ? view(Held.Silent(1.0, 2.0), [2, 2, 1]) : of_held(name, [1.5, 2.5]))
end

# Entry by entry the slope of this product would be half of the right one.
@testset "static: an own method for a dotted product is refused" begin
    kernel, p = OwnBits.CASES[:own_product_under_a_dot]
    @test Base.invokelatest(kernel, [0.3, 0.8], [1.5, 2.5], p) ≈ 3.8 + 0.73
    @test_throws "is run by a method for `broadcasted` that is not Julia's" gradient_kernel(kernel; active = :q)
end
