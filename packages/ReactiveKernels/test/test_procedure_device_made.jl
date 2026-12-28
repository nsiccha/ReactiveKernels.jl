module ProcedureDeviceMadeTests

# Arrays that a kernel makes out of numbers alone. In the device form they stand
# in the arena as well: the values are native Julia's and nothing is allocated.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test

@kernel literal(a::Float64, n::Int) = begin
    v = [a, n]
    w = Float64[a, n, 3] .+ [1.0, 2.0, a]
    out = sum(v) .* w
end
# The calls that `[a, n]` and `Float64[a, n, 3]` are, as generated code writes them.
@kernel literal_calls(a::Float64, n::Int) = begin
    v = Base.vect(a, n)
    w = getindex(Float64, a, n, 3) .+ Base.vect(1.0, 2.0, a)
    out = sum(v) .* w .+ sum(sum, plate(1:n) do i; Base.vect(a, i); end)
end
@kernel filled(a::Float64, n::Int) = begin
    v = zeros(n) .+ fill(a, n) .+ ones(n)
    at = fill(2, n)
    out = v .* at .+ sum(zeros(n, 2) .+ a)
end
@kernel matrices(a::Float64, n::Int) = begin
    m = [a n; -n 2a; 0 1]
    row = [a n]
    out = vcat(m * [1.0, a], vec(row), vcat(a, 1))
end
@kernel joined(a::Float64, n::Int) = begin
    v = exp.(a .* (1:n))
    out = vcat(1, v, a, v)
end
# A name that means something else at its place.
@kernel shadowed(a::Float64, n::Int) = begin
    out = let fill = (value, times) -> value * times, x = [a, 1.0]
        x .* fill(a, n)
    end
end
@kernel shadowed_calls(a::Float64, n::Int) = begin
    out = let vect = (value, times) -> value * times, Float64 = [a, 1.0, 2.0]
        [a, 1.0] .* vect(a, n) .+ getindex(Float64, 2)
    end
end
@kernel sized(a::Float64, n::Int) = begin
    out = zeros(n) .+ a
end
method(name, kernel) = Procedure(name; inputs = [:a => Float64, :n => Int], outputs = (:out,),
    body = [Call(:out, KernelCallee(kernel; want = :out), (:a, :n))])
@noinline bytes_with(f::F, inputs) where {F} = @allocated f(inputs...)

@testset "arrays made from numbers: $name" for (name, kernel) in
        ((:literal, literal), (:literal_calls, literal_calls), (:filled, filled), (:matrices, matrices), (:joined, joined),
         (:shadowed, shadowed), (:shadowed_calls, shadowed_calls))
    held, native = prepare_nonallocating(method(name, kernel)), prepare(kernel; want = :out)
    for given in ((1.5, 3), (-0.5, 1))
        @test isequal(collect(held(given...)), native(given...))
        bytes_with(held, given)
        @test bytes_with(held, given) == 0
    end
end

# The type of the entries is that of something, or a variable or a constant holds it.
const Entry = Float64
@traceable entries_where(x::AbstractVector{T}, n) where {T} = n > 2 ? T[x[1], n] : T[]
@traceable function entries_local(x, n)
    T = float(eltype(x))
    S = T
    n > 2 ? S[x[1], n] : S[]
end
@traceable entries_constant(x, n) = n > 2 ? Entry[x[1], n] : Entry[]
@kernel typed(a::Float64, n::Int) = begin
    x = a .* (1:n)
    T = eltype(x)
    asked = n > 2 ? eltype(x)[a, n] : eltype(x)[]
    of_number = sum(typeof(a)[a, n]) + sum(promote_type(typeof(a), Int)[n, 1]) + length(typeof(n)[])
    held = n > 2 ? T[a, n] : T[]
    constant = n > 2 ? Entry[a, n] : Main.eltype(x)[]
    inside = sum(v -> sum(eltype(x)[v, 2]), x)
    functions = sum(entries_where(x, n)) + sum(entries_local(x, n)) + sum(entries_constant(x, n))
    out = vcat(asked, held, constant, of_number, inside, functions)
end
# A name that has a type at one place, and an array or a function at another: such code
# stays as it is.
@traceable function entries_reused(x, n)
    first_one = let T = eltype(x)
        sum(T[x[1], n])
    end
    second = let T = [1.0, 2.0, 3.0]
        T[1] = n
        T[end] + T[1]
    end
    first_one + second + sum(T -> T[1], (x, x))
end
@kernel reused(a::Float64, n::Int) = begin
    x = a .* (1:n)
    out = [entries_reused(x, n), let eltype = v -> v; eltype(x)[1]; end]
end
@testset "arrays made from numbers of a type that the code asks for" begin
    held, native = prepare_nonallocating(method(:typed, typed)), prepare(typed; want = :out)
    for given in ((1.5, 3), (-0.5, 1))
        @test isequal(collect(held(given...)), native(given...))
        bytes_with(held, given)
        @test bytes_with(held, given) == 0
        @test isequal(collect(prepare_nonallocating(method(:reused, reused))(given...)), prepare(reused; want = :out)(given...))
    end
end
@testset "sizes" begin
    held = prepare_nonallocating(method(:sized, sized))
    @test held(2.0, 0) == Float64[] && held(2.0, 2) == [2.0, 2.0]
    @test_throws ArgumentError prepare(sized; want = :out)(2.0, -1)
    @test_throws Exception held(2.0, -1)
    @test held(3.0, 2) == [3.0, 3.0]
end

# A function that a kernel has from around it, by a name of its own (`bindings`), is the one
# its module names: also where the call has a number, an expression or one argument twice.
@traceable function shifted(a, n, by)
    y = zeros(n)
    for i in 1:n
        y[i] = a * i + by
    end
    y
end
bound(body; bindings...) = KernelSpec(:(bound(a::Float64, n::Int) = begin; $body; end); mod = @__MODULE__, bindings = (; bindings...))
@testset "arrays that a bound function makes: $(Base.remove_linenums!(copy(body)))" for body in (
        :(out = f(a, n, 8.0)), :(out = f(2a, n, a)), :(out = f(a, n, a) .+ f(a, n, 1.0)),
        :(out = a > 0 ? f(a, n, 8.0) : f(a, n, 2.0)),
        :(out = [sum(f(a, i, 8.0)) for i in 1:n]),
        :(out = plate(1:n) do i; sum(f(a, i, 8.0)); end),
        # The name of a field, and of a function that makes an array itself.
        :(out = (p = (f = f(a, n, 8.0), g = a); p.f .* p.g)), :(out = z(n) .+ a))
    kernel = bound(body; f = shifted, z = zeros)
    held, native = prepare_nonallocating(method(:bound, kernel)), prepare(kernel; want = :out)
    for given in ((1.5, 3), (-0.5, 1))
        @test isequal(collect(held(given...)), native(given...))
        bytes_with(held, given)
        @test bytes_with(held, given) == 0
    end
end
@testset "a bound function whose name the code also gives to something else" begin
    kernel = bound(:(out = f(a, n, 8.0) .+ sum(f -> 2f, 1:n)); f = shifted)
    @test prepare_nonallocating(method(:bound, kernel))(1.5, 3) == prepare(kernel; want = :out)(1.5, 3) == shifted(1.5, 3, 20.0)
end
end
