module JAXDottedStoreTests

# `A .= x`, `A .op= x` and the same into indexed entries, `A[:, j] .+= x`, in
# `jax_source`: alone, in loops and branches, which hand the written array on,
# and in a helper that writes its caller's array. Native Julia is the reference.

using ReactiveKernels
using Test

include("jax_python.jl")

const V, M, F = Vector{Float64}, Matrix{Float64}, Float64

@kernel in_a_loop(x::V, n::Int) = begin
    y = let a = zeros(length(x)), b = ones(length(x)), c = ones(length(x))
        for i in 1:n
            a .+= x
            b .*= x ./ i
            c .-= 2
            c ./= 4
        end
        vcat(a, b, c)
    end
end
@kernel in_a_branch(x::V, n::Int) = begin
    y = let a = zeros(length(x)), b = zeros(length(x))
        if n > 1
            a .= x
        else
            b .= 2 .* x
        end
        n > 2 && (b .= 7)
        vcat(a, b)
    end
end
@kernel by_bin(values::M, bin::Vector{Int}, totals::M) = begin
    y = let columns = copy(totals), rows = zeros(size(totals, 2), size(totals, 1))
        for k in eachindex(bin)
            columns[:, bin[k]] .+= values[:, k]
            rows[bin[k], :] .+= 2 .* values[:, k]
        end
        vcat(vec(columns), vec(rows))
    end
end
@kernel blocks(x::V, z::M) = begin
    y = let a = zeros(2, 4), whole = zeros(2, 4)
        a[:, 1] .= 3                          # one number for every entry
        a[:, 2:3] .= x                        # a vector is a column
        a[2, 2:4] .-= z[1, :]
        a[:, 1] .= a[:, 1] .* a[:, 2] .+ x    # reads what it writes
        a[1, 4] += 1.0
        whole .= x
        whole .+= a
        vcat(vec(a), vec(whole))
    end
end
@kernel pages(z::M) = begin
    y = let a = ones(size(z, 1), size(z, 2), 2)
        for k in 1:2
            a[:, :, k] .*= z .* k
        end
        a[1, :, 2] .= 0
        vec(a)
    end
end
@traceable function fill_twice!(w, x)
    w .= x
    w[1:1] .+= 10
    nothing
end
@kernel through_a_helper(x::V, n::Int) = begin
    y = let a = zeros(length(x))
        for i in 1:n
            fill_twice!(a, x .* i)
        end
        a
    end
end
@kernel wrong_length(x::V, z::M) = begin
    y = let a = copy(z)
        a[:, 1] .= x
        a
    end
end
# Elements that are computed at once cannot write what is around them.
@kernel in_a_function(x::V) = begin
    y = let a = zeros(length(x)), f = e -> (a .+= e; e)
        a .+ f(x[1])
    end
end
@kernel in_a_map(x::V) = begin
    y = let a = zeros(length(x))
        a .+ sum(map(e -> (a .+= e; e), x))
    end
end
@kernel in_a_tuple(x::V) = begin
    y = let a = zeros(length(x))
        t = ntuple(i -> (a .+= x[i]; x[i]), Val(2))
        a .+ t[1]
    end
end
@kernel in_a_comprehension(x::V) = begin
    y = let a = zeros(length(x))
        s = [(a[1] += e; e) for e in x]
        a .+ s
    end
end
@kernel in_a_sum(x::V) = begin
    y = let seen = 0.0
        s = sum((seen += e; e) for e in x)
        [s, seen]
    end
end
@kernel rebound(x::V) = begin
    y = let last = 0.0
        s = [(last = e; 2e) for e in x]
        s .+ last
    end
end
# An entry written beside a new name, `(a[1], t) = …`.
@kernel beside_a_name(x::V) = begin
    y = let a = zeros(1)
        s = [((a[1], t) = (e, 2e); t) for e in x]
        s .+ a[1]
    end
end
@kernel beside_a_name_in_a_tuple(x::V) = begin
    y = let a = zeros(1)
        t = ntuple(i -> ((a[1], b) = (x[i], 1.0); b), Val(2))
        a .+ t[1]
    end
end
# A store into the value of an expression may write an array that has a name.
@kernel through_a_view(x::V) = begin
    y = let a = zeros(length(x), 2)
        view(a, :, 1) .= x
        a
    end
end
@kernel through_a_reshape(x::V) = begin
    y = let a = zeros(length(x))
        reshape(a, 1, length(x)) .+= x'
        a
    end
end
@kernel through_a_local_function(x::V) = begin
    y = let a = zeros(length(x), 2), column = k -> view(a, :, k)
        column(1) .= x
        a
    end
end
const SHARED = zeros(2, 2)
@kernel through_a_constant(x::V) = begin
    y = let
        view(SHARED, :, 1) .= x
        SHARED .+ x
    end
end
@kernel through_a_field(x::V) = begin
    y = let r = (; x = copy(x))
        r.x .+= 1
        r.x
    end
end
# Entries at a range of data ends, which is empty for a group without members.
@kernel by_group(mu::V, lo::Vector{Int}, hi::Vector{Int}) = begin
    y = let a = zeros(5), b = zeros(5), c = zeros(2, 3)
        for g in 1:length(mu)
            a[lo[g]:hi[g]] .= mu[g]
            b[lo[g]:hi[g]] = 2 .* a[lo[g]:hi[g]]
            c[lo[g]:hi[g]] .= mu[g]
        end
        vcat(a, b, vec(c))
    end
end
# The same through a name for the range.
@kernel by_named_group(mu::V, lo::Vector{Int}, hi::Vector{Int}) = begin
    y = let a = zeros(5), b = zeros(5), c = ones(5)
        for g in 1:length(mu)
            r = lo[g]:hi[g]
            a[r] .= mu[g]
            b[r] = 2 .* a[r]
            c[r] .+= a[r]
        end
        vcat(a, b, c)
    end
end
# Entries at positions that are data, in a plate over rows of different
# lengths. The padding of a row's running sum is not its last entry.
@kernel at_positions(v::V, at::Vector{Vector{Int}}) = begin
    y = plate(at, Ref(v)) do i, w
        let a = zeros(length(w)), b = ones(length(w))
            a[i] = cumsum(w[i])
            b[i] .+= w[i]
            sum(a .* w) + sum(b .* b)
        end
    end
end
# A store into a new array, in the forms that make one.
buffer(n) = fill(0.5, n)
@kernel into_new_arrays(x::V) = begin
    y = let n = length(x)
        a = (zero(x) .+= 1)
        b = ([0.0, 0.0] .= x)
        c = (vcat(a, b) .*= 2)
        d = ((x .* 2) .+= 1)
        e = ([2v for v in x] .+= x)
        f = (buffer(length(x)) .+= x)
        g = (Matrix{Float64}(undef, n, 2) .= x)
        h = ((x + b) .-= 1)
        vcat(a, b, c, d, e, f, vec(g), h)
    end
end
# What an element makes for itself it may write.
@kernel own_buffers(x::V, n::Int) = begin
    y = let a = ones(length(x))
        s = [let b = copy(a)
                 b .*= e
                 b[1] += 1
                 total = 0.0
                 total += sum(b)
                 total
             end for e in x]
        a .+ s
    end
end

const X, Z = [1.5, -2.0], [1.0 2 3; 4 5 6]
const CASES = [in_a_loop => [(X, n) for n in (0, 1, 3)], in_a_branch => [(X, n) for n in 1:3],
    by_bin => [(Z, [3, 1, 3], ones(2, 3)), (Z, [2, 2, 2], zeros(2, 4))], blocks => [(X, Z)], pages => [(Z,)],
    through_a_helper => [(X, n) for n in (0, 2)], own_buffers => [(X, 1)], into_new_arrays => [(X,)],
    at_positions => [([1.0, 2.0, 4.0, 8.0], [[1, 3, 2], [4], Int[], [2, 1]]), ([1.0, 2.0], [Int[], [2]])]]

@testset "a dotted store reaches the array it writes in JAX" begin
    refusal(spec) = try string(jax_source(spec; want = :y)); "" catch e; sprint(showerror, e) end
    @testset "$name" for (name, spec, message) in (
            ("a named function", in_a_function, "function `e->begin"), ("map", in_a_map, "mutates the outer local `a`"),
            ("a comprehension", in_a_comprehension, "mutates the outer local `a`"),
            ("a tuple", in_a_tuple, "an `ntuple` lambda mutating its caller"),
            ("a sum", in_a_sum, "rebinds the outer local `seen`"), ("a new value", rebound, "rebinds the outer local `last`"),
            ("an entry beside a name", beside_a_name, "mutates the outer local `a`"),
            ("the same in a tuple", beside_a_name_in_a_tuple, "an `ntuple` lambda mutating its caller"),
            ("a view", through_a_view, "writes into the value of an expression"),
            ("a reshape", through_a_reshape, "writes into the value of an expression"),
            ("a local function", through_a_local_function, "writes into the value of an expression"),
            ("a constant", through_a_constant, "writes into the value of an expression"),
            ("a field", through_a_field, "writes into the value of an expression"))
        @test occursin(message, refusal(spec))
    end
    @test_throws DimensionMismatch prepare(wrong_length; want = :y)([1.0, 2.0, 3.0], Z)
    if rk_jax_available()
        for (spec, inputs) in CASES
            source, native = jax_source(spec; want = :y), prepare(spec; want = :y)
            @testset "$(spec)" for given in inputs
                @test rk_jax_evaluate(source, "kernel", given).value ≈ native(given...)
            end
        end
        for spec in (by_group, by_named_group), (lo, hi) in (([1, 3, 3], [2, 2, 5]), ([1, 1, 5], [0, 5, 4]),
                                                             ([2, 4, 6], [3, 5, 5]))
            given = ([10.0, 20.0, 30.0], lo, hi)
            source = jax_source(spec; want = :y, data = (; lo, hi))
            @test rk_jax_evaluate(source, "kernel", given; prepare = true).value ≈ prepare(spec; want = :y)(given...)
        end
        @test_throws Exception rk_jax_evaluate(jax_source(wrong_length; want = :y), "kernel", ([1.0, 2.0, 3.0], Z))
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

end
