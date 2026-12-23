using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_evaluate) || include("jax_python.jl")

# A store through one name of an array is seen through its other names, as in
# Julia, or the module is refused: `src/jax_second_names.jl`.
@traceable second_clear_start!(w) = begin
    v = view(w, 1:2)
    v .= 0.0
    nothing
end
@traceable second_put_into!(w, x) = begin
    w .= x
    nothing
end
@traceable second_first_column(a) = view(a, :, 1)
@traceable second_halve!(rows) = begin
    for r in rows
        r .*= 0.5
    end
    nothing
end
# `z` holds copies of the entries, so `x` keeps its values.
@traceable second_gathered(x, at) = begin
    z = x[at]
    z[1] = 0.0
    sum(z)
end
# A field of an argument as scratch memory.
@traceable second_scratch(cache, x) = begin
    buffer = cache.tmp
    buffer .= 2 .* x
    sum(buffer)
end

# Every form in one module: `x` has three entries.
@kernel jax_second_names(x::Vector{Float64}) = begin
    same = let a = copy(x)
        b = a
        b .+= 1
        a
    end
    entry = let a = copy(x)
        b = a
        b[1] = 7.0
        a
    end
    part = let a = copy(x)
        v = view(a, 1:2)
        v .= 1.0
        a
    end
    column = let a = zeros(3, 2)
        v = view(a, :, 1)
        v .= x
        vec(a)
    end
    sized = let a = zeros(length(x), 2)
        v = view(a, :, 2)
        v .= x
        vec(a)
    end
    flat = let a = zeros(3, 2)
        v = vec(a)
        v[1] = x[1]
        vec(a)
    end
    field = let r = (; x = copy(x))
        v = r.x
        v .+= 1
        r.x
    end
    record = let a = copy(x), r = (; a, n = 2)
        a .+= 1
        r.a .* r.n
    end
    rows = let r = [x .* i for i in 1:3]
        for row in r
            row .*= 2
        end
        r[1] .+ r[3]
    end
    positions = let r = [x .* i for i in 1:3]
        for k in 1:3
            row = r[k]
            row .*= 2
        end
        r[1] .+ r[3]
    end
    halved = let r = [x .* i for i in 1:3]
        second_halve!(r)
        r[2]
    end
    tuple = let a = copy(x), t = (a, 2.0)
        b = t[1]
        b .+= 1
        a .+ t[1] .* t[2]
    end
    one_row = let r = [x .* i for i in 1:3]
        row = r[2]
        row .= 0.0
        r[1] .+ r[2]
    end
    read_again = let a = zeros(3, 2)
        v = view(a, :, 1)
        a .= 2.0
        v .+ x
    end
    columns = let a = zeros(3, 2)
        for k in 1:2
            v = view(a, :, k)
            v .= x .* k
        end
        vec(a)
    end
    branch = let a = copy(x)
        b = a
        if x[1] > 0
            b .+= 1
        end
        a
    end
    swapped = let a = copy(x), b = 2 .* x
        a, b = b, a
        a .= 0.0
        b .+ a
    end
    overlapping = let a = zeros(3, 2)
        v = view(a, :, 1)
        w = view(a, 1:2, 1)
        w .= 5.0
        copy(v)
    end
    helper = let a = copy(x)
        second_clear_start!(a)
        a
    end
    gathered = let a = copy(x)
        b = a
        s = second_gathered(a, [1, 2])
        b .+ s
    end
    scratch = let cache = (; tmp = zeros(3), n = 2)
        s = second_scratch(cache, x)
        x .+ s .* cache.n
    end
    # Names that share no memory, or whose old array nobody reads.
    renewed = let c = copy(x), best = c
        c = c .+ 1
        best .+ 0 .* c
    end
    number = let a = copy(x)
        old = a[1]
        a[1] = 5.0
        a .+ old
    end
    slice = let a = copy(x)
        old = a[1:2]
        a[1:2] .= 0.0
        a .+ sum(old)
    end
    other_column = let a = zeros(3, 2)
        v = view(a, :, 1)
        w = view(a, :, 2)
        w .= x
        v .+ sum(w)
    end
    all = vcat(same, entry, part, column, sized, flat, field, record, rows, one_row, read_again,
               columns, branch, swapped, overlapping, helper, positions, halved, tuple,
               gathered, scratch, renewed, number, slice, other_column)
end

@testset "jax_source: a store reaches every name of its array" begin
    x = [1.0, 3.0, 4.0]
    expected = prepare(jax_second_names; want = :all)(copy(x))
    # By hand, so that the native kernel is checked too.
    @test expected[1:12] == [2, 4, 5, 7, 3, 4, 1, 1, 4, 1, 3, 4]
    if rk_jax_available()
        r = rk_jax_evaluate(jax_source(jax_second_names; want = :all), :kernel, (x,))
        @test r.value ≈ expected
    end
end

@testset "jax_source: a source without such a read stays the same object" begin
    complete(ex) = ReactiveKernels._jax_complete_writes(ex, [:x],
        head -> ReactiveKernels._jax_static_callee(@__MODULE__, head, ()))
    for ex in (:(b = x; b .+= 1; b), :(a = zeros(3, 2); v = view(a, :, 1); sum(v)),
               :(a = copy(x); a .+= 1; a[1] = 2.0; sum(a)),
               :(a = zeros(3, 2); for k in 1:2; a[:, k] = x; end; sum(a)))
        @test complete(ex) === ex
    end
    ex = :(a = copy(x); b = a; b .+= 1; a)
    @test complete(ex) !== ex
    # Whether a helper writes an argument is asked before its type is known.
    writes(f, k) = ReactiveKernels._jax_may_write(f, k, Dict{Tuple{Any,Int},Bool}())
    @test writes(second_clear_start!, 1) && writes(second_halve!, 1)
    @test !writes(second_gathered, 1) && !writes(second_scratch, 1)
end

@kernel jax_second_either(x::Vector{Float64}) = begin
    y = let a = copy(x), c = 2 .* x
        b = x[1] > 0 ? a : c
        b .= 0.0
        a
    end
end
@kernel jax_second_returned(x::Vector{Float64}) = begin
    y = let a = zeros(3, 2)
        v = second_first_column(a)
        v .= x
        vec(a)
    end
end
@kernel jax_second_views(x::Vector{Float64}) = begin
    y = let a = zeros(length(x), 2)
        @views second_put_into!(a[:, 1], x)
        vec(a)
    end
end
@kernel jax_second_hidden(x::Vector{Float64}) = begin
    y = let a = copy(x)
        s = let a = view(a, 1:2)
            a .= 0.0
            sum(a)
        end
        a .+ s
    end
end
@kernel jax_second_input(x::Vector{Float64}) = begin
    z = begin
        x .+= 1
        sum(x)
    end
    y = x .+ z
end
# The same store is translated where only its own statement reads the array.
@kernel jax_second_own_input(x::Vector{Float64}) = begin
    y = begin
        x .+= 1
        sum(x)
    end
end

@testset "jax_source: a store that cannot reach another name is refused" begin
    refused(spec) = try
        jax_source(spec; want = :y)
        ""
    catch e
        sprint(showerror, e)
    end
    for spec in (jax_second_either, jax_second_returned, jax_second_hidden)
        @test occursin("shares, and `a` is read afterwards", refused(spec))
    end
    @test occursin("takes a local name or a new array", refused(jax_second_views))
    @test occursin("writes into `x`, which the kernel reads afterwards", refused(jax_second_input))
    @test refused(jax_second_own_input) == ""
end
