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
# A kernel refuses such a statement itself; a function whose name does not say
# that it writes is found here.
@traceable second_raised(x) = begin
    x .+= 1
    sum(x)
end
@kernel jax_second_input(x::Vector{Float64}) = begin
    z = second_raised(x)
    y = x .+ z
end
# The same store is translated where only its own statement reads the array.
@traceable function written_in_jax_second_own_input(x)
    x .+= 1
    sum(x)
end
@kernel jax_second_own_input(x::Vector{Float64}) = begin
    y = written_in_jax_second_own_input(x)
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

# A helper that names the fields as they are named, one that writes its first
# row, and one that takes another array for its argument in a loop.
@traceable second_same_names(cache, x) = begin
    d = cache.d
    e = cache.e
    d .= x
    e .= d ./ 2
    sum(d) + sum(e)
end
@traceable second_clear_first!(rows) = begin
    r = rows[1]
    r .= 0.0
    nothing
end
@traceable second_shrunk(x, at) = begin
    for k in 1:3
        z = x[at]
        z[1] = 0.0
        x = x .- sum(z)
    end
    x
end

# Names that share no array where they are read, and longer ways to share one.
@kernel jax_second_apart(x::Vector{Float64}, m::Matrix{Float64}) = begin
    # A view stored into a vector of arrays is copied.
    snapshots = let a = copy(m), r = [copy(x), copy(x)]
        v = view(a, :, 1)
        for k in 1:2
            v .= x .* k
            r[k] = v
        end
        r[1] .+ a[:, 1]
    end
    # So is an array of integers among vectors of floats.
    converted = let a = [1, 2, 3], r = [a, x]
        r[1] .= 0.0
        a
    end
    swapped = let now = copy(x), next = zeros(3)
        for k in 1:3
            next .= 2 .* now
            now, next = next, now
        end
        now
    end
    turned = let now = copy(x), next = zeros(3)
        for k in 1:3
            next .= 2 .* now
            old = now
            now = next
            next = old
        end
        now
    end
    # The inner `c` is a number.
    reused = let a = copy(m), c = view(a, :, 1)
        for k in 1:2
            for c in 1:3
                a[c, 1] += x[c]
            end
        end
        a[:, 1]
    end
    slice = let c = m[:, 1]
        c .-= 1.0
        sum(c)
    end
    slices = [begin
        z = x[1:2]
        z[1] = 0.0
        sum(z) + k
    end for k in 1:3]
    shrunk = second_shrunk(x, [1, 2])
    fields = second_same_names((; d = zeros(3), e = zeros(3)), x)
    replaced = let s = (; a = copy(x), n = 1)
        t = merge(s, (; a = copy(s.a)))
        v = t.a
        v .= 0.0
        s.a
    end
    parts = let p = copy(x)
        u = p[1:1]
        w = p[2:3]
        p = (; u, w)
        u[1] = 0.0
        p.w
    end
    again = sum(m) + sum(x) + slice
end
@kernel jax_second_shared(x::Vector{Float64}) = begin
    first_row = let r = [x .* i for i in 1:2]
        second_clear_first!(r)
        r[1]
    end
    float_of = let a = copy(x)
        b = float(a)
        b .= 0.0
        a
    end
    gathered = let a = copy(x), at = [1, 2]
        z = @views a[at]
        z .= 0.0
        a
    end
    skipped = let a = copy(x), b = copy(x)
        for k in 1:3
            b = a
            b .+= k
        end
        a
    end
end

# A local function that writes its own argument, a copy that is not read later.
@kernel jax_second_local_apart(x::Vector{Float64}) = begin
    y = let a = copy(x), s = 0.0, f = (w, c) -> begin
            w .+= c
            sum(w)
        end
        for k in 1:2
            s += f(2 .* a, k) + k
            b = copy(a)
            s += f(b, k) * k
        end
        a .+ s
    end
end

@testset "jax_source: names that share no array, and longer ways to share one" begin
    x, m = [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0]
    for (spec, args) in ((jax_second_apart, (x, m)), (jax_second_shared, (x,)),
                         (jax_second_local_apart, (x,)))
        want = Tuple(o.name for o in outputs(spec))
        native = prepare(spec; want)(map(copy, args)...)
        length(want) == 1 && (native = (native,))
        source = jax_source(spec; want)
        rk_jax_available() || continue
        emitted = rk_jax_evaluate(source, :kernel, args).value
        for (name, n, e) in zip(want, native, emitted)
            @test (name, vec(collect(Float64, e))) == (name, vec(collect(Float64, n)))
        end
    end
end

# A link the translation cannot follow is an error where it was a silent loss.
@kernel jax_second_zip(x::Vector{Float64}) = begin
    y = let a = [x .* i for i in 1:2]
        for (row, s) in zip(a, [2.0, 3.0])
            row .*= s
        end
        a[1]
    end
end
@kernel jax_second_mapped(x::Vector{Float64}) = begin
    y = let a = [x .* i for i in 1:2]
        s = map(q -> begin
            q .*= 2
            sum(q)
        end, a)
        a[1] .+ s[1]
    end
end
@kernel jax_second_moved(x::Vector{Float64}) = begin
    y = let a = zeros(3, 2), p = [1, 1]
        v = view(a, :, p[1])
        p[1] = 2
        v .= x
        a[:, 2]
    end
end
@kernel jax_second_twice(x::Vector{Float64}) = begin
    y = let a = copy(x), rows = [a, a]
        a .+= 1
        rows[2]
    end
end
@kernel jax_second_local(x::Vector{Float64}) = begin
    y = let a = copy(x), f = w -> begin
            w .+= 1
            sum(w)
        end
        s = f(a)
        a .+ s
    end
end
@kernel jax_second_nested(x::Vector{Float64}) = begin
    y = let a = copy(x), s = (; inner = (; a))
        a .+= 1
        s.inner.a
    end
end
@kernel jax_second_reshaped(x::Vector{Float64}) = begin
    y = let v = zeros(6), n = 2
        a = reshape(v, n, :)
        n = 3
        v .= 1.0
        a[1, :]
    end
end
@kernel jax_second_branch_input(x::Vector{Float64}) = begin
    z = if x[1] > 0
        second_raised(x)
    else
        0.0
    end
    y = x .+ z
end
@kernel jax_second_turned_row(m::Matrix{Float64}) = begin
    y = let r = [m .* i for i in 1:2]
        r[1] = permutedims(r[1])
        r[1]
    end
end
@testset "jax_source: a store that cannot be followed is refused" begin
    refused(spec) = try
        jax_source(spec; want = :y)
        ""
    catch e
        sprint(showerror, e)
    end
    for spec in (jax_second_zip, jax_second_mapped, jax_second_moved, jax_second_nested,
                 jax_second_reshaped)
        @test occursin(r"shares, and `[as]` is read afterwards|mutates the outer local `a`", refused(spec))
    end
    @test occursin("writes into an array that `rows` shares", refused(jax_second_twice))
    @test occursin("passes `a` to a local function that writes into it", refused(jax_second_local))
    @test occursin("writes into `x`, which the kernel reads afterwards", refused(jax_second_branch_input))
    # The shapes are known when the module is traced.
    if rk_jax_available()
        m, source = [4.0 1.0; 2.0 1.0; 5.0 3.0], jax_source(jax_second_turned_row; want = :y)
        @test_throws Exception rk_jax_evaluate(source, :kernel, (m,))
    end
end

# Forms that a wrong link would refuse or change.
@traceable second_normalised(cache, x) = begin
    v = view(cache.work, :, 1)
    v .= x ./ sum(x)
    sum(v .* x)
end
@traceable second_pair(a) = (a, 2 .* a)
@traceable second_inner_view(a) = begin
    v = view(a, 1:2)
    v
end
@kernel jax_second_forms(x::Vector{Float64}, m::Matrix{Float64}) = begin
    scratch = second_normalised((; work = zeros(3, 2)), x)
    rebound = let a = copy(x), b = a, q = 0, n = 0
        ((b, q), n) = ((copy(x), 2), 1)
        b .= 0.0
        a .+ q .* n
    end
    # A copy of a column, also of a view that a helper made.
    named = let a = copy(m), r = [copy(x), copy(x)]
        v = second_first_column(a)
        r[1] = v
        v .= 7.0
        r[1]
    end
    # A view of a record's field, in a loop, with the record read afterwards.
    field = let st = (; m = copy(m), n = 2.0)
        for k in 1:2
            v = view(st.m, :, k)
            v .= x .* k
        end
        st.m[:, 2] .* st.n .+ st.m[:, 1]
    end
    later_range = let r = [x .* i for i in 1:2]
        for row in r, k in eachindex(row)
            row[k] *= 2
        end
        r[1]
    end
    own_entry = let a = copy(x), r = (; low = a[1], a)
        a .= 0.0
        r.low .+ r.a
    end
    # Each pass takes its entry as the passes before left it.
    running = let a = copy(x), s = 0.0
        for v in a
            a .*= 2
            s += v
        end
        s
    end
    drawn = let a = copy(x)
        (b, d) = second_pair(a)
        d .= 0.0
        a
    end
end

# Every result of `spec` in JAX and in Julia, and Julia's.
function second_compared(spec, inputs...)
    want = Tuple(o.name for o in outputs(spec))
    native = prepare(spec; want)(map(copy, inputs)...)
    length(want) == 1 && (native = (native,))
    source = jax_source(spec; want)
    if rk_jax_available()
        emitted = rk_jax_evaluate(source, :kernel, inputs).value
        for (name, n, e) in zip(want, native, emitted)
            # XLA may add in another order.
            @test (name, isapprox(vec(collect(Float64, e)), vec(collect(Float64, n)); rtol = 1e-14)) == (name, true)
        end
    end
    NamedTuple{want}(native)
end
@testset "jax_source: views of fields, columns in lists, nested targets" begin
    native = second_compared(jax_second_forms, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.field == [5.0, 15.0, 20.0]
end

@traceable second_overwritten(cache, x) = begin
    d = cache.work
    d .= x
    d .*= 2.0
    sum(d)
end
@traceable second_centred!(st) = begin
    for j in axes(st.m, 2)
        v = view(st.m, :, j)
        v .-= sum(v) / 3
    end
    nothing
end
@traceable second_leapt(st, h) = merge(st, (; q = st.q .+ h .* st.p))
@traceable second_picked(a, b, k) = begin
    c = (a, b)
    c[k]
end
@kernel jax_second_loops(x::Vector{Float64}, m::Matrix{Float64}) = begin
    # Julia's loop goes on over the array it began with.
    own_array = let r = copy(x), t = 0.0
        for v in r
            r = r .- v
            r[1] = 0.0
            t += v
        end
        t
    end
    numbered = let a = copy(x), b = a, t = 0.0
        for (k, v) in enumerate(a)
            b .*= 2.0
            t += k * v
        end
        t
    end
    columns = let a = copy(m), t = 0.0
        for v in eachcol(a)
            a .*= 2.0
            t += sum(v)
        end
        t
    end
    # A field that each call writes before it reads it, and one no store reaches.
    scratch_twice = let c = (; work = zeros(3), n = 2.0)
        second_overwritten(c, x) + second_overwritten(c, 2 .* x) + c.n
    end
    leapt = let st = (; q = copy(x), p = 2 .* x)
        next = second_leapt(st, 0.5)
        q = next.q
        q .+= 1.0
        sum(st.q) + sum(next.p) + sum(q)
    end
    copies = let rows = [copy(x), copy(x)], r = rows[1]
        r .+= 1.0
        rows[1] .- rows[2]
    end
end
@testset "jax_source: loops over arrays their bodies write, scratch fields, copies" begin
    native = second_compared(jax_second_loops, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.own_array == 8.0
    @test native.numbered == 1.0 + 2 * 6.0 + 3 * 16.0
    @test native.copies == ones(3)
end

@traceable second_centred(st, j) = begin
    c = st.m[:, j]
    c .-= sum(c) / 3
    sum(abs2, c)
end
@traceable second_scaled(cache, x) = begin
    v = view(cache.work, :, 1)
    v .= x
    sum(2 .* v)
end
@traceable second_counted(cache, x) = begin
    d = cache.work
    for i in eachindex(d)
        d[i] = i * x[i]
    end
    sum(d)
end
@traceable second_total(a, rest...) = sum(a) + sum(rest[end].q)
@kernel jax_second_helpers(x::Vector{Float64}, m::Matrix{Float64}) = begin
    # A function that changes a copy of a part of a field changes no field.
    centred = let st = (; m = copy(m), n = 2.0)
        second_centred(st, 1) + second_centred(st, 2) + st.n * sum(st.m)
    end
    # Scratch that each call overwrites, through a view and by index.
    scratch = let c = (; work = zeros(3, 1)), d = (; work = zeros(3)), t = 0.0
        for i in 1:3
            t += second_scaled(c, i .* x) + second_counted(d, i .* x)
        end
        t
    end
    looped = let c = (; work = zeros(3), grid = copy(x)), t = 0.0
        for v in c.grid
            t += second_overwritten(c, v .* x)
        end
        t
    end
    merged = let c = (; work = zeros(3), q = copy(x)), t = second_overwritten(c, x)
        c = merge(c, (; q = c.q .+ 1.0))
        t + sum(c.q)
    end
    splat = let w = zeros(3), st = (; q = w, n = 1)
        w .= x
        second_total(x, 2.0, st)
    end
    numbered_rows = let rows = [x .* i for i in 1:3], t = 0.0
        for (k, r) in enumerate(rows)
            r .+= k
            k < 3 && (rows[k + 1] .+= 1.0)
            t += sum(r)
        end
        t + sum(rows[1])
    end
    plain_rebound = let r = copy(x), t = 0.0
        for v in r
            r = r .- v
            t += v
        end
        t
    end
    chains = let ch = ((; q = copy(x), n = 0.0), (; q = copy(x), n = 1.0))
        q = ch[1].q
        q .+= 1.0
        sum(ch[2].q) + sum(q)
    end
    own_field = let st = (; q = copy(x), n = 1.0), t = 0.0
        w = st.q
        for v in st.q
            w[3] = 0.0
            t += v
        end
        t
    end
    # The names of a `let` are gone after it, not what they share.
    shared = let r = let a = zeros(3), b = copy(x)
            for k in 1:2
                a = a .+ k
                b = b .* k
            end
            (; p = a, q = a, b)
        end
        r.p[1] + sum(r.b)
    end
end
@testset "jax_source: functions that write fields, scratch, copies of parts" begin
    x, m = [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0]
    native = second_compared(jax_second_helpers, x, m)
    @test native.splat == 16.0
    @test native.plain_rebound == 8.0
    @test native.own_field == 4.0
    @test native.chains == 19.0
    # Many names in a `let`: the links are of names, not of every way to spell them.
    names = [Symbol(:v, k) for k in 1:20]
    many = :(r = let $([:($n = copy(x)) for n in names]...)
        for k in 1:2; $([:($n = $n .+ k) for n in names]...); end
        (; $(names...))
    end; q = r.v1; q .= 0.0; r.v2)
    pass() = ReactiveKernels._jax_complete_writes(many, [:x], head -> ReactiveKernels._jax_static_callee(@__MODULE__, head, ()))
    pass()
    @test (@elapsed pass()) < 5
end

# What the pass leaves as an error for the translation, by the source alone.
@testset "jax_source: stores that are errors where the other name is read" begin
    errors(ex) = begin
        found = Any[]
        completed = ReactiveKernels._jax_complete_writes(Base.remove_linenums!(ex), [:x, :m],
            head -> ReactiveKernels._jax_static_callee(@__MODULE__, head, ()))
        ReactiveKernels._jax_each_added(a -> a.statement === nothing && push!(found, a), completed)
        !isempty(found)
    end
    for ex in (
            # Local functions that write their argument through another name.
            :(a = copy(x); f = w -> begin v = view(w, 1:2); v .= 0.0; nothing end; f(a); a),
            :(r = [copy(x)]; f = w -> begin for q in w; q .*= 2; end; nothing end; f(r); r[1]),
            :(a = copy(x); g = w -> begin w .= 0.0; nothing end; f = u -> g(u); f(a); a),
            :(a = copy(x); f = function (w); w .= 0.0; nothing; end; f(a); a),
            # Functions that are handed the arrays.
            :(r = [copy(x)]; s = mapreduce(q -> begin q .*= 2; sum(q) end, +, r); s + sum(r[1])),
            :(r = [copy(x)]; s = sum(q -> begin q .*= 2; sum(q) end, r; init = 0.0); s + sum(r[1])),
            :(r = [copy(x)]; s = map(r) do q; q .*= 2; sum(q); end; sum(s) + sum(r[1])),
            :(r = (; p = [copy(x)]); s = map(q -> begin q .*= 2; sum(q) end, r.p); sum(r.p[1])),
            :(a = copy(m); s = map(q -> begin q .*= 2; sum(q) end, eachcol(a)); sum(a)),
            :(a = copy(x); b = copy(x); for (r, y) in ((a, 2.0), (b, 3.0)); r .*= y; end; a),
            # Values that share an array.
            :(a = copy(x); b = let d = a; d end; b .= 0.0; a),
            :(a = copy(x); (b, d) = second_pair(a); b .= 0.0; a),
            :(a = copy(x); v = second_inner_view(a); v .= 0.0; a),
            :(a = copy(m); v = [view(a, :, k) for k in 1:2]; v[1] .= 0.0; a),
            :(r = [copy(x)]; q = [w for w in r]; q[1] .= 0.0; r[1]),
            :(r = [copy(x)]; q = vcat(r, [x]); q[1] .= 0.0; r[1]),
            :(a = copy(x); b = copy(x); (c, d) = x[1] > 0 ? (a, b) : (b, a); c .= 0.0; a),
            :(a = copy(x); d = second_picked(a, 2 .* x, 1); d .= 0.0; a),
            :(a = copy(x); d = reshape(view(a, 1:2), 2, 1); d .= 0.0; a),
            :(r = [zero(x)]; c = copy(x); v = view(m, :, 1); b = x[1] > 0 ? v : c; v = view(m, :, 2);
              r[1] = b; b .= 0.0; r[1]),
            # A field that a function writes through a view.
            :(st = (; m = copy(m)); second_centred!(st); sum(abs2, st.m)),
            :(w = zeros(3); cache = (; work = w); second_overwritten(cache, x); w),
            :(c = (; work = zeros(3, 1)); second_scaled(c, x); c.work),
            :(c = (; work = zeros(3), q = x); second_overwritten(c, x); d = merge(c, (; q = 2 .* x)); d.work),
            # The value a fold holds may be a row.
            :(r = [x .* i for i in 1:3]; t = foldl((held, q) -> begin held .*= 0.5; sum(q) > sum(held) ? q : held end, r;
                                                  init = zero(x)); r[1]),
            :(r = [x .* i for i in 1:3]; t = foldl((held, q) -> sum(q) > sum(held) ? q : held, r; init = x); t .= 0.0; r[1]),
            # Two arrays of one name in a loop that a `break` leaves with the one around it.
            :(a = copy(x); s = 0.0; for i in 1:2, v in a; a = a .+ 1; s += v; s > 100 && break; end; s),
            :(rows = [x .* i for i in 1:3]; for (k, r) in enumerate(rows); k = 1; r .+= k; end; rows[3]),
            :(r = let a = copy(x); (; p = a, q = a) end; b = r.p; b .= 0.0; r.q),
            :(a = copy(x); r = (; p = a, q = a); b = r.p; b .= 0.0; r.q),
            :(a = copy(x); r = (; p = a, q = a); b = r.p; d = r.q; b .= 0.0; d),
            :(a = copy(x); r = (; p = a, q = a); d = r.q; r.p .= 0.0; d),
            :(a = copy(x); r = [a, a]; b = r[1]; b .= 0.0; r[2]),
            :(a = copy(x); r = [a, a]; d = r[2]; r[1] .= 0.0; d),
            # The inner `a` hides the array.
            :(a = copy(x); b = a; let a = a; b .+= 1; sum(a) end; v = view(a, 1:2); v .+= 1.0; sum(a)))
        @test errors(ex)
    end
    for ex in (:(a = copy(x); f = w -> sum(w); f(a); a),
               :(a = copy(x); b = let d = copy(a); d end; b .= 0.0; a),
               :(r = [copy(x)]; q = [2 .* w for w in r]; q[1] .= 0.0; r[1]),
               :(a = copy(m); r = [copy(x), copy(x)]; for (k, v) in enumerate(eachcol(a)); r[k] = v; v .= 0.0; end; r[2]),
               :(st = (; m = copy(m), n = 2.0); v = view(st.m, :, 1); v .= 0.0; st.n + sum(v)),
               :(st = (; q = copy(x), p = copy(x)); n = second_leapt(st, 0.1); p = n.p; p .*= -1.0; st.q),
               :(s = foldl((held, v) -> begin held .+= v; held end, [x, x]; init = zeros(3)); s .+ x),
               :(a = copy(m); r = a'[:, 1]; r .= 0.0; a),
               :(a = copy(x); r = (; p = a, q = a, n = 2.0); b = r.p; b .= 0.0; r.n),
               :(r = (; p = copy(x), q = copy(x)); b = r.p; d = r.q; b .= 0.0; r.q .+ d),
               :(a = copy(m); r = vec(a[1:2, :]); r .= 0.0; a),
               :(r = [copy(x)]; q = first(r)[1:2]; q .= 0.0; r[1]))
        @test !errors(ex)
    end
end

@traceable function written_in_jax_second_rebound_input(x)
    x .+= 1
    x = x ./ 2
    sum(x)
end
@kernel jax_second_rebound_input(x::Vector{Float64}) = begin
    z = written_in_jax_second_rebound_input(x)
    y = x .+ z
end
@traceable function written_in_jax_second_perhaps_input(x)
    w = zeros(3)
    u = sum(x) > 0 ? x : w
    u .+= 1.0
    sum(u)
end
@kernel jax_second_perhaps_input(x::Vector{Float64}) = begin
    z = written_in_jax_second_perhaps_input(x)
    y = x .+ z
end
@traceable function written_in_jax_second_perhaps_rebound(x)
    if x[1] > 0
        x = copy(x)
    end
    x .+= 1.0
    sum(x)
end
@kernel jax_second_perhaps_rebound(x::Vector{Float64}) = begin
    z = written_in_jax_second_perhaps_rebound(x)
    y = x .+ z
end
@traceable function written_in_jax_second_own_let(x)
    s = let x = copy(x)
        x .-= 1.0
        sum(x)
    end
    x .+= s
    s
end
@kernel jax_second_own_let(x::Vector{Float64}) = begin
    z = written_in_jax_second_own_let(x)
    y = x .+ z
end
# Each arm and each pass writes an array it made.
@kernel jax_second_own_arrays(x::Vector{Float64}) = begin
    z = begin
        s = 0.0
        if sum(x) > 1
            x = copy(x)
            x ./= sum(x)
            s += x[1]
        end
        for k in 1:2
            x = 2 .* x
            x[1] = 0.0
        end
        s + sum(x)
    end
    y = x .+ z
end
@testset "jax_source: an input that a statement writes before it names another array" begin
    second_compared(jax_second_own_arrays, [1.0, 3.0, 4.0])
    for spec in (jax_second_rebound_input, jax_second_perhaps_input, jax_second_perhaps_rebound, jax_second_own_let)
        @test_throws "writes into `x`, which the kernel reads afterwards" jax_source(spec; want = :y)
    end
end

# A helper that calls itself, through its method for the entries of the rows, and
# one that returns an empty literal.
@traceable function jax_second_added(cells::AbstractVector{<:Number}, w)
    for (k, c) in enumerate(cells)
        w[k] += c
    end
    sum(w)
end
@traceable function jax_second_added(rows::AbstractVector{<:AbstractVector}, w)
    out = zeros(length(first(rows)))
    for i in eachindex(out)
        cells = map(r -> r[i], rows)
        out[i] = jax_second_added(cells, w)
    end
    out
end
@traceable jax_second_none(x) = Float64[]
@kernel jax_second_self_call(x::Vector{Float64}) = begin
    y = let w = copy(x)
        v = w
        s = jax_second_added([x, 2 .* x], w)
        [s; v; jax_second_none(x)]
    end
end
@testset "jax_source: helpers that call themselves or return nothing" begin
    second_compared(jax_second_self_call, [1.0, 3.0, 4.0])
end
