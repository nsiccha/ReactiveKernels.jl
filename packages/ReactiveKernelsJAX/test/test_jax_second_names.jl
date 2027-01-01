using LinearAlgebra: Diagonal, Symmetric
import ReactiveKernelsJAX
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
    complete(ex) = ReactiveKernelsJAX._jax_complete_writes(ex, [:x],
        head -> ReactiveKernelsJAX._jax_static_callee(@__MODULE__, head, ()))
    for ex in (:(b = x; b .+= 1; b), :(a = zeros(3, 2); v = view(a, :, 1); sum(v)),
               :(a = copy(x); a .+= 1; a[1] = 2.0; sum(a)),
               :(a = zeros(3, 2); for k in 1:2; a[:, k] = x; end; sum(a)))
        @test complete(ex) === ex
    end
    ex = :(a = copy(x); b = a; b .+= 1; a)
    @test complete(ex) !== ex
    # Whether a helper writes an argument is asked before its type is known.
    writes(f, k) = ReactiveKernelsJAX._jax_may_write(f, k, Dict{Tuple{Any,Int},Bool}())
    @test writes(second_clear_start!, 1) && writes(second_halve!, 1)
    @test !writes(second_gathered, 1) && !writes(second_scratch, 1)
end

@traceable second_run(f) = f()
@traceable second_apply(f, a) = f(a)
@traceable second_write_rows!(rows) = begin
    s = 0.0
    for q in rows
        q[1] = 7.0
        s += q[2]
    end
    s
end
@traceable second_literal(x) = begin
    y = 2 .* x
    z = 3 .* x
    t = second_write_rows!([y, z])
    t + 10y[1]
end
@traceable second_returned(x) = begin
    v = 2 .* x
    r = second_run(() -> v)
    r[1] = 9.0
    10v[1] + r[1]
end
@traceable second_returned_row(x) = begin
    rows = [2 .* x, 3 .* x]
    r = second_apply(q -> q[1], rows)
    r[1] = 9.0
    10rows[1][1] + r[1]
end
@traceable second_fresh(x) = begin
    v = 2 .* x
    r = second_apply(q -> 2 .* q, v)
    r[1] = 9.0
    10v[1] + r[1]
end
@testset "a function writes a list literal or returns an array from its callback" begin
    cases = NamedTuple[]
    for f in (second_literal, second_returned, second_returned_row, second_fresh)
        kernel = @eval @kernel $(Symbol(:kernel_for_, f))(s::Float64, x::Vector{Float64}) = begin
            q = $f(x)
            total = s * q
            return total
        end
        for data in ((), (:x,))
            push!(cases, (; name = "$f, data = $data", kernel, args = (2.0, [0.5, 1.5, -0.25, 2.0]),
                           have = (:s, :x), want = :total, data, grad = true))
        end
    end
    rk_jax_test_cases(cases)
end

@traceable second_change_lengths(x) = begin
    r = [copy(x), 2 .* x]
    r[1] = x[1:2]
    t = [x[1:1], x[1:2]]
    t[2] = x[1:4]
    sum(r[1]) + sum(t[2]) + length(r[1]) + 10length(t[2]) + t[1][1]
end
@traceable second_sum_plus(q) = sum(+q)
@traceable second_read_view(x) = second_sum_plus(view(x, 1:3))
@traceable second_pipe(x) = begin
    rows = [2 .* x, 3 .* x]
    a = rows .|> sum .|> abs
    b = x .|> abs .|> sqrt
    a[1] + a[2] + b[1] + b[2]
end
@testset "replacement slices keep their lengths and dotted pipes call their functions" begin
    cases = NamedTuple[]
    for f in (second_change_lengths, second_read_view, second_pipe)
        kernel = @eval @kernel $(Symbol(:kernel_for_, f))(s::Float64, x::Vector{Float64}) = begin
            q = $f(x)
            total = s * q
            return total
        end
        for data in ((), (:x,))
            push!(cases, (; name = "$f, data = $data", kernel, args = (2.0, [0.5, 1.5, -0.25, 2.0]),
                           have = (:s, :x), want = :total, data, grad = true))
        end
    end
    rk_jax_test_cases(cases)
end

# These forms used to emit code which left an earlier value in the caller,
# or failed in Python. An unsupported write must fail during export.
@traceable second_kw_store(; o) = begin w = o.v; w[1] = 7.0; w[2] end
@traceable second_tuple_store(o) = begin w = o[1]; w[1] = 7.0; w[2] end
@traceable second_vararg_store(xs...) = begin w = xs[1]; w[1] = 7.0; w[2] end
@traceable second_pick(a, b) = b
@traceable second_same(a) = a
@traceable second_shadow_copy(a) = begin copy = second_same; a = copy(a); a[1] = 9.0; a[2] end
@traceable second_store_picked!(q) = begin q[1] = 7.0; q[2] end
@traceable second_shallow(a) = begin a = copy(a); a[1][1] = 9.0; a[2][1] end
@traceable second_callback_rows(f, rows) = [f(r) for r in rows]
@traceable second_plus_helper(a) = begin b = +a; b[1] = 9.0; b[2] end
@traceable second_last!(v) = begin v[end] = 0.0; nothing end
@testset "a caller would read an old value or the emitted call would fail" begin
    bodies = (
        keyword = :(begin o = (; v = 2 .* x); t = second_kw_store(; o); t + o.v[1] end),
        tuple_arg = :(begin o = (; v = 2 .* x); t = second_tuple_store(o); t + o.v[1] end),
        vararg = :(begin y = 2 .* x; t = second_vararg_store(y, x); t + 10y[1] end),
        splatted = :(begin y = 2 .* x; t = (3 .* x, y); u = second_store_picked!(second_pick(t...)); y[1] + u end),
        shallow = :(begin a = [2 .* x, 3 .* x]; t = second_shallow(a); t + a[1][1] end),
        shadowed = :(begin y = 2 .* x; t = second_shadow_copy(y); t + 10y[1] end),
        callback = :(begin a = [2 .* x, 3 .* x]; second_callback_rows(q -> (q[1] = 9.0; q[2]), a); a[1][1] end),
        piped = :(begin rows = [2 .* x, 3 .* x]; g = [rows]; y = g .|> (rr -> sum(second_store_picked!, rr)); rows[1][1] end),
        nested = :(begin
            rows = [2 .* x, 3 .* x]
            g = [rows]
            cb = rr -> sum(second_store_picked!, rr)
            y = cb.(g)
            rows[1][1]
        end),
        growing = :(begin v = copy(x); push!(v, 1.0); r = second_run(() -> v); push!(v, 2.0); length(r) + 10length(v) end),
        view_arg = :(begin v = 2 .* x; t = second_plus_helper(view(v, 1:3)); t + v[1] end),
        view_field = :(begin v = 2 .* x; o = (; w = view(v, 1:3)); u = +o.w; u[1] = 9.0; v[1] + u[1] end),
        captured = :(begin
            v = 2 .* x
            w = map(1:2) do k
                s = 0.0
                for q in v
                    s = 2s + q
                    second_last!(v)
                end
                s + k
            end
            sum(w) + v[4]
        end),
    )
    for (name, body) in pairs(bodies)
        f = Symbol(:second_case_, name)
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:second_fail_, name))(s::Float64, x::Vector{Float64}) = begin
            q = $f(x)
            total = s * q
            return total
        end
        for data in ((), (:x,))
            @test_throws JAXEmissionError jax_source(k; have = (:s, :x), want = :total, data)
        end
    end
end

# The call through f may have left its arguments sharing an array. Whether
# the next call can change one of them depends on what x holds.
@traceable second_keep(v, x) = v
@traceable second_record_value(m, x) = m.v
@traceable second_through(x, f, m) = f(m, x)
@traceable second_weights(x, f, m) = begin
    c = zeros(2)
    c[1] = second_through(x, f, m)
    c
end
@traceable second_set_first(x, c, at) = begin
    z = x[at]
    z[1] = c[1]
    z
end
@traceable second_select(x, at, f, m) = begin
    c = second_weights(x, f, m)
    second_set_first(x, c, at)
end
@traceable second_update_mixed!(x, at) = begin
    z = x[at]
    z[1] = 4.0
    x[at] .= 2.0
    nothing
end
@kernel jax_second_selection(x::Vector{Float64}, at::Vector{Int}) = begin
    selected = second_select(x, at, second_keep, 2.0)
    total = sum(x) + sum(selected)
    span = second_select(x, 1:2, second_record_value, (; v = 2.0, other = 2 .* x))
    shared = let rows = [copy(x), copy(x)], other = rows
        second_set_first(rows, [2.0], 1)
        other[1]
    end
    mixed = let a = copy(x), b = a
        second_update_mixed!(a, at)
        b
    end
end
@kernel jax_second_selection_bound(t::Float64, x::Vector{Float64}, at::Vector{Int}) = begin
    s = t * sum(second_select(x, at, second_keep, 2.0))
end
@testset "jax_source: a helper writes into a selection or a shared row" begin
    x, at = [1.0, 3.0], [2, 1]
    kernel = jax_second_selection
    @test prepare(kernel; want = :selected)(x, at) == [2.0, 1.0]
    @test jax_source(kernel; want = (:selected, :span)) isa JAXSource
    traced = [(; name = string(want), kernel, have = (:x, :at), want, data = (), args = (x, at), grad = false)
              for want in (:selected, :span, :shared, :mixed)]
    repeated = (; name = "repeated index", kernel, have = (:x, :at), want = :total, data = (),
                  args = (x, [2, 1, 1]), grad = [3.0, 1.0])
    bound = (; name = "prepare_data", kernel = jax_second_selection_bound, have = (:t, :x, :at), want = :s,
               data = (:x, :at), args = (3.0, x, at), grad = 3.0)
    rk_jax_test_cases([traced; repeated; bound])
end

# Each helper calls the previous two. The source grows by two calls per
# level, even though following every path to the store grows much faster.
@traceable second_chain_pair(x, y) = x + y
@traceable second_chain1(d, q) = begin d[1] = q; q end
@traceable second_chain2(d, q) = second_chain1(d, q)
for i in 3:20
    @eval @traceable $(Symbol(:second_chain, i))(d, q) =
        second_chain_pair($(Symbol(:second_chain, i - 1))(d, q), $(Symbol(:second_chain, i - 2))(d, q / 2))
end
@traceable second_chain_result(x) = begin
    d = copy(x)
    s = second_chain12(d, x[1])
    d[1] + s
end
@kernel second_chain_kernel(t::Float64, x::Vector{Float64}) = begin
    s = second_chain_result(x)
    total = t * s
    return total
end
@testset "jax_source: repeated calls to helpers that write" begin
    writes(f) = ReactiveKernelsJAX._jax_may_write(f, 1, Dict{Tuple{Any,Int},Bool}())
    # Warm both paths. Compare allocation, independent of host load.
    @test writes(second_chain12) && writes(second_chain20)
    short = @allocated writes(second_chain12)
    long = @allocated writes(second_chain20)
    @test long <= 3 * short
    rk_jax_test_cases([(; name = "returned value and last write", kernel = second_chain_kernel,
                         have = (:t, :x), want = :total, data = (:x,), args = (2.0, [0.5]), grad = true)])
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
# The statement's own store, into an array it is given back.
@traceable second_itself(x) = x
@kernel jax_second_given_back(x::Vector{Float64}) = begin
    z = begin
        u = second_itself(x)
        u .+= 1
        sum(u)
    end
    y = x .+ z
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
    @test occursin("`second_raised` writes its argument `x` in place", refused(jax_second_input))
    @test occursin("writes into `x`, which the kernel reads afterwards", refused(jax_second_given_back))
end

# The view gets a name of its own, through which `a` has the new entries.
@testset "jax_source: a function writes into a view without a name" begin
    source = jax_source(jax_second_views; want = :y)
    if rk_jax_available()
        x = [0.5, -1.0, 2.0]
        @test rk_jax_evaluate(source, :kernel, (x,)).value == prepare(jax_second_views; want = :y)(x)
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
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
    for spec in (jax_second_mapped, jax_second_moved, jax_second_nested,
                 jax_second_reshaped)
        @test occursin(r"shares, and `[as]` is read afterwards|mutates the outer local `a`", refused(spec))
    end
    @test occursin("writes into an array that `rows` shares", refused(jax_second_twice))
    @test occursin("passes `a` to a local function that writes into it", refused(jax_second_local))
    @test occursin("`second_raised` writes `x` in place, a value this computation receives", refused(jax_second_branch_input))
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
    pass() = ReactiveKernelsJAX._jax_complete_writes(many, [:x], head -> ReactiveKernelsJAX._jax_static_callee(@__MODULE__, head, ()))
    pass()
    @test (@elapsed pass()) < 5
end

# Rewriting the source comes to an end: `a = value` needs no more names, and names that are
# made from each other are followed together.
@testset "jax_source: names given again in nested loops end" begin
    again = :(let a = copy(x), b = 2 .* x, rows = [copy(x), 2 .* x], s = 0.0, either = t -> t ? a : b
        let b = rows[1]
            s += sum(b)
        end
        for (i, e) in pairs(b), j in 1:2
            a = either(s > 55.0)
            s += i * e
        end
        s + sum(a)
    end)
    chained = Expr(:block, :(a0 = [copy(x), 2 .* x]), Any[:($(Symbol(:a, k)) = [$(Symbol(:a, k - 1))[1], a0[2]]) for k in 1:20]...,
                   :(for k in 1:2; a0[k] = a20[1]; end), :(u = a20[1]), :(u .+= 1), :(sum(a0[2])))
    for source in (again, chained)
        @test (@elapsed ReactiveKernelsJAX._jax_complete_writes(source, [:x], head -> ReactiveKernelsJAX._jax_static_callee(@__MODULE__, head, ()))) < 20
    end
end

# What the pass leaves as an error for the translation, by the source alone.
@testset "jax_source: stores that are errors where the other name is read" begin
    errors(ex) = begin
        found = Any[]
        completed = ReactiveKernelsJAX._jax_complete_writes(Base.remove_linenums!(ex), [:x, :m],
            head -> ReactiveKernelsJAX._jax_static_callee(@__MODULE__, head, ()))
        ReactiveKernelsJAX._jax_each_added(a -> a.statement === nothing && push!(found, a), completed)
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
               # A store somewhere in the array that a slice is a copy of.
               :(a = copy(m); b = copy(x); for j in 1:2; b = view(a, :, 2); c = a[:, 2]; end; b .+= 3; x),
               :(r = [copy(x)]; q = first(r)[1:2]; q .= 0.0; r[1]))
        @test !errors(ex)
    end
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
@testset "jax_source: an input whose name a statement gives to an array of its own" begin
    second_compared(jax_second_own_arrays, [1.0, 3.0, 4.0])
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

# One array under two names of the function that is called with it.
@traceable second_add_sum!(u, v) = begin
    u .+= 1
    sum(v)
end
@traceable second_add_both!(u, v) = begin
    u .+= 1
    v .*= 2
    nothing
end
@traceable second_add_three!(u, v, z) = begin
    u .+= z[1]
    v .*= 2
    sum(z)
end
@traceable second_outer!(u, v) = begin
    s = second_add_sum!(u, v)
    s + sum(v)
end
@traceable second_first_row!(rows, q) = begin
    rows[1] .+= 1
    sum(q)
end
@traceable second_swap!(p, q) = begin
    held = copy(p)
    p .= q
    q .= held
    nothing
end
@traceable second_by_keyword!(u; v, by = 1.0) = begin
    u .+= by
    sum(v)
end
@traceable second_by_default!(u, by = 1.0; v) = begin
    u .+= by
    sum(v)
end
@traceable second_of_rest!(u, vs...) = begin
    u .+= 1
    sum(vs[1])
end
@kernel jax_second_given(x::Vector{Float64}, m::Matrix{Float64}) = begin
    twice = let a = copy(x)
        s = second_add_sum!(a, a)
        s + sum(a)
    end
    both = let a = copy(x)
        second_add_both!(a, a)
        a
    end
    other_name = let a = copy(x), b = a
        s = second_add_sum!(b, a)
        s .+ a
    end
    three = let a = copy(x), b = a
        s = second_add_three!(a, b, a)
        s .+ a
    end
    apart = let a = copy(x), b = copy(x)
        s = second_add_sum!(a, b)
        s += second_add_sum!(a, a)
        s .+ b
    end
    through = let a = copy(x)
        second_outer!(a, a)
    end
    looped = let a = copy(x), s = 0.0
        for i in 1:2
            s += second_add_sum!(a, a)
        end
        s + sum(a)
    end
    # Columns, one column twice, and a column with its matrix.
    two_columns = let a = copy(m), p = view(a, :, 1), q = view(a, :, 2)
        s = second_add_sum!(p, q)
        s .+ vec(a)
    end
    one_column = let a = copy(m), j = 1, k = 1, p = view(a, :, j), q = view(a, :, k)
        s = second_add_sum!(p, q)
        s .+ vec(a)
    end
    in_matrix = let a = copy(m), p = view(a, :, 1)
        s = second_add_sum!(p, a)
        s += second_add_sum!(a, p)
        s .+ vec(a)
    end
    swapped = let a = copy(m), p = view(a, :, 1), q = view(a, :, 2)
        second_swap!(p, q)
        vec(a)
    end
    # A row with its list.
    row = let r = [copy(x), 2 .* x], q = r[1]
        s = second_first_row!(r, q)
        s .+ r[1] .+ q
    end
    rows = let r = [copy(x), 2 .* x], q = r[1], s = 0.0
        for p in r
            s += second_add_sum!(p, q)
        end
        s .+ q
    end
    keyword = let a = copy(x)
        s = second_by_keyword!(a; v = a)
        s + second_by_default!(a, 2.0; v = a)
    end
    rest = let a = copy(x), b = copy(x)
        second_of_rest!(a, b, x)
    end
end
@testset "jax_source: one array given to a function for two arguments" begin
    native = second_compared(jax_second_given, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.twice == 22.0
    @test native.both == [4.0, 8.0, 10.0]
    @test native.swapped == [1.0, 1.0, 3.0, 4.0, 2.0, 5.0]
end

# What a local function returns may be an argument, or an array around it.
@kernel jax_second_returned(x::Vector{Float64}, m::Matrix{Float64}) = begin
    argument = let a = copy(x), f = w -> w
        b = f(a)
        b .+= 1
        a
    end
    written_before = let a = copy(x), f = w -> w
        b = f(a)
        a .+= 1
        b
    end
    column = let a = copy(m), f = k -> view(a, :, k)
        p = f(1)
        q = f(2)
        p .+= 1
        q .*= 2
        vec(a)
    end
    entry = let r = [copy(x), 2 .* x], f = k -> r[k]
        b = f(1)
        b .+= 1
        r[1]
    end
    block = let a = copy(x), f = w -> begin
            t = 2.0
            w
        end
        b = f(a)
        b .+= 1
        a
    end
    pair = let a = copy(x), f = w -> (w, 2.0)
        (b, t) = f(a)
        b .+= t
        a
    end
    another = let a = copy(x), f = w -> w, g = w -> f(w)
        b = g(a)
        b .+= 1
        a
    end
    in_place = let a = copy(x), b = (w -> w)(a)
        b .+= 1
        a
    end
    new = let a = copy(x), f = w -> w .+ 1
        b = f(a)
        b .+= 1
        a .+ b
    end
end
@testset "jax_source: the array that a local function returns" begin
    native = second_compared(jax_second_returned, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.argument == [2.0, 4.0, 5.0]
    @test native.column == [5.0, 3.0, 6.0, 2.0, 2.0, 6.0]
end

@kernel jax_second_together(x::Vector{Float64}, m::Matrix{Float64}) = begin
    zipped = let a = copy(x), b = a, s = 0.0
        for (u, v) in zip(a, x)
            b .+= 1
            s += u * v
        end
        s
    end
    zipped_itself = let a = copy(x), s = 0.0
        for (u, v) in zip(a, a)
            a .+= 1
            s += u * v
        end
        s
    end
    zipped_rows = let r = [x .* i for i in 1:2]
        for (q, y) in zip(r, [2.0, 3.0])
            q .*= y
        end
        r[1] .+ r[2]
    end
    one_list = let r = [copy(x), 2 .* x], s = 0.0
        for (p, q) in zip(r, r)
            p .*= 0.5
            s += sum(q)
        end
        s
    end
    numbered = let r = [copy(x), 2 .* x], s = 0.0
        for (k, (q, y)) in enumerate(zip(r, x))
            q .*= y
            s += k
        end
        s .+ r[1] .+ r[2]
    end
    nested = let r = [copy(x), 2 .* x], s = 0.0
        for (q, y) in zip(r, x), (p, z) in zip(r, x)
            q .*= y
            s += sum(p) * z
        end
        s
    end
    columns = let a = copy(m), s = 0.0
        for (q, y) in zip(eachcol(a), [2.0, 3.0])
            q .*= y
            s += sum(q)
        end
        s .+ vec(a)
    end
    positions = let a = copy(x), s = 0.0
        for (i, v) in zip(eachindex(a), x)
            a[i] = i * v
        end
        for (i, v) in zip(1:2, x)
            s += i * v
        end
        s .+ a
    end
    # The tuple holds numbers, so the arrays stay apart.
    tuples = let a = copy(x), c = 3 .* x, r = [a, c], k = 1, s = 0.0
        for t in zip(a, c)
            s += t[1] * t[2]
        end
        r[k] .= 1.0
        s .+ a
    end
    paired = let a = copy(x), b = a, s = 0.0
        for (i, v) in pairs(a)
            b .+= 1
            s += i * v
        end
        s
    end
    paired_rows = let r = [copy(x), 2 .* x], s = 0.0
        for (k, q) in pairs(r)
            q .*= k
            s += sum(q)
        end
        s .+ r[1] .+ r[2]
    end
    paired_made = let s = 0.0
        for (i, v) in pairs(2 .* x)
            s += i * v
        end
        s
    end
end
@testset "jax_source: loops over `zip` and `pairs` whose bodies write" begin
    native = second_compared(jax_second_together, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.zipped == 2.0 * 1 + 5.0 * 3 + 7.0 * 4 - (1 + 3 + 4)
    @test native.zipped_rows == 8.0 .* [1.0, 3.0, 4.0]
    @test native.paired == 1.0 + 2 * 4.0 + 3 * 6.0
end

# A local function reads what is around it as that is when it is called.
@traceable second_calls(f, i) = f(i)
@kernel jax_second_functions(x::Vector{Float64}, m::Matrix{Float64}) = begin
    stored = let a = copy(x), f = i -> a[i]
        a .+= 1
        f(1)
    end
    number = let a = copy(x), k = 1, f = i -> a[i + k]
        k = 2
        f(1)
    end
    rebound = let a = copy(x), f = i -> a[i]
        a = 2 .* a
        f(1)
    end
    other_name = let a = copy(x), b = a, f = i -> a[i] + b[i]
        b .+= 1
        f(1)
    end
    looped = let a = copy(x), f = i -> a[i], s = 0.0
        for i in 1:3
            a .+= 1
            s += f(i)
        end
        s
    end
    running = let a = copy(x), s = 0.0, f = i -> a[i] + s
        for i in 1:3
            s += f(i)
        end
        s
    end
    branch = let a = copy(x), f = i -> a[i]
        if sum(a) > 1
            a .+= 1
        end
        f(1)
    end
    of_another = let a = copy(x), f = i -> a[i], g = i -> 2 * f(i)
        a .+= 1
        g(1)
    end
    mapped = let a = copy(x), f = i -> a[i]
        a .+= 1
        map(i -> f(i) + 1, 1:3)
    end
    renamed = let a = copy(x), f = i -> a[i], g = f
        a .+= 1
        g(1) + second_calls(f, 2)
    end
    long = let a = copy(x), f = function (i)
            a[i]
        end
        a .+= 1
        s = f(1)
        a .*= 2
        s + f(1)
    end
    column = let a = copy(m), f = k -> view(a, :, k)
        a .+= 1
        b = f(1)
        b .+= 1
        vec(a)
    end
    unchanged = let a = copy(x), f = i -> a[i]
        s = f(1)
        a .+= 1
        s
    end
end
@testset "jax_source: local functions read what has changed since" begin
    native = second_compared(jax_second_functions, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.stored == 2.0
    @test native.number == 4.0
    @test native.unchanged == 1.0
end

@traceable second_use(f, u) = begin
    s = f(u)
    s + sum(u)
end
@traceable second_only_calls(f, u) = f(u)
@traceable second_grow!(f) = begin
    b = f(1)
    b .+= 1
    nothing
end
@kernel jax_second_handed_on(x::Vector{Float64}) = begin
    y = let a = copy(x), b = 2 .* x, f = w -> begin
            w .+= 1
            sum(w)
        end
        s = second_only_calls(f, a)
        s .+ b
    end
end

# Functions whose definitions the source of a call does not show: made by another
# function, in a record, under another name, or given on.
@traceable second_scaling(c) = w -> c * sum(w)
@traceable second_filling(c) = w -> begin
    w .= c
    1.0
end
@traceable second_kept_reader(c) = begin
    a = [c, 2c]
    f = i -> a[i]
    a .+= 1
    f
end
@traceable second_bump!(u) = begin
    u .+= 1
    sum(u)
end
@traceable second_calls_by_keyword(u; f) = f(u)
@traceable second_writes_keyword!(u; v) = begin
    u .+= 1
    v .*= 2
    sum(u) + sum(v)
end
@traceable second_calls_field(o, u) = begin
    s = o.read(u)
    s + sum(u)
end
@traceable second_renames(f, u) = begin
    g = f
    s = g(u)
    s + sum(u)
end
@traceable second_in_record(f, u) = begin
    o = (; f, k = 1)
    s = o.f(u)
    s + sum(u)
end
@traceable second_in_tuple(f, u) = begin
    (g, k) = (f, 1)
    s = g(u)
    s + sum(u)
end
@traceable second_later(f, u) = begin
    s = second_calls_times(f, u, second_bump!(u))
    s + sum(u)
end
@traceable second_calls_times(f, u, t) = f(u) * t
@traceable second_next!(k) = begin
    k .+= 1
    nothing
end
@traceable second_field_column!(v, st) = begin
    v .+= 1
    sum(st.p) + 10 * sum(st.q)
end
@traceable second_two_fields!(v, st) = begin
    v .+= 1
    sum(st.p) - sum(st.q)
end
@kernel jax_second_held(x::Vector{Float64}, m::Matrix{Float64}) = begin
    # A function that only reads leaves the arrays as they are.
    made = let a = copy(x), g = second_scaling(2.0)
        s = g(a)
        s += second_only_calls(g, a) + second_only_calls(second_scaling(3.0), a)
        s + sum(a)
    end
    reading_field = let a = copy(x), o = (; read = w -> 2 * sum(w), write = w -> begin
                w .+= 1
                sum(w)
            end)
        second_calls_field(o, a) + o.read(a) + sum(a)
    end
    wrapped = let a = copy(x), g = second_scaling(2.0), f = w -> g(w) + 1
        s = second_only_calls(f, a)
        s + sum(a)
    end
    # What a function with a name wrote reaches the other names of the array.
    renamed = let a = copy(x), b = a, h = second_bump!
        s = h(a)
        s + 10 * sum(b)
    end
    given_on = let a = copy(x), b = a
        s = second_only_calls(second_bump!, a) + second_calls_by_keyword(a; f = second_bump!)
        s + 10 * sum(b)
    end
    in_record = let a = copy(x), b = a, o = (; f = second_bump!, k = 1)
        s = o.f(a)
        s + 10 * sum(b) + 100 * sum(a)
    end
    # A function that writes may, where nothing reads the array afterwards.
    not_read = let a = copy(x), s = sum(a), g = second_filling(2.0)
        s + g(a)
    end
    where_written = let a = copy(x)
        s = sum(a)
        s + (w -> begin
            w .+= 1
            sum(w)
        end)(a)
    end
    # The two calls give the function views of two fields.
    fields = let st = (; p = copy(m), q = copy(m)), v = view(st.q, :, 1), w = view(st.p, :, 1)
        s = second_field_column!(v, st)
        s + 100 * second_field_column!(w, st)
    end
    # The function is the value of a block, a field, or hidden by another name.
    ends_a_block = let g = let a = copy(x), f = i -> a[i]
            a .+= 1
            f
        end
        g(1)
    end
    ends_a_function = let g = second_kept_reader(3.0)
        g(1)
    end
    a_field = let a = copy(x), f = i -> a[i]
        a .+= 1
        r = (; f = f, k = 1)
        r.f(r.k)
    end
    hidden = let a = copy(x), f = i -> a[i]
        a .+= 1
        s = sum(map(f -> f + 1, x)) + f(1)
        s + (let f = 2.0
            f
        end)
    end
end
# What a function gives the function that it is given: a new array, one of its own
# arguments, or an entry of one in each pass of a loop.
@traceable second_with_buffer(f, a) = begin
    b = zero(a)
    f(b)
end
@traceable second_around_buffer(f, a) = second_with_buffer(f, a) + 1
@traceable second_buffer_and(f, a) = begin
    b = zero(a)
    f(b, a)
end
@traceable second_calls_both(f, u, v) = f(u, v)
@traceable second_calls_swapped(f, u, v) = f(v, u)
@traceable second_each_column(f, a) = begin
    s = 0.0
    for k in axes(a, 2)
        s += f(view(a, :, k))
    end
    s
end
@traceable second_each_row(f, rows) = begin
    s = 0.0
    for k in 1:2
        s += f(rows[k])
    end
    s
end
@kernel jax_second_buffers(x::Vector{Float64}, m::Matrix{Float64}) = begin
    buffer = let a = copy(x)
        s = second_with_buffer(w -> begin
            w .= 2.0
            sum(w)
        end, a)
        s + second_around_buffer(w -> begin
            w .+= 1
            sum(w)
        end, a) + sum(a)
    end
    filled = let a = copy(x), b = 2 .* x
        s = second_buffer_and((w, v) -> begin
            w .= v
            sum(w)
        end, a)
        s += second_calls_both((w, v) -> begin
            w .+= v
            sum(w)
        end, b, a)
        s + sum(a)
    end
    # A function with a name of its own, which writes the first that it is given.
    first_only = let a = copy(x), b = 2 .* x, c = 3 .* x, f = (p, q) -> begin
            p .+= 1
            sum(p .* q)
        end
        s = second_calls_both(f, b, a) + second_calls_swapped(f, a, c)
        s + sum(a)
    end
    columns = let a = copy(m), f = w -> begin
            w .+= 1
            sum(w)
        end, s = 0.0
        for k in 1:2
            s += f(view(a, :, k))
        end
        s
    end
    given_columns = let a = copy(m)
        second_each_column(w -> begin
            w .*= 2
            sum(w)
        end, a)
    end
    summed_columns = let a = copy(m), f = w -> begin
            w .+= 1
            sum(w)
        end
        sum(k -> f(view(a, :, k)), 1:2) + sum([f(view(m, :, k) .* 2) for k in 1:2])
    end
    rows = let r = [copy(x), 2 .* x]
        second_each_row(w -> begin
            w .+= 1
            sum(w)
        end, r)
    end
    # The names of functions: a field, one in another scope, and one that a record holds.
    field = let a = copy(x), b = a, o = (second_bump! = sum, k = 1)
        s = second_bump!(a)
        s + o.k + 10 * sum(b)
    end
    other_scope = let a = copy(x), b = a, t = let second_bump! = second_scaling(2.0)
            second_bump!(x)
        end
        s = second_bump!(a)
        s + t + 10 * sum(b)
    end
    named_in_let = let a = copy(x), b = a, t = let second_bump! = sum
            second_bump!(x)
        end
        s = second_bump!(a)
        s + t + 10 * sum(b)
    end
    readers = let a = copy(x), o = (; f = w -> sum(w), g = w -> 2 * sum(w))
        s = o.f(a) + o.g(a)
        s + sum(a)
    end
    # Only the function knows whether it writes the array of a view's index.
    index = let a = copy(m), k = [1, 2], o = (; f = w -> sum(w), n = 1), p = view(a, :, k[1])
        s = o.f(k)
        p .+= 1
        s + sum(a)
    end
end
@testset "jax_source: what a function gives the function that it is given" begin
    native = second_compared(jax_second_buffers, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.buffer == 18.0
    @test native.named_in_let == 129.0 # sum(x) + 11sum(x .+ 1)
    @test native.columns == native.given_columns - 10
    @test native.readers == 32.0
end

@testset "jax_source: functions that the call does not show" begin
    native = second_compared(jax_second_held, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.made == 64.0
    @test native.renamed == 121.0
    @test native.ends_a_function == 4.0
end

# Julia gives a function the array itself, which a later argument may write into.
@traceable second_times(u, t) = sum(u) * t
@traceable second_times_keyword(u; t) = sum(u) * t
@kernel jax_second_ordered(x::Vector{Float64}) = begin
    name = let a = copy(x)
        second_times(a, second_bump!(a))
    end
    other_name = let a = copy(x), b = a
        second_times(b, second_bump!(a))
    end
    part = let a = copy(x)
        second_times(view(a, 1:2), second_bump!(a))
    end
    keyword = let a = copy(x)
        second_times_keyword(view(a, 1:2); t = second_bump!(a))
    end
    nested = let a = copy(x)
        second_times(view(a, 1:2), second_times(a, second_bump!(a)))
    end
    dotted = let a = copy(x)
        sum(a .+ second_bump!(a))
    end
    in_tuple = let a = copy(x), t = (a, second_bump!(a))
        sum(t[1]) + t[2]
    end
    in_record = let a = copy(x), r = (; p = view(a, 1:2), q = second_bump!(a))
        sum(r.p) + r.q
    end
    broadcast = let a = copy(x), b = copy(x)
        sum(max.(a, second_bump!(a))) + sum(max.(2 .* a, second_bump!(b)))
    end
    added = let a = copy(x)
        a .+= second_bump!(a)
        sum(a)
    end
    entry_added = let a = copy(x)
        a[1] += second_bump!(a)
        a[2:3] .+= second_bump!(a)
        sum(a)
    end
    index = let a = copy(x)
        a[Int(second_bump!(a)) - 9] + 100 * a[end - Int(second_bump!(a)) + 14]
    end
    # The body of a function reads its array after the arguments.
    in_body = let a = copy(x), f = i -> a[1] + i
        f(second_bump!(a)) + 100 * (w -> a[1] + w)(second_bump!(a))
    end
    in_block = let a = copy(x), b = 2 .* x
        second_calls_both(b, second_bump!(a)) do p, q
            sum(p) * sum(a) + q
        end
    end
    # A new array and a number are taken as they were, and so is a name that gets
    # another array.
    value = let a = copy(x)
        second_times(a .* 1, second_bump!(a)) + 1000 * (a[1] + second_bump!(a))
    end
    rebound = let a = copy(x)
        second_times(a, (a = 2 .* a; 1.0)) + 100 * sum(a)
    end
end
@testset "jax_source: an argument that a later one writes into" begin
    native = second_compared(jax_second_ordered, [1.0, 3.0, 4.0])
    @test native.name == 121.0
    @test native.part == 66.0
    @test native.added == 44.0
    @test native.index == 604.0
    @test native.rebound == 1608.0
end

# The entries of w are numbers. Treating w as a function made the last
# argument of ifelse look like a write into an array that it also reads.
@traceable second_square(x) = x * x
@traceable function second_weighted(x)
    w = second_square.(x)
    sum(ifelse.(x .> 0, w, w .* x))
end
@kernel jax_second_weighted(x::Vector{Float64}) = begin
    y = second_weighted(x)
end
@testset "jax_source: the result of a dotted helper in a fused call" begin
    # Even if marked, a call with nothing to bind must stop the ordering pass.
    ex = :(ifelse.(x .> 0, w, w .* x))
    pass = (; unordered = IdDict(ex => true), symbols = Set([:x, :w]))
    @test ReactiveKernelsJAX._jax_with_order(ex, pass) === ex

    callee = head -> ReactiveKernelsJAX._jax_static_callee(@__MODULE__, head, ())
    holds(ex) = ReactiveKernelsJAX._jax_holds_function(ex, Set{Symbol}(), Set{Symbol}(), callee, ReactiveKernels._AnyTable())
    @test !holds(:(second_square.(x)))
    @test holds(:(second_scaling.(x)))

    src = jax_source(jax_second_weighted; want = :y)
    native = prepare(jax_second_weighted; want = :y)
    inputs = (Float64[], [-2.0, 3.0], [-4.0, -1.0, 2.0, 5.0])
    if rk_jax_available()
        results = rk_jax_evaluate_cases([(; src, args = (x,), grad = true, prepare = false) for x in inputs])
        for (x, r) in zip(inputs, results)
            @test r.value == native(x)
            @test r.grad == [v > 0 ? 2v : 3v^2 for v in x]
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end

# What a method fills in, and loops whose two names are views of one array.
@traceable second_default_read(a; b = a) = begin a .+= 1; sum(b) end
@traceable second_default_part(a; b = view(a, 1:2)) = begin a .+= 1; sum(b) end
@traceable second_early(a, k) = begin k == 1 && return a; copy(a) end
@traceable second_index!(k) = begin k .+= 1; 1.0 end
@kernel jax_second_filled(x::Vector{Float64}, m::Matrix{Float64}) = begin
    keyword = let a = copy(x)
        second_default_read(a) + 100 * sum(a)
    end
    keyword_given = let a = copy(x), c = 2 .* x
        second_default_read(a; b = c) + 100 * sum(a)
    end
    part = let a = copy(x)
        second_default_part(a) + 100 * sum(a)
    end
    fused = let a = copy(x)
        sum(a .* 2 .+ second_bump!(a))
    end
    index_first = let a = copy(x), k = map(v -> 1, x)
        a[k[1]] += second_index!(k)
        a[1] + 100 * a[2] + 1000 * k[1]
    end
    neighbours = let a = copy(m)
        for i in 2:3
            p = view(a, i - 1, :)
            q = view(a, i, :)
            q .+= p
        end
        a[3, 1] + 100 * a[3, 2]
    end
    both_elements = let r = [copy(x), 2 .* x], c = r[2], s = 0.0
        for (e, t) in zip(c, c)
            for (q, t) in zip(r, [2.0, 3.0])
                q .*= t
            end
            s += e * t
        end
        s
    end
    # The index array is written, and the view is not used afterwards.
    index_done = let a = copy(m), k = map(v -> 1, x), o = (; f = second_index!, n = 1), p = view(a, :, k[1])
        s = sum(p)
        s += o.f(k)
        s + 100 * k[1]
    end
end
@testset "jax_source: defaults and two views of one array" begin
    native = second_compared(jax_second_filled, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.keyword == 1111.0
    @test native.part == 1106.0
    @test native.index_first == 2302.0
    @test native.neighbours == 511.0
    @test native.both_elements == 5512.0
end

# A statement of a kernel, with a function that reads its input or writes into it.
@kernel jax_second_statement_reads(x::Vector{Float64}) = begin
    z = 2 .* x
    s = let g = second_scaling(2.0)
        g(z)
    end
    y = s + sum(z)
end
@kernel jax_second_statement_writes(x::Vector{Float64}) = begin
    z = 2 .* x
    s = let g = second_filling(2.0)
        g(z)
    end
    y = s + sum(z)
end
@testset "jax_source: a kernel's statement gives an input to such a function" begin
    @test second_compared(jax_second_statement_reads, [1.0, 3.0, 4.0]).y == 48.0
    err = try jax_source(jax_second_statement_writes; want = :y) catch e; e end
    @test err isa JAXEmissionError
    @test occursin("passes `z` to a local function that writes into it", sprint(showerror, err))
end
# The call that writes gives its result to the name that it wrote through.
@traceable second_twice!(u) = begin u .+= 1; 2 .* u end
@traceable second_total!(u) = begin u .+= 1; sum(u) end
@kernel jax_second_rebound(x::Vector{Float64}) = begin
    array = let a = copy(x), b = a
        b = second_twice!(b)
        sum(b) + 100 * sum(a)
    end
    number = let a = copy(x), b = a
        b = second_total!(b)
        b + 100 * sum(a)
    end
    parts = let a = copy(x), s = 0.0
        for k in 1:2
            b = view(a, k:k+1)
            b = second_total!(b)
            s += b
        end
        s + 100 * sum(a)
    end
    pair = let a = copy(x), b = a, c = 2 .* x
        (b, c) = (second_twice!(b), second_twice!(c))
        sum(b) + 100 * sum(a) + 1000 * sum(c)
    end
    scope = let a = copy(x), b = a
        let b = second_total!(b)
            b + 100 * sum(a)
        end
    end
    binding = let a = copy(x), b = a, b = second_total!(b)
        b + 100 * sum(a)
    end
    branch = let a = copy(x), b = a
        if sum(x) > 1
            b = second_twice!(b)
        end
        sum(b) + 100 * sum(a)
    end
end
@testset "jax_source: a call that writes, and whose result takes the name" begin
    native = second_compared(jax_second_rebound, [1.0, 3.0, 4.0])
    @test native == (; array = 1122.0, number = 1111.0, parts = 1216.0, pair = 39122.0, scope = 1111.0,
                     binding = 1111.0, branch = 1122.0)
end

# A name that a loop's body declares `local` is another one than that outside it.
@kernel jax_second_loop_locals(x::Vector{Float64}, m::Matrix{Float64}) = begin
    view_written = let a = copy(m)
        for k in 1:2
            local v = view(a, :, k)
            v .+= k
        end
        vec(a)
    end
    array_kept = let a = copy(m), v = copy(x)
        for k in 1:2
            local v = view(a, :, k)
            v .+= 1
        end
        sum(a) + 10 * sum(v)
    end
    view_kept = let a = copy(m), v = view(a, :, 1)
        for k in 1:2
            local v = view(a, :, 2)
            v .+= k
        end
        a[:, 1] .+= 1
        sum(v)
    end
    written = let a = copy(x), d = a
        for k in 1:2
            local b = a
            b .+= 1
        end
        sum(d)
    end
    in_a_list = let r = [copy(x), copy(x)], a = copy(x)
        for k in 1:2
            local a = k .* x
            r[k] = a
        end
        r[1] .+= 1
        sum(r[2]) + sum(a)
    end
    result = let a = copy(x), d = a, s = 0.0
        for k in 1:2
            local q = second_bump!(a)
            s += q
        end
        s + 10 * sum(d)
    end
    a_function = let a = copy(x), f = i -> a[1] + i, s = 0.0
        for k in 1:2
            local f = i -> 2.0 * i
            a .+= 1
            s += f(k)
        end
        s + 10 * f(1.0)
    end
    in_a_while = let a = copy(x), f = i -> a[1] + i, s = 0.0, k = 0
        while k < 2
            k += 1
            local f = i -> 2.0 * i
            a .+= 1
            s += f(k)
        end
        s + 10 * f(1.0)
    end
end
@testset "jax_source: names that a loop's body declares local" begin
    native = second_compared(jax_second_loop_locals, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.array_kept == 102.0
    @test native.view_kept == 14.0
    @test native.written == 14.0
    @test native.a_function == native.in_a_while == 46.0
end

# A loop that fills a view gives the array its entries back after the last step,
# unless something in the loop reads the array: here by a name that is not `a`.
@traceable second_read_by(f, i) = f(i)
@kernel jax_second_view_fills(x::Vector{Float64}, m::Matrix{Float64}) = begin
    renamed = let a = copy(m), f = i -> a[i, 1], g = f, v = view(a, :, 1)
        for i in 2:3
            v[i] = g(i - 1) + x[i]
        end
        sum(a)
    end
    given = let a = copy(m), f = i -> a[i, 1], v = view(a, :, 1)
        for i in 2:3
            v[i] = second_read_by(f, i - 1) + x[i]
        end
        sum(a)
    end
    in_a_record = let a = copy(m), o = (; p = a), v = view(a, :, 1)
        for i in 2:3
            v[i] = o.p[i-1, 1] + x[i]
        end
        sum(a)
    end
    second_name = let a = copy(m), b = a, v = view(a, :, 1)
        for i in 2:3
            v[i] = b[i-1, 1] + x[i]
        end
        sum(a) + 100 * sum(b)
    end
end
@testset "jax_source: loops that fill a view of an array they read" begin
    native = second_compared(jax_second_view_fills, [1.0, 3.0, 4.0], [4.0 1.0; 2.0 1.0; 5.0 3.0])
    @test native.renamed == native.given == native.in_a_record == 27.0
    @test native.second_name == 2727.0
end

# Names that share nothing, or that nothing writes: no store is added, and none refused.
@kernel jax_second_apart(x::Vector{Float64}) = begin
    in_a_loop = let b = 2 .* x, c = 3 .* x, later = w -> view(w, 1:3), rows = [b, c]
        for j in 1:2
            c = later(b)
        end
        sum(b) + 10 * sum(c) + 100 * sum(rows[2])
    end
    merged = let c = 3 .* x, rows = [x .* i for i in 1:2], same = w -> w, rec = (; p = zeros(3), n = 1)
        rec = merge(rec, (; p = c))
        for j in 1:2
            c = same(rows[1])
        end
        sum(c) + 10 * sum(rec.p)
    end
    reads = let a = copy(x), o = (; r = w -> sum(w), p = a)
        o.r(o.p) + 10 * sum(a)
    end
    new_arrays = let r = [x .* i for i in 1:2]
        second_each_row(w -> begin w .+= 1; sum(w) end, r)
    end
    numbers = let a = copy(x), b = 2 .* x
        a[1:2] = b[2:3]
        a .+= 1
        sum(b) + 100 * sum(a)
    end
end
@testset "jax_source: names that share nothing translate" begin
    native = second_compared(jax_second_apart, [1.0, 3.0, 4.0])
    @test (native.in_a_loop, native.merged, native.reads, native.numbers) == (2576.0, 248.0, 88.0, 2116.0)
end

# What a call leaves out is filled in once, where Julia fills it in, and in its order.
@traceable second_default_sum!(u; b = u) = begin u .+= 1; sum(b) end
@traceable second_default_order!(u, n, m; b = u) = begin s = sum(b); u .+= n; s + 10m end
@traceable second_default_into!(out, u; w = u) = begin out .= 2 .* w; sum(out) end
@traceable second_default_view!(u, k; b = view(u, 1:k)) = begin u .+= 1; sum(b) end
@traceable second_default_by!(u; b = u, k = 1.0) = begin u .+= k; sum(b) end
@traceable second_default_scaled!(u, n; k = 1.0, b = u) = begin u .+= n; k * sum(b) end
@traceable second_next_record!(u) = begin u .+= 1; (; p = copy(u)) end
@traceable second_keyword_back(u; b = 0) = b
@traceable second_first_two(q) = begin u = q[1]; v = q[2]; u .+= 1; sum(v) end
@traceable second_puts_scaled!(r, v) = begin r[1] = v; v = 2 .* v; r[2] = v; nothing end
@kernel jax_second_filled_in(x::Vector{Float64}) = begin
    order = let a = copy(x), k = 1.0; second_default_order!(a, k, (k = 5.0; k)) + sum(a) end
    once = let a = copy(x), out = zero(x); second_default_into!(out, second_next_record!(a).p) + sum(a) end
    computed = second_default_sum!(abs.(x))
    renamed = let a = copy(x), g = second_default_sum!; g(a) + sum(a) end
    part = let a = copy(x), n = 1; second_default_view!(a, n + 1) + sum(a) end
    given = let a = copy(x); second_default_by!(a; k = 2.0) + sum(a) end
    # A list of arrays of their own, some of them stored in a loop.
    stored = let r = [copy(x), 2 .* x]
        for k in 1:2
            b = 3 .* x
            r[k] = b
        end
        second_each_row(w -> begin w .+= 1; sum(w) end, r)
    end
    own = let q = [copy(x) for k in 1:2]; second_first_two(q) end
    # A helper puts two arrays into the list under one name.
    scaled = let a = copy(x), r = [copy(x), copy(x)]; second_puts_scaled!(r, a); second_first_two(r) end
    # A loop gives every entry a new array, or puts one array at the first two places.
    filled = let a = copy(x), r = [a, a]
        for k in 1:2; r[k] = k .* x; end
        second_first_two(r)
    end
    each = let a = copy(x), r = [a, a]
        for k in eachindex(r); r[k] = r[k] .+ k .* x; end
        second_first_two(r)
    end
    beside = let a = copy(x), r = [copy(x), 2 .* x, 3 .* x]
        for k in 1:2; r[k] = a; end
        r[3] .+= 1
        sum(r[1]) + sum(r[3])
    end
    copies = let a = copy(x), r = [copy(a), a]
        for k in 1:2; r[k] .+= k; end
        sum(r[1]) + sum(r[end])
    end
    # `u` is `a` after its place in the list has another array, too.
    replaced = let a = copy(x), r = [copy(x), a], u = r[2]
        r[2] = 2 .* x
        u .+= 1
        sum(a) + sum(r[2])
    end
    # With a keyword, Julia reads the name `n` last.
    later = let a = copy(x), n = 1.0; second_default_scaled!(a, n; k = (n = 5.0; 2.0)) end
    # Another two places of a list or a tuple are the same.
    others = let a = copy(x), b = 2 .* x, n = 2.0, t = (n, n, a, b), u = t[3], v = t[4]
        u .+= 1
        sum(v)
    end
    third = let a = copy(x), q = [a, a, 2 .* x], u = q[1], v = q[3]
        u .+= 1
        sum(v)
    end
    # A local function writes one field or one column, and another is read.
    field = let st = (; q = copy(x), p = 2 .* x), e = o -> (w = o.q; w .+= 1; sum(o.p)), s = e(st)
        s + sum(st.p)
    end
    scratch = let st = (; q = copy(x), p = 2 .* x), e = o -> (w = o.q; w .= 1; sum(w) + sum(o.p)), s = 0.0
        for k in 1:2; s += e(st); end
        s
    end
    column = let a = [x 2 .* x], f = w -> begin w .+= 1; sum(w) end, s = f(view(a, :, 1))
        a[:, 2] .+= 1
        s + sum(a[:, 2]) + a[1, 2] + sum(view(a, :, 2))
    end
    range = let a = copy(x), f = w -> begin w .+= 1; sum(w) end, s = f(view(a, 1:2)); s + a[3] end
    # A name that a source may have.
    named = let a = copy(x), argument_value = a
        argument_value = second_default_sum!(argument_value)
        argument_value + sum(a)
    end
    conjugated = let a = copy(x), q = conj(a); q .+= 1; sum(a) end
    dropped = let a = reshape(copy(x), 3, 1), b = dropdims(a; dims = 2), c = real(b)
        b .+= 1; c .*= 2; sum(a)
    end
end
@testset "jax_source: what a call leaves out, and lists of arrays of their own" begin
    native = second_compared(jax_second_filled_in, [1.0, 3.0, 4.0])
    @test (native.order, native.once, native.computed, native.renamed) == (69.0, 33.0, 11.0, 22.0)
    @test (native.part, native.given, native.own, native.dropped) == (17.0, 28.0, 8.0, 22.0)
    @test (native.named, native.conjugated) == (22.0, 11.0)
    @test (native.later, native.others, native.third) == (46.0, 16.0, 16.0)
    @test (native.field, native.scratch, native.column, native.scaled) == (32.0, 38.0, 52.0, 16.0)
    @test (native.filled, native.each, native.beside, native.replaced, native.range, native.copies) ==
          (16.0, 24.0, 35.0, 27.0, 10.0, 25.0)
end

# The body of a helper that calls a function of a record has a string.
@traceable second_checked_field(o, u) = begin
    length(u) > 0 || error("empty input")
    o.f(u)
end
@traceable second_checked_field_then(o, u) = begin
    length(u) > 0 || error("empty input")
    o.f(u)
    sum(u)
end
@kernel jax_second_checked(x::Vector{Float64}) = begin
    y = let a = copy(x), o = (; f = w -> 2 * sum(w), n = 1)
        second_checked_field(o, a) + sum(a)
    end
end
@testset "jax_source: a string in a helper that calls a function of a record" begin
    @test second_compared(jax_second_checked, [1.0, 3.0, 4.0]).y == 24.0
end

@traceable second_calls_default(f, a, b = a) = f(b)
@traceable second_twins(u) = [u, u]
@traceable second_twins_named(u) = begin w = u; [u, identity(w)] end
@traceable second_default_back(u; b = u) = b
@traceable second_calls_into(f, u; b = u) = begin f(u); sum(b) end
@traceable second_puts_two!(r, v) = begin r[1] = v; r[2] = v; nothing end
@traceable second_puts_each!(r, v) = begin for k in 1:2; r[k] = v; end; nothing end
@traceable second_puts_keyword!(r; v) = begin r[1] = v; nothing end
@traceable second_each_keyword(f; q) = begin s = f(q[1]); s + sum(q[2]) end
@traceable second_first_and!(r, u) = begin r[1] .+= 1; u .*= 2; sum(r[2]) end
@traceable second_puts!(r, a) = begin r[1] = a; nothing end
@traceable second_repeats!(r) = begin r[2] = r[1]; nothing end
@traceable second_field_read(st) = begin u = st.u; u .+= 1; sum(st.v) end
@traceable second_field_handed(st) = begin st2 = st; second_field_read(st2) end
@traceable second_calls_default_keyword(f, a; b = a) = f(b)
@traceable second_calls_something(f, a) = f(something(a))
@traceable second_calls_result(f, g) = f(g(1))
@traceable second_calls_two(f, g, a) = f(a) + g(a)
@testset "jax_source: a store through a name that no statement can follow is refused" begin
    # Each `y` is one that JAX emission once gave the old values of an array.
    refused(ex, message) = begin
        spec = Core.eval(@__MODULE__, :(@kernel $(gensym(:jax_second_refused))(x::Vector{Float64}, m::Matrix{Float64}) = begin
            y = $ex
        end))
        found = try
            jax_source(spec; want = :y)
            "translated"
        catch e
            e isa JAXEmissionError ? sprint(showerror, e) : rethrow()
        end
        @test (ex, occursin(message, found) ? message : found) == (ex, message)
    end
    halve = :(q -> begin
        q .*= 0.5
        sum(q)
    end)
    # The outer `b` is `a`, and has no name where the body's own `b` hides it.
    hidden(ex) = refused(ex, "writes into an array that `b` shares, and `b` is read afterwards")
    hidden(:(let a = copy(x), b = a; for k in 1:2; local b = copy(a); b .+= 1; a .+= 1; end; sum(b) end))
    hidden(:(let a = copy(x), b = a; for k in 1:2; local b; b = copy(a); b .+= 1; a .+= 1; end; sum(b) end))
    hidden(:(let a = copy(x), b = a; for k in 1:2; local b, d = copy(a), a; b .+= 1; d .+= 1; end; sum(b) end))
    hidden(:(let a = copy(x), b = a; for i in 1:2, j in 1:2; local b = copy(a); b .+= 1; a .+= j; end; sum(b) end))
    hidden(:(let a = copy(x), b = a, k = 0; while k < 2; k += 1; local b = copy(a); a .+= sum(b); end; sum(b) end))
    hidden(:(let a = copy(x), b = a, k = 0
        while k < 3; k += 1; local b = copy(a); if k == 2; a .+= 5; break; end; b .+= 1; end; sum(b) end))
    hidden(:(let a = copy(x), b = a
        for k in 1:3; local b = copy(a); if k == 2; a .+= 5; continue; end; b .+= 1; end; sum(b) end))
    # The condition of the loop reads the outer one.
    hidden(:(let a = copy(x), b = a; while b[1] < 3; local b = copy(a); b .+= 1; a .+= 1; end; sum(a) end))
    # A list that holds one array twice.
    refused(:(let a = copy(x), r = [a, a]; s = map($halve, r); sum(s) end), "writes into an array that `r` holds too")
    refused(:(let a = copy(x), r = [a for i in 1:2]; s = map($halve, r); sum(s) end), "writes into an array that `r` holds too")
    refused(:(let a = copy(x), r = [a, a], s = 0.0; for q in r; q .*= 0.5; s += sum(q); end; s end),
            "writes into an array that `r` shares")
    refused(:(let r = [copy(x), 2 .* x], q = [r[2], r[1]], s = 0.0
        for (p, z) in zip(r, q); p .*= 0.5; s += sum(z); end; s end), "writes into an array that `z` shares")
    # A record may hold it twice, too.
    refused(:(let a = copy(x), b = a, st = (; p = a, q = b); second_two_fields!(b, st) end),
            "this call gives the function as `st` too")
    # The names share an array or not, as the data are.
    refused(:(let a = copy(x), b = sum(x) > 0 ? a : copy(a); s = second_add_sum!(a, b); s + sum(a) end),
            "this call gives the function as `v` too")
    refused(:(let a = copy(x), b = 2 .* x, f = t -> t ? a : b; q = f(sum(x) > 0); q .+= 1; sum(a) + sum(b) end),
            "writes into an array that `a` shares")
    refused(:(let a = copy(x); second_of_rest!(a, a, x) end), "this call gives the function as `vs` too")
    refused(:(let a = copy(x); second_by_default!(a; v = a) end), "write that argument out")
    # Local functions hand no array back.
    refused(:(let a = copy(x), f = (u, v) -> begin u .+= 1; sum(v) end; f(a, a) end),
            "gives a local function one array under two names")
    refused(:(let a = copy(x), f = u -> begin u .+= 1; sum(a) end; f(a) end),
            "gives a local function one array under two names")
    refused(:(let a = copy(x), f = w -> begin w .+= 1; sum(w) end; second_use(f, a) end),
            "passes `u` to a local function that writes into it")
    refused(:(let a = copy(x), f = w -> begin w .+= 1; sum(w) end; s = second_only_calls(f, a); s + sum(a) end),
            "passes `a` to a local function that writes into it")
    refused(:(let a = copy(m), f = w -> begin w .+= 1; sum(w) end; s = f(view(a, :, 1)); s + sum(a) end),
            "writes into an array that `a` shares")
    refused(:(let a = copy(x), f = k -> a; second_grow!(f); sum(a) end), "writes into an array that `f` shares")
    # `a` means another array where the function is called (`_jax_current_functions`).
    refused(:(let a = copy(x), f = i -> a[i], s = 0.0; a .+= 1; let a = 5 .* x; s = f(1) + a[1]; end; s end),
            "the local function `f` reads `a`, which changes after `f` is made")
    # So for a function under another name, in a record, made by another function,
    # called where it is written, or called by one that is.
    lost(ex) = refused(ex, "passes `a` to a local function that writes into it")
    write = :(w -> begin w .= 0.0; 1.0 end)
    lost(:(let a = copy(x), f = $write, g = f; s = g(a); s + sum(a) end))
    lost(:(let a = copy(x), o = (; f = $write); s = o.f(a); s + sum(a) end))
    lost(:(let a = copy(x), o = (; f = $write); s = second_only_calls(o.f, a); s + sum(a) end))
    lost(:(let a = copy(x), g = second_filling(2.0); s = g(a); s + sum(a) end))
    lost(:(let a = copy(x), g = second_filling(2.0); s = second_only_calls(g, a); s + sum(a) end))
    lost(:(let a = copy(x), g = second_filling(2.0); s = second_calls_by_keyword(a; f = g); s + sum(a) end))
    lost(:(let a = copy(x); s = second_only_calls(second_filling(2.0), a); s + sum(a) end))
    lost(:(let a = copy(x), g = let c = 2.0; w -> begin w .= c; 1.0 end end; s = g(a); s + sum(a) end))
    lost(:(let a = copy(x), h = c -> (w -> begin w .= c; 1.0 end), g = h(1.0); s = g(a); s + sum(a) end))
    lost(:(let a = copy(x); s = $write(a); s + sum(a) end))
    lost(:(let a = copy(x), g = second_filling(2.0), f = w -> g(w); s = f(a); s + sum(a) end))
    lost(:(let a = copy(x), g = second_filling(2.0), f = i -> a[i]; g(a); f(1) end))
    refused(:(let a = copy(x); (u, v) -> begin u .+= 1; sum(v) end; ((u, v) -> begin u .+= 1; sum(v) end)(a, a) end),
            "gives a local function one array under two names")
    # A function that a helper is given and calls under a name of its own.
    for helper in (:second_renames, :second_in_record, :second_in_tuple, :second_later)
        refused(:(let a = copy(x); $helper($write, a) end), "to a local function that writes into it")
    end
    # Two calls in one statement, of which one writes.
    lost(:(let a = copy(x), o = (; f = $write, g = w -> sum(w)); s = o.f(a) + o.g(a); s + sum(a) end))
    # The function reads around it what it is given.
    twice = "gives a local function one array under two names"
    refused(:(let a = copy(x), f = u -> begin u .+= 1; sum(a) end; second_only_calls(f, a) end), twice)
    refused(:(let a = copy(x), o = (; f = u -> begin u .+= 1; sum(a) end); o.f(a) end), twice)
    # A list or a record that holds one array twice, whose entries are written in turn.
    refused(:(let a = copy(x), r = [a, a]; second_each_row(w -> begin w .+= 1; sum(w) end, r) end), twice)
    refused(:(let a = copy(x), r = [a, a], f = w -> begin w .+= 1; sum(w) end; second_each_row(f, r) end), twice)
    # The buffer may be the array, or is read as well.
    refused(:(let a = copy(x); s = second_buffer_and((w, v) -> begin v .+= 1; sum(w) end, a); s + sum(a) end),
            "writes into an array that `a` holds too")
    refused(:(let a = copy(x); s = second_only_calls(w -> begin w .+= 1; sum(w) end, a); s + sum(a) end),
            "writes into an array that `a` holds too")
    # The passes of a loop write one column, or another one is read.
    for part in (:(view(a, :, 1)), :(view(a, :, j)))
        refused(:(let a = copy(m), f = w -> begin w .+= 1; sum(w) end, s = 0.0, j = 1
            for k in 1:2; s += f($part); end; s end), "writes into an array that `a` shares")
    end
    refused(:(let a = copy(m), f = w -> begin w .+= 1; sum(w) end, s = 0.0
        for k in 1:2; s += f(view(a, :, k)) + a[1, 2]; end; s end), "writes into an array that `a` shares")
    refused(:(let a = copy(m), f = w -> begin w .+= 1; sum(w) end, s = 0.0
        for i in 1:2, k in 1:2; s += f(view(a, :, k)); end; s end), "writes into an array that `a` shares")
    # The index of a view, written by a function that hands it back.
    refused(:(let a = copy(m), k = map(v -> 1, x), o = (; f = second_next!, n = 1), p = view(a, :, k[1])
        o.f(k); p .+= 1; sum(a[:, 1]) end), "from which the index of a view was read")
    # A keyword that the function writes, and that shares an array.
    refused(:(let a = copy(m), p = view(a, :, 1); s = second_writes_keyword!(p; v = a); s + sum(a) end),
            "writes its argument `v` in place")
    # One name that is a view of the one field or of the other.
    refused(:(let st = (; p = copy(m), q = copy(m)), v = view(st.p, :, 1)
        if sum(x) > 0; v = view(st.p, :, 1); else; v = view(st.q, :, 1); end
        v .+= 1; sum(st.p) + 10 * sum(st.q) end), "writes into an array that `st` shares")
    # What a helper gives the function may be the array: a default, or the result of
    # another function.
    add = :(w -> begin w .+= 1; sum(w) end)
    for call in (:(second_calls_default(f, a)), :(second_calls_something(f, a)), :(second_calls_result(f, g)))
        lost(:(let a = copy(x), f = $add, g = i -> a; s = $call; s + sum(a) end))
    end
    refused(:(let a = copy(x), f = $add; s = second_calls_default_keyword(f, a); s + sum(a) end),
            "`second_calls_default_keyword(f, a, b = a)` gives a local function one array under two names")
    refused(:(let a = copy(x), b = second_early(a, 1); b .= 2.0; sum(a) end), "writes into an array that `a` shares")
    # Two functions, of which each writes the array.
    lost(:(let a = copy(x), f = $add, g = w -> begin w .*= 2; sum(w) end; s = second_calls_two(f, g, a); s + sum(a) end))
    # Lists that hold one array at two places.
    for list in (:([a, vec(a)]), :([a, b][[1, 1]]))
        refused(:(let a = copy(x), b = 2 .* x, r = $list; second_each_row($add, r) end), twice)
    end
    for fill_list in (:(r[2:3] = r[1:2]), :(second_repeats!(r)), :(r[1:2] = fill(copy(x), 2)))
        refused(:(let r = [copy(x), 2 .* x, 3 .* x]; $fill_list; second_each_row($add, r) end), twice)
    end
    refused(:(let a = copy(x), r = [a, something(a)]; second_each_row($add, r) end), twice)
    # What a store puts into a list.
    refused(:(let p = [copy(x), 2 .* x], r = [3 .* x, 4 .* x, 5 .* x]; r[1:2] = p; r[1] .+= 1; sum(p[1]) end),
            "writes into an array that `p` shares")
    refused(:(let a = copy(x), r = [copy(x), 2 .* x]; second_puts!(r, a); r[1] .+= 1; sum(a) end),
            "writes into an array that `a` shares")
    # One argument that holds one array twice.
    for helper in (:second_field_read, :second_field_handed)
        refused(:(let a = copy(x), st = (; u = a, v = a); $helper(st) end),
                "this call gives the function as `st` too")
    end
    # The store that this takes has no translation.
    refused(:(let c = 3 .* x, r = [c, 2 .* x]; second_first_and!(r, c) end), "this call gives the function as `u` too")
    # The index is read from the array that is written.
    refused(:(let a = map(v -> 1, x), v = view(a, a[1]:2); a .+= 1; sum(v) end), "writes into an array that `v` shares")
    # A record that holds the function and the array.
    own = :((; f = $add, p = a))
    refused(:(let a = copy(x), o = $own; s = o.f(o.p); s + sum(a) end), "passes `a` to a local function that writes into it")
    refused(:(let a = copy(x), o = $own; o = o.f(o.p); o + sum(a) end), "passes `a` to a local function that writes into it")
    refused(:(let a = copy(x), f = $add, b = a; b = f(b); b + sum(a) end), "passes `b` to a local function that writes into it")
    # A local function writes a field through a name of its own.
    for body in (:(v = o.p; v .+= 1; nothing), :(v = view(o.p, 1:2); v .= 0; nothing))
        refused(:(let a = copy(x), f = o -> begin $(body.args...) end; f((; p = a)); sum(a) end),
                "writes into an array that `a` shares")
    end
    # A list that holds one array twice, given to a function as it is or by keyword.
    both = "this call gives the function as `v` too"
    refused(:(let a = copy(x), q = [a for k in 1:2]; second_first_two(q) end), both)
    refused(:(let a = copy(x), q = [a, a]; second_first_two(q) end), both)
    refused(:(let a = copy(x), f = q -> begin u = q[1]; u .+= 1; sum(q[2]) end; f([a, a]) end), twice)
    refused(:(let f = w -> [w, w], q = f(copy(x)); second_each_row($add, q) end), twice)
    refused(:(let a = copy(x); second_each_keyword($add; q = [a, a]) end), twice)
    refused(:(let q = second_twins(copy(x)), u = q[1], v = q[2]; u .+= 1; sum(v) end), "writes into an array that `v` shares")
    refused(:(let q = second_twins(copy(x)); second_first_two(q) end), both)
    # The field or the column itself is read, or all of it.
    for read in (:(sum(st.q)), :(e(st)))
        lost_field = :(let st = (; q = copy(x), p = 2 .* x), e = o -> (w = o.q; w .+= 1; sum(w)); e(st) + $read end)
        refused(lost_field, "passes `st` to a local function that writes into it")
    end
    for read in (:(sum(a[:, 1])), :(sum(a)), :(a[2, 1]), :(sum(view(a, :, 1))), :(sum(a[1, :])))
        refused(:(let a = copy(m), f = $add, s = f(view(a, :, 1)); s + $read end), "writes into an array that `a` shares")
    end
    # The helper that calls the function has a string in its body.
    refused(:(let a = copy(x), o = (; f = w -> begin w .*= 2.0; nothing end, n = 1); second_checked_field_then(o, a) end),
            "passes `u` to a local function that writes into it")
    # The list has a second name, or takes its own entry.
    for body in (:(for (i, q) in pairs(r); q .+= i; end), :(r[1] .+= 1))
        refused(:(let a = copy(x), v = [a, a], r = v; a = 2 .* x; $body; sum(r[2]) end), "writes into an array that `r` shares")
    end
    refused(:(let r = [copy(x), 2 .* x]; r[2] = r[1]; second_each_row($add, r) end), twice)
    # A helper puts the array into a list.
    refused(:(let a = copy(x), r = [zero(x) for k in 1:2]; second_puts!(r, a); a .+= 1; sum(r[1]) end),
            "writes into an array that `r` shares")
    refused(:(let a = copy(x), r = [copy(x), copy(x)]; second_puts_keyword!(r; v = a); a .+= 1; sum(r[1]) end),
            "writes into an array that `r` shares")
    # A helper gives a keyword back, or its default, or has one that a function writes.
    for call in (:(second_keyword_back(x; b = a)), :(second_default_back(a)))
        refused(:(let a = copy(x), q = $call; q .+= 1; sum(a) end), "writes into an array that `a` shares")
    end
    refused(:(let a = copy(x); second_calls_into(a) do w; w .+= 1; nothing end end), "gives a local function one array under two names")
    # A helper puts one array at two places, or gives a list that has one.
    for put in (:second_puts_two!, :second_puts_each!)
        refused(:(let a = copy(x), r = [copy(x), 2 .* x]; $put(r, a); second_first_two(r) end), both)
    end
    for q in (:(second_twins(copy(x))), :(second_twins_named(copy(x))))
        refused(:(let q = $q; q[1] .+= 1; sum(q[2]) end), "writes into an array that `q` shares")
    end
    # The place that is written may be either of the two.
    for k in (:end, :n)
        refused(:(let a = copy(x), r = [a, a], n = 2; r[$k] .+= 1; sum(r[1]) end), "writes into an array that `r` shares")
    end
    # `r[1]` is the array that the next pass of the loop writes, too.
    refused(:(let a = copy(x), r = [copy(x), 2 .* x]
        for k in 1:2; r[k] = a; a .+= 1; end
        sum(r[1])
    end), "writes into an array that `r` shares")
    refused(:(let a = copy(x), r = [copy(x), 2 .* x]
        for k in 1:2; r[k] = a; end
        second_first_two(r) end), both)
    # The call does not show that the function has a default.
    refused(:(let a = copy(x), o = (; f = second_default_sum!); o.f(a) end), "leaves out the keyword `b`")
    refused(:(let a = copy(x), o = (; k = 2.0); second_default_by!(a; o...) end), "the keyword argument `o...`")
    @test second_compared(jax_second_handed_on, [1.0, 3.0, 4.0]).y == 11.0 .+ [2.0, 6.0, 8.0]
end

# An index vector that the kernel is given may have one position twice. In Julia both
# places of the view are then one entry; the translation has two, and says so when it runs.
@traceable second_add_one!(v) = begin
    v .+= 1
    nothing
end
@traceable second_add_at!(w, at) = begin
    v = view(w, at)
    v .+= 1
    nothing
end
@kernel jax_second_indexed(x::Vector{Float64}, ix::Vector{Int}) = begin
    all_at_once = let a = copy(x), v = view(a, ix); v .+= 1; a end
    one = let a = copy(x), v = view(a, ix); v[1] = 7.0; collect(v) end
    loop = let a = copy(x), v = view(a, ix); for k in 1:2, i in eachindex(v); v[i] += k; end; a end
    helper = let a = copy(x), v = view(a, ix); second_add_one!(v); a end
    inside = let a = copy(x); second_add_at!(a, ix); a end
    columns = let a = x .* x', v = view(a, :, ix); v .*= 2; vec(a) end
    computed = let a = copy(x), k = map(i -> i + 0, ix), v = view(a, k); v .+= 1; a end
    views = let a = copy(x); @views a[ix] .+= 1; a end
end
# Julia's values with a repeat too: nothing is written through the view, or not here, or
# the index cannot have one.
@kernel jax_second_indexed_apart(x::Vector{Float64}, ix::Vector{Int}) = begin
    into_the_array = let a = copy(x), v = view(a, ix); a .+= 1; collect(v) end
    entry_of_the_array = let a = copy(x), v = view(a, ix); a[1] = 7.0; collect(v) end
    copied = let a = copy(x); a[ix] .+= 1; a end
    not_taken = let a = copy(x), v = view(a, ix); if x[1] > 100; v .+= 1; end; a end
    sorted = let a = copy(x), k = sortperm(x), v = view(a, k); v .+= 1; a end
    range = let a = copy(x), v = view(a, 1:2); v .+= 1; a end
end
@testset "a store through a view whose index has a position twice" begin
    x = [1.0, 3.0, 2.0]
    checks(source) = count("_rk_positions_apart(", string(source)) - count("def _rk_positions_apart(", string(source))
    names = Tuple(o.name for o in outputs(jax_second_indexed))
    sources = [jax_source(jax_second_indexed; want) for want in names]
    # One check for each view, and none in a loop.
    @test all(==(1), map(checks, sources))
    loop = string(sources[findfirst(==(:loop), names)])
    @test findlast("_rk_positions_apart(", loop).start < findfirst("def loop_body", loop).start
    names_apart = Tuple(o.name for o in outputs(jax_second_indexed_apart))
    apart = jax_source(jax_second_indexed_apart; want = names_apart)
    @test checks(apart) == 1
    if rk_jax_available()
        for ix in ([3, 1, 2], [2, 1])
            native = prepare(jax_second_indexed; want = names)(copy(x), copy(ix))
            emitted = rk_jax_evaluate(jax_source(jax_second_indexed; want = names), :kernel, (x, ix)).value
            for (name, n, e) in zip(names, native, emitted)
                @test (name, vec(collect(Float64, e))) == (name, vec(collect(Float64, n)))
            end
        end
        native = prepare(jax_second_indexed_apart; want = names_apart)(copy(x), [1, 1, 3])
        emitted = rk_jax_evaluate(apart, :kernel, (x, [1, 1, 3])).value
        for (name, n, e) in zip(names_apart, native, emitted)
            @test (name, vec(collect(Float64, e))) == (name, vec(collect(Float64, n)))
        end
        for source in sources
            message = try
                rk_jax_evaluate(source, :kernel, (x, [1, 1, 3]))
                "no error"
            catch err
                sprint(showerror, err)
            end
            @test occursin("has a position twice", message)
        end
    else
        @test_skip rk_jax_available()
    end
end

@traceable second_maybe_doubled(v, replace) = begin
    if replace
        v = 2.0 .* v
    end
    v
end
@traceable second_write_returned(x) = begin
    v = 1.0 * x
    w = second_maybe_doubled(v, x[1] > 100)
    w[1] = 9.0
    v[1]
end
@traceable second_maybe_copied(v, replace) = begin
    if replace
        v = copy(v)
    end
    return v
end
@traceable second_write_original(x) = begin
    v = copy(x)
    # Equal contents do not tell which call returned v.
    a = second_maybe_copied(v, x[1] > 100)
    b = second_maybe_copied(v, x[1] <= 100)
    v[1] = 9.0
    a[1] + 10 * b[1]
end
@kernel jax_second_returned(s::Float64, x::Vector{Float64}) = begin
    q = second_write_returned(x)
    r = second_write_original(x)
    total = s * q
    reverse = s * r
end
@kernel jax_second_returned_gradient(x::Vector{Float64}) = begin
    y = second_write_returned(x)
end
@testset "jax_source: a helper returns its argument unless it replaces it" begin
    @test second_write_returned([0.5]) == 9.0
    @test second_write_returned([101.0]) == 101.0
    cases = Any[]
    for x in ([0.5, 1.5, -0.25, 2.0], [101.0])
        for data in ((), (:x,)), want in (:total, :reverse)
            push!(cases, (; name = "$want, data=$data, first=$(x[1])", kernel = jax_second_returned,
                            have = (:s, :x), want, data, args = (1.0, x), grad = true))
        end
        push!(cases, (; name = "gradient, first=$(x[1])", kernel = jax_second_returned_gradient,
                        have = (:x,), want = :y, data = (), args = (x,), grad = true))
    end
    rk_jax_test_cases(cases)
end

# A helper that writes a whole array and returns it, on one path or on every one: the
# caller's two names hold one array, so a later write through either is read through both.
@traceable function second_fill!(out, x)
    for k in eachindex(x)
        out[k] = x[k] + 1
    end
    return out
end
@traceable function second_first!(out, x)
    out[1] = x[1] + 1
    out
end
@traceable function second_calls_fill!(a, out)
    a[1] = 7.0
    second_fill!(out, a)
end
@traceable function second_by_sign!(out, x)
    if x[1] > 0
        out[1] = 1.0
        return out
    end
    out[2] = 5.0
    out
end
@traceable function second_fill_copied!(out, x)
    out[1] = x[1]
    copy(out)
end
@traceable second_filled(x) = begin
    out = similar(x, length(x))
    v = second_first!(out, x)
    out[1] = out[1] + x[1]
    out[1] + v[1]
end
@traceable second_filled_whole(x) = begin
    out = similar(x, length(x))
    v = second_fill!(out, x)
    v[1] = 10 * v[1]
    out[2] += 1
    sum(out) + 100 * sum(v)
end
@traceable second_filled_through(x) = begin
    out = similar(x, length(x))
    a = copy(x)
    v = second_calls_fill!(a, out)
    out[2] = out[2] + a[1]
    v[2] + 10 * out[1]
end
@traceable second_filled_by_sign(x) = begin
    out = zero(x)
    v = second_by_sign!(out, x)
    out[1] += 3
    v[1] + 10 * v[2]
end
@traceable second_filled_copy(x) = begin
    out = zero(x)
    v = second_fill_copied!(out, x)
    out[1] += 3
    v[1] + 10 * out[1]
end
@kernel jax_second_filled(x::Vector{Float64}) = begin
    first = second_filled(x)
    whole = second_filled_whole(x)
    through = second_filled_through(x)
    by_sign = second_filled_by_sign(x)
    copied = second_filled_copy(x)
end
# The same calls on bound data, which `prepare_data` runs.
@kernel jax_second_filled_bound(s::Float64, x::Vector{Float64}) = begin
    all = s .* [second_filled(x), second_filled_whole(x), second_filled_through(x),
                second_filled_by_sign(x), second_filled_copy(x)]
end
# The helper may return another array: which one the two names hold is not known.
@traceable second_given_or_new(out, x) = x[1] > 0 ? out : zero(x)
@kernel jax_second_given_or_new(x::Vector{Float64}) = begin
    y = begin
        out = zero(x)
        v = second_given_or_new(out, x)
        v[1] = 4.0
        sum(out)
    end
end
@testset "jax_source: a helper writes an array and returns it" begin
    @test second_filled([2.0, 3.0]) == 10.0
    xs = ([2.0, 3.0], [-1.0, 4.0, 8.0, 0.25])
    traced = [(; name = "$want, length $(length(x))", kernel = jax_second_filled, have = (:x,), want, data = (),
                 args = (x,), grad = true)
              for x in xs for want in (:first, :whole, :through, :by_sign, :copied)]
    bound = [(; name = "bound, length $(length(x))", kernel = jax_second_filled_bound, have = (:s, :x), want = :all,
                data = (:x,), args = (1.5, x), grad = false) for x in xs]
    rk_jax_test_cases([traced; bound])
    @test_throws JAXEmissionError jax_source(jax_second_given_or_new; want = :y)
end

# An array that a call gives back, wraps, or puts into a list or a record, and lists that a
# loop fills.
@traceable second_handed_back(u) = u
@traceable second_put_again(u) = begin r = [u, 2 .* u]; r[2] = u; r end
@traceable second_put_in_a_loop(u) = begin r = [2 .* u, 3 .* u]; for k in 1:2; r[k] = u; end; r end
@traceable second_moved(u) = begin r = [u, 2 .* u]; r[1] = 3 .* u; r[2] = u; r end
@traceable second_made_in_a_loop(u) = begin r = [2 .* u, 3 .* u]; for k in 1:2; q = k .* u; r[k] = q; end; r end
@traceable second_one_place(u) = begin r = [2 .* u, 3 .* u]; for k in 1:2; r[1] = u; end; r end
@traceable second_perhaps(u) = begin r = [2 .* u, 3 .* u]; if u[1] > 0; r[1] = u; end; r end
@traceable second_perhaps_replaced(u) = begin r = [2 .* u, u]; if u[1] > 0; r[1] = u; end; r[1] = 3 .* u; r end
@traceable second_perhaps_twice(u) = begin r = [2 .* u, 3 .* u]; if u[1] > 0; r[1] = u; r[2] = u; end; r end
@traceable second_perhaps_other(u) = begin r = [u, 3 .* u]; if u[1] > 0; r[2] = u; end; r end
@traceable second_two_fields(u) = (; p = u, q = u)
@traceable second_two_arrays(u) = (; p = u, q = 2 .* u)
@traceable second_field_and_other!(s) = begin w = s.p; w .+= 1; sum(s.q) end
@traceable second_entry_and_other!(t) = begin u = t[1]; u .+= 1; sum(t[2]) end
@kernel jax_second_through_calls(x::Vector{Float64}) = begin
    back = let a = copy(x), b = second_handed_back(a); b .+= 1; sum(a) end
    from_list = let a = copy(x), b = get([a], 1, x); b .+= 1; sum(a) end
    default = let a = copy(x), b = get([2 .* x], 5, a); b .+= 1; sum(a) end
    # Nothing is shared.
    not_the_default = let a = copy(x), b = get([2 .* x], 1, a); a .+= 1; sum(a) + sum(b) end
    only_read = let a = copy(x), r = [a, 2 .* x], b = get(r, 1, x); r[2] .+= 1; sum(a) + sum(b) + sum(r[2]) end
    number = let a = copy(x), b = get(a, 2, 0.0), c = get(() -> 0.0, a, 7); a .+= 1; b + c + sum(a) end
    tuple = let a = copy(x), t = ntuple(k -> k .* a, Val(2)), b = t[1]; b .+= 1; sum(a) + sum(t[2]) end
    moved = let a = copy(x), r = second_moved(a); r[1] .+= 1; sum(r[2]) end
    made = let a = copy(x), r = second_made_in_a_loop(a); r[1] .+= 1; sum(r[2]) end
    one_place = let a = copy(x), r = second_one_place(a); r[1] .+= 1; sum(r[2]) end
    fields = let a = copy(x), s = second_two_arrays(a); second_field_and_other!(s) end
    wrapped = let a = copy(x), d = Diagonal(a), b = 2 .* a; b .+= 1; sum(d * b) end
    wrapped_before = let a = copy(x), y = Diagonal(a) * x; a .+= 1; sum(y) + sum(a) end
    scaled = let a = copy(x), r = [copy(x), 2 .* x]
        for k in 1:2; r[k] = 2 .* a; end
        r[1] .+= 1
        sum(r[2])
    end
    copied = let a = copy(x), r = [copy(x), 2 .* x]
        for k in 1:2; r[k] = copy(a); end
        r[1] .+= 1
        sum(r[2]) + sum(a)
    end
end
@testset "an array that a call gives back, wraps or puts into something" begin
    native = second_compared(jax_second_through_calls, [1.0, 2.0, 4.0])
    @test (native.back, native.from_list, native.default, native.not_the_default) == (10.0, 10.0, 10.0, 24.0)
    @test (native.only_read, native.number) == (31.0, 12.0)
    @test (native.tuple, native.moved, native.made, native.fields, native.one_place) == (21.0, 7.0, 14.0, 14.0, 21.0)
    @test (native.wrapped, native.wrapped_before, native.scaled, native.copied) == (49.0, 31.0, 14.0, 14.0)
    # Each is one that JAX emission once gave the old values of an array.
    refused(ex, message) = begin
        spec = Core.eval(@__MODULE__, :(@kernel $(gensym(:jax_second_refused))(x::Vector{Float64}) = begin
            y = $ex
        end))
        found = try
            jax_source(spec; want = :y)
            "translated"
        catch e
            e isa JAXEmissionError ? sprint(showerror, e) : rethrow()
        end
        @test (ex, occursin(message, found) ? message : found) == (ex, message)
    end
    shared(n) = "writes into an array that `$n` shares, and `$n` is read afterwards"
    refused(:(let a = copy(x), d = Diagonal(a); a .+= 1; sum(d) end), shared(:d))
    refused(:(let a = x .* x', d = Symmetric(a); a[1, 2] = 9.0; sum(d) end), shared(:d))
    refused(:(let a = copy(x), t = ntuple(k -> a, Val(2)), b = t[1]; b .+= 1; sum(t[2]) end), "writes into an array that")
    # `get` gives an entry of the list or what stands in for it: `b` may be either.
    for value in (:(get(r, 1, x)), :(get(r, length(x) - 2, x)), :(get(() -> 3 .* x, r, 1)), :(get(() -> a, [2 .* x], length(x))),
                  :(get([a, 2 .* x], length(x) - 2, x)), :(get(g, r, 5)))
        refused(:(let a = copy(x), g = () -> a, r = [a, 2 .* x], b = $value; b .+= 1; sum(a) end), shared(:a))
    end
    refused(:(let a = copy(x), r = [a, 2 .* x], b = get(r, 1, x); a .+= 1; sum(b) end), shared(:b))
    refused(:(let a = copy(x), r = second_put_again(a); r[1] .+= 1; sum(r[2]) end), shared(:r))
    refused(:(let a = copy(x), r = second_put_in_a_loop(a); r[1] .+= 1; sum(r[2]) end), shared(:r))
    # A branch may put it at a second place, or only at one.
    for helper in (:second_perhaps_twice, :second_perhaps_other)
        refused(:(let a = copy(x), r = $helper(a); r[1] .+= 1; sum(r[2]) end), shared(:r))
    end
    for helper in (:second_perhaps, :second_perhaps_replaced)
        refused(:(let a = copy(x), r = $helper(a); r[1] .+= 1; sum(r[2]) end), "translated")
    end
    refused(:(let a = copy(x), s = second_two_fields(a); second_field_and_other!(s) end), "gives the function as `s` too")
    # A record that holds such a list, alone or beside the function that writes, and a tuple
    # of two views that share an entry.
    refused(:(let a = copy(x), o = (; r = second_twins(a)); o.r[1] .+= 1; sum(o.r[2]) end),
            "the assignment target `o.r[1]` has no JAX translation")
    refused(:(let a = copy(x), o = (; f = w -> (w .+= 1; nothing), r = [a, a]); o.f(o.r[1]); sum(o.r[2]) end),
            "gives a local function one array under two names")
    refused(:(let a = copy(x); second_entry_and_other!((view(a, 1:2), view(a, 2:3))) end), "gives the function as `t` too")
    refused(:(let a = x .* x'; second_entry_and_other!((view(a, :, 1), view(a, :, 1))) end), "gives the function as `t` too")
    # A loop puts one array at each place, or the array of the place before.
    filled(value, store) = :(let a = copy(x), o = (; q = a), r = [copy(x), 2 .* x], f = w -> (w .+= 1; nothing)
        for k in 1:2; r[k] = $value; end
        $store
        sum(r[2])
    end)
    for value in (:(second_handed_back(a)), :(vec(a)), :(o.q)), store in (:(r[1] .+= 1), :(f(r[1])))
        refused(filled(value, store), shared(:r))
    end
    for store in (:(r[1] .+= 1), :(f(r[1])))
        refused(:(let r = [copy(x), 2 .* x, 3 .* x], f = w -> (w .+= 1; nothing)
            for k in 2:3; r[k] = r[k-1]; end
            $store
            sum(r[3])
        end), shared(:r))
    end
end

# A counter that a `while` loop steps one way is at another position in each pass, as the
# variable of a `for` loop is.
@kernel jax_second_counters(x::Vector{Float64}) = begin
    up = let a = x .* x', f = w -> begin w .+= 1; sum(w) end, s = 0.0, k = 1
        while k <= 3; s += f(view(a, :, k)); k += 1; end
        s
    end
    down = let a = x .* x', f = w -> begin w .+= 1; sum(w) end, s = 0.0, k = 3
        while k >= 1; s += f(view(a, :, k)); k = k - 1; end
        s
    end
    typed = let a = x .* x', f = w -> begin w .+= 1; sum(w) end, s = 0.0, k::Int = 1
        while k <= 3; s += f(view(a, :, k)); k += 1; end
        s
    end
    first = let a = x .* x', f = w -> begin w .+= 1; sum(w) end, s = 0.0, k = 0
        while k < 3; k += 1; s += f(view(a, :, k)); end
        s
    end
    list = let r = [copy(x), 2 .* x], f = w -> begin w .+= 1; sum(w) end, s = 0.0, k = 1
        while k <= 2; s += f(r[k]); k += 1; end
        s
    end
    # `fill` of an array is a list that has it at each place.
    filled = let r = fill(2 .* x, 3), s = 0.0
        for k in 1:3; s += k * sum(r[k]); end
        s
    end
end
@traceable second_calls_itself(r, n) = n == 0 ? sum(r) : second_calls_itself(2 .* r, n - 1)
# The length of `fill(x, n)` is an argument, a length or a number that the data give.
@traceable second_filled_first(x, n) = begin
    r = fill(x, n)
    sum(r[1])
end
@traceable second_filled_rows(x, n) = begin
    r = fill(x, n)
    s = 0.0
    for k in 1:n; s += k * sum(r[k]); end
    s
end
@traceable second_filled_replaced(x, n) = begin
    r = fill(x, n)
    r[1] = 5 .* x
    sum(r[1]) + 10 * sum(r[2])
end
@traceable second_filled_store(x, n) = begin
    r = fill(x, n)
    r[1] .+= 1
    sum(r[2])
end
@kernel jax_second_filled(x::Vector{Float64}) = begin
    as_long = second_filled_first(x, 3)
    longer = second_filled_first(x, 4)
    weighted = second_filled_rows(x, 4)
    by_length = second_filled_rows(x, length(x))
    replaced = second_filled_replaced(x, 3)
    selected = second_filled_rows(x[x .> 1.5], 3)
    counted = sum(fill(x, length(x[x .> 1.5]))[1])
    # Two rows of the three that the array has room for.
    stacked = sum(stack(fill(x, length(x[x .> 1.5]))))
    mapped = sum(map(sum, fill(x, length(x[x .> 1.5]))))
    lengths = let r = fill(x, 4); length(r) + 10 * length(r[2]); end
    cells = plate(x, Ref(x)) do xi, u; xi * second_filled_first(u, 2); end
    in_cells = sum(cells)
end
@testset "counters of `while` loops, `fill` of an array and functions that call themselves" begin
    native = second_compared(jax_second_counters, [1.0, 2.0, 4.0])
    @test values(native) == (58.0, 58.0, 58.0, 58.0, 27.0, 84.0)
    native = second_compared(jax_second_filled, [1.0, 2.0, 4.0])
    @test values(native) == (7.0, 7.0, 70.0, 42.0, 105.0, 36.0, 7.0, 14.0, 14.0, 34, 49.0)
    refused(ex, message) = begin
        spec = Core.eval(@__MODULE__, :(@kernel $(gensym(:jax_second_refused))(x::Vector{Float64}) = begin
            y = $ex
        end))
        found = try
            jax_source(spec; want = :y)
            "translated"
        catch e
            e isa JAXEmissionError ? sprint(showerror, e) : rethrow()
        end
        @test (ex, occursin(message, found) ? message : found) == (ex, message)
    end
    # Two stores at one position, by what the loop does or may do with its counter.
    counted(start, condition, body...) = :(let a = x .* x', b = copy(x), r = [b, b], s = 0.0, n = 0, m = length(x) - 3
        f = w -> begin w .+= 1; sum(w) end
        $start
        while $condition; $(body...); end
        s + sum(a[:, 1])
    end)
    column, place = :(s += f(view(a, :, k))), :(s += f(r[k]))
    shared(name) = "writes into an array that `$name` shares, and `$name` is read afterwards"
    refused(counted(:(k = 1), :(k <= 3), column, :(k += 1)), shared(:a))
    refused(counted(:(k = 1), :(k <= 2), place, :(k += 1)), shared(:r))
    for (condition, body) in ((:(k <= 2), (column, column, :(k += 1))),
                              (:(n < 4), (column, :(k += 1), column, :(k -= 1), :(n += 1))),
                              (:(n < 4), (column, :(if n > 1; k += 1; end), :(n += 1))),
                              (:(n < 3), (column, :(k += m), :(n += 1))),
                              (:(n < 3), (column, :(k += 1), :(k = 1), :(n += 1))))
        ex = counted(:(k = 1), condition, body...)
        # Only the loop itself reads the columns.
        ex.args[2].args[end] = :s
        refused(ex, shared(:a))
    end
    again = :(let a = x .* x', s = 0.0
        f = w -> begin w .+= 1; sum(w) end
        for j in 1:2
            k = 1
            while k <= 3; s += f(view(a, :, k)); k += 1; end
        end
        s
    end)
    refused(again, shared(:a))
    refused(:(let a = copy(x), r = fill(a, 2); r[1] .+= 1; sum(r[2]) end), shared(:r))
    refused(:(let a = copy(x), n = length(x), r = fill(a, n); r[1] .+= 1; sum(r[2]) end), shared(:r))
    refused(:(let a = copy(x), n = length(x), r = fill(a, n); a .+= 1; sum(r[2]) end), shared(:r))
    refused(:(second_filled_store(copy(x), 3)), shared(:r))
    refused(:(let a = copy(x); sum(fill(a, 2, 3)[2, 3]) end), "`fill` of this array has no JAX translation")
    refused(:(second_calls_itself(x, 2)), "the function `second_calls_itself` calls itself")
end

# `b[1] = y` puts another array at the place, and a name that was read there keeps the
# old one, however it was read; `b[1] .= y` writes into the array that the name has.
@traceable second_replace_first!(b, y) = begin
    b[1] = y
    nothing
end
@traceable second_replace_inner!(b, y) = begin
    second_replace_first!(b, y)
    nothing
end
@traceable second_replace_each!(b, y) = begin
    for k in eachindex(b)
        b[k] = k * y
    end
    nothing
end
@traceable second_raise_first!(b) = begin
    b[1] .+= 1
    nothing
end
@traceable second_replace_and_raise!(b, y) = begin
    b[1] = 1.0 * y
    b[1] .+= 1
    nothing
end
# Whether the caller's list has the store depends on `y`.
@traceable second_replace_perhaps_own!(b, y) = begin
    if y[1] > 100
        b = copy(b)
    end
    b[1] = y
    nothing
end
@traceable second_apply_to!(g!, b, y) = begin
    g!(b, y)
    nothing
end
@traceable second_replaced_tuple(x) = begin
    b = [1.0 * x, 2.0 * x]
    (p, q) = b
    b[1] = 5.0 * x
    p[1] + 10 * b[1][1] + 100 * q[1]
end
@traceable second_written_tuple(x) = begin
    b = [1.0 * x, 2.0 * x]
    (p, q) = b
    b[1] .+= 1
    p[1] + 10 * b[1][1] + 100 * q[1]
end
@traceable second_replaced_by_helper(x) = begin
    b = [1.0 * x, 2.0 * x]
    e = b[1]
    second_replace_first!(b, 5.0 * x)
    e[1] + 10 * b[1][1]
end
@kernel jax_second_replaced(x::Vector{Float64}) = begin
    tuple = second_replaced_tuple(x)
    written = second_written_tuple(x)
    helper = second_replaced_by_helper(x)
    inner = let b = [1.0 * x, 2.0 * x], e = b[1]
        second_replace_inner!(b, 5.0 * x)
        e[1] + 10 * b[1][1]
    end
    each = let b = [1.0 * x, 2.0 * x], e = b[2]
        second_replace_each!(b, 5.0 * x)
        e[1] + 10 * b[2][1]
    end
    given = let b = [1.0 * x, 2.0 * x], e = b[1]
        second_apply_to!(second_replace_first!, b, 5.0 * x)
        e[1] + 10 * b[1][1]
    end
    perhaps = let b = [1.0 * x, 2.0 * x], e = b[1]
        if x[1] > 0
            second_replace_first!(b, 5.0 * x)
        end
        e[1] + 10 * b[1][1]
    end
    raised = let b = [1.0 * x, 2.0 * x], e = b[1]
        second_raise_first!(b)
        e[1] + 10 * b[1][1]
    end
    # `p` and `e` are one array, which is no longer in `b`.
    both = let b = [1.0 * x, 2.0 * x], e = b[1]
        (p, q) = b
        b[1] = 5.0 * x
        p .+= 1
        e[1] + 10 * b[1][1] + 100 * q[1]
    end
    swapped = let b = [1.0 * x, 2.0 * x]
        (p, q) = b
        b[1] = q
        b[2] = p
        p[1] + 10 * b[1][1] + 100 * q[1] + 1000 * b[2][1]
    end
    # `copy(b)` holds the arrays that `b` held.
    copied = let b = [1.0 * x, 2.0 * x], c = copy(b)
        second_replace_first!(b, 5.0 * x)
        c[1][1] + 10 * b[1][1]
    end
    viewed = let b = [1.0 * x, 2.0 * x], e = view(b[1], 1:2)
        b[1] = 5.0 * x
        e[1] + 10 * b[1][1]
    end
    # The entry read after the store is the new array.
    after = let b = [1.0 * x, 2.0 * x]
        second_replace_first!(b, 5.0 * x)
        e = b[1]
        e .+= 1
        e[1] + 10 * b[1][1]
    end
end
@kernel jax_second_replaced_data(s::Float64, x::Vector{Float64}) = begin
    tuple = second_replaced_tuple(x)
    helper = second_replaced_by_helper(x)
    total = s * (tuple + helper)
end
@traceable second_perhaps_replaced(x) = begin
    b = [1.0 * x, 2.0 * x]
    e = b[1]
    second_replace_perhaps_own!(b, 5.0 * x)
    e[1] + 10 * b[1][1]
end
@kernel jax_second_perhaps_replaced(s::Float64, x::Vector{Float64}) = begin
    q = second_perhaps_replaced(x)
    total = s * q
end
@testset "jax_source: a name of an entry that a store replaces keeps the old array" begin
    x = [0.5, 1.5, -0.25, 2.0]
    native = second_compared(jax_second_replaced, x)
    @test native.tuple == 125.5
    @test native.written == 116.5
    @test native.helper == native.inner == native.given == native.perhaps == native.copied == native.viewed == 25.5
    @test native.raised == 16.5
    @test native.both == 126.5
    rk_jax_test_cases([(; name = "prepare_data", kernel = jax_second_replaced_data, args = (2.0, x),
                          have = (:s, :x), data = (:x,), want = :total, grad = false)])
    for data in ((), (:x,))
        @test_throws "rebinds it inside a loop, branch or `let`" jax_source(jax_second_perhaps_replaced;
                                                                            have = (:s, :x), want = :total, data)
    end
    # Whether the name has the store too is not known, or no statement can give it that.
    refused(name, body) = begin
        spec = Core.eval(@__MODULE__, :(@kernel $(gensym(:jax_second_refused))(x::Vector{Float64}) = begin
            y = let b = [1.0 * x, 2.0 * x]; $(body.args...); end
        end))
        found = try
            jax_source(spec; want = :y)
            "translated"
        catch e
            e isa JAXEmissionError ? sprint(showerror, e) : rethrow()
        end
        message = "shares, and `$name` is read afterwards"
        @test (body, occursin(message, found) ? message : found) == (body, message)
    end
    refused(:e, quote
        e = b[1]
        second_replace_and_raise!(b, 5.0 * x)
        e[1] + 10 * b[1][1]
    end)
    refused(:b, quote
        e = b[1]
        second_replace_first!(b, 5.0 * x)
        e .+= 1
        e[1] + 10 * b[1][1]
    end)
    # `f` may name the array that was at `b[1]`.
    refused(:f, quote
        k = length(x) > 3 ? 1 : 2
        e = b[1]
        f = b[k]
        b[1] = 5.0 * x
        e .+= 1
        f[1] + 10 * b[1][1]
    end)
    # `k` is another position at the store than where `e` was read.
    refused(:b, quote
        k = 1
        e = b[k]
        k = 2
        b[k] = 5.0 * x
        e .+= 1
        e[1] + 10 * b[1][1]
    end)
end
