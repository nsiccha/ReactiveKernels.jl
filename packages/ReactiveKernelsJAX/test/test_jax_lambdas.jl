module JAXLambdaTests

using ReactiveKernels
using Test
import Enzyme

include(joinpath(@__DIR__, "jax_python.jl"))

# Callee module distinct from the caller module so global resolution inside
# lambdas must use the lambda's lexical module, not the callee's.
module CalleeMod
using ReactiveKernels

const SCALE = 100.0

@kernel apply_at(f, x, n) = begin
    s = sum(f(i) * x[i] for i in 1:n; init = 0.0)
    return s
end

@kernel apply_pair(f, x, y, n) = begin
    s = sum(f(i, y[i]) * x[i] for i in 1:n; init = 0.0)
    return s
end

@kernel apply_thunk(f, x) = begin
    s = f() * sum(x)
    return s
end

@kernel apply_via_loop(f, x, n) = begin
    s = let acc = 0.0
        for i in 1:n
            acc += f(i) * x[i]
        end
        acc
    end
    return s
end

@kernel apply_via_plate(f, x) = begin
    vals = plate(1:length(x)) do i
        f(i) * x[i]
    end
    s = sum(vals)
    return s
end

@kernel renewal_scan(f, R, past, G) = begin
    out = scan(R; init = past) do state, r
        inc = r * sum(f(s) * state[s] for s in 1:G; init = 0.0)
        next = vcat(inc, state[1:(end - 1)])
        (next, inc)
    end
    total = sum(out)
    return total
end

@kernel forward_apply(f, x, n) = begin
    s = apply_at(f, x, n)
    return s
end

@traceable function traceable_apply(f, x, n)
    s = 0.0
    for i in 1:n
        s += f(i) * x[i]
    end
    return s
end

plain_apply(f, x) = f(1) * x[1] + f(2) * x[2]

const _PROVIDED = Dict{Any,ReactiveKernels.TraceableSource}()
function provided_apply(f, x, n)
    s = 0.0
    for i in 1:n
        s += f(i) * x[i]
    end
    return s
end
_PROVIDED[provided_apply] = ReactiveKernels.TraceableSource(
    (:f, :x, :n),
    quote
        s = 0.0
        for i in 1:n
            s += f(i) * x[i]
        end
        return s
    end,
    @__MODULE__,
)
ReactiveKernels.register_source_provider!((f, ::Type{<:Tuple}) -> get(_PROVIDED, f, nothing))

end # module CalleeMod

const SCALE = 2.5
const APPLY_AT_PREPARED = prepare(CalleeMod.apply_at)

# Device lambdas: bare, 1-tuple, typed, multi-arg, 0-arg, anonymous function,
# do-block, body locals, captures (data + parameter + module global), shadowing.
@kernel k_bare(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(i -> w[i], w .* a, n)
    return s
end

@kernel k_tuple_param(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(((i,) -> w[i]), w .* a, n)
    return s
end

@kernel k_typed_param(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at((i::Int) -> w[i], w .* a, n)
    return s
end

@kernel k_body_locals(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(i -> (t = 2.0 * w[i]; u = t / 2.0 + a; u), w, n)
    return s
end

@kernel k_local_keyword(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(i -> begin
        local a = 2.0 * w[i]
        a / 2.0
    end, w .* a, n)
    return s
end

@kernel k_if_inside_lambda(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(i -> begin
        t = 0.0
        if i > 1
            t = w[i] * a
        else
            t = w[i] + a
        end
        u = i > 2 ? t + 0.5 : t - 0.5
        u
    end, w, n)
    return s
end

@kernel k_multi_arg(a::Float64, w::Vector{Float64}, y::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_pair((i, yi) -> a * w[i] + yi, w, y, n)
    return s
end

@kernel k_zero_arg(a::Float64, w::Vector{Float64}) = begin
    s = CalleeMod.apply_thunk(() -> a + SCALE, w)
    return s
end

@kernel k_anon_function(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(function (i)
        t = a * w[i]
        t + SCALE
    end, w, n)
    return s
end

@kernel k_do_block(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(w .* a, n) do i
        w[i] * SCALE
    end
    return s
end

@kernel k_param_capture(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(((i,) -> a * w[i]), w, n)
    return s
end

@kernel k_shadowing(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(((a,) -> w[a]), w, n)
    total = s + a
    return total
end

@kernel k_shadowing_device(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(((a,) -> w[a]), w .* a, n)
    total = s + a
    return total
end

@kernel k_loop_plate_scan(a::Float64, w::Vector{Float64}, R::Vector{Float64},
                          past::Vector{Float64}, G::Int) = begin
    s1 = CalleeMod.apply_via_loop(i -> a * w[i], w, length(w))
    s2 = CalleeMod.apply_via_plate(i -> a * w[i], w)
    s3 = CalleeMod.renewal_scan(R .* a, past, G) do s
        w[s]
    end
    total = s1 + s2 + s3
    return total
end

@kernel k_nested_forward(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.forward_apply(i -> a * w[i], w, n)
    return s
end

@kernel k_helpers(a::Float64, w::Vector{Float64}, n::Int) = begin
    s1 = CalleeMod.traceable_apply(i -> a * w[i], w, n)
    s2 = CalleeMod.provided_apply(i -> a * w[i] + 1.0, w, n)
    s3 = CalleeMod.plain_apply(i -> a * w[i], w)
    total = s1 + s2 + s3
    return total
end

@kernel k_broadcast_and_map(a::Float64, w::Vector{Float64}) = begin
    v1 = (x -> a * x + 1.0).(w)
    v2 = map(x -> a * x^2, w)
    f = x -> a * x - 0.5
    v3 = f.(w)
    total = sum(v1) + sum(v2) + sum(v3)
    return total
end

@kernel k_local_lambda_binding(a::Float64, w::Vector{Float64}, n::Int) = begin
    f = i -> w[i]
    s = CalleeMod.apply_at(f, w .* a, n)
    return s
end

# Helper deduplication: two distinct lambdas with identical argument types
# must emit two helpers and not collide; two identical lambdas on different
# lines (including arrow vs do-block) share one helper. Tested both for
# `@traceable` helpers and for unspliced `PreparedKernel` calls
# (`_jax_plan_call` / `_host_plan_call`).
@kernel k_dedup_distinct(a::Float64, w::Vector{Float64}, n::Int) = begin
    s1 = CalleeMod.traceable_apply(i -> w[i], w .* a, n)
    s2 = CalleeMod.traceable_apply(i -> 2.0 * w[i] + 1.0, w .* a, n)
    s3 = APPLY_AT_PREPARED(i -> w[i], w .* a, n)
    s4 = APPLY_AT_PREPARED(i -> 2.0 * w[i] + 1.0, w .* a, n)
    total = s1 + s2 + s3 + s4
    return total
end

@kernel k_dedup_same(a::Float64, w::Vector{Float64}, n::Int) = begin
    s1 = CalleeMod.traceable_apply(i -> w[i], w .* a, n)
    s2 = CalleeMod.traceable_apply(w .* (2.0 * a), n) do i
        w[i]
    end
    s3 = APPLY_AT_PREPARED(i -> w[i], w .* a, n)
    s4 = APPLY_AT_PREPARED(w .* (2.0 * a), n) do i
        w[i]
    end
    total = s1 + s2 + s3 + s4
    return total
end

# Host prepare_data: data-only kernel & traceable helper calls with capturing
# and shadowing lambdas, scan, plate, and body locals, plus distinct and
# identical host lambdas passed to unspliced helpers.
@kernel k_host_data_only(a::Float64, w::Vector{Float64}, R::Vector{Float64},
                         past::Vector{Float64}, n::Int, G::Int) = begin
    s1 = CalleeMod.apply_at(((a,) -> w[a]), w, n)
    s2 = CalleeMod.apply_at(i -> (t = 2.0 * w[i]; t / 2.0), w, n)
    s3 = CalleeMod.traceable_apply(i -> w[i] * SCALE, w, n)
    s4 = CalleeMod.apply_via_plate(i -> w[i], w)
    s5 = CalleeMod.renewal_scan(R, past, G) do s
        w[s]
    end
    s6 = CalleeMod.traceable_apply(i -> 3.0 * w[i], w, n)
    s7 = APPLY_AT_PREPARED(i -> w[i], w, n)
    s8 = APPLY_AT_PREPARED(i -> 2.0 * w[i] + 1.0, w, n)
    s9 = APPLY_AT_PREPARED(w, n) do i
        w[i]
    end
    s10 = sum((x -> x * SCALE + 1.0).(w))
    total = a * (s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10)
    return total
end

# Unsupported constructs that must raise JAXEmissionError without leaking `<lambda>`.
@kernel k_bad_destructure(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(((i, j),) -> w[i], w .* a, n)
    return s
end

@kernel k_bad_return(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at(i -> (return w[i]), w .* a, n)
    return s
end

@kernel k_bad_default(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at((i = 1) -> w[i], w .* a, n)
    return s
end

@kernel k_bad_default_multi(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_pair((i = 1, y = 2.0) -> w[i] + y, w .* a, w, n)
    return s
end

@kernel k_bad_vararg(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at((args...) -> w[1], w .* a, n)
    return s
end

@kernel k_bad_type_mismatch(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = CalleeMod.apply_at((i::Float64) -> w[1], w .* a, n)
    return s
end

@traceable function bad_rebind_helper(a, w, n)
    return CalleeMod.apply_at(i -> (a = 2.0; w[i]), w, n)
end

@kernel k_bad_rebind_outer(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = bad_rebind_helper(a, w, n)
    return s
end

@traceable function bad_nested_rebind_helper(a, w, n)
    return CalleeMod.apply_at(i -> CalleeMod.apply_at(j -> (a = 2.0; w[i] + w[j]), w, n), w, n)
end

@kernel k_bad_nested_rebind(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = bad_nested_rebind_helper(a, w, n)
    return s
end

@traceable bad_mutate_outer_helper(a, w, n) = CalleeMod.apply_at(i -> (w[i] = 1.0; w[i]), w .* a, n)
@kernel k_bad_mutate_outer(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = bad_mutate_outer_helper(a, w, n)
    return s
end

@kernel k_bad_return_lambda(w::Vector{Float64}) = begin
    f = i -> w[i]
    return f
end

@kernel k_bad_array_lambda(w::Vector{Float64}) = begin
    fs = [i -> w[i]]
    return length(fs)
end

@kernel k_bad_cond_lambda(a::Float64, w::Vector{Float64}, n::Int) = begin
    f = a > 0.0 ? (i -> w[i]) : (i -> 2.0 * w[i])
    s = CalleeMod.apply_at(f, w, n)
    return s
end

@traceable function bad_loop_carry_helper(w, x, n)
    f = i -> w[i]
    for k in 1:n
        f = i -> k * w[i]
    end
    return CalleeMod.apply_at(f, x, n)
end

@kernel k_bad_loop_carry_lambda(a::Float64, w::Vector{Float64}, n::Int) = begin
    s = bad_loop_carry_helper(w, w .* a, n)
    return s
end

function check_parity(spec, have, want, args; data = nothing)
    src = data === nothing ? jax_source(spec; have, want) :
          jax_source(spec; have, want, data)
    text = string(src)
    @test !occursin("<lambda>", text)
    @test !occursin("<closure>", text)
    @test !occursin("<function ", text)
    if rk_jax_available()
        native = prepare(spec; have, want)
        expected = native(args...)
        got = rk_jax_evaluate(src, :kernel, args; grad = true,
                              prepare = data === nothing ? false : :arguments)
        @test got.value ≈ expected rtol = 1e-12 atol = 1e-12
        # Ordinary Enzyme Reverse derivative w.r.t. the first (scalar) argument.
        deriv = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
            Enzyme.Active(first(args)), map(Enzyme.Const, Base.tail(args))...)[1][1]
        @test only(got.grad) ≈ deriv rtol = 1e-10 atol = 1e-10
    else
        @test_skip false
    end
    src
end

@testset "jax_source: device lambdas passed to @kernel and helpers" begin
    w = [1.0, 2.0, 3.0, 0.5]
    y = [0.4, -0.3, 1.2, 0.8]
    a = 0.7
    n = 3
    for (spec, want) in (
        (k_bare, :s),
        (k_tuple_param, :s),
        (k_typed_param, :s),
        (k_body_locals, :s),
        (k_local_keyword, :s),
        (k_if_inside_lambda, :s),
        (k_anon_function, :s),
        (k_do_block, :s),
        (k_param_capture, :s),
        (k_shadowing_device, :total),
        (k_nested_forward, :s),
        (k_helpers, :total),
        (k_local_lambda_binding, :s),
    )
        # Every case depends on parameter `a`, so the lambda call stays in the
        # JAX device function while `w` and `n` cross as prepared data.
        check_parity(spec, (:a, :w, :n), want, (a, w, n); data = (:w, :n))
    end
    check_parity(k_multi_arg, (:a, :w, :y, :n), :s, (a, w, y, n); data = (:w, :y, :n))
    check_parity(k_zero_arg, (:a, :w), :s, (a, w))
    check_parity(k_broadcast_and_map, (:a, :w), :total, (a, w))
    # Scan + plate + for-loop kernel taking lambdas (device).
    R = [1.2, 0.8, 1.5, 0.9]
    past = [2.0, 1.0, 0.5]
    check_parity(k_loop_plate_scan, (:a, :w, :R, :past, :G), :total,
                 (a, w, R, past, 3); data = (:w, :R, :past, :G))
    # Shadowing lambda folded into host prepare_data when `w` is also data.
    src_shadow_host = check_parity(k_shadowing, (:a, :w, :n), :total, (a, w, n); data = (:w, :n))
    @test occursin("def prepare_data(", src_shadow_host.text)
    @test !occursin("Computed by the functions (no host translation)", src_shadow_host.text)
    # Captured value from an enclosing local scope (`@kernel` capture).
    let local_factor = 1.75
        @kernel k_kernel_capture(a::Float64, w::Vector{Float64}, n::Int) = begin
            s = CalleeMod.apply_at(i -> local_factor * w[i], w .* a, n)
            return s
        end
        check_parity(k_kernel_capture, (:a, :w, :n), :s, (a, w, n); data = (:w, :n))
    end
end

@testset "jax_source: helper deduplication across distinct and identical lambdas" begin
    w = [1.0, 2.0, 3.0]
    a = 0.6
    n = 3
    src_distinct = check_parity(k_dedup_distinct, (:a, :w, :n), :total, (a, w, n); data = (:w, :n))
    # Two distinct lambdas with the same argument types must get two helpers
    # for both `@traceable` (`traceable_apply`) and `PreparedKernel` (`_s`).
    @test count(r"(?m)^def traceable_apply(?:_\d+)?\(", src_distinct.text) == 2
    @test count(r"(?m)^def _s(?:_\d+)?\(", src_distinct.text) == 2
    src_same = check_parity(k_dedup_same, (:a, :w, :n), :total, (a, w, n); data = (:w, :n))
    # Identical lambda (arrow vs do-block on different lines) shares one helper.
    @test count(r"(?m)^def traceable_apply(?:_\d+)?\(", src_same.text) == 1
    @test count(r"(?m)^def _s(?:_\d+)?\(", src_same.text) == 1
end

@testset "jax_source: host prepare_data lambdas" begin
    a = 0.7
    R = [1.2, 0.8, 1.5, 0.9]
    past = [2.0, 1.0, 0.5]
    w = [0.5, 0.3, 0.2, 0.1]
    src = check_parity(k_host_data_only, (:a, :w, :R, :past, :n, :G), :total,
                       (a, w, R, past, 3, 3); data = (:w, :R, :past, :n, :G))
    @test occursin("def prepare_data(", src.text)
    # None of the data-only calls fell back from prepare_data.
    @test !occursin("Computed by the functions (no host translation)", src.text)
    # Distinct host lambdas did not collide for `@traceable` or `PreparedKernel`,
    # while the identical arrow and do-block calls to `APPLY_AT_PREPARED` share one.
    @test count(r"(?m)^def _traceable_apply_np(?:_\d+)?\(", src.text) == 2
    @test count(r"(?m)^def _s_np(?:_\d+)?\(", src.text) == 2
end

@testset "jax_source: runtime-size invariance (no unrolling of data-derived loops)" begin
    a = 0.7
    s_small = check_parity(k_bare, (:a, :w, :n), :s, (a, [1.0, 2.0, 3.0], 3); data = (:w, :n))
    s_large = check_parity(k_bare, (:a, :w, :n), :s, (a, collect(1.0:11.0), 11); data = (:w, :n))
    @test s_small.text == s_large.text
    @test occursin("jax.vmap", s_small.text)
    # Also for scan + loop + plate across two sizes.
    r_small = check_parity(k_loop_plate_scan, (:a, :w, :R, :past, :G), :total,
                           (a, [0.5, 0.3, 0.2], [1.1, 0.9], [2.0, 1.0, 0.5], 3);
                           data = (:w, :R, :past, :G))
    r_large = check_parity(k_loop_plate_scan, (:a, :w, :R, :past, :G), :total,
                           (a, fill(0.1, 8), fill(1.05, 9), fill(1.0, 8), 8);
                           data = (:w, :R, :past, :G))
    @test r_small.text == r_large.text
    @test occursin("jax.lax.scan", r_small.text)
    @test occursin("jax.lax.fori_loop", r_small.text)
end

@testset "jax_source: unsupported lambda constructs raise JAXEmissionError cleanly" begin
    cases = (
        (k_bad_destructure, (:a, :w, :n), :s, (:n,), "destructures"),
        (k_bad_destructure, (:a, :w, :n), :s, (:w, :n), "destructures"),
        (k_bad_return, (:a, :w, :n), :s, (:n,), "`return`"),
        (k_bad_return, (:a, :w, :n), :s, (:w, :n), "`return`"),
        (k_bad_default, (:a, :w, :n), :s, (:n,), "default parameter"),
        (k_bad_default_multi, (:a, :w, :n), :s, (:n,), "default parameter"),
        (k_bad_vararg, (:a, :w, :n), :s, (:n,), "vararg"),
        (k_bad_type_mismatch, (:a, :w, :n), :s, (:n,), "requires `Float64`"),
        (k_bad_rebind_outer, (:a, :w, :n), :s, (:n,), "rebinds the outer local `a`"),
        (k_bad_nested_rebind, (:a, :w, :n), :s, (:n,), "rebinds the outer local `a`"),
        (k_bad_mutate_outer, (:a, :w, :n), :s, (:n,), "mutates the outer local `w`"),
        (k_bad_return_lambda, (:w,), :f, nothing, "returning a callable"),
        (k_bad_array_lambda, (:w,), :fs, nothing, "storing a callable"),
        (k_bad_cond_lambda, (:a, :w, :n), :s, (:n,), "conditional"),
        (k_bad_loop_carry_lambda, (:a, :w, :n), :s, (:n,), "loop"),
    )
    for (spec, have, want, data, expected) in cases
        err = try
            data === nothing ? jax_source(spec; have, want) : jax_source(spec; have, want, data)
            nothing
        catch e
            e
        end
        @test err isa ReactiveKernels.JAXEmissionError
        message = sprint(showerror, err)
        @test occursin(expected, message)
        # It quotes what the author wrote, not a name the compiler made.
        @test !occursin("##", message)
    end
end

# A `let` owns the names it binds and those it declares `local`; an assignment
# to any other local of the function around it outlives the block.
module LetScopes
using ReactiveKernels
@kernel reassigned(xs::Vector{Float64}) = begin
    total = begin y = sum(xs); let k = 3.0; y = k * y; end; y end
    return total
end
@kernel in_do_block(xs::Vector{Float64}) = begin
    total = sum(map(xs) do v; y = v; let k = 3.0; y = k * y; end; y; end)
    return total
end
@kernel nested(xs::Vector{Float64}) = begin
    total = begin
        y = sum(xs); z = 1.0
        let k = 2.0
            let y = 10.0; z = y + k; end
            y += z
        end
        y * z
    end
    return total
end
@kernel owned(xs::Vector{Float64}) = begin
    total = begin
        y = sum(xs); z = 1.0
        w = let y = 2y; local z; z = y + 1; y += z; y end
        w + 10y + 100z
    end
    return total
end
@kernel header_value(xs::Vector{Float64}) = begin
    total = begin y = sum(xs); w = let k = (y = 2y; y), y = 5.0; k + y end; w + 10y end
    return total
end
@kernel array_write(xs::Vector{Float64}) = begin
    total = begin a = 2 .* xs; let k = 3.0; a[1] = k; end; sum(a) end
    return total
end
end

@testset "a let keeps assignments to the locals around it" begin
    xs = [-2.0, 3.0, 4.0]
    s = sum(xs)
    for (spec, expected) in ((LetScopes.reassigned, 3s), (LetScopes.in_do_block, 3s),
                             (LetScopes.nested, (s + 12) * 12),
                             (LetScopes.owned, (4s + 1) + 10s + 100),
                             (LetScopes.header_value, (2s + 5) + 20s),
                             (LetScopes.array_write, 2s + 4 + 3))
        source = jax_source(spec; have = :xs, want = :total)
        @test prepare(spec)(xs) == expected
        rk_jax_available() &&
            @test rk_jax_evaluate(source, :kernel, (xs,)).value ≈ expected
    end
end

increment(x) = x + 1

@kernel convert_value(x::Float64) = begin
    T = Float32
    y = T(x)
    return y
end

@testset "one recipe supplies a function or type that another calls" begin
    body = KernelSpec(:(calc(x::Float64, f::$(typeof(increment))) = begin
        y = f(x)
        return y
    end); mod = @__MODULE__)
    helper = KernelSpec(:(provide() = begin
        f::$(typeof(increment)) = $increment
        return f
    end); mod = @__MODULE__)
    spec = ReactiveKernels.compose(body, helper)
    @test prepare(spec; have = (:x,), want = :y)(3.0) == 4.0
    check_parity(spec, (:x,), :y, (3.0,))
    check_parity(spec, (:x,), :y, (-2.0,); data = ())
    # With all inputs bound, the call moves into prepare_data.
    host = jax_source(spec; have = (:x,), want = :y, data = (:x,))
    @test !occursin("<function ", host.text)
    check_parity(convert_value, (:x,), :y, (1.2,))
    # A JAX result needs a runtime representation. Only the call has one.
    @test_throws ReactiveKernels.JAXEmissionError jax_source(helper; have = (), want = :f)
end

# A function or type in a tuple has no Python value: it stays with the
# translation, as one bound to a name does, and the other fields are computed.
module CallableTuples
using ReactiveKernels
@kernel destructured(xs::Vector{Float64}) = begin
    total = begin (c, b) = (abs, sum(xs)); c(b) end
    return total
end
@kernel named(xs::Vector{Float64}) = begin
    total = begin (; f, b) = (; f = abs, b = sum(xs)); f(b) + 2b end
    return total
end
@kernel named_local(xs::Vector{Float64}) = begin
    total = begin
        double = v -> 2v
        (; f, b) = (; f = double, b = sum(xs))
        (; g) = (g = double, b = b)
        f(b) + g(b)
    end
    return total
end
@kernel nested(xs::Vector{Float64}) = begin
    total = begin ((f, g), b) = ((abs, sin), sum(xs)); f(b) + g(b) end
    return total
end
@kernel with_type(xs::Vector{Float64}) = begin
    total = begin (T, b) = (Float64, sum(xs)); T(b) + one(T) end
    return total
end
@kernel with_colon(xs::Vector{Float64}) = begin
    total = begin d = (:, 1); sum(reshape(xs, d)) end
    return total
end
@kernel two_recipes(xs::Vector{Float64}) = begin
    pair = (abs, sum(xs))
    total = begin (f, b) = pair; f(b) end
    return total
end
@kernel in_cells(xs::Vector{Float64}) = begin
    cells = plate(xs) do x
        (f, b) = (abs, x)
        f(b) + 2b
    end
    total = sum(cells)
    return total
end
const magnitude = compile_helper(:(magnitude(xs) = begin (c, b) = (abs, sum(xs)); c(b) end);
                                 mod = @__MODULE__)
@kernel in_helper(xs::Vector{Float64}) = begin
    total = magnitude(xs)
    return total
end
@kernel called_in_place(xs::Vector{Float64}) = begin
    total = begin t = (abs, sum(xs)); t[1](t[2]) end
    return total
end
end

@testset "a tuple that holds a function or a type" begin
    xs = [-2.0, -3.5, 1.0]
    s = sum(xs)
    for (spec, expected) in ((CallableTuples.destructured, abs(s)),
                             (CallableTuples.named, abs(s) + 2s),
                             (CallableTuples.named_local, 4s),
                             (CallableTuples.nested, abs(s) + sin(s)),
                             (CallableTuples.with_type, s + 1),
                             (CallableTuples.with_colon, s),
                             (CallableTuples.two_recipes, abs(s)),
                             (CallableTuples.in_cells, sum(abs, xs) + 2s),
                             (CallableTuples.in_helper, abs(s)))
        source = jax_source(spec; have = :xs, want = :total)
        @test !occursin(r"<(function|type|record|tuple)", string(source))
        @test prepare(spec)(xs) ≈ expected
        rk_jax_available() &&
            @test rk_jax_evaluate(source, :kernel, (xs,)).value ≈ expected
    end
    @test_throws "t[1]" jax_source(CallableTuples.called_in_place; have = :xs, want = :total)
end

end # module JAXLambdaTests
