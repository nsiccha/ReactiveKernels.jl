using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# In a call with a keyword Julia computes the arguments, and the keywords before the `;`, as they
# are written, then the keywords after it. It reads last what is only a name, a field of one or a
# splat of those. An argument that assigns a name so changes what an earlier one passes.
@traceable jax_ko_shift(x; by = 0.0) = x + by
@traceable jax_ko_four(x, y; by = 0.0, to = 0.0) = x + 10y + 100by + 1000to
@traceable jax_ko_sum(v; by = 0.0) = sum(v) + by

@traceable jax_ko_name(x) = (k = 1.0; jax_ko_shift(k; by = (k = x; 10k)))
@traceable jax_ko_expression(x) = (k = 1.0; jax_ko_shift(2k; by = (k = x; 10k)))
@traceable jax_ko_no_keyword(x) = (k = 1.0; jax_ko_four(k, (k = x; 3k)))
@traceable jax_ko_argument(x) = (k = 1.0; jax_ko_four(k, (k = x; 3k); by = 1.0))
@traceable jax_ko_before(x) = (k = 1.0; jax_ko_four(by = (k = x; 3k), 2k, k))
@traceable jax_ko_keyword_name(x) = (k = 1.0; jax_ko_four(to = k, (k = x; 3k), 2.0))
@traceable jax_ko_keyword_expression(x) = (k = 1.0; jax_ko_four(to = 2k, (k = x; 3k), 2.0))
@traceable jax_ko_two_keywords(x) = (k = 1.0; jax_ko_four(1.0, 2.0; by = k, to = (k = x; 3k)))
@traceable jax_ko_both_sides(x) = (k = 1.0; jax_ko_four(k, 2.0, to = (k = 3x; k); by = (k = x + k; k)))
@traceable jax_ko_field(x) = (p = (; a = 1.0); jax_ko_shift(p.a; by = (p = (; a = x); 1.0)))
@traceable jax_ko_splat(x) = (t = (1.0, 2.0); jax_ko_four(t...; by = (t = (x, 3x); 1.0)))
@traceable jax_ko_array(x) = (v = [1.0, 2.0]; jax_ko_sum(v; by = (v = [x, 3x, 5.0]; 1.0)))
@traceable jax_ko_written(x) = (v = [1.0, 2.0]; jax_ko_sum(v; by = (v[1] = x; 1.0)))
@traceable jax_ko_written_copy(x) = (v = [1.0, 2.0]; jax_ko_sum(2 .* v; by = (v[1] = x; 1.0)))
# A dotted call reads a field with the other arguments, and only a name last.
@traceable jax_ko_dotted_name(x) = (v = [1.0, 2.0]; sum(jax_ko_shift.(v; by = (v = [x, 3x]; 1.0))))
@traceable jax_ko_dotted_field(x) = (p = (; a = [x, 2.0]); sum(jax_ko_shift.(p.a; by = (p = (; a = [5.0, 3x]); 1.0))))

# Julia takes the sequence at the generator's place in the call. The filter
# and element read their captures later, after both arguments are ready.
@traceable jax_ko_init_first(x) = (v = [1.0, 2.0]; sum(init = (v = [x, 3.0]; 1.0), (a for a in v)))
@traceable jax_ko_init_last(x) = (v = [1.0, 2.0]; sum((a for a in v); init = (v = [x, 3.0]; 1.0)))
@traceable jax_ko_init_filter(x) = (v = [1.0, 2.0]; sum((a * v[1] for a in v if 1.5a > v[1]); init = (v = [x, 3.0]; 1.0)))
@traceable jax_ko_init_once(x) = (k = 1.0; sum(init = (k += x; k), (k * a for a in (k += 1; [1.0, 2.0]))) + k)
@traceable jax_ko_init_name(x) = (k = 1.0; sum(init = k, (a for a in (k = x; [1.0, 2.0]))) + k)
# A store reaches another name of the array and the live input to zip.
# The scaled input to zip has already been computed.
@traceable jax_ko_init_store(x) = (v = [1.0, 1.5]; w = v; maximum(init = (v[1] = x; 1.0), (a for a in 2 .* w)))
@traceable jax_ko_init_zip(x) = (v = [1.0, 2.0]; sum((a + b for (a, b) in zip(v, 2 .* v)); init = (v[1] = x; 1.0)))

const JAX_KO_FORMS = (:jax_ko_name, :jax_ko_expression, :jax_ko_no_keyword, :jax_ko_argument, :jax_ko_before, :jax_ko_keyword_name,
    :jax_ko_keyword_expression, :jax_ko_two_keywords, :jax_ko_both_sides, :jax_ko_field, :jax_ko_splat, :jax_ko_array, :jax_ko_written,
    :jax_ko_written_copy, :jax_ko_dotted_name, :jax_ko_dotted_field)
const JAX_KO_GENERATORS = (:jax_ko_init_first, :jax_ko_init_last, :jax_ko_init_filter, :jax_ko_init_once,
    :jax_ko_init_name, :jax_ko_init_store, :jax_ko_init_zip)
for form in (JAX_KO_FORMS..., JAX_KO_GENERATORS...)
    # The second has the call in `prepare_data`.
    @eval begin
        @kernel $(Symbol(form, :_kernel))(x::Float64) = begin
            y = $form(x)
        end
        @kernel $(Symbol(form, :_data))(u::Float64, d::Float64) = begin
            c = $form(d)
            y = c * u
        end
    end
end

@testset "jax_source: the arguments of a call with a keyword, in Julia's order" begin
    cases = Any[]
    for form in JAX_KO_FORMS
        kernel, data = Symbol(form, :_kernel), Symbol(form, :_data)
        push!(cases, (; name = kernel, kernel = getfield(@__MODULE__, kernel), args = (2.0,), have = (:x,), data = (;), want = :y, grad = true))
        push!(cases, (; name = data, kernel = getfield(@__MODULE__, data), args = (1.5, 2.0), have = (:u, :d), data = (; d = 2.0), want = :y, grad = true))
    end
    rk_jax_test_cases(cases)
end

@testset "jax_source: generator iterators, init and captured names" begin
    @test jax_ko_init_first(2.0) == 6.0
    @test jax_ko_init_last(2.0) == 4.0
    cases = Any[]
    for form in JAX_KO_GENERATORS
        f = getfield(@__MODULE__, form)
        device = jax_source(getfield(@__MODULE__, Symbol(form, :_kernel)); have = (:x,), want = :y)
        host = jax_source(getfield(@__MODULE__, Symbol(form, :_data)); have = (:u, :d), want = :y, data = (; d = 2.0))
        @test haskey(host.prepared, :c)
        # Reuse both modules. The filter keeps one element at 2 and none at 5.
        for x in (2.0, 5.0)
            value = f(x)
            slope = only(rk_fd_gradient(v -> f(v[1]), [x]))
            push!(cases, (; form, src = device, args = (x,), grad = true, prepare = false, value, slope))
            push!(cases, (; form, src = host, args = (1.5, x), grad = true, prepare = true, value = 1.5value, slope = value))
        end
    end
    if rk_jax_available()
        @testset "$(c.form) $(c.args)" for (c, got) in zip(cases, rk_jax_evaluate_cases(cases))
            @test haskey(got, :value) && got.value ≈ c.value
            @test haskey(got, :grad) && isapprox(got.grad, c.slope; rtol = 1e-5, atol = 1e-6)
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
