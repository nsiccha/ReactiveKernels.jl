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

const JAX_KO_FORMS = (:jax_ko_name, :jax_ko_expression, :jax_ko_no_keyword, :jax_ko_argument, :jax_ko_before, :jax_ko_keyword_name,
    :jax_ko_keyword_expression, :jax_ko_two_keywords, :jax_ko_both_sides, :jax_ko_field, :jax_ko_splat, :jax_ko_array, :jax_ko_written,
    :jax_ko_written_copy, :jax_ko_dotted_name, :jax_ko_dotted_field)
for form in JAX_KO_FORMS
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
