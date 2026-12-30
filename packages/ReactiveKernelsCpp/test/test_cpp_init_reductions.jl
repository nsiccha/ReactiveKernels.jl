module CppInitReductionTests
# `sum`, `prod`, `maximum` and `minimum` with `init`, over an array, a generator and a
# tuple (snag `reductions-with-c8f3739b`). Native Julia is the reference.
using Libdl
include("cpp_generator_cases.jl")

const T = nothing  # translated

# `e` holds no entries. `(r === v) * 1.0` also compares the type, and NaN with NaN.
const CASES = [
    # The forms of the snag, from a number that takes part in the result.
    (:sum_mapped,         :(sum(abs, x; init = 0.5)),                                       T, T),
    (:sum_plain,          :(sum(x; init = 0.5)),                                            T, T),
    (:prod_mapped,        :(prod(abs, x; init = 0.5)),                                      T, T),
    (:prod_plain,         :(prod(x; init = 0.5)),                                           T, T),
    (:maximum_mapped,     :(maximum(abs, x; init = 3.5)),                                   T, T),
    (:maximum_plain,      :(maximum(x; init = 3.5)),                                        T, T),
    (:minimum_mapped,     :(minimum(abs, x; init = 0.3)),                                   T, T),
    (:minimum_plain,      :(minimum(x; init = 0.3)),                                        T, T),
    (:sum_generator,      :(sum(abs(v) for v in x; init = 0.5)),                            T, T),
    (:prod_generator,     :(prod(abs(v) for v in x; init = 0.5)),                           T, T),
    (:maximum_generator,  :(maximum(abs(v) for v in x; init = 3.5)),                        T, T),
    (:minimum_generator,  :(minimum(abs(v) for v in x; init = 0.3)),                        T, T),
    # No entries give `init`.
    (:none_arrays,        :(e = x[1:0]; sum(abs, e; init = 1.5) + 10 * prod(e; init = 2.5) +
                            100 * maximum(e; init = 3.5) + 1000 * minimum(abs, e; init = 4.5)), T, T),
    (:none_generators,    :(e = x[1:0]; sum(2v for v in e; init = 1.5) + 10 * prod(2v for v in e; init = 2.5) +
                            100 * maximum(2v for v in e; init = 3.5) + 1000 * minimum(2v for v in e; init = 4.5)), T, T),
    (:none_infinite,      :(e = x[1:0]; (maximum(e; init = -Inf) === -Inf) * 1.0 +
                            2.0 * (minimum(v for v in e; init = Inf) === Inf)),             T, T),
    # `init` as a keyword before the semicolon, as a shorthand, and computed.
    (:comma_array,        :(sum(abs, x, init = 0.5)),                                       T, T),
    (:comma_generator,    :(sum((abs(v) for v in x), init = 0.5)),                          T, T),
    (:comma_maximum,      :(maximum((abs(v) for v in x), init = 9.0)),                      T, T),
    (:shorthand,          :(init = 2.0 * b[1]; prod(x; init) + maximum(v for v in x; init)), T, T),
    (:own_function,       :(prod(v -> v + b[1], x; init = 2.0)),                            T, T),
    (:own_functions,      :(k = 2.0 * b[1]; sum(v -> v * k, x; init = 1) + maximum(v -> v - k, x; init = -9.0) +
                            minimum(entry -> entry + k, x .* b; init = 1e3) + maximum(v -> v * k, x[1:0]; init = 0)), T, T),
    (:own_function_typed, :(k = 2; (sum(v -> v * k, [3, -4]; init = 1) === -1) * 1.0 + prod(v -> v > k, x; init = true)), T, T),
    # A function beside a generator applies to each element.
    (:beside_sum,         :(sum(abs, (v - 3.0 for v in x))),                                T, T),
    (:beside_init,        :(sum(abs2, (v - 3.0 for v in x); init = 0.5)),                   T, T),
    (:beside_prod,        :(prod(abs, (v - 3.5 for v in x))),                               T, T),
    (:beside_maximum,     :(maximum(v -> v * v, (v - 3.0 for v in x); init = 0.5)),         T, T),
    # The variable of the generator is not that of the function beside it.
    (:beside_names,       :(v = 10.0; sum(u -> u * v, (v - 3.0 for v in x))),               T, T),
    # Several iterators, filters, ranges and inner loops.
    (:two_iterators,      :(prod(x[i] + j for i in 1:2, j in 1:2; init = 0.5)),             T, T),
    (:two_maximum,        :(maximum(x[i] - j for i in 1:2, j in 1:2)),                      T, T),
    (:filtered,           :(maximum(v for v in x if v < 3.5; init = -9.0)),                 T, T),
    (:filtered_out,       :(minimum(v for v in x if v > 100.0; init = 9.0)),                T, T),
    (:filtered_two,       :(prod(x[i] * x[j] for i in 1:2, j in 1:2 if i < j; init = 3.0)), T, T),
    (:nested,             :(sum(maximum(u * v for u in x; init = 0.0) for v in x; init = 0.0)), T, T),
    (:in_loop,            :(s = 0.0; for v in x; s += prod(v + u for u in b; init = 1.0) + minimum(b; init = v); end; s), T, T),
    # Without `init`, from the first element.
    (:bare_prod,          :(prod(v + 1.0 for v in x)),                                      T, T),
    (:bare_maximum,       :(maximum(-abs(v) for v in x)),                                   T, T),
    (:bare_minimum,       :(minimum(v for v in x)),                                         T, T),
    (:bare_empty,         :(e = x[1:0]; sum(v for v in e) + 10 * prod(v for v in e) + 100 * prod(abs, (v for v in e))), T, T),
    # Julia folds in order from `init`: adding the entries first gives another number.
    (:ordered_array,      :(sum(x .* 0.1; init = 1e16)),                                    T, T),
    (:ordered_ones,       :(sum(x .* 0.0 .+ 1.0; init = 1e16) - 1e16),                      T, T),
    (:ordered_generator,  :(sum(v * 0.0 + 1.0 for v in x; init = 1e16) - 1e16),             T, T),
    # NaN wins, and the zeros are ordered.
    (:nan_init,           :((maximum(x; init = NaN) === NaN) * 1.0 + 2.0 * (minimum(v for v in x; init = NaN) === NaN)), T, T),
    # The sign of a NaN from arithmetic is not fixed: Julia 1.14 gives another one with `-O0` than with `-O2`.
    (:nan_entry,          :(r = maximum(v / 0.0 * 0.0 for v in x; init = 1.0); (r isa Float64 && isnan(r)) * 1.0 +
                            2.0 * isnan(minimum(v -> v / 0.0 * 0.0, x; init = 1.0))),       T, T),
    (:zeros,              :(z = x .* 0.0; 1 / maximum(-abs.(z); init = 0.0) == Inf ? 1 / minimum(abs(v) for v in z; init = -0.0) : 0.0), T, T),
    # The result has the type that `init` and the entries give together.
    (:integer_init,       :((sum(x; init = 1) + prod(x; init = 2) + maximum(x; init = 1) + minimum(v for v in x; init = 1)) / 1), T, T),
    (:integer_entries,    :(k = [3, -4]; (sum(k; init = 0.5) + prod(abs, k; init = 0.5) + maximum(k; init = 3.5) + minimum(i for i in k; init = -3.5))), T, T),
    (:integer_infinite,   :(k = [3, -4]; (maximum(k; init = -Inf) === 3.0) * 1.0 + 2.0 * (maximum(k[1:0]; init = -Inf) === -Inf)), T, T),
    (:integer_results,    :(k = [3, -4]; (prod(i for i in k; init = 2) === -24) * 1.0 + 2.0 * (maximum(abs, k; init = 1) === 4)), T, T),
    (:small_integers,     :(k = Int32[2147483647, 1]; (sum(k; init = Int32(1)) === 2147483649) * 1.0 +
                            2.0 * (prod(i for i in k; init = Int32(2)) === 4294967294) + 4.0 * (maximum(k; init = Int32(0)) === Int32(2147483647))), T, T),
    (:single_entries,     :(s = Float32[0.1, 0.2]; (maximum(s; init = 0.05) === Float64(0.2f0)) * 1.0 +
                            2.0 * (sum(s; init = 0.1) === 0.1 + 0.1f0 + 0.2f0) + 4.0 * (prod(v for v in s; init = 1.0f0) === 0.1f0 * 0.2f0)), T, T),
    (:counted,            :(1.0 * sum(v > 1.0 for v in x; init = 0) + 10.0 * sum(>(1.0), x; init = 0)), T, T),
    # `false * Inf` is zero, `0.0 * Inf` is not.
    (:bool_zero,          :(w = [Inf, 2.0]; prod(w; init = false) + prod(v for v in w; init = false)), T, T),
    (:bool_one,           :(prod(x; init = true) + prod(v for v in x; init = true)),        T, T),
    (:bool_empty,         :(e = x[1:0]; (prod(e; init = false) + 1.0) + prod(v for v in e; init = true)), T, T),
    # Tuples and numbers.
    (:tuple_extrema,      :(t = (x[1], b[2], 2.0); maximum(t; init = 0.5) + 10 * minimum(abs, t; init = 0.1)), T, T),
    (:tuple_mixed,        :(maximum((1, 2); init = 1.5) + minimum((x[1], 3); init = 4)),    T, T),
    (:number,             :(maximum(x[1]; init = 2.5) + minimum(abs, x[1]; init = 0.1) + sum(x[1]; init = 2.0)), T, T),
    # Other arrays: a view, a matrix, a transposed one, a row and text.
    (:matrix,             :(m = hcat(x[1:2], b[1:2]); sum(m; init = 0.5) + prod(abs, m; init = 2.0) + maximum(m'; init = 1.0) + sum(m'; init = 1e16)), T, T),
    (:part,               :(w = view(x, 1:2); prod(w; init = 2.0) + maximum(abs, w; init = 0.0)), T, T),
    (:broadcast,          :(prod(x .+ b; init = 2.0) + maximum(x .* b; init = 0.0)),        T, T),
    (:text,               :(names = ["a", "", "bcd"]; 1.0 * sum(isempty, names; init = 1) + 10.0 * maximum(s == "bcd" ? 3 : 1 for s in names; init = 0)), T, T),
]
define_cases(CASES)
check_cases(CASES)

# The functions of the snag, and the ones that have no value without entries.
const FORMS = [
    :(sum(abs, v; init = start)), :(sum(v; init = start)), :(prod(abs, v; init = start)), :(prod(v; init = start)),
    :(maximum(abs, v; init = start)), :(maximum(v; init = start)), :(minimum(abs, v; init = start)), :(minimum(v; init = start)),
    :(sum(abs(x) for x in v; init = start)), :(prod(abs(x) for x in v; init = start)),
    :(maximum(abs(x) for x in v; init = start)), :(minimum(abs(x) for x in v; init = start)),
    :(start + maximum(x for x in v)), :(start + minimum(abs(x) for x in v)), :(start * prod(abs(x) for x in v)),
    :(start + maximum(abs, (x for x in v))), :(start + sum(x for x in v)), :(start + prod(x for x in v)),
]
for (k, form) in enumerate(FORMS)
    @eval @kernel $(Symbol(:form_, k))(v::Vector{Float64}, start::Float64) = begin
        total = $form
    end
end
# The loops of the runtime, which every source brings along.
@kernel no_reduction(v::Vector{Float64}, start::Float64) = begin
    total = start + v[1]
end
const RUNTIME_LOOPS = count("for (", string(cpp_source(no_reduction; want = :total, runtime = :portable)))
@testset "$(FORMS[k])" for k in eachindex(FORMS)
    spec = getglobal(@__MODULE__, Symbol(:form_, k))
    reference = prepare(spec; want = :total)
    source = cpp_source(spec; want = :total, runtime = :portable)
    @test count("for (", string(source)) == RUNTIME_LOOPS + 1
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed to run the emitted function"
        continue
    end
    entry = Libdl.dlsym(Libdl.dlopen(cpp_library(source)), :kernel)
    # The same function at every length, no entries included.
    for v in (Float64[], [-1.25], [0.3, -2.0, 1.1], collect(range(-1.5, 1.4; length = 40))), start in (0.7, -3.0, Inf)
        out = Ref(NaN)
        status = ccall(entry, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}), v, length(v), start, out)
        expected = try
            reference(v, start)
        catch e
            e isa Union{MethodError,ArgumentError} || rethrow()
            nothing
        end
        @test expected === nothing ? status == 10 : status == 0 && isequal(out[], expected)
    end
end

# The slope of each entry, by static Enzyme and by differences of the native kernel. No two
# candidates of an extremum are equal here.
@testset "slopes" begin
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    @testset "$(FORMS[k])" for k in eachindex(FORMS)
        spec = getglobal(@__MODULE__, Symbol(:form_, k))
        reference = prepare(spec; want = :total)
        source = cpp_source(spec; want = :total, name = :total, runtime = :portable, gradient = :v)
        entry = Libdl.dlsym(Libdl.dlopen(cpp_library(source)), :total_gradient)
        for v in (Float64[], [-1.25], [0.3, -2.0, 1.1]), start in (0.7, -3.0)
            isempty(v) && !occursin("init", string(FORMS[k])) && continue
            value, slopes = Ref(NaN), fill(NaN, length(v))
            @test ccall(entry, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}, Ptr{Float64}),
                        v, length(v), start, value, slopes) == 0
            @test value[] ≈ reference(v, start)
            at(i, h) = reference([j == i ? v[j] + h : v[j] for j in eachindex(v)], start)
            @test slopes ≈ [(at(i, 1e-6) - at(i, -1e-6)) / 2e-6 for i in eachindex(v)] atol = 1e-7
        end
    end
end

end
