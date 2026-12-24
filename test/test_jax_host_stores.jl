module JAXHostStoreTests
# `A .= x`, `A[:, j] .= x` and stores through a view in `prepare_data`. They had no
# translation there, so a design matrix filled this way was computed on the device,
# at every call. `prepare_data` also cut off what an integer type does not hold,
# where Julia throws: `Int(0.5)` was 0.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
const CASES = NamedTuple[]
# `q`, computed from data alone, and a value and a gradient that read it.
function on_the_host(f, args::Tuple = (X,))
    names = (:x, :n)[1:length(args)]
    params = (:(x::V), :(n::Int))[1:length(args)]
    k = @eval @kernel $(Symbol(:kernel_of_, f))(s::Float64, $(params...)) = begin
        q = $f($(names...))
        total = s * q
        return total
    end
    push!(CASES, (; name = string(f), kernel = k, args = (2.0, args...), have = (:s, names...),
                  data = names, want = :total, grad = true))
end

# Whole arrays.
@traceable whole(x) = begin a = zeros(length(x)); a .= 2 .* x; sum(a) + a[1] end
@traceable one_number(x) = begin a = zeros(3); a .= x[1]; a[2:3] .= 4; sum(a) end
@traceable one_entry_spread(x) = begin a = zeros(3); a .= x[1:1]; sum(a) end
@traceable vector_over_columns(x) = begin A = zeros(4, 3); A .= x; A[2, 3] + sum(A[1, :]) end
@traceable updated(x) = begin a = ones(4, 2); a .+= x; a[:, 2] .*= x; a[1, :] .-= 3; sum(a .* [1.0 2.0]) end
@traceable from_itself(x) = begin a = x .* 1; a .= a[end:-1:1] .+ a; a[2:4] .= a[1:3]; a[1] + 10a[2] + 100a[4] end
@traceable of_no_entries(x) = begin a = zeros(0); a .= x[1]; sum(a) + length(a) end
@traceable its_value(x) = begin a = zeros(4); b = (a .= x); b[1] = 9.0; sum(a) end
@traceable grown_vector(x) = begin a = Float64[]; for v in x; push!(a, v); end; a .= 2 .* a; push!(a, 1.0); sum(a) + a[1] end
foreach(on_the_host, (whole, one_number, one_entry_spread, vector_over_columns, updated, from_itself,
                      of_no_entries, its_value, grown_vector))

# Entries of an array.
@traceable powers(x, n) = begin A = zeros(length(x), n); for k in 1:n; A[:, k] .= x .^ k; end; sum(abs2, A) + A[2, n] end
@traceable rows(x, n) = begin A = zeros(n, length(x)); for k in 1:n; A[k, :] .+= k .* x; end; A[n, 1] - 2A[1, 2] end
@traceable a_block(x) = begin A = zeros(3, 3); A[1:2, 2:3] .= x[1:2]; A[1, 2] + 2A[1, 3] + 3A[2, 2] end
@traceable at_positions(x) = begin a = zeros(4); a[[3, 1]] .= x[1:2]; a[x .> 1] .+= 5; a[1] + 10a[2] + 100a[3] + 1000a[4] end
@traceable in_a_branch(x) = begin a = zeros(4); for i in 1:3; if x[i] > 0; a .+= x; end; end; sum(a) end
on_the_host(powers, (X, 5)); on_the_host(rows, (X, 3))
foreach(on_the_host, (a_block, at_positions, in_a_branch))

# Who else sees the store.
@traceable second_name(x) = begin a = zeros(4); b = a; b .= x; a[1] += 1; sum(a) + sum(b) end
@traceable copy_kept(x) = begin a = copy(x); b = copy(a); b .= 0.0; sum(a) + sum(b) + sum(x) end
@traceable through_a_view(x) = begin A = zeros(4, 2); v = view(A, :, 2); v .= x; v .+= 1; sum(A[:, 2]) + A[1, 1] end
@traceable entries_through_a_view(x) = begin
    A = zeros(4, 3)
    for j in 1:3
        v = view(A, :, j)
        for i in eachindex(v); v[i] = x[i] * j; end
    end
    sum(abs2, A) + A[2, 3]
end
@traceable view_sees_the_store(x) = begin A = ones(4, 2); v = view(A, 2:3, 1); A[2, 1] = 7.0; s = v[1]; v[2] = 9.0; s + 10A[3, 1] end
@traceable set_to!(a, v) = begin a .= v; nothing end
@traceable by_a_helper(x) = begin a = x .* 1; set_to!(a, 3.0); sum(a) + x[1] end
foreach(on_the_host, (second_name, copy_kept, through_a_view, entries_through_a_view, view_sees_the_store, by_a_helper))

# Integers, and what the type does not hold.
@traceable whole_numbers(x) = begin n = zeros(Int, 4); n .= 2 .* round.(x); n[1] = 2x[1]; n[2] += 3; sum(n) / 4 end
@traceable converted(x) = begin k = Int(x[4]); j = Int32(x[4]); b = Bool(x[4] - 1); k + j + b + 0.5 end
@traceable fraction_in_a_store(x) = begin n = zeros(Int, 4); n .= x; sum(n) / 4 end
@traceable fraction_in_an_entry(x) = begin n = zeros(Int, 4); n[1] = x[1]; sum(n) / 4 end
@traceable fraction_added(x) = begin n = zeros(Int, 4); for i in 1:4; n[i] += x[i]; end; sum(n) / 4 end
@traceable fraction_in_a_row(x) = begin r = [zeros(Int, 2) for i in 1:2]; r[1][2] = x[1]; sum(r[1]) + 0.5 end
@traceable fraction_converted(x) = begin k = Int(x[1]); k + 0.5 end
@traceable too_large(x) = begin k = Int32(x[4] * 1e10); k + 0.5 end
@traceable past_int64(x) = begin k = Int(x[4] * 2.0^62); k / 2.0^62 end
@traceable not_a_number(x) = begin k = Int(x[1] / 0 - x[1] / 0); k + 0.5 end
@traceable two_as_bool(x) = begin b = Bool(x[4]); b ? 1.0 : 0.0 end
@traceable too_long(x) = begin a = zeros(3); a .= x; sum(a) end
foreach(on_the_host, (whole_numbers, converted, fraction_in_a_store, fraction_in_an_entry, fraction_added,
                      fraction_in_a_row, fraction_converted, too_large, past_int64, not_a_number, two_as_bool, too_long))

@testset "stores in prepare_data give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "$(c.name) is computed by prepare_data" for c in CASES
    text = jax_source(c.kernel; c.have, c.want, c.data).text
    @test !occursin("no host translation", text)
end

# `a[2]` is a number, which Julia cannot write into.
@traceable into_a_number(x) = begin a = zeros(3); a[2] .= x[1]; sum(a) end
@kernel kernel_of_a_number(s::Float64, x::V) = begin
    total = s * into_a_number(x)
    return total
end
@testset "a dotted store into one number is refused" begin
    @test_throws MethodError into_a_number(X)
    @test_throws JAXEmissionError jax_source(kernel_of_a_number; have = (:s, :x), want = :total)
    @test_throws JAXEmissionError jax_source(kernel_of_a_number; have = (:s, :x), want = :total, data = (:x,))
end

end
