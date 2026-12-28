# What a loop runs over, and what its variables and carried values are from pass to pass:
# each loop as a kernel and, from the same expression, as a plain Julia function. The gradient
# kernel gives the value of that function and its slope, or refuses the loop with the message
# that stands beside it. A wrong value without an error is what this file is for.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test

module LoopHeads
using ReactiveKernels
using LinearAlgebra: Diagonal, LowerTriangular, Tridiagonal
const V = Vector{Float64}
const ROWS = NamedTuple[]
# Functions that go by the type of a number, and one that does not.
half(c::Int) = c ÷ 2
half(c::Float64) = c / 2
bend(v, c::Int) = v^2 + c
bend(v, c::Float64) = v^2 - c
add(a, b) = a + b
first_of((c, v)::Tuple{Int,Float64}) = v^2 + c
first_of((c, v)::Tuple{Float64,Float64}) = v^2 - c
earlier_entry(z, t) = z[t]
"A row of the table: the statement `source` over `q`, `y` and `n = length(y)`, and what a refusal of it says."
function row!(name, source, refusal = nothing)
    kernel, plain = Symbol(name, :_kernel), Symbol(name, :_plain)
    @eval @kernel $kernel(q::V, y::V, n::Int) = begin
        lp::Float64 = $source
    end
    @eval $plain(q, y, n) = $source
    # From Julia 1.12 on a function does not see a name that it has just defined.
    of_now(name) = Base.invokelatest(getfield, @__MODULE__, name)
    push!(ROWS, (; name, kernel = of_now(kernel), plain = of_now(plain), refusal))
end
"A sum over the passes of `head`."
over(head, term) = :(begin s = 0.0; $(Expr(:for, head, :(s += $term))); s end)
passes(before, head, body) = :(begin s = 0.0; $before; $(Expr(:for, head, body)); s end)
heads(hs...) = Expr(:block, hs...)
nothing_before = nothing

# --- one variable ---------------------------------------------------------------------------
row!(:from_one, over(:(i = 1:n), :(q[1] * i^2)))
row!(:from_two, over(:(i = 2:n), :(q[1] * i^2)))
row!(:backwards, over(:(i = n:-1:1), :(q[1] * i^2 + s / 2)))
row!(:by_steps, over(:(i = 1:2:n), :(q[1] * i^2 + s / 2)))
row!(:in_between, over(:(v = 0.5:0.5:n), :(q[1] * v^2 + s / 2)))
row!(:one_to, over(:(i = Base.OneTo(n)), :(q[1] * i^2)))
row!(:one_to_32, over(:(i = Base.OneTo(Int32(n))), :(q[1] * (i * Int32(1_000_000_000)))))
row!(:range_32, over(:(i = Int32(1):Int32(n)), :(q[1] * (i * Int32(1_000_000_000)))))
row!(:range_of_bytes, over(:(i = 0x01:UInt8(n)), :(q[1] * (i * 0x64))))
row!(:positions, over(:(i = eachindex(q)), :(q[i] * i)))
row!(:entries, over(:(v = q), :(v^2 + s / 2)))
row!(:entries_of_data, over(:(v = y), :(v * q[1] + s / 2)))
row!(:entries_of_a_part, over(:(v = view(q, 2:length(q))), :(v^2 + s / 2)))
row!(:entries_of_a_copied_part, over(:(v = q[1:length(q)-1]), :(v^2 + s / 2)))
row!(:entries_of_a_product, over(:(v = q .* q[1]), :(v^2 + s / 2)))
row!(:one_entry, over(:(v = [q[1]]), :(v^2)))
row!(:no_entry, over(:(v = zeros(0)), :(v * q[1])))
row!(:whole_numbers, over(:(k = [3, 1, 3]), :(q[1] * k)))
row!(:columns, over(:(c = eachcol(y .* q')), :(sum(c)^2 + s / 2)))
row!(:rows, over(:(r = eachrow(y .* q')), :(sum(r)^2 + s / 2)))
# The variable is new in each pass, and it is not the `i` of before the loop.
row!(:set_in_the_body, passes(:(i = 7), :(i = 1:n), :(i = i + 1; s += q[1] * i)))
row!(:not_the_outer_one, :(begin s = 0.0; i = 7; for i in 1:n; s += q[1] * i; end; s + i * q[1] end))

# --- `enumerate` and `zip` ------------------------------------------------------------------
row!(:numbered, over(:((i, v) = enumerate(q)), :(v^i + s / 2)))
row!(:numbered_data, over(:((i, v) = enumerate(y)), :(q[1] * v * i + s / 2)))
row!(:numbered_range, over(:((i, k) = enumerate(2:n)), :(q[1] * k * i^2)))
row!(:numbered_and_set, passes(nothing_before, :((i, v) = enumerate(q)), :(i = 2i; v = v * i; s += v * i)))
row!(:side_by_side, over(:((v, w) = zip(q, y)), :(v^2 * w + s / 2)))
row!(:side_by_side_with_a_range, over(:((i, v) = zip(2:n+3, q)), :(v^2 * i + s / 2)))
row!(:three_side_by_side, over(:((v, w, i) = zip(q, y, n:-1:1)), :(v^2 * w * i)))
row!(:numbered_pairs, over(:((i, (v, w)) = enumerate(zip(q, y))), :(v^2 * w * i)))

# --- several heads in one `for` -------------------------------------------------------------
row!(:two, over(heads(:(i = eachindex(q)), :(j = eachindex(y))), :(q[i]^2 * y[j] + s / 2)))
row!(:second_from_first, over(heads(:(i = 1:n), :(j = i:n)), :(q[1] * i * j + s / 2)))
row!(:three, over(heads(:(i = 1:2), :(v = q), :(j = 1:n)), :(v^2 * i * j)))
row!(:first_is_set, passes(nothing_before, heads(:(i = eachindex(q)), :(j = eachindex(y))),
    :(i = min(i, j); s += q[i] * y[j])))
row!(:first_adds_up, passes(nothing_before, heads(:(i = 1:n), :(j = 1:3)), :(i += j; s += q[1] * i)))
row!(:first_entry_is_set, passes(nothing_before, heads(:(v = q), :(w = y)), :(v = v * w; s += v + s / 2)))
row!(:second_is_set, passes(nothing_before, heads(:(i = eachindex(q)), :(j = eachindex(y))),
    :(j = min(i, j); s += q[i] * y[j])))
row!(:both_of_three_are_set, passes(nothing_before, heads(:(i = 1:2), :(k = 1:3), :(j = i:n)),
    :(i = i + k; k = i * j; s += q[1] * i * k)))
row!(:set_beside_an_outer_one, :(begin s = 0.0; i = 7; for i in 1:n, j in 1:2; i = i + j; s += q[1] * i; end; s + i * q[1] end))
# What an inner loop or a `let` declares `local` is not the variable of that name around it.
row!(:local_in_an_inner_loop, :(begin t, s = 0.0, 0.0; for i in eachindex(q); for j in 1:2; local t = q[i] * j; s += t; end; t = q[i]; end; s + t end))
row!(:local_in_a_loop_in_a_let, :(begin t, s = 0.0, 0.0; let; for i in eachindex(q); local t = q[i]^2; s += t; end; t = s / 2; end; s + 3t end))
row!(:typed_local_in_an_inner_loop, :(begin t, s = 0.0, 0.0; for i in eachindex(q); for j in 1:2; local t::Float32 = j / 3; s += t * q[i]; end; t = q[i]; end; s + t end))
row!(:typed_position, passes(nothing_before, heads(:(i = 1:3), :(j = 1:2)), :(i::Float32 = (i + j) / 3; s += i * q[1])))
row!(:local_in_the_loop, :(begin t, s = 0.0, 0.0; for i in eachindex(q); local t; t = q[i]; s += t^2; end; s + t end))
# In a loop in a loop, the inner one does carry `i` on.
row!(:in_a_loop, :(begin s = 0.0; for i in eachindex(q); for j in eachindex(y); i = min(i, j); s += q[i] * y[j]; end; end; s end))

# --- a vector that the body gives new entries -----------------------------------------------
const INTO_ALL = "over the entries of `x` that writes into all of `x`"
filled(head, body) = passes(:(x = copy(q)), head, body)
row!(:fills_what_it_reads, filled(:(v = x), :(s += v; x .= x .* 2.0)), INTO_ALL)
row!(:doubles_what_it_reads, filled(:(v = x), :(s += v; x .*= 2.0)), INTO_ALL)
row!(:fills_with_a_macro, filled(:(v = x), :(s += v; @. x = 2.0x)), INTO_ALL)
row!(:doubles_with_a_macro, filled(:(v = x), :(s += v; @. x *= 2.0)), INTO_ALL)
row!(:fills_what_it_numbers, filled(:((i, v) = enumerate(x)), :(s += v * i; x .= x .+ v)), INTO_ALL)
row!(:fills_what_it_zips, filled(:((v, w) = zip(x, y)), :(s += v * w; x .= x .* 2.0)), INTO_ALL)
row!(:fills_the_second_it_zips, filled(:((w, v) = zip(y, x)), :(s += v * w; x .= x .* 2.0)), INTO_ALL)
row!(:fills_what_it_views, filled(:(v = view(x, 1:length(x))), :(s += v; x .= x .* 2.0)), INTO_ALL)
row!(:fills_by_position, filled(:(i = eachindex(x)), :(s += x[i]; x .= x .* 2.0)))
row!(:fills_by_position_with_a_macro, filled(:(i = eachindex(x)), :(s += x[i]; @. x = 2.0x)))
row!(:fills_and_reads_a_copy, filled(:(v = copy(x)), :(s += v * x[end]; x .= x .* 2.0)))
row!(:a_new_vector, filled(:(v = x), :(s += v * x[1]; x = x .* 2.0)))
row!(:one_entry_ahead, filled(:(i = 2:length(x)), :(s += x[i] * i; x[i] = x[i-1] * x[i])))
row!(:one_entry_of_what_it_reads, filled(:(v = x), :(s += v; x[end] = s)))

# --- a carried value of another type --------------------------------------------------------
const ANOTHER_TYPE(a, b) = "`c` is a $a and then a $b"
row!(:from_a_whole_zero, passes(:(c = 0), :(v = q), :(c += v; s += c^2)))
row!(:from_a_whole_one, passes(:(c = 1), :(v = q), :(c = c * v; s += c)))
row!(:back_to_whole_numbers, passes(:(c = 1.5), :(i = eachindex(q)), :(s += c * q[i]; c = i)))
row!(:doubled_from_a_whole_zero, passes(:(c = 0), :(v = q), :(c = 2c + v; s += c^2)))
row!(:from_a_whole_one_to_32_bits, passes(:(c = 1), :(v = q), :(s += c * v; c = c * 2.0f0)))
row!(:divided_as_64_bits, passes(:(c = 1), :(v = q), :(s += c / 3 * 1.0f30 * 1.0f30 / 1.0e60 * v; c = 1.0f0)), ANOTHER_TYPE(Int, Float32))
row!(:doubled_and_scaled, passes(:(c = 1), :(v = q), :(s += 2c * 1.0f30 * 1.0f30 / 1.0e60 * v; c = 1.0)), ANOTHER_TYPE(Int, Float64))
row!(:doubled_and_divided, passes(:(c = 1), :(v = q), :(s += 2c / 3 * v; c = 1.0f0)), ANOTHER_TYPE(Int, Float32))
row!(:three_factors, passes(:(c = 1), :(v = q), :(s += c * 1.0f30 * 1.0f30 * 1.0e-60 * v; c = 1.0)), ANOTHER_TYPE(Int, Float64))
row!(:three_factors_of_64_bits, passes(:(c = 1), :(v = q), :(s += 2 * c * v; c = v + c + 1)))
row!(:without_a_sign, passes(:(c = 1), :(v = q), :(s += (c - 2) * v; c = 0x0000000000000001)), ANOTHER_TYPE(Int, UInt64))
row!(:another_method, passes(:(c = 3), :(v = q), :(s += half(c) * v; c = 3.0)), ANOTHER_TYPE(Int, Float64))
row!(:another_method_for_what_moves, passes(:(c = 3), :(v = q), :(s += bend(v, c); c = 3.0)), ANOTHER_TYPE(Int, Float64))
row!(:another_method_for_a_tuple, passes(:(c = 3), :(v = q), :(s += first_of((c, v)); c = 3.0)), ANOTHER_TYPE(Int, Float64))
row!(:from_a_byte_without_a_pass, passes(:(c = 0x00), :(v = q[1:0]), :(c += v; s += c)), ANOTHER_TYPE(UInt8, Float64))
row!(:the_same_method, passes(:(c = 0), :(v = q), :(c = add(c, v); s += add(v, c)^2)))
row!(:the_same_number, passes(:(c = 3), :(v = q), :(s += ifelse(c === 3, v, 2v); c = 3.0)), ANOTHER_TYPE(Int, Float64))
row!(:the_type_itself, passes(:(c = 3), :(v = q), :(s += (typeof(c) === Int ? 1.0 : 2.0) * v; c = 3.0)), ANOTHER_TYPE(Int, Float64))
row!(:compared, passes(:(c = 0), :(v = q), :(s += c == 0 ? v : max(c, 2v)^2; c = c + v)))
row!(:two_whole_numbers, passes(:(c = 1; d = 2), :(v = q), :(s += c / d * v; c = 1.0f0; d = 2.0f0)), ANOTHER_TYPE(Int, Float32))
row!(:whole_in_both_arms, passes(:(c = 0), :(v = q), :(if v > 0.5; c += v; else; c -= 2v; end; s += c^2)))
row!(:whole_in_an_inner_loop, passes(:(c = 0), :(v = q), :(for w in y; c += v * w; end; s += c)))
row!(:divided_in_an_inner_loop, passes(:(c = 1), :(v = q), :(for j in 1:2; s += c / 3 * v; end; c = 1.0f0)), ANOTHER_TYPE(Int, Float32))
row!(:divided_in_an_arm, passes(:(c = 1), :(v = q), :(s += v > 0 ? c / 3 * v : v; c = 1.0f0)), ANOTHER_TYPE(Int, Float32))
row!(:from_a_zero_of_32_bits, passes(:(c = 0.0f0), :(v = q), :(c += v; s += c * v)))
row!(:from_a_zero_that_is_scaled, passes(:(c = 0.0f0), :(v = q), :(c = (c + 1.0f30) * 1.0f30 * 1.0; s += v / c)), ANOTHER_TYPE(Float32, Float64))
row!(:from_a_large_one, passes(:(c = 1.0f30), :(v = q), :(c = c * 1.0f30 * 1.0; s += v / c)), ANOTHER_TYPE(Float32, Float64))
row!(:from_a_byte, passes(:(c = 0xff), :(v = q), :(c = (c + 0x01) * 1.0; s += c * v)), ANOTHER_TYPE(UInt8, Float64))
row!(:from_false, passes(:(c = false), :(v = q), :(s += v + c * Inf; c = c * 1)), ANOTHER_TYPE(Bool, Int))
row!(:to_a_byte, passes(:(c = 1.0), :(v = q), :(s += (c + 0xff) * v; c = 0x01)), ANOTHER_TYPE(Float64, UInt8))
row!(:to_32_bits, passes(:(c = 1.0), :(v = q), :(s += c * 1.0f30 * 1.0f30 / 1.0e60 * v; c = 1.0f0)), ANOTHER_TYPE(Float64, Float32))

# A function that is given an array does not hold it afterwards.
row!(:written_after_a_call, :(begin z = zeros(n + 1); z[1] = q[1]; for t in 1:n; z[t+1] = earlier_entry(z, t) * y[t]; z[t+1] += q[1]; end; sum(z) end))
row!(:written_after_a_type, :(begin z = zeros(n + 1); for t in 1:n; z[t] = q[1] * one(eltype(z)); z[t] += y[t]^2; end; sum(z) end))

# --- ranges ---------------------------------------------------------------------------------
# With a range `r`, `r ./ 0.0` is `NaN` throughout, and `Inf` for a vector of the same entries.
row!(:filled_by_a_range, :(begin x = zeros(n); x .= (1.0:n) ./ 2.0; sum(exp.(-(x ./ 0.0))) + sum(q) end))
row!(:filled_by_a_named_range, :(begin r = 1.0:n; x = zeros(n); x .= r; sum(exp.(-(x ./ 0.0))) + sum(q) end))
row!(:filled_by_a_range_that_moves, :(begin x = zeros(n); x .= (1.0:n) .* q[1]; sum(abs2, x) end))
row!(:filled_by_a_range_in_a_loop, passes(:(x = zeros(n)), :(i = 1:2), :(x .= (1.0:n) .* i; s += sum(exp.(-(x ./ 0.0))) + sum(x) * sum(q))))
row!(:a_range_is_added, :(begin x = zeros(n); x .+= 1.0:n; sum(exp.(-(x ./ 0.0))) + sum(q) end))
# --- matrices with zeros that are not stored, and rows ----------------------------------------
row!(:filled_by_a_diagonal, :(begin x = zeros(n, n); x .= Diagonal(y); (isnan(sum(x * Inf)) ? 1.0 : 2.0) * sum(q) end))
row!(:filled_by_a_diagonal_that_moves, :(begin x = zeros(length(q), length(q)); x .= Diagonal(q); sum(exp.(x)) end))
row!(:filled_by_a_triangle, :(begin x = zeros(n, n); x .= LowerTriangular(y .* y'); (isnan(sum(exp.(-(x / 0.0)))) ? 1.0 : 2.0) * sum(x) * sum(q) end))
row!(:filled_by_three_diagonals, :(begin x = zeros(n, n); x .= Tridiagonal(y[2:n], y, y[2:n]); (isnan(sum(x * Inf)) ? 1.0 : 2.0) * sum(x) * sum(q) end))
row!(:filled_by_three_that_move, :(begin x = zeros(n, n); x .= Tridiagonal(q[2:n], q, q[2:n]); sum(exp.(x)) end), "into all of `x`")
row!(:filled_by_a_collected_one, :(begin r = collect(1.0:n); x = zeros(n); x .= r; z = zeros(n); z .= r; x .= x .+ y; (sum(x) + 2sum(r) + 3sum(z)) * sum(q) end))
row!(:times_a_diagonal, :(begin x = ones(length(q), length(q)); x .*= Diagonal(q); sum(exp.(x)) end))
row!(:filled_by_a_row, :(begin x = zeros(1, n); x .= y'; sum(x * x') * sum(q) end))
row!(:filled_by_a_row_that_moves, :(begin x = zeros(1, length(q)); x .= q'; sum(abs2, x) + sum(exp.(x)) end))
const CARRIES_A_RANGE = "carries the range `x` from pass to pass"
row!(:carried_range, passes(:(x = (1.0:n) ./ 2.0), :(i = 1:2), :(s += sum(exp.(-(x ./ 0.0))) + sum(q); x = x .* 2.0)), CARRIES_A_RANGE)
row!(:becomes_a_range, passes(:(x = zeros(n)), :(i = 1:2), :(s += sum(x) * sum(q); x = (1.0:n) .* i)), CARRIES_A_RANGE)
row!(:carried_vector_of_a_range, passes(:(x = collect((1.0:n) ./ 2.0)), :(i = 1:2), :(s += sum(exp.(-(x ./ 0.0))) + sum(x) * sum(q); x = x .* 2.0)))

# --- `sum` with `init`, which Julia adds up from the first entry to the last -----------------
row!(:sum_from_a_number, :(sum(y; init = 0.1) * sum(q)))
row!(:sum_in_its_order, :(sum([1.0e16; y; -1.0e16]; init = 1.0) * sum(q)))
row!(:sum_by_a_size, :(begin z = q .* 2.0; sum(z) - sum(sqrt.(0.5 .+ collect(0:(length(z) - 2))); init = 0.0) end))
row!(:sum_from_a_slope, :(sum(q .* 2.0; init = q[1]^2)))
row!(:sum_of_a_function, :(sum(abs2, q; init = 1) * 2.0))
row!(:sum_in_a_loop, passes(:(x = 0.0), :(v = y), :(s += sum(q .* v; init = 0.5)^2)))
row!(:sum_from_few_bits, :(sum(y; init = 0x01) * sum(q)), "an `init` that is a UInt8")
row!(:sum_of_bits, :(sum(y .> 0; init = 0) * sum(q)), "`sum` with `init` of a BitVector")
row!(:sum_of_a_matrix, :(sum(q * q'; init = 0.0)), "`sum` with `init` of a Matrix")

# --- assignments inside of others -----------------------------------------------------------
row!(:value_before_its_type, :(begin a = (b::Float32 = q[1] / 3); s = 0.0; for i in 1:n; s += a * i; end; s + b * 0 end))
row!(:index_set_on_the_right, :(begin z = zeros(3); i = 1; z[i] = (i = 2; q[1]); z[1] * 5 + z[2] * 7 end), "whose right side sets `i`")
row!(:index_that_counts, :(begin z = zeros(3); k = 0; for v in q[1:min(end, 3)]; z[k += 1] = k + v; end; z[1] * 5 + z[2] * 7 + z[3] end), "whose left side sets `k`")
row!(:another_name_set_on_the_right, :(begin z = zeros(3); i = 1; z[i] = (k = q[1]; k^2); z[1] * 5 + z[2] * 7 + k end))
end

# The outputs of a scan stand in an array of the type of the first one.
module ScanTypes
using ReactiveKernels
const V = Vector{Float64}
@kernel first_is_whole(q::V, y::V) = begin
    x = scan(y, Ref(q); init = 0) do s, yt, q
        (s + yt * q[1], s)
    end
    lp::Float64 = sum(x)
end
@kernel all_are_alike(q::V, y::V) = begin
    x = scan(y, Ref(q); init = 0) do s, yt, q
        new = s + yt * q[1]
        (new, new)
    end
    lp::Float64 = sum(x)
end
@kernel from_a_byte(q::V, y::V) = begin
    x = scan(y, Ref(q); init = 0xff) do s, yt, q
        new = (s + 0x01) * yt * q[1]
        (new, new)
    end
    lp::Float64 = sum(x)
end
end

# A `*` of the author's that goes by the type of a number, and a sum that starts as an `Int`.
module OwnMethods
using ReactiveKernels
const V = Vector{Float64}
struct Mine <: Number
    x::Float64
end
Base.:*(c::Int, m::Mine) = c * m.x
Base.:*(c::Float64, m::Mine) = -c * m.x
@kernel own_product(q::V, m::Mine) = begin
    lp::Float64 = begin
        c, s = 3, 0.0
        for v in q
            s += (c * m) * v
            c = 3.0
        end
        s
    end
end
# A vector that is something else than its entries, as a sparse one is.
struct Alike <: AbstractVector{Float64}
    entry::Float64
    n::Int
end
Base.size(x::Alike) = (x.n,)
Base.getindex(x::Alike, i::Int) = (checkbounds(x, i); x.entry)
Base.copy(x::Alike) = x
# Julia's `y .= x` reads the entries and does not call this method.
struct Collected <: AbstractVector{Float64}
    n::Int
end
Base.size(x::Collected) = (x.n,)
Base.getindex(x::Collected, i::Int) = (checkbounds(x, i); 1.5i)
Base.copy(x::Collected) = x
Base.collect(x::Collected) = zeros(x.n)
@kernel fills_from_its_own(q::V, x::Collected) = begin
    lp::Float64 = begin
        y = zeros(3)
        y .= x
        sum(y) * sum(q)
    end
end
twice(v) = 2v
Base.sum(::typeof(twice), x::V; init = 0.0) = init
@kernel sums_by_its_own(q::V) = begin
    lp::Float64 = sum(twice, q; init = 1.0)
end
thrice(v) = 3v
Base.mapreduce(::typeof(thrice), ::typeof(Base.add_sum), x::V; init = 0.0) = -1.0
@kernel reduces_by_its_own(q::V) = begin
    lp::Float64 = sum(thrice, q; init = 0.0)
end
@kernel sums_in_a_cell(q::V, y::V) = begin
    lp::Float64 = sum(plate(y) do yi; sum(q; init = yi); end)
end
@kernel sums_in_a_step(q::V, y::V) = begin
    outs = scan(y; init = 0.5) do c, yt
        (sum(q; init = c * yt), c)
    end
    lp::Float64 = sum(outs)
end
@kernel carries_its_own(q::V, x::Alike) = begin
    lp::Float64 = begin
        s = 0.0
        for v in q
            s += sum(x) * v
            x = x .* 2.0
        end
        s
    end
end
@kernel total(q::V, y::V) = begin
    lp = begin
        s = 0
        for yt in y
            s += yt * q[1]
        end
        s
    end
end
end

heads_central(f, q, rest...; h = 1e-6) = map(eachindex(q)) do i
    moved(h) = (x = copy(q); x[i] += h; f(x, rest...))
    (moved(h) - moved(-h)) / 2h
end
heads_near(a, b, tolerance) = size(a) == size(b) && all(abs.(a .- b) .<= tolerance .* (1 .+ abs.(b)))
heads_message(work) = try work(); "nothing" catch e; e isa GradientError ? sprint(showerror, e) : rethrow() end
const HEADS_INPUTS = (([1.0, 2.0, 3.0], [1.0, 10.0, 100.0]), ([0.7, -0.4], [1.5, 0.5, -2.0, 0.3]), ([0.3], [2.0]), ([0.6, 0.2], Float64[]), (Float64[], [1.5]))

@testset "loop heads: $(row.name)" for row in LoopHeads.ROWS
    if row.refusal !== nothing
        said = heads_message(() -> gradient_kernel(row.kernel; active = :q, want = :lp))
        @test said != "nothing" && occursin(row.refusal, said)
    else
        g = gradient_kernel(row.kernel; active = :q, want = :lp)
        ours, density = prepare(g), prepare(extract(row.kernel; want = :lp))
        for (q, y) in HEADS_INPUTS
            args = (q, y, length(y))
            by_hand = try row.plain(args...) catch e; e end
            if by_hand isa Exception
                @test_throws typeof(by_hand) ours(args...)
                continue
            end
            value, slope = ours(args...)
            @test heads_near(density(args...), by_hand, 1e-14)
            @test heads_near(value, by_hand, 1e-14)
            @test heads_near(slope, heads_central(row.plain, args...), 1e-6)
            reused = prepare_nonallocating(g, args...)
            again, slopes = reused(args...)
            @test heads_near(again, value, 1e-14) && heads_near(slopes, slope, 1e-13)
        end
    end
end

@testset "loop heads: the first output of a scan" begin
    of(kernel) = gradient_kernel(kernel; active = :q, want = :lp)
    @test occursin("first output is a Int64 and the next one a Float64", heads_message(() -> of(ScanTypes.first_is_whole)))
    @test_throws InexactError prepare(extract(ScanTypes.first_is_whole; want = :lp))([0.5], [1.0, 2.0])
    @test occursin("is a UInt8 and then a Float64", heads_message(() -> of(ScanTypes.from_a_byte)))
    # 0.5, then 0.5 + 1.
    @test prepare(of(ScanTypes.all_are_alike))([0.5], [1.0, 2.0]) == (2.0, [4.0])
end

@testset "loop heads: a method of the author's, and a loop without a pass" begin
    of(kernel) = gradient_kernel(kernel; active = :q, want = :lp)
    @test occursin(LoopHeads.ANOTHER_TYPE(Int, Float64), heads_message(() -> of(OwnMethods.own_product)))
    @test occursin("carries `x`, a", heads_message(() -> of(OwnMethods.carries_its_own)))
    @test prepare(extract(OwnMethods.fills_from_its_own; want = :lp))([2.0], OwnMethods.Collected(3)) == 18.0
    @test startswith(heads_message(() -> of(OwnMethods.fills_from_its_own)), "GradientError")
    @test all(k -> occursin("`sum` with `init` runs a method of yours", heads_message(() -> of(k))), (OwnMethods.sums_by_its_own, OwnMethods.reduces_by_its_own))
    @test occursin("`sum` with `init` in the cell of a plate", heads_message(() -> of(OwnMethods.sums_in_a_cell)))
    @test occursin("a scan with a loop in its step", heads_message(() -> of(OwnMethods.sums_in_a_step)))
    # The documentation names this difference: the same value, of another type.
    ours, density = prepare(of(OwnMethods.total)), prepare(extract(OwnMethods.total; want = :lp))
    @test density([2.0], Float64[]) === 0 && ours([2.0], Float64[]) == (0.0, [0.0])
    @test first(ours([2.0], Float64[])) === 0.0
    @test density([2.0], [3.0]) === first(ours([2.0], [3.0])) === 6.0
end
