module JAXRangeWidthTests
# The width of a range of indices in `jax_source`. `z[(i - 2):(i + 2)]` was read as wide
# as the whole of `z` at every `i`, and the groups `x[ptr[g]:(ptr[g + 1] - 1)]` as wide
# as all groups together, so a pass over n entries read n^2.

using ReactiveKernels, LinearAlgebra, Test
include("jax_python.jl")

const V, M, I, Rows = Vector{Float64}, Matrix{Float64}, Vector{Int}, Vector{Vector{Float64}}
const CASES = NamedTuple[]
case(name, kernel, args; have, data = (), want = :total, grad = false) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

# --- a window around an index ----------------------------------------------

@traceable function moving(z, first)
    s = 0.0
    for i in first:(length(z) - 2)
        s += sum(z[(i - 2):(i + 2)])^2
    end
    s
end
@kernel moving_sums(a::V, first::Int) = begin
    z = exp.(a)
    total = moving(z, first)
    return total
end
@traceable function named_window(z)
    s = 0.0
    for i in 3:length(z)
        lo = i - 2
        hi = lo + 1
        w = z[lo:hi]
        s += w[1] * w[2] + maximum(w) + length(w)
    end
    s
end
@kernel named_windows(a::V) = begin
    z = exp.(a)
    total = named_window(z)
    return total
end
@traceable function cut_window(z)
    n = length(z)
    s = 0.0
    for i in 1:n
        w = z[max(1, i - 1):min(n, i + 1)]
        s += sum(w)^2 / length(w)
    end
    s
end
@kernel cut_windows(a::V) = begin
    z = exp.(a)
    total = cut_window(z)
    return total
end
@traceable function no_window(z)
    s = 0.0
    for i in 1:length(z)
        s += sum(z[(i + 1):i]) + z[i]
    end
    s
end
@kernel empty_windows(a::V) = begin
    z = exp.(a)
    total = no_window(z)
    return total
end
@kernel windows_in_a_generator(a::V) = begin
    z = exp.(a)
    total = sum(dot(z[(i - 1):(i + 1)], [1.0, -2.0, 1.0])^2 for i in 2:(length(z) - 1))
    return total
end
@kernel windows_in_cells(a::V, at::I) = begin
    z = exp.(a)
    cells = plate(at, Ref(z)) do i, z
        sum(abs2, z[(i - 1):(i + 1)])
    end
    total = sum(cells)
    return total
end
@traceable function window_store(z)
    y = zeros(length(z))
    for i in 2:(length(z) - 1)
        y[(i - 1):(i + 1)] .+= z[i] .* z[(i - 1):(i + 1)]
    end
    sum(abs2, y)
end
@kernel window_stores(a::V) = begin
    z = exp.(a)
    total = window_store(z)
    return total
end
@traceable function window_loop(z)
    s = 0.0
    for i in 2:(length(z) - 1)
        p = 1.0
        for j in (i - 1):(i + 1)
            p *= z[j]
        end
        s += p
    end
    s
end
@kernel window_loops(a::V) = begin
    z = exp.(a)
    total = window_loop(z)
    return total
end
@traceable function window_of_rows(A)
    s = 0.0
    for i in 2:(size(A, 1) - 1)
        s += sum(abs2, A[(i - 1):(i + 1), 2]) * sum(A[1, 1:2])
    end
    s
end
@kernel windows_of_rows(a::V, B::M) = begin
    A = a .* B
    total = window_of_rows(A)
    return total
end
@kernel row_ends(s::Float64, rows::Rows) = begin
    cells = plate(rows, Ref(s)) do r, s
        q = s .* r
        sum(abs2, q[(end - 1):end])
    end
    total = sum(cells)
    return total
end

const A = [0.1, -0.4, 0.3, 0.8, -0.2, 0.5, 0.05]
case("a moving window", moving_sums, (A, 3); have = (:a, :first), data = (:first,), grad = true)
case("a moving window before the start", moving_sums, (A, 2); have = (:a, :first), data = (:first,))
case("a window between named ends", named_windows, (A,); have = (:a,), grad = true)
case("a window cut at the ends", cut_windows, (A,); have = (:a,), grad = true)
case("a window cut at both ends at once", cut_windows, (A[1:2],); have = (:a,), grad = true)
case("a window of no entry", empty_windows, (A,); have = (:a,), grad = true)
case("windows in a generator", windows_in_a_generator, (A,); have = (:a,), grad = true)
case("windows in cells", windows_in_cells, (A, [2, 6, 3, 3]); have = (:a, :at), data = (:at,), grad = true)
case("windows in cells past the end", windows_in_cells, (A, [2, 7]); have = (:a, :at), data = (:at,))
case("stores into a window", window_stores, (A,); have = (:a,), grad = true)
case("a loop over a window", window_loops, (A,); have = (:a,), grad = true)
case("windows of rows of a matrix", windows_of_rows, ([0.5, 1.0, -1.0, 2.0], [1.0 2 3; 4 5 6; 7 8 9; 1 0 1]);
     have = (:a, :B), data = (:B,), grad = true)
case("the last two of each row", row_ends, (0.5, [[1.0, 2.0, 3.0], [4.0, 5.0]]); have = (:s, :rows), data = (:rows,), grad = true)
case("the last two of a row of one", row_ends, (0.5, [[1.0, 2.0, 3.0], [4.0]]); have = (:s, :rows), data = (:rows,))

# --- groups given by one vector of offsets ---------------------------------

@kernel offset_groups(a::Float64, x::V, ptr::I) = begin
    cells = plate(1:(length(ptr) - 1), Ref(x), Ref(ptr), Ref(a)) do g, x, ptr, a
        sum(abs2, a .* x[ptr[g]:(ptr[g + 1] - 1)])
    end
    total = sum(cells)
    return total
end
@kernel offset_groups_from_zero(a::Float64, x::V, ptr::I) = begin
    cells = plate(2:length(ptr), Ref(x), Ref(ptr), Ref(a)) do g, x, ptr, a
        let s = 0.0
            for i in (ptr[g - 1] + 1):ptr[g]
                s = s * a + x[i]
            end
            s
        end
    end
    total = sum(cells .^ 2)
    return total
end
@kernel doubled_offsets(a::Float64, x::V, ptr::I) = begin
    cells = plate(1:(length(ptr) - 1), Ref(x), Ref(ptr), Ref(a)) do g, x, ptr, a
        prod(a .* x[(2 * ptr[g] - 1):(2 * ptr[g + 1] - 2)])
    end
    total = sum(cells)
    return total
end
@kernel wide_offsets(a::Float64, x::V, ptr::I) = begin
    total = sum(sum(a .* x[ptr[g]:(ptr[g + 2] - 1)])^2 for g in 1:(length(ptr) - 2))
    return total
end

const X = [0.5, 1.5, -2.0, 0.25, 3.0, -1.0, 0.75, 2.0]
for (name, ptr) in (("groups", [1, 3, 4, 9]), ("an empty group", [1, 3, 3, 3, 9]), ("one group", [1, 9]),
                    ("empty groups alone", [4, 4, 4]), ("no group", [1]), ("falling offsets", [5, 2, 4]))
    case("offsets of $name", offset_groups, (0.5, X, ptr); have = (:a, :x, :ptr), data = (:x, :ptr), grad = true)
end
case("offsets past the end", offset_groups, (0.5, X, [1, 3, 10]); have = (:a, :x, :ptr), data = (:x, :ptr))
case("offsets from zero", offset_groups_from_zero, (0.5, X, [0, 2, 2, 5, 8]); have = (:a, :x, :ptr), data = (:x, :ptr), grad = true)
case("doubled offsets", doubled_offsets, (0.5, X, [1, 2, 2, 5]); have = (:a, :x, :ptr), data = (:x, :ptr), grad = true)
case("offsets two apart", wide_offsets, (0.5, X, [1, 3, 4, 7, 9]); have = (:a, :x, :ptr), data = (:x, :ptr), grad = true)

@testset "ranges of indices give Julia's results" begin
    rk_jax_test_cases(CASES)
end

@testset "a range is as wide as its longest" begin
    text(k; have, data = ()) = (isempty(data) ? jax_source(k; have, want = :total) : jax_source(k; have, want = :total, data)).text
    @test occursin("jnp.arange(5)", text(moving_sums; have = (:a, :first), data = (:first,)))
    @test occursin("jnp.arange(2)", text(named_windows; have = (:a,)))
    @test occursin("jnp.arange(3)", text(cut_windows; have = (:a,)))
    for k in (offset_groups, offset_groups_from_zero, doubled_offsets)
        @test occursin("_rk_bound_shifted_span(_rk_prepared[\"ptr\"], _rk_prepared[\"ptr\"], 1)",
                       text(k; have = (:a, :x, :ptr), data = (:x, :ptr)))
    end
end

end
