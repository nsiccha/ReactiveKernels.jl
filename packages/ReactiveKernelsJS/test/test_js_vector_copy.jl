module TestJSVectorCopy

using ReactiveKernels, Enzyme, Test
import ReactiveKernelsJS

@kernel copy_float(x) = begin
    y = Vector{Float64}(x)
    return y
end
@kernel copy_int(x) = begin
    y = Vector{Int64}(x)
    return y
end
@kernel copy_bool(x) = begin
    y = Vector{Bool}(x)
    return y
end
@kernel copy_window(x, lo, hi) = begin
    y = Vector{Float64}(view(x, lo:hi))
    return y
end
@kernel copy_range(lo, hi) = begin
    y = Vector{Float64}(lo:hi)
    return y
end
@kernel copy_step(lo, stride, hi) = begin
    y = Vector{Float64}(lo:stride:hi)
    return y
end
@kernel copy_column(x, j) = begin
    y = Vector{Float64}(view(x, :, j))
    return y
end
@kernel copy_mask(x) = begin
    mask = x .> 0
    y = Vector{Float64}(mask)
    return y
end
@kernel copy_guarded(x, enabled) = begin
    y = enabled ? Vector{Int64}(x) : Int64[]
    return y
end

function independent_copies(x, left = 17.0)
    a = Vector{Float64}(x)
    b = Vector{Float64}(a)
    isempty(a) && return (a, b)
    a[1] = left
    b[end] = -23.0
    return (a, b)
end
@kernel copy_owned(x) = begin
    y = independent_copies(x)
    return y
end
@kernel copy_owned_bound(x, left) = begin
    y = independent_copies(x, left)
    return y
end
@kernel copy_rows(xs) = begin
    y = [Vector{Float64}(row) for row in xs]
    return y
end
@kernel copy_endpoints(xs) = begin
    y = (Vector{Float64}(first(xs)), Vector{Float64}(last(xs)))
    return y
end
@kernel read_endpoint(xs, at_end) = begin
    y = at_end ? last(xs) : first(xs)
    return y
end
@kernel read_record_endpoint(xs, at_end) = begin
    records = [(; row) for row in xs]
    y = (at_end ? last(records) : first(records)).row
    return y
end
# A store computes the numbers it reads before it changes an entry.
@kernel copy_normalized(x) = begin
    y = let w = Vector{Float64}(x)
        w ./= sum(w)
        w .= w .* maximum(w) .+ length(w)
        w
    end
    return y
end
function normalized_columns(x)
    w = zeros(length(x), 2)
    w[:, 1] = x
    w[:, 2] = 2 .* x
    w ./= sum(w)
    w[:, 2]
end
@kernel copy_normalized_matrix(x) = begin
    y = normalized_columns(x)
    return y
end
# A store converts each entry to the type its destination holds, and keeps the
# destination's size.
@kernel store_halves(x) = begin
    y = let b = fill(0, 3)
        b .= x ./ 2
        b
    end
    return y
end
@kernel store_in_two(x) = begin
    y = let a = zeros(2)
        a .= x .+ 1
        a
    end
    return y
end
function stored_rows(x)
    w = zeros(2, 2)
    w .= x .* [1.0 2.0; 3.0 4.0]
    w[2, :]
end
@kernel store_in_matrix(x) = begin
    y = stored_rows(x)
    return y
end
# `vec` shares the matrix's entries: each sees the other's stores.
function stored_through_vec(m)
    a = copy(m)
    v = vec(a)
    v .+= 1
    v[2] = 9.0
    a, copy(v)
end
function stored_under_vec(m)
    a = copy(m)
    v = vec(a)
    a[2, 1] = 9.0
    a[:, 1] = 2 .* a[:, 1]
    a .+= 1
    v .* 1.0, v
end
@kernel store_through_vec(m) = begin
    y = stored_through_vec(m)
    return y
end
@kernel store_under_vec(m) = begin
    y = stored_under_vec(m)
    return y
end
@kernel store_in_totals(m) = begin
    y = let v = vec(sum(m; dims = 1))
        v .+= 1
        v
    end
    return y
end
@kernel read_vec(m) = begin
    y = vec(m)
    return y
end
copy_loss_reference(x) = sum(abs2, Vector{Float64}(x))
@kernel copy_loss(x) = begin
    y = copy_loss_reference(x)
    return y
end

function check(spec, types, cases; want = :y)
    have = Tuple(keys(types))
    native = prepare(spec; have, want)
    source = ReactiveKernels.js_source(spec; have, want, types, name = :copied)
    check(native, source, cases)
    source
end
function check_value(actual, expected::Tuple)
    # Tuple-valued ports use JavaScript arrays; each numeric leaf retains its
    # declared Julia type when js_run decodes it.
    @test actual isa Vector
    @test length(actual) == length(expected)
    foreach(check_value, actual, expected)
end
# A matrix inside a tuple comes back as its rows.
check_value(actual::Vector{Any}, expected::Matrix) =
    @test actual == [expected[i, :] for i in axes(expected, 1)]
function check_value(actual, expected)
    @test typeof(actual) === typeof(expected)
    @test isequal(actual, expected)
end
function check(native, source::String, cases)
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
        return
    end
    for vectors in (:array, :float64array)
        outcomes = ReactiveKernels.js_run(source, :copied, cases; vectors)
        for (args, outcome) in zip(cases, outcomes)
            expected = try native(args...) catch e; e end
            @test !outcome.inputs_mutated
            if expected isa Exception
                @test outcome.julia_error
                @test outcome.error == string(nameof(typeof(expected)))
            else
                @test outcome.error === nothing
                outcome.error === nothing || continue
                check_value(outcome.value, expected)
            end
        end
    end
end

@testset "JavaScript vector copying and conversion" begin
    # The constructor must convert each element, including the same-type
    # case, which still allocates independent storage (Julia Array semantics).
    for spec in (copy_float, copy_int, copy_bool), S in (Float64, Int64, Bool)
        values = S === Float64 ? [Float64[], [0.0, -0.0, 1.0], [-3.0, 8.0],
                    [0.5], [NaN], [Inf], [-Inf], [2.0^53], collect(1.0:37.0)] :
                 S === Int64 ? [Int64[], [0, 1], [-3, 8], [2^53], collect(1:37)] :
                 [Bool[], [false, true], trues(37)]
        check(spec, (; x = Vector{S}), [(Vector{S}(x),) for x in values])
    end
    for spec in (copy_normalized, copy_normalized_matrix)
        check(spec, (; x = Vector{Float64}), [([1.0, 3.0],), ([2.0, 2.0, 4.0],), ([8.0],)])
    end
    check(store_halves, (; x = Vector{Float64}),
        [([2.0, 4.0, 6.0],), ([8.0],), ([1.0, 3.0, 4.0],), ([2.0, 4.0],)])
    for spec in (store_in_two, store_in_matrix)
        check(spec, (; x = Vector{Float64}), [([1.0, 3.0],), ([8.0],), ([1.0, 2.0, 3.0],), (Float64[],)])
    end
    matrices = [([1.0 3.0; 2.0 4.0; 5.0 7.0],), ([1.0 3.0; 2.0 4.0],), ([1.0; 2.0;;],)]
    for spec in (store_through_vec, store_under_vec, store_in_totals)
        @test occursin("_rk_vec_shared", check(spec, (; m = Matrix{Float64}), matrices))
    end
    # Without a store in the module a copy gives the same numbers.
    @test !occursin("_rk_vec_shared", check(read_vec, (; m = Matrix{Float64}), matrices))
    check(copy_owned, (; x = Vector{Float64}),
        [(Float64[],), ([2.0],), ([2.0, 3.0, 4.0],)])
    check(copy_guarded, (; x = Vector{Float64}, enabled = Bool),
        [([NaN, 0.5], false), ([0.5], true), (Float64[], true), ([1.0], true)])
    check(copy_rows, (; xs = Vector{Vector{Int64}}),
        [(Vector{Int64}[],), ([Int64[], [1, 2], [-3]],)])
    check(copy_endpoints, (; xs = Vector{Vector{Int64}}),
        [(Vector{Int64}[],), ([Int64[]],), ([[1, 2], [3], [-4]],)])
    endpoint_cases = [(rows, at_end) for rows in
        (Vector{Int64}[], [Int64[]], [[1, 2], [3], [-4]]) for at_end in (false, true)]
    for spec in (read_endpoint, read_record_endpoint)
        check(spec, (; xs = Vector{Vector{Int64}}, at_end = Bool), endpoint_cases)
    end
    check(copy_mask, (; x = Vector{Float64}), [(Float64[],), ([-2.0, 0.0, 3.0],)])
    check(copy_window, (; x = Vector{Int64}, lo = Int64, hi = Int64),
        [([1, 2, 3, 4], 2, 3), (Int64[], 1, 0), ([1], 0, 2)])
    check(copy_range, (; lo = Int64, hi = Int64), [(1, 0), (-3, 4), (1, 37)])
    check(copy_step, (; lo = Int64, stride = Int64, hi = Int64),
        [(1, 2, 0), (7, -2, -3), (1, 2, 37)])
    check(copy_column, (; x = Matrix{Int64}, j = Int64),
        [(zeros(Int64, 0, 3), 2), ([1 2; 3 4; 5 6], 2)])
    check(copy_loss, (; x = Vector{Float64}), [(Float64[],), ([2.0, -3.0],)])

    @testset "ordinary reverse through the copying primal" begin
        native = prepare(copy_loss; have = (:x,), want = :y)
        for n in (0, 1, 37)
            x = sin.(Float64.(1:n))
            reference_dx, native_dx = zero(x), zero(x)
            Enzyme.autodiff(Enzyme.Reverse, copy_loss_reference, Enzyme.Active,
                Enzyme.Duplicated(x, reference_dx))
            Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                Enzyme.Duplicated(x, native_dx))
            @test native(x) == copy_loss_reference(x)
            @test native_dx == reference_dx == 2 .* x
        end
    end

    @testset "bound input lengths retain a runtime copy loop" begin
        sources = String[]
        for n in (0, 1, 37)
            native = prepare(copy_owned_bound; have = (:x, :left), want = :y,
                bound = (; x = collect(1.0:n)))
            source = ReactiveKernels.js_source(native; name = :copied, types = (; left = Float64))
            push!(sources, replace(source, r"(?m)^const _rk_bound_.*\n+" => ""))
            check(native, source, [(17.0,), (21.0,)])
        end
        @test all(==(first(sources)), sources)
        @test occursin("for (", first(sources))
    end
end

end
