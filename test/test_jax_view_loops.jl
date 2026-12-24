module JAXViewLoopTests
# Loops that fill an array through a view, `v = view(a, :, j); v[i] = x[i]`. The module
# gave `a` the whole column back after every entry, one step after another. It does so
# once after the loop now, where nothing in the loop can tell.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const CASES = NamedTuple[]
case(name, kernel, args; have = (:x, :n), data = (:n,), want = :total, grad = true) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

@traceable function columns(x, n)
    a = zeros(length(x), n)
    for j in 1:n
        v = view(a, :, j)
        for i in eachindex(v)
            v[i] = x[i] * j
        end
    end
    a
end
@traceable function columns_added(x, n)
    a = ones(length(x), n)
    for j in 1:n
        v = view(a, :, j)
        for i in eachindex(v)
            v[i] += x[i] * j
        end
        a[1, j] *= 2.0
    end
    a
end
@traceable function columns_running(x, n)
    a = ones(length(x), n)
    for j in 1:n
        v = view(a, :, j)
        for i in 2:length(v)
            v[i] = v[i-1] * x[i] + j
        end
    end
    a
end
@traceable function columns_from_the_last(x, n)
    a = ones(length(x), n)
    for j in 2:n
        v = view(a, :, j)
        for i in eachindex(v)
            v[i] = a[i, j-1] * x[i]
        end
    end
    a
end
@traceable function columns_read_back(x, n)
    a = ones(length(x), n)
    for j in 1:n
        v = view(a, :, j)
        for i in 1:(length(v) - 1)
            v[i] = a[i+1, j] + a[1, j] * x[i]
        end
    end
    a
end
@traceable function two_views(x, n)
    a = ones(length(x), n)
    u = view(a, :, 1)
    v = view(a, :, 1)
    for i in 1:(length(x) - 1)
        v[i] = x[i]
        u[i+1] = 2 * x[i]
    end
    a[:, n] .+= u .* v
    a
end
@traceable function view_after_a_store(x, n)
    a = zeros(length(x), n)
    v = view(a, :, 1)
    a[1, 1] = x[1] + 5
    for i in 1:(n - 2)
        v[i] = x[i] * 3
    end
    a
end
@traceable function whole_view_after_a_store(x, n)
    a = zeros(length(x), n)
    v = view(a, :, 1)
    a[1, 1] = x[1] + 5
    for i in 1:(n - 2)
        v .= x .* i
    end
    a
end
@traceable function some_entries(x, n)
    a = zeros(length(x), n)
    v = view(a, :, n)
    for i in eachindex(x)
        if x[i] > 0
            v[i] = x[i]^2
        end
    end
    a[1, 1] = v[1]
    a
end
@traceable function until_negative(x, n)
    a = zeros(length(x), n)
    v = view(a, :, n)
    for i in eachindex(x)
        x[i] < 0 && break
        v[i] = x[i]^2
    end
    a
end
@traceable function two_loops(x, n)
    a = zeros(length(x), n)
    v = view(a, :, 1)
    for i in eachindex(x)
        for k in 1:n
            v[i] += x[i] * k
        end
    end
    a
end
@traceable function other_position(x, n)
    a = zeros(length(x), n)
    k = 1
    v = view(a, :, k)
    for i in eachindex(x)
        v[i] = x[i]
        k = 2
    end
    a[1, k] = 7.0
    a
end
@traceable function reads_the_other_view(x, n)
    a = ones(length(x), n)
    u = view(a, :, 1)
    v = view(a, :, 1)
    for i in 2:length(x)
        v[i] = u[i-1] + x[i]
    end
    a
end
@traceable function reads_the_other_name(x, n)
    a = ones(length(x), n)
    b = a
    v = view(a, :, 2)
    for i in 2:length(x)
        v[i] = b[i-1, 2] * x[i]
    end
    a
end
@traceable function reads_a_view_of_the_view(x, n)
    a = ones(length(x), n)
    v = view(a, :, 1)
    w = view(v, 1:2)
    for i in 2:length(x)
        v[i] = w[1] + w[2] * x[i]
    end
    a[1, 2] = w[2]
    a
end
@traceable function read_before_its_loop(x, n)
    a = ones(length(x), n)
    v = view(a, :, 1)
    s = v[2]
    for i in eachindex(v)
        v[i] = x[i] + s
    end
    a[1, 2] = s + v[1]
    a
end
@traceable function a_block(x, n)
    a = zeros(length(x), n)
    b = view(a, 2:length(x), :)
    for j in 1:n
        for i in 1:size(b, 1)
            b[i, j] = x[i] * j
        end
    end
    a
end
@traceable function fill_first!(a, x)
    v = view(a, :, 1)
    for i in eachindex(v)
        v[i] = sin(x[i])
    end
    nothing
end
@traceable function an_argument(x, n)
    a = ones(length(x), n)
    fill_first!(a, x)
    a
end
@traceable function a_longer_view(x, n)
    a = zeros(length(x) + 1, n)
    v = view(a, :, 1)
    for i in eachindex(v)
        v[i] = x[i]
    end
    a
end
@traceable function no_such_column(x, n)
    a = zeros(length(x), n)
    v = view(a, :, n + 1)
    for i in eachindex(v)
        v[i] = x[i]
    end
    a
end

const X = [0.5, 1.5, -0.25, 2.0]
for f in (columns, columns_added, columns_running, columns_from_the_last, columns_read_back, two_views,
          view_after_a_store, whole_view_after_a_store, some_entries, until_negative,
          reads_the_other_view, reads_the_other_name, reads_a_view_of_the_view, read_before_its_loop,
          two_loops, a_block, an_argument, a_longer_view, no_such_column)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(x::V, n::Int) = begin
        a = $f(x, n)
        total = sum(a .* cos.(a)) + a[1, 1] + 2 * a[2, 1] - 3 * a[2, 2]
        return total
    end
    for n in (f in (view_after_a_store, whole_view_after_a_store) ? (2, 4) : (2,))
        case("$f, n = $n", k, (X, n))
    end
end

@testset "loops over a view give Julia's results" begin
    rk_jax_test_cases(CASES)
end

@kernel kernel_of_other_position(x::V, n::Int) = begin
    total = sum(other_position(x, n))
    return total
end
@testset "a view whose position changes is refused" begin
    @test_throws JAXEmissionError jax_source(kernel_of_other_position; have = (:x, :n), want = :total, data = (:n,))
end

@testset "a view is handed back once, after its loop" begin
    text = jax_source(kernel_of_columns; have = (:x, :n), want = :total, data = (:n,)).text
    body = match(r"(?ms)^def columns\(.*?(?=^def )", text).match
    @test count("_rk_mapped_rows(", body) == 1
    @test count(".at[", body) == 1
end

end
