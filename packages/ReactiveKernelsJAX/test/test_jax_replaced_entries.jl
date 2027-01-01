# Replacing entries, rows or columns of an array through an index, `out[index[k]] = values[k]`, where
# the last of several steps for one place counts. A module has a loop for a CPU and one operation for
# other devices. Here both run on the CPU.
using ReactiveKernels, ReactiveKernelsJAX, Test
isdefined(@__MODULE__, :rk_jax_test_cases) || include("jax_python.jl")

module JAXReplacedEntries
using ReactiveKernels
@traceable function entries(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        j = i[k]
        result[j] = v[k]
    end
    result
end
@traceable function rows(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        j = i[k]
        result[j, :] = v[k, :]
    end
    result
end
@traceable function columns(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        j = i[k]
        result[:, j] = v[:, k]
    end
    result
end
@traceable function rows_of_columns(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        result[i[k], :] = v[:, k]
    end
    result
end
# Plain Julia functions, whose loops are read back from their lowered code.
function in_column!(out::AbstractMatrix, i::AbstractVector{<:Integer}, v::AbstractVector, j::Integer)
    for k in 1:length(i)
        out[i[k], j] = v[k]
    end
    out
end
function in_row!(out::AbstractMatrix, i::AbstractVector{<:Integer}, v::AbstractVector, j::Integer)
    for k in 1:length(i)
        out[j, i[k]] = 2 * v[k] - v[k] * v[k]
    end
    out
end
function same!(out::AbstractVector, i::AbstractVector{<:Integer}, v)
    for k in eachindex(i)
        out[i[k]] = v
    end
    out
end
function behind!(out::AbstractVector, before::Int, v::AbstractVector)
    for k in 1:length(v)
        out[before+k] = 3 * v[k]
    end
    out
end
# These steps read what an earlier one left, do more than store, or write no whole row: they stay loops.
function running!(out::AbstractVector, i::AbstractVector{<:Integer}, v::AbstractVector)
    for k in 1:length(i)
        out[i[k]] = out[1] + v[k]
    end
    out
end
function logs!(out::AbstractVector, i::AbstractVector{<:Integer}, v::AbstractVector)
    for k in 1:length(i)
        out[i[k]] = log(v[k])
    end
    out
end
function twice!(out::AbstractVector, i::AbstractVector{<:Integer}, v::AbstractVector)
    for k in 1:length(i)
        out[i[k]] = v[k]
        out[1] = 2 * v[k]
    end
    out
end
# So do steps that store a block, or a part of an array with three axes, and those of a narrow range,
# whose products wrap around.
function block_rows!(out::AbstractMatrix, i::AbstractVector{<:Integer}, J::AbstractVector{Int}, v::AbstractMatrix)
    for k in 1:length(i)
        out[i[k], J] = v[k, J]
    end
    out
end
function block_columns!(out::AbstractMatrix, i::AbstractVector{<:Integer}, J::AbstractVector{Int}, v::AbstractMatrix)
    for k in 1:length(i)
        out[J, i[k]] = v[J, k]
    end
    out
end
@traceable function planes(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        result[:, 2, i[k]] = v[:, k]
    end
    result
end
@traceable function rows_of_a_plane(x, i, v)
    result = copy(x)
    for k in eachindex(i)
        result[2, i[k], :] = v[k, :]
    end
    result
end
@traceable function powers(x, i)
    result = copy(x)
    for k in 0x01:0x03
        result[i[k]] = k * k * k * k * k * k
    end
    result
end
@traceable function all_values(x, i, v)
    result = copy(x)
    for k in 1:length(v)
        result[i[k]] = v[k]
    end
    result
end
@traceable function times(x, i, v, w)
    result = copy(x)
    for k in eachindex(i)
        result[i[k]] = v[k] * w
    end
    result
end

weigh(x::AbstractVector) = sum(sin.(x) .* [1.0, 10.0, 100.0])
weigh(x::AbstractMatrix) = sum((sin.(x) .* [1.0, 10.0, 100.0]) * [1.0, 3.0])
# `u` has the entries to start from, then the values to store.
@kernel whole(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(entries(u[1:3], i, u[4:3+length(i)] .^ 2)) end
@kernel row_by_row(u::Vector{Float64}, i::Vector{Int}) = begin
    r = weigh(rows(reshape(u[1:6], 3, 2), i, reshape(u[7:6+2*length(i)], length(i), 2)))
end
@kernel column_by_column(u::Vector{Float64}, i::Vector{Int}) = begin
    r = sum((sin.(columns(reshape(u[1:6], 2, 3), i, reshape(u[7:6+2*length(i)], 2, length(i)))) .* [1.0, 3.0]) * [1.0, 10.0, 100.0])
end
@kernel row_by_column(u::Vector{Float64}, i::Vector{Int}) = begin
    r = weigh(rows_of_columns(reshape(u[1:6], 3, 2), i, reshape(u[7:6+2*length(i)], 2, length(i))))
end
@kernel one_column(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(in_column!(reshape(u[1:6], 3, 2) .+ 1, i, u[7:6+length(i)], 2)) end
@kernel one_row(u::Vector{Float64}, i::Vector{Int}) = begin
    r = sum((sin.(in_row!(reshape(u[1:6], 2, 3) .+ 1, i, u[7:6+length(i)], 2)) .* [1.0, 3.0]) * [1.0, 10.0, 100.0])
end
@kernel one_value(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(same!(u[1:3] .+ 1, i, u[4])) end
@kernel chosen(u::Vector{Float64}, i::Vector{Int}) = begin
    mask = same!(fill(false, 3), i, true)
    r = weigh(u[1:3] .* mask)
end
@kernel of_integers(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(u[1:3] .* entries(zeros(3), i, i)) + weigh(u[1:3] .* entries([7, 8, 9], i, i)) end
@kernel a_block(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(behind!(u[1:3] .+ 1, 1, u[4:5])) end
@kernel one_after_another(u::Vector{Float64}, i::Vector{Int}) = begin
    first_ = entries(u[1:3], i, u[4:3+length(i)])
    r = weigh(entries(first_, [2, 1], first_[2:3] .* u[1:2]))
end
@kernel per_cell(u::Vector{Float64}, i::Vector{Int}) = begin
    start, v = u[1:3], u[4:3+length(i)]
    @plate for c in eachindex(start)
        y[c] = weigh(entries(start, i, v .* start[c]))
    end
    r = sum(y)
end
@kernel unsigned(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(entries(u[1:3], UInt64.(i), u[4:3+length(i)])) end
# In a branch that does not run, the index may be too short and the array empty.
@kernel untaken(u::Vector{Float64}, i::Vector{Int}) = begin
    r = u[1] > 0 ? u[2]^2 : weigh(all_values(u[1:3], i, u[4:5])) + sum(all_values(u[1:0], i, u[4:5]))
end
@kernel rows_of_blocks(u::Vector{Float64}, i::Vector{Int}) = begin
    r = weigh(block_rows!(reshape(u[1:6], 3, 2) .+ 1, i, [1, 2], reshape(u[7:6+2*length(i)], length(i), 2)))
end
@kernel columns_of_blocks(u::Vector{Float64}, i::Vector{Int}) = begin
    r = weigh(permutedims(block_columns!(reshape(u[1:6], 2, 3) .+ 1, i, [1, 2], reshape(u[7:6+2*length(i)], 2, length(i)))))
end
@kernel three_axes(u::Vector{Float64}, i::Vector{Int}) = begin
    A = planes(reshape(u[1:12], 2, 2, 3), i, reshape(u[7:6+2*length(i)], 2, length(i)))
    B = rows_of_a_plane(reshape(u[1:12], 2, 3, 2), i, reshape(u[7:6+2*length(i)], length(i), 2))
    r = sum(sin.(vec(A)) .* collect(1.0:12.0)) + sum(cos.(vec(B)) .* collect(1.0:12.0))
end
@kernel narrow(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(u[1:3] .* powers(zeros(3), [3, 1, 2])) end
@kernel a_vector_each(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(times(u[1:3], i, u[4:3+length(i)], u[1:length(i)])) end
@kernel dependent(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(running!(u[1:3] .+ 1, i, u[4:3+length(i)])) end
@kernel logarithms(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(logs!(u[1:3] .+ 1, i, u[4:3+length(i)] .^ 2 .+ 1)) end
@kernel two_stores(u::Vector{Float64}, i::Vector{Int}) = begin r = weigh(twice!(u[1:3] .+ 1, i, u[4:3+length(i)])) end
# What fails in Julia, and what does not because no step runs.
@kernel a_column(u::Vector{Float64}, i::Vector{Int}, j::Int) = begin r = weigh(in_column!(reshape(u[1:6], 3, 2) .+ 1, i, u[7:6+length(i)], j)) end
@kernel other_rows(u::Vector{Float64}, i::Vector{Int}, n::Int) = begin r = weigh(rows(reshape(u[1:6], 3, 2), i, reshape(u[1:n*length(i)], length(i), n))) end
end

@testset "jax_source: replacing entries of a new array" begin
    K = JAXReplacedEntries
    at_once = (:whole, :row_by_row, :column_by_column, :row_by_column, :one_column, :one_row, :one_value, :chosen, :of_integers,
               :a_block, :one_after_another, :per_cell, :unsigned, :untaken)
    in_turn = (:dependent, :logarithms, :two_stores, :rows_of_blocks, :columns_of_blocks, :three_axes, :narrow)
    u = [0.5, -0.2, 0.3, 0.7, -0.4, 1.1, 0.9, -0.8, 0.25, 0.6, -0.35, 1.2, 0.15, 0.45, -0.6, 0.05]
    indices = ([3, 1, 3, 2, 3], [2, 2], [3, 1, 2], Int[])
    rk_jax_test_cases([(; name = "$name $i $data", kernel = getfield(K, name), args = (u, i), have = (:u, :i), data, want = :r, grad = true)
                       for name in (at_once..., in_turn...) for i in indices for data in ((), (:i,))])
    source(name) = string(jax_source(getfield(K, name); have = (:u, :i), want = :r))
    @testset "$name has one operation" for name in at_once
        text = source(name)
        # The module defines and calls the helper, which has its one loop, for a CPU.
        @test count("_rk_replace_entries(", text) > 1 && count("fori_loop(", text) == 1
    end
    @testset "$name keeps its loop" for name in in_turn
        text = source(name)
        @test occursin("fori_loop(", text) && !occursin("_rk_replace_entries(", text)
    end
    # A step cannot store a vector in an entry: Julia throws, and the loop stays, which fails too.
    @test_throws MethodError prepare(K.a_vector_each; want = :r)(u, [2, 2])
    @test !occursin("_rk_replace_entries(", source(:a_vector_each))
    if rk_jax_available()
        @test haskey(only(rk_jax_evaluate_cases([(; src = source(:a_vector_each), args = (u, [2, 2]), grad = false, prepare = false)])), :error)
        value(answer) = haskey(answer, :error) ? error(answer.error) : answer.value
        # The form for other devices, which JAX runs on a CPU as well.
        elsewhere(text) = replace(text, "cpu=in_turn, default=at_once" => "default=at_once")
        cases = [(; name, i) for name in at_once for i in indices]
        @test all(c -> elsewhere(source(c.name)) != source(c.name), cases)
        found = rk_jax_evaluate_cases([(; src = elsewhere(source(c.name)), args = (u, c.i), grad = true, prepare = false, way)
                                       for way in ("jit", "batched") for c in cases])
        @testset "$(c.name) $(c.i) in one operation" for (c, answer) in zip([cases; cases], found)
            prepared = prepare(getfield(K, c.name); want = :r)
            native(u) = prepared(u, c.i)
            @test value(answer) ≈ native(u) rtol = 1e-12
            @test answer.grad ≈ rk_fd_gradient(native, u) rtol = 1e-5 atol = 1e-6
        end
        # An index outside of the array and a row of another length fail as in Julia, in both forms.
        kernels = (; whole = jax_source(K.whole; have = (:u, :i), want = :r), a_column = jax_source(K.a_column; want = :r),
                   other_rows = jax_source(K.other_rows; want = :r, static = (:n,)))
        tried = [(:whole, (u, [1, 4]), BoundsError), (:whole, (u, [0, 1]), BoundsError), (:a_column, (u, [1, 3], 3), BoundsError),
                 (:a_column, (u, [1, 3], 2), nothing), (:a_column, (u, Int[], 3), nothing),
                 (:other_rows, (u, [1, 3], 3), DimensionMismatch), (:other_rows, (u, Int[], 3), nothing)]
        answers = rk_jax_evaluate_cases([(; src = form(string(kernels[name])), args, grad = false, prepare = false)
                                         for form in (identity, elsewhere) for (name, args, _) in tried])
        @testset "$name $(args[2:end])" for ((name, args, failure), answer) in zip([tried; tried], answers)
            run() = prepare(getfield(K, name); want = :r)(args...)
            if failure === nothing
                @test value(answer) ≈ run() rtol = 1e-12
            else
                @test_throws failure run()
                @test occursin(string(failure), get(answer, :error, "no error"))
            end
        end
    end
end
