# Public, deterministic compiler fixtures; no downstream algorithm or data.
@kernel aggregate_transition(pair::Tuple{Float64,Vector{Float64}}, bank::Matrix{Float64},
                             steps::Int64, active::Bool, row::Int64, theta::Float64) = begin
    result = begin
        # `@kernel` counts `pair[1]` as an array that may belong to `pair`; a product is new.
        state = (pair[1] * 1.0, copy(bank))
        for i in 1:steps
            if active
                state[2][row, end] += theta
            end
            state = (state[1] + theta, state[2])
        end
        (state, (total = sum(pair[2]), values = pair[2]))
    end
    score = active ? log(theta) : theta
end

@kernel aggregate_swap(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = (x, y)
end

@kernel aggregate_matrix(rows::Int64, cols::Int64, theta::Float64) = begin
    result = begin
        a = fill(theta, (rows, cols))
        if rows > 0 && cols > 0
            a[end, end] += 1.0
        end
        a
    end
end

@kernel aggregate_named(x::NamedTuple{(:flag, :small, :value),Tuple{Bool,Int32,Float32}}) = begin
    result = (flag = x.flag, small = x.small, value = x.value, empty = ())
end

@kernel aggregate_port_name(inputs::Tuple{Float64,Vector{Float64}}) = begin
    result = inputs[1] + sum(inputs[2])
end

function aggregate_fixture_sources()
    [cpp_source(aggregate_transition; want = (:result, :score), name = :agg_transition, runtime = :portable),
     cpp_source(aggregate_swap; want = :result, name = :agg_swap, runtime = :portable),
     cpp_source(aggregate_matrix; want = :result, name = :agg_matrix, runtime = :portable),
     cpp_source(aggregate_named; want = :result, name = :agg_named, runtime = :portable),
     cpp_source(aggregate_port_name; want = :result, name = :agg_port_name, runtime = :portable)]
end
