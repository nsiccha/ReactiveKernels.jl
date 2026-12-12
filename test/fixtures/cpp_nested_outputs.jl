# The reported preparation cut, and a grouped version with runtime widths.
@kernel nested_rows(n::Int64) = begin
    rows = [[w for w in 1:n] for g in 1:1]
    result = length(rows[1])
end
@kernel grouped_rows(widths::Vector{Int64}) = begin
    rows = [[w for w in 1:widths[g]] for g in 1:length(widths)]
    count = length(rows)
end
@kernel read_rows(rows::Vector{Vector{Int64}}) = begin
    total = begin
        s = 0
        for g in 1:length(rows)
            for w in 1:length(rows[g])
                s += g * rows[g][w]
            end
        end
        s
    end
end

# Mixed records exercise the different strides of the descriptor tables,
# both levels of packing and the flat buffer after the packed fields.
@kernel packed_records(x::Vector{NamedTuple{(:blocks,:matrix),Tuple{Vector{Vector{Int64}},Matrix{Float64}}}},
                       y::Vector{Float64}) = begin
    result = (x, y)
end

function nested_output_entries()
    [cpp_entry(nested_rows; have=(:n,), want=:rows, name=:only_rows),
     cpp_entry(nested_rows; have=(:n,), want=(:result, :rows), name=:prep),
     cpp_entry(grouped_rows; want=(:count, :rows), name=:grouped),
     cpp_entry(read_rows; want=:total, name=:consume),
     cpp_entry(packed_records; want=:result, name=:packed)]
end
