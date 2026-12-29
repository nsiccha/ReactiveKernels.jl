# One row of a dotted call over array cells, for the tests of the code targets. The call takes
# the row's cell as one element. `sum(value)` reads the value there also where it is, wrongly,
# an array, so a target that ran the call over the cell's own numbers gives another number.
cell_square(v) = sum(v)^2
const ARRAY_CELL_INPUTS = (; x = [0.3, -0.2, 0.5, 0.1], y = [0.2, -0.4, 0.1, 0.6], g = [3, 1, 4, 2])
const ARRAY_CELL_CALLS = (;
    called = :(cell_square.(cells)),
    gathered = :(cell_square.(cells[g])),
    nested = :(cell_square.(x .* cells .+ cells)),
    powered = :(sum.(cells) .^ 2 .- x),
)
array_cell_kernel(call) = kernel_from_expr(:(array_cells(x::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}) = begin
    cells = plate(x) do a
        [a, 2a, 3a]
    end
    values = $call
    entries = plate(values, y) do value, b
        -(b - sum(value))^2 / 2
    end
    return entries
end); mod = @__MODULE__)
# Every entry, and the kernel of one: `have = (:x, :y, :g, :row)`, `want = :selected`.
array_cell_entries(call) = prepare(array_cell_kernel(call))(ARRAY_CELL_INPUTS...)
array_cell_selection(call) = plate_cell(array_cell_kernel(call), :entries; index = :row, name = :selected, locality = :error)
