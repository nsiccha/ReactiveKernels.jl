# Only Enzyme is required. With Julia 1.10.12, Enzyme.jl 1ef7de1f and
# native Enzyme 3fc43a7b (LLVM 15), first reverse compilation gets very
# expensive as the number of broadcast operands grows. Samples during
# compilation show repeated GradientUtils::unwrapM calls. The row count
# and total number of output elements stay fixed.
#
# julia --project benchmark/repro_enzyme_wide_plate.jl 10 16 21 24
# Budget the 33-operand case separately. It can take minutes and several GiB.
using Enzyme

# Only the argument list is structural. All axes, row lengths, coefficients
# and weights are runtime values.
@generated function fill_rows!(cache, u, rows, cols::NTuple{N,Vector{Float64}}) where {N}
    ax = :(Base.Broadcast.broadcast_shape(axes(u), axes(rows)))
    weight = :(Base.Broadcast._broadcast_getindex(u, i))
    for j in 1:N
        ax = :(Base.Broadcast.broadcast_shape($ax, axes(cols[$j])))
        weight = :($weight + Base.Broadcast._broadcast_getindex(cols[$j], i))
    end
    quote
        shape = $ax
        old = cache[]
        result = axes(old) == shape ? old : similar(old, shape)
        for i in CartesianIndices(shape)
            row = Base.Broadcast._broadcast_getindex(rows, i)
            scale = $weight
            dest = isassigned(result, i) ? result[i] : nothing
            if dest === nothing || axes(dest) != axes(row)
                result[i] = scale .* row
            else
                dest .= scale .* row
            end
        end
        cache[] = result
        total = 0.0
        for row in result, value in row
            total += value
        end
        total
    end
end

function check(cols)
    u = [1.0, 2.0, 3.0]
    rows = [[1.0, 2.0], Float64[], [4.0]]
    cache = Ref(similar(rows, 0))
    expected = sum((u[i] + sum(c[i] for c in cols)) * sum(rows[i]) for i in eachindex(u))
    @assert fill_rows!(cache, u, rows, cols) == expected
    println("operands ", length(cols) + 2, ", first reverse")
    flush(stdout)
    g = zero(u)
    dcache = Enzyme.make_zero(cache)
    @time Enzyme.autodiff(Reverse, fill_rows!, Active, Duplicated(cache, dcache),
        Duplicated(u, g), Const(rows), Const(cols))
    @assert g == [3.0, 0.0, 4.0]
    @show g
    flush(stdout)
end

for n in (isempty(ARGS) ? [10, 16] : parse.(Int, ARGS))
    n >= 3 || error("Supply at least three operands")
    check(ntuple(i -> [i, i + 1.0, i + 2.0], n - 2))
end
