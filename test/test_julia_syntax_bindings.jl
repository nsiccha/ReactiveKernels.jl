module JuliaSyntaxBindings

using ReactiveKernels, Test
using ReactiveKernels: plate as bycell, scan as recur

# Julia syntax sweep (0qvzfus, 1c6l3c5). Reject a silent second producer
# or a forward read at expansion, before planning can hide the problem.
function refused(ex, words...)
    try
        macroexpand(@__MODULE__, ex)
        false
    catch err
        cause = err isa LoadError ? err.error : err
        cause isa ArgumentError && all(word -> occursin(word, cause.msg), words)
    end
end

@testset "cell checks follow imported bindings" begin
    for cell in (:bycell, :(ReactiveKernels.plate))
        @test refused(quote
            @kernel f(v::Vector{Float64}) = begin
                y = $cell(v) do vi
                    t = 2vi
                    t = t + 1
                    t
                end
                return y
            end
        end, "in a plate cell", "`t` is assigned twice")
        @test refused(quote
            @kernel f(v::Vector{Float64}) = begin
                y = $cell(v) do vi
                    s = t + 1
                    t = 2vi
                    s
                end
                return y
            end
        end, "in a plate cell", "reads `t`, which a later statement defines")
    end
    @test refused(quote
        @kernel f(v::Vector{Float64}) = begin
            y = recur(v; init = 0.0) do acc, vi
                t = acc + vi
                t = 2t
                (t, t)
            end
            return y
        end
    end, "in a scan step", "`t` is assigned twice")
    @test refused(quote
        @kernel f(v::Vector{Float64}) = begin
            y = recur(v; init = 0.0) do acc, vi
                u = 2t
                t = acc + vi
                (u, u)
            end
            return y
        end
    end, "in a scan step", "reads `t`, which a later statement defines")

    # In the explicit lambda form a semicolon puts the keywords before
    # the first positional argument in the parsed call.
    @test refused(quote
        @kernel f(v) = begin
            y = bycell(vi -> begin
                vi = 2vi
                vi
            end, v)
            return y
        end
    end, "in a plate cell", "`vi` is an argument")
    @test refused(quote
        @kernel f(v) = begin
            y = recur((acc, vi) -> begin
                acc = acc + vi
                (acc, acc)
            end, v; init = 0.0)
            return y
        end
    end, "in a scan step", "`acc` is an argument")
end

@kernel aliased(v::Vector{Float64}) = begin
    cells = bycell(v) do vi
        t = 2vi
        u = t + 1
        u
    end
    steps = recur(v; init = 0.0) do acc, vi
        t = acc + vi
        u = 2t
        (u, u)
    end
    return cells, steps
end

@kernel cell_owner() = begin
    total(v::Vector{Float64})::Float64 = begin
        cells = bycell(v) do vi
            2vi + 1
        end
        sum(cells)
    end
end

module Unrelated
plate(f, xs) = map(f, xs)
scan(f, xs; init) = accumulate(f, xs; init)
end

# These are ordinary Julia closures. The assignments really rebind t.
@kernel ordinary(v::Vector{Float64}) = begin
    cells = Unrelated.plate(v) do vi
        t = 2vi
        t = t + 1
        t
    end
    steps = Unrelated.scan(v; init = 0.0) do acc, vi
        t = acc + vi
        t = 2t
        t
    end
    return cells, steps
end

@testset "aliased RK operations and unrelated namesakes" begin
    kernels = (prepare(aliased), prepare(ordinary))
    @test ReactiveKernels.kernel_endpoint_names(cell_owner) == (:total,)
    total = prepare(cell_owner.total)
    for v in ([0.5, 1.5], [3.0], Float64[])
        cells = map(vi -> 2vi + 1, v)
        steps = accumulate((acc, vi) -> 2(acc + vi), v; init = 0.0)
        for kernel in kernels
            @test kernel(v) == (cells, steps)
        end
        @test total(v) == sum(cells)
    end
end

@testset "standalone input declarations have the same authority as arguments" begin
    for input in (:x, :(x::Float64))
        @test refused(quote
            @kernel begin
                x = 3.0
                $input
                y = x + 1
                return y
            end
        end, "`x`", "@recipe")
        @test refused(quote
            @kernel begin
                $input
                x = 2x
                y = x + 1
                return y
            end
        end, "`x`", "@recipe")
        @test refused(quote
            @kernel begin
                $input
                (x, y) = sincos(x)
                return y
            end
        end, "`x`", "@recipe")
    end

    typed = @kernel begin
        base::Float64
        x::Float64
        @recipe x = 2base
        y = x + 1
        return y
    end
    untyped = @kernel begin
        base
        x
        @recipe x = 2base
        y = x + 1
        return y
    end
    for spec in (typed, untyped)
        @test prepare(spec; have = (:x,))(2.0) == 3.0
        @test prepare(spec; have = (:base,))(2.0) == 5.0
    end
end

@kernel shadowed(bycell, v::Vector{Float64}) = begin
    y = bycell(v) do vi
        t = 2vi
        t = t + 1
        t
    end
    return y
end

@kernel branched(v::Vector{Float64}, flag::Bool) = begin
    y = bycell(v) do vi
        if flag
            t = 2vi
            u = t + 1
            u
        else
            -vi
        end
    end
    return y
end

@testset "a kernel argument shadows an alias, a plate branch still builds recipes" begin
    v = [0.5, 1.5]
    scaled_map = (f, xs) -> map(x -> 10f(x), xs)
    @test prepare(shadowed)(scaled_map, v) == scaled_map(x -> 2x + 1, v)
    @test refused(quote
        @kernel f(v::Vector{Float64}, flag::Bool) = begin
            y = bycell(v) do vi
                if flag
                    t = 2vi
                    t = t + 1
                    t
                else
                    -vi
                end
            end
            return y
        end
    end, "plate cell", "`t` is assigned twice")
    f = prepare(branched)
    @test f(v, true) == map(vi -> 2vi + 1, v)
    @test f(v, false) == -v
end

@kernel bare_result(v::Vector{Float64}) = begin
    total = sum(v)
    total
end
@kernel single(x) = begin
    y = 2x
    return (y,)
end
@kernel repeated(x) = begin
    y = 2x
    return y, y
end
@kernel repeated_with_other(x) = begin
    y = 2x
    z = 3x
    return y, z, y
end

@testset "a computed result keeps Julia's value, order and multiplicity" begin
    @test prepare(bare_result)([1.0, 2.0]) == 3.0
    @test prepare(single)(2.0) === (4.0,)
    @test prepare(repeated)(2.0) === (4.0, 4.0)
    @test prepare(repeated_with_other)(2.0) === (4.0, 6.0, 4.0)
    @test prepare(repeated_with_other; want = :y)(2.0) === 4.0
end

@kernel owner_read(x::Float64) = begin
    f(y::Float64)::Float64 = begin
        z = x + y
        return z
    end
end

@kernel capture_reads(x::Float64, v::Vector{Float64}) = begin
    cells = plate(v) do vi
        u = x + vi
        u
    end
    steps = scan(v; init = 0.0) do acc, vi
        u = x + vi
        next = acc + u
        (next, next)
    end
    return cells, steps
end

# A later outer result supplies nothing to this cell. A closure inside the
# cell must still see the local value (test_plate_closures, test_plate_entry_split).
@kernel later_result(v::Vector{Float64}) = begin
    cells = bycell(v) do vi
        rate = 2vi
        sum(map(x -> x * rate, (1.0, 2.0)))
    end
    rate = sum(cells)
    return cells, rate
end

@testset "owner inputs and captured ports may be read without rebinding" begin
    @test prepare(later_result)([0.5, 1.5]) == ([3.0, 9.0], 12.0)
    # Loop sugar lowers to the same cell/step. An indexed write declares
    # an output, but updating a captured scalar would require a carry.
    @test refused(quote
        @kernel f(v::Vector{Float64}, x::Float64) = begin
            @plate for i in eachindex(v)
                x = x + v[i]
                y[i] = x
            end
            return y
        end
    end, "@plate for", "`x`", "own name")
    @test refused(quote
        @kernel f(v::Vector{Float64}, x::Float64) = begin
            @scan begin
                y[1] = v[1]
                for i in 2:length(v)
                    x = x + v[i]
                    y[i] = y[i - 1] + x
                end
            end
            return y
        end
    end, "@scan", "`x`", "own name")
    @test refused(quote
        @kernel f(v::Vector{Float64}) = begin
            rate = sum(v)
            cells = plate(v) do vi
                rate = 2vi
                rate
            end
            return cells, rate
        end
    end, "`rate`", "own name")
    @test refused(quote
        @kernel f(v::Vector{Float64}, x::Float64) = begin
            y = plate(v) do vi
                x = 2vi
                x
            end
            return y, x
        end
    end, "`x`", "own name")
    @test refused(quote
        @kernel K(x::Float64) = begin
            f(y::Float64)::Float64 = begin
                x = 2y
                z = x + y
                return z
            end
        end
    end, "`x`", "@recipe")
    @test refused(quote
        @kernel f(x::Float64, v::Vector{Float64}) = begin
            cells = plate(v) do vi
                x = x + vi
                x
            end
            return cells
        end
    end, "`x`", "own name")
    @test refused(quote
        @kernel f(x::Float64, v::Vector{Float64}) = begin
            steps = scan(v; init = 0.0) do acc, vi
                x = x + vi
                next = acc + x
                (next, next)
            end
            return steps
        end
    end, "`x`", "own name")

    x, v = 2.0, [0.5, 1.5]
    cells = x .+ v
    @test prepare(owner_read.f)(x, v[1]) == x + v[1]
    @test prepare(capture_reads)(x, v) == (cells, cumsum(cells))
    @test prepare(capture_reads; bound = (; x))(v) == (cells, cumsum(cells))
end

end # module
