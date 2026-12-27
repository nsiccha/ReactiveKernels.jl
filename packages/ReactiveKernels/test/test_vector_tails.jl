module VectorTailTests
# The last vector step of a summed vector-softplus plate (vector_tails.jl).
using Test, ReactiveKernels, MutatingFunctions
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: log1pexp, logistic
import Enzyme

@kernel tail_sum(y::Vector{Bool}, eta::Vector{Float64}) = begin
    cells = plate(y, eta) do yi, ei
        -rk_log1pexp(ifelse(yi, -ei, ei))
    end
    total::Float64 = sum(cells)
    return total
end
@kernel kept_tail_cells(x::Vector{Float64}) = begin
    cells = plate(x) do xi
        rk_log1pexp(xi)
    end
    return cells
end
@kernel logged_tail_cells(x::Vector{Float64}, w::Vector{Float64}) = begin
    cells = plate(x, w) do xi, wi
        log(wi) - rk_log1pexp(xi)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel count_above(x::Vector{Float64}, limit::Float64) = begin
    cells = plate(x) do xi
        rk_log1pexp(xi) > limit
    end
    total::Int = sum(cells)
    return total
end

const RK = ReactiveKernels
_count(code, needle) = length(findall(needle, code))
_signed(n) = (x = [sin(i) * 30 for i in 1:n]; y = [isodd(i) for i in 1:n]; (y, x, ifelse.(y, -x, x)))

@testset "a vector-softplus plate runs its leftover cells as one vector step" begin
    wide = RK._vector_doubles() >= RK._VECTOR_SOFTPLUS_DOUBLES
    # (loops over whole steps, last steps, vector softplus calls). A plate of
    # two batched arguments is emitted as two loops, the direct-read copy and
    # the loop it falls back to (`_plate_direct_read_loop`); each gets one last
    # step with the same cell body, whatever the data's size.
    emitted(code) = (_count(code, "_plate_whole_steps("), _count(code, "if ReactiveKernels._plate_last_step("),
        _count(code, "_vector_rk_log1pexp"))
    native(f) = f isa RK._ArrayFunction ? f.native : f
    compiled(kernel) = string(RK._program_expression(native(kernel.f)))
    shown(kernel) = string(code_expr(kernel))
    kernel = prepare(tail_sum)
    program = emitted(compiled(kernel))
    @test program == (wide ? (2, 2, 4) : (0, 0, program[3]))
    # `code_expr` shows the steps the native code runs.
    @test emitted(shown(kernel)) == program
    for (y, x, _) in (_signed(3), _signed(300))
        step = prepare_nonallocating(tail_sum, y, x; type_stability = :error)
        @test emitted(compiled(step)) == program
        @test emitted(shown(step)) == program
    end
    # The kernel keeps the loop as lowered for the passes that read it, the
    # opt-in plate reverse among them, and a body with its steps gains no more.
    @test emitted(string(kernel.ast))[1:2] == (0, 0)
    @test last(only(plate_reverse_report(kernel, 2))) == "rule"
    tails = RK._vector_tails(kernel.ast)
    @test RK._vector_tails(tails) === tails
    @test (tails === kernel.ast) == !wide
    # A plate that keeps its cells, and a cell with a call that keeps the loop
    # scalar, run as before.
    for spec in (kept_tail_cells, logged_tail_cells)
        unchanged = prepare(spec)
        @test emitted(compiled(unchanged))[1:2] == (0, 0)
        @test code_expr(unchanged) === unchanged.ast
    end

    # Leftover cells: none, one (the loop's own remainder), and two to seven.
    width = max(RK._vector_doubles(), 1)
    sizes = sort(unique(vcat(0:2width + 1, [5width - 1, 5width, 5width + 1, 513])))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for n in sizes
        y, x, signed = _signed(n)
        reference = -sum(log1pexp, signed; init = 0.0)
        @test isapprox(kernel(y, x), reference; rtol = 1e-13)
        nonallocating = prepare_nonallocating(tail_sum, y, x)
        @test isapprox(nonallocating(y, x), reference; rtol = 1e-13)
        # A differentiated call runs every cell in the loop: its value and
        # gradient are the ordinary ones.
        g = fill(99.0, n)
        op = prepare_ad(kernel, backend, y, x; active = :eta)
        value, gradient = ad_value_and_gradient!(op, g, y, x)
        @test isapprox(value, reference; rtol = 1e-13)
        @test gradient ≈ -ifelse.(y, -1.0, 1.0) .* logistic.(signed)
    end
    # One entry broadcast over the plate takes the loop the direct-read copy
    # falls back to, whose last step reads that entry in every lane.
    for n in (width + 1, width + 3, 2width - 1, 2width)
        y = _signed(n)[1]
        reference = -sum(yi -> log1pexp(yi ? -0.3 : 0.3), y)
        @test isapprox(kernel(y, [0.3]), reference; rtol = 1e-13)
    end
    # A cell that returns a `Bool` is counted, and the step stays concretely typed.
    counted = prepare(count_above)
    for n in (width - 1, width + 1, width + 3, 2width - 1, 2width)
        x = _signed(n)[2]
        @test counted(x, 1.0) === count(xi -> log1pexp(xi) > 1.0, x)
        @test prepare_nonallocating(count_above, x, 1.0; type_stability = :error)(x, 1.0) === counted(x, 1.0)
    end
    @test emitted(compiled(counted))[2] == (wide ? 1 : 0)
    x11 = _signed(11)[2]
    @test prepare(kept_tail_cells)(x11) == rk_log1pexp.(x11)
end

@testset "a cell runs again only where that changes nothing but the total" begin
    add(value) = :(total = $(GlobalRef(RK, :_plate_total_add))(total, $value))
    repeats(statements...) = RK._vector_tail_repeats(Any[statements..., add(:v)], length(statements) + 1)
    @test repeats(:(a = x[i]), :(v = let b = a; -b; end))
    @test repeats(:(v = begin local a = x[i]; a end))
    @test !repeats(:(v = x[i]), :(out[i] = v))                    # stores a cell
    @test !repeats(:(v = x[i]), :(count = count + 1))             # carried from cell to cell
    @test !repeats(:(v = x[i]), :(count += 1))
    @test !repeats(:(v = previous), :(previous = x[i]))
    @test !repeats(:(v = x[i] + total))                           # reads the running total
    @test !repeats(:(v = fill!(buffer, x[i])))
    @test !repeats(:(v = x[i]), :(state.value = v))
end

@testset "the last step's cells" begin
    r = 1:19
    @test RK._plate_last_step(r, 8)
    @test RK._plate_whole_steps(r, 8) == 1:16
    @test RK._plate_whole_steps(1:17, 8) == 1:17 && !RK._plate_last_step(1:17, 8)  # one left over: the loop's remainder
    @test RK._plate_whole_steps(1:16, 8) == 1:16 && !RK._plate_last_step(1:16, 8)
    @test RK._plate_whole_steps(1:3, 8) == 1:0 && RK._plate_last_step(1:3, 8)      # fewer cells than a step
    @test RK._plate_whole_steps(Base.OneTo(0), 8) == 1:0 && !RK._plate_last_step(Base.OneTo(0), 8)
    @test [RK._plate_step_cell(lane, r, 8) for lane in 0:7] == [17, 18, 19, 19, 19, 19, 19, 19]
    @test isequal([RK._plate_step_value(2.5, lane, r, 8) for lane in 0:7], [2.5, 2.5, 2.5, -0.0, -0.0, -0.0, -0.0, -0.0])
    @test all(value -> typeof(RK._plate_step_value(value, 7, r, 8)) === typeof(value), (2.5, 2.5f0, 3, true))
    @test RK._plate_whole_steps(5:23, 8) == 5:20         # an axis that does not start at one
    @test [RK._plate_step_cell(lane, 5:23, 8) for lane in 0:3] == [21, 22, 23, 23]
    @test 1.25 + -0.0 === 1.25 && -0.0 + -0.0 === -0.0
    # Several axes keep the loop over every cell.
    cells = CartesianIndices((1:3, 1:5))
    @test RK._plate_whole_steps(cells, 8) === cells && !RK._plate_last_step(cells, 8)
end

end
