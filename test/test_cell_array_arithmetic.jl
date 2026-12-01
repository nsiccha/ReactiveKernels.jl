module CellArrayArithmeticTests
using ReactiveKernels, Enzyme, Test

add_arrays(a, b) = a + b
reverse_subtract(a, b) = b - a
forward_subtract(a, b) = reverse_subtract(b, a)
@kernel arrays(a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}) = begin
    c = add_arrays(a, b)
    density = plate(c) do x
        x^2
    end
end
@kernel subtract(a::Vector{Float64}, b::Vector{Float64}) = begin
    c = reverse_subtract(a, b)
    density = plate(c) do x
        x^3
    end
end
@kernel trailing_axis(a::Vector{Float64}, b::Matrix{Float64}) = begin
    c = a + b
    density = plate(c) do x
        x^2
    end
end
@kernel selected_arithmetic(a::Vector{Float64}, b::Vector{Float64},
                            selections::Vector{Vector{Int}}) = begin
    c = forward_subtract(a, b)
    density = plate(selections) do rows
        sum(abs2, c[rows])
    end
end

@testset "ordinary array arithmetic retains its full shape contract" begin
    spec = plate_cell(arrays, :density; index=:cell, locality=:error)
    k = prepare(spec; have=(:a, :b, :cell), want=:density_cell)
    a, b = reshape(collect(1.0:6.0), 2, 3), fill(0.25, 2, 3)
    @test [k(a, b, i) for i in eachindex(a)] == vec((a + b).^2)
    @test isempty(ReactiveKernels._code_findings(k, (typeof(a), typeof(b), Int);
        recurse=ReactiveKernels._rk_or_generated(@__MODULE__)))
    # Broadcasting would expand this singleton axis. Ordinary + must throw,
    # even though the selected row itself is in bounds in both operands.
    @test_throws DimensionMismatch a + b[:, 1:1]
    @test_throws DimensionMismatch k(a, b[:, 1:1], 1)
    @test_throws BoundsError k(a, b, 7)
    minus = prepare(plate_cell(subtract, :density; index=:cell, locality=:error);
        have=(:a, :b, :cell), want=:density_cell)
    @test minus([1.0, 2.0], [4.0, 6.0], 2) == 64.0
    trailing = prepare(plate_cell(trailing_axis, :density; index=:cell, locality=:error);
        have=(:a, :b, :cell), want=:density_cell)
    @test trailing([1.0, 2.0], reshape([3.0, 4.0], 2, 1), 2) == 36.0
end

@testset "forwarded arithmetic keeps runtime rows and ordinary derivatives" begin
    spec = plate_cell(selected_arithmetic, :density; index=:cell, locality=:error)
    k = prepare(spec; have=(:a, :b, :selections, :cell), want=:density_cell)
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1
    sizes = Int[]
    for n in (4, 80)
        a, b = collect(range(-0.4, 0.7; length=n)), fill(0.25, n)
        a_before, b_before = copy(a), copy(b)
        selections = [[n, 2, n], Int[], [1], collect(1:n)]
        for cell in eachindex(selections)
            rows = selections[cell]
            expected = sum(abs2, (a - b)[rows])
            gradient = zero(a)
            _, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, k, Enzyme.Active,
                Enzyme.Duplicated(a, gradient), Enzyme.Const(b),
                Enzyme.Const(selections), Enzyme.Const(cell))
            @test k(a, b, selections, cell) ≈ expected
            @test value ≈ expected
            @test gradient ≈ [2count(==(i), rows)*(a[i]-b[i]) for i in eachindex(a)]
        end
        @test a == a_before
        @test b == b_before
        bound = prepare(spec; have=(:a, :b, :selections, :cell), want=:density_cell,
                        bound=(; selections))
        @test bound(a, b, 1) ≈ k(a, b, selections, 1)
        push!(sizes, nodes(code_expr(bound)))
    end
    @test allequal(sizes)
end

# A concrete array can choose different arithmetic from Base's row law.
struct ShiftedMatrix <: AbstractMatrix{Float64}
    values::Matrix{Float64}
end
Base.size(a::ShiftedMatrix) = size(a.values)
Base.getindex(a::ShiftedMatrix, i::Int, j::Int) = a.values[i,j]
Base.:+(a::ShiftedMatrix, b::ShiftedMatrix) = a.values + b.values .+ 10

dispatched(a, b) = a + b
dispatched(a::Matrix, b::Matrix) = a + b .+ 10
@kernel custom_helper(a::AbstractMatrix{Float64}, b::AbstractMatrix{Float64}) = begin
    c = dispatched(a, b)
    density = plate(c) do x
        x^2
    end
end
mutable_add = +
mutable_forward(a, b) = mutable_add(a, b)
@kernel mutable_helper(a::Matrix{Float64}, b::Matrix{Float64}) = begin
    c = mutable_forward(a, b)
    density = plate(c) do x
        x^2
    end
end

const helper_calls = Ref(0)
function effectful_add(a, b)
    helper_calls[] += 1
    a + b
end
@kernel effectful_helper(a::Matrix{Float64}, b::Matrix{Float64}) = begin
    c = effectful_add(a, b)
    density = plate(c) do x
        x^2
    end
end

@testset "local array arithmetic does not change custom dispatch" begin
    a, b = ShiftedMatrix(fill(1.0, 2, 2)), ShiftedMatrix(fill(2.0, 2, 2))
    whole = prepare(arrays; want=:density)
    @test whole(a, b) == fill(169.0, 2, 2)
    localcell = prepare(plate_cell(arrays, :density; index=:cell, locality=:error);
        have=(:a, :b, :cell), want=:density_cell)
    @test_throws ArgumentError localcell(a, b, 1)
    spec = plate_cell(custom_helper, :density; index=:cell, locality=:error)
    @test_throws PartitionLocalityError prepare(spec;
        have=(:a, :b, :cell), want=:density_cell)
    mutable_spec = plate_cell(mutable_helper, :density; index=:cell, locality=:error)
    @test_throws PartitionLocalityError prepare(mutable_spec;
        have=(:a, :b, :cell), want=:density_cell)
    # A wrapper's extra calls cannot be discarded or executed during discovery.
    effectful_spec = plate_cell(effectful_helper, :density; index=:cell, locality=:error)
    @test_throws PartitionLocalityError prepare(effectful_spec;
        have=(:a, :b, :cell), want=:density_cell)
    @test helper_calls[] == 0
    effectful_whole = prepare(effectful_helper; want=:density)
    @test effectful_whole(fill(1.0, 2, 2), fill(2.0, 2, 2)) == fill(9.0, 2, 2)
    @test helper_calls[] == 1
end

# Base's other elementwise arithmetic keeps its rows too (snag
# `partition-locali-68148d3c`): `-x`, `+x`, `s * x`, `x / s` and `s \ x`, alone,
# composed, or of a broadcast, as in a loss curve's growth law.
@kernel growth_law(t::Vector{Float64}, theta::Float64, omega::Float64,
                   selections::Vector{Vector{Int}}) = begin
    growth = 1 .- exp.(-((t ./ theta) .^ omega))
    density = plate(selections) do rows
        sum(abs2, growth[rows])
    end
end
@kernel scaled_terms(a::Vector{Float64}, s::Float64,
                     selections::Vector{Vector{Int}}) = begin
    c = s * (a .+ 1) - a / s + s \ a + (+a)
    density = plate(selections) do rows
        sum(abs2, c[rows])
    end
end
negate(a) = -a
@kernel negated(a::AbstractMatrix{Float64}) = begin
    c = negate(a)
    density = plate(c) do x
        x^3
    end
end
Base.:-(a::ShiftedMatrix) = -a.values .- 10

@testset "undotted elementwise arithmetic is computed at the cell's rows" begin
    growth(t, theta, omega) = 1 .- exp.(-((t ./ theta) .^ omega))
    scaled(a, s) = s * (a .+ 1) - a / s + s \ a + (+a)
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1
    for (kernel, inputs, value, active) in (
            (growth_law, n -> (collect(range(0.5, 9.0; length=n)), 2.1, 1.3),
             (t, theta, omega) -> growth(t, theta, omega), 2),
            (scaled_terms, n -> (collect(range(-0.4, 0.7; length=n)), 1.7),
             (a, s) -> scaled(a, s), 2))
        spec = plate_cell(kernel, :density; index=:cell, locality=:error)
        names = kernel === growth_law ? (:t, :theta, :omega) : (:a, :s)
        k = prepare(spec; have=(names..., :selections, :cell), want=:density_cell)
        sizes = Int[]
        for n in (4, 80)
            x = inputs(n)
            whole = value(x...)
            selections = [[n, 2, n], Int[], [1], collect(1:n)]
            for cell in eachindex(selections)
                rows = selections[cell]
                expected = sum(abs2, whole[rows])
                @test k(x..., selections, cell) ≈ expected
                # Ordinary reverse AD with respect to the scalar parameter.
                f(p) = k(Base.setindex(x, p, active)..., selections, cell)
                shadow = Any[Enzyme.Const(v) for v in x]
                shadow[active] = Enzyme.Active(x[active])
                derivative = only(Enzyme.autodiff(Enzyme.Reverse, k, Enzyme.Active,
                    shadow..., Enzyme.Const(selections), Enzyme.Const(cell))[1][active:active])
                h = 1e-6
                central = (f(x[active] + h) - f(x[active] - h)) / 2h
                @test derivative ≈ central rtol=1e-5 atol=1e-8
            end
            @test isempty(ReactiveKernels._code_findings(k,
                (map(typeof, x)..., typeof(selections), Int);
                recurse=ReactiveKernels._rk_or_generated(@__MODULE__)))
            bound = prepare(spec; have=(names..., :selections, :cell), want=:density_cell,
                            bound=(; selections))
            @test bound(x..., 1) ≈ k(x..., selections, 1)
            push!(sizes, nodes(code_expr(bound)))
        end
        @test allequal(sizes)
    end
    # The partition reads no row it does not need: its cost does not grow
    # with the length of the series.
    k = prepare(plate_cell(growth_law, :density; index=:cell, locality=:error);
        have=(:t, :theta, :omega, :selections, :cell), want=:density_cell)
    allocated(n) = let t = collect(range(0.5, 9.0; length=n)), sel = [[2]]
        k(t, 2.1, 1.3, sel, 1); @allocated k(t, 2.1, 1.3, sel, 1)
    end
    @test allocated(20) == allocated(20_000)
    # A custom array with its own unary minus is not read by Base's row law.
    a = ShiftedMatrix(fill(1.0, 2, 2))
    whole = prepare(negated; want=:density)
    @test whole(a) == fill(-1331.0, 2, 2)
    localcell = prepare(plate_cell(negated, :density; index=:cell, locality=:error);
        have=(:a, :cell), want=:density_cell)
    @test_throws ArgumentError localcell(a, 1)
    @test localcell(fill(2.0, 2, 2), 3) == -8.0
end
end
