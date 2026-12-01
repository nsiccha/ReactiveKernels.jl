module PartitionSelectedCellsTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme

# A subject's partition of an observation plate whose cells hold one array per
# subject and read their argument from another plate's cells. This is the
# program BRM emits for a `@plate for` cell that observes one array per
# subject (its minibatch SVI and per-subject SAEM partition it by subject;
# snag `rkppl-0-1-291-ra-833a4df7`). The observation loop selects its cells
# and its per-index arguments at the loop's indices, and a partition reads
# that selection at its own rows: it computes only its subjects' cells of the
# argument plate.
model(range) = quote
    sigma ~ Exponential(1)
    a0 ~ Normal(0, 1)
    b0 ~ Normal(0, 1)
    s1 ~ Exponential(1)
    s2 ~ Exponential(1)
    z1[levels(subject)] .~ Normal.(0, 1)
    z2[levels(subject)] .~ Normal.(0, 1)
    a = a0 .+ s1 .* z1[subject]
    b = b0 .+ s2 .* z2[subject]
    @plate for i = eachindex(a)
        y_cell = a[i] .+ b[i] .* x[i]
        y_cell_argument_y_1[i] = y_cell
    end
    @plate for i = $range
        y[i] .~ Normal.(y_cell_argument_y_1[i], sigma)
    end
end

# Ragged subjects, every fourth one without an observation.
function data(n)
    x = [[0.1j + 0.3k for k in 1:mod(j, 4)] for j in 1:n]
    (; subject = ["s$j" for j in 1:n], x,
       y = [1.0 .+ 0.5 .* xj .+ 0.1 .* sin.(j .+ xj) for (j, xj) in enumerate(x)])
end

function build(range, d)
    bound = bind_data(lower_rkppl(model(range), d; conditioned = (:y,), mod = @__MODULE__), d)
    bound, build_kernel(bound)
end

# Subject `j`'s observations, written out from the model above.
function density(u, names, d, j)
    at(name) = u[findfirst(==(name), names)]
    a = at(:a0) + exp(at(:s1)) * at(Symbol("z1.$j"))
    b = at(:b0) + exp(at(:s2)) * at(Symbol("z2.$j"))
    sum(logpdf.(Normal.(a .+ b .* d.x[j], exp(at(:sigma))), d.y[j]); init = 0.0)
end
shared(names) = findall(in((:sigma, :a0, :b0, :s1, :s2)), names)
owned(names, subjects) = findall(
    in(Symbol(z, ".", j) for z in (:z1, :z2) for j in subjects), names)
central(f, u, j; h = 1e-6) =
    (f(setindex!(copy(u), u[j] + h, j)) - f(setindex!(copy(u), u[j] - h, j))) / (2h)

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

@testset "partition: array cells that read another plate's cells" begin
    n = 7
    d = data(n)
    bound, built = build(:(eachindex(y)), d)
    names = coordinate_names(built.layout)
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    cells = [density(u, names, d, j) for j in 1:n]
    @test iszero(cells[4]) && !iszero(cells[3])

    # One cell per label runs each plate as one cell; a label of two cells
    # reads its rows as a window.
    @testset "$what" for (what, key) in (("one subject per label", collect(1:n)),
                                         ("two subjects per label", [cld(j, 2) for j in 1:n]))
        query = prepare_partition(built, bound, (:y,); by = (; y = key), locality = :error)
        labels = sort!(collect(partition_labels(query)))
        @test labels == sort!(unique(key))
        for label in labels
            subjects = findall(==(label), key)
            @test query(u, label) ≈ sum(cells[subjects])
            # It reads the shared parameters and its own subjects' only.
            @test sort!(collect(partition_footprint(query.kernel, u, label, nothing).unconstrained)) ==
                sort!([shared(names); owned(names, subjects)])
        end

        sampler = prepare_partition_sampler(built, bound, (:y,), u; by = (; y = key),
            backend = BACKEND, compact = false, locality = :error)
        gradient = similar(u)
        for label in labels
            subjects = findall(==(label), key)
            value, _ = partition_value_and_gradient!(sampler, gradient, u, label)
            @test value ≈ sum(cells[subjects])
            f(v) = sum(density(v, names, d, j) for j in subjects)
            @test gradient ≈ [central(f, u, k) for k in eachindex(u)] atol = 1e-6
            @test all(iszero, gradient[owned(names, setdiff(1:n, subjects))])
        end
    end

    @testset "one cell of the observation plate" begin
        query = prepare_cell_query(built, bound, :y; locality = :error)
        @test [query(u, j) for j in 1:n] ≈ cells
        @test_throws BoundsError query(u, n + 1)
    end
    @test d == data(n)
end

# A loop over some of the cells reads each selected cell's argument at the
# loop's index, not at the cell's position among the selected ones.
@testset "partition: a selection of the array cells" begin
    n = 7
    d = data(n)
    bound, built = build(:(2:5), d)
    names = coordinate_names(built.layout)
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    query = prepare_partition(built, bound, (:y,); by = (; y = collect(1:4)), locality = :error)
    for (label, subject) in enumerate(2:5)
        @test query(u, label) ≈ density(u, names, d, subject)
        @test sort!(collect(partition_footprint(query.kernel, u, label, nothing).unconstrained)) ==
            sort!([shared(names); owned(names, subject)])
    end
    cell = prepare_cell_query(built, bound, :y; locality = :error)
    @test [cell(u, k) for k in 1:4] ≈ [density(u, names, d, j) for j in 2:5]
end

# The argument may hold one number per subject instead, as a predictor
# gathered by subject does.
@testset "partition: array cells that read one number per subject" begin
    n = 6
    d = data(n)
    ast = quote
        sigma ~ Exponential(1)
        a0 ~ Normal(0, 1)
        z[levels(subject)] .~ Normal.(0, 1)
        a = a0 .+ z[subject]
        @plate for i = eachindex(y)
            y[i] .~ Normal.(a[i], sigma)
        end
    end
    bound = bind_data(lower_rkppl(ast, d; conditioned = (:y,), mod = @__MODULE__), d)
    built = build_kernel(bound)
    names = coordinate_names(built.layout)
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    at(name) = u[findfirst(==(name), names)]
    query = prepare_partition(built, bound, (:y,); by = (; y = collect(1:n)), locality = :error)
    for j in 1:n
        location = at(:a0) + at(Symbol("z.$j"))
        @test query(u, j) ≈ sum(logpdf.(Normal(location, exp(at(:sigma))), d.y[j]); init = 0.0)
        @test sort!(collect(partition_footprint(query.kernel, u, j, nothing).unconstrained)) ==
            sort!(findall(in((:sigma, :a0, Symbol("z.$j"))), names))
    end
end

# A subject's partition computes that subject's cells only: its allocation
# does not grow with the number of subjects.
@testset "partition: one subject's cost is independent of the subject count" begin
    bytes = map((8, 800)) do n
        d = data(n)
        bound, built = build(:(eachindex(y)), d)
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        query = prepare_partition(built, bound, (:y,); by = (; y = collect(1:n)), locality = :error)
        query(u, 3)
        @allocated query(u, 3)
    end
    @test bytes[1] == bytes[2]
end
end
