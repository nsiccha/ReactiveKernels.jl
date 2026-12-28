# Like test_nonallocating_ad.jl this needs MutatingFunctions.
module ADWorkersTests

using Test, LinearAlgebra, ReactiveKernels, MutatingFunctions
using ReactiveKernels.DifferentiationInterface: AutoEnzyme
import Enzyme

const RK = ReactiveKernels
const backend = AutoEnzyme(mode=Enzyme.Reverse)

@kernel energy(x::Vector{Float64}, A) = begin
    scores = A * x
    total = sum(abs2, scores)
end

@kernel shifted(x::Vector{Float64}, weights) = begin
    z = x .* weights[1] .+ weights[2]
    total = sum(abs2, z)
end

function prepare_energy(A, x)
    bound = prepare(energy; have=(:x, :A), want=:total, bound=(; A))
    k = prepare_nonallocating(bound, x)
    prepare_ad(k, backend, x; active=:x)
end

matrix(w) = only(filter(a -> a isa Matrix, w.kernel.constants))
hidden(w) = only(filter(a -> a isa Matrix, RK._ad_hidden_operands(w.prepared)))
cache(w) = last(w.prepared.external_values).data
function bytes(w, g, x)
    a = @allocated w.kernel(x)
    b = @allocated ad_value_and_gradient!(w.prepared, g, x)
    (a, b)
end

# Exercise task ownership. Each task also has a separately deep-copied oracle.
function check_calls(w, ref, A, i)
    g = zeros(size(A, 2))
    other = similar(g)
    for j in 1:15
        x = [Float64(k + i - j)/16 for k in eachindex(g)]
        y = w.kernel(x)
        yield()
        v, out = ad_value_and_gradient!(w.prepared, g, x)
        r, _ = ad_value_and_gradient!(ref, other, x)
        out === g && y == ref.kernel(x) && v == r && g == other || return false
        v ≈ sum(abs2, A * x) && g ≈ 2 .* (A' * (A * x)) || return false
    end
    true
end

@testset "value and gradient workers" begin
    A = [Float64(mod(i + 3*j, 13) - 6)/8 for i in 1:512, j in 1:8]
    saved = copy(A)
    x = ones(size(A, 2))
    p = prepare_energy(A, x)
    @test_throws ArgumentError prepare_workers(p, 0)
    @test_throws ArgumentError prepare_workers(p, -1)
    first_worker = only(prepare_workers(p, 1))
    @test first_worker.kernel !== p.kernel
    g = similar(x)
    ad_value_and_gradient!(p, g, x)
    workers = prepare_workers(p, 4)
    refs = [deepcopy(p) for _ in workers]
    @test length(workers) == 4
    a = matrix(first(workers))
    @test a == A && !Base.mightalias(a, A)
    @test a !== matrix(first_worker)
    @test all(w -> matrix(w) === a && hidden(w) === a, workers)
    @test all(w -> w.kernel === w.prepared.kernel, workers)
    @test all(w -> first(w.kernel.constants) !== first(p.kernel.constants), workers)
    @test allunique(objectid(w.kernel.tables) for w in workers)
    @test allunique(objectid(cache(w)) for w in workers)
    @test allunique(objectid(w.prepared.preparation) for w in workers)
    @test allunique(objectid(only(filter(!isnothing, cache(w)))[]) for w in workers)
    @test allunique(objectid(only(filter(!isnothing, w.kernel.caches))[]) for w in workers)
    @test all(r -> only(filter(m -> m isa Matrix, r.kernel.constants)) !== a, refs)
    fill!(A, 0)
    GC.gc(false)
    tasks = map(eachindex(workers)) do i
        Threads.@spawn check_calls(workers[i], refs[i], saved, i)
    end
    @test all(fetch.(tasks))
    @test first_worker.kernel(x) ≈ sum(abs2, saved * x)
    @test_throws DimensionMismatch workers[1].kernel(ones(7))
    @test workers[1].kernel(x) ≈ sum(abs2, saved * x)
    bytes(workers[1], g, x)
    @test bytes(workers[1], g, x) == (0, 0)
    # The destination is the front of a longer array, so that a write past its
    # end is seen and harms nothing.
    for prepared in (p, workers[1].prepared), n in (6, 9)
        whole = fill(-7.0, 16)
        GC.@preserve whole begin
            @test_throws DimensionMismatch ad_value_and_gradient!(
                prepared, unsafe_wrap(Array, pointer(whole), n), x)
        end
        @test all(==(-7.0), whole)
    end
end

@testset "bound view, independent renewal and return to the original shape" begin
    data = [1., 2., 3., 4.]
    weights = view(data, 2:3)
    x = ones(5)
    b = prepare(shifted; have=(:x, :weights), want=:total, bound=(; weights))
    k = prepare_nonallocating(b, x)
    p = prepare_ad(k, backend, x; active=:x)
    workers = prepare_workers(p, 2)
    fill!(data, 0)
    for (i, n) in ((1, 13), (2, 0), (1, 13), (1, 13), (2, 7), (1, 5), (2, 5))
        w = workers[i]
        z = fill(0.5 * i, n)
        g = similar(z)
        v, out = ad_value_and_gradient!(w.prepared, g, z)
        @test v == w.kernel(z) == n * (i + 3)^2
        @test out === g && g == fill(4.0 * (i + 3), n)
    end
end

@testset "arrays that a dictionary or a set holds" begin
    v = [1.0, 2.0]
    for held in (Dict{Symbol,Any}(:a => v), IdDict{Any,Any}(:a => v), Set{Any}([v]),
                 (; nested = Dict(:t => Dict(:a => v))))
        found = Base.IdSet{Any}()
        RK._worker_arrays!(found, held)
        @test v in found
    end
end

weigh(table, x) = x .* table[:w]
@kernel weighed(x::Vector{Float64}, table) = begin
    z = weigh(table, x)
    total = sum(abs2, z)
end
@testset "workers of a kernel that holds a dictionary" begin
    table = Dict(:w => [1.0, 2.0, 3.0])
    x = ones(3)
    b = prepare(weighed; have=(:x, :table), want=:total, bound=(; table))
    p = prepare_ad(prepare_nonallocating(b, x), backend, x; active=:x)
    workers = prepare_workers(p, 2)
    # Registered Enzyme (0.13.233) refuses the gradient of a read from a constant `Dict` on
    # Julia 1.13, also without ReactiveKernels. Enzyme dogfood gives it.
    reads_dictionaries = try
        g = zero(x)
        Enzyme.autodiff(Enzyme.Reverse, (t, x) -> sum(abs2, weigh(t, x)), Enzyme.Active,
                        Enzyme.Const(table), Enzyme.Duplicated(x, g))
        g == [2.0, 8.0, 18.0]
    catch error
        nameof(typeof(error)) === :EnzymeRuntimeActivityError || rethrow()
        false
    end
    fill!(table[:w], 0)
    for w in workers
        @test w.kernel(x) == 14
        gradient() = (g = similar(x); (first(ad_value_and_gradient!(w.prepared, g, x)), g))
        if reads_dictionaries
            @test gradient() == (14.0, [2.0, 8.0, 18.0])
        else
            @test_broken gradient() == (14.0, [2.0, 8.0, 18.0])
        end
    end
end

const builds = Ref(0)
function coefficients(A)
    builds[] += 1
    A .* 0.5
end

@kernel two_tables(x::Vector{Float64}, A) = begin
    B = coefficients(A)
    ax = A * x
    bx = B * x
    total = sum(abs2, ax) + sum(abs2, bx)
end

@testset "fixed input and computed table survive the last copy" begin
    A = reshape(collect(1.:20.), 5, 4)
    x = ones(4)
    b = prepare(two_tables; have=(:x, :A), want=:total, bound=(; A))
    k = prepare_nonallocating(b, x)
    p = prepare_ad(k, backend, x; active=:x)
    made = builds[]
    @test made > 0
    workers = prepare_workers(p, 3)
    tables = filter(a -> a isa Matrix, first(workers).kernel.constants)
    @test length(tables) == 2
    for original in (A, A .* 0.5)
        table = only(filter(==(original), tables))
        @test !Base.mightalias(table, A)
        @test all(w -> any(a -> a === table, w.kernel.constants), workers)
        @test all(w -> any(a -> a === table, RK._ad_hidden_operands(w.prepared)), workers)
        @test !any(a -> a === table, deepcopy(first(workers)).kernel.constants)
    end
    for w in workers
        g = similar(x)
        v, _ = ad_value_and_gradient!(w.prepared, g, x)
        @test v == w.kernel(x) == 1.25 * sum(abs2, A * x)
        @test g == 2.5 .* (A' * (A * x))
    end
    @test builds[] == made
end

@kernel through_transpose(x::Vector{Float64}, A) = begin
    scores = A' * x
    total = sum(abs2, scores)
end
@kernel through_view(x::Vector{Float64}, A) = begin
    scores = view(A, :, 2:6) * x
    total = sum(abs2, scores)
end
# The proof does not see through the product of a view, so each worker has its own matrix there.
@testset "a matrix read through a $(name)" for (name, spec, f, shared) in (
        ("transpose", through_transpose, A -> A', true), ("view", through_view, A -> A[:, 2:6], false))
    A = reshape(collect(1.:30.), 5, 6)
    x = ones(5)
    b = prepare(spec; have=(:x, :A), want=:total, bound=(; A))
    p = prepare_ad(prepare_nonallocating(b, x), backend, x; active=:x)
    workers = prepare_workers(p, 2)
    shared && @test matrix(workers[1]) === matrix(workers[2]) !== A
    for w in workers
        g = similar(x)
        v, _ = ad_value_and_gradient!(w.prepared, g, x)
        @test v ≈ sum(abs2, f(A) * x) && g ≈ 2 .* (f(A)' * (f(A) * x))
    end
end

# A second path to one allocation can make even a read-only operand private.
function mutate_alias(t)
    t.alias[1] = 9.0
    t.read[1] + t.other[1]
end
function opaque(t)
    Base.inferencebarrier(fill!)(t.alias, 6.)
    t.read[1] + t.other[1]
end
function capture_view(t)
    a = t.alias
    () -> fill!(a, 0.)
end
function caught_alias(t)
    try
        throw(t.alias)
    catch a
        fill!(a, 0.)
    end
end
@noinline function recurse!(a, i)
    i > 0 && return forward!(a, i - 1)
    a[1] = 0.0
end
@noinline forward!(a, i) = recurse!(a, i)
function two_paths!(t)
    recurse!(t.read, length(t.read))
    forward!(t.other, length(t.other))
end
function multiply(t)
    mul!(t.out, t.A, t.x)
    sum(abs2, t.out)
end
function private_arrays(f, t)
    private = Base.IdSet{Any}()
    roots = Dict{Any,Any}(Core.Argument(2) => t)
    @test RK._worker_private_uses!(private, RK._ReadOnlyMemo(worker=true),
                                  Tuple{typeof(f),typeof(t)}, roots)
    private
end

@testset "shared reads lose to writes and escapes" begin
    read = ones(8)
    other = copy(read)
    t = (; read, alias=view(read, 2:4), other)
    for f in (mutate_alias, opaque, x -> x.alias, capture_view)
        private = private_arrays(f, t)
        @test read in private
        @test !(other in private)
    end
    # This closure captures the entire tuple and can expose both arrays.
    escaped = private_arrays(x -> () -> fill!(x.alias, 0.), t)
    @test read in escaped && other in escaped
    @test !RK._worker_private_uses!(Base.IdSet{Any}(), RK._ReadOnlyMemo(worker=true),
        Tuple{typeof(caught_alias),typeof(t)}, Dict{Any,Any}(Core.Argument(2) => t))
    # Each entry to the recursive cycle can reach the same write.
    recursive = private_arrays(two_paths!, t)
    @test read in recursive && other in recursive
    @test isempty(private_arrays(x -> sum(x.read), t))
    @test read == ones(8)
    for product in ((; A=ones(7, 3), out=ones(7), x=ones(3)),
                    (; A=ones(7, 3), out=ones(7, 2), x=ones(3, 2)))
        private = private_arrays(multiply, product)
        @test product.out in private
        @test !(product.A in private) && !(product.x in private)
    end

    # A reshape can have a distinct array header over exactly the same bytes.
    header = reshape(read, 2, 4)
    fixed = Base.IdSet{Any}((read, header, other))
    shared, aliases = RK._worker_buffers(fixed, Base.IdSet{Any}(), true)
    @test isempty(aliases)
    @test Base.mightalias(shared[read], shared[header])
    @test !Base.mightalias(shared[read], read)
    shared, aliases = RK._worker_buffers(fixed, Base.IdSet{Any}((header,)), true)
    @test !haskey(shared, read) && !haskey(shared, header) && haskey(shared, other)
    @test length(aliases) == 1
    @test_throws ArgumentError RK._worker_arrays!(Base.IdSet{Any}(), (; ptr=pointer(read)))
end

end
