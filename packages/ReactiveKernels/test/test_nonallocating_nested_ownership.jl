using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

module NestedOwnershipFixture
using ReactiveKernels
function total_groups(groups)
    total = 0.0
    for cells in groups, row in cells, x in row
        total += x
    end
    total
end
@kernel weighted(u, groups) = begin
    outer = plate(eachindex(groups)) do i
        rows = groups[i]
        plate(rows) do row
            u[i] .* row
        end
    end
    total = total_groups(outer)
end
end

no_nodes(ex) = ex isa Expr ? 1 + sum(no_nodes, ex.args; init=0) : 0
function no_bytes(k, u, groups)
    k(u, groups)
    k(u, groups)
    @allocated k(u, groups)
end

@testset "nested plate cells own their returned arrays" begin
    for matrix in (false, true)
        # Equal shapes with different values expose overwrites when the outer
        # cells share intermediate tables. Include empty inner and outer plates.
        groups = [[[1.0, 2.0], [3.0]], [[4.0, 5.0], [6.0]],
                  Vector{Float64}[], [Float64[]]]
        matrix && (groups = [[reshape(row, :, 1) for row in rows] for rows in groups])
        changed = [[row .+ 0.5 for row in rows] for rows in groups]
        u = [0.7, -0.3, 0.2, 0.4]
        original = deepcopy((u, groups, changed))
        spec = NestedOwnershipFixture.weighted
        outputs = prepare(spec; have=(:u, :groups), want=:outer)
        buffered = prepare_nonallocating(outputs, u, groups)
        result = buffered(u, groups)
        @test result == outputs(u, groups)
        @test result[1][1] !== result[2][1]
        @test result[1][1] !== groups[1][1]
        inner = result[1]
        leaf = result[1][1]
        for point in (u .+ 0.2, u), data in (changed, groups)
            @test buffered(point, data) == outputs(point, data)
            @test result[1] === inner
            @test result[1][1] === leaf
        end
        @test no_bytes(buffered, u, groups) == 0

        ordinary = prepare(spec; have=(:u, :groups), want=:total)
        k = prepare_nonallocating(ordinary, u, groups)
        backend = AutoEnzyme(mode=Enzyme.Reverse)
        ad = prepare_ad(k, backend, u, groups; active=:u)
        plain = prepare_ad(ordinary, backend, u, groups; active=:u)
        g, refg = similar(u), similar(u)
        for point in (u, u .+ 0.2, u), data in (groups, changed, groups[[2, 1]], groups[1:0])
            expected_gradient = zeros(length(u))
            for i in eachindex(data), row in data[i], x in row
                expected_gradient[i] += x
            end
            expected = sum(point .* expected_gradient)
            # The AD cache must also own its nested outputs independently of
            # the primal cache, including after a change in runtime extents.
            k(point .+ 0.1, data)
            value, _ = ad_value_and_gradient!(ad, g, point, data)
            refvalue, _ = ad_value_and_gradient!(plain, refg, point, data)
            @test value ≈ refvalue ≈ expected
            @test g ≈ refg ≈ expected_gradient
            @test k(point, data) ≈ expected
            @test no_bytes(k, point, data) == 0
        end
        @test (u, groups, changed) == original

        # Binding larger data must not expand the generated program or its
        # cell body. The two dimensions of repetition remain runtime loops.
        ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt)
        nested(k) = only(c[] for c in k.caches if c isa Base.RefValue &&
            c[] isa ext._NestedPlateCache)
        small = prepare_nonallocating(spec, u;
            have=(:u, :groups), want=:total, bound=(groups=groups[1:1],))
        large = prepare_nonallocating(spec, u;
            have=(:u, :groups), want=:total, bound=(groups=groups[1:2],))
        @test no_nodes(code_expr(small)) == no_nodes(code_expr(large))
        @test no_nodes(code_expr(nested(small).kernel)) ==
            no_nodes(code_expr(nested(large).kernel))
    end
end
