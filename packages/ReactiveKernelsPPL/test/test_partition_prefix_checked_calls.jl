module PartitionPrefixCheckedCallTests
using ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme, Test
using DifferentiationInterface: AutoEnzyme

# `sigma_t` is read only by the observations `t`, which partition 3 has none
# of. The strict partition therefore keeps its transform in the residual as a
# one-row plate, and that transform is an authored call with a checked
# argument. The conditional plan of a shared-prefix sampler renumbers the
# residual's recipes; its producer map must follow them, or ordering the
# checked call fails with "authored call argument dependencies are cyclic"
# (BRM's minibatch SVI of a panel with district-year totals, todo 1rr38pb).
const MODEL = quote
    sigma ~ Exponential(1)
    sigma_t ~ Exponential(1)
    a ~ Normal(0, 1)
    Z[levels(group)] .~ Normal.(0, 1)
    y .~ Normal.(a .+ Z[group], sigma)
    @plate for i in eachindex(tw)
        tscale[i] = sigma_t * tw[i]
    end
    t .~ Normal.(Z[tgroup], tscale)
end

const BACKEND = AutoEnzyme(; mode=Enzyme.Reverse)
const GROUP = Int[g for (g, n) in enumerate((2, 3, 4, 5, 2, 3)) for _ in 1:n]
const TGROUP = [1, 2, 2, 3, 4]
const DATA = (; group=GROUP, subject=cld.(GROUP, 2), y=cos.(eachindex(GROUP)),
    tgroup=TGROUP, tsubject=cld.(TGROUP, 2), tw=[1.0, 1.5, 0.5, 2.0, 1.2], t=sin.(1:5))
const BY = (; y=:subject, t=:tsubject)

positions(layout, name) = let e = only(e for e in layout.entries if e.name === name)
    collect(e.offset:(e.offset + e.size - 1))
end

# The likelihood of one subject's observations, written out.
function reference(layout, u, label)
    sigma, sigma_t = exp(only(u[positions(layout, :sigma)])), exp(only(u[positions(layout, :sigma_t)]))
    a, Z = only(u[positions(layout, :a)]), u[positions(layout, :Z)]
    sum(logpdf(Normal(a + Z[DATA.group[i]], sigma), DATA.y[i])
        for i in eachindex(DATA.y) if DATA.subject[i] == label; init=0.0) +
    sum(logpdf(Normal(Z[DATA.tgroup[j]], sigma_t * DATA.tw[j]), DATA.t[j])
        for j in eachindex(DATA.t) if DATA.tsubject[j] == label; init=0.0)
end

function central_gradient(f, u; h=1e-6)
    map(eachindex(u)) do k
        e = zero(u); e[k] = h
        (f(u .+ e) - f(u .- e)) / 2h
    end
end

@testset "a shared-prefix sampler orders a checked call in its conditional residual" begin
    plan = lower_rkppl(MODEL, DATA; conditioned=(:y, :t), mod=@__MODULE__)
    bound = bind_data(plan, DATA)
    built = build_kernel(bound)
    layout = built.layout
    values = (; sigma=0.8, sigma_t=1.3, a=0.2, Z=[0.3, -0.4, 0.1, 0.5, -0.2, 0.25])
    u0 = unconstrain(layout, values)
    # The written-out reference reads the same coordinates as the layout.
    @test exp(only(u0[positions(layout, :sigma_t)])) ≈ values.sigma_t
    @test u0[positions(layout, :Z)] ≈ values.Z
    local_positions = positions(layout, :Z)
    for compact in (true, false)
        sampler = prepare_partition_sampler(built, bound, (:y, :t), u0; by=BY,
            backend=BACKEND, compact, partitioned=(:Z => [1, 1, 2, 2, 3, 3],))
        @test sampler.prefix !== nothing
        for label in (1, 3, 2), change in (0.0, 0.15)
            point = copy(u0)
            point[local_positions] .+= change .* (1:length(local_positions))
            footprint = partition_footprint(sampler, label)
            gradient = zeros(compact ? length(footprint) : length(point))
            value, _ = partition_value_and_gradient!(sampler, gradient, point, label)
            @test value ≈ reference(layout, point, label)
            expected = central_gradient(v -> reference(layout, v, label), point)
            @test gradient ≈ (compact ? expected[footprint] : expected) atol = 1e-7
            local_footprint = partition_footprint(sampler, label; shared=false)
            local_gradient = zeros(compact ? length(local_footprint) : length(point))
            local_value, _ = partition_value_and_gradient!(sampler, local_gradient,
                point, label; shared=false)
            @test local_value ≈ value
            @test (compact ? local_gradient : local_gradient[local_footprint]) ≈
                expected[local_footprint] atol = 1e-7
        end
    end
end

# Without `partitioned`, `locality = :warn` computes `sigma_t`'s transform inside
# the region of the partitions that read it. Its argument check (`sigma_t.u`)
# runs there too: emitted before that region, it read a name the body had not
# bound, and the whole-partition query and sampler threw `UndefVarError:
# sigma_t.u not defined` (todo 1ktnl1p; fixed by c705d05f2, snag
# partition-footpr-0dfffb55). The model is built twice, so the second build is
# served from the cached one while the first is alive.
@testset "a whole-partition query and sampler check a transform inside its region" begin
    builds = map(1:2) do _
        plan = lower_rkppl(MODEL, DATA; conditioned=(:y, :t), mod=@__MODULE__)
        bound = bind_data(plan, DATA)
        bound, build_kernel(bound)
    end
    for (bound, built) in builds
        layout = built.layout
        u0 = unconstrain(layout, (; sigma=0.8, sigma_t=1.3, a=0.2, Z=[0.3, -0.4, 0.1, 0.5, -0.2, 0.25]))
        point = copy(u0)
        point[positions(layout, :Z)] .+= 0.15 .* (1:6)
        query = prepare_partition(built, bound, (:y, :t); by=BY, locality=:warn)
        for label in (1, 2, 3)
            @test query(point, label) ≈ reference(layout, point, label)
        end
        for compact in (true, false)
            sampler = prepare_partition_sampler(built, bound, (:y, :t), u0; by=BY,
                backend=BACKEND, compact, locality=:warn)
            for label in (1, 3, 2)
                footprint = partition_footprint(sampler, label)
                gradient = zeros(compact ? length(footprint) : length(point))
                value, _ = partition_value_and_gradient!(sampler, gradient, point, label)
                @test value ≈ reference(layout, point, label)
                expected = central_gradient(v -> reference(layout, v, label), point)
                @test gradient ≈ (compact ? expected[footprint] : expected) atol = 1e-7
            end
        end
    end
end

end
