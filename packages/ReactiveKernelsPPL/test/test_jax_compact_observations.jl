module JAXCompactObservationTests

# An observation plate over per-subject rows runs in a padded module as one
# map over the observed entries (`_rk_padded_row_sums`), or, when data decide
# its branches, as one map per branch pattern (`_rk_ragged_lane_sum`): not as
# a nested map over a subjects-by-longest-row block. The models have the
# shapes of Bruno's QTcF terms, which lost both paths between RK 0.1.439 and
# 0.1.456 (snag measured-the-pin-9531a78f): a plate over another data
# column's indices (`eachindex(Vc)`), a scalar parameter in a dotted cell
# (`nu`), the authored-argument dtype checks a law call emits, a censored
# term whose data lower bound the plate gathers by its indices, and location
# and scale columns another plate computed over every subject, which the
# observation gathers by its selected rows.

using ReactiveKernels, ReactiveKernelsPPL, Test
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

const ROWS = (; x = [[1.0, -0.5], [0.3], [2.0], [0.25, 1.25, -0.5]],
                y = [[0.2, -0.1], [0.4], [0.3], [-0.1, 0.6, 0.1]],
                # At or below each response: a censored entry where equal.
                l = [[0.0, -0.1], [0.1], [-1.0], [-0.1, 0.0, 0.1]],
                g = [1, 2, 3, 4], N = 4)
const DATASETS = [
    ROWS,
    # an empty row, longer rows and another number of subjects
    (; x = [[0.5, 1.0, -1.5, 0.2], Float64[], [2.0], [0.25, 1.25], [0.1]],
       y = [[0.1, 0.4, -0.9, 0.3], Float64[], [1.1], [-0.3, 0.6], [0.2]],
       l = [[0.1, 0.0, -1.0, 0.3], Float64[], [0.0], [-0.3, 0.6], [0.0]],
       g = [1, 2, 3, 4, 5], N = 5),
    # an iterator shorter than the response: only its subjects are scored
    merge(ROWS, (; g = [1, 2, 3])),
]

# Student-t over another column's indices, a scalar `nu` in the dotted cell.
const STUDENT = quote
    a ~ Normal(0, 1)
    nu ~ Gamma(2, 5)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        loc = a .* x[i] .+ mu[i]
        y[i] .~ StudentT.(nu, loc, 1.0)
    end
end
# Student-t with a shared `nu` and a scale that differs by entry, so the law's
# support check, and the branch it guards, is per entry.
const ENTRY_SCALE_STUDENT = quote
    a ~ Normal(0, 1)
    nu ~ Gamma(2, 5)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        loc = a .* x[i] .+ mu[i]
        y[i] .~ StudentT.(nu, loc, s .* exp.(0.25 .* x[i]))
    end
end
# Student-t whose degrees of freedom are each subject's own number.
const ROW_DF_STUDENT = quote
    a ~ Normal(0, 1)
    nu ~ Gamma(2, 5)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        loc = a .* x[i] .+ mu[i]
        y[i] .~ StudentT.(nu * w[i], loc, 1.0)
    end
end
# Normal with a scalar scale over the response's own indices.
const SHARED_SCALE = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(y)
        loc = a .* x[i] .+ mu[i]
        y[i] .~ Normal.(loc, s)
    end
end
# Left-censored rows as a lowering hands them: location and scale are plate
# columns, the lower bound a data column, the upper bound the number `Inf`.
const CENSORED = :(begin
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        loc[i] = a .* x[i] .+ mu[i]
        sd[i] = s .* (1 .+ 0.1 .* x[i] .^ 2)
        y[i] .~ censored.(Normal.(loc[i], sd[i]), l[i], $(Inf))
    end
end)

# Natural scalar scale and named upper bound: lowering carries the scale
# and each subject's location as scalar columns beside the ragged data.
const CENSORED_ROW_SCALARS = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        loc = a .* x[i] .+ mu[i]
        y[i] .~ censored.(Normal.(loc, s), l[i], Inf)
    end
end

# Location and scale computed over every subject by an earlier plate and read
# by an observation plate over other indices, which gathers them by its
# selected rows (`loc[idx - 1]`).
const GATHERED_STUDENT = quote
    a ~ Normal(0, 1)
    nu ~ Gamma(2, 5)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(x)
        loc[i] = a .* x[i] .+ mu[i]
        sd[i] = s .* (1 .+ 0.1 .* x[i] .^ 2)
    end
    @plate for i in eachindex(g)
        y[i] .~ StudentT.(nu, loc[i], sd[i])
    end
end
# Rows computed by two plates (the second reads the first whole), copied by a
# plate over another column and gathered by the observation: the location's
# row layout is that of rows another plate computed, selected twice.
const CHAINED_STUDENT = quote
    a ~ Normal(0, 1)
    nu ~ Gamma(2, 5)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(x)
        e[i] = exp.(a .* x[i])
    end
    @plate for i in eachindex(x)
        m[i] = mu[i] .+ e[i] .+ 0.1 .* x[i]
    end
    @plate for i in eachindex(l)
        loc[i] = m[i]
        sd[i] = s .* (1 .+ 0.1 .* x[i] .^ 2)
    end
    @plate for i in eachindex(g)
        y[i] .~ StudentT.(nu, loc[i], sd[i])
    end
end
# Plate-body locals become private cell columns, each read by the next with
# its rows zipped to the plate's (`ppl_pv_`): the location's rows are those of
# a cell another cell computed from a third's.
const LOCAL_STUDENT = quote
    a ~ Normal(0, 1)
    nu ~ Gamma(2, 5)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(x)
        c = exp.(a .* x[i])
        m = mu[i] .+ c
        loc[i] = m .+ 0.1 .* x[i]
        sd[i] = s .* (1 .+ 0.1 .* x[i] .^ 2)
    end
    @plate for i in eachindex(g)
        y[i] .~ StudentT.(nu, loc[i], sd[i])
    end
end
# The same columns read at rows 2:N: the selector is not the identity.
const SHIFTED_NORMAL = quote
    a ~ Normal(0, 1)
    s ~ Gamma(2, 1)
    mu[1:N] .~ Normal.(0, 1)
    @plate for i in eachindex(x)
        loc[i] = a .* x[i] .+ mu[i]
        sd[i] = s .* (1 .+ 0.1 .* x[i] .^ 2)
    end
    @plate for i in 2:N
        y[i] .~ Normal.(loc[i], sd[i])
    end
end

bound(ast, data) = bind_data(lower_rkppl(ast, data; conditioned = (:y,)), data)

function check_against_native(ast, helper; datasets = DATASETS)
    for data in datasets
        plan = bound(ast, data)
        built = build_kernel(plan)
        src = jax_source(built, plan; plate_layout = :padded)
        @test occursin(" = " * helper * "(", src.text)
        # `prepare_data` computes every gathered data column.
        @test !occursin("no host translation", src.text)
        rk_jax_available() || continue
        query = prepare_query(built, plan, :sampler)
        n = length(coordinate_names(built.layout))
        for seed in 1:2
            u = 0.4 .* sin.((1:n) .* seed .+ 0.3)
            got = rk_jax_evaluate(src, "log_density", (u, jax_raw_data(plan, src)...);
                                  grad = :joint, prepare = :arguments)
            @test got.joint_value ≈ query(u) rtol = 1e-12
            @test got.grad ≈ rk_fd_gradient(query, u) rtol = 1e-6 atol = 1e-7
        end
    end
end

@testset "a scalar parameter and dtype checks keep the padded row sum" begin
    check_against_native(STUDENT, "_rk_padded_row_sums")
    check_against_native(SHARED_SCALE, "_rk_padded_row_sums")
    # `nu` is one number every subject shares. The row sum takes it whole,
    # not one copy per row, so Student t's normalizer of `nu` runs once per
    # call rather than once per entry.
    src = jax_source(build_kernel(bound(STUDENT, ROWS)), bound(STUDENT, ROWS);
                     plate_layout = :padded)
    call = only(l for l in split(src.text, '\n') if occursin(" = _rk_padded_row_sums(", l))
    @test occursin("\"shared\"", call)
    @test !occursin("\"row\"", call)
    # Under a per-entry scale the normalizer sits in a per-entry branch; it
    # reads `nu` itself, so it is computed once, outside that branch.
    check_against_native(ENTRY_SCALE_STUDENT, "_rk_padded_row_sums")
    entry_plan = bound(ENTRY_SCALE_STUDENT, ROWS)
    entry_src = jax_source(build_kernel(entry_plan), entry_plan; plate_layout = :padded)
    @test occursin("_rk_scalar_demand(", entry_src.text)
    # A subject's own number reaches each of its entries from its row's value.
    rows = [merge(data, (; w = 1.0 .+ 0.25 .* eachindex(data.g))) for data in DATASETS]
    check_against_native(ROW_DF_STUDENT, "_rk_padded_row_sums"; datasets = rows)
    row_plan = bound(ROW_DF_STUDENT, first(rows))
    row_src = jax_source(build_kernel(row_plan), row_plan; plate_layout = :padded)
    @test occursin("\"row\"", row_src.text)
end

@testset "a censored term over gathered data rows keeps its lanes" begin
    check_against_native(CENSORED, "_rk_ragged_lane_sum")
end

@testset "per-row scalar operands keep censored ragged lanes" begin
    check_against_native(CENSORED_ROW_SCALARS, "_rk_ragged_lane_sum")
end

@testset "columns gathered by the selected rows keep the padded row sum" begin
    check_against_native(GATHERED_STUDENT, "_rk_padded_row_sums")
    check_against_native(CHAINED_STUDENT, "_rk_padded_row_sums")
    check_against_native(LOCAL_STUDENT, "_rk_padded_row_sums")
    check_against_native(SHIFTED_NORMAL, "_rk_padded_row_sums")
    # The row sum reads each gathered column from its source through the
    # selector, so neither a padded gathered block nor its cotangent is built.
    for ast in (GATHERED_STUDENT, CHAINED_STUDENT, LOCAL_STUDENT, SHIFTED_NORMAL)
        plan = bound(ast, ROWS)
        src = jax_source(build_kernel(plan), plan; plate_layout = :padded)
        call = only(l for l in split(src.text, '\n') if occursin(" = _rk_padded_row_sums(", l))
        @test length(collect(eachmatch(r"\((loc|sd), _ppl_range_indices_\w+\)", call))) == 2
    end
end

end
