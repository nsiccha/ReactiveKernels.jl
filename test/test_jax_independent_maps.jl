module JAXIndependentMaps
using ReactiveKernels, Test
include("jax_python.jl")

@traceable function signed_map(table, a)
    y = fill(a, length(table))
    for i in 1:length(table)
        x = table[i]
        if x > 0
            y[i] = a / sqrt(x)
        elseif x < 0
            y[i] = -a / sqrt(-x)
        end
    end
    y
end

@traceable function signed_recurrence(table, a)
    y = fill(a, length(table))
    for i in 1:length(table)
        x = table[i]
        if x > 0
            y[i] = y[max(i-1, 1)] + a * x
        elseif x < 0
            y[i] = a * x
        end
    end
    y
end

@kernel function map_model(a::Float64, table::Vector{Float64})
    out = signed_map(table, a)
    total = sum(out)
    return total
end
@kernel function recurrence_model(a::Float64, table::Vector{Float64})
    out = signed_recurrence(table, a)
    total = sum(out)
    return total
end

@kernel function two_tables(a::Float64, first::Vector{Float64}, second::Vector{Float64})
    left = signed_map(first, a)
    right = signed_map(second, a)
    total = sum(left) - sum(right)
    return total
end

@testset "Independent stores partition prepared rows and retain their original order" begin
    have = (:a, :table)
    compile(k; want=:total, data=(:table,)) = jax_source(k; have, want, data)
    src = compile(map_model)
    @test occursin("_rk_sign_groups", string(src))
    @test !occursin("_rk_sign_groups", string(compile(recurrence_model)))
    @test !occursin("_rk_sign_groups", string(jax_source(map_model; have, want=:total)))
    @test string(compile(map_model; data=(table=[-2.,0.,1.],))) ==
          string(compile(map_model; data=(table=ones(47),)))
    if rk_jax_available()
        pair = jax_source(two_tables; have=(:a,:first,:second), want=:total, data=(:first,:second))
        p = rk_jax_evaluate(pair, :kernel, (2.0, [-4.,1.], [0.,4.,9.]); prepare=:arguments, grad=true)
        @test p.value ≈ 2 * (0.5 - (1 + 0.5 + 1/3))
        @test p.grad ≈ 0.5 - (1 + 0.5 + 1/3)
        result = compile(map_model; want=:out)
        f = prepare(map_model; have, want=:out)
        for table in ([-4.,0.,16.,-1.,4.], [9.,4.], [-4.,-1.], [0.,-0.,NaN], Float64[])
            value = rk_jax_evaluate(result, :kernel, (0.7,table); prepare=:arguments)
            @test value.value ≈ f(0.7,table)
            derivative = rk_jax_evaluate(src, :kernel, (0.7,table); prepare=:arguments, grad=true)
            @test derivative.grad ≈ sum(f(1.,table))
        end
    end
end

# The dispatcher calls a result adapter after the operation. Only a
# pass-through method leaves the comparison and its scalar prefix intact.
struct MapScope{M} end
@inline adapt_result(::MapScope, ::F, args::Tuple, value) where {F} = value
adapt_result(::MapScope{:invert}, f, args::Tuple, value::Bool) = !value
function dispatched(::Val{op}, scope::MapScope, args...) where {op}
    f = getglobal(Base, op)
    adapt_result(scope, f, args, f(args...))
end
@traceable function dispatched_map(table, a, scope)
    y = fill(a, length(table))
    for i in 1:length(table)
        x = table[i]
        p = dispatched(Val{:*}(), MapScope{:plain}(), x, a)
        if dispatched(Val{:>}(), scope, x, 0.0)
            y[i] = p + a
        elseif dispatched(Val{:<}(), MapScope{:plain}(), x, 0.0)
            y[i] = -p
        end
    end
    y
end
@kernel function dispatched_total(a::Float64, table::Vector{Float64})
    y = dispatched_map(table, a, MapScope{:plain}())
    total = sum(y)
    return total
end
@kernel function inverted_total(a::Float64, table::Vector{Float64})
    y = dispatched_map(table, a, MapScope{:invert}())
    total = sum(y)
    return total
end

@testset "A dispatcher's scalar result adapter preserves sign groups only when transparent" begin
    have = (:a, :table)
    src = jax_source(dispatched_total; have, want=:total, data=(:table,))
    other = jax_source(inverted_total; have, want=:total, data=(:table,))
    @test occursin("_rk_sign_groups", string(src))
    @test !occursin("_rk_sign_groups", string(other))
    @test string(jax_source(dispatched_total; have, want=:total, data=(table=[1., -2.],))) ==
          string(jax_source(dispatched_total; have, want=:total, data=(table=zeros(64),)))
    if rk_jax_available()
        native = prepare(dispatched_total; have, want=:total)
        for t in (Float64[], [3., -2., 0., -0., NaN], [1., 2.], [-3., -1.])
            r = rk_jax_evaluate(src, :kernel, (1.5, t); prepare=:arguments, grad=:joint)
            @test r.value == r.joint_value == native(1.5, t)
            # This map is linear in a, including the untouched slots.
            @test r.grad == native(1.0, t)
        end
        t = [2., -4., 0.]
        r = rk_jax_evaluate(other, :kernel, (1.5, t); prepare=:arguments, grad=:joint)
        @test r.joint_value == sum(dispatched_map(t, 1.5, MapScope{:invert}()))
        @test r.grad == sum(dispatched_map(t, 1.0, MapScope{:invert}()))
    end
end

@traceable function copy_corner(x, a)
    out = fill(a, size(x, 1), size(x, 2))
    for i in 1:size(x, 1)
        for j in 1:2
            out[i, j] = x[i, j]
        end
    end
    for i in 1:min(size(x, 1), size(x, 2))
        out[i, i] = 2.0
    end
    out
end

@kernel function corner_model(a::Float64, x::Matrix{Float64})
    out = copy_corner(x .* a, a)
    total = sum(out)
    return total
end

@kernel function guarded_corner(a::Float64, x::Matrix{Float64})
    total = a > 0 ? sum(copy_corner(x .* a, a)) : a
    return total
end

@testset "Aligned matrix stores preserve order, bounds, and gradients" begin
    have = (:a, :x)
    src = jax_source(corner_model; have, want = :total)
    @test occursin("BoundsError: block exceeds array dimensions", string(src))
    @test occursin(".at[:", string(src))
    x = [1.0 4.0 7.0; 0.5 2.0 -0.5]
    native = prepare(corner_model; have, want = :total)
    @test_throws BoundsError native(0.7, zeros(2, 1))
    if rk_jax_available()
        probe = rk_jax_evaluate(src, :kernel, (0.7, x); grad = true)
        @test probe.value ≈ native(0.7, x)
        @test probe.grad ≈ native(1.0, x) - native(0.0, x)
        @test_throws "BoundsError: block exceeds array dimensions" rk_jax_evaluate(
            src, :kernel, (0.7, zeros(2, 1)))
        skipped = jax_source(guarded_corner; have, want = :total)
        inactive = rk_jax_evaluate(skipped, :kernel, (-0.7, zeros(2, 1)); grad = true)
        @test inactive.value == -0.7
        @test inactive.grad == 1.0
    end
    @test native(0.7, zeros(0, 1)) == 0.0
end

# The store to (1,2) changes the value read through the reshape at (2,2).
@traceable function overlapping_copy(x)
    out = fill(x, 3, 2)
    out[3, 1] = 2x
    alias = reshape(out, 2, 3)
    for i in 1:2
        for j in 1:2
            out[i, j] = alias[i, j]
        end
    end
    out
end

@kernel function alias_sum(x::Float64)
    out = overlapping_copy(x)
    total = sum(out)
    return total
end

@traceable function overlapping_row(x)
    out = fill(x, 2, 3)
    out[1, 1] = 2x
    strip = vec(out)
    for j in 1:3
        out[2, j] = strip[j]
    end
    out
end

@kernel function alias_row_sum(x::Float64)
    out = overlapping_row(x)
    total = sum(out)
    return total
end

@testset "Overlapping reshape reads observe ordered writes" begin
    for (model, native) in ((alias_sum, overlapping_copy), (alias_row_sum, overlapping_row))
        src = jax_source(model; have=(:x,), want=:total)
        @test !occursin(".at[:", string(src))
        @test !occursin("jax.lax.dynamic_update_slice(", string(src))
        @test occursin("fori_loop(", string(src))
        if rk_jax_available()
            overlap = rk_jax_evaluate(src, :kernel, (1.0,); grad=true)
            @test overlap.value == sum(native(1.0)) == 9
            @test overlap.grad == 9
        end
    end
end

new_matrix(x, m, n) = fill(x, m, n)

@traceable function assemble(x, corner, strip)
    width = length(strip)
    n = size(corner, 1) + 1
    out = new_matrix(x, n, width)
    if x > 0
        for i in 1:size(corner, 1)
            for j in 1:width
                out[i, j] = corner[i, j]
            end
        end
        for j in 1:width
            out[n, j] = strip[j]
        end
    end
    out
end

@kernel function assembled_sum(x::Float64, corner::Matrix{Float64}, strip::Vector{Float64})
    out = assemble(x, x .* corner, x .* strip)
    total = sum(out)
    return total
end

checked_entry(x) = x < 0 ? throw(DomainError(x, "negative entry")) : x

@traceable function copy_strip(x, row, strip)
    out = fill(x, 2, length(strip))
    if x > 0
        for j in 1:length(strip)
            out[row, j] = strip[j]
        end
    else
        for j in 1:length(strip)
            out[1, j] = checked_entry(strip[j])
        end
    end
    out
end

@kernel function strip_sum(x::Float64, row::Int, strip::Vector{Float64})
    out = copy_strip(x, row, strip)
    total = sum(out)
    return total
end

@testset "Only privately constructed matrices take block and row copies" begin
    have = (:x, :corner, :strip)
    src = jax_source(assembled_sum; have, want=:total)
    native = prepare(assembled_sum; have, want=:total)
    @test occursin(".at[:", string(src))
    @test occursin("jax.lax.dynamic_update_slice(", string(src))
    checked = jax_source(strip_sum; have=(:x, :row, :strip), want=:total)
    @test count("jax.lax.dynamic_update_slice(", string(checked)) == 1
    @test occursin("fori_loop(", string(checked))
    if rk_jax_available()
        for (rows, width, scale) in ((2, 3, 0.75), (7, 2, 1.25), (0, 2, 1.), (3, 0, 1.), (2, 4, -1.))
            corner = reshape(Float64.(1:rows*width), rows, width)
            strip = Float64.(1:width)
            probe = rk_jax_evaluate(src, :kernel, (scale, corner, strip); grad=true)
            @test probe.value ≈ native(scale, corner, strip)
            @test probe.grad ≈ (scale > 0 ? sum(corner) + sum(strip) : (rows + 1) * width)
        end
        narrow, strip = ones(2, 1), ones(3)
        @test_throws BoundsError native(1., narrow, strip)
        @test_throws "BoundsError" rk_jax_evaluate(src, :kernel, (1., narrow, strip))
        @test rk_jax_evaluate(src, :kernel, (-1., narrow, strip)).value == native(-1., narrow, strip)
        for args in ((1., 2, [-3.]), (-1., 3, [3.]), (1., 3, Float64[]))
            @test rk_jax_evaluate(checked, :kernel, args).value == sum(copy_strip(args...))
        end
        @test_throws BoundsError copy_strip(1., 0, [3.])
        @test_throws "BoundsError" rk_jax_evaluate(checked, :kernel, (1., 0, [3.]))
        @test_throws "negative entry" copy_strip(-1., 3, [-3.])
        @test_throws "negative entry" rk_jax_evaluate(checked, :kernel, (-1., 3, [-3.]))
    end
end

@traceable function copy_window(x, offset, strip)
    out = fill(x, length(strip) + 2)
    if x > 0
        for i in 1:length(strip)
            out[offset + i] = strip[i]
        end
    end
    out
end

@kernel function window_sum(x::Float64, offset::Int, strip::Vector{Float64})
    out = copy_window(x, offset, x .* strip)
    total = sum(out)
    return total
end

@traceable function shifted_self_copy(x, n)
    out = fill(x, n)
    out[1] = 2x
    for i in 1:n-1
        out[1 + i] = out[i]
    end
    out
end

@kernel function shifted_sum(x::Float64, strip::Vector{Float64})
    out = shifted_self_copy(x, length(strip))
    total = sum(out)
    return total
end

@traceable function checked_copy_index(offset, i)
    offset < 0 && throw(DomainError(offset, "negative copy offset"))
    offset + i
end

@traceable function checked_window(x, offset, strip)
    out = fill(x, length(strip))
    for i in 1:length(strip)
        out[checked_copy_index(offset, i)] = strip[i]
    end
    out
end

@kernel function checked_window_sum(x::Float64, offset::Int, strip::Vector{Float64})
    out = checked_window(x, offset, strip)
    total = sum(out)
    return total
end

@testset "Offset copies preserve bounds and read overlapping stores in order" begin
    have = (:x, :offset, :strip)
    src = jax_source(window_sum; have, want=:total)
    native = prepare(window_sum; have, want=:total)
    @test occursin("jax.lax.dynamic_update_slice(", string(src))
    overlap = jax_source(shifted_sum; have=(:x, :strip), want=:total)
    @test !occursin("jax.lax.dynamic_update_slice(", string(overlap))
    checked = jax_source(checked_window_sum; have, want=:total)
    @test !occursin("jax.lax.dynamic_update_slice(", string(checked))
    if rk_jax_available()
        for (x, at, strip) in ((0.75, 0, [3.0]), (0.75, 2, collect(1.0:17)),
                               (0.75, -9, Float64[]), (-1.5, 99, [2.0]))
            result = rk_jax_evaluate(src, :kernel, (x, at, strip); grad=true)
            @test result.value ≈ native(x, at, strip)
            @test result.grad ≈ native(x, at, strip) / x
        end
        for at in (-1, 3)
            @test_throws BoundsError native(1.0, at, [1.0, 2.0])
            @test_throws "BoundsError" rk_jax_evaluate(src, :kernel, (1.0, at, [1.0, 2.0]))
        end
        result = rk_jax_evaluate(overlap, :kernel, (0.5, ones(5)); grad=true)
        @test result.value == sum(shifted_self_copy(0.5, 5)) == 5
        @test result.grad == 10
        @test rk_jax_evaluate(checked, :kernel, (1., -1, Float64[])).value == 0
        @test_throws "negative copy offset" rk_jax_evaluate(checked, :kernel, (1., -1, [1.]))
    end
end

@traceable function consumed_row(a, x, row)
    out = zeros(size(x, 2))
    for i in 1:size(x, 2)
        out[i] = x[row, i]
    end
    sum(abs2, out .* a)
end

@traceable function consumed_column(a, x, column)
    out = zeros(size(x, 1))
    for i in 1:size(x, 1)
        out[i] = x[i, column]
    end
    sum(abs2, out .* a)
end

@traceable function first_row(a, x)
    out = zeros(size(x, 2))
    if size(x, 1) >= 1
        for i in 1:size(x, 2)
            out[i] = x[1, i]
        end
    end
    sum(abs2, out .* a)
end

# The sampler builds each vector inside a chain loop and consumes it before
# the next chain. Only that inner, independent copy should disappear.
@traceable function consumed_rows(a, x)
    total = 0.0
    for row in 1:size(x, 1)
        out = zeros(size(x, 2))
        for i in 1:size(x, 2)
            out[i] = x[row, i]
        end
        total += sum(abs2, out .* a)
    end
    total
end

@traceable function aliased_row(a, n)
    out = fill(a, n)
    source = reshape(out, 1, n)
    for i in 1:n
        out[i] = source[1, i]
    end
    sum(out)
end

@kernel function row_energy(a::Float64, x::Matrix{Float64}, row::Int)
    total = consumed_row(a, x, row)
    return total
end
@kernel function column_energy(a::Float64, x::Matrix{Float64}, row::Int)
    total = consumed_column(a, x, row)
    return total
end
@kernel function rows_energy(a::Float64, x::Matrix{Float64})
    total = consumed_rows(a, x)
    return total
end
@kernel function skipped_row(a::Float64, x::Matrix{Float64}, row::Int)
    total = a > 0 ? consumed_row(a, x, row) : a
    return total
end
@kernel function aliased_row_sum(a::Float64, x::Vector{Float64})
    total = aliased_row(a, length(x))
    return total
end
@kernel function first_row_energy(a::Float64, x::Matrix{Float64})
    total = first_row(a, x)
    return total
end
@kernel function ragged_matrix_energy(a::Float64, matrices::Vector{Matrix{Float64}})
    values = plate(matrices) do x
        first_row(a, x)
    end
    total = sum(values)
    return total
end

@testset "Matrix rows and columns copied into fresh consumed vectors" begin
    have = (:a, :x, :row)
    row = jax_source(row_energy; have, want=:total)
    column = jax_source(column_energy; have, want=:total)
    rows = jax_source(rows_energy; have=(:a, :x), want=:total)
    skipped = jax_source(skipped_row; have, want=:total)
    alias = jax_source(aliased_row_sum; have=(:a, :x), want=:total)
    guarded = jax_source(first_row_energy; have=(:a, :x), want=:total)
    ragged = jax_source(ragged_matrix_energy; have=(:a, :matrices), want=:total, data=(:matrices,))
    for src in (row, column)
        @test occursin("BoundsError: copy source index", string(src))
        @test !occursin("jax.lax.fori_loop(", string(src))
    end
    @test count("jax.lax.fori_loop(", string(rows)) == 1
    @test occursin("jax.lax.fori_loop(", string(alias))
    @test !occursin("BoundsError: copy source index", string(alias))
    @test !occursin("jax.lax.fori_loop(", string(guarded))
    @test !occursin("BoundsError: copy source index", string(ragged))
    for shape in ((2, 3), (4, 2075))
        x = reshape(sin.(1:prod(shape)), shape)
        @test consumed_rows(0.7, x) ≈ 0.7^2 * sum(abs2, x)
        @test string(jax_source(row_energy; have, want=:total, data=(x=x,))) ==
              string(jax_source(row_energy; have, want=:total, data=(x=ones(1, 1),)))
    end
    if rk_jax_available()
        for (src, native, x, index) in (
            (row, consumed_row, [1.0 2.0 3.0; -2.0 4.0 1.0], 2),
            (column, consumed_column, [1.0 2.0 3.0; -2.0 4.0 1.0], 3),
            (row, consumed_row, zeros(0, 0), -7),
            (column, consumed_column, zeros(0, 0), 9))
            r = rk_jax_evaluate(src, :kernel, (0.7, x, index); grad=true)
            @test r.value ≈ native(0.7, x, index)
            @test r.grad ≈ 2 * native(1.0, x, index) * 0.7
        end
        r = rk_jax_evaluate(rows, :kernel, (0.7, [1.0 2.0; 3.0 4.0]); grad=true)
        @test r.value ≈ 0.7^2 * 30
        @test r.grad ≈ 2 * 0.7 * 30
        for (src, native, x, index) in (
            (row, consumed_row, ones(2, 3), 0),
            (row, consumed_row, ones(2, 3), 3),
            (row, consumed_row, zeros(0, 3), 1),
            (column, consumed_column, zeros(2, 0), 1))
            @test_throws BoundsError native(0.7, x, index)
            @test_throws "BoundsError" rk_jax_evaluate(src, :kernel, (0.7, x, index))
        end
        r = rk_jax_evaluate(skipped, :kernel, (-0.7, zeros(0, 3), 99); grad=true)
        @test r.value == -0.7
        @test r.grad == 1.0
        r = rk_jax_evaluate(alias, :kernel, (0.7, ones(3)); grad=true)
        @test r.value ≈ 2.1
        @test r.grad == 3
        for x in (ones(2, 3), zeros(0, 3))
            r = rk_jax_evaluate(guarded, :kernel, (0.7, x); grad=true)
            @test r.value ≈ first_row(0.7, x)
            @test r.grad ≈ 1.4 * first_row(1.0, x)
        end
        for matrices in ([ones(2, 3), fill(2.0, 1, 3)], Matrix{Float64}[])
            r = rk_jax_evaluate(ragged, :kernel, (0.7, matrices); prepare=:arguments, grad=true)
            expected = sum(x -> first_row(1.0, x), matrices; init=0.0)
            @test r.value ≈ 0.7^2 * expected
            @test r.grad ≈ 1.4 * expected
        end
    end
end
end
