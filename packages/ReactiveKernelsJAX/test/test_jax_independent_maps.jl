module JAXIndependentMaps
import ReactiveKernelsJAX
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

# The same allocation through helpers that Julia lowers differently, and that
# differ between Julia versions too. One takes its arguments in another order.
@inline inline_matrix(x, m, n) = fill(x, m, n)
named_matrix(x, m, n) = Base.fill(x, m, n)
turned_matrix(n, m, x) = fill(x, m, n)
# These hand out a matrix that others hold as well.
const HELD_MATRIX = zeros(2, 3)
held_matrix(x, m, n) = HELD_MATRIX
passed_matrix(A) = A
for (name, make) in ((:inline_strip, :(inline_matrix(x, 2, length(strip)))),
                     (:named_strip, :(named_matrix(x, 2, length(strip)))),
                     (:turned_strip, :(turned_matrix(length(strip), 2, x))))
    @eval @traceable function $name(x, strip)
        out = $make
        for j in 1:length(strip)
            out[2, j] = strip[j]
        end
        out
    end
end
@kernel function helper_strips(x::Float64, strip::Vector{Float64})
    inlined = sum(inline_strip(x, strip))
    named = sum(named_strip(x, strip))
    turned = sum(turned_strip(x, strip))
    return inlined, named, turned
end

@testset "A helper that only allocates counts as the allocation" begin
    have = (:x, :strip)
    for want in (:inlined, :named, :turned)
        src = jax_source(helper_strips; have, want)
        @test occursin("jax.lax.dynamic_update_slice(", string(src))
        @test !occursin("fori_loop(", string(src))
        rk_jax_available() || continue
        native = prepare(helper_strips; have, want)
        for strip in (Float64[], [0.5], [1., -2., 4.])
            r = rk_jax_evaluate(src, :kernel, (1.5, strip); grad=true)
            @test r.value == native(1.5, strip)
            @test r.grad == length(strip)
        end
    end
    step(f) = ReactiveKernelsJAX._jax_lowered_step(only(code_lowered(f)))
    for f in (new_matrix, inline_matrix, named_matrix)
        allocate, operands... = step(f).args
        @test getglobal(allocate.mod, allocate.name) === fill
        @test operands == Core.SlotNumber.(2:4)
    end
    @test !Meta.isexpr(step(held_matrix), :call)
    @test step(passed_matrix) === Core.SlotNumber(2)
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

# Helpers with a method for a `Mark` that writes its second argument.
module TwoMethods
using ReactiveKernels
struct Mark end
@traceable total(f, x) = sum(f, x)
@traceable total(::Mark, x, y) = (x[1] += y; y)
@traceable scaled(f, x; by = 1.0) = by * sum(f, x)
@traceable scaled(::Mark, x, y; by = 1.0) = (x[1] += by * y; y)
@traceable shifted(f, x, c = 1.0; by = 1.0) = by * sum(f, x) + c
@traceable shifted(::Mark, x, c = 1.0; by = 1.0) = (x[1] += by * c; c)
@traceable joined(f, x, rest...) = sum(f, x) + length(rest)
@traceable joined(::Mark, x, rest...) = (x[1] += rest[1]; rest[2])
@traceable scale_first!(f, w) = (w[1] = f(w[1]); w[1])
end

# Loops whose steps are independent, and whose length is an array's. Each
# writes its own entries of fresh arrays and reads none of them.
module IndependentSteps
using ReactiveKernels
using ..TwoMethods: joined, scaled, shifted, total
using ReactiveKernels: random_fold, random_normal, random_uniform, random_bool
@traceable function squares(a, x)
    n = length(x)
    out = zeros(n)
    for i in 1:n
        out[i] = a * x[i]^2
    end
    out
end
@traceable function some_entries(a, x)
    out = fill(a, length(x))
    for i in eachindex(out)
        x[i] > 0 || continue
        out[i] = a * log(x[i])
    end
    out
end
@traceable function numbered_entries(a, x)
    out = similar(x)
    @inbounds for (i, v) in enumerate(x)
        out[i] = a * v + i
    end
    out
end
@traceable function flags(a, x)
    above = fill(false, length(x))
    counts = zeros(Int, length(x))
    for i in 1:length(x)
        above[i] = a * x[i] > 0.5
        counts[i] = i + above_one(x[i])
    end
    a .* above .+ counts
end
above_one(v) = v > 1 ? 1 : 0
@traceable function halving(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        r = abs(x[i])
        s = a
        while r > 0.25
            s = s + a * r
            r = r / 2
        end
        out[i] = s
    end
    out
end
@traceable function table(a, x)
    out = Matrix{Float64}(undef, length(x), 3)
    for i in 1:size(out, 1), k in 1:3
        out[i, k] = a * x[i] * k
    end
    vec(sum(out; dims = 2))
end
@traceable function work_columns(a, x)
    out = zeros(2, length(x))
    for j in 1:length(x)
        work = zeros(length(x))
        for i in 1:length(x)
            work[i] = a * x[i] * x[j]
        end
        out[1, j] = sum(work)
        out[2, j] = a
    end
    out[1, :] .+ out[2, :]
end
@traceable function whole_columns(a, x)
    out = zeros(3, length(x))
    for j in 1:length(x)
        out[:, j] = [a, x[j], a * x[j]]
    end
    vec(sum(out; dims = 1))
end
@traceable function inner_functions(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = sum(v -> a * v * x[i], x) + sum(a * x[k] for k in 1:length(x))
    end
    out
end
# A second method of each helper, for a `Mark`, writes the second argument. These
# calls cannot select it: they pass a function, or another number of arguments.
@traceable function two_methods(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = total(v -> a * v * x[i], x)
    end
    out
end
@traceable function two_methods_keyword(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = scaled(v -> a * v * x[i], x; by = 2.0)
    end
    out
end
@traceable function two_methods_default(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = shifted(v -> a * v * x[i], x)
    end
    out
end
@traceable function two_methods_trailing(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = joined(v -> a * v * x[i], x)
    end
    out
end
# The array layout of a sampler's random draws: an outer loop over the last
# index, an inner loop over the first for each array.
@traceable function draws(a, x)
    n, m = length(x), 3
    normals = zeros(m, n)
    signs = fill(false, m, n)
    uniforms = zeros(m + 1, n)
    for j in 1:n
        key = random_fold(7, j)
        for i in 1:m
            normals[i, j] = a * random_normal(key, i - 1)
            signs[i, j] = random_bool(key, i + 10)
        end
        for i in 1:(m + 1)
            uniforms[i, j] = x[j] * random_uniform(key, i + 20)
        end
    end
    vec(sum(normals .* signs; dims = 1)) .+ vec(sum(uniforms; dims = 1))
end
end

# Loops whose steps depend on each other, or that a map would not reproduce.
module OrderedSteps
using ReactiveKernels
using ..TwoMethods: Mark, joined, scale_first!, scaled, shifted, total
@traceable function reads_output(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = a * x[i] + out[max(i - 1, 1)]
    end
    out
end
@traceable function shares_storage(a, x)
    out = zeros(length(x))
    view_of = vec(out)
    for i in 1:length(x)
        out[i] = a * x[i] + view_of[1]
    end
    out
end
@traceable function running_total(a, x)
    out = zeros(length(x))
    s = 0.0
    for i in 1:length(x)
        s += a * x[i]
        out[i] = s
    end
    out
end
# Here each call selects the method that writes `w`.
@traceable function writes_through_method(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        out[i] = total(Mark(), w, a * x[i]) + w[1]
    end
    out
end
@traceable function writes_through_keyword(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        out[i] = scaled(Mark(), w, a * x[i]; by = 2.0) + w[1]
    end
    out
end
@traceable function writes_through_default(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        out[i] = a * x[i] * shifted(Mark(), w) + a * w[1]
    end
    out
end
@traceable function writes_through_trailing(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        out[i] = joined(Mark(), w, a * x[i], 1.0) + w[1]
    end
    out
end
# One step calls both methods. The loop carries `w`, not `x`, whichever comes first.
@traceable function reads_then_writes(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        r = total(v -> a * v * x[i], x)
        out[i] = r + total(Mark(), w, a * x[i]) + w[1]
    end
    out
end
@traceable function writes_then_reads(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        r = total(Mark(), w, a * x[i]) + w[1]
        out[i] = r + total(v -> a * v * x[i], x)
    end
    out
end
# A `do` block passes its function first, so the helper writes its second argument.
@traceable function writes_through_do(a, x)
    out = zeros(length(x))
    w = copy(x)
    for i in 1:length(x)
        s = scale_first!(w) do v
            v + a * x[i]
        end
        out[i] = s
    end
    out
end
@traceable function leaves_early(a, x)
    out = zeros(length(x))
    for i in 1:length(x)
        x[i] < 0 && break
        out[i] = a * x[i]
    end
    out
end
@traceable function fills!(out, a, x)
    for i in 1:length(x)
        out[i] = a * x[i]
    end
    out
end
@traceable function writes_argument(a, x)
    out = zeros(length(x))
    fills!(out, a, x)
    out
end
@traceable function linear_index(a, x)
    out = zeros(length(x), 2)
    for i in 1:length(x)
        out[i] = a * x[i]
    end
    vec(sum(out; dims = 2))
end
@traceable function two_positions(a, x)
    out = zeros(length(x), length(x))
    for i in 1:length(x)
        out[i, 1] = a * x[i]
        out[1, i] = a + x[i]
    end
    vec(sum(out; dims = 1))
end
end

# Steps that can fail two different checks.
module CheckedSteps
using ReactiveKernels
@traceable function roots_and_logs(x, y)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = sqrt(x[i]) + log(y[i])
    end
    out
end
@traceable function root_columns(x, y)
    out = zeros(length(y), length(x))
    for j in 1:length(x)
        for i in 1:length(y)
            out[i, j] = sqrt(x[j] + i) + log(y[i] + j)
        end
    end
    out
end
@traceable function scaled_roots(x, y)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = sqrt(x[i]) * y[i]
    end
    out
end
@traceable function guarded(x, y)
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = x[i] > 5 ? sqrt(y[i]) + log(y[i] + 1) : x[i]
    end
    out
end
end

@kernel function independent_steps(a::Float64, x::Vector{Float64})
    squares = sum(IndependentSteps.squares(a, x))
    some_entries = sum(IndependentSteps.some_entries(a, x))
    numbered_entries = sum(IndependentSteps.numbered_entries(a, x))
    flags = sum(IndependentSteps.flags(a, x))
    halving = sum(IndependentSteps.halving(a, x))
    table = sum(IndependentSteps.table(a, x))
    work_columns = sum(IndependentSteps.work_columns(a, x))
    whole_columns = sum(IndependentSteps.whole_columns(a, x))
    inner_functions = sum(IndependentSteps.inner_functions(a, x))
    two_methods = sum(IndependentSteps.two_methods(a, x))
    two_methods_keyword = sum(IndependentSteps.two_methods_keyword(a, x))
    two_methods_default = sum(IndependentSteps.two_methods_default(a, x))
    two_methods_trailing = sum(IndependentSteps.two_methods_trailing(a, x))
    draws = sum(IndependentSteps.draws(a, x))
    return squares, some_entries, numbered_entries, flags, halving, table, work_columns, whole_columns, inner_functions, two_methods, two_methods_keyword, two_methods_default, two_methods_trailing, draws
end
@kernel function ordered_steps(a::Float64, x::Vector{Float64})
    reads_output = sum(OrderedSteps.reads_output(a, x))
    shares_storage = sum(OrderedSteps.shares_storage(a, x))
    running_total = sum(OrderedSteps.running_total(a, x))
    leaves_early = sum(OrderedSteps.leaves_early(a, x))
    writes_argument = sum(OrderedSteps.writes_argument(a, x))
    two_positions = sum(OrderedSteps.two_positions(a, x))
    writes_through_method = sum(OrderedSteps.writes_through_method(a, x))
    writes_through_do = sum(OrderedSteps.writes_through_do(a, x))
    writes_through_keyword = sum(OrderedSteps.writes_through_keyword(a, x))
    writes_through_default = sum(OrderedSteps.writes_through_default(a, x))
    writes_through_trailing = sum(OrderedSteps.writes_through_trailing(a, x))
    reads_then_writes = sum(OrderedSteps.reads_then_writes(a, x))
    writes_then_reads = sum(OrderedSteps.writes_then_reads(a, x))
    return reads_output, shares_storage, running_total, leaves_early, writes_argument, two_positions, writes_through_method, writes_through_do,
           writes_through_keyword, writes_through_default, writes_through_trailing, reads_then_writes, writes_then_reads
end
@kernel function linear_index_total(a::Float64, x::Vector{Float64})
    total = sum(OrderedSteps.linear_index(a, x))
    return total
end
@kernel function checked_steps(x::Vector{Float64}, y::Vector{Float64})
    roots_and_logs = sum(CheckedSteps.roots_and_logs(x, y))
    root_columns = sum(CheckedSteps.root_columns(x, y))
    scaled_roots = sum(CheckedSteps.scaled_roots(x, y))
    guarded = sum(CheckedSteps.guarded(x, y))
    return roots_and_logs, root_columns, scaled_roots, guarded
end

const STEP_NAMES = (
    independent = (:squares, :some_entries, :numbered_entries, :flags, :halving, :table, :work_columns, :whole_columns,
                   :inner_functions, :two_methods, :two_methods_keyword, :two_methods_default, :two_methods_trailing, :draws),
    ordered = (:reads_output, :shares_storage, :running_total, :leaves_early, :writes_argument, :two_positions,
               :writes_through_method, :writes_through_do, :writes_through_keyword, :writes_through_default,
               :writes_through_trailing, :reads_then_writes, :writes_then_reads))
const STEP_DATA = (Float64[], [0.7], [0.4, -1.3, 2.5], collect(range(-1.0, 2.6; length = 11)))

# Run `code` in one Python process beside the modules `sources`, and return
# what it prints. JAX also logs each failed check to the standard error.
function run_beside(code; sources...)
    mktempdir() do dir
        foreach(((name, src),) -> write(joinpath(dir, "$name.py"), string(src)), pairs(sources))
        write(joinpath(dir, "check.py"), code)
        errors = joinpath(dir, "stderr.txt")
        try
            read(pipeline(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir); stderr = errors), String)
        catch e
            e isa ProcessFailedException || rethrow()
            error("the Python check failed:\n", join(last(readlines(errors), 12), "\n"))
        end
    end
end

@testset "Independent steps of a known number run side by side" begin
    have = (:a, :x)
    loops(text) = count("fori_loop(", text) + count("_rk_while_fori(", text)
    for name in STEP_NAMES.independent
        text = string(jax_source(independent_steps; have, want = name))
        @test loops(text) == 0
        @test occursin("_rk_mapped_rows(", text)
        # On a CPU steps with a loop of their own run one after another.
        @test occursin("jax.default_backend() == \"cpu\")", text) ==
              (name in (:halving, :table, :work_columns, :draws))
        # A bound length does not change the module.
        @test allequal(string(jax_source(independent_steps; have, want = name, data = (; x))) for x in STEP_DATA)
    end
    for name in STEP_NAMES.ordered
        text = string(jax_source(ordered_steps; have, want = name))
        @test !occursin("_rk_mapped_rows(", text)
        # Of the arrays, only the one that the selected method writes is carried.
        name in (:reads_then_writes, :writes_then_reads) && @test occursin(r"^ +\(w\w*,\) = state$"m, text)
    end
    # One index into a matrix is an entry of its first column, not a row.
    @test !occursin("_rk_mapped_rows(", string(jax_source(linear_index_total; have, want = :total)))
    if rk_jax_available()
        functions(names) = NamedTuple{names}(names)
        output = run_beside("""
import collections, itertools, re
import jax, jax.numpy as jnp, numpy as np
import independent, ordered
def derivative(f, x):
    # A loop of unknown length has a forward derivative only.
    return jax.jvp(lambda a: f(a, x), (0.8,), (1.0,))[1] if f.__name__ in ("halving", "leaves_early") else jax.grad(f)(0.8, x)
# The schedule on a CPU and the one on a GPU, both computed here.
backends = [("cpu", lambda: "cpu"), ("gpu", lambda: "gpu")]
for (backend, jax.default_backend), (module, names) in itertools.product(backends, ((independent, $(collect(string.(STEP_NAMES.independent)))), (ordered, $(collect(string.(STEP_NAMES.ordered)))))):
    jax.clear_caches()
    for name in names:
        f = getattr(module, name)
        for k, x in enumerate([$(join(map(_rk_py_input, STEP_DATA), ", "))]):
            print(backend, name, k + 1, repr(float(jax.jit(f)(0.8, x))), repr(float(jax.jit(derivative, static_argnums=0)(f, x))))
def inventory(name, n):
    text = str(jax.make_jaxpr(getattr(independent, name))(0.8, jnp.zeros(n)))
    return collections.Counter(re.findall(r"= ([a-z_0-9]+)", text))
for (_, jax.default_backend), name in itertools.product(backends, $(collect(string.(STEP_NAMES.independent)))):
    jax.clear_caches()
    assert inventory(name, 5) == inventory(name, 700), name
print("same program for every length")
"""; independent = jax_source(independent_steps; have, functions = functions(STEP_NAMES.independent)),
            ordered = jax_source(ordered_steps; have, functions = functions(STEP_NAMES.ordered)))
        @test occursin("same program for every length", output)
        rows = [split(line) for line in eachline(IOBuffer(output)) if startswith(line, r"[cg]pu ")]
        @test length(rows) == 2 * length(STEP_DATA) * sum(length, STEP_NAMES)
        for (backend, name, k, value, derivative) in rows
            helpers = Symbol(name) in STEP_NAMES.independent ? IndependentSteps : OrderedSteps
            f(a) = sum(getfield(helpers, Symbol(name))(a, STEP_DATA[parse(Int, k)]))
            @testset "$name, dataset $k, $backend schedule" begin
                @test parse(Float64, value) ≈ f(0.8) rtol = 1e-12
                @test parse(Float64, derivative) ≈ (f(0.8 + 1e-6) - f(0.8 - 1e-6)) / 2e-6 rtol = 1e-7 atol = 1e-8
            end
        end
    end
end

# The source of a compiled helper has no signature, so it counts for every call.
const add_first = compile_helper(:(add_first(w, y) = begin
        w[1] += y
        y
    end); mod = @__MODULE__)
@testset "Which recorded methods a call can select" begin
    J = ReactiveKernelsJAX
    total, Mark = TwoMethods.total, TwoMethods.Mark
    writes(f, k, call; memo = Dict{Tuple{Any,Int},Bool}()) = J._jax_may_write(f, k, memo; call)
    bound(f, args...) = J._jax_call_bound(f, Any[args...])
    reading, writing = bound(total, :(v -> v), :x), bound(total, :m, :w, :y)
    # Each answer holds in both orders of the two calls, which share a memo.
    for calls in ((reading, writing), (writing, reading))
        memo = Dict{Tuple{Any,Int},Bool}()
        @test [writes(total, 2, call; memo) for call in calls] == [call === writing for call in calls]
        # Without a call, any method counts.
        @test J._jax_may_write(total, 2, memo)
    end
    @test !writes(TwoMethods.scaled, 2, bound(TwoMethods.scaled, :(v -> v), :x))
    @test writes(TwoMethods.scaled, 2, bound(TwoMethods.scaled, :m, :w, :y))
    @test !writes(TwoMethods.shifted, 2, bound(TwoMethods.shifted, :(v -> v), :x))
    @test writes(TwoMethods.shifted, 2, bound(TwoMethods.shifted, :m, :w))
    @test writes(TwoMethods.shifted, 2, bound(TwoMethods.shifted, :m, :w, :y))
    @test !writes(TwoMethods.joined, 2, bound(TwoMethods.joined, :(v -> v), :x, :y))
    @test writes(TwoMethods.joined, 2, bound(TwoMethods.joined, :m, :w, :y, :z))
    only_record = only(J._jax_recorded_sources(add_first))
    @test last(only_record) === nothing
    @test J._jax_may_select(only_record, reading)
    @test writes(add_first, 1, bound(add_first, :w, :y)) && !writes(add_first, 2, bound(add_first, :w, :y))
end

@traceable function row_columns(a, x)
    out = zeros(2, length(x))
    for i in eachindex(x)
        out[1, i] = a * x[i]
        x[i] > 0 && (out[2, i] = x[i])
    end
    out
end
@kernel function ragged_columns(a::Float64, rows::Vector{Vector{Float64}})
    scores = plate(rows) do row
        sum(abs2, row_columns(a, row))
    end
    total = sum(scores)
    return total
end

@testset "A padded row's steps write along the last axis" begin
    src = jax_source(ragged_columns; have = (:a, :rows), want = :total)
    @test occursin("_rk_mapped_rows(", string(src)) && !occursin("fori_loop(", string(src))
    if rk_jax_available()
        rows = [[1.0, -2.0, 0.5], Float64[], [3.0]]
        got = rk_jax_evaluate(src, :kernel, (0.7, rows); grad = true)
        @test got.value ≈ sum(sum(abs2, row_columns(0.7, row)) for row in rows)
        @test got.grad ≈ 2 * 0.7 * sum(sum(abs2, row) for row in rows)
    end
end

@testset "Side-by-side steps report the failure that a loop meets first" begin
    have = (:x, :y)
    names = (:roots_and_logs, :root_columns, :scaled_roots, :guarded)
    sources = Dict(mode => jax_source(checked_steps; have, functions = NamedTuple{names}(names), runtime_checks = mode,
                                      rejecting = mode === :nan ? names : ())
                   for mode in (:raise, :nan, :checkify))
    for src in values(sources)
        text = string(src)
        # Different checks inside a branch keep the loop's own order.
        @test count("fori_loop(", text) == 1
        @test occursin("_rk_checked_rows(", text)
        # Whether `y` is too short is known while JAX traces.
        @test count("ordered=not ", replace(text, "ordered=(" => "ordered=")) == 1
    end
    # Which of the two checks fails in which step: the expected message.
    cases = ((:roots_and_logs, [1.0, 2.0, -1.0], [1.0, -1.0, 1.0], "log"),
             (:roots_and_logs, [1.0, -2.0, 1.0], [1.0, 1.0, -1.0], "sqrt"),
             (:roots_and_logs, [1.0, -2.0, 1.0], [1.0, -1.0, 1.0], "sqrt"),
             (:root_columns, [1.0, -9.0], [1.0, -9.0], "log"),
             (:root_columns, [-9.0, 1.0], [1.0, -9.0], "sqrt"),
             (:scaled_roots, [1.0, -1.0, 1.0], [1.0, 1.0], "sqrt"),
             (:scaled_roots, [1.0, 1.0, -1.0], [1.0], "index"),
             (:guarded, [6.0, 6.0], [-0.5, -3.0], "sqrt"))
    for (name, x, y, message) in cases
        failure = try
            getfield(CheckedSteps, name)(x, y); nothing
        catch e
            e
        end
        @test message == "index" ? failure isa BoundsError :
              failure isa DomainError && occursin(message, sprint(showerror, failure))
    end
    if rk_jax_available()
        output = run_beside("""
import itertools, re
import jax, numpy as np
from jax.experimental import checkify
import raising, marking, checking
def messages(text):
    return ",".join(sorted(set(re.findall(r"Error: (sqrt|log|index)", text)))) or "none"
def first_failure(name, x, y):
    jax.clear_caches()
    try:
        jax.block_until_ready(jax.jit(getattr(raising, name))(x, y))
        raised = "none"
    except Exception as e:
        raised = messages(str(e))
    marked = "nan" if np.isnan(getattr(marking, name)(x, y)) else "finite"
    error, _ = checkify.checkify(jax.jit(getattr(checking, name)))(x, y)
    return raised, marked, messages(error.get() or "")
for jax.default_backend, (name, x, y) in itertools.product((lambda: "cpu", lambda: "gpu"), [$(join(("($(repr(string(n))), $(_rk_py_input(x)), $(_rk_py_input(y)))" for (n, x, y, _) in cases), ", "))]):
    print(*first_failure(name, x, y))
ones = np.ones(3)
for name in $(collect(string.(names))):
    print(*first_failure(name, ones, ones), *first_failure(name, ones[:0], ones[:0]))
"""; raising = sources[:raise], marking = sources[:nan], checking = sources[:checkify])
        lines = split(chomp(output), '\n')
        expected = ["$message nan $message" for (_, _, _, message) in cases]
        @test lines[1:2length(cases)] == [expected; expected]
        @test all(==("none finite none none finite none"), lines[2length(cases)+1:end])
    end
end
end
