module JAXRecordSelections
using ReactiveKernels, Test, Enzyme, LogExpFunctions
include("jax_python.jl")

@traceable flat_first(r) = first(r).b
@traceable flat_last(r) = last(r).b
@traceable flat_index1(r) = r[1].a
@traceable flat_index3(r) = r[3].b
@traceable nested_first(r) = first(r).nested.b
@traceable nested_last(r) = last(r).nested.b
@traceable nested_index1(r) = r[1].a
@traceable nested_index3(r) = r[3].nested.b

for h in (:flat_first, :flat_last, :flat_index1, :flat_index3)
    @eval @kernel $(Symbol(:k_, h))(x::Float64, indices::Vector{Int}) = begin
        records = plate(indices, x) do i, s
            (; a = s * i, b = s * i + i)
        end
        value = $h(records)
        return value
    end
end
for h in (:nested_first, :nested_last, :nested_index1, :nested_index3)
    @eval @kernel $(Symbol(:k_, h))(x::Float64, indices::Vector{Int}) = begin
        records = plate(indices, x) do i, s
            (; a = s * i, nested = (; y = s + i, b = s * i + i))
        end
        value = $h(records)
        return value
    end
end
@traceable selected_sum(r) = first(r).b + last(r).b + r[1].a + r[end].b
@traceable selected_sum_nested(r) = first(r).nested.b + last(r).nested.b + r[1].a + r[end].nested.b
for (name, selection, nested) in ((:padded_flat, :selected_sum, false), (:padded_nested, :selected_sum_nested, true))
    record = nested ? :( (; a = s * i, nested = (; y = s + i, b = s * i + i))) : :( (; a = s * i, b = s * i + i))
    @eval @kernel $name(x::Float64, rows::Vector{Vector{Int}}) = begin
        terms = plate(rows, x) do row, s
            records = plate(eachindex(row)) do i
                $record
            end
            isempty(row) ? zero(s) : $selection(records)
        end
        value = sum(terms)
        return value
    end
end
@traceable selected_fields(r) = sum(first(r).nested.y) + sum(last(r).nested.y) + r[end].a
@kernel field_lengths(x::Float64, rows::Vector{Vector{Float64}}) = begin
    records = plate(rows, x) do row, s
        (; a = s, nested = (; y = row .* s))
    end
    value = isempty(rows) ? zero(x) : selected_fields(records)
    return value
end

function parity(spec, have, datasets)
    native = prepare(spec; have, want=:value)
    data(d) = NamedTuple{Base.tail(have)}(d)
    src = jax_source(spec; have, data=data(first(datasets)), functions=(value=:value,))
    for d in datasets
        before = deepcopy(d)
        @test string(jax_source(spec; have, data=data(d), functions=(value=:value,))) == string(src)
        for mode in (true, :arguments)
            if rk_jax_available()
                x = 0.4
                got = rk_jax_evaluate(src, :value, (x,d...); grad=:joint, prepare=mode)
                @test got.value ≈ native(x,d...) atol=1e-10
                @test got.joint_value ≈ got.value atol=1e-10
                derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                    Enzyme.Active(x), map(Enzyme.Const,d)...)[1][1]
                @test got.grad ≈ derivative atol=1e-10
            else
                @test_skip false
            end
        end
        @test isequal(d, before)
    end
    src
end
@testset "Record element selections" begin
    for h in (:flat_first,:flat_last,:flat_index1,:flat_index3,
              :nested_first,:nested_last,:nested_index1,:nested_index3)
        parity(getfield(@__MODULE__, Symbol(:k_,h)),(:x,:indices), [([1,2,3],), (collect(2:18),)])
    end
    for spec in (padded_flat,padded_nested)
        parity(spec,(:x,:rows), [([[1,2,3],[8],Int[],[2,4]],),
            (Vector{Int}[],), ([collect(1:23),[8,9]],)])
    end
    parity(field_lengths,(:x,:rows), [([[0.2,0.7],Float64[],[0.3]],),
        ([Float64[],Float64[]],), (Vector{Float64}[],), ([collect(0.1:0.1:2.1),[0.8]],)])
end

@traceable which_method(v::AbstractArray{<:AbstractArray{<:Number}}) = 1.0
@traceable which_method(v::AbstractArray{<:AbstractArray}) = 2.0
@traceable which_method(v::AbstractArray) = 3.0
@kernel nesting_dispatch(x::Float64, indices::Vector{Int}, y::Vector{Float64}) = begin
    records = plate(indices, x, Ref(y)) do i, s, ys
        [ys .* (s + i), ys .* (s - i)]
    end
    value = which_method(records)
    return value
end
@traceable function write_pointwise(cells::AbstractArray{<:Number}, weights)
    before = logsumexp(weights)
    for (s,c) in enumerate(cells)
        weights[s] += c
    end
    logsumexp(weights) - before
end
@traceable function write_pointwise(values::AbstractArray{<:AbstractArray{<:Number}}, weights)
    result = similar(first(values), Float64)
    for i in eachindex(result)
        cells = map(values) do value
            value[i]
        end
        result[i] = write_pointwise(cells,weights)
    end
    result
end
@traceable function nested_pointwise(values, w0)
    weights = copy(w0)
    total = zero(eltype(weights))
    for i in eachindex(first(values))
        rows = map(values) do value
            value[i]
        end
        total += sum(write_pointwise(rows,weights))
    end
    total + 2 * sum(weights)
end
@kernel nesting_write(x::Float64, indices::Vector{Int}, y::Vector{Float64}, w0::Vector{Float64}) = begin
    records = plate(indices, x, Ref(y)) do i, s, ys
        [ys .* (s+i), ys .* (s-i)]
    end
    value = nested_pointwise(records,w0)
    return value
end
@traceable function field_pointwise(records,w0)
    weights = copy(w0)
    rows = map(records) do value
        value.a
    end
    sum(write_pointwise(rows,weights)) + 2*sum(weights)
end
@kernel nesting_record_control(x::Float64, indices::Vector{Int}, y::Vector{Float64}, w0::Vector{Float64}) = begin
    records = plate(indices, x, Ref(y)) do i, s, ys
        (; a = ys .* (s+i), b = ys .* (s-i))
    end
    value = field_pointwise(records,w0)
    return value
end

@kernel nesting_ragged(x::Float64, rows::Vector{Vector{Float64}}) = begin
    records = plate(rows,x) do row,s
        [row .* s, row .* (s+1)]
    end
    totals = plate(records) do r
        sum(first(r)) + sum(last(r))
    end
    value=sum(totals)
    return value
end
@testset "Vector literals preserve nested dispatch and writeback" begin
    parity(nesting_dispatch,(:x,:indices,:y), [([1,2,3],[0.1,0.2]),([2],Float64[]),
        (Int[],[0.3]), (collect(1:21),collect(0.1:0.1:1.7))])
    for spec in (nesting_write,nesting_record_control)
        parity(spec,(:x,:indices,:y,:w0), [([1,2,3],[0.1,0.2],[0.0,-0.5,0.3]),
            ([2],Float64[],[0.5]), (collect(1:7),collect(0.1:0.1:0.5),zeros(7))])
    end
    parity(nesting_ragged,(:x,:rows), [([[0.2,0.7],Float64[],[0.3]],),
        ([Float64[],Float64[]],), (Vector{Float64}[],), ([collect(0.1:0.1:2.1),[0.8]],)])
end

@testset "Record and nested-array traces retain batched structure" begin
    if rk_jax_available()
        mktempdir() do dir
            records = joinpath(dir,"records.py")
            nested = joinpath(dir,"nested.py")
            write(records,jax_source(padded_nested;have=(:x,:rows),data=(:rows,),functions=(value=:value,)))
            write(nested,jax_source(nesting_write;have=(:x,:indices,:y,:w0),data=(:indices,:y,:w0),functions=(value=:value,)))
            script=joinpath(@__DIR__,"jax_record_selection.py")
            @test success(`$RK_JAX_PYTHON $script $records $nested`)
        end
    else
        @test_skip false
    end
end

end
