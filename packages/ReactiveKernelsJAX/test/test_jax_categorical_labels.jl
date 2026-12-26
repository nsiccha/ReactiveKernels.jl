module JAXCategoricalLabelTests
# An element of a categorical array reaches a `jax_source` module as its label,
# so `prepare_data` compares it as text or as a number (snag
# `jax-source-isequ-9afa9fde`). `CategoricalValue` is an immutable struct, but
# its fields, a pool and a code, never cross to Python.
using ReactiveKernels, Test
using CategoricalArrays: categorical, levels, levels!, unwrap
include("jax_python.jl")

# A grouping column's level codes, as a caller authors them.
@kernel label_codes(theta::Float64, labels::AbstractVector, known::AbstractVector) = begin
    codes = plate(labels, Ref(known)) do value, level_values
        Int(findfirst(isequal(value), level_values))
    end
    result = theta * sum(codes)
end
# A dummy column of one level, by `isequal` and by `==`.
@kernel label_isequal(theta::Float64, labels::AbstractVector, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * isequal(value, chosen)
    end
    result = theta * sum(column)
end
@kernel label_equal(theta::Float64, labels::AbstractVector, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * (value == chosen)
    end
    result = theta * sum(column)
end
@kernel one_label(theta::Float64, label, known::AbstractVector) = begin
    k = Int(findfirst(isequal(label), known))
    result = theta * k
end
@kernel coded(theta::Float64, codes::Vector{Int}) = begin
    result = theta * sum(codes)
end
@traceable label_positions(labels, known) =
    [Int(findfirst(isequal(value), known)) for value in labels]

# The label a Python caller passes for a Julia value.
label(x) = unwrap(x)
label(x::AbstractVector) = map(unwrap, x)

const TEXT = levels!(categorical(["b", "a", "c", "b"]), ["c", "b", "a", "unused"])
const NUMBERS = categorical([30, 10, 20, 30])
const CASES = [
    ("codes among text levels", label_codes, (; labels = TEXT, known = ["c", "b", "a"])),
    ("codes among the column's own levels", label_codes, (; labels = TEXT, known = levels(TEXT))),
    ("codes among categorical values", label_codes, (; labels = TEXT, known = unique(TEXT))),
    ("codes among numbers", label_codes, (; labels = NUMBERS, known = [10, 20, 30])),
    ("isequal to a text", label_isequal, (; labels = TEXT, level = "b")),
    ("isequal to a categorical value", label_isequal, (; labels = TEXT, level = TEXT[1])),
    ("equal to a text", label_equal, (; labels = TEXT, level = "b")),
    ("equal to a categorical value", label_equal, (; labels = TEXT, level = TEXT[1])),
    ("isequal beside missing labels", label_isequal,
     (; labels = categorical(["b", missing, "a", "b"]), level = "b")),
    ("one label", one_label, (; label = TEXT[3], known = ["b", "a", "c"])),
]

@testset "a categorical label is compared as its text or number: $name" for (name, spec, data) in CASES
    have = (:theta, keys(data)...)
    native = prepare(spec; have, want = :result)
    source = jax_source(spec; have, functions = (; kernel = :result), data)
    inputs = first.(only(f for f in source.functions if f.name == "prepare_data").inputs)
    @test Set(inputs) == Set(string.(keys(data)))
    expected = native(0.7, values(data)...)
    @test native(1.0, values(data)...) > 0
    if rk_jax_available()
        got = rk_jax_evaluate(source, :kernel, (0.7, map(label, values(data))...); grad = true, prepare = true)
        @test got.value ≈ expected
        @test got.grad ≈ native(1.0, values(data)...)
    end
end

# Labels order by their array's levels, "lo" before "mid" before "hi", which the
# module does not hold. Their text orders otherwise, so each is refused.
const ORDERED = categorical(["lo", "hi", "mid"]; levels = ["lo", "mid", "hi"], ordered = true)
@kernel label_below(theta::Float64, labels::AbstractVector, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * (value < chosen)
    end
    result = theta * sum(column)
end
@kernel label_branch(theta::Float64, labels::AbstractVector, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        value >= chosen ? 1.0 : 2.0
    end
    result = theta * sum(column)
end
@kernel label_isless(theta::Float64, labels::AbstractVector, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * isless(value, chosen)
    end
    result = theta * sum(column)
end
@kernel label_larger(theta::Float64, labels::AbstractVector, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * (max(value, chosen) == chosen)
    end
    result = theta * sum(column)
end
@kernel labels_below(theta::Float64, labels::AbstractVector, level) = begin
    result = theta * sum(labels .< level)
end
@kernel labels_first_below(theta::Float64, labels::AbstractVector, level) = begin
    result = theta * something(findfirst(<(level), labels), 0)
end
@kernel labels_maximum(theta::Float64, labels::AbstractVector, level) = begin
    result = theta * (maximum(labels) == level)
end
@kernel labels_reduce(theta::Float64, labels::AbstractVector, level) = begin
    result = theta * (reduce(max, labels) == level)
end
# Sorted by the levels, the last label is "hi"; by their text it is "mid".
@kernel labels_sorted(theta::Float64, labels::AbstractVector, level) = begin
    result = theta * (sort(labels)[end] == level)
end

@testset "an order of categorical labels is refused, not taken from their text: $name" for (name, spec, expected) in (
        ("<", label_below, 2.0), (">= in a branch", label_branch, 5.0),
        ("isless", label_isless, 2.0), ("max", label_larger, 3.0),
        ("a broadcast <", labels_below, 2.0), ("findfirst of a curried <", labels_first_below, 1.0),
        ("maximum", labels_maximum, 1.0), ("reduce of max", labels_reduce, 1.0),
        ("sort", labels_sorted, 1.0))
    data = (; labels = ORDERED, level = ORDERED[2])
    @test prepare(spec; have = (:theta, :labels, :level), want = :result)(1.0, values(data)...) == expected
    error = try
        jax_source(spec; have = (:theta, :labels, :level), functions = (; kernel = :result), data)
        nothing
    catch e
        e
    end
    @test error isa ReactiveKernels.JAXEmissionError
    @test occursin("orders categorical labels by their array's levels", sprint(showerror, error))
end

@testset "prepare_data takes the raw categorical column, not its codes" begin
    known = ["a", "b", "c"]
    column(labels) = (; labels, known, codes = label_positions(labels, known))
    emit(labels) = jax_source(coded; have = (:theta, :codes), functions = (; kernel = :result),
        data = column(labels), definitions = [:codes => :($label_positions(labels, known))])
    source = emit(TEXT)
    @test occursin("\nUNTRANSLATED = {}\n", string(source))
    inputs = first.(only(f for f in source.functions if f.name == "prepare_data").inputs)
    @test Set(inputs) == Set(["labels", "known"])
    # One module serves another column: its labels are inputs.
    other = categorical(["c", "c", "a", "b", "c"])
    @test string(emit(other)) == string(source)
    if rk_jax_available()
        for labels in (TEXT, other)
            got = rk_jax_evaluate(source, :kernel, (0.7, label(labels), known); grad = true, prepare = true)
            @test got.value ≈ 0.7 * sum(label_positions(labels, known))
            @test got.grad ≈ sum(label_positions(labels, known))
        end
    end
end

end
