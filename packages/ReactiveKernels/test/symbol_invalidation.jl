# For test_symbol_invalidation.jl and test_nonallocating_symbol_invalidation.jl:
# which compiled methods of ReactiveKernels a method definition discards, by
# Julia 1.10's log of discarded code.

# The child process. Each argument is a definition for a fresh type `Status`, or
# a fresh function type `Component`.
const _INVALIDATION_HARNESS = """
include($(repr(joinpath(@__DIR__, "invalidation_owner.jl"))))
""" * raw"""
# A method that an extension adds counts too.
@assert all(rk_owned, methods(prepare_nonallocating))
for (i, definition) in enumerate(ARGS)
    names = Dict("Status" => "Status$i", "Component" => "Component$i")
    control, named = Symbol(:control, i), Symbol(:named, i)
    Core.eval(Main, quote
        struct $(Symbol(names["Status"])) end
        struct $(Symbol(names["Component"])) <: Function end
        # Deliberately untyped calls: one of them must appear in this very log.
        $control(xs) = (isequal(xs[1], :name), isequal(:name, xs[1]))
        $named(xs) = (nameof(xs[1]::Function), parentmodule(xs[1]::Function))
        @assert $control(Any[:name]) == (true, true)
        @assert $named(Any[sum]) == (:sum, Base)
    end)
    records = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    Core.eval(Main, Meta.parse(replace(definition, names...)))
    ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    invalidated = unique(mi.def for mi in records if mi isa Core.MethodInstance && mi.def isa Method)
    @assert any(m -> m.name in (control, named), invalidated) "the log misses the control for $definition"
    dropped = filter(rk_owned, invalidated)
    foreach(m -> println("DROPPED\t", replace(string(m), '\n' => ' ')), dropped)
    println("DONE")
    # The next definition could no longer discard what this one did.
    isempty(dropped) || break
end
"""

# What each definition discards after `fixture` ran, as `definition => methods`.
# They share a process as long as nothing is discarded, because the fixture is
# most of the time.
function dropped_methods(fixture, definitions)
    results = Pair{String,Vector{String}}[]
    while length(results) < length(definitions)
        rest = definitions[length(results)+1:end]
        output = readlines(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
                            -e $(fixture * _INVALIDATION_HARNESS) $rest`)
        dropped = String[]
        for line in output
            if line == "DONE"
                push!(results, definitions[length(results)+1] => dropped)
                dropped = String[]
            elseif startswith(line, "DROPPED\t")
                push!(dropped, last(split(line, '\t'; limit = 2)))
            end
        end
    end
    results
end

const SYMBOL_COMPARISONS = [
    "Base.:(==)(::Status, ::Symbol) = false",
    "Base.:(==)(::Symbol, ::Status) = false",
    "Base.isequal(::Status, ::Symbol) = false",
    "Base.isequal(::Symbol, ::Status) = false",
]

function test_nothing_dropped(fixture, definitions)
    @testset "$definition" for (definition, dropped) in dropped_methods(fixture, definitions)
        @test dropped == String[]
    end
end
