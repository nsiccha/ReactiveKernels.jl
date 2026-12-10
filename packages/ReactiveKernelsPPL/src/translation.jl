# Translation between Wren models and `@rkppl` programs. The entry points are
# declared here so that a caller can name them without Wren; their methods are
# in the package extension loaded with WrenCore and WrenDists.

"""
    TranslationError <: Exception

Thrown by [`from_wren`](@ref), [`to_wren`](@ref), [`rkppl_source`](@ref) and
[`wren_source`](@ref) when a statement of the model has no counterpart in the
other language. The message names the statement and the reason. A translation
never drops or approximates a statement.
"""
struct TranslationError <: Exception
    message::String
end
Base.showerror(io::IO, e::TranslationError) = print(io, "TranslationError: ", e.message)

const _WREN_EXTENSION_NEEDED =
    "needs the Wren extension of ReactiveKernelsPPL: load WrenCore and WrenDists"

"""
    from_wren(model; loops = :broadcast)

Translate a `WrenCore.Model` into an `@rkppl` program, bind it to the model's
arguments and observe what the Wren model observes: its `@observe` statements
and its conditioned values. The result is what
`program(; inputs...) | (; observations...)` returns: a bound plan, or the
binding when the model observes nothing. `build_kernel` and the `prepare_*`
queries take either. The program is [`rkppl_source`](@ref). A top-level
`@addloglikelihood value` is `score = value; score ~ LogDensity(identity)`; a
`value` reading a parameter makes `score` a density factor, which the plan
conditions by name (as `lower_rkppl(...; conditioned)` would), so it counts in
`likelihood` and `:pointwise`, as in Wren. Such a model is a bound plan even
when it observes nothing else.

The translated program states the same joint density as the Wren model at the
same parameter values, under the same parameter names. It uses RKPPL's own
distributions for the WrenDists distributions of the model.

`loops = :broadcast` writes a loop whose statements read the loop index only
as `array[i]` as dotted statements (`y .~ Normal.(mu, sigma)`), which is how
an `@rkppl` program usually states it; other loops become `@plate` cells.
`loops = :plate` writes every loop as a `@plate`.

Translating again costs about what rebinding an `@rkppl` model costs. The
translations of one `@wren` definition with the same `loops` and the same
conditioned names build on the last build an earlier one made, as the
bindings of one `@rkppl` model do without a `KernelBuildCache`: other data
values and row counts reuse that build, and the sampler and the workflow
queries share its preparation. A translation whose program or parameter count
differs (other element types, missing entries, another parameter extent)
builds afresh.

A statement without an RKPPL counterpart throws a [`TranslationError`](@ref).
Requires WrenCore and WrenDists to be loaded.
"""
from_wren(model; kwargs...) = throw(ArgumentError("from_wren $_WREN_EXTENSION_NEEDED"))

"""
    rkppl_source(model; loops = :broadcast) -> Expr

The `begin … end` block of the `@rkppl` program that [`from_wren`](@ref)
translates the `WrenCore.Model` `model` into, without source lines: print it
to read the program.
"""
rkppl_source(model; kwargs...) = throw(ArgumentError("rkppl_source $_WREN_EXTENSION_NEEDED"))

"""
    to_wren(model; name = :model) -> WrenCore.Model

Translate an `@rkppl` program into a Wren model. `model` is a captured
[`RKPPLModel`](@ref), a binding (`model(; x)`) or a bound plan
(`model(; x) | (; y)`). The program's inputs become the arguments of the Wren
model function, and its observations become `@observe` statements on those
arguments. The Wren function is [`wren_source`](@ref).

The Wren model states the same joint density as the program at the same
parameter values, under the same parameter names, with WrenDists
distributions.

A statement without a Wren counterpart throws a [`TranslationError`](@ref).
Requires WrenCore and WrenDists to be loaded.
"""
to_wren(model; kwargs...) = throw(ArgumentError("to_wren $_WREN_EXTENSION_NEEDED"))

"""
    wren_source(model; name = :model, dists = :WrenDists) -> Expr

The `@wren function name(args...) … end` definition that [`to_wren`](@ref)
translates the `@rkppl` program `model` into. Distribution constructors are
qualified with `dists` (`WrenDists.Normal`); `dists = nothing` writes them
bare. The expression has no source lines: print it to read the function, and
call [`to_wren`](@ref) for the model.
"""
wren_source(model; kwargs...) = throw(ArgumentError("wren_source $_WREN_EXTENSION_NEEDED"))
