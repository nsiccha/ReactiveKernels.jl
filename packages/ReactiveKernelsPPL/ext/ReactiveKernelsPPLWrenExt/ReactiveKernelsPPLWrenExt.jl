"""
Translation between Wren models and `@rkppl` programs: the methods of
`ReactiveKernelsPPL.from_wren`, `rkppl_source`, `to_wren` and `wren_source`.

Both languages state a model as Julia statements around `~`, so a translation
maps statement to statement: the sampling statements and loops by the tables
at the top of `from_wren.jl` and `to_wren.jl`, the distribution constructors
by the tables in `laws.jl`, and every other expression unchanged. A statement with no
counterpart is refused with a `TranslationError`.
"""
module ReactiveKernelsPPLWrenExt

using ReactiveKernelsPPL: ReactiveKernelsPPL, RKPPLModel, RKPPLBoundModel, RKPPLSubmodel,
    StructuralPlan, TranslationError
import ReactiveKernelsPPL: from_wren, to_wren, rkppl_source, wren_source
using WrenCore: WrenCore
using WrenCore.Expressions: AddLogLikelihood, Batch, IID, Observe, OtherStatement,
    ReturnStatement, Sample, TrackedQuantity, WrenExpr
using WrenDists: WrenDists
using LogExpFunctions: LogExpFunctions
using DataAPI: DataAPI
using LinearAlgebra: LinearAlgebra

_refuse(message) = throw(TranslationError(message))

# A statement as its author wrote it, on one line, for an error message.
_shown(text::AbstractString) = text
_shown(ex) = replace(sprint(Base.show_unquoted, ex isa Expr ? Base.remove_linenums!(deepcopy(ex)) : ex),
    r"\s*\n\s*" => "; ")

# A macro call as the parser builds it: its second argument is a source line.
# Wren reads the remaining arguments of its statement macros and takes
# anything but a line node there for an argument.
_macrocall(name, args...) = Expr(:macrocall, name, LineNumberNode(0, :none), args...)

# A translated source for reading: no source lines, in blocks or macro calls,
# so that it prints as its author would write it.
_readable(x) = x
function _readable(ex::Expr)
    args = Any[_readable(a) for a in ex.args if !(a isa LineNumberNode && ex.head !== :macrocall)]
    ex.head === :macrocall && (args[2] = nothing)
    return Expr(ex.head, args...)
end

include("laws.jl")
include("from_wren.jl")
include("to_wren.jl")

end # module ReactiveKernelsPPLWrenExt
