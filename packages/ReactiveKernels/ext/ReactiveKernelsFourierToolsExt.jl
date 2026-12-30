module ReactiveKernelsFourierToolsExt

using ReactiveKernels
import FourierTools
import AbstractFFTs
const RK = ReactiveKernels
const FT = FourierTools

# These are the expressions that defined FourierTools' native methods. Only
# source metadata is registered here; no numerical method is redefined and
# no transform mathematics or derivative is duplicated in this extension.
macro _register_czt_sources()
    definitions = Expr(:block)
    for (name, definition) in FT._CZT_SOURCES
        signature, body = definition.args
        # Install the signature constant and the methods that read it together
        # in this extension. The recorded bodies still resolve globals in FT.
        append!(definitions.args, RK._traceable_source_method(
            GlobalRef(FT, name), signature.args[2:end], Any[],
            RK._traceable_tail_body(body, signature), FT))
    end
    esc(definitions)
end
@_register_czt_sources

# Plan multiplication calls precisely the dependency's application body.
function RK._traceable_source(::Type{typeof(*)}, ::Type{P}, ::Type{X}) where
        {P<:FT.CZTVectorPlan,X<:AbstractVector}
    ((:p, :x), :(FourierTools._czt_vector_apply(p, x)), @__MODULE__)
end

# The exported plan keeps the type native Julia gives it, backend plans
# included, so a struct field, a method or a recorded source declared for that
# type matches; its two backend fields hold nothing in either target. It is an
# immutable struct like any other otherwise (`RK._record_struct`).
function RK._czt_plan_type(types)
    F, I = types[6], types[7]
    if F === Nothing && I === Nothing
        plans = Core.Compiler.return_type(FT._czt_backend_plans, Tuple{types[2],Nothing})
        isconcretetype(plans) && plans <: Tuple{Any,Any} && ((F, I) = fieldtypes(plans))
    end
    Core.Compiler.return_type(FT.CZTVectorPlan, Tuple{types[1:5]...,F,I})
end

end
