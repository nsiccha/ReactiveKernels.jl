module ReactiveKernelsFourierToolsExt

using ReactiveKernels
import FourierTools
import AbstractFFTs
const RK = ReactiveKernels
const FT = FourierTools

# These are the expressions that defined FourierTools' native methods. Only
# source metadata is registered here; no numerical method is redefined and
# no transform mathematics or derivative is duplicated in this extension.
function _register_czt_sources!()
  for (name, definition) in FT._CZT_SOURCES
    signature, body = definition.args
    records = RK._traceable_source_method(GlobalRef(FT, name), signature.args[2:end], Any[],
        RK._traceable_tail_body(body, signature), FT)
    for i in 1:2:length(records)
        # Hold the signature type in the metadata expression itself. A source
        # registry added by an extension need not create global bindings in
        # the dependency or depend on a generated constant's module scope.
        signature_type = Core.eval(@__MODULE__, records[i].args[1].args[2])
        record = records[i + 1]
        record.args[2].args[4] = QuoteNode(signature_type)
        Core.eval(@__MODULE__, record)
    end
  end
end
_register_czt_sources!()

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
