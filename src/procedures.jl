"""
    ReactiveKernels.Procedures

The structured form of a method body, and what is done to it.

A [`Procedure`](@ref) has named, typed values and a block of steps: call a
callee, assign, copy, read or replace a slice, reserve, branch, loop, check.
All arithmetic is in the callees, which are kernels. The form is built
directly, with no Julia text in between, and its meaning is by value.

A transform takes a procedure and returns a procedure. A printer takes a
procedure and returns code for one target. This file needs only `Base`.
"""
module Procedures

export Procedure, Variable, ProcedureError, ErrorSite,
       Step, Call, Assign, Copy, Literal, Reserve, ReadSlice, ReplaceSlice, Positive,
       If, Repeat, While, Check, peeled_repeat,
       Callee, External, FunctionCallee, Mapped,
       callees, externals, callables, interpret, liveness, joined, julia_function,
       with_body, update_in_place, slice_copies

include("procedure_form.jl")
include("procedure_show.jl")
include("procedure_liveness.jl")
include("procedure_check.jl")
include("procedure_in_place.jl")
include("procedure_interpreter.jl")
include("procedure_julia.jl")

end
