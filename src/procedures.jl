"""
    ReactiveKernels.Procedures

The structured form of a method body, and what is done to it.

A [`Procedure`](@ref) has named, typed values and a block of steps: call a
callee, assign, copy, read or replace a slice, reserve, branch, loop, check.
All arithmetic is in the callees, which are kernels. The form is built
directly, with no Julia text in between, and its meaning is by value.

A transform takes a procedure and returns a procedure. A printer takes a
procedure and returns code for one target, and reads only what this module
exports. The targets that run one statement after another share one walk
([`StatementTarget`](@ref)) and add their syntax. This file needs only `Base`.
"""
module Procedures

export Procedure, Variable, ProcedureError, ErrorSite,
       Step, Call, Assign, Copy, Literal, Reserve, ReadSlice, ReplaceSlice, Positive,
       If, Repeat, While, Switch, Check, peeled_repeat,
       Callee, External, FunctionCallee, Mapped,
       callees, externals, callables, interpret, Reserved, blank_value, liveness, joined, julia_function,
       assigned_in, while_state, Known, static_names, unknown_sizes, sites, error_sites,
       REPEAT_COUNT, SLICE_RANGE, SLICE_AXES, SWITCH_RANGE, MAPPED_EMPTY, MAPPED_LENGTHS, MAPPED_RESULTS, INDEPENDENT_PASSES,
       with_body, update_in_place, slice_copies, cut_at, Cut, CutCall, run_cut, batched,
       # What a printer reads besides the steps themselves.
       blocks, reads, writes, type_of, callee_name, output_types,
       StatementTarget, Statements, statements

include("procedure_form.jl")
include("procedure_show.jl")
include("procedure_liveness.jl")
include("procedure_check.jl")
include("procedure_known.jl")
include("procedure_in_place.jl")
include("procedure_cut.jl")
include("procedure_batched.jl")
include("procedure_interpreter.jl")
include("procedure_statements.jl")
include("procedure_julia.jl")

end
