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
([`StatementTarget`](@ref)) and add their syntax. This file needs only
`Base` and the package's iteration helpers.
"""
module Procedures

export Procedure, Variable, ProcedureError, ErrorSite,
       Step, Call, Assign, Copy, Literal, Reserve, ReadSlice, ReplaceSlice, Positive,
       If, Repeat, While, Switch, Check, peeled_repeat,
       Callee, External, FunctionCallee, Mapped,
       callees, externals, callables, interpret, Reserved, blank_value, liveness, joined, julia_function,
       assigned_in, while_state, Known, static_names, unknown_sizes, sites, error_sites,
       REPEAT_COUNT, REPEAT_NONE, SLICE_RANGE, SLICE_AXES, SWITCH_RANGE, MAPPED_EMPTY, MAPPED_LENGTHS, MAPPED_RESULTS, INDEPENDENT_PASSES,
       with_body, update_in_place, slice_copies, cut_at, Cut, CutCall, run_cut, batched, run_together, loops_in_order,
       # What a printer reads besides the steps themselves.
       blocks, reads, writes, type_of, callee_name, output_types,
       StatementTarget, Statements, statements

# Lists state their element type and names are looked up as Symbols, for the
# reasons in `construction_iteration.jl`: otherwise a package that loads later
# drops this module's code from the image (`test/test_image_invalidation.jl`).
using ..ReactiveKernels: _any_of, _each, _field, _symbol_in, _unique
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

"""
    run_together(procedure) -> Procedure

`procedure` with `independent = true` on every counted loop whose passes a
target may run together with the result of the plain loop. The steps decide it;
nothing is declared. Two kinds of loop qualify:

- Each pass stores at its own number, or only adds to slices.
- Each pass stores at a position it reads from a vector, as in `i = index[k]`
  and `mean[:, i] = next`. Several passes may have the same position. The loop
  then becomes rounds: a pass whose position an earlier pass had runs in a later
  round. With all positions different there is one round.

Every other loop stays as it is, and [`loops_in_order`](@ref) says why. Apply it
after [`cut_at`](@ref) and before [`update_in_place`](@ref).
"""
function run_together end

"""
    loops_in_order(procedure) -> Vector{Pair{String,String}}

The loops that [`run_together`](@ref) leaves to run one pass after another, each
with the reason.
"""
function loops_in_order end

end
