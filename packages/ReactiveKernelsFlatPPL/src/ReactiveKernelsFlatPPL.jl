"""
    ReactiveKernelsFlatPPL

The FlatPPL back end of ReactiveKernels. Load it to call
`ReactiveKernels.flatppl_source` and `ReactiveKernels.flatppl_segments`. A
translation of a function of your own is a method of
`translate_call(ctx, f, args)`, or `nothing` to read its Julia source. To have
FlatPPL alone read a graph in place of that source, return
`call(ctx, prepared, args)` for a prepared kernel.
"""
module ReactiveKernelsFlatPPL

import ReactiveKernels
using ReactiveKernels: flatppl_source, flatppl_segments, FlatPPLSource
using ReactiveKernels: Emission, KernelSpec, Plan, plan, _KERNEL_DEFAULT_BOUNDARY, _kernel_want_leaves

export flatppl_source, flatppl_segments, FlatPPLSource

include("flatppl.jl")

# What a translation is a method of.
const translate_call = _FlatPPL._flatppl_function_call
const elementwise = _FlatPPL._flatppl_elementwise
# `valid_in_arm(ctx, ::typeof(f)) = true` lets an arm of a condition use your
# `translate_call` of `f`. Where the arm is not selected it receives 1 for every
# number, and its value and its derivatives must be finite there.
const valid_in_arm = _FlatPPL._flatppl_valid_in_arm

# The form in which a program reads an input of your own type: a method
# `translate_input(x::YourType)` returns it.
const translate_input = _FlatPPL._flatppl_input

# What a package that writes a program's data asks. `input_parts(y)` takes what
# `translate_input` returned. For a value that the program holds as a record it
# returns the parts, each as `name => value`: the fields of a named tuple or a
# struct, or `v1`, `v2` and so on for the entries of a tuple or of a vector of
# structs. For any other value it returns `nothing`. Call `translate_input` on
# each part's value too. `is_field_name(name)` tells whether FlatPPL can spell
# the name of a part; a program cannot read a part without such a name.
const input_parts = _FlatPPL.input_parts
const is_field_name = _FlatPPL.has_field_name

# What a translation reads and writes: a number or vector, a matrix, a value per
# plate cell. `input_operand(name, data)` is the operand of an input.
const Operand = _FlatPPL.Term
const MatrixOperand = _FlatPPL.MatrixTerm
const CellOperand = _FlatPPL.CellOperand
const input_operand = _FlatPPL.input
const refuse = _FlatPPL.unsupported
const helper! = _FlatPPL.once!
const literal = _FlatPPL.literal_value
const to_real = _FlatPPL.to_real
# `call(ctx, g, args)` translates a call of another function or of a prepared
# kernel `g` with these operands. Never pass the function that your method
# translates: `call` asks that method again, without end.
const call = _FlatPPL.call!
const never_negative = _FlatPPL.never_negative
const nonnegative! = _FlatPPL.nonnegative!

# The back end's own translations of an indexed read and of a matrix from its columns.
const gather = _FlatPPL.gather
const read_index = _FlatPPL.read_index
const stack_columns = _FlatPPL.stack_columns

# What a package that packs ragged columns calls.
const block_ranges = _FlatPPL.block_ranges
const cell_block = _FlatPPL.cell_block

# Registered above for this package's own precompilation; Julia keeps nothing
# of that in another module, so each session registers it again.
__init__() = Emission.register_target!(:flatppl, FlatPPLTarget())

end
