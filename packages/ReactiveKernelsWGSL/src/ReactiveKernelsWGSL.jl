"""
    ReactiveKernels.ProceduresWGSL

Methods and kernels as compute shaders of WebGPU: the WGSL text, and a
JavaScript module that runs it ([`wgsl_source`](@ref)).

The shader is the device form of a method (`ReactiveKernels.ProceduresDevice`),
which a GPU runs through KernelAbstractions too. In place of arrays it gets
regions of the shader's buffers. Julia's compiler then leaves code of numbers,
loops, and reads and writes of those buffers, and this module prints it.
"""
module ProceduresWGSL

using ..Procedures, ..ProceduresDevice
using ..ProceduresDevice: Arena, THREW
import ..Random123
import ..random_fold, ..random_uniform, .._random_signed_uniform, .._random_index_candidate, .._random_unit
import .._plate_square_sum_usable

export WGSLEmissionError, WGSLSource, WGSLPrecision, wgsl_source, wgsl_precision, WGSLRefusal, WGSLRefusals, wgsl_refusals

include("storage.jl")
include("words.jl")
include("blocks.jl")
include("simplify.jl")
include("structure.jl")
include("print.jl")
include("pairs.jl")
include("source.jl")
include("lists.jl")
include("refusals.jl")
include("twin.jl")
include("names.jl")
include("precision.jl")

end
