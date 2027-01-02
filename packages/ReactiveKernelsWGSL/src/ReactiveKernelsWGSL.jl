"""
    ReactiveKernelsWGSL

The WebGPU back end of ReactiveKernels: methods and kernels as compute shaders. Load
it to call [`wgsl_source`](@ref ReactiveKernels.wgsl_source), which gives the WGSL text
and a JavaScript module that runs it, `wgsl_precision` and `wgsl_refusals`. Everything
else here is private.

The shader is the device form of a method (`ReactiveKernels.ProceduresDevice`),
which a GPU runs through KernelAbstractions too. In place of arrays it gets
regions of the shader's buffers. Julia's compiler then leaves code of numbers,
loops, and reads and writes of those buffers, and this module prints it.
"""
module ReactiveKernelsWGSL

# A folder with the same source can use an image that another folder compiled. No path of this
# package's own folder changes what it does: its names for the lines of a shader
# (`names.jl`) know the folder that the image was compiled in.
# kb-image-reuse: folder-independent

import ReactiveKernels
using ReactiveKernels: wgsl_source, wgsl_precision, wgsl_refusals, WGSLEmissionError, WGSLSource, WGSLPrecision, WGSLRefusal, WGSLRefusals
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using ReactiveKernels.ProceduresDevice: Arena, THREW
# What ties the printer to the core: beside the declared `Emission` and the device
# form, every core name its files read.
using ReactiveKernels: Emission, KernelCallee, KernelSpec, Plan, Procedures, ProceduresDevice, Random123, Recipe,
    Value, ValueId, _device_source_callees, _display_text, canon_id, extract, plan, prepare
# The draws (`words.jl`) and plate checks (`storage.jl`, `pairs.jl`),
# which have methods of their own in a shader.
import ReactiveKernels: random_fold, random_uniform, _random_signed_uniform, _random_index_candidate, _random_unit,
    _plate_evalpoly_ready, _plate_square_sum_usable, _plate_key, _plate_full_key, _plate_power_below

export wgsl_source, wgsl_precision, wgsl_refusals, WGSLEmissionError, WGSLSource, WGSLPrecision, WGSLRefusal, WGSLRefusals

struct WGSLTarget <: Emission.Target end
Emission.register_target!(:wgsl, WGSLTarget())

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
include("kernels.jl")
include("kernel_refusals.jl")

# Registered above for this package's own precompilation; Julia keeps nothing
# of that in another module, so each session registers it again.
__init__() = Emission.register_target!(:wgsl, WGSLTarget())

end
