# For the gradients that WebGPU did not take when their test was written.

"""
    shader_unless(isknown, kernel, args...)

What `wgsl_source` prints for the kernel, or `nothing` where it throws an error for which
`isknown` is true. Any other error is one of the test. The caller checks a shader as it
checks those of its other kernels, so the printer's next step breaks no row here.
"""
function shader_unless(isknown, kernel, args...)
    try
        ReactiveKernelsWGSL.wgsl_source(kernel, args...)::ReactiveKernelsWGSL.WGSLSource
    catch refusal
        isknown(refusal) || rethrow()
        nothing
    end
end
