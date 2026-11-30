# Specializations of table and reader construction per new program, on any
# source tree (the methods counted exist before and after todo 181xtys).
# Three kernels with different plate cells, so each has its own types; a
# method independent of those types gains no specialization after the first.
using ReactiveKernels
const RK = ReactiveKernels

@kernel _control_doubled(position, data) = begin
    cells = plate(data) do x
        2.0 * x
    end
    result = position .* sum(cells)
    return result
end
@kernel _control_shifted(position, data) = begin
    cells = plate(data) do x
        x + 1.0
    end
    result = position .* sum(cells)
    return result
end
@kernel _control_squared(position, data) = begin
    cells = plate(data) do x
        x * x
    end
    result = position .* sum(cells)
    return result
end

specializations(m::Method) = count(!isnothing, Base.specializations(m))
specializations(f) = sum(specializations, methods(f))
entry = which(vectorize, (RK.PreparedKernel,))
counted = (; native_table = () -> specializations(RK._native_table),
           vectorize_kwcall = () -> specializations(which(Core.kwcall,
               (NamedTuple, typeof(vectorize), RK.PreparedKernel))),
           vectorize_body = () -> specializations(Base.bodyfunction(entry)),
           _vectorize = () -> specializations(RK._vectorize),
           position_schedule = () -> specializations(RK._position_schedule),
           batch_output_mode = () -> specializations(RK._batch_output_mode))
position, data = [1.0, 2.0, 3.0], [1.0, 2.0, 4.0]
for (i, kernel) in enumerate((_control_doubled, _control_shifted, _control_squared))
    for schedule in (nothing, NativeScheduling(; chunk_size = 1))
        reader = vectorize(prepare(kernel); batched = :position, reuse = true, schedule)
        reader(position, data)
    end
    println("CONTROL\tafter kernel $i\t", join(("$k=$(f())" for (k, f) in pairs(counted)), "\t"))
end
