module FreshTableCompilationTests
using ReactiveKernels, Test
const RK = ReactiveKernels

@kernel _fresh_table_doubled(position, data) = begin
    cells = plate(data) do x
        2.0 * x
    end
    result = position .* sum(cells)
    return result
end
@kernel _fresh_table_shifted(position, data) = begin
    cells = plate(data) do x
        x + 1.0
    end
    result = position .* sum(cells)
    return result
end
@kernel _fresh_table_squared(position, data) = begin
    cells = plate(data) do x
        x * x
    end
    result = position .* sum(cells)
    return result
end

@testset "a new program's plate and reader construction compile nothing typed by its tables" begin
    # A kernel's type holds its whole operation table, and each new model has
    # new operation types. Table pruning, the authored plate operation, the
    # workers' residual and the `vectorize` entry read only the table's values
    # or the kernel's fields; specialized on those types, they compiled again
    # for every new model (about 2 s of LLVM optimization in a web-simulator
    # first view, todo 181xtys).
    count_specializations(f) = sum(m -> count(!isnothing, Base.specializations(m)), methods(f))
    entry = which(vectorize, (RK.PreparedKernel,))
    kwentry = which(Core.kwcall, (NamedTuple, typeof(vectorize), RK.PreparedKernel))
    counted() = (map(count_specializations, (RK._native_table, RK._authored_plate_op,
                     RK._scheduled_residual, RK._vectorize, RK._position_schedule,
                     RK._batch_output_mode, Base.bodyfunction(entry))),
                 count(!isnothing, Base.specializations(kwentry)))
    position, data = [1.0, 2.0, 3.0], [1.0, 2.0, 4.0]
    readers(kernel) = map((nothing, NativeScheduling(; chunk_size = 1))) do schedule
        vectorize(prepare(kernel); batched = :position, reuse = true, schedule)
    end
    for reader in readers(_fresh_table_doubled)
        @test reader(position, data) == position .* sum(2.0 .* data)
    end
    before = counted()
    kernels = (_fresh_table_shifted, _fresh_table_squared)
    @test typeof(prepare(kernels[1])) !== typeof(prepare(kernels[2]))
    for (kernel, cell) in zip(kernels, (x -> x + 1.0, x -> x * x)), reader in readers(kernel)
        @test reader(position, data) == position .* sum(cell.(data))
    end
    @test counted() == before
end

end
