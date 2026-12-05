module ADExceptionTests
using ReactiveKernels, Test

struct ThrowingExemplar{T}
    value::T
end
(call::ThrowingExemplar)() = throw(DomainError(call.value, "exemplar did not evaluate"))

@testset "compact AD diagnostics preserve the original exception" begin
    original, trace = try
        ThrowingExemplar(1.0)()
        nothing, nothing
    catch err
        err, catch_backtrace()
    end
    captured = ReactiveKernels._ad_exemplar_exception(original, trace)
    @test captured.ex === original
    rendered = sprint(showerror, captured)
    @test occursin("DomainError with 1.0", rendered)
    @test occursin("exemplar did not evaluate", rendered)
    @test occursin("test_ad_exception.jl", rendered)
    @test !occursin("ThrowingExemplar{", rendered)
end
end
