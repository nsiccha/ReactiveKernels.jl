module FourierSourceTests

using ReactiveKernels, Test
import ReactiveKernels.Emission: has_recorded_source

# The docs and packages environments supply FourierTools with plan_czt.
if Base.find_package("FourierTools") === nothing
    @test_skip "FourierTools is unavailable"
else
    import FourierTools as FT

    @testset "read FourierTools source after loading the extension" begin
        # Registration itself succeeded even when the first keyword lookup
        # read an undefined signature constant.
        types = (Vector{ComplexF64}, Tuple{Float64}, Tuple{Int}, Tuple{Int})
        for (f, arities) in ((FT.plan_czt, 3:4), (FT.czt, 2:4))
            for n in arities
                args = types[1:n]
                # Shorter calls forward to another method with positional defaults.
                expected = n == 4 ? true : nothing
                @test has_recorded_source(f, args) === expected
                @test has_recorded_source(f, args; keywords = (remove_wrap = Bool,)) === expected
                source = ReactiveKernels._traceable_keyword_source(typeof(f), args...)
                @test source[3] === FT
                @test source[4] == which(f, Tuple{args...}).sig
                kw = typeof((remove_wrap = false,))
                @test source[8] == which(Core.kwcall, Tuple{kw,typeof(f),args...}).sig
            end
        end
        helper = FT._czt_initial
        types = (Int, ComplexF64, ComplexF64)
        source = ReactiveKernels._traceable_source(typeof(helper), types...)
        @test source[3] === FT
        @test source[4] == which(helper, Tuple{types...}).sig
        @test has_recorded_source(helper, types) === true
    end
end

end
