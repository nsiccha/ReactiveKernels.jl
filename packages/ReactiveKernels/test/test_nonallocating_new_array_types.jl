using Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

# Each derivative gets its own process. Even when the value and slope are
# right, an unrepaired Enzyme can have written Float64 products through a
# Float32 buffer, also with --check-bounds=yes. See the Enzyme-only
# benchmark/repro_enzyme_broadcast_element_type.jl.
if NEW_ARRAY_REFUSED || NEW_ARRAY_REPAIRED
    @testset "a stored Float32 array and a Float64 result in $mode mode" for mode in ("forward", "reverse")
        file = joinpath(@__DIR__, "fixtures", "check_new_array_type.jl")
        expected = NEW_ARRAY_REFUSED ? "refusal" : "repaired"
        cmd = `$(Base.julia_cmd()) --startup-file=no --check-bounds=yes
               --project=$(Base.active_project()) $file $mode $expected $(pathof(Enzyme))`
        @test success(run(ignorestatus(cmd)))
    end
end
