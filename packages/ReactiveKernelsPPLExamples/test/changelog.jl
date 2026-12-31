using Test
import ReactiveKernelsPPLExamples

@testset "The newest changelog entry matches the package version" begin
    path = joinpath(pkgdir(ReactiveKernelsPPLExamples), "CHANGELOG.md")
    versions = VersionNumber[]
    for line in eachline(path)
        heading = match(r"^## (\d+\.\d+\.\d+)\s*$", line)
        isnothing(heading) || push!(versions, VersionNumber(heading[1]))
    end
    @test !isempty(versions) && first(versions) == pkgversion(ReactiveKernelsPPLExamples)
    @test allunique(versions)
    @test issorted(versions; rev = true)
end
