module TestBackEndPackages

# The tests of the back ends that are packages of their own, on each system and
# Julia version this suite runs on. On Linux with Julia 1.10 the package job of
# `.github/workflows/test.yml` runs them, so this file leaves them out there.
const BACK_ENDS = (
    "ReactiveKernelsCpp",
    "ReactiveKernelsFlatPPL",
    "ReactiveKernelsJS",
    "ReactiveKernelsWGSL",
)

if Sys.islinux() && VERSION < v"1.11-"
    @info "The back ends' tests are left out here; packages/test.jl runs them" BACK_ENDS
else
    for package in BACK_ENDS
        runner = joinpath(@__DIR__, "..", "packages", package, "test", "runtests.jl")
        # Each in a module of its own, since they define the same names. `ARGS` is empty
        # there: this suite's arguments are not names of a package's test files.
        include_string(@__MODULE__, "module $(package)Tests\nconst ARGS = String[]\ninclude($(repr(runner)))\nend")
    end
end

end
