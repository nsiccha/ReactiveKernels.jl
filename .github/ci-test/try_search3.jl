# One part of the search for methods that the gradient does not see, in a process that interprets the package.
folder = joinpath(@__DIR__)
run(addenv(`$(joinpath(Sys.BINDIR, "julia")) --startup-file=no --project=$(Base.active_project()) -O0 --compile=min -t1 $(joinpath(folder, "try_ways.jl"))`,
    "PART" => "3", "OF" => "6", "SECONDS_FOR" => "1500", "CALLS" => joinpath(folder, "try_ways_calls.jl")))
