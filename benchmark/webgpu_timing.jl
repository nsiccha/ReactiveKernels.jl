# The kernel of docs/src/webgpu-timing.md in Julia, for the page's 4,000 subjects,
# to set beside the server's column of that page:
#
#     julia --project=<an environment with ReactiveKernels> --threads=4 benchmark/webgpu_timing.jl
#
# The column itself is the page's button, pressed in Chrome on the server.
using ReactiveKernels, Dates

page = read(joinpath(@__DIR__, "..", "docs", "src", "webgpu-timing.md"), String)
include_string(Main, match(r"(?ms)^```@example timing\n(.*?)^```", page).captures[1], "webgpu-timing.md")

function simulate(kernel, subjects, given, times)
    n = length(subjects)
    curve, auc, top = Matrix{Float64}(undef, length(times), n), Vector{Float64}(undef, n), Vector{Float64}(undef, n)
    Threads.@threads for i in 1:n
        s = subjects[i]
        curve[:, i], auc[i], top[i] = kernel(s.cl, s.v1, s.q, s.v2, s.ka, 100.0, given, times)
    end
    (; curve, auc, top)
end

spread(from, to, i, n) = from + (to - from) * (i - 1) / n
subjects = [(cl = spread(3, 7, i, 4000), v1 = spread(20, 40, i, 4000), q = spread(4, 10, i, 4000),
             v2 = spread(40, 80, i, 4000), ka = spread(0.3, 2.3, i, 4000)) for i in 1:4000]
kernel = prepare(subject; want = (:curve, :auc, :top))
given, times = collect(0.0:24.0:144.0), collect(0.0:0.4:192.0)

simulate(kernel, subjects, given, times)
runs = sort([@elapsed(simulate(kernel, subjects, given, times)) for _ in 1:21])
println(today(), "  ", Sys.cpu_info()[1].model, "  ReactiveKernels ", pkgversion(ReactiveKernels), "  Julia ", VERSION)
println(Threads.nthreads(), " threads: median ", round(1000 * runs[11]; digits = 1), " ms, fastest ", round(1000 * runs[1]; digits = 1), " ms")
