module CppGenericRecurrence

using ReactiveKernels, ReactiveKernelsCpp, SHA, TOML

@kernel recurrence(x::Vector{Float64}, a::Float64) = begin
    trajectory = begin
        out = zeros(length(x))
        carry = 0.0
        for i in eachindex(x)
            carry = a * carry + x[i]
            out[i] = carry
        end
        out
    end
    total = sum(trajectory)
end

@kernel scanned(x::Vector{Float64}, a::Float64) = begin
    trajectory = scan(x; init = 0.0) do carry, item
        next = a * carry + item
        (next, next)
    end
    total = sum(trajectory)
end

digest(path) = bytes2hex(sha256(read(path)))

function generate(directory)
    out = abspath(directory)
    ispath(out) && !isempty(readdir(out)) && error("artifact directory must be new or empty: $out")
    mkpath(out)
    root = normpath(joinpath(@__DIR__, "..", ".."))
    source = joinpath(out, "generic-generated.cpp")
    write(source, cpp_source(recurrence; want = :total, name = :rk_recurrence, runtime = :portable) *
        "\n" * cpp_source(scanned; want = :total, name = :rk_scan, runtime = :portable))
    cp(joinpath(@__DIR__, "generic_enzyme.cpp"), joinpath(out, "generic_enzyme.cpp"))
    native_recurrence = prepare(recurrence; want = :total)
    native_scan = prepare(scanned; want = :total)
    cases = Any[]
    for n in (0, 1, 3, 30), a in (-0.4, 0.0, 0.7)
        x = Float64[(-1.0)^i * (0.2 + 0.07i) for i in 1:n]
        before = copy(x)
        native = native_recurrence(x, a)
        scan_value = native_scan(x, a)
        # Independent finite geometric expansion of the sum of the trajectory.
        # This is a test oracle, never an implementation or AD override.
        reference = sum((x[j] * sum((a^k for k in 0:(n-j)); init = 0.0)
                         for j in 1:n); init = 0.0)
        gradient = sum((x[j] * sum((k * a^(k-1) for k in 1:(n-j)); init = 0.0)
                        for j in 1:n); init = 0.0)
        h = 1e-6
        finite_difference = (native_recurrence(x, a+h) - native_recurrence(x, a-h)) / (2h)
        @assert isapprox(native, scan_value; atol = 1e-12, rtol = 1e-12)
        @assert isapprox(native, reference; atol = 1e-12, rtol = 1e-12)
        @assert isapprox(gradient, finite_difference; atol = 2e-8, rtol = 2e-7)
        @assert x == before
        push!(cases, Dict("n" => n, "a" => a, "x" => x,
            "native_recurrence" => native, "native_scan" => scan_value,
            "reference_value" => reference, "reference_gradient" => gradient,
            "native_finite_difference" => finite_difference))
    end
    open(joinpath(out, "cases.toml"), "w") do io
        TOML.print(io, Dict("cases" => cases))
    end
    files = ["packages/ReactiveKernelsCpp/src/cpp.jl", "packages/ReactiveKernelsCpp/src/cpp_loops.jl", "packages/ReactiveKernelsCpp/src/cpp_portable.jl",
             "benchmark/cpp_export/generic_recurrence.jl", "benchmark/cpp_export/generic_enzyme.cpp",
             "benchmark/cpp_export/export.py"]
    provenance = Dict(
        "repository_commit" => readchomp(`git -C $root rev-parse HEAD`),
        "julia_version" => string(VERSION),
        "runtime" => "portable", "lengths" => [0, 1, 3, 30],
        "generation_recipe" => "julia --startup-file=no --project=RK_ENV benchmark/cpp_export/generic_recurrence.jl NEW_OUTPUT_DIRECTORY",
        "source_sha256" => Dict(file => digest(joinpath(root, file)) for file in files),
        "artifacts_sha256" => Dict(file => digest(joinpath(out, file)) for file in
            ("generic-generated.cpp", "generic_enzyme.cpp", "cases.toml")))
    open(joinpath(out, "generation.toml"), "w") do io
        TOML.print(io, provenance)
    end
    out
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: generic_recurrence.jl NEW_OUTPUT_DIRECTORY")
    println(generate(only(ARGS)))
end

end
