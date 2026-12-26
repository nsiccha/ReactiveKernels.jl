using ReactiveKernels, ReactiveKernelsCpp

# A transit chain as long as its state: fresh storage in every evaluation of
# the right-hand side, a loop over a runtime length and a vector parameter.
# The storage takes the type of a product of its inputs, so this one
# definition also serves native Julia, whose bridge evaluates the right-hand
# side on dual numbers (ode_reverse_native.jl).
@traceable function ode_reverse_chain(t, y, rates)
    dy = fill(zero(rates[1] * y[1]), length(y))
    dy[1] = -rates[1] * y[1]
    for i in 2:length(y)
        dy[i] = rates[i - 1] * y[i - 1] - rates[i] * y[i]
    end
    dy
end
@kernel ode_reverse(initial::Vector{Float64}, rates::Vector{Float64}, t1::Float64) = begin
    values = rk_ode_rk45_tol(ode_reverse_chain, initial, 0.0, [t1], 1e-8, 1e-8, 100000, rates)
    result = values[1, length(initial)]
end

# The same chain with every output time, tolerance and the step limit a
# runtime input, and the whole solution returned in column order.
@traceable function ode_reverse_flat(values)
    out = zeros(length(values))
    for k in eachindex(out)
        out[k] = values[k]
    end
    out
end
@kernel ode_reverse_outputs(initial::Vector{Float64}, rates::Vector{Float64}, times::Vector{Float64},
                            rtol::Float64, atol::Float64, mx::Int64) = begin
    values = rk_ode_rk45_tol(ode_reverse_chain, initial, 0.0, times, rtol, atol, mx, rates)
    flat = ode_reverse_flat(values)
end
# One solve per observation inside a data-length loop, as a likelihood over
# independent rows makes them.
@traceable function ode_reverse_total(rates, uppers)
    total = 0.0
    for i in eachindex(uppers)
        values = rk_ode_rk45_tol(ode_reverse_chain, [1.0, 0.0], 0.0, [uppers[i]], 1e-6, 1e-6, 1000000, rates)
        total += log(values[1, 2])
    end
    total
end
@kernel ode_reverse_rows(rates::Vector{Float64}, uppers::Vector{Float64}) = begin
    result = ode_reverse_total(rates, uppers)
end

function ode_reverse_write(directory)
    for runtime in (:exceptions, :portable)
        write(joinpath(directory, "ode-reverse-$runtime.cpp"),
              cpp_source(ode_reverse; want = :result, name = :ode_reverse, runtime) * "\n" *
              cpp_source(ode_reverse_outputs; want = :flat, name = :ode_reverse_outputs, runtime) * "\n" *
              cpp_source(ode_reverse_rows; want = :result, name = :ode_reverse_rows, runtime))
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: ode_reverse.jl OUTPUT_DIRECTORY")
    ode_reverse_write(only(ARGS))
end
