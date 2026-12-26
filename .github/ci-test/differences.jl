# What `matrices.jl` and `axes.jl` compare a gradient with.

"The gradient of `f` in its argument `k`, in its shape, by central differences of fourth order."
function difference(f, args, k)
    slopes = map(eachindex(args[k])) do i
        moved(h) = (x = copy(args[k]); x[i] += h; f(args[1:k-1]..., x, args[k+1:end]...))
        h = 1e-4
        (8 * (moved(h) - moved(-h)) - (moved(2h) - moved(-2h))) / 12h
    end
    reshape(slopes, size(args[k]))
end

# What `tolerance` is relative to: the largest slope, and 1 if that is smaller.
largest_or_one(slopes) = max(1, maximum(abs, slopes; init = 0.0))
function close_to(a, b; tolerance, size_of = largest_or_one)
    size(a) == size(b) || return false
    a, b = vec(a), vec(b)
    # An infinite entry is matched by itself alone, and says nothing about the size of the others.
    limit = tolerance .* size_of(ifelse.(isfinite.(b), b, zero.(b)))
    size(limit) in ((), size(b)) && all(isfinite, limit) || error("`size_of` has to give a finite number, or one for each entry")
    all((a .== b) .| (isfinite.(b) .& (abs.(a .- b) .<= limit)))
end
"""
Whether a gradient that reuses its arrays gives the `(value, slope)` that the one which makes new ones gives, but for the
last digits: the two may add up a sum in another order. On Julia 1.12 one test had 0.07440000000000001 for 0.0744.
"""
same_with_reused(ours, (value, slope)) = typeof(ours) === typeof((value, slope)) &&
    close_to([first(ours)], [value]; tolerance = 8eps(float(typeof(value)))) && close_to(last(ours), slope; tolerance = 8eps(eltype(slope)))

"""
    like_enzyme(ours, theirs, true_ones; tolerance = 1e-11, known = tolerance, size_of = largest_or_one)

Compare the slopes `ours` with `true_ones`, known without Enzyme to the accuracy `known`,
and with those of Enzyme, `theirs`, to `tolerance`. Each is a tuple with an array per input,
also for one input. The value needs a test of its own.

Both limits are relative to `size_of(slopes)`, a number or one for each entry. The default
is blind to a slope far below 1, or far below the largest in its array: 0 passes for 3e-30.
`size_of = x -> max.(1e-40, abs.(x))` compares each entry with itself. Without a number
below it, a true slope of 0 would allow no rounding at all.

Registered Enzyme and `dogfood` do not get the same kernels wrong. Where the Enzyme of this
run misses `true_ones`, the comparison with it counts as broken and a line says so; ours
is then shown to `known` alone. With an Enzyme that is right the same call is a `@test`, so
the line and the broken check are gone.
"""
function like_enzyme(ours, theirs, true_ones; tolerance = 1e-11, known = tolerance, size_of = largest_or_one)
    # Enzyme gives one slope of its shape for each input. Any other form is a mistake of the call, not Enzyme's.
    form(slopes) = map(size, Tuple(slopes))
    @test !isempty(true_ones) && form(theirs) == form(true_ones)
    near(a, b, tolerance) = length(a) == length(b) && all(close_to(x, y; tolerance, size_of) for (x, y) in zip(a, b))
    @test near(ours, true_ones, known)
    if near(theirs, true_ones, known)
        @test near(ours, theirs, tolerance)
    else
        println("  Enzyme is wrong in \"", Test.get_testset().description, "\": ", first(string(theirs), 200), " for ", first(string(true_ones), 200))
        @test_broken near(ours, theirs, tolerance)
    end
end

"""
    ask_enzyme(enzyme, args...)

What Enzyme's gradient kernel `enzyme` gives for `args`, or `nothing` where the Enzyme of this
run refuses the kernel with an error of its own, such as an `EnzymeRuntimeActivityError`.
A line says so and the missing comparison counts as broken, as in `like_enzyme`. The
comparison with `true_ones` remains. Any other error is one of the test.
"""
function ask_enzyme(enzyme, args...)
    try
        enzyme(args...)
    catch e
        # The names of these types differ from version to version.
        occursin("Enzyme", string(typeof(e))) || rethrow()
        println("  Enzyme refuses \"", Test.get_testset().description, "\": ", nameof(typeof(e)), ", ",
            first(replace(sprint(showerror, e), r"\s+" => " "), 200))
        @test_broken false
        nothing
    end
end

"""
Whether each later call of `reused`, of `prepare_nonallocating`, gives what its first one gave, to the last
digit, and that is `ours`, of `prepare`, up to rounding. The two programs are not the same: where one sums
squares by `t + x * x`, the other can round once and not twice.
"""
function same_in_later_calls(reused, args, ours)
    calls = [map(copy, Base.invokelatest(reused, args...)) for _ in 1:3]
    # A slope can be large or tiny beside the others, so each entry stands for itself.
    near(a, b) = size(a) == size(b) && all(isequal.(a, b) .| (abs.(a .- b) .<= 1e-12 .* max.(1, abs.(b))))
    all(isequal(first(calls)), calls) && all(splat(near), zip(first(calls), ours))
end

allocated(f::F, args) where {F} = (f(args...); 0)

in32(x) = x isa Float64 ? Float32(x) : x === :V ? :V32 : x === :M ? :M32 : x === :Float64 ? :Float32 :
    x isa Expr ? Expr(x.head, map(in32, x.args)...) : x
"""
The kernel, and the same with numbers of 32 bits as `name32`, for WebGPU. The module has
the types `V` and `M` of a vector and a matrix, and `V32` and `M32`.
"""
macro both(kernel)
    short = in32(kernel)
    call = short.args[end].args[1]
    call.args[1] = Symbol(call.args[1], 32)
    esc(Expr(:block, kernel, short))
end
