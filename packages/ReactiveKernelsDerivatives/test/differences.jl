# What `matrices.jl` and `axes.jl` compare a gradient with.

"The gradient of `f` in its argument `k`, by central differences of fourth order."
function difference(f, args, k)
    map(eachindex(args[k])) do i
        moved(h) = (x = copy(args[k]); x[i] += h; f(args[1:k-1]..., x, args[k+1:end]...))
        h = 1e-4
        (8 * (moved(h) - moved(-h)) - (moved(2h) - moved(-2h))) / 12h
    end
end

close_to(a, b; tolerance) = length(a) == length(b) && all(abs.(vec(a) .- vec(b)) .<= tolerance * max(1, maximum(abs, b; init = 0.0)))

"""
    like_enzyme(ours, theirs, true_ones; tolerance = 1e-11, known = tolerance)

Compare the slopes `ours` with `true_ones`, known without Enzyme to the accuracy `known`,
and with those of Enzyme, `theirs`, to `tolerance`. Each is a tuple with an array per input.

Registered Enzyme and `dogfood` do not get the same kernels wrong. Where the Enzyme of this
run misses `true_ones`, the comparison with it counts as broken and a line says so. With an
Enzyme that is right the same call is a `@test`, so the line and the broken check are gone.
"""
function like_enzyme(ours, theirs, true_ones; tolerance = 1e-11, known = tolerance)
    near(a, b, tolerance) = length(a) == length(b) && all(close_to(x, y; tolerance) for (x, y) in zip(a, b))
    @test near(ours, true_ones, known)
    if near(theirs, true_ones, known)
        @test near(ours, theirs, tolerance)
    else
        println("  Enzyme is wrong in \"", Test.get_testset().description, "\": ", first(string(theirs), 200), " for ", first(string(true_ones), 200))
        @test_broken near(ours, theirs, tolerance)
    end
end

allocated(f::F, args) where {F} = @allocated f(args...)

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
