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
