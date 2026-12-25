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
