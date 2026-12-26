# Statements inside a plate in a lazy place: draws and writes are refused there too.
module LazyPlates
using ReactiveKernels, Random
const V = Vector{Float64}
for (name, ex) in pairs((;
    draw = :(@kernel k(a::Float64, x::V) = begin total = a > 0 ? sum(plate(x) do v; v * randn(); end) : 0.0 end),
    draw_statement = :(@kernel k(a::Float64, x::V) = begin total = a > 0 ? sum(plate(x) do v; e = randn(); v * e; end) : 0.0 end),
    draw_in_function = :(@kernel k(a::Float64, x::V) = begin g(s) = sum(plate(x) do v; v * s * rand(); end); total = g(a) end),
    write_arm = :(@kernel k(a::Float64, x::V) = begin total = a > 0 ? sum(plate(x) do v; x[1] = 2v; v; end) : 0.0 end),
    write_function = :(@kernel k(a::Float64, x::V) = begin g(s) = sum(plate(x) do v; x[1] = s; v; end); total = g(a) end),
    write_loop = :(@kernel k(a::Float64, x::V) = begin total = begin s = 0.0; for i in 1:2; s += sum(plate(x) do v; x .*= 2; v * i; end); end; s end end),
    pure = :(@kernel k(a::Float64, x::V) = begin total = a > 0 ? sum(plate(x) do v; b = v * a; b + 1; end) : 0.0 end)))
    m = Module(name)
    Core.eval(m, :(using ReactiveKernels; const V = Vector{Float64}))
    try
        k = Core.eval(m, ex); x = [1.0, 2.0]
        r = Base.invokelatest(() -> prepare(m.k; want = :total)(2.0, x))
        println("VERDICT lazy_", name, " accepted, ", r, ", x = ", x)
    catch e
        println("VERDICT lazy_", name, " refused: ", first(replace(sprint(showerror, e), "\n" => " "), 230))
    end
end
end
error("compare the verdicts with main")
