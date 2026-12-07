# Plain-Enzyme reproducer; no ReactiveKernels dependency.
# Julia 1.13.1, Enzyme 0.13.221: the direct call gives [6, 3], while
# tuple packing and the generated wrapper raise EnzymeRuntimeActivityError.
# Run with: julia --project=<Enzyme environment> benchmark/enzyme_mixed_tuple_arguments.jl

module CellBuffersEnzymeTupleProbe
using Enzyme
@noinline function inner(u, rows)
    total = 0.0
    for row in rows, x in row
        total += u[1] * x + u[2]
    end
    total
end
@noinline tuple_inner(args) = inner(args[1], args[2])
through_tuple(u, rows) = tuple_inner((u, rows))
struct Wrapped{F}
    f::F
end
@inline (k::Wrapped)(args::Vararg{Any,N}) where {N} = invoke_body(k, args, Val(N))
@generated function invoke_body(k::Wrapped{F}, args::A, ::Val{N}) where {F,A<:Tuple,N}
    arguments = [:(getfield(args, $i)) for i in 1:N]
    :(Base.@inline k.f($(arguments...)))
end
u = [0.7, -0.3]
rows = [[1.0,2.0], [3.0]]
for (label,f) in (("direct",inner), ("tuple",through_tuple), ("generated",Wrapped(inner)))
    g = zeros(2)
    try
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
                        Enzyme.Duplicated(u,g), Enzyme.Const(rows))
        println("MIXED_TUPLE ", label, " OK ", g)
    catch e
        println("MIXED_TUPLE ", label, " ERROR ", typeof(e))
        showerror(stdout,e)
        println()
    end
end
end
nothing
