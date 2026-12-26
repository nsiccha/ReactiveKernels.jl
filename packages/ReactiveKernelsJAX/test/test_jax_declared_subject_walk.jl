module JAXDeclaredSubjectWalkTests

using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# One subject's event walk through its own records (the cell of
# `jax_guarded_scan_rows`) as a kernel of its own.
@kernel function jax_declared_subject(a::Float64, base::Vector{Float64}, kinds::Vector{Int},
                                      visits::Vector{Int})
    offsets = plate(base) do x
        (a * x, 2a * x)
    end
    path = scan(kinds, visits, Ref(offsets); init = 0.5) do carry, kind, j, table
        moved = 0.75 * carry + a
        next = kind == 3 ? moved + table[j][1] : moved
        (next, next)
    end
    s = sum(path)
    return s
end

# A plate over the subjects' positions that reads each subject's rows, with
# the tables declared by their interface, as a generated program declares
# its data. The bound data's concrete types come with `types`.
@kernel function jax_declared_subjects(a::Float64, bases::AbstractVector{Vector{Float64}},
                                       types::AbstractVector{Vector{Int}},
                                       orders::AbstractVector{Vector{Int}})
    subjects = plate(eachindex(types)) do i
        jax_declared_subject(a, bases[i], types[i], orders[i])
    end
    total = sum(subjects)
    return total
end

@kernel function jax_concrete_subjects(a::Float64, bases::Vector{Vector{Float64}},
                                       types::Vector{Vector{Int}}, orders::Vector{Vector{Int}})
    subjects = plate(eachindex(types)) do i
        jax_declared_subject(a, bases[i], types[i], orders[i])
    end
    total = sum(subjects)
    return total
end

@testset "a subject walk over tables declared by their interface" begin
    have = (:a, :bases, :types, :orders)
    data = (:bases, :types, :orders)
    types = (bases = Vector{Vector{Float64}}, types = Vector{Vector{Int}},
             orders = Vector{Vector{Int}})
    declared = jax_source(jax_declared_subjects; have, want = :total, data, types,
                          plate_layout = :padded)
    concrete = jax_source(jax_concrete_subjects; have, want = :total, data, plate_layout = :padded)
    # `eachindex` of an abstractly declared table infers from the bound type,
    # so prepare_data still computes each subject's rows and the walk keeps
    # its event schedule and its choice of walks.
    @test occursin(" = _rk_subject_scan(", declared.text)
    @test occursin("def prepare_plate_layout(prepared: PreparedData, *, subject_walk: str = \"events\")",
                   declared.text)
    # The same module, except that its argument checks name each declaration.
    @test replace(declared.text, "AbstractVector{" => "Vector{") == concrete.text
    native = prepare(jax_declared_subjects; have, want = :total)
    if rk_jax_available()
        args = ([[-1.0, 0.5], [2.0], Float64[], [0.25, 1.5, -0.75]],
                [[3, 2, 3], [3], Int[], [2, 3, 3, 2]],
                [[1, -1, 1], [1], Int[], [99, 2, 3, 0]])
        for walk in ("padded", "events"), a in (0.35, -0.6)
            result = withenv("RK_JAX_SUBJECT_WALK" => walk) do
                rk_jax_evaluate(declared, "kernel", (a, args...); prepare = :arguments, grad = true)
            end
            @test result.value ≈ native(a, args...)
            # Each subject's walk is affine in a.
            @test result.grad ≈ native(1.0, args...) - native(0.0, args...)
        end
    else
        @test_skip false
    end
end

end
