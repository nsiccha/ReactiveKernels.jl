module JAXHelperNameTests
# No local of a function shares the name of a module-level helper it calls
# (snag reactivekernels-cb4072bb). A guarded helper's variant (`def cnt_3(w,
# active)`) can be named while translating another helper (`twice`) that a
# lazy branch calls. The kernel calling `twice` already has locals then (`cnt_2
# = cnt(w)` before the branch), and a later arm of the same kernel calls the
# variant too. Before 0.2.106 the variant avoided only the names of the helper
# it was translated in, took the kernel's `cnt_2`, and the arm called that
# array: `TypeError: 'ArrayImpl' object is not callable` on every input
# (`'DynamicJaxprTracer' object is not callable` under `jax.jit`).
using ReactiveKernels, Test
using ReactiveKernels: @kernel, @traceable
include("jax_python.jl")

@traceable cnt(w) = sum(ifelse.(w .> 0.0, 1, 0))
@traceable twice(w) = 2.0 * cnt(w)
@traceable thrice(w) = 1.5 * twice(w)

# The reporter's kernel: the variant of `cnt` is named inside `twice`.
@kernel jax_helper_names_pick(w) = begin
    out = cnt(w) == 3 ? twice(w) : (cnt(w) == 4 ? 2.0 : 3.0)
end
# Two helpers deep: `cnt`'s variant is named inside `twice`, inside `thrice`.
@kernel jax_helper_names_deep(w) = begin
    out = cnt(w) == 3 ? thrice(w) : (cnt(w) == 4 ? twice(w) : 3.0)
end

const TYPES = (; w = Vector{Float64})
const INPUTS = ([1.0, 0.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0])

# The names a module's functions bind as locals and those it defines at
# module level (`def name(`), by function.
function python_names(text)
    defs = Set{String}(m[1] for m in eachmatch(r"(?m)^def ([A-Za-z_][A-Za-z0-9_]*)\(", text))
    assigned = Set{String}(m[1] for m in eachmatch(r"(?m)^ +([A-Za-z_][A-Za-z0-9_]*) = ", text))
    defs, assigned
end

@testset "jax_source: a guarded helper's variant shadows no local of its callers" begin
    for (name, kernel, expected) in (("pick", jax_helper_names_pick, (6.0, 2.0, 3.0)),
                                     ("deep", jax_helper_names_deep, (9.0, 8.0, 3.0)))
        @testset "$name" begin
            native = prepare(kernel; have = (:w,), want = :out)
            src = jax_source(kernel; have = (:w,), want = :out, types = TYPES)
            defs, assigned = python_names(string(src))
            @test isempty(intersect(defs, assigned))
            @test native.(INPUTS) == expected
            if rk_jax_available()
                for w in INPUTS, jit in (true, false)
                    @test rk_jax_evaluate(src, :kernel, (w,); jit).value == native(w)
                end
            end
        end
    end
end

end
