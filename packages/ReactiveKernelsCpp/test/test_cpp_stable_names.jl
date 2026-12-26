module CppStableNamesTests

using ReactiveKernels, ReactiveKernelsCpp, Test
using ReactiveKernels: cpp_source

# A composed call whose typed formals the caller does not prove keeps a private
# call boundary. It was a `gensym(:checked_call)`, and Julia's gensym counter is
# process-wide, so the same program built in a fresh process and in a session
# that had built other kernels first numbered that boundary differently, and
# `cpp_source` spelled the number into the emitted C++ (`rk___checked_call_5092`
# versus `rk___checked_call_1254`): one model gave two source texts and two
# hashes (snag `cpp-source-names-73c294bc`). The emitted text now follows the
# program's structure alone: `cpp_source` drops gensym counters, and the
# boundary is named under the caller's value (`near.checked_call`), with no
# counter to drop.
@kernel checked_child(y::Float64, mu::Float64) = begin
    lp = (mu - y) * (y - mu)
end

@kernel checked_caller(y, mu) = begin
    near = checked_child(y, mu)
    far = checked_child(y, 2.0 * mu)
    total = near + far
end

# Each top-level statement is expanded when it runs, so the same program
# defined again after this one mints its boundaries from a later counter.
foreach(_ -> gensym(:unrelated), 1:20_000)

@kernel checked_caller_again(y, mu) = begin
    near = checked_child(y, mu)
    far = checked_child(y, 2.0 * mu)
    total = near + far
end

checked_names(spec) = sort!([String(v.name) for v in values(getfield(spec, :graph).values)
                             if occursin("checked_call", String(v.name))])

emit(spec, runtime) = cpp_source(spec; want = :total, name = :checked_total, runtime,
                                 types = (; y = Float64, mu = Float64))

@testset "cpp_source emits one text for one program whatever ran before it" begin
    # Both definitions name their boundaries after the caller's values,
    # although the second was expanded after 20,000 more gensyms.
    @test checked_names(checked_caller) == checked_names(checked_caller_again) ==
          ["far.checked_call", "near.checked_call"]
    for runtime in (:exceptions, :portable)
        first_source = emit(checked_caller, runtime)
        @test emit(checked_caller_again, runtime) == first_source
        # Both boundaries are emitted under their callers' names.
        @test occursin("auto rk_near_checked_call = ", first_source)
        @test occursin("auto rk_far_checked_call = ", first_source)
        @test !occursin(r"checked_call_\d", first_source)
    end
end

# `_cpp_name!` searched for a base's least free number from 1 on every call,
# so minting k names of one base took k^2/2 lookups: an emission that minted
# 1.69M `rk_argument` names ran for hours (snag `cpp-name-quadrat-6ee3ae1a`).
# The search now starts at the number the base last got, and gives the same
# names: `taken` only grows, so every number below it is still taken.
@testset "cpp_source mints a fresh name in constant time, as the scan from 1 named it" begin
    function scanned!(taken, name)
        base = "rk_" * replace(ReactiveKernels._stable_generated_name(name), r"[^a-zA-Z0-9_]" => "_")
        candidate, n = base, 1
        while candidate in taken
            n += 1
            candidate = base * "_" * string(n)
        end
        push!(taken, candidate)
        candidate
    end
    ctx, taken = ReactiveKernelsCpp._CppContext(), Set{String}()
    reserve!(names...) = (push!(ctx.taken, names...); push!(taken, names...))
    # Names taken outside `_cpp_name!` before and between the minted ones, and
    # bases whose own names are another base's numbered names (`x_2`, `x_3`).
    reserve!("rk_context", "rk_argument_3", "rk_x_3")
    sequence = Any[:argument, :x, :argument, :x_2, :x, :argument, :argument_2, gensym(:x), :x,
                   :argument, :x, :x_3, :x, gensym(:argument), :argument]
    minted = String[]
    for (i, name) in enumerate(sequence)
        i == 8 && reserve!("rk_argument_6", "rk_x_7")
        push!(minted, ReactiveKernelsCpp._cpp_name!(ctx, name))
        @test minted[end] == scanned!(taken, name)
    end
    @test allunique(minted)
    @test ctx.taken == taken
    # Positive control: the sequence reaches past reserved and colliding names.
    @test "rk_argument_7" in minted && "rk_x_8" in minted && "rk_x_3_2" in minted

    # 50,000 names of one base: the scan from 1 took minutes (1.25e9 lookups;
    # 20,000 names took 54 s on gordito), now about a tenth of a second.
    ctx = ReactiveKernelsCpp._CppContext()
    ReactiveKernelsCpp._cpp_name!(ctx, :argument)
    elapsed = @elapsed for _ in 2:50_000
        ReactiveKernelsCpp._cpp_name!(ctx, :argument)
    end
    @test ReactiveKernelsCpp._cpp_name!(ctx, :argument) == "rk_argument_50001"
    @test elapsed < 10
end

end
