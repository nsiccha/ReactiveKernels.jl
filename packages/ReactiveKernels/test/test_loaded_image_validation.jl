using Test

# ReactiveKernels caches compiled code in its package image. When Julia loads
# the image, it discards every cached function that calls something a package
# loaded before it has since given another matching method: `count` of a value
# inference could not type once SparseArrays is loaded, `Expr(x.head, …)` with
# an untyped head once REPL is. The process then compiles that function, and
# every one that calls it, again. Beside Enzyme that was 2,300 of our
# functions, and Julia's own type inference with them (10 s of the first model).
#
# From Julia 1.12 on the loader's log names every such call, so this needs no
# list of the methods other packages define; `test_image_invalidation.jl` and
# `test_symbol_invalidation.jl` read the log of Julia 1.10, which does not.

"""What `script` prints in a fresh process: the functions whose cached code was
discarded, each with the call. The test's log says what to write instead."""
function lost_places(script)
    out = read(`$(Base.julia_cmd()) --startup-file=no
               --project=$(Base.active_project()) -e $script`, String)
    isempty(out) || println(out, """
        These functions are compiled again in every session. In code that prepares a
        kernel, write `_any_of(f, xs)` and `_all_of(f, xs)` in place of `any(f, xs)` and
        `all(f, xs)` over a list, and `push!` onto a new list in place of `[a; b; c]`.
        `src/construction_iteration.jl` has these and other such helpers.""")
    out
end

# How many functions of ReactiveKernels have compiled code, and for how many
# none of it can be used, after `load` in a fresh process.
function lost_code(load)
    script = load * raw"""

        usable(c, world) = c.max_world >= world || isdefined(c, :next) && usable(c.next, world)
        function count_code()
            total, lost, world = 0, 0, Base.get_world_counter()
            for name in names(ReactiveKernels; all = true)
                isdefined(ReactiveKernels, name) || continue
                f = getfield(ReactiveKernels, name)
                f isa Function && parentmodule(f) === ReactiveKernels || continue
                for m in methods(f), code in Base.specializations(m)
                    code isa Core.MethodInstance && isdefined(code, :cache) || continue
                    total += 1
                    usable(code.cache, world) || (lost += 1)
                end
            end
            print(total, " ", lost)
        end
        Base.invokelatest(count_code)
        """
    parse.(Int, split(read(`$(Base.julia_cmd()) --startup-file=no
                            --project=$(Base.active_project()) -e $script`, String)))
end

@testset "cached code beside other packages" begin
# On both Julia versions. The limits come from a count on 0.2.489, before the
# repair in 0.2.496, with SparseArrays and with Enzyme as the other package:
#
#     functions of ours without usable code   Julia 1.12.7      Julia 1.10.14
#     compiled                                11,567            11,241
#     alone                                   521               66
#     the other package loaded first          2,577 and 2,596   69 and 69
#     the other package loaded afterwards     1,471 and 1,508   69 and 69
#
# On Julia 1.12.7 a first small kernel then took 19 to 35 s, and 1.3 to 1.6 s
# with the repair, which loses 2 more functions than alone in each order. One
# in a hundred, about 115, lies between those 2 and the 950 of 0.2.489.
@testset "the compiled code can be used in each load order" begin
    total, alone = lost_code("using ReactiveKernels")
    @test total > 5_000
    @test alone < total ÷ 10
    for load in ("using SparseArrays, ReactiveKernels", "using ReactiveKernels; using SparseArrays")
        found, lost = lost_code(load)
        @test (load, found >= total, lost <= alone + total ÷ 100) == (load, true, true)
    end
end
if VERSION >= v"1.12"
    # Alone, a method of this package itself can match a call in its cached code.
    @testset "loading $label discards no cached code" for (label, before) in (
            ("alone", ""), ("beside other packages", "using Enzyme, SparseArrays\n"))
        script = before * raw"""
            const Reinfer = isdefined(Base, :ReinferUtils) ? Base.ReinferUtils : Base.StaticData
            const LOG = Reinfer.debug_method_invalidation(true)::Vector{Any}
            using ReactiveKernels
            Reinfer.debug_method_invalidation(false)
            definition(x) = x isa Core.CodeInstance ? definition(x.def) :
                x isa Core.MethodInstance ? x.def : hasproperty(x, :def) ? definition(x.def) : x
            # A call whose methods changed, and the caller that a discarded
            # callee takes with it.
            changed, callee = IdDict{Any,Vector{Any}}(), IdDict{Any,Any}()
            let i = 1
                while i < length(LOG)
                    if LOG[i+1] == "insert_backedges_callee"
                        push!(get!(changed, LOG[i+2], []), (LOG[i], LOG[i+3])); i += 4
                    elseif LOG[i+1] == "method_globalref"
                        i += 4
                    elseif LOG[i+1] == "verify_methods"
                        callee[LOG[i]] = LOG[i+2]; i += 3
                    else
                        i += 1
                    end
                end
            end
            # The log names calls at all: other packages' images have some.
            @assert !isempty(changed)
            # `Main` is the parent of `Base`, so a module is looked for on the way up.
            inside(m, owner) = m === owner || (p = parentmodule(m); p !== m && inside(p, owner))
            # LinearAlgebra is one of them: Base's `cat` asks for the `axes` of its factors.
            julias(m) = inside(m, Base) || inside(m, Core) || nameof(Base.moduleroot(m)) === :LinearAlgebra
            @assert julias(Base.Iterators) && julias(Core.Compiler) && !julias(ReactiveKernels)
            # Enzyme 0.13.233 repeats `ndims` and `eltype` of `AbstractArray` for its
            # `TupleArray`. Those methods are redundant, and our Enzyme has removed them.
            redundant(m) = m isa Method && nameof(m.module) === :Enzyme &&
                m.name in (:ndims, :eltype) && occursin("TupleArray", string(m.sig))
            # The call is ours if only functions of Julia stand between it and
            # one of ours: Julia compiled them for the types we passed.
            sites = Dict{String,Vector{String}}()
            for code in keys(callee)
                method = definition(code)
                method isa Method && inside(method.module, ReactiveKernels) || continue
                at, seen = code, Base.IdSet{Any}()
                while !haskey(changed, at) && haskey(callee, at) && !(at in seen)
                    push!(seen, at)
                    at = callee[at]
                    m = definition(at)
                    m isa Method && julias(m.module) || (at = nothing; break)
                end
                haskey(changed, at) || continue
                # A workload of the image runs nowhere else.
                startswith(string(method.name), "_precompile") && continue
                all(((_, matches),) -> all(redundant, matches), changed[at]) && continue
                calls = get!(sites, string(method.name, " at ", basename(string(method.file)), ":", method.line), String[])
                for (call, matches) in changed[at]
                    all(redundant, matches) && continue
                    push!(calls, string(first(replace(string(call), r"\s+" => " "), 200), " now matches ",
                        join((first(string(m isa Method ? m : definition(m)), 200) for m in matches), " and ")))
                end
            end
            for site in sort!(collect(keys(sites)))
                println(site)
                foreach(call -> println("    ", call), unique(sites[site]))
            end
            """
        @test lost_places(script) == ""
    end

    # The other order: a package loaded after ReactiveKernels defines a method
    # that matches a call in a cached function of ours, such as `IteratorSize`
    # of a generator inference could not type. Julia logs the whole chain.
    @testset "packages loaded afterwards discard no cached code" begin
        script = raw"""
            const LOG = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)::Vector{Any}
            using ReactiveKernels
            const START = length(LOG) + 1
            using Enzyme, SparseArrays
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            definition(x) = x isa Core.CodeInstance ? definition(x.def) :
                x isa Core.MethodInstance ? x.def : hasproperty(x, :def) ? definition(x.def) : x
            # `Main` is the parent of `Base`, so a module is looked for on the way up.
            inside(m, owner) = m === owner || (p = parentmodule(m); p !== m && inside(p, owner))
            # LinearAlgebra is one of them: Base's `cat` asks for the `axes` of its factors.
            julias(m) = inside(m, Base) || inside(m, Core) || nameof(Base.moduleroot(m)) === :LinearAlgebra
            @assert julias(Base.Iterators) && julias(Core.Compiler) && !julias(ReactiveKernels)
            # Enzyme 0.13.233 repeats `ndims` and `eltype` of `AbstractArray` for its
            # `TupleArray`. Those methods are redundant, and our Enzyme has removed them.
            redundant(m) = m isa Method && nameof(m.module) === :Enzyme &&
                m.name in (:ndims, :eltype) && occursin("TupleArray", string(m.sig))
            sites, pending, chain, discarded = Dict{String,Set{String}}(), Any[], Any[], 0
            let i = START
                while i < length(LOG)
                    entry, note = LOG[i], LOG[i+1]
                    if (entry isa Core.MethodInstance || entry isa Core.CodeInstance) && note isa Integer
                        # `note` is the depth of `entry` below the call whose methods changed.
                        global discarded += 1
                        resize!(chain, clamp(note - 1, 0, length(chain)))
                        push!(chain, entry)
                        method = definition(entry)
                        # The call is ours if only functions of Julia stand between.
                        method isa Method && inside(method.module, ReactiveKernels) &&
                            !startswith(string(method.name), "_precompile") &&
                            all(x -> (m = definition(x); m isa Method && julias(m.module)), chain[1:end-1]) &&
                            push!(pending, (method, first(chain)))
                        i += 2
                    elseif entry isa Method && note isa String
                        redundant(entry) || for (method, call) in pending
                            push!(get!(Set{String}, sites, string(method.name, " at ", basename(string(method.file)), ":", method.line)),
                                string(first(replace(string(call), r"\s+" => " "), 200), " now matches ", first(string(entry), 200)))
                        end
                        empty!(pending); empty!(chain)
                        i += 2
                    else
                        i += 1
                    end
                end
            end
            # The log has entries at all: the packages discard code of others.
            @assert discarded > 0
            for site in sort!(collect(keys(sites)))
                println(site)
                foreach(call -> println("    ", call), sites[site])
            end
            """
        @test lost_places(script) == ""
    end
end
end
