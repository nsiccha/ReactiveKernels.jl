# Run by `test_generator_locks.jl` in a process of its own with two threads.
using ReactiveKernels, Test
const RK = ReactiveKernels
Threads.nthreads() == 2 || error("run with --threads=2")

# Every `ReentrantLock` this package keeps in a global, or in a field of one, and
# the lock that a task loading a package holds.
function shared_locks()
    found = Base.IdSet{ReentrantLock}((Base.require_lock,))
    for name in names(RK; all = true)
        isdefined(RK, name) || continue
        value = getglobal(RK, name)
        value isa ReentrantLock && push!(found, value)
        value isa Union{Module,Type,Function} && continue
        for i in 1:nfields(value)
            isdefined(value, i) || continue
            field = getfield(value, i)
            field isa ReentrantLock && push!(found, field)
        end
    end
    collect(found)
end

# A source record and a law's endpoint that nothing has inferred yet: `offset`
# is new to both.
source_record(offset) =
    RK._kernel_compiled_source((; a = 2.0), :((x,) -> a * x + $offset), @__MODULE__)
function law_endpoint(offset)
    law = gensym(:law)
    @eval @kernel $law(location::Float64, scale::Float64) = begin
        logpdf(x::Float64)::Float64 = begin
            z::Float64 = (x - location) / scale
            -0.5 * z^2 - $offset
        end
    end
    Base.invokelatest(getglobal(@__MODULE__, law), 1.0, 0.5).logpdf
end
# An endpoint that calls its law's child in a branch. The generator prepares the
# child there, which asks for the preferences.
function branching_endpoint(offset)
    child, scaled, law = gensym(:child), gensym(:scaled), gensym(:law)
    @eval @kernel $child() = begin
        logpdf(z::Float64)::Float64 = -0.5 * z^2 - $offset
    end
    @eval @kernel $scaled(standard, location::Float64, scale::Float64) = begin
        logpdf(x::Float64)::Float64 = scale > 0 ? standard.logpdf((x - location) / scale) : -Inf
    end
    @eval @kernel $law = $scaled($child)
    Base.invokelatest(getglobal(@__MODULE__, law), 1.0, 0.5).logpdf
end
inferred(f) = Core.Compiler.return_type(f, Tuple{Float64})

within(done, seconds) = (deadline = time() + seconds;
    while !done() && time() < deadline; GC.safepoint(); end; done())

# What inference finds for `f`, asked by another task. With `held`, this task
# holds every one of those locks meanwhile, and does not yield. The asking
# task then waits for a lock once more: one that was refused a task switch
# before could still be queued to run, and failed there.
function inferred_beside(f; held)
    locks = held ? shared_locks() : ReentrantLock[]
    later = ReentrantLock()
    answered, stop = Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false)
    # Julia refuses a task switch only where it finds another task to run.
    others = [Threads.@spawn(while !stop[]; yield(); end) for _ in 1:2]
    foreach(lock, locks)
    lock(later)
    asking = Threads.@spawn begin
        T = Base.invokelatest(inferred, f)
        answered[] = true
        lock(() -> nothing, later)
        T
    end
    in_time = within(() -> answered[], 60)
    foreach(unlock, locks)
    unlock(later)
    T = fetch(asking)
    stop[] = true
    foreach(wait, others)
    (; T, in_time)
end

@testset "a generator waits for no lock" begin
    @test length(shared_locks()) > 5
    makers = (source_record, law_endpoint, branching_endpoint)
    foreach(make -> Base.invokelatest(inferred, Base.invokelatest(make, 0.0)), makers)
    @testset "$make, locks held: $held" for (k, make) in enumerate(makers), held in (false, true)
        f = Base.invokelatest(make, k + held / 2)
        @test inferred_beside(f; held) == (T = Float64, in_time = true)
        @test Base.invokelatest(f, 3.0) isa Float64
    end
end

# Reading a preference takes the loading lock, and a generator can be the first to
# ask for one. That it was is seen from the caches it filled.
@testset "a preference that nothing has read yet" begin
    caches = (RK._TYPE_STABILITY_PREFERENCES..., RK._SIMPLIFY.preference,
              RK._BOUND_STATISTICS.preference, RK._PLATE_REVERSE_PREFERENCE)
    f = Base.invokelatest(branching_endpoint, 9.0)
    foreach(RK._clear_preference!, caches)
    @test inferred_beside(f; held = true) == (T = Float64, in_time = true)
    @test any(cache -> (@atomic cache.value) !== nothing, caches)
    @test Base.invokelatest(f, 3.0) === -17.0
end

# Classifying a callback outside Base also asks for its module's root, this
# time in the generator that decides whether to copy a result.
@testset "a callback from another module" begin
    callback = x -> x
    f = x -> RK._brings_functions(x, callback)
    @test inferred_beside(f; held = true) == (T = Bool, in_time = true)
    @test Base.invokelatest(f, 3.0) === true
end

# `_module_root` answers without the loading lock what `Base.moduleroot` answers,
# except that the compiler is no root of its own.
@testset "the root of a module" begin
    compiler = Base.moduleroot(Core.Compiler)
    root(m) = (r = Base.moduleroot(m); r === compiler ? parentmodule(r) : r)
    seen, waiting = Base.IdSet{Module}(), Module[Main, Core, Base.loaded_modules_array()...]
    while !isempty(waiting)
        m = pop!(waiting)
        m in seen && continue
        push!(seen, m)
        for name in names(m; all = true)
            isdefined(m, name) && getglobal(m, name) isa Module && push!(waiting, getglobal(m, name))
        end
    end
    @test length(seen) > 50
    @test filter(m -> RK._module_root(m) !== root(m), collect(seen)) == Module[]
end
