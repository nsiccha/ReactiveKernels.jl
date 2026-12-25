# Run in a fresh process so earlier tests cannot warm the preference caches.
using ReactiveKernels, Test
const RK = ReactiveKernels

mktempdir() do dir
    write(joinpath(dir, "Project.toml"), """
        [deps]
        ReactiveKernels = "$(Base.PkgId(RK).uuid)"

        [preferences.ReactiveKernels]
        simplify = false
        bound_statistics = false
        type_stability = "error"
        type_stability_level = "values"
        cell_locality = "ignore"
        branch_arms = "all"
        ad_allocations = "warn"
        unbound_names = "error"
        plate_reverse = "on"
        """)
    pushfirst!(LOAD_PATH, dir)
    try
        workers = 1:16
        ready = Channel{Nothing}(length(workers))
        start = Base.Event()
        tasks = map(workers) do i
            Threads.@spawn begin
                put!(ready, nothing)
                wait(start)
                g = Graph()
                x = value!(g, :x, Float64)
                # Half of the preparations inherit overrides, the others use
                # the project. Each task owns its graph.
                scoped = isodd(i) ? true : nothing
                result = RK._with_settings(scoped, scoped) do
                    k = prepare(g; have = (x,), want = (x,))
                    (k(3.0), RK._simplify(), RK._bound_statistics())
                end
                (result, RK._simplify(), RK._bound_statistics(), RK._type_stability(),
                 RK._type_stability_level(), RK._cell_locality_preference(), RK._branch_arms(),
                 RK._ad_allocations(), RK._unbound_names(), RK._plate_reverse_enabled())
            end
        end
        foreach(_ -> take!(ready), workers)
        notify(start)
        for (i, result) in enumerate(fetch.(tasks))
            @test result == ((3.0, isodd(i), isodd(i)), false, false, :error,
                             :values, :ignore, :all, :warn, :error, true)
        end
    finally
        popfirst!(LOAD_PATH)
    end
    # The process keeps what it read: later preparations take the cached values
    # without going back to the project files, and a scope still overrides them.
    @test RK._plate_reverse_enabled()
    @test !with_plate_reverse(RK._plate_reverse_enabled, false)
    # A package's own default yields to the project's choice.
    @test with_plate_reverse(RK._plate_reverse_setting, :vector; default = true) === true
    # A process that loads the package reads its own project.
    RK._clear_preference!(RK._PLATE_REVERSE_PREFERENCE)
    @test !RK._plate_reverse_enabled()
    @test with_plate_reverse(RK._plate_reverse_setting, :vector; default = true) === :vector
end
