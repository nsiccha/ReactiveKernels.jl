using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

@testset "program identity compares read-only array literals by value" begin
    same = ReactiveKernelsPPL._same_program
    identity = ReactiveKernelsPPL._program_identity
    literal(x) = Expr(:call, :identity, QuoteNode(x))
    mask = Bool[true, false, true]
    a, b = identity(literal(mask)), identity(literal(copy(mask)))
    @test same(a, b)
    @test a.args[2].value !== b.args[2].value
    @test same(a, identity(literal(Bool[true, false, true])))
    @test !same(a, identity(literal(Bool[true, true, false])))
    @test !same(a, identity(literal(reshape(copy(mask), 1, :))))
    @test !same(a, identity(literal(Int.(mask))))
    @test !same(literal(Any[1]), literal(Any[1.0]))
    @test same(literal([copy(mask)]), literal([copy(mask)]))
    @test !same(a, Expr(:call, :reverse, b.args[2]))
    @test !same(a, Expr(:call, :identity, b.args[2], 1))
    @test !same(:(x = 1), :(x = 1.0))
    @test !same(literal(0.0), literal(-0.0))
    @test same(literal(NaN), literal(NaN))
    @test !same(GlobalRef(Base, :identity), GlobalRef(Main, :identity))
    @test same(identity(Expr(:call, :identity, gensym(:arg))),
        identity(Expr(:call, :identity, gensym(:arg))))
    # Quoted names are data, not private bindings to alpha-rename.
    @test !same(identity(literal(gensym(:label))), identity(literal(gensym(:label))))
    @test mask == Bool[true, false, true]

    # A gensym-created module is an isolation namespace in quoted data and as
    # a value too. Stable modules, and which namespace a reference names, stay.
    a, b = Module(gensym(:Lowering)), Module(gensym(:Lowering))
    quoted(m, n = m) = Expr(:call, :+, QuoteNode(GlobalRef(m, :f)), GlobalRef(n, :g))
    @test same(identity(quoted(a)), identity(quoted(b)))
    @test !same(identity(quoted(a)), identity(quoted(a, b)))
    @test !same(identity(quoted(Base)), identity(quoted(Main)))
    rebuilt(m) = Expr(:call, GlobalRef(Core, :GlobalRef), m, QuoteNode(:f))
    @test same(identity(rebuilt(a)), identity(rebuilt(b)))
    @test !same(identity(rebuilt(Base)), identity(rebuilt(Main)))
    @test !same(identity(rebuilt(a)), identity(rebuilt(Main)))
    # A rebuilt binding reads its module through the module's own binding.
    through(m) = Expr(:call, GlobalRef(Core, :GlobalRef), GlobalRef(m, nameof(m)), QuoteNode(:f))
    @test same(identity(through(a)), identity(through(b)))
    @test !same(identity(through(Base)), identity(through(Main)))
    @test !same(identity(through(a)), identity(through(Main)))
    @test same(identity(through(a)), identity(rebuilt(a)))
    # A differing statement that holds a module is named, not copied.
    held(m) = Expr(:function, :(f(x)), Expr(:block, LineNumberNode(1),
        Expr(:(=), :ref, rebuilt(m))))
    built, other = held(Base), held(Main)
    @test occursin("statement 1:", ReactiveKernelsPPL._program_difference(built, other))
    @test built.args[2].args[1] isa LineNumberNode

    # An equal quoted mask must not hide the later, actual difference.
    def(mask, value) = Expr(:function, :(f(x)), Expr(:block,
        Expr(:(=), :present, QuoteNode(mask)), Expr(:(=), :result, value)))
    built, other = def(mask, 1.0), def(copy(mask), 2.0)
    @test startswith(ReactiveKernelsPPL._program_difference(built, other), "statement 2:")
end

@testset "level labels are the identity's quoted data, not compiled code" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        c[levels(g)] .~ Normal.(0, 1)
        y .~ Normal.(a .+ c[g], 1)
    end
    g = ["b", "a", "c", "a"]
    y = [0.1, -0.2, 0.3, 0.0]
    plan = m(; g) | (; y)
    # The program reads the axis's labels as a data-only value: no label is
    # a literal of the generated code (decision 1id2a4o: two 10,950-label
    # literals were 60 s and 45 s of a downstream application's prefix compile).
    program = string(kernel_expr(plan, assign_layout(plan)))
    # This location is an affine predictor: its factor term reads the labels
    # through its level codes.
    @test occursin(r"_ppl_lvx_\w+_factor_\d+ = _declared_codes\(g, _ppl_levels\(g\)\)", program)
    @test !occursin("\"a\"", program)
    # A gather outside a design reads them through its level codes.
    gathered = (@rkppl begin
        a ~ Normal(0, 1)
        c[levels(g)] .~ Normal.(0, 1)
        y .~ Normal.(a, exp.(c[g]))
    end)(; g) | (; y)
    program = string(kernel_expr(gathered, assign_layout(gathered)))
    @test occursin("_ppl_lvx_c_g_axis_1 = _declared_codes(g, _ppl_levels(g))", program)
    @test !occursin("\"a\"", program)
    # The build's identity reads the labels as the program does and holds none.
    built = build_kernel(plan)
    @test occursin("_ppl_levels", string(built.program))
    @test !occursin("\"a\"", string(built.program))
    # Other labels, in any order and any number, are the same program.
    same = ReactiveKernelsPPL._same_program
    @test same(built.program, build_kernel(m(; g = ["c", "b", "a", "b"]) | (; y)).program)
    @test same(built.program, build_kernel(m(; g = ["b", "a", "d", "a"]) | (; y)).program)
    # A long quoted array prints as its summary and ends in the difference.
    def(v) = Expr(:function, :(f(x)), Expr(:block, Expr(:(=), :present, QuoteNode(v))))
    difference = ReactiveKernelsPPL._program_difference(
        def(string.("g", 1:40)), def(string.("h", 1:40)))
    @test occursin("<40-element Vector{String}: g1, g2, g3", difference)
    @test occursin("(32 more), g39, g40>", difference)
    @test !occursin("g20", difference)
end

@testset "missing-observation programs prepare across repeated lowerings" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            m = a * sqrt(x[i])
            y[i] ~ Normal(m, 1.3)
        end
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    normal_logpdf(y, mu, sigma) = -log(2pi) / 2 - log(sigma) - (y - mu)^2 / (2sigma^2)
    for n in (3, 9)
        x = collect(range(0.2, 1.4; length = n))
        x[2] = -1.0 # A missing cell must skip the invalid sqrt too.
        y = Union{Missing,Float64}[0.1i for i in 1:n]
        y[2] = missing
        original = deepcopy((; x, y))
        plan = model(; x) | (; y)
        built = build_kernel(plan)
        # Same plan, fresh equal binding, and changed values with the same mask.
        for other in (plan, model(; x = copy(x)) | (; y = copy(y)),
                model(; x = copy(x)) | (; y = [ismissing(v) ? missing : v + 0.2 for v in y]))
            data = other.columns[:y]
            u = [0.3]
            expected = [i == 2 ? 0.0 : normal_logpdf(data[i], u[1] * sqrt(x[i]), 1.3)
                for i in 1:n]
            likelihood_gradient = sum((data[i] - u[1] * sqrt(x[i])) * sqrt(x[i]) / 1.3^2
                for i in 1:n if i != 2)
            pointwise = prepare_query(built, other, :pointwise)
            @test Base.invokelatest(pointwise, u).y ≈ expected
            sampler = prepare_sampler(built, other, u; backend)
            g = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, g, u)
            @test value ≈ normal_logpdf(u[1], 0.0, 1.0) + sum(expected)
            @test g[1] ≈ -u[1] + likelihood_gradient
            cell = prepare_cell_sampler(built, other, :y, u; backend)
            for i in (1, 2, n)
                value, _ = cell_value_and_gradient!(cell, g, u, i)
                @test value ≈ expected[i]
                @test g[1] ≈ (i == 2 ? 0.0 :
                    (data[i] - u[1] * sqrt(x[i])) * sqrt(x[i]) / 1.3^2)
            end
        end
        @test isequal((; x, y), original)

        changed_x, changed_y = copy(x), copy(y)
        changed_x[2], changed_x[3] = 0.5, -1.0
        changed_y[2], changed_y[3] = 0.2, missing
        changed = model(; x = changed_x) | (; y = changed_y)
        # The generated guard reads a bound mask. Its old missing row is now
        # present, and its new missing row must skip the invalid square root.
        mask = ReactiveKernelsPPL._observed_mask_name(:y)
        @test plan.columns[mask] != changed.columns[mask]
        own = build_kernel(changed)
        @test ReactiveKernelsPPL._same_program(built.program, own.program)
        expected = [ismissing(changed_y[i]) ? 0.0 :
            normal_logpdf(changed_y[i], 0.3 * sqrt(changed_x[i]), 1.3) for i in 1:n]
        for b in (built, own)
            pointwise = prepare_query(b, changed, :pointwise)
            @test Base.invokelatest(pointwise, [0.3]).y ≈ expected
            cell = prepare_cell_query(b, changed, :y)
            @test [cell([0.3], i) for i in 1:n] ≈ expected
        end

        # Removing the mask port changes the generated program under the same
        # model owner. The old build still serves its original masked binding.
        full = model(; x = abs.(x)) | (; y = coalesce.(y, 0.0))
        unmasked = build_kernel(full)
        @test !ReactiveKernelsPPL._same_program(built.program, unmasked.program)
        @test_throws ContractValidationError prepare_query(built, full, :pointwise)
        @test Base.invokelatest(prepare_query(built, changed, :pointwise), [0.3]).y ≈ expected
    end
end

@testset "a missing observation's cell skips the data-only locals of its arguments" begin
    # `s` reads data only, so it keeps a column of its own that binding computes
    # once ("a data-only cell local is computed once, at preparation",
    # test_cell_query.jl). Only the observation's argument reads it, so a
    # missing cell skips it, as it skips the parameter-dependent local of the
    # testset above: x[2] = -1.0 has no square root.
    model = @rkppl begin
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            s = sqrt(x[i])
            t = 2 * s
            y[i] ~ Normal(b * t, 1.3)
        end
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    normal_logpdf(y, mu, sigma) = -log(2pi) / 2 - log(sigma) - (y - mu)^2 / (2sigma^2)
    n = 5
    x = collect(range(0.2, 1.4; length = n))
    x[2] = -1.0
    y = Union{Missing,Float64}[0.1i for i in 1:n]
    y[2] = missing
    u = [0.3]
    expected(x, y) = [ismissing(y[i]) ? 0.0 : normal_logpdf(y[i], 2u[1] * sqrt(x[i]), 1.3)
        for i in eachindex(y)]
    plan = model(; x) | (; y)
    built = build_kernel(plan)
    @test Base.invokelatest(prepare_query(built, plan, :pointwise), u).y ≈ expected(x, y)
    sampler = prepare_sampler(built, plan, u; backend)
    g = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, g, u)
    @test value ≈ normal_logpdf(u[1], 0.0, 1.0) + sum(expected(x, y))
    @test g[1] ≈ -u[1] + sum((y[i] - 2u[1] * sqrt(x[i])) * 2sqrt(x[i]) / 1.3^2
        for i in 1:n if i != 2)
    cell = prepare_cell_sampler(built, plan, :y, u; backend)
    @test [first(cell_value_and_gradient!(cell, g, u, i)) for i in 1:n] ≈ expected(x, y)
    # The guard reads the bound mask: a changed mask keeps the program, and its
    # new missing row skips the invalid square root instead.
    changed_x, changed_y = copy(x), copy(y)
    changed_x[2], changed_x[4] = 0.5, -1.0
    changed_y[2], changed_y[4] = 0.2, missing
    changed = model(; x = changed_x) | (; y = changed_y)
    @test ReactiveKernelsPPL._same_program(built.program, build_kernel(changed).program)
    @test Base.invokelatest(prepare_query(built, changed, :pointwise), u).y ≈
        expected(changed_x, changed_y)

    # A local that holds a vector per cell keeps concrete storage: the skipped
    # rows hold a present row's vector, which no reader reads.
    model_vector = @rkppl begin
        c ~ Normal(0, 1)
        @plate for i in eachindex(y)
            v = q[i] .* 2
            y[i] ~ Normal(c * sum(v), 1.3)
        end
    end
    q = [collect(0.1 .* (1:k)) for k in (2, 3, 1, 2, 2)]
    vector_plan = model_vector(; q) | (; y)
    exprs, vector_defs = ReactiveKernelsPPL._definition_exprs(vector_plan)
    lookup = ReactiveKernelsPPL._definition_lookup(vector_plan, vector_plan.columns,
        exprs, vector_defs, Dict{Symbol,Any}())
    local_column = only(d.name for d in vector_plan.derived if haskey(exprs, d.name) &&
        ReactiveKernelsPPL._is_observed_cell_local(d.name))
    @test lookup(local_column) isa Vector{Vector{Float64}}
    vector_expected = [ismissing(y[i]) ? 0.0 :
        normal_logpdf(y[i], u[1] * sum(2 .* q[i]), 1.3) for i in 1:n]
    vector_built = build_kernel(vector_plan)
    @test Base.invokelatest(prepare_query(vector_built, vector_plan, :pointwise), u).y ≈
        vector_expected
    vector_sampler = prepare_sampler(vector_built, vector_plan, u; backend)
    @test first(sampler_value_and_gradient!(vector_sampler, g, u)) ≈
        normal_logpdf(u[1], 0.0, 1.0) + sum(vector_expected)
end

@testset "a missing observation's cell skips a parameter-dependent local several of its arguments read" begin
    # `m` reads a parameter, and both the mean and the scale read it. Each
    # computes it under its own missing-data guard, so the missing cell skips
    # it: x[2] = -1.0 has no square root.
    model = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            m = a * sqrt(x[i])
            y[i] ~ Normal(m, exp(m))
        end
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    normal_logpdf(y, mu, sigma) = -log(2pi) / 2 - log(sigma) - (y - mu)^2 / (2sigma^2)
    x = [0.2, -1.0, 0.6, 1.4]
    y = Union{Missing,Float64}[0.1, missing, 0.3, 0.4]
    u = [0.3]
    m(i) = u[1] * sqrt(x[i])
    expected = [ismissing(y[i]) ? 0.0 : normal_logpdf(y[i], m(i), exp(m(i))) for i in eachindex(y)]
    plan = model(; x) | (; y)
    built = build_kernel(plan)
    @test Base.invokelatest(prepare_query(built, plan, :pointwise), u).y ≈ expected
    sampler = prepare_sampler(built, plan, u; backend)
    g = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, g, u)
    @test value ≈ normal_logpdf(u[1], 0.0, 1.0) + sum(expected)
    # d/dm of log N(y | m, exp(m)) is -1 + (y - m) / exp(2m) + (y - m)^2 / exp(2m).
    @test g[1] ≈ -u[1] + sum(sqrt(x[i]) * (-1 + ((y[i] - m(i)) + (y[i] - m(i))^2) / exp(2m(i)))
        for i in eachindex(y) if !ismissing(y[i]))
    cell = prepare_cell_sampler(built, plan, :y, u; backend)
    @test [first(cell_value_and_gradient!(cell, g, u, i)) for i in eachindex(y)] ≈ expected

    # A vector per cell: no local column, so no storage to keep concrete.
    model_vector = @rkppl begin
        c ~ Normal(0, 1)
        @plate for i in eachindex(y)
            v = c .* sqrt.(q[i])
            y[i] ~ Normal(sum(v), exp(sum(v) / 10))
        end
    end
    q = [[0.2, 0.3], [-1.0, 0.4], [0.5, 0.1]]
    y3 = y[1:3]
    vector_plan = model_vector(; q) | (; y = y3)
    @test !any(d -> occursin("_rkppl_", String(d.name)) && Base.isgensym(d.name) &&
        occursin("local", String(d.name)), vector_plan.derived)
    s(i) = u[1] * sum(sqrt.(q[i]))
    vector_expected = [ismissing(y3[i]) ? 0.0 : normal_logpdf(y3[i], s(i), exp(s(i) / 10))
        for i in eachindex(y3)]
    vector_built = build_kernel(vector_plan)
    @test Base.invokelatest(prepare_query(vector_built, vector_plan, :pointwise), u).y ≈
        vector_expected
    vector_sampler = prepare_sampler(vector_built, vector_plan, u; backend)
    @test first(sampler_value_and_gradient!(vector_sampler, g, u)) ≈
        normal_logpdf(u[1], 0.0, 1.0) + sum(vector_expected)
end
