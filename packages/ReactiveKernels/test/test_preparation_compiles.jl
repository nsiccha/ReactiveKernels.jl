using ReactiveKernels, Test

# Setup code that reads a model's structure is compiled once, not once for
# every operand tuple, operation, key or table type of the model being
# prepared. A large model has thousands of such types, and each compiled
# version costs milliseconds to seconds of its preparation.

const _PC = ReactiveKernels

# The versions Julia holds of the methods of `f` (one per signature it
# compiled or inferred them for). Julia 1.14 also notes the types of a method's
# first call, without code.
_pc_held(m::Method) = [version for version in Base.specializations(m) if isdefined(version, :cache)]
_pc_versions(f) = sum(_pc_versions, methods(f))
_pc_versions(m::Method) = length(_pc_held(m))

# The arguments Julia may compile a method again for: those neither declared
# with one type nor marked `@nospecialize`. Julia records the mark for the
# first 32 arguments of a method only.
function _pc_open_arguments(m::Method)
    names = Base.method_argnames(m)[2:end]
    types = Base.unwrap_unionall(m.sig).parameters[2:end]
    Symbol[name for (i, (name, T)) in enumerate(zip(names, types))
           if !(T isa Type && isconcretetype(T)) &&
              (i > 32 || iszero((m.nospecialize >> (i - 1)) & 1))]
end

# The function that holds the body of a function with keywords: Julia names it
# `#<function>#<number>`, and `#<function>#kw_body#<number>` from 1.14 on.
function _pc_keyword_body(name::Symbol)
    pattern = Regex("^#" * replace(String(name), "!" => "\\!") * "#(kw_body#)?\\d+\$")
    only(getfield(_PC, n) for n in names(_PC; all = true) if occursin(pattern, String(n)))
end

@testset "a recipe's operand ids are read by one compiled method" begin
    g = _PC.Graph()
    a = _PC.value!(g, :a, Float64)
    b = _PC.value!(g, :b, Vector{Int})
    c = _PC.value!(g, :c, Matrix{Float64})
    id(v) = _PC.canon_id(g, v.id)
    @test _PC._operand_ids(g, (a, b, c)) == [id(a), id(b), id(c)]
    @test _PC._operand_ids(g, (c, a)) == [id(c), id(a)]
    @test _PC._operand_ids(g, (b,)) == [id(b)]
    @test _PC._operand_ids(g, ()) == _PC.ValueId[]
    @test _PC._operand_ids(g, (a, a)) isa Vector{_PC.ValueId}
    @test _pc_versions(_PC._operand_ids) == 1
end

@testset "an unresolved call head costs no message" begin
    # A call head can be a whole plate program. Naming it in a message prints
    # it, and printing the types in it scans the names of several modules; the
    # lenient lookups discard that message.
    body = Expr(:block, [:($(Symbol(:x, i)) = muladd($(Symbol(:x, i - 1)), 1.5, sin($(Symbol(:x, i - 1)))))
                         for i in 1:60]...)
    program = _PC._PlateProgram(Expr(:function, Expr(:tuple, :x0), body))
    values = Dict{Symbol,Any}()
    @test _PC._pr_try_resolve(program, _PC) === nothing
    @test _PC._pr_call_function(program, _PC, values) === nothing
    @test _PC._pr_call_function(:sin, Base, values) === sin
    @test _PC._pr_call_function(:(Base.sin), _PC, values) === sin
    @test _PC._pr_call_function(:(Base.nothere), _PC, values) === nothing
    @test (@allocated _PC._pr_call_function(program, _PC, values)) == 0
    # The strict lookup still says what it could not resolve.
    for (head, message) in ((program, "opaque call head"),
                            (:nothere, "unresolved call `nothere`"),
                            (:(Base.nothere), "unresolved call `Base.nothere`"),
                            (:(sin.cos), "call head `sin.cos` is not a module member"),
                            (:(nothere.x), "unresolved call `nothere`"))
        err = try
            _PC._pr_resolve(head, _PC)
            nothing
        catch caught
            caught
        end
        @test err isa _PC._PRIneligible && occursin(message, err.reason)
    end
end

# A callable whose comparison and hash must not be needed to ask whether it is
# one of a list of functions.
struct _PCUncomparable
    table::Vector{Int}
end
Base.:(==)(::_PCUncomparable, ::_PCUncomparable) = error("compared")
Base.hash(::_PCUncomparable, ::UInt) = error("hashed")

@testset "membership in a list of functions is by identity" begin
    list = Any[Base.:<, Base.length, Base.size, Base.axes, Float64]
    @test _PC._identical_in(length, list)
    @test _PC._identical_in(Float64, list)
    @test !_PC._identical_in(sin, list)
    @test !_PC._identical_in(_PCUncomparable([1]), list)
    @test !_PC._identical_in(_PCUncomparable([1]), Any[_PCUncomparable([1])])
    held = _PCUncomparable([2])
    @test _PC._identical_in(held, Any[sin, held])
    @test _pc_versions(which(_PC._identical_in, (Any, Vector{Any}))) == 1
    # Tuple length and element types vary between call sites. They share one
    # compiled method, separate from the one for the vectors above.
    @test _PC._identical_in(held, (sin, held))
    @test !_PC._identical_in(_PCUncomparable([2]), (held,))
    @test _PC._identical_in(Float64, (length, Float64, size))
    @test _pc_versions(which(_PC._identical_in, (Any, Tuple))) == 1
end

@testset "a shape key is hashed and compared by one walk" begin
    leaves = (1, 2.0, :a, Float64, Vector{Float64}, (1, 2), Set([1]), true)
    keys = Any[]
    for i in 0:39
        entries = Any[leaves[1 + (i >> (3j)) % 8] for j in 0:(2 + i % 4)]
        push!(keys, (Tuple(entries), i % 5, (name = :k, at = Tuple(entries[1:2]))))
    end
    table = Dict{_PC._ShapeKey,Any}()
    for (i, key) in enumerate(keys)
        table[_PC._ShapeKey(key)] = i
    end
    # An equal key that is not the stored object finds its entry.
    @test all(table[_PC._ShapeKey(deepcopy(key))] == i for (i, key) in enumerate(keys))
    @test !haskey(table, _PC._ShapeKey((:other,)))
    # Keys are equal exactly when the wrapped values are `isequal`, and equal
    # keys have equal hashes.
    for (x, y) in (((1, 2.0), (1.0, 2)), ((1, (2, 3)), (1, (2, 3))), ((a = 1,), (a = 1.0,)),
                   ((1, 2), (1, 3)), ((a = 1,), (b = 1,)), ((1, 2), (1, 2, 3)), ((1,), [1]))
        @test isequal(_PC._ShapeKey(x), _PC._ShapeKey(y)) == isequal(x, y)
        isequal(x, y) && @test hash(_PC._ShapeKey(x)) == hash(_PC._ShapeKey(y))
    end
    @test _pc_versions(_PC._shape_hash) == 1
end

@testset "a tuple is deep-copied by one compiled method" begin
    makers = (i -> i, i -> float(i), i -> [float(i)], i -> Symbol(:s, i), i -> (i, 2.0), i -> [i],
              i -> Ref(i), i -> "t$i")
    tuples = Any[Tuple(Any[makers[1 + ((j * (i + 3)) ÷ (1 + i % 5)) % 8](j) for j in 1:24]) for i in 1:12]
    same(a, b) = a isa Ref ? b isa Ref && a[] == b[] : isequal(a, b)
    for t in tuples
        copied = _PC._deepcopy_code(t, IdDict())
        @test typeof(copied) === typeof(t)
        @test all(same(x, y) for (x, y) in zip(copied, t))
        @test all(x !== y for (x, y) in zip(copied, t) if y isa Union{Array,Base.RefValue})
    end
    # A mutable entry is copied, and an entry met twice is copied once.
    shared = [1.0]
    copied = _PC._deepcopy_code((shared, shared, :a), IdDict())
    @test copied[1] == shared && copied[1] !== shared && copied[1] === copied[2]
    # An expression in a tuple keeps a module it names, as one outside a tuple does.
    code = (Expr(:call, GlobalRef(Base, :sin), Base), 1)
    @test _PC._deepcopy_code(code, IdDict())[1].args[2] === Base
    @test _pc_versions(which(_PC._deepcopy_code, (Tuple, IdDict))) == 1
end

struct _PCScale
    factor::Float64
end
(s::_PCScale)(x) = s.factor * x

# An operation with a type of its own for every `N`, as a plate's body or a
# kernel is an operation of its own type.
struct _PCShift{N} end
(::_PCShift{N})(x) where {N} = x + N

@testset "a call's return type is asked without a version per operation" begin
    for (f, types) in ((+, (Int, Float64)), (getindex, (Vector{Float64}, Int)), (sin, (Float64,)),
                       (error, (String,)), (_PCScale(2.0), (Int,)), (_PCScale(2.0), (Vector{Float64},)),
                       (length, (Any,)), (map, (typeof(sin), Vector{Float64})))
        @test _PC._inferred_return_type(f, types) === Base.promote_op(f, types...)
    end
    @test _pc_versions(_PC._inferred_return_type) == 1
    # Each of these operations has a type of its own. Asking about them compiles
    # no version of `Base.promote_op`, which Julia compiles for every operation
    # that is not a `Function`.
    operations = Any[_PCShift{1}(), _PCShift{2}(), _PCShift{3}(), _PCShift{4.5}()]
    before = _pc_versions(Base.promote_op)
    answers = Any[_PC._inferred_return_type(f, (Int,)) for f in operations]
    @test answers == Any[Int, Int, Int, Float64]
    @test _pc_versions(Base.promote_op) == before
end

@kernel _pc_plate_kernel(x::Vector{Float64}, s::Float64) = begin
    cells = plate(x) do xi
        s * xi
    end
    total = sum(cells)
    return total
end

@testset "a plate's result is typed by methods compiled once for every plate" begin
    graph = only(getfield(_pc_plate_kernel, name) for name in fieldnames(typeof(_pc_plate_kernel))
                 if getfield(_pc_plate_kernel, name) isa _PC.Graph)
    recipe = first(r for r in graph.recipes if r.op isa _PC._AuthoredPlateOp)
    types = Any[_PC.valtype(v) for v in recipe.inputs]
    @test Vector{Float64} in types
    # The vector form used while a program is prepared answers as the form a
    # plate call uses.
    element = _PC._authored_plate_result_eltype(recipe.op, types)
    @test element === _PC._authored_plate_result_eltype(recipe.op, Tuple(types))
    @test element === Float64
    @test _PC._plate_result_type(recipe.op, types) === Vector{Float64}
    @test _PC._nonalloc_recipe_type(recipe.op, types) === Vector{Float64}
    # None of them is compiled for this plate's own type.
    for f in (_PC._plate_result_type, _PC._nonalloc_plate_eltype, _PC._nonalloc_plate_rank),
            m in methods(f), version in _pc_held(m)
        @test !any(T -> T isa Type && T <: _PC._AuthoredPlateOp && isconcretetype(T),
                   Base.unwrap_unionall(version.specTypes).parameters)
    end
end

@kernel _pc_plate_kernel_pairs(x::Vector{Float64}, y::Vector{Float64}) = begin
    cells = plate(x, y) do xi, yi
        sin(xi) + yi
    end
    total = sum(cells)
    return total
end

@testset "a plate is lowered by methods compiled once for every plate" begin
    @test prepare(_pc_plate_kernel)([1.0, 2.0], 3.0) == 9.0
    @test prepare(_pc_plate_kernel_pairs)([0.0, 0.0], [1.0, 2.0]) == 3.0
    # The functions that hold the bodies of the three lowering functions.
    native, cells, loop = (only(methods(_pc_keyword_body(name))) for name in
        (:_lower_authored_plate_native!, :_lower_authored_plate_cells_native!,
         :_lower_authored_plate_loop_native!))
    # Julia may compile none of them again for an argument's type: each argument
    # is declared with one type or marked. The loop's body takes more than the
    # 32 arguments Julia records a mark for; those past them have one type each,
    # and `nested`, a table or `nothing`, is not among them.
    @test isempty(_pc_open_arguments(native))
    @test isempty(_pc_open_arguments(cells))
    @test _pc_open_arguments(loop) == [:index, :previous, :first_coordinate, :root_positions,
        :dependencies, :locals, :op_offset, :scan_offsets, :plate_type_exprs, :lane_arms]
    versions = [version for m in (native, cells, loop) for version in _pc_held(m)]
    @test length(versions) >= 3
    # No version is compiled for one plate's own operation or kernel type.
    for version in versions
        @test !any(T -> T isa Type && isconcretetype(T) &&
                        (T <: _PC._AuthoredPlateOp || T <: _PC.PreparedKernel),
                   Base.unwrap_unionall(version.specTypes).parameters)
    end
end

@testset "the questions asked about a plate's body are compiled once" begin
    # Whether a body's call may be moved or dropped, its return type, the outputs
    # of a body kernel, and the embedding of a program's objects: one compiled
    # version each, however many plates are prepared.
    kernel = prepare(_pc_plate_kernel)
    pairs = prepare(_pc_plate_kernel_pairs)
    @test kernel([1.0, 2.0], 3.0) == 9.0
    @test pairs([0.0, 0.0], [1.0, 2.0]) == 3.0
    @test typeof(kernel) !== typeof(pairs)
    # Each is asked here about two operations, kernels or objects of different
    # types, after the two preparations above asked on their own.
    @test !_PC._plate_nothrow(sin, (Float64,))
    @test _PC._plate_nothrow(abs, (Float64,))
    @test _PC._plate_movable_return_type(sin, (Float64,)) === Float64
    @test _PC._plate_movable_return_type(+, (Int, Float64)) === Float64
    @test _PC._plate_pure_nothrow(abs, (Float64,))
    @test !_PC._plate_pure_nothrow(sin, (Float64,))
    @test _PC._plate_pure_nothrow(sin, (Float64,); nothrow = false)
    @test _PC._kernel_outputs(kernel) === kernel.outputs
    @test _PC._kernel_outputs(pairs) === pairs.outputs
    # An embedded object is replaced by its copy, and code without one is kept.
    code = :(f(x, $(QuoteNode(:name)), 1.5))
    @test _PC._canonical_embedded(code) == code
    @test _PC._canonical_embedded(:(g($(QuoteNode(kernel))))).args[2] isa QuoteNode
    @test _PC._canonical_embedded(:(g($(QuoteNode(pairs))))).args[2] isa QuoteNode
    # One compiled version of each method that was called, and no more of any.
    for f in (_PC._plate_nothrow, _PC._plate_movable_return_type, _PC._kernel_outputs,
              _PC._plate_pure_nothrow, _PC._canonical_embedded_node,
              _PC._canonical_embedded_value, _pc_keyword_body(:_plate_pure_nothrow))
        @test _pc_versions(f) >= 1
        for m in methods(f)
            @test _pc_versions(m) <= 1
        end
    end
end

@testset "the walk of a differentiated program is not compiled for its tables" begin
    # The tables of a program (constants, operations, caches) are tuples of a
    # type of their own for every program. No function of the walk may be
    # compiled again for them, and none takes an argument Julia may compile it
    # again for.
    for f in (_PC._ad_na_walk, _PC._ad_na_walk_branch, _PC._ad_na_walk_loop,
              _PC._ad_na_walk_iteration), m in methods(f)
        @test issubset((:constants, :ops, :caches), Base.method_argnames(m))
        @test isempty(_pc_open_arguments(m))
    end
end

@testset "a recipe is registered by one compiled method" begin
    g = _PC.Graph()
    types = (Float64, Int, Bool, Vector{Float64}, Matrix{Float64}, Symbol)
    output() = _PC.value!(g, gensym(:out), Float64)
    operands(i) = Tuple(Any[_PC.value!(g, gensym(:in), types[1 + (i ÷ 6^k) % 6]) for k in 0:(i % 3)])
    add(inputs) = _PC._add_recipe!(g, inputs, (output(),), +, 1.0, nothing, false, nothing)
    versions() = _pc_versions(_PC._add_recipe!) + _pc_versions(_PC._push_recipe!)
    add(operands(0))
    before = versions()
    recipes = [add(operands(i)) for i in 1:40]
    @test length(unique(typeof(r.inputs) for r in recipes)) > 20
    @test versions() == before
    # A value, a tuple and a vector of values name the same operands.
    a, b, c = (_PC.value!(g, name, Float64) for name in (:a, :b, :c))
    @test _PC._add_recipe!(g, a, c, sin, 1.0, nothing, false, nothing).inputs === (a,)
    both = _PC._add_recipe!(g, _PC.Value[a, b], (c,), +, 1.0, nothing, false, nothing)
    @test both.inputs === (a, b) && both.outputs === (c,)
    # The same keyed computation again makes its output an alias, not a recipe.
    first_sum = _PC.value!(g, :first_sum, Float64)
    second_sum = _PC.value!(g, :second_sum, Float64)
    kept = _PC._add_recipe!(g, (a, b), (first_sum,), +, 1.0, (:sum, 1), false, nothing)
    count = length(g.recipes)
    @test _PC._add_recipe!(g, (a, b), (second_sum,), +, 1.0, (:sum, 1), false, nothing) === kept
    @test length(g.recipes) == count
    @test _PC.canon_id(g, second_sum.id) == _PC.canon_id(g, first_sum.id)
    @test_throws ArgumentError _PC._add_recipe!(g, (a,), (c,), +, -1.0, nothing, false, nothing)
end

# A reader and a comparison that do not know the types of what they are given,
# as the code that builds and lowers a model reads its tables.
_pc_read(@nospecialize(x), name::Symbol) = getfield(x, name)
_pc_equal(@nospecialize(a), @nospecialize(b)) = a == b

@testset "a source operation is deep-copied by one compiled method" begin
    ops = Any[_PC._KernelSourceOp(Val(Symbol(:t, i)), Val(:call), _PCShift{i}(), nothing,
                                  nothing, Base, :(x + $i)) for i in 1:12]
    method = which(Base.deepcopy_internal, (_PC._KernelSourceOp, IdDict))
    @test method.module === _PC
    deepcopy(ops[1])
    before = _pc_versions(method)
    for (i, op) in pairs(ops)
        copied = deepcopy(op)
        @test typeof(copied) === typeof(op)
        @test _pc_read(copied, :token) === Symbol(:t, i) && _pc_read(copied, :mod) === Base
        @test _pc_read(copied, :source) == :(x + $i)
        @test _pc_read(copied, :source) !== _pc_read(op, :source)
    end
    @test _pc_versions(method) == before
    # An operation met twice in one copy is copied once.
    memo = IdDict()
    @test Base.deepcopy_internal(ops[2], memo) === Base.deepcopy_internal(ops[2], memo)
end

@testset "an object that holds code is deep-copied by one compiled method" begin
    # Each of these types has a concrete type for every kernel or recipe. The
    # table of copies made so far has one type in every copy.
    for T in (_PC.PreparedKernel, _PC.NonAllocatingKernel, _PC.GraphReplicatedKernel,
              _PC.BorrowedBatchedKernel, _PC._KernelSourceOp)
        method = which(Base.deepcopy_internal, (T, IdDict))
        @test method.module === _PC && !isconcretetype(T)
        @test issubset(_pc_open_arguments(method), (:stackdict,))
    end
end

@testset "two input checks are compared by one compiled method" begin
    checks = Any[_PC._AuthoredInputCheck{T,name}()
                 for T in (Float64, Int, Vector{Float64}), name in (:a, :b, :c, :d)]
    method = which(==, (_PC._AuthoredInputCheck, _PC._AuthoredInputCheck))
    @test method.module === _PC
    _pc_equal(checks[1], checks[2])
    before = _pc_versions(method)
    @test all(_pc_equal(a, b) == (a === b) for a in checks, b in checks)
    @test _pc_versions(method) == before
    # Nor is it inferred for the types of two checks a caller knows.
    for a in checks, b in checks
        Base.return_types(==, Tuple{typeof(a),typeof(b)})
    end
    @test _pc_versions(method) == before
    # As parts of two programs, which is where they are compared.
    program(check) = Expr(:block, Expr(:call, check, :x), :(x + 1))
    @test program(checks[1]) == program(checks[1])
    @test program(checks[1]) != program(checks[2])
end

@kernel _pc_scan_outputs(x::Vector{Float64}, rho::Float64) = begin
    e = scan(x; init = 0.0) do last, xi
        next = rho * last + xi
        (next, next)
    end
    v1::Float64 = sum(e)
    v2::Float64 = v1 + 1.0
    v3::Float64 = v2 * 2.0
    v4::Float64 = v3 - 3.0
end

@kernel _pc_cell_outputs(u::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64},
                         xkey::Vector{Int}, ykey::Vector{Int}) = begin
    left = log(u[1])
    right = log(u[2])
    a = plate(x, left) do xi, m
        xi * m
    end
    b = plate(y, right) do yi, m
        yi * m
    end
    v1::Float64 = u[1] + 1.0
    v2::Float64 = v1 * 2.0
    v3::Float64 = v2 - 3.0
end

@testset "a plan's outputs are read without a version for each number of them" begin
    # A tuple of a plan's outputs has a type for every number of them, and a
    # generator over it, or `any` of it, is compiled again for each.
    versions() = sum(_pc_versions, (Set, Set{_PC.ValueId}, any, _PC._any_of))
    function added_versions(read, p)
        plans = Any[_PC.plan(p.graph; have = Tuple(p.have), want = Tuple(p.want)[1:n])
                    for n in length(p.want):-1:1]
        read(plans[1])
        before = versions()
        for q in plans[2:end]
            read(q)
        end
        versions() - before
    end
    scan_of(p) = only(r for r in p.recipes if r.op isa _PC._AuthoredScanOp)
    outputs = prepare(_pc_scan_outputs; want = (:v1, :v2, :v3, :v4))
    @test outputs([1.0, 2.0], 0.5) == (3.5, 4.5, 9.0, 6.0)
    @test added_versions(p -> _PC._authored_scan_strip_region(p, scan_of(p)), outputs.plan) == 0
    @test added_versions(p -> _PC._authored_scan_column_projections(p, scan_of(p)), outputs.plan) == 0
    cells = prepare(plate_partition(_pc_cell_outputs, (:a, :b); by = (a = :xkey, b = :ykey));
                    want = (:partition_total, :v1, :v2, :v3))
    @test cells([2.0, 4.0], [1.0, 3.0], [5.0], [1, 1], [2], 1) == (4.0 * log(2.0), 3.0, 6.0, 3.0)
    @test count(r -> r.op isa _PC._AuthoredPlateCellOp, cells.plan.recipes) == 2
    @test added_versions(_PC._cell_scalar_plates, cells.plan) == 0
    @test added_versions(cells.plan) do p
        _PC._cell_partition_regions(p, _PC._cell_pushdowns(p), Dict{Int,Vector{Int}}())
    end == 0
end
