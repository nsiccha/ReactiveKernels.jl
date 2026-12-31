# A loop that fills an array and has the mark that `@simd` leaves in its loop, as generated
# source writes it: `Expr(:loopinfo, Symbol("julia.simdloop"), nothing)` at the end of the
# body. `prepare_nonallocating` runs such a loop over reused buffers like a plain one, and
# the mark stays where it is, so that the compiler may add up in any order.
using ReactiveKernels, MutatingFunctions, Test

const ML_MARK = Expr(:loopinfo, Symbol("julia.simdloop"), nothing)
# As `@simd ivdep` leaves it: no pass reads or writes the memory of another.
const ML_APART = Expr(:loopinfo, Symbol("julia.simdloop"), Symbol("julia.ivdep"))
# Each kernel as it is and with a mark at the end of its innermost loops.
ml_marked(x, mark) = x
function ml_marked(x::Expr, mark)
    x.head === :for || return Expr(x.head, (ml_marked(a, mark) for a in x.args)...)
    inner = ml_marked(x.args[2], mark)
    inner == x.args[2] && (inner = Expr(:block, inner.args..., mark))
    Expr(:for, x.args[1], inner)
end
for (name, source) in (
        # The shape of a plate's gradient: an array and sums from one loop.
        :filled => :(begin
            total = 0.0
            slopes = zeros(length(x))
            for i in 1:length(x)
                r = b[i] - q * x[i]
                total += r * r
                slopes[i] = 2 * r * q
            end
            (total, slopes)
        end),
        # The array is read again, after the loop and by a second one.
        :read_again => :(begin
            y = zeros(length(x))
            for i in 1:length(x)
                y[i] = q * x[i]
            end
            z = y .+ 1
            for i in 1:length(x)
                y[i] += z[i] * b[i]
            end
            (sum(z), y)
        end),
        :nested => :(begin
            total = 0.0
            y = zeros(length(x))
            for k in 1:3
                for i in 1:length(x)
                    y[i] += k * q * x[i]
                    total += y[i] * b[i]
                end
            end
            (total, y)
        end),
        # An array in every pass, whose buffer is written again by the next.
        :array_in_a_pass => :(begin
            total = 0.0
            y = zeros(3)
            for i in 1:length(x)
                row = q .* A[:, i]
                total += sum(row) * b[i]
                y[1] = row[1]
                y[2] += row[2]
            end
            (total, y)
        end),
        # The same, read at a place that changes from pass to pass. In the source each pass has
        # memory of its own, over a reused buffer it has not.
        :read_by_pass => :(begin
            total = 0.0
            y = zeros(length(x))
            for i in 1:length(x)
                row = [q * x[i], x[i] + 1.0, b[i]]
                total += row[1 + i % 3]
                y[i] = row[1 + (x[i] > 0)]
            end
            (total, y)
        end),
        # Some passes end before the mark.
        :skips => :(begin
            total = 0.0
            y = zeros(length(x))
            for i in 1:length(x)
                b[i] > 0 || continue
                y[i] = q * x[i]
                total += y[i]
            end
            (total, y)
        end),
        # The mark in a side of a branch that every pass takes alike.
        :sides => :(begin
            y = zeros(length(x))
            if q > 0
                for i in 1:length(x)
                    y[i] = q * x[i]
                end
            else
                for i in 1:length(x)
                    y[i] = b[i]
                end
            end
            (y[1], y)
        end))
    for (kernel, body) in ((Symbol(:ml_, name), source), (Symbol(:ml_, name, :_marked), ml_marked(source, ML_MARK)),
            (Symbol(:ml_, name, :_apart), ml_marked(source, ML_APART)))
        @eval @kernel $kernel(q::Float64, x::Vector{Float64}, b::Vector{Float64}, A::Matrix{Float64}) = begin
            both::Tuple{Float64,Vector{Float64}} = $body
        end
    end
end

ml_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
# How often `mark` stands in what a call runs, in its own code and in that of what it calls.
function ml_marks(mark, types::Type, depth = 4)
    marks = 0
    for (code, _) in Base.code_typed_by_type(types), line in code.code
        st = Meta.isexpr(line, :(=)) ? line.args[2] : line
        Meta.isexpr(st, :loopinfo) && (marks += count(==(mark), st.args))
        Meta.isexpr(st, :invoke) && depth > 0 || continue
        callee = first(st.args)
        # From Julia 1.12 on it is the compiled code of the method instance.
        callee isa Core.CodeInstance && (callee = callee.def)
        marks += ml_marks(mark, callee.specTypes, depth - 1)
    end
    marks
end
ml_marks(mark, kernel, args) = ml_marks(Symbol(mark), Tuple{typeof(kernel),typeof.(args)...})
ml_inputs(n) = ([sin(3i) + i / 4 for i in 1:n], cos.(1:n), [cos(i * j) for i in 1:3, j in 1:n])

@testset "a marked loop: $name$mark" for name in (:filled, :read_again, :nested, :array_in_a_pass, :read_by_pass, :skips, :sides), mark in (:_marked, :_apart)
    plain, marked = (getglobal(@__MODULE__, Symbol(:ml_, name, ending)) for ending in ("", mark))
    reference, kept, native = prepare(plain), prepare_nonallocating(marked), prepare(marked)
    # Long and short after each other, so that a buffer is written again.
    for n in (1000, 7, 1000, 1), q in (0.7, -0.3)
        expected = reference(q, ml_inputs(n)...)
        for f in (kept, native)
            total, y = f(q, ml_inputs(n)...)
            @test total ≈ expected[1] rtol = 1e-12
            @test y ≈ expected[2] rtol = 1e-12
        end
    end
    name === :sides || @test kept(0.7, ml_inputs(0)...) == reference(0.7, ml_inputs(0)...)
    fresh = prepare_nonallocating(marked)
    @test ml_bytes(fresh, 0.7, ml_inputs(1000)...) == 0
    # The mark is still in the code that runs, and without the promise that no memory is shared.
    args = (0.7, ml_inputs(3)...)
    @test ml_marks("julia.simdloop", fresh, args) > ml_marks("julia.simdloop", prepare_nonallocating(plain), args)
    @test ml_marks("julia.ivdep", fresh, args) == ml_marks("julia.ivdep", prepare_nonallocating(plain), args)
end

# The marks that `@inbounds` leaves around statements, as generated source writes them.
# `prepare_nonallocating` runs these over reused buffers too, and the marks stay.
const ML_ON, ML_OFF = Expr(:inbounds, true), Expr(:inbounds, :pop)
ml_entry(v::Vector{Float64}, i::Int) = v[i]
for (name, source) in (
        # Around the store alone.
        :store => :(begin
            v = zeros(Float64, length(x))
            for i in 1:length(x)
                $ML_ON
                v[i] = q * x[i]
                $ML_OFF
            end
            v
        end),
        :let_copy => :(let v = copy(x)
            for i in 1:length(x)
                $ML_ON
                v[i] = q * v[i]
                $ML_OFF
            end
            v
        end),
        # What the macro itself leaves, around a store and around a value.
        :expanded => :(begin
            v = zeros(length(x))
            for i in 1:length(x)
                $(macroexpand(Base, :(@inbounds v[i] = q * x[i])))
                v[i] += $(macroexpand(Base, :(@inbounds x[i])))
            end
            v
        end),
        # Around the whole loop, and once more inside it.
        :around => :(begin
            v = zeros(length(x))
            $ML_ON
            for i in 1:length(x)
                $ML_ON
                v[i] = q * x[i]
                $ML_OFF
                v[i] += 1.0
            end
            $ML_OFF
            v
        end),
        # Scopes in each other, with marks of their own.
        :nested_scopes => :(begin
            v = zeros(length(x))
            for i in 1:length(x)
                $ML_ON
                let a = x[i]
                    $ML_ON
                    v[i] = a * q
                    $ML_OFF
                end
                $ML_OFF
            end
            v
        end),
        # Around a branch, and in one of its arms.
        :branches => :(begin
            v = zeros(length(x))
            for i in 1:length(x)
                $ML_ON
                if x[i] > 0
                    v[i] = q * x[i]
                else
                    v[i] = -x[i]
                end
                $ML_OFF
                if v[i] > 0
                    $ML_ON
                    v[i] += x[i]
                    $ML_OFF
                end
            end
            v
        end),
        # An array in every pass, made and read between the marks.
        :array_in_a_pass => :(begin
            v = zeros(length(x))
            for i in 1:length(x)
                $ML_ON
                row = x .* q
                v[i] = row[i] + row[1]
                $ML_OFF
            end
            v
        end),
        # Some passes leave the marked statements early.
        :skips => :(begin
            v = zeros(length(x))
            for i in 1:length(x)
                $ML_ON
                x[i] > 0 || continue
                v[i] = q * x[i]
                $ML_OFF
            end
            v
        end))
    @eval @kernel $(Symbol(:mi_, name))(q::Float64, x::Vector{Float64}) = begin
        y::Vector{Float64} = $source
    end
end
# How often a program turns bounds checks off.
ml_unchecked(ex) = ex isa Expr ? (ex == ML_ON) + sum(ml_unchecked, ex.args; init = 0) : 0

@testset "statements between the marks of @inbounds: $name" for name in (:store, :let_copy, :expanded, :around, :nested_scopes, :branches, :array_in_a_pass, :skips)
    kernel = getglobal(@__MODULE__, Symbol(:mi_, name))
    reference, kept = prepare(kernel), prepare_nonallocating(kernel)
    for n in (1000, 7, 1000, 1, 0), q in (0.7, -0.3)
        x = ml_inputs(n)[1] .- 100
        given = copy(x)
        @test isequal(kept(q, x), reference(q, x))
        @test x == given
    end
    fresh, x = prepare_nonallocating(kernel), ml_inputs(1000)[1]
    @test ml_bytes(fresh, 0.7, x) == 0
    @test ml_unchecked(ReactiveKernels.code_expr(fresh)) >= 1
    # A result that comes back as the input is not written over before it is read.
    @test isequal(fresh(0.5, fresh(0.7, x)), reference(0.5, reference(0.7, x)))
end

# A helper called between the marks keeps its own bounds checks, and marks that do not
# close leave the statement as it is.
@eval @kernel mi_helper(x::Vector{Float64}, k::Int) = begin
    y::Vector{Float64} = begin
        v = zeros(length(x))
        for i in 1:length(x)
            $ML_ON
            v[i] = ml_entry(x, i + k)
            $ML_OFF
        end
        v
    end
end
# Marks without a partner in the block they stand in.
for (name, before, arm, after) in ((:stray_pop, ML_OFF, nothing, nothing), (:stray_true, ML_ON, nothing, nothing),
                                   (:closed_outside, nothing, ML_ON, ML_OFF),
                                   (:checks_on, ML_ON, Expr(:inbounds, false), ML_OFF))
    @eval @kernel $(Symbol(:mi_, name))(x::Vector{Float64}) = begin
        y::Vector{Float64} = begin
            v = zeros(length(x))
            for i in 1:length(x)
                $before
                if x[i] > 0
                    $arm
                    v[i] = 2 * x[i]
                else
                    $arm
                    v[i] = 2 * x[i]
                end
                $after
            end
            v
        end
    end
end
# What the macro leaves around a value, as a statement before another value: by hand, and
# as Base writes it.
const ML_VALUE = Expr(:block, ML_ON, Expr(:local, Expr(:(=), :t, :x)), ML_OFF, :t)
for (name, value) in ((:mi_value_by_hand, ML_VALUE), (:mi_value_expanded, macroexpand(Base, :(@inbounds x))))
    @eval @kernel $name(x::Vector{Float64}) = begin
        y::Vector{Float64} = $(Expr(:block, value, :x))
    end
end
# After the closing mark a read is checked again.
@eval @kernel mi_after(x::Vector{Float64}, k::Int) = begin
    y::Vector{Float64} = begin
        v = zeros(length(x))
        for i in 1:length(x)
            $ML_ON
            v[i] = 2 * x[i]
            $ML_OFF
            v[i] += x[i+k]
        end
        v
    end
end
# A kernel called between the marks keeps the checks of its own reads: with marks in the
# statement, and with the macro in a helper, wherever the call stands.
@kernel mi_entry(x::Vector{Float64}, k::Int) = begin
    e::Float64 = x[k]
end
@eval @kernel mi_called(x::Vector{Float64}, k::Int) = begin
    y::Vector{Float64} = begin
        v = zeros(length(x))
        for i in 1:length(x)
            $ML_ON
            v[i] = mi_entry(x, i + k)
            $ML_OFF
        end
        v
    end
end
for (name, st) in ((:stored, :(v[i] = mi_entry(x, i + k))), (:scaled, :(v[i] = 2 * mi_entry(x, i + k))),
                   (:second, :(v[i] = mi_entry(x, i) + mi_entry(x, i + k))),
                   (:decides, :(if mi_entry(x, i + k) > 0; v[i] = 1.0; end)))
    helper = Symbol(:mi_calls_, name)
    @eval @traceable function $helper(x::Vector{Float64}, k::Int)
        v = zeros(length(x))
        for i in 1:length(x)
            @inbounds $st
        end
        v
    end
    @eval @kernel $(Symbol(:mi_called_, name))(x::Vector{Float64}, k::Int) = begin
        y::Vector{Float64} = $helper(x, k)
    end
end
# How many entries of `x` a program reads where the marks switch the checks off. The errors
# below cannot tell: under `--check-bounds=yes` every read is checked, whatever the marks.
ml_unchecked_reads(ex) = first(ml_unchecked_reads!(ex, Bool[false]))
ml_unchecked_reads!(ex, off) = (0, off)
function ml_unchecked_reads!(ex::Expr, off)
    ex.head === :inbounds && return 0, ex.args[1] === :pop ? off[1:end-1] : [off; ex.args[1]]
    ex.head in (:quote, :inert) && return 0, off
    reads = Int(last(off) && ex.head === :ref && ex.args[1] === :x)
    inner = off
    for a in ex.args
        n, inner = ml_unchecked_reads!(a, inner)
        reads += n
    end
    reads, ex.head === :block ? off : inner
end
@testset "a kernel called between the marks of @inbounds" begin
    x = ml_inputs(10)[1]
    for kernel in (mi_called, mi_called_stored, mi_called_scaled, mi_called_second, mi_called_decides)
        kept, fresh = prepare_nonallocating(kernel), prepare(kernel)
        @test isequal(kept(x, 0), fresh(x, 0))
        @test_throws BoundsError fresh(x, 1)
        @test_throws BoundsError kept(x, 1)
        @test ml_unchecked_reads(ReactiveKernels.code_expr(kept)) == 0
    end
    # The count sees a read between the marks, and none after them or under a `false` one.
    @test ml_unchecked_reads(Expr(:block, ML_ON, :(e = x[k]), :(v[i] = e), ML_OFF, :(e = x[k]))) == 1
    @test ml_unchecked_reads(Expr(:block, ML_ON, Expr(:inbounds, false), :(e = x[k]), ML_OFF, :(v[i] = x[i]), ML_OFF)) == 1
    @test ml_unchecked_reads(ReactiveKernels.code_expr(prepare_nonallocating(mi_after))) == 1
end
@testset "marks of @inbounds that change nothing else" begin
    x = ml_inputs(10)[1]
    for (kernel, inside) in ((mi_helper, x), (mi_after, 3 .* x))
        kept = prepare_nonallocating(kernel)
        @test kept(x, 0) ≈ inside
        @test_throws BoundsError kept(x, 1)
    end
    for kernel in (mi_stray_pop, mi_stray_true, mi_closed_outside, mi_checks_on)
        @test prepare_nonallocating(kernel)(x) == 2 .* x
    end
    for kernel in (mi_value_by_hand, mi_value_expanded)
        @test prepare_nonallocating(kernel)(x) == x
    end
end

# Only the pair of marks closed in a block makes that block a value of `@inbounds`.
@testset "the call of @inbounds in place of its marks" begin
    folded(ex) = Base.remove_linenums!(ReactiveKernels._body_inbounds_calls(ex))
    # Julia versions differ in whether that takes the line of a macro's call too.
    same(ex, want) = folded(ex) == Base.remove_linenums!(want)
    call(ex) = Expr(:macrocall, GlobalRef(Base, Symbol("@inbounds")), LineNumberNode(0), ex)
    @test same(ML_VALUE, call(:x))
    @test same(Expr(:block, ML_VALUE, :x), Expr(:block, call(:x), :x))
    # Another macro with statements of the same shape stays as it is.
    other = Expr(:macrocall, Symbol("@other"), LineNumberNode(0), Expr(:block, Expr(:local, Expr(:(=), :t, :(f(x))))))
    marked = Expr(:block, ML_ON, :(v[1] = 1), ML_OFF)
    @test same(Expr(:block, Expr(:block, other, :t), marked),
        Expr(:block, Expr(:block, other, :t), Expr(:block, call(Expr(:block, :(v[1] = 1))))))
    # The local is read again after the value, so it stays.
    again = Expr(:block, ML_VALUE, :(s += t))
    @test same(again, Expr(:block, Expr(:block, call(Expr(:block, ML_VALUE.args[2])), :t), :(s += t)))
    for ex in (Expr(:block, ML_ON, :x), Expr(:block, ML_OFF, :x), Expr(:block, Expr(:inbounds, false), :x, ML_OFF))
        @test same(ex, ex)
    end
end
