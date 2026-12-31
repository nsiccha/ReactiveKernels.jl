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
        Meta.isexpr(st, :invoke) && depth > 0 && (marks += ml_marks(mark, first(st.args).specTypes, depth - 1))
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

@testset "statements between the marks of @inbounds: $name" for name in (:store, :let_copy, :expanded, :around, :array_in_a_pass, :skips)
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
@eval @kernel mi_open(x::Vector{Float64}) = begin
    y::Vector{Float64} = begin
        v = zeros(length(x))
        for i in 1:length(x)
            $ML_OFF
            v[i] = 2 * x[i]
        end
        v
    end
end
@testset "marks of @inbounds that change nothing else" begin
    x = ml_inputs(10)[1]
    @test prepare_nonallocating(mi_helper)(x, 0) == x
    @test_throws BoundsError prepare_nonallocating(mi_helper)(x, 1)
    @test prepare_nonallocating(mi_open)(x) == 2 .* x
end
