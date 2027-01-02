module CppViewWriteTests
# What a view reads after a write to its parent, in both C++ runtimes
# (`src/cpp_views.jl`). Julia's view reads its parent in place. Each program
# here agrees with native Julia or is refused with a `CppEmissionError` that
# names the case; none may read an old value or freed storage. The programs run
# under the address and undefined-behaviour sanitizers where the compiler has
# them, so a dangling read fails even if the old value is still there.
# The derivative checks run only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin and clang++-21 and opt-21 are found.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError, @traceable
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

const V = Vector{Float64}

# A named view, then a write to its parent.
@kernel range_view(x::V) = begin
    y = begin
        a = x .* 1.0
        w = view(a, 1:2)
        a[1] = 100.0
        sum(w)
    end
end
@kernel gather_view(x::V) = begin
    y = begin
        a = x .* 1.0
        w = view(a, [1, 2])
        a[1] = 100.0
        sum(w)
    end
end
@kernel written_positions(x::V) = begin
    y = begin
        a = x .* 1.0
        i = [1, 2]
        w = view(a, i)
        i[1] = 3
        sum(w)
    end
end
@kernel column_view(x::V) = begin
    y = begin
        B = reshape(x .* 1.0, 3, 1) .+ 0.0
        w = view(B, :, 1)
        r = view(B, 2:3, 1)
        B[2, 1] = 100.0
        sum(w) + 3.0 * sum(r)
    end
end
@kernel pushed_parent(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        push!(a, 1.0)
        a[1] = 100.0
        sum(w)
    end
end
@kernel nested_views(x::V) = begin
    y = begin
        a = copy(x)
        w = view(view(a, 1:3), 1:2)
        g = view(view(a, 1:3), [1, 2])
        h = view(view(a, [3, 1]), 2:2)
        a[1] = 100.0
        sum(w) + sum(g) + sum(h)
    end
end
# `view(v, :)` is the view at the vector's own range.
@kernel whole_view(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, :)
        g = view(view(a, [3, 1]), :)
        a[1] = 100.0
        sum(w) + sum(g)
    end
end
@kernel whole_rebound(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, :)
        a = x .* 2.0
        a[1] = 9.0
        sum(w) + sum(a)
    end
end
@kernel second_name(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        u = w
        a[1] = 100.0
        sum(u) + sum(w)
    end
end
@kernel dotted_writes(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        r = view(a, 2:3)
        a[1:2] .= 4.0
        s = sum(w) + sum(r)
        a .= 5.0
        s + sum(w) + sum(r)
    end
end
@kernel sorted_parent(x::V) = begin
    y = begin
        a = x .* -1.0
        w = view(a, [1, 2])
        r = view(a, 1:1)
        sort!(a)
        sum(w) + r[1]
    end
end

# A view a conditional chooses.
@kernel chosen_view(x::V) = begin
    y = begin
        w = copy(x)
        p = x[1] > 0 ? view(w, 1:2) : view(w, 2:3)
        w[1] = 5.0
        p[1] + w[2]
    end
end
@kernel chosen_gather(x::V) = begin
    y = begin
        w = copy(x)
        p = x[1] > 0 ? view(w, [1, 2]) : view(w, [2, 3])
        w[1] = 5.0
        p[1] + w[2]
    end
end
@kernel view_or_array(x::V) = begin
    y = begin
        w = copy(x)
        p = x[1] > 0 ? view(w, 1:2) : zeros(2)
        sum(p)
    end
end
@kernel view_or_array_written(x::V) = begin
    y = begin
        w = copy(x)
        p = x[1] > 0 ? view(w, 1:2) : zeros(2)
        w[1] = 5.0
        sum(p)
    end
end
@kernel written_in_an_arm(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        if x[1] > 0
            a[1] = 9.0
        end
        sum(w)
    end
end

# Helpers that write what they also view, or return a view.
@traceable function write_then_read(w, v)
    w[1] = 5.0
    return v[1]
end
@traceable add_one!(w) = (w[1] += 1.0; nothing)
@traceable window(v) = view(v, 1:2)
@traceable picked(v) = view(v, [1, 2])
@traceable function own_window(v)
    a = v .* 2.0
    a[1] = 7.0
    return view(a, 1:2)
end
@traceable window_or_twice(v) = v[1] > 1.5 ? view(v, 1:2) : v .* 2.0
@kernel helper_range(x::V) = begin
    y = begin
        w = copy(x)
        write_then_read(w, view(w, 1:2))
    end
end
@kernel helper_gather(x::V) = begin
    y = begin
        w = copy(x)
        write_then_read(w, view(w, [1, 2]))
    end
end
@kernel helper_writes(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        add_one!(a)
        sum(w)
    end
end
@kernel returned_range(x::V) = begin
    y = begin
        a = copy(x)
        w = window(a)
        a[1] = 100.0
        sum(w)
    end
end
@kernel returned_gather(x::V) = begin
    y = begin
        a = copy(x)
        w = picked(a)
        a[1] = 100.0
        sum(w)
    end
end

# A view that outlives the scope of its parent.
@kernel escaped_helper(x::V) = begin
    y = sum(own_window(x))
end
@kernel escaped_let(x::V) = begin
    y = begin
        a = copy(x)
        w = let b = x .* 3.0
            view(b, 1:2)
        end
        a[1] = 9.0
        sum(w) + a[1]
    end
end
@kernel escaped_port(x::V) = begin
    z = begin
        a = x .* 2.0
        view(a, 1:2)
    end
    y = sum(z)
end
@kernel escaped_either(x::V) = begin
    y = sum(window_or_twice(x))
end
@kernel temporary_parent(x::V) = begin
    y = begin
        w = view(x .* 2.0, 1:2)
        g = view(x .* 2.0, [1, 2])
        sum(w) + sum(g)
    end
end
@kernel rebound_parent(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        a[1] = 10.0
        a = x .* 2.0
        a[2] = 9.0
        sum(w)
    end
end
# The column and the array assigned read the parent that the name then leaves.
@kernel rebound_matrix(x::V) = begin
    y = begin
        B = reshape(x .* 1.0, 3, 1) .+ 0.0
        w = view(B, :, 1)
        B = B .* w[2]
        B[1, 1] = 50.0
        B = B .+ 1.0
        sum(w) + 10.0 * sum(B)
    end
end
@kernel rebound_in_an_arm(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        if x[1] > 0
            a = x .* 2.0
            a[2] = 9.0
        end
        sum(w) + a[2]
    end
end
@kernel rebound_gather(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        a = x .* 2.0
        sum(w)
    end
end

# Loops.
@kernel temporary_in_loop(x::V) = begin
    y = begin
        w = copy(x)
        for i in 2:length(w)
            w[i] = sum(view(w, 1:(i - 1))) + 1.0
        end
        w[end]
    end
end
@kernel loop_reads_then_writes(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        s = 0.0
        for j in 1:2
            for i in 1:3
                s += sum(w) + w[1]
                a[1] += 1.0
            end
        end
        s
    end
end
@kernel while_reads(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        s = 0.0
        while sum(w) < 9.0
            s += w[1]
            a[1] += 1.0
        end
        s
    end
end
@kernel view_in_loop(x::V) = begin
    y = begin
        a = copy(x)
        s = 0.0
        for i in 1:3
            w = view(a, 1:2)
            g = view(a, [2, 3])
            s += sum(w) + sum(g)
            a = a .* 2.0
        end
        s
    end
end
@kernel view_kept_by_loop(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        s = 0.0
        for i in 1:3
            b = x .* i
            w = view(b, 1:2)
            s += sum(w)
        end
        s + sum(w)
    end
end
@kernel over_view(x::V) = begin
    y = begin
        a = copy(x)
        s = 0.0
        for v in view(a, 1:3)
            a[3] = 50.0
            s += v
        end
        s
    end
end
@kernel over_gather(x::V) = begin
    y = begin
        a = copy(x)
        s = 0.0
        for v in view(a, [1, 2, 3])
            a[3] = 50.0
            s += v
        end
        s
    end
end
@kernel comprehension_writes(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        z = [begin
                 a[1] = t
                 w[1]
             end for t in x]
        sum(z)
    end
end

@kernel comprehension_over_gather(x::V) = begin
    y = begin
        a = copy(x)
        z = [begin
                 a[3] = 50.0
                 v
             end for v in view(a, [1, 2, 3])]
        sum(z)
    end
end
# An inner block reads the view again, then assigns the outer local.
@kernel assigned_after_read(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        a[1] = 9.0
        s = 0.0
        if x[3] > 0
            s += sum(w)
            w = view(a, [2, 3])
        end
        s + sum(w)
    end
end
# A view taken through a name that then holds another array.
@kernel view_of_itself(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [3, 1, 2])
        w = view(w, 2:3)
        s = sum(w)
        a[1] = 9.0
        s
    end
end
@kernel view_of_itself_written(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [3, 1, 2])
        w = view(w, 2:3)
        a[1] = 9.0
        sum(w)
    end
end
@kernel last_entries(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [3, 1, 2])
        a[2] = 9.0
        a[1] = 8.0
        w[end] + 10.0 * w[begin + 1] + 100.0 * sum(w[2:end])
    end
end

# Other holders of a view.
@kernel closure_view(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        u = view(a, [2, 1])
        g = t -> t * w[1] + u[2]
        a[1] = 100.0
        g(2.0)
    end
end
@kernel tuple_view(x::V) = begin
    y = begin
        a = copy(x)
        t = (view(a, 1:2), 1.0)
        a[1] = 100.0
        t[1][1] + t[2]
    end
end
@kernel tuple_gather(x::V) = begin
    y = begin
        a = copy(x)
        t = (view(a, [1, 2]), 1.0)
        a[1] = 100.0
        t[1][1] + t[2]
    end
end
@kernel stored_over_array(x::V) = begin
    y = begin
        a = copy(x)
        p = zeros(2)
        p = view(a, 1:2)
        a[1] = 100.0
        sum(p)
    end
end
@kernel transposed_gather(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        r = transpose(w)
        a[1] = 9.0
        r * [1.0, 2.0]
    end
end
@kernel reassigned_view(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        s = sum(w)
        w = view(a, 2:3)
        a[2] = 9.0
        s += sum(w)
        w = view(a, [3, 1])
        s + sum(w)
    end
end

# A name that a view was taken or kept through, then assigned another array.
@kernel second_name_rebound(x::V) = begin
    y = begin
        a = copy(x)
        b = x .* 2.0
        w = view(a, [1, 2])
        u = w
        w = view(b, [1, 2])
        a[1] = 9.0
        sum(u) + sum(w)
    end
end
@kernel kept_before_and_after(x::V) = begin
    y = begin
        a = copy(x)
        p = zeros(2)
        q = zeros(2)
        w = view(a, 1:2)
        p = w
        a[1] = 9.0
        q = w
        sum(p) + 10.0 * sum(q)
    end
end
@kernel rebound_then_written(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        a = x .* 2.0
        a[1] = 50.0
        sum(w) + a[1]
    end
end
@kernel literal_parent(x::V) = begin
    y = begin
        a = [1.0, 2.0, 3.0]
        w = view(a, [1, 2])
        a[1] = x[1]
        sum(w)
    end
end
@kernel arms_assign_first(x::V) = begin
    y = begin
        a = copy(x)
        if x[1] > 0
            p = view(a, [1, 2])
        else
            p = view(x, [2, 3])
        end
        a[1] = 9.0
        sum(p)
    end
end

# A loop that gives an outer local another view: the next run reads that one.
@kernel refreshed_at_the_end(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        s = 0.0
        for i in 1:2
            for j in 1:2
                s += sum(w)
                a[1] += 1.0
                w = view(a, [1, 2])
            end
            s += w[1]
        end
        s
    end
end
@kernel refreshed_before_a_read(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        s = sum(w)
        for i in 1:3
            a[1] += 1.0
            w = view(a, [1, 2])
            s += sum(w)
        end
        s
    end
end
@kernel taken_for_the_next_run(x::V) = begin
    y = begin
        a = copy(x)
        b = x .* 2.0
        w = view(b, [1, 2])
        s = 0.0
        for i in 1:3
            a[1] += 1.0
            s += sum(w)
            w = view(a, [1, 2])
        end
        s
    end
end
@kernel left_in_the_middle(x::V) = begin
    y = begin
        a = copy(x)
        b = x .* 2.0
        w = view(b, [1, 2])
        for i in 1:3
            w = view(a, [1, 2])
            a[1] += 1.0
            if i == 2
                break
            end
            w = view(b, [1, 2])
        end
        sum(w)
    end
end
@kernel written_through_a_later_name(x::V) = begin
    y = begin
        a = copy(x)
        b = x .* 2.0
        w = view(a, [1, 2])
        c = b
        s = 0.0
        for i in 1:3
            s += sum(w)
            c[1] = 7.0 * i
            c = a
        end
        s
    end
end

# Writes that no view sees.
@kernel unrelated_writes(x::V) = begin
    y = begin
        a = copy(x)
        b = copy(a)
        w = view(a, [1, 2])
        out = zeros(2)
        b[1] = 9.0
        for i in 1:2
            out[i] = w[i] * 2.0
        end
        sum(out) + b[1]
    end
end

# A splat passes the view itself, and `similar` makes an array of its own.
@traceable function write_then_sum(w, v)
    w[1] = 50.0
    return sum(v)
end
@kernel splat_range(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        write_then_sum((a, w)...) + sum(w)
    end
end
@kernel splat_gather(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, [1, 2])
        write_then_sum((a, w)...) + sum(w)
    end
end
@kernel similar_rebound(x::V) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        a = similar(a)
        a .= 7.0
        sum(w) + sum(a)
    end
end

# Two parameters of a helper may be one array, so a write into one is a write
# into the other, but not where one's array is new and only the call holds it:
# copied, written as it is, or in a field of a record. `s = x` is a copy of `x`
# there, which such a write leaves as it was.
@kernel fill_copy(x::V, s0::V, bank0::V) = begin
    bank = begin
        bank = copy(bank0)
        s = s0
        i = 0
        while i < length(bank)
            i += 1
            s = x
            bank[i] = 1.0
            bank[i] = bank[i] + s[i]
        end
        bank
    end
end
@traceable function fill_given(x, s0, bank)
    s = s0
    for i in eachindex(bank)
        s = x
        bank[i] = 1.0
        bank[i] = bank[i] + s[i]
    end
    return sum(bank)
end
@traceable function fill_fields(state, x)
    s = copy(state.s)
    bank = copy(state.bank)
    for i in eachindex(bank)
        s = x
        bank[i] = 1.0
        bank[i] = bank[i] + s[i]
    end
    return sum(bank)
end
@traceable function chosen_after(a, b)
    w = b[1] > 0 ? view(b, [1, 2]) : view(b, [2, 1])
    a[1] = 50.0
    return sum(w)
end
@traceable function gathered_after(a, b)
    w = view(b, [1, 2])
    a[1] = 50.0
    return sum(w)
end
@kernel fresh_copied(x::V) = begin
    y = sum(fill_copy(x, zeros(length(x)), zeros(2)))
end
@kernel fresh_given(x::V) = begin
    y = fill_given(x, zeros(length(x)), zeros(2))
end
@kernel fresh_fields(x::V) = begin
    y = fill_fields((s = zeros(length(x)), bank = zeros(2)), x)
end
@kernel fresh_beside_chosen(x::V) = begin
    y = chosen_after(zeros(2), x)
end
@kernel shared_chosen(x::V) = begin
    y = begin
        a = copy(x)
        chosen_after(a, a)
    end
end
@kernel shared_fields(x::V) = begin
    y = begin
        a = copy(x)
        fill_fields((s = zeros(length(x)), bank = a), a) + a[1]
    end
end
# One helper, called with an array of its own and with one array twice.
@kernel fresh_and_shared(x::V) = begin
    y = begin
        a = copy(x)
        gathered_after(zeros(2), x) + 100.0 * gathered_after(a, a) + 10000.0 * gathered_after(copy(x), a)
    end
end

# `depth` loops, one in another, that each take a view, read it and one from
# outside the nest after the loops within, and then write the parent of both.
function view_nest(name, depth)
    body = ""
    for level in depth:-1:1
        body = """
        for i$level in 1:2
            w$level = view(a, [1, 2])
            $body
            s += sum(w$level) + sum(w)
            a[1] += 0.25
        end"""
    end
    Core.eval(@__MODULE__, Meta.parse("""
    @kernel $name(x::V) = begin
        y = begin
            a = copy(x)
            w = view(a, [2, 1])
            s = 0.0
            $body
            s
        end
    end"""))
end
view_nest(:view_nest_3, 3)
view_nest(:view_nest_16, 16)

# One statement writes into an array that others read: each of them reads it as it
# was computed, as in native Julia.
@traceable write_first(a, v) = (a[1] = v; sum(a))
@traceable add_first(a, v) = (a[1] += v; sum(a))
@kernel called_writes(x::V) = begin
    a::V = x .* 1.0
    s::Float64 = add_first(a, 1.0)
    t::Float64 = add_first(a, 1.0)
    y::Float64 = s + 1000.0 * t
end
@kernel cells_write(x::V) = begin
    a::V = x .* 1.0
    c::V = plate(eachindex(x)) do i
        add_first(a, 10.0^i)
    end
    y::Float64 = c[1] + 1000.0 * c[2] + 1.0e6 * c[3]
end
@kernel steps_write(x::V) = begin
    a::V = x .* 1.0
    c::V = scan(x, Ref(a); init = 0.0) do carry, v, xs
        n = carry + add_first(xs, v)
        (n, n)
    end
    y::Float64 = c[1] + 1000.0 * c[2] + 1.0e6 * c[3] + sum(a)
end
@kernel cells_write_copies(x::V) = begin
    a::V = x .* 1.0
    c::V = plate(x, Ref(a)) do v, xs
        add_first(copy(xs), v)
    end
    y::Float64 = c[1] + 1000.0 * c[2] + 1.0e6 * c[3] + sum(a)
end
@kernel cells_write_inputs(x::V) = begin
    c::V = plate(x, Ref(x)) do v, xs
        add_first(xs, v)
    end
    y::Float64 = c[1] + 1000.0 * c[2] + 1.0e6 * c[3]
end
@kernel writing_child(a::V) = begin
    s::Float64 = write_first(a, 100.0)
end
@traceable beside_child(a) = writing_child(a) + 1000.0 * sum(a)
@kernel child_writes(x::V) = begin
    a::V = x .* 1.0
    y::Float64 = beside_child(a)
end
@traceable write_field(t) = (t[1][1] = 100.0; sum(t[1]))
@kernel tuple_field_writes(x::V) = begin
    pair::Tuple{V,Float64} = (x .* 1.0, 2.0)
    s::Float64 = write_field(pair)
    y::Float64 = s + 1000.0 * sum(pair[1])
end
@kernel named_field_writes(x::V) = begin
    pair::@NamedTuple{first::V, n::Float64} = (first = x .* 1.0, n = 2.0)
    s::Float64 = write_field(pair)
    y::Float64 = s + 1000.0 * sum(pair.first)
end

# A list, a list of lists or a tuple that holds copied views of `w`, which is
# written afterwards. Julia's list holds the views, so a read of its elements
# sees the write.
macro listed(name, body)
    esc(:(@kernel $name(x::V) = begin
        y = begin
            w = x .* 1.0
            i, k = [1, 3], [2, 1]
            $(body.args...)
        end
    end))
end
@traceable two_views(w, i) = [view(w, i), view(w, i)]
@traceable two_named_views(w, i) = (rows = [view(w, i), view(w, i)]; rows)
@traceable picked(rows, k) = rows[k]
@traceable row_copies(rows) = [copy(r) for r in rows]
@traceable named_row_copies(rows) = (out = [copy(r) for r in rows]; out)
@traceable write_first!(w, value) = (w[1] = value; value)
@traceable written_views!(w, i) = (w[1] = 100.0; [view(w, i), view(w, i)])
@traceable sum_at(w, i) = sum(w[i])
@traceable copy_in_tuple(a) = (copy(a), 1.0)
struct ListRecord
    rows::Vector{V}
    n::Float64
end
@listed list_literal begin rows = [view(w, i), view(w, i)]; w[1] = 100.0; rows[1][1] end
@listed list_positions begin rows = [view(w, i), view(w, i)]; i[1] = 2; rows[1][1] end
@listed list_cells begin rows = [view(w, i) for n in k]; w[1] = 100.0; rows[1][1] end
@listed list_matrix begin rows = [view(w, i) for n in 1:2, m in 1:2]; w[1] = 100.0; rows[2, 1][1] end
@listed list_mapped begin rows = map(n -> view(w, i), k); w[1] = 100.0; rows[1][1] end
@listed list_dotted begin rows = (n -> view(w, i)).(k); w[1] = 100.0; rows[1][1] end
@listed list_filled begin rows = fill(view(w, i), 2); w[1] = 100.0; rows[1][1] end
@listed list_gathered begin rows = [view(w, i), view(w, k)]; g = rows[k]; w[1] = 100.0; g[2][1] end
@listed list_gathered_later begin rows = [view(w, i), view(w, k)]; w[1] = 100.0; g = rows[k]; g[2][1] end
@listed list_viewed begin rows = [view(w, i), view(w, k)]; g = view(rows, k); w[1] = 100.0; g[2][1] end
@listed list_copied begin rows = [view(w, i), view(w, i)]; g = copy(rows); w[1] = 100.0; g[1][1] end
@listed list_joined begin rows = reduce(vcat, [[view(w, i)], [view(w, k)]]); w[1] = 100.0; rows[1][1] end
@listed list_of_lists begin rows = [[view(w, i)], [view(w, k)]]; w[1] = 100.0; rows[1][1][1] end
@listed list_of_list_cells begin rows = [[view(w, i) for n in 1:2] for m in k]; w[1] = 100.0; rows[1][1][1] end
@listed list_of_tuples begin rows = [(view(w, i), 1.0), (view(w, i), 2.0)]; w[1] = 100.0; rows[1][1][1] end
@listed list_of_named begin rows = [(a = view(w, i), n = 1)]; w[1] = 100.0; rows[1].a[1] end
@listed list_in_tuple begin t = ([view(w, i)], 1.0); w[1] = 100.0; t[1][1][1] end
@listed list_copied_in_tuple begin rows = [view(w, i)]; t = (copy(rows), 1.0); w[1] = 100.0; t[1][1][1] end
@listed list_in_returned_tuple begin t = copy_in_tuple([view(w, i)]); w[1] = 100.0; t[1][1][1] end
@listed list_in_nested_tuples begin rows = [view(w, i)]; t = ((copy(rows), 1.0), 2.0); w[1] = 100.0; t[1][1][1][1] end
@listed list_in_record begin rows = [view(w, i)]; r = ListRecord(copy(rows), 1.0); w[1] = 100.0; r.rows[1][1] end
@listed list_beside_array begin rows = [view(w, i), copy(w)]; w[1] = 100.0; rows[1][1] end
@listed list_second_name begin rows = [view(w, i), view(w, i)]; q = rows; w[1] = 100.0; q[1][1] end
@listed list_element begin rows = [view(w, i), view(w, i)]; r = rows[1]; w[1] = 100.0; r[1] end
@listed list_either begin rows = x[2] > 0 ? [view(w, i)] : [view(w, k)]; w[1] = 100.0; rows[1][1] end
@listed list_from_an_arm begin rows = [view(w, k)]; if x[2] > 0; rows = [view(w, i)]; end; w[1] = 100.0; rows[1][1] end
@listed list_written_in_an_arm begin rows = [view(w, i)]; if x[2] > 0; w[1] = 100.0; end; rows[1][1] end
@listed list_returned begin rows = two_views(w, i); w[1] = 100.0; rows[1][1] end
@listed list_returned_by_name begin rows = two_named_views(w, i); w[1] = 100.0; rows[1][1] end
@listed list_picked begin rows = picked([view(w, i), view(w, k)], k); w[1] = 100.0; rows[2][1] end
@listed list_written_by_helper begin rows = [view(w, i), view(w, i)]; z = write_first!(w, 100.0); rows[1][1] + z end
@listed list_looped begin rows = [view(w, i), view(w, i)]; w[1] = 100.0; s = 0.0; for r in rows; s += r[1]; end; s end
@listed list_summed begin rows = [view(w, i), view(w, i)]; w[1] = 100.0; sum(r[1] for r in rows) end
@listed list_written_by_a_loop begin rows = [view(w, i)]; s = 0.0; for n in 1:2; s += rows[1][1]; w[1] = 100.0; end; s end
@listed list_written_as_it_runs begin rows = [view(w, i), view(w, i)]; s = 0.0; for r in rows; s += r[1]; w[1] = 100.0; end; s end
@listed list_written_by_cells begin rows = [begin w[1] = 1.0 * n; view(w, i) end for n in 1:2]; rows[1][1] end
@listed list_viewed_element begin rows = [w, w]; q = view(rows[1], i); w[1] = 100.0; q[1] end
# No view in these misses a write, and each translates.
@listed list_unwritten begin rows = [view(w, i), view(w, k)]; rows[1][1] + rows[2][2] end
@listed list_after_write begin w[1] = 100.0; rows = [view(w, i) for n in k]; g = rows[k]; rows[1][1] + g[2][2] end
@listed list_lists_after_write begin w[1] = 100.0; rows = [[view(w, i) for n in 1:2] for m in k]; rows[2][1][1] end
@listed list_read_before begin rows = [view(w, i), view(w, k)]; s = rows[1][1]; w[1] = 100.0; s + w[1] end
@listed list_of_ranges begin rows = [view(w, 1:2), view(w, 2:3)]; w[1] = 100.0; rows[1][1] end
@listed list_of_arrays begin rows = [w, w]; w[1] = 100.0; rows[1][1] end
@listed list_typed begin rows = V[view(w, i), view(w, k)]; w[1] = 100.0; rows[1][1] end
@listed list_typed_cells begin rows = V[view(w, i) for n in k]; w[1] = 100.0; rows[1][1] end
@listed list_of_copies begin rows = [copy(view(w, i)) for n in k]; w[1] = 100.0; rows[1][1] end
@listed list_of_gathers begin rows = [w[i], w[k]]; w[1] = 100.0; rows[1][1] end
@listed list_computed begin rows = [view(w, i) .* 2.0 for n in k]; w[1] = 100.0; rows[1][1] end
@listed list_dotted_copies begin rows = copy.([view(w, i), view(w, k)]); w[1] = 100.0; rows[1][1] end
@listed list_returned_copies begin rows = row_copies([view(w, i), view(w, k)]); w[1] = 100.0; rows[1][1] end
@listed list_returned_named_copies begin rows = named_row_copies([view(w, i), view(w, k)]); w[1] = 100.0; rows[1][1] end
@listed list_returned_after_write begin rows = written_views!(w, i); rows[1][1] end
@listed list_remade begin rows = [view(w, i)]; w[1] = 100.0; rows = [view(w, i)]; rows[1][1] end
@listed list_of_each_run begin s = 0.0; for n in 1:2; rows = [view(w, i)]; s += rows[1][1]; w[1] = 100.0; end; s end
@listed list_of_own_cells begin rows = [begin u = copy(w); u[1] = 1.0 * n; view(u, i) end for n in 1:2]; rows[1][1] + rows[2][1] end
@listed list_beside_a_written_array begin u = copy(w); rows = [view(w, i)]; u[1] = 100.0; rows[1][1] + u[1] end
@listed list_beside_a_reader begin rows = [view(w, i), view(w, k)]; z = sum_at(x, i) + sum_at(w, k); rows[1][1] + z end
@listed returned_view_copy begin t = copy_in_tuple(view(w, i)); w[1] = 100.0; t[1][1] end
# A list keeps its length and its axes.
@listed list_measured begin rows = [view(w, i), view(w, k)]; w[1] = 100.0; length(rows) + size(rows, 1) + w[1] end
@listed list_measured_by_loops begin
    rows = [view(w, i), view(w, k)]
    w[1] = 100.0
    s = 0.0
    for n in eachindex(rows); s += w[n]; end
    for n in 1:length(rows); s += w[n]; end
    s
end

const STALE = "read after a write"
const LOOPED = "a loop reads a view and writes its parent"
const REASSIGNED = "read after a loop or an arm assigned the name of its parent another array"
# The exception runtime's tuple holds a copy of an array that another name reads.
const HELD = "the exception runtime's tuple holds a copy, which misses the write"
const HELD_WRITE = "writing an array of a tuple is not translated yet by the exception runtime"
const TAKEN = "shares an array only with a name that is new there"
const KEPT = "holds its first one is not translated yet by the exception runtime"
# Each program with the message that each runtime refuses it with, or
# `nothing` where it translates.
const CASES = [
    # kernel                        exceptions                     portable
    (:range_view,             nothing,                       nothing),
    (:gather_view,            nothing,                       nothing),
    (:written_positions,      nothing,                       nothing),
    (:column_view,            nothing,                       nothing),
    (:pushed_parent,          "push!",                       "push!"),
    (:nested_views,           nothing,                       nothing),
    (:whole_view,             nothing,                       nothing),
    (:whole_rebound,          nothing,                       nothing),
    (:second_name,            nothing,                       nothing),
    (:dotted_writes,          nothing,                       nothing),
    (:sorted_parent,          nothing,                       nothing),
    (:chosen_view,            nothing,                       nothing),
    (:chosen_gather,          STALE,                         STALE),
    (:view_or_array,          nothing,                       nothing),
    (:view_or_array_written,  STALE,                         nothing),
    (:written_in_an_arm,      nothing,                       nothing),
    (:helper_range,           nothing,                       nothing),
    (:helper_gather,          nothing,                       "also passed a view of it"),
    (:helper_writes,          nothing,                       nothing),
    (:returned_range,         nothing,                       nothing),
    (:returned_gather,        STALE,                         STALE),
    (:returned_view_copy,     nothing,                       nothing),
    (:escaped_helper,         nothing,                       nothing),
    (:escaped_let,            nothing,                       nothing),
    (:escaped_port,           nothing,                       nothing),
    (:escaped_either,         nothing,                       nothing),
    (:temporary_parent,       nothing,                       nothing),
    (:rebound_parent,         nothing,                       nothing),
    (:rebound_matrix,         nothing,                       nothing),
    (:rebound_in_an_arm,      REASSIGNED,                    nothing),
    (:rebound_gather,         nothing,                       nothing),
    (:temporary_in_loop,      nothing,                       nothing),
    (:loop_reads_then_writes, nothing,                       nothing),
    (:while_reads,            nothing,                       nothing),
    (:view_in_loop,           nothing,                       nothing),
    (:view_kept_by_loop,      nothing,                       nothing),
    (:over_view,              nothing,                       nothing),
    (:over_gather,            LOOPED,                        LOOPED),
    (:comprehension_writes,   LOOPED,                        LOOPED),
    (:comprehension_over_gather, LOOPED,                     LOOPED),
    (:assigned_after_read,    STALE,                         STALE),
    (:view_of_itself,         nothing,                       nothing),
    (:view_of_itself_written, STALE,                         STALE),
    (:last_entries,           nothing,                       nothing),
    (:closure_view,           nothing,                       nothing),
    (:tuple_view,             HELD,                          nothing),
    (:tuple_gather,           HELD,                          STALE),
    (:stored_over_array,      nothing,                       nothing),
    (:transposed_gather,      nothing,                       nothing),
    (:reassigned_view,        nothing,                       nothing),
    (:second_name_rebound,    nothing,                       nothing),
    (:kept_before_and_after,  nothing,                       nothing),
    (:rebound_then_written,   nothing,                       nothing),
    (:literal_parent,         nothing,                       nothing),
    (:arms_assign_first,      "has no C++ local for it yet", STALE),
    (:refreshed_at_the_end,   nothing,                       nothing),
    (:refreshed_before_a_read, nothing,                      nothing),
    (:taken_for_the_next_run, STALE,                         STALE),
    (:left_in_the_middle,     STALE,                         STALE),
    (:written_through_a_later_name, KEPT,                    nothing),
    (:unrelated_writes,       nothing,                       nothing),
    (:splat_range,            HELD_WRITE,                    nothing),
    (:splat_gather,           HELD_WRITE,                    "also passed a view of it"),
    (:similar_rebound,        nothing,                       nothing),
    (:fresh_copied,           KEPT,                          nothing),
    (:fresh_given,            KEPT,                          nothing),
    (:fresh_fields,           nothing,                       nothing),
    (:fresh_beside_chosen,    nothing,                       nothing),
    (:shared_chosen,          STALE,                         STALE),
    (:shared_fields,          TAKEN,                         nothing),
    (:fresh_and_shared,       nothing,                       nothing),
    (:view_nest_3,            nothing,                       nothing),
    (:called_writes,          nothing,                       nothing),
    (:cells_write,            nothing,                       nothing),
    (:steps_write,            nothing,                       nothing),
    (:cells_write_copies,     nothing,                       nothing),
    (:cells_write_inputs,     nothing,                       nothing),
    (:child_writes,           nothing,                       nothing),
    (:tuple_field_writes,     nothing,                       nothing),
    (:named_field_writes,     nothing,                       nothing),
]
# Lists of arrays, which only the portable runtime has.
const NESTED = "nested arrays require reference-preserving portable storage"
append!(CASES, [(name, refusal === LOOPED ? LOOPED : NESTED, refusal) for (refusal, names) in [
    STALE => [:list_literal, :list_positions, :list_cells, :list_matrix, :list_mapped, :list_dotted, :list_filled,
        :list_gathered, :list_gathered_later, :list_viewed, :list_copied, :list_joined, :list_of_lists,
        :list_of_list_cells, :list_of_tuples, :list_of_named, :list_in_tuple, :list_copied_in_tuple,
        :list_in_returned_tuple, :list_in_nested_tuples, :list_in_record, :list_beside_array, :list_second_name, :list_element, :list_either, :list_from_an_arm,
        :list_written_in_an_arm, :list_returned, :list_returned_by_name, :list_picked, :list_written_by_helper,
        :list_looped, :list_summed, :list_written_by_a_loop, :list_written_as_it_runs],
    LOOPED => [:list_written_by_cells],
    nothing => [:list_viewed_element, :list_unwritten, :list_after_write, :list_lists_after_write, :list_read_before,
        :list_of_ranges, :list_of_arrays, :list_typed, :list_typed_cells, :list_of_copies, :list_of_gathers,
        :list_computed, :list_dotted_copies, :list_returned_copies, :list_returned_named_copies,
        :list_returned_after_write, :list_remade, :list_of_each_run, :list_of_own_cells,
        :list_beside_a_written_array, :list_beside_a_reader, :list_measured, :list_measured_by_loops],
] for name in names])
kernel(name) = getglobal(CppViewWriteTests, name)
const INPUTS = ([1.0, 2.0, 3.0], [-0.5, 4.0, 0.25], [2.0, -3.5, 1.5])

@testset "C++ views and later writes to their parents: $runtime" for (column, runtime) in
                                                                      ((2, :exceptions), (3, :portable))
    translated = Symbol[]
    for case in CASES
        name, refusal = case[1], case[column]
        if refusal === nothing
            push!(translated, name)
        else
            error = try
                cpp_source(kernel(name); want = :y, runtime)
                nothing
            catch e
                e
            end
            @testset "$name is refused" begin
                @test error isa CppEmissionError
                @test occursin(refusal, sprint(showerror, error))
            end
        end
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the emitted functions"
        continue
    end
    sources = [cpp_source(kernel(name); want = :y, name, runtime) for name in translated]
    calls = [runtime === :portable ?
        "{ double out = 0; int status = $name(x, 3, &out); std::printf(\"%d %.17g\\n\", status, out); }" :
        "std::printf(\"0 %.17g\\n\", $name(x, 3));" for name in translated]
    # Each call reads an allocation of its own, so a read past it is seen too.
    program = """
    $(join(sources, "\n"))
    #include <cstdio>
    #include <vector>
    int main() {
      const std::vector<std::vector<double>> inputs{$(join(("{" * join(x, ", ") * "}" for x in INPUTS), ", "))};
      for (const auto& input : inputs) {
        const double* x = input.data();
        $(join(calls, "\n    "))
      }
    }
    """
    mktempdir() do dir
        file, binary = joinpath(dir, "views.cpp"), joinpath(dir, "views")
        write(file, program)
        flags = runtime === :portable ? ["-fno-exceptions"] : String[]
        run(`$compiler -std=c++17 -O1 $(cpp_sanitizers(; compiler)) $flags $file -o $binary`)
        lines = split(chomp(read(addenv(`$binary`, "ASAN_OPTIONS" => "detect_leaks=0"), String)), '\n')
        @test length(lines) == length(INPUTS) * length(translated)
        results = Iterators.Stateful(lines)
        for x in INPUTS, name in translated
            status, value = split(popfirst!(results))
            @testset "$name" begin
                @test status == "0"
                @test parse(Float64, value) == prepare(kernel(name); want = :y)(copy(x))
            end
        end
    end
end

# A program that never writes a viewed parent takes each view once.
@kernel read_only_views(x::V, idx::Vector{Int64}) = begin
    y = begin
        a = x .* 2.0
        w = view(a, idx)
        s = sum(w)
        for i in eachindex(w)
            s += w[i]
        end
        a[1] = 0.0
        s + a[1]
    end
end
@testset "a view is copied again only after a write: $runtime" for runtime in (:exceptions, :portable)
    source = cpp_source(read_only_views; want = :y, runtime)
    @test count("rk_current_view", source) == 0
    @test count("rk_current_view", cpp_source(gather_view; want = :y, runtime)) > 0
end

# Only a parameter that may hold the written array takes its view again, and a
# refusal names a helper's local as it is written there.
@testset "a write into an array only the call holds" begin
    portable(spec) = cpp_source(spec; want = :y, runtime = :portable)
    @test count("rk_current_view", portable(fresh_copied)) == 0
    @test count("rk_current_view", portable(fresh_given)) == 0
    # The helper that writes the array its view reads takes it again; the one
    # that writes an array of its own does not.
    source = portable(fresh_and_shared)
    @test count("auto&& rk_current_view", source) == 1
    error = try portable(shared_chosen) catch e; e end
    @test error isa CppEmissionError
    @test occursin("`w` is a view", sprint(showerror, error))
end

# Each loop of a nest is lowered a few times, not twice as often as the loop
# around it, which lowered the innermost of these 2^16 times.
@testset "views in a deep loop nest are settled together: $runtime" for runtime in (:exceptions, :portable)
    elapsed = @elapsed deep = cpp_source(view_nest_16; want = :y, runtime)
    @test elapsed < 10
    # Each level's write, once.
    @test count("0.25", deep) == 16
end

# Ordinary derivatives through a view and a write to its parent.
@kernel range_gradient(q::V) = begin
    y = begin
        a = q .* q
        w = view(a, 1:2)
        a[1] = q[2] * q[3]
        sum(w .* w)
    end
end
@kernel gather_gradient(q::V) = begin
    y = begin
        a = q .* q
        w = view(a, [2, 1])
        s = 0.0
        for i in 1:2
            s += w[2] * w[1]
            a[1] = q[2] * q[3]
        end
        s
    end
end
@kernel column_gradient(q::V) = begin
    y = begin
        B = reshape(q .* q, 3, 1) .+ 0.0
        w = view(B, 1:2, 1)
        B[1, 1] = q[2] * q[3]
        sum(w .* w)
    end
end
# With a₁ written to q₂q₃: the range and column give (q₂q₃)² + q₂⁴, and the
# gather q₂²q₁² before the write plus q₂²·q₂q₃ after it.
squares_gradient(q) = [0.0, 2q[2] * q[3]^2 + 4q[2]^3, 2q[2]^2 * q[3]]
const GRADIENTS = [
    (:range_gradient, squares_gradient),
    (:gather_gradient, q -> [2q[1] * q[2]^2, 2q[2] * q[1]^2 + 3q[2]^2 * q[3], q[2]^3]),
    (:column_gradient, squares_gradient),
]
@testset "derivatives through a view of a written parent: $runtime" for runtime in (:exceptions, :portable)
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        continue
    end
    # The exception runtime has no gradient entry of its own: Enzyme
    # differentiates the emitted function as its caller would.
    sources = [runtime === :portable ? cpp_source(kernel(name); want = :y, name, runtime, gradient = :q) :
        cpp_source(kernel(name); want = :y, name, runtime) * """
        extern int enzyme_dup, enzyme_const;
        template<class R, class... A> R __enzyme_autodiff(void*, A...);
        extern "C" int $(name)_gradient(const double* q, int64_t n, double* value, double* dq) {
          *value = $name(q, n);
          for (int64_t i = 0; i < n; ++i) dq[i] = 0.0;
          __enzyme_autodiff<void>(reinterpret_cast<void*>($name), enzyme_dup, q, dq, enzyme_const, n);
          return 0;
        }
        """ for (name, _) in GRADIENTS]
    # One unit each: the declarations above may appear once in a unit.
    for ((name, derivative), source) in zip(GRADIENTS, sources)
        mktempdir() do dir
            handle = Libdl.dlopen(cpp_library(source; dir, exceptions = runtime === :exceptions))
            try
                entry = Libdl.dlsym(handle, Symbol(name, :_gradient))
                native = prepare(kernel(name); want = :y)
                for q in INPUTS
                    value, dq = Ref(NaN), fill(NaN, 3)
                    @test ccall(entry, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}), q, 3, value, dq) == 0
                    @test value[] ≈ native(copy(q))
                    @test dq ≈ derivative(q)
                    # The closed form is native Julia's own derivative.
                    h = 1e-6
                    step(i) = [j == i ? h : 0.0 for j in 1:3]
                    @test derivative(q) ≈ [(native(q + step(i)) - native(q - step(i))) / 2h for i in 1:3] rtol = 1e-6
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
