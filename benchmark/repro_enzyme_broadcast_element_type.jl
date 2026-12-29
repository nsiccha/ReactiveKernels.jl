# Only Enzyme is required. Run each direction in a fresh process:
#   julia --check-bounds=yes --project=ENV repro_enzyme_broadcast_element_type.jl forward
#   julia --check-bounds=yes --project=ENV repro_enzyme_broadcast_element_type.jl reverse
#
# The slot can hold two array types. Here a Float64 result cannot reuse
# its Float32 array. Check the original and shadow storage independently
# of the scalar value and slope, which can both be right after a bad write.
using Enzyme

const Slot = Ref{Union{Vector{Float32},Vector{Float64}}}
@inline function fill_or_make(slot, bc)
    a = slot[]
    ready = Base.Broadcast.instantiate(bc)
    if axes(a) == axes(ready) && eltype(a) === Base.Broadcast.combine_eltypes(ready.f, ready.args)
        for i in eachindex(a)
            a[i] = ready[i]
        end
        return a
    end
    return Base.@noinline Base.Broadcast.materialize(bc)
end
scaled(b, r, slot) = sum(fill_or_make(slot, Base.broadcasted(*, b[1], r)))

function check(mode)
    mode in ("forward", "reverse") || error("pass forward or reverse")
    b = [1.5, 2.0, -1.0]
    r = [1.0 + 2.0^(-26), 0.0, -1.0]
    reference = (3 * 2.0^(-27), 2.0^(-26))
    marks = fill(-98765.25f0, 131)
    marks[65:67] .= 0
    a, d = copy(marks), copy(marks)
    GC.@preserve a d begin
        # Both owners have 64 spare entries on each side of the three
        # visible entries. Keep the two owners alive throughout the call.
        original = unsafe_wrap(Vector{Float32}, pointer(a, 65), 3)
        delta = unsafe_wrap(Vector{Float32}, pointer(d, 65), 3)
        slot, shadow = Slot(original), Slot(delta)
        @assert scaled(b, r, slot) == first(reference)
        @assert a == d == marks
        if mode == "forward"
            slope, value = autodiff(ForwardWithPrimal, Const(scaled),
                Duplicated(b, [1.0, 0.0, 0.0]), Const(r), Duplicated(slot, shadow))
        else
            db = zero(b)
            _, value = autodiff(ReverseWithPrimal, Const(scaled), Active,
                Duplicated(b, db), Const(r), Duplicated(slot, shadow))
            slope = db[1]
        end
        println(mode, " value and slope ", (value, slope), " expected ", reference)
        for (name, data) in (("original", a), ("shadow", d))
            changed = [i - 64 for i in eachindex(data) if !isequal(data[i], marks[i])]
            println(name, " changed positions ", changed, " (array positions 1 to 3)")
        end
        flush(stdout)
        @assert slot[] === original && shadow[] === delta
        @assert a == d == marks
        @assert (value, slope) == reference
    end
end

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " at ", pkgdir(Enzyme))
if isdefined(Enzyme, :dogfood_libenzyme)
    @show Enzyme.dogfood_libenzyme()
else
    @show Enzyme.Compiler.Enzyme_jll.libEnzyme_path
end
check(only(ARGS))
