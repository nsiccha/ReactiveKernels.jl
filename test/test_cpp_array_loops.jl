module CppArrayLoopTests

# Loops that build or overwrite a whole vector in both C++ runtimes: dotted
# assignment, comprehensions, and slices inside a dotted expression. The
# portable runtime stores a dotted assignment's entries as it computes them and
# reads a slice from its array, where nothing can tell that from Julia's
# copies. Most kernels here are ones where something could: an operand that
# writes the sliced array, or that shares the destination's storage.

using ReactiveKernels, Test
import Enzyme, Libdl
using ReactiveKernels: cpp_source

const V = Vector{Float64}

# Tells every entry and its position apart.
@traceable function weighed(y)
    t = 0.0
    for i in 1:length(y)
        t = 1.5 * t + i * y[i]
    end
    t
end

# --- dotted assignment ---
@traceable function halved(x)
    y = copy(x)
    for k in 1:3
        y .= 0.5 .* y .+ 1.0
    end
    weighed(y)
end
@traceable function from_input(x)
    y = copy(x)
    y .= x .* x .- y
    weighed(y)
end
@traceable function updated(x)
    y = copy(x)
    y .*= y .+ 1.0
    y .-= x
    weighed(y)
end
@traceable function old_entry(x)
    y = copy(x)
    y .= y .+ y[1]
    weighed(y)
end
# Extent 1: Julia reads the old first entry for every entry of the result.
@traceable function old_view(x)
    y = copy(x)
    y .= y .+ view(y, 1:1)
    weighed(y)
end
@traceable function old_named_view(x)
    y = copy(x)
    v = view(y, 1:1)
    y .= y .+ v
    weighed(y)
end
@traceable function old_slice(x)
    y = copy(x)
    y .= y .+ y[1:1]
    weighed(y)
end
@traceable function extent_one(x)
    y = copy(x)
    y .= y .* x[1:1] .+ 1.0
    weighed(y)
end
@traceable function only_extent_one(x)
    y = copy(x)
    z = x[1:1]
    y .= z .+ 1.0
    weighed(y)
end
@traceable function add_to!(a, b)
    a .= a .+ b
    nothing
end
@traceable function added_itself(x)
    y = copy(x)
    add_to!(y, y)
    weighed(y)
end
@traceable function added_view(x)
    y = copy(x)
    add_to!(y, view(y, 1:1))
    weighed(y)
end
@traceable function unequal(x)
    y = copy(x)
    y .= y .+ [1.0, 2.0]
    weighed(y)
end

# The other operand comes to share the destination's storage only after the
# loop's first pass, or holds it as an element of another array.
@traceable function view_from_last_pass(x)
    a = copy(x)
    h = view(x, 1:1)
    for k in 1:2
        a .= a .+ h
        h = view(a, 1:1)
    end
    weighed(a)
end
@traceable function swapped(x)
    a = copy(x)
    b = 2.0 .* x
    v = view(b, 1:1)
    for k in 1:3
        a .= a .+ v
        a, b = b, a
    end
    weighed(a) + 7.0 * weighed(b)
end
@traceable function held_views(x)
    a = copy(x)
    heads = [view(a, 1:1), view(a, 1:1)]
    a .= a .+ heads[1]
    weighed(a)
end
@traceable function listed_views(x)
    a = copy(x)
    heads = [view(a, i:i) for i in 1:1]
    a .= a .+ heads[1]
    weighed(a)
end
@traceable function second_name(x)
    a = copy(x)
    b = a
    a .= a .+ view(b, 1:1)
    weighed(a)
end
# The value of a dotted assignment is the array it wrote.
@traceable function value_of_store(x)
    a = copy(x)
    h = 1.0 .* x
    for k in 1:2
        b = (a .= a .+ view(h, 1:1))
        h = b
    end
    weighed(a)
end
# Nothing else can hold `a` here, whatever the loop does after the store.
@traceable function read_between(x)
    a = copy(x)
    t = 0.0
    for k in 1:3
        a .= a .* 0.5 .+ sum(a)
        t += a[length(a)] + sum(a)
    end
    t + weighed(a)
end
# A new array in each pass, given to another name after the store.
@traceable function new_each_pass(x)
    last = copy(x)
    for k in 1:3
        a = 2.0 .* last
        a .= a .+ 1.0
        last = a
    end
    weighed(last)
end

# --- scan steps whose shared work runs ahead of the loop ---
@kernel k_scan_shared(x::V) = begin
    w = 2.0 .* x .+ 1.0
    ys = scan(x, Ref(w); init = 0.0) do c, item, w
        a = 2.0 .* w
        b = cumsum(a)
        next = c + item * a[end] + b[end]
        (next, next)
    end
    r = weighed(ys)
end
@kernel k_scan_dotted(x::V) = begin
    w = 2.0 .* x .+ 1.0
    ys = scan(x, Ref(w); init = 0.0) do c, item, w
        a = 2.0 .* w
        b = a .- maximum(a)
        next = c + item * a[1] + b[1]
        (next, next)
    end
    r = weighed(ys)
end
# A step that writes an array of an earlier statement needs a new one each time,
# as this loop makes it. A graph's statements are meant to be pure, and the native
# kernel makes the array once for all steps, so the loop is what this compares with.
function scan_buffer(x)
    w, c, ys = 2.0 .* x .+ 1.0, 0.0, V()
    for item in x
        buf = copy(w)
        buf[1] += item
        c += sum(buf)
        push!(ys, c)
    end
    weighed(ys)
end
@kernel k_scan_buffer(x::V) = begin
    w = 2.0 .* x .+ 1.0
    ys = scan(x, Ref(w); init = 0.0) do c, item, w
        buf = copy(w)
        s = begin
            buf[1] += item
            sum(buf)
        end
        next = c + s
        (next, next)
    end
    r = weighed(ys)
end

# A step that writes into its carry writes into the array the last step returned.
function scan_carry(x)
    w, ys = 2.0 .* x .+ 1.0, V()
    c = copy(w)
    for item in x
        c .+= item
        push!(ys, sum(c))
        c = 2.0 .* w
    end
    weighed(ys)
end
@kernel k_scan_carry(x::V) = begin
    w = 2.0 .* x .+ 1.0
    ys = scan(x, Ref(w); init = copy(w)) do c, item, w
        s = begin
            c .+= item
            sum(c)
        end
        (2.0 .* w, s)
    end
    r = weighed(ys)
end

# --- sums ---
@traceable of_a_range(x) = Float64(sum(1:length(x)))
@traceable of_few(x) = sum([1.0e308, -1.0e308, 0.0, 0.0, 1.0e308, -1.0e308, 0.0, 0.0]) + sum(x)

# --- comprehensions ---
@traceable by_position(x) = weighed([2.0 * x[i] + 1.0 for i in 1:length(x)])
@traceable by_difference(x) = weighed([x[i] - x[i-1] for i in 2:length(x)])
@traceable by_entry(x) = weighed([v * v for v in x])
@traceable of_integers(x) = weighed([i * i for i in 3:length(x)])
@traceable past_the_end(x) = weighed([x[i+1] for i in 1:length(x)])

# --- slices inside a dotted expression ---
@traceable differences(x) = weighed(x[2:end] .- x[1:end-1])
@traceable squares(x) = weighed(x[2:end] .^ 2 .+ 1.0)
@traceable first_four(x) = weighed(2.0 .* x[1:4])
@traceable function of_a_local(x)
    y = copy(x)
    z = 2.0 .* y[2:end]
    y .= 0.0
    weighed(z) + weighed(y)
end
@traceable function over_itself(x)
    y = copy(x)
    y = 2.0 .* y[1:end] .+ y
    y = y[2:end] .+ 1.0
    weighed(y)
end
# The second operand writes the array that the first one sliced.
@traceable function overwrite!(y)
    y[1] = 100.0
    1.0
end
@traceable function sliced_then_written(x)
    y = copy(x)
    z = y[1:end] .+ overwrite!(y)
    weighed(z) + weighed(y)
end
@traceable function kept_slice(x)
    y = copy(x)
    s = y[1:end]
    overwrite!(y)
    weighed(s .+ 1.0)
end

const BODIES = (halved, from_input, updated, old_entry, old_view, old_named_view, old_slice, extent_one,
                only_extent_one, added_itself, added_view, unequal, view_from_last_pass, swapped, held_views,
                listed_views, second_name, value_of_store, read_between, new_each_pass, of_a_range, of_few, by_position, by_difference,
                by_entry, of_integers, past_the_end, differences, squares, first_four, of_a_local, over_itself,
                sliced_then_written, kept_slice)
@kernel k_halved(x::V) = begin r = halved(x) end
@kernel k_from_input(x::V) = begin r = from_input(x) end
@kernel k_updated(x::V) = begin r = updated(x) end
@kernel k_old_entry(x::V) = begin r = old_entry(x) end
@kernel k_old_view(x::V) = begin r = old_view(x) end
@kernel k_old_named_view(x::V) = begin r = old_named_view(x) end
@kernel k_old_slice(x::V) = begin r = old_slice(x) end
@kernel k_extent_one(x::V) = begin r = extent_one(x) end
@kernel k_only_extent_one(x::V) = begin r = only_extent_one(x) end
@kernel k_added_itself(x::V) = begin r = added_itself(x) end
@kernel k_added_view(x::V) = begin r = added_view(x) end
@kernel k_unequal(x::V) = begin r = unequal(x) end
@kernel k_view_from_last_pass(x::V) = begin r = view_from_last_pass(x) end
@kernel k_swapped(x::V) = begin r = swapped(x) end
@kernel k_held_views(x::V) = begin r = held_views(x) end
@kernel k_listed_views(x::V) = begin r = listed_views(x) end
@kernel k_second_name(x::V) = begin r = second_name(x) end
@kernel k_value_of_store(x::V) = begin r = value_of_store(x) end
@kernel k_read_between(x::V) = begin r = read_between(x) end
@kernel k_new_each_pass(x::V) = begin r = new_each_pass(x) end
@kernel k_of_a_range(x::V) = begin r = of_a_range(x) end
@kernel k_of_few(x::V) = begin r = of_few(x) end
@kernel k_by_position(x::V) = begin r = by_position(x) end
@kernel k_by_difference(x::V) = begin r = by_difference(x) end
@kernel k_by_entry(x::V) = begin r = by_entry(x) end
@kernel k_of_integers(x::V) = begin r = of_integers(x) end
@kernel k_past_the_end(x::V) = begin r = past_the_end(x) end
@kernel k_differences(x::V) = begin r = differences(x) end
@kernel k_squares(x::V) = begin r = squares(x) end
@kernel k_first_four(x::V) = begin r = first_four(x) end
@kernel k_of_a_local(x::V) = begin r = of_a_local(x) end
@kernel k_over_itself(x::V) = begin r = over_itself(x) end
@kernel k_sliced_then_written(x::V) = begin r = sliced_then_written(x) end
@kernel k_kept_slice(x::V) = begin r = kept_slice(x) end
const KERNELS = merge(NamedTuple(Symbol(:k_, nameof(f)) => getglobal(@__MODULE__, Symbol(:k_, nameof(f))) for f in BODIES),
                      (; k_scan_shared, k_scan_dotted, k_scan_buffer, k_scan_carry))
# The default runtime has no second name for an array, no array of arrays and no
# array as a scan's carry.
const PORTABLE_ONLY = (:k_swapped, :k_held_views, :k_listed_views, :k_second_name, :k_value_of_store, :k_new_each_pass,
                       :k_scan_carry)
kernels(runtime) = runtime === :portable ? KERNELS : Base.structdiff(KERNELS, NamedTuple{PORTABLE_ONLY})
const INPUTS = (V(), [3.0], [1.0, -2.0], [0.5, 2.0, -1.0, 4.0, 0.25])

# One program for all of `kernels`; `args` choose the kernel and the input.
function program(sources, names, runtime)
    io = IOBuffer()
    foreach(source -> println(io, source), sources)
    println(io, "#include <cstdio>\n#include <cstdlib>\nint main(int, char** args) {\n  const int kernel = std::atoi(args[1]), input = std::atoi(args[2]);")
    for (j, x) in enumerate(INPUTS)
        println(io, "  static const double x$j[] = {", join(isempty(x) ? [0.0] : x, ", "), "};")
    end
    for (i, name) in enumerate(names), (j, x) in enumerate(INPUTS)
        println(io, "  if (kernel == $i && input == $j)", runtime === :portable ?
            "  { double r = -99; if ($name(x$j, $(length(x)), &r)) return 1; std::printf(\"%a\\n\", r); }" :
            "  try { std::printf(\"%a\\n\", double($name(x$j, $(length(x))))); } catch (...) { return 1; }")
    end
    println(io, "}")
    String(take!(io))
end
function sanitizers(dir)
    flags = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
    file, probe = joinpath(dir, "probe.cpp"), joinpath(dir, "probe")
    write(file, "int main() { return 0; }\n")
    ok = success(pipeline(`$(Sys.which("c++")) $flags $file -o $probe`; stderr = devnull)) &&
        success(pipeline(`$probe`; stderr = devnull))
    ok ? flags : String[]
end
# What native Julia gives, or `nothing` where it throws.
native(k, x) = try k === k_scan_buffer ? scan_buffer(x) : k === k_scan_carry ? scan_carry(x) : prepare(k; want = :r)(x) catch; nothing end

@testset "C++ loops over whole vectors" begin
    # The sources Julia runs, on literal values.
    @test halved([2.0]) == 2.0 && old_view([1.0, 2.0]) == 9.0 && sliced_then_written([1.0]) == 102.0
    sources = Dict(runtime => [cpp_source(k; want = :r, name, runtime) for (name, k) in pairs(kernels(runtime))]
                   for runtime in (:exceptions, :portable))
    for name in PORTABLE_ONLY
        @test_throws ReactiveKernels.CppEmissionError cpp_source(KERNELS[name]; want = :r, name, runtime = :exceptions)
    end
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for the compiled checks"
    else
        mktempdir() do dir
            flags = sanitizers(dir)
            @testset "$runtime" for runtime in (:exceptions, :portable)
                file, binary = joinpath(dir, "$runtime.cpp"), joinpath(dir, "$runtime")
                write(file, program(sources[runtime], keys(kernels(runtime)), runtime))
                run(`$(Sys.which("c++")) -std=c++17 -O1 $flags $file -o $binary`)
                @testset "$name" for (i, (name, k)) in enumerate(pairs(kernels(runtime)))
                    for (j, x) in enumerate(INPUTS)
                        out, expected = IOBuffer(), native(k, x)
                        ran = success(pipeline(addenv(`$binary $i $j`, "ASAN_OPTIONS" => "detect_leaks=0"); stdout = out))
                        @test ran == (expected !== nothing)
                        ran && @test parse(Float64, String(take!(out))) === expected
                    end
                end
            end
        end
    end
    # Which of them store in place and read slices in place.
    source(name) = sources[:portable][findfirst(==(name), collect(keys(KERNELS)))]
    fresh(name) = occursin("rk_broadcast_values", source(name))
    copied(name) = occursin("rk_slice_position", source(name))
    @test !any(fresh, (:k_halved, :k_from_input, :k_updated, :k_old_entry, :k_only_extent_one, :k_read_between,
                       :k_new_each_pass))
    @test all(fresh, (:k_old_view, :k_old_named_view, :k_old_slice, :k_view_from_last_pass, :k_swapped, :k_held_views,
                      :k_listed_views, :k_second_name, :k_value_of_store))
    @test !any(copied, (:k_differences, :k_squares, :k_first_four, :k_of_a_local))
    @test all(copied, (:k_sliced_then_written, :k_kept_slice))
end

# Ordinary reverse through a repeated store, a slice read in place and a
# comprehension, each nonlinear so that the reverse needs the old entries.
@traceable function curved(x)
    y = copy(x)
    for k in 1:3
        y .= sin.(y) .+ x .* y
    end
    weighed(y)
end
@traceable sloped(x) = weighed((x[2:end] .- x[1:end-1]) .* x[2:end])
@traceable listed(x) = weighed([x[i] * x[i] * x[1] for i in 1:length(x)])
@kernel k_curved(x::V) = begin r = curved(x) end
@kernel k_sloped(x::V) = begin r = sloped(x) end
@kernel k_listed(x::V) = begin r = listed(x) end

@testset "Reverse through loops over whole vectors" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        @testset "$name" for (name, k) in pairs((; k_curved, k_sloped, k_listed))
            f, x = prepare(k; want = :r), [0.5, 0.3, -0.2, 1.1, 0.7]
            expected = only(Enzyme.gradient(Enzyme.Reverse, f, x))
            mktempdir() do dir
                file, ll, ell, bc, library = (joinpath(dir, "g" * ext)
                    for ext in (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
                write(file, cpp_source(k; want = :r, name, runtime = :portable, gradient = :x))
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
                run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
                run(`$opt -passes=default\<O2\> $ell -o $bc`)
                run(`$clang -shared -fPIC $bc -o $library`)
                handle = Libdl.dlopen(library)
                try
                    value, dx = Ref(-99.0), fill(-99.0, length(x))
                    @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                                (Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}), x, length(x), value, dx) == 0
                    @test value[] ≈ f(x)
                    @test dx ≈ expected
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
