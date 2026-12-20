module CppOrderingTests

using ReactiveKernels, Test, Libdl, Enzyme
import CategoricalArrays as CA

@kernel ordered(x, needle) = begin
    distinct = unique(x)
    sorted = sort(x)
    levels = sort(unique(x))
    data_levels = CA.levels(x)
    position = searchsortedfirst(x, needle)
end

@kernel group_count(x::Vector{Int64}, q::Float64) = value = q * length(CA.levels(x))

# The provider only supplies the method with the requested argument types.
# One body defines both the native reference and the source sent to C++.
const ENCODE = quote
    levels = sort(unique(x))
    codes = zeros(Int64, length(queries))
    for i in eachindex(queries)
        k = searchsortedfirst(levels, queries[i])
        if k <= length(levels) && isequal(levels[k], queries[i])
            codes[i] = k
        end
    end
    codes
end
@eval encode(x::Vector{Int64}, queries::Vector{Int64}) = $ENCODE
register_source_provider!() do f, types
    f === encode && types === Tuple{Vector{Int64},Vector{Int64}} || return nothing
    TraceableSource((:x, :queries), ENCODE, @__MODULE__)
end
@kernel encoded(x::Vector{Int64}, queries::Vector{Int64}) = codes = encode(x, queries)

@traceable function first_positions(keys, queries, missing)
    positions = Dict{eltype(keys),Int}()
    for (j, key) in enumerate(keys)
        get!(positions, key, j)
    end
    result = zeros(Int, length(queries))
    for (i, value) in enumerate(queries)
        result[i] = get(positions, value, missing)
    end
    return result
end
@kernel lookup(keys, queries, missing::Int64) = codes = first_positions(keys, queries, missing)

@kernel snapshot(x::Vector{Int64}, at::Int64) = retained = begin
    keys = copy(x)
    d = Dict{Int,Int}()
    for (i, v) in enumerate(keys)
        get!(d, v, i)
    end
    keys[1] = 0
    at < 0 ? 0 : get(d, x[1], x[at])
end

@kernel shifted(x::Vector{Int64}) = code = begin
    d = Dict{Int,Int}()
    for (i, v) in enumerate(x)
        get!(d, v, i + 1)
    end
    get(d, x[1], 0)
end

# Gather an active parameter once per observation. Duplicate labels must
# contribute to the same entry in the ordinary reverse pass.
@kernel gather_loss(labels::Vector{Int64}, q::Vector{Float64}) = begin
    lp = begin
        codes = first_positions(unique(labels), labels, 0)
        total = 0.0
        for i in eachindex(codes)
            total += q[codes[i]] * i
        end
        total
    end
end

# Ordinary reverse through sorting active values, and through looking up
# constant labels beside an active scalar and vector.
@kernel level_loss(x::Vector{Float64}) = begin
    lp = begin
        levels = sort(unique(x))
        total = 0.0
        for i in eachindex(levels)
            total += i * levels[i]
        end
        total
    end
end

@kernel label_loss(labels, y::Vector{Float64}, q::Float64) = begin
    lp = begin
        levels = sort(unique(labels))
        total = 0.0
        for i in eachindex(labels)
            r = q * searchsortedfirst(levels, labels[i]) - y[i]
            total += r * r
        end
        total
    end
end

struct Span{T}
    data::Ptr{T}
    length::Int64
end
struct TextInputs
    labels::Span{Span{UInt8}}
    y::Span{Float64}
    q::Float64
end
span(x) = Span(pointer(x), length(x))

function vector_result(fn, x::Vector{T}, portable) where T
    out = similar(x)
    if portable
        n = Ref(Int64(-1))
        @test ccall(fn, Cint, (Ptr{T}, Int64, Ptr{T}, Int64, Ref{Int64}),
                    x, length(x), out, length(out), n) == 0
        resize!(out, n[])
    else
        n = ccall(fn, Int64, (Ptr{T}, Int64, Ptr{T}, Int64), x, length(x), out, length(out))
        resize!(out, n)
    end
end

for S in (Int64, UInt64, Float32, Float64, Bool)
    @eval function position(fn, x::Vector{T}, needle::$S, portable) where T
        if portable
            k = Ref(Int64(-1))
            @test ccall(fn, Cint, (Ptr{T}, Int64, $S, Ref{Int64}), x, length(x), needle, k) == 0
            k[]
        else
            ccall(fn, Int64, (Ptr{T}, Int64, $S), x, length(x), needle)
        end
    end
end

function check_codes(fn, x, queries, portable)
    out = similar(queries)
    if portable
        n = Ref(Int64(-1))
        @test ccall(fn, Cint, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                    x, length(x), queries, length(queries), out, length(out), n) == 0
        @test n[] == length(out)
    else
        @test ccall(fn, Int64, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64),
                    x, length(x), queries, length(queries), out, length(out)) == length(out)
    end
    @test out == encode(x, queries)
end

function check_positions(fn, keys::Vector{K}, queries::Vector{Q}, portable) where {K,Q}
    before = copy(keys), copy(queries)
    for missing in (-17, 0, 3)
        out = zeros(Int64, length(queries))
        if portable
            n = Ref(Int64(-1))
            @test ccall(fn, Cint, (Ptr{K}, Int64, Ptr{Q}, Int64, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                        keys, length(keys), queries, length(queries), missing, out, length(out), n) == 0
            @test n[] == length(out)
        else
            @test ccall(fn, Int64, (Ptr{K}, Int64, Ptr{Q}, Int64, Int64, Ptr{Int64}, Int64),
                        keys, length(keys), queries, length(queries), missing, out, length(out)) == length(out)
        end
        @test out == first_positions(before..., missing)
        @test isequal((keys, queries), before)
    end
end

@testset "C++ numerical vector ordering" begin
    nan1, nan2 = reinterpret(Float64, 0x7ff8000000000001), reinterpret(Float64, 0xfff8000000000002)
    vectors = (Int64[9, -4, 9, 2, -4, 100, typemin(Int64), typemax(Int64)],
               UInt64[typemax(UInt64), 0, 7, 7, 1], Int32[-3, 5, -3], UInt32[5, 1, 5],
               Float64[nan1, 0.0, -0.0, nan2, Inf, -Inf, 1.0, -0.0, nan1],
               Float32[NaN, -0.0, 3, 0.0, 3], Bool[true, false, true])
    searches = ((first(vectors), Int64[typemin(Int64), -7, 0, 9, 11, typemax(Int64)]),
                (Int64[2^53 + 1, typemax(Int64)], Float64[2^53, 2.0^63, NaN]),
                (vectors[2], Int64[-1, 0, 7, 8]), (vectors[1], UInt64[0, 1, typemax(UInt64)]),
                (vectors[5], Float64[-Inf, -0.0, 0.0, Inf, nan2]),
                (Float64[-0.0, 0.0, 2^53, 2.0^63], Int64[0, 2^53 + 1, typemax(Int64)]),
                (vectors[6], Float32[-0.0, 0.0, 4, NaN]), (last(vectors), Bool[false, true]))
    compiler = Sys.which("c++")
    lookups = (([3, 1, 3], [3, 1, 3, 7]), (vectors[5], [nan2, -0.0, 0.0, Inf, -Inf, 3.0]),
               (vectors[6], Float32[0, -0.0, NaN]), (last(vectors), Bool[false, true]),
               (vectors[3], Int32[5, 0, -3]), (vectors[4], UInt32[5, 0, 1]),
               searches[2], searches[3], searches[4], searches[6])
    for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        sources = String[]
        for (i, x) in enumerate(vectors), want in (:distinct, :sorted, :levels, :data_levels)
            push!(sources, cpp_source(ordered; have=(:x,), want, types=(; x=typeof(x)),
                                      name=Symbol(want, i), runtime))
            if want === :data_levels
                @test count("rk_cpp::order_indices<", last(sources)) == 1
            end
        end
        for (i, (x, needles)) in enumerate(searches)
            push!(sources, cpp_source(ordered; have=(:x, :needle), want=:position,
                types=(; x=typeof(x), needle=eltype(needles)), name=Symbol(:find, i), runtime))
        end
        push!(sources, cpp_source(encoded; want=:codes, name=:encode, runtime))
        @test occursin("rk_cpp::search_first(", last(sources))
        @test occursin("std::lower_bound", last(sources))
        encode_index = length(sources)
        for (i, (keys, queries)) in enumerate(lookups)
            types = (; keys=typeof(keys), queries=typeof(queries), missing=Int64)
            push!(sources, cpp_source(lookup; want=:codes, types, name=Symbol(:lookup, i), runtime))
            @test count("rk_cpp::order_indices<false>", last(sources)) == 1
            @test count("rk_cpp::first_position(", last(sources)) == 1
        end
        # With libc++'s default comparator std::sort can reference an external
        # __sort, unavailable to the WebAssembly bindings at link time.
        sysroot = get(ENV, "RK_WASI_SYSROOT", "")
        clang = Sys.which("clang++-21")
        ld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
        if portable && !isempty(sysroot) && clang !== nothing && ld !== nothing
            mktempdir() do dir
                src, obj = joinpath(dir, "encode.cpp"), joinpath(dir, "encode.o")
                write(src, sources[encode_index], "\n", sources[encode_index + 1])
                headers = joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1")
                lib = joinpath(sysroot, "lib", "wasm32-wasip1")
                run(`$clang --target=wasm32-wasip1 --sysroot=$sysroot -nostdinc++ -isystem $headers
                     -fno-exceptions -std=c++17 -O2 -c $src -o $obj`)
                run(`$ld --no-entry --export=encode --export=lookup1 -o $(joinpath(dir, "encode.wasm")) $obj
                     $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`)
            end
        end
        push!(sources, cpp_source(snapshot; want=:retained, name=:snapshot, runtime))
        @test !occursin("rk_cpp::dict", last(sources))
        # `get!` of another value than the position is no first-position
        # lookup: from 0.2.96 the general table translates it
        # (`src/cpp_tables.jl`, `test/test_cpp_tables.jl`).
        push!(sources, cpp_source(shifted; want=:code, name=:shifted, runtime))
        @test occursin("rk_cpp::dict_get_set(", last(sources))
        if compiler === nothing
            @test_skip "compiled checks need a C++17 compiler"
            continue
        end
        mktempdir() do dir
            file, library = joinpath(dir, "order.cpp"), joinpath(dir, "order." * Libdl.dlext)
            write(file, join(sources, "\n"))
            flags = portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -fPIC -shared -Wall -Werror $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (i, pattern) in enumerate(vectors)
                    for x in (empty(pattern), pattern[1:1], pattern, repeat(pattern, 100))
                        before = copy(x)
                        for (want, expected) in ((:distinct, unique(x)), (:sorted, sort(x)),
                                                 (:levels, sort(unique(x))), (:data_levels, CA.levels(x)))
                            fn = Libdl.dlsym(handle, Symbol(want, i))
                            # Compare NaN payloads, signed zeros and the order of ties too.
                            @test reinterpret(UInt8, vector_result(fn, x, portable)) == reinterpret(UInt8, expected)
                        end
                        @test reinterpret(UInt8, x) == reinterpret(UInt8, before)
                    end
                end
                for (i, (pattern, needles)) in enumerate(searches)
                    fn = Libdl.dlsym(handle, Symbol(:find, i))
                    for x in (empty(pattern), pattern[1:1], sort(pattern)), needle in needles
                        @test position(fn, x, needle, portable) == searchsortedfirst(x, needle)
                    end
                end
                fn = Libdl.dlsym(handle, :encode)
                for x in (Int64[], [3], [3, 3, 3], [9, 3, 9, -5, 4], collect(20001:-2:1))
                    check_codes(fn, x, Int64[], portable)
                    check_codes(fn, x, [9, -10, 4, 7, -5, 9, 3, 20002], portable)
                end
                for (i, (keys, queries)) in enumerate(lookups)
                    lookup_fn = Libdl.dlsym(handle, Symbol(:lookup, i))
                    check_positions(lookup_fn, keys, queries, portable)
                    check_positions(lookup_fn, empty(keys), queries, portable)
                    check_positions(lookup_fn, keys, empty(queries), portable)
                end
                check_positions(Libdl.dlsym(handle, :lookup1), collect(20001:-1:1), collect(0:20002), portable)
                fn = Libdl.dlsym(handle, :shifted)
                for x in ([9, 3, 9], [4], [5, -1, 5, 7], collect(20001:-2:1))
                    expected = Dict{Int,Int}()
                    foreach(((i, v),) -> get!(expected, v, i + 1), enumerate(x))
                    code = if portable
                        k = Ref(Int64(-1))
                        @test ccall(fn, Cint, (Ptr{Int64}, Int64, Ref{Int64}), x, length(x), k) == 0
                        k[]
                    else
                        ccall(fn, Int64, (Ptr{Int64}, Int64), x, length(x))
                    end
                    @test code == get(expected, x[1], 0) == 2
                end
                fn = Libdl.dlsym(handle, :snapshot)
                x = [9, 3, 9]
                @test position(fn, x, 2, portable) == 1
                @test position(fn, x, -1, portable) == 0
                @test x == [9, 3, 9]
                if portable
                    # The default is evaluated even on a hit.
                    @test ccall(fn, Cint, (Ptr{Int64}, Int64, Int64, Ref{Int64}),
                                x, length(x), 0, Ref(0)) != 0
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Static Enzyme needs libEnzyme 97e92095 or later. Earlier builds segfault in
# the reverse of std::__introsort_loop once the sort recurses, here from 200
# elements (Enzyme snag `differentiate-or-db797494`; backend-only reproducer
# benchmark/repro_cpp_order_reverse.cpp).
@testset "C++ numerical vector ordering: native and static ordinary reverse" begin
    sizes = (0, 1, 7, 17, 200, 1003)
    values = [Float64[((23i) % 1009) % m + 0.5 for i in 0:n-1] for n in sizes for m in (7, 1009)]
    labelled = [(Int64[((37i) % 101) % 13 - 6 for i in 0:n-1], Float64[(i % 17) / 4 - 2 for i in 0:n-1], q)
                for n in sizes for q in (-0.75, 1.25)]
    level, label = prepare(level_loss), prepare(label_loss)
    level_gradients = [only(Enzyme.gradient(Enzyme.Reverse, x -> level(x), x)) for x in values]
    # A first occurrence carries its rank among the sorted distinct values.
    for (x, dx) in zip(values, level_gradients)
        levels = sort(unique(x))
        @test dx == [findfirst(==(v), x) == j ? searchsortedfirst(levels, v) : 0 for (j, v) in pairs(x)]
    end
    counted = prepare(group_count)
    count_gradients = [Enzyme.gradient(Enzyme.Reverse, (g, q) -> counted(g, q), Enzyme.Const(g), q)[2]
                       for (g, _, q) in labelled]
    @test count_gradients == [length(CA.levels(g)) for (g, _, _) in labelled]
    label_gradients = [Enzyme.gradient(Enzyme.Reverse, (l, y, q) -> label(l, y, q), Enzyme.Const(l), y, q)[2:3]
                       for (l, y, q) in labelled]
    spellings = ["z", "a", "", "a\0b", "é", "e\u0301", "α", "😀"]
    text = [([spellings[mod1(v, length(spellings))] for v in l], y, q) for (l, y, q) in labelled]
    text_gradients = [Enzyme.gradient(Enzyme.Reverse, (l, y, q) -> label(l, y, q), Enzyme.Const(l), y, q)[2:3]
                      for (l, y, q) in text]
    for ((l, y, q), (dy, dq)) in zip(text, text_gradients)
        ranks = searchsortedfirst.(Ref(sort(unique(l))), l)
        @test dy == 2 .* (y .- q .* ranks)
        @test dq == -sum(dy .* ranks)
    end
    gathered = prepare(gather_loss)
    groups = [Int64[], [3, 1, 3], [9, 9], collect(1003:-1:1), repeat([3, 5, 5, 8], 251)]
    parameters = [collect(1.0:length(unique(g))) ./ 4 for g in groups]
    gather_gradients = [Enzyme.gradient(Enzyme.Reverse, (g, q) -> gathered(g, q), Enzyme.Const(g), q)[2]
                        for (g, q) in zip(groups, parameters)]
    @test gather_gradients[2] == [4.0, 2.0]
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        source = cpp_source(level_loss; name=:level_ad, runtime=:portable, gradient=:x) * "\n" *
                 cpp_source(group_count; name=:count_ad, runtime=:portable, gradient=:q) * "\n" *
                 cpp_source(label_loss; name=:label_ad, types=(labels=Vector{Int64},),
                            runtime=:portable, gradient=(:y, :q)) * "\n" *
                 cpp_source(label_loss; name=:text_ad, types=(labels=Vector{String},),
                            runtime=:portable, gradient=(:y, :q)) * "\n" *
                 cpp_source(gather_loss; name=:gather_ad, runtime=:portable, gradient=:q)
        mktempdir() do dir
            file, ll, ell, bc, library = (joinpath(dir, "ordering" * ext)
                for ext in (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            run(`$clang -shared -fPIC $bc -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry = Libdl.dlsym(handle, :level_ad_gradient)
                for (x, expected) in zip(values, level_gradients)
                    before, out, dx = copy(x), Ref(NaN), fill(7.0, length(x))
                    @test ccall(entry, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                x, length(x), out, dx) == 0
                    @test isequal(out[], level(x))
                    @test dx == expected
                    @test x == before
                end
                entry = Libdl.dlsym(handle, :count_ad_gradient)
                for ((g, _, q), expected) in zip(labelled, count_gradients)
                    before, out, dq = copy(g), Ref(NaN), Ref(NaN)
                    @test ccall(entry, Cint, (Ptr{Int64}, Int64, Float64, Ref{Float64}, Ref{Float64}),
                                g, length(g), q, out, dq) == 0
                    @test out[] == counted(before, q)
                    @test dq[] == expected
                    @test g == before
                end
                entry = Libdl.dlsym(handle, :label_ad_gradient)
                for ((l, y, q), (dy_expected, dq_expected)) in zip(labelled, label_gradients)
                    out, dy, dq = Ref(NaN), fill(7.0, length(y)), Ref(7.0)
                    @test ccall(entry, Cint, (Ptr{Int64}, Int64, Ptr{Float64}, Int64, Float64,
                                              Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                                l, length(l), y, length(y), q, out, dy, dq) == 0
                    @test isequal(out[], label(l, y, q))
                    @test dy == dy_expected
                    @test dq[] == dq_expected
                end
                entry = Libdl.dlsym(handle, :text_ad_gradient)
                for ((l, y, q), (dy_expected, dq_expected)) in zip(text, text_gradients)
                    bytes = [collect(codeunits(x)) for x in l]
                    rows = span.(bytes)
                    before = copy(y)
                    out, dy, dq = Ref(NaN), fill(7.0, length(y)), Ref(7.0)
                    GC.@preserve bytes rows y begin
                        input = TextInputs(span(rows), span(y), q)
                        @test ccall(entry, Cint, (Ref{TextInputs}, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                                    input, out, dy, dq) == 0
                    end
                    @test out[] == label(l, before, q)
                    @test (dy, dq[]) == (dy_expected, dq_expected)
                    @test y == before && rows == span.(bytes) && bytes == codeunits.(l)
                end
                entry = Libdl.dlsym(handle, :gather_ad_gradient)
                for (g, q, expected) in zip(groups, parameters, gather_gradients)
                    before = copy(g), copy(q)
                    out, dq = Ref(NaN), fill(7.0, length(q))
                    @test ccall(entry, Cint, (Ptr{Int64}, Int64, Ptr{Float64}, Int64,
                                              Ref{Float64}, Ptr{Float64}),
                                g, length(g), q, length(q), out, dq) == 0
                    @test out[] == gathered(before...)
                    @test dq == expected
                    @test (g, q) == before
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
