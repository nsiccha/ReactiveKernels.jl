module CppOrderingTests

using ReactiveKernels, Test, Libdl

@kernel ordered(x, needle) = begin
    distinct = unique(x)
    sorted = sort(x)
    levels = sort(unique(x))
    position = searchsortedfirst(x, needle)
end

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
    for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        sources = String[]
        for (i, x) in enumerate(vectors), want in (:distinct, :sorted, :levels)
            push!(sources, cpp_source(ordered; have=(:x,), want, types=(; x=typeof(x)),
                                      name=Symbol(want, i), runtime))
        end
        for (i, (x, needles)) in enumerate(searches)
            push!(sources, cpp_source(ordered; have=(:x, :needle), want=:position,
                types=(; x=typeof(x), needle=eltype(needles)), name=Symbol(:find, i), runtime))
        end
        push!(sources, cpp_source(encoded; want=:codes, name=:encode, runtime))
        @test occursin("rk_cpp::search_first(", last(sources))
        @test occursin("std::lower_bound", last(sources))
        # With libc++'s default comparator std::sort can reference an external
        # __sort, unavailable to the WebAssembly bindings at link time.
        sysroot = get(ENV, "RK_WASI_SYSROOT", "")
        clang = Sys.which("clang++-21")
        ld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
        if portable && !isempty(sysroot) && clang !== nothing && ld !== nothing
            mktempdir() do dir
                src, obj = joinpath(dir, "encode.cpp"), joinpath(dir, "encode.o")
                write(src, last(sources))
                headers = joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1")
                lib = joinpath(sysroot, "lib", "wasm32-wasip1")
                run(`$clang --target=wasm32-wasip1 --sysroot=$sysroot -nostdinc++ -isystem $headers
                     -fno-exceptions -std=c++17 -O2 -c $src -o $obj`)
                run(`$ld --no-entry --export=encode -o $(joinpath(dir, "encode.wasm")) $obj
                     $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`)
            end
        end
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
                                                 (:levels, sort(unique(x))))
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
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
