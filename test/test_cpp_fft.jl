module CppFFTTests

# AbstractFFTs' one-dimensional transforms and complex numbers in emitted C++
# (src/cpp_fft.jl, src/cpp_complex.jl) and in JAX (src/jax_fft.jl). Each
# emitted kernel is compiled in both runtimes and compared with the native
# `prepare` of the same kernel, FFTA computing the transforms. Static Enzyme
# runs when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin of libEnzyme
# `49e1ca7a` or later (with
# clang++-21 and opt-21), a WebAssembly build when `RK_WASI_SYSROOT` names a
# wasi-sysroot and clang-21, clang++-21, wasm-ld and Node are installed, and
# the JAX parity checks when `RK_JAX_PYTHON` names a Python with jax.

using ReactiveKernels, Test, Libdl, FFTA
import AbstractFFTs
using AbstractFFTs: rfft, irfft, brfft, fft, ifft, bfft
include("cpp_test_helpers.jl")

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))
isdefined(@__MODULE__, :EXPORTED_C_SYMBOLS) || include(joinpath(@__DIR__, "exported_c_symbols.jl"))

# EpiNow2's convolution with a symmetric kernel: O(n log n) through the
# frequency domain, against the direct O(n^2) sum.
@kernel fft_convolution(b::Vector{Float64}, k::Vector{Float64}) = begin
    out = begin
        n = length(b)
        N = 4 * n
        ext = zeros(N)
        for i in 1:n
            ext[i] = b[i]
        end
        ker = zeros(N)
        for m in 0:(n - 1)
            ker[m + 1] = k[m + 1]
            if m > 0
                ker[N - m + 1] = k[m + 1]
            end
        end
        full = irfft(rfft(ext) .* rfft(ker), N)
        o = zeros(n)
        for i in 1:n
            o[i] = full[i]
        end
        o
    end
end
@kernel fft_direct(b::Vector{Float64}, k::Vector{Float64}) = begin
    out = begin
        n = length(b)
        o = zeros(n)
        for j in 1:n
            for i in 1:n
                o[j] += b[i] * k[abs(j - i) + 1]
            end
        end
        o
    end
end
@kernel fft_real(x::Vector{Float64}, w::Vector{Float64}) = begin
    X = rfft(x)
    re = real.(X)
    im_part = imag.(X)
    round_trip = irfft(X, length(x))
    unscaled = brfft(X, length(x))
    # `irfft(X, d)` with a `d` of the caller's: a mismatch is the native
    # AssertionError (status 10).
    other = irfft(X, length(w))
    power = sum(abs2.(X))
end
@kernel fft_complex(x::Vector{Float64}, y::Vector{Float64}) = begin
    z = Complex.(x, y)
    Z = fft(z)
    re = real.(Z)
    im_part = imag.(Z)
    back = real.(ifft(Z)) .+ imag.(bfft(Z))
    from_real = imag.(fft(x)) .+ real.(ifft(y)) .+ real.(bfft(x))
end
# One scalar through every transform, for the C++ gradient entry: EpiNow2's
# convolution, then the complex transforms of a vector it computed. The value
# is quadratic in `x`, so a central difference is its derivative up to rounding.
@kernel fft_loss(x::Vector{Float64}, k::Vector{Float64}) = begin
    c = irfft(rfft(x) .* rfft(k), length(x))
    Z = fft(Complex.(x, c))
    loss = sum(c .* k) + sum(abs2.(Z)) + sum(real.(ifft(Z)) .* k) + sum(imag.(bfft(Z)) .* k)
end
# The other transforms, `brfft` and those of a real signal, likewise quadratic.
@kernel fft_loss_real(x::Vector{Float64}, k::Vector{Float64}) = begin
    u = brfft(rfft(x) .* rfft(k), length(x))
    loss = sum(u .* x) + sum(abs2.(fft(x))) + sum(real.(ifft(x)) .* k) + sum(imag.(bfft(x)) .* x)
end
@kernel fft_float32(x::Vector{Float32}) = begin
    X = rfft(x)
    re = real.(X) .+ irfft(X, length(x))[1]
end
# Complex arithmetic with Julia's formulas.
@kernel complex_arithmetic(x::Vector{Float64}, y::Vector{Float64}) = begin
    w = begin
        z = Complex.(x, y)
        u = z .* conj.(z) .+ 2.0 .* z .- z ./ 3.0 .+ 1 .- (-z)
        v = u .* Complex(0.5, -0.25) .+ ComplexF64.(x) .+ complex.(y, x)
        v .+ zero(ComplexF64) .* one(ComplexF64)
    end
    re = real.(w)
    im_part = imag.(w)
    magnitude = abs.(w) .+ abs2.(w)
    total = real(sum(w)) + imag(sum(w))
    same = sum(Float64.(w .== w)) + sum(Float64.(w .!= conj.(w)))
end

# Kernels the emitter refuses: a `dims` argument, a matrix, division by a
# complex number, a complex elementary function, `im`, and an integer complex.
@kernel fft_dims(x::Vector{Float64}) = begin y = real.(fft(x, 1)) end
@kernel fft_matrix(A::Matrix{Float64}) = begin y = real.(vec(rfft(A))) end
@kernel complex_division(x::Vector{Float64}) = begin y = real.(Complex.(x, x) ./ Complex.(x, 1.0)) end
@kernel complex_exp(x::Vector{Float64}) = begin y = real.(exp.(Complex.(x, x))) end
@kernel complex_unit(x::Vector{Float64}) = begin y = real.(x .* im) end
@kernel complex_integer(x::Vector{Float64}) = begin y = real.(Complex.(1, 2) .* x) end
# An entry takes and returns real numbers (docs/src/cpp-fourier.md): a complex
# HAVE or WANT has no C ABI.
@kernel complex_input(z::Vector{ComplexF64}) = begin y = real.(z) end
@kernel complex_output(x::Vector{Float64}) = begin Y = rfft(x) end

# Each compiled entry is one WANT of one kernel: (kernel, WANT, entry name).
const ENTRIES = Tuple{Any,Symbol,Symbol}[]
for (spec, name, wants) in (
        (fft_convolution, :fft_convolution, (:out,)), (fft_direct, :fft_direct, (:out,)),
        (fft_real, :fft_real, (:re, :im_part, :round_trip, :unscaled, :other, :power)),
        (fft_complex, :fft_complex, (:re, :im_part, :back, :from_real)),
        (fft_loss, :fft_loss, (:loss,)),
        (complex_arithmetic, :complex_arithmetic, (:re, :im_part, :magnitude, :total, :same)))
    for want in wants
        push!(ENTRIES, (spec, want, Symbol(name, :_, want)))
    end
end
entry_name(spec, want) = only(e[3] for e in ENTRIES if e[1] === spec && e[2] === want)

const PREPARED = IdDict{Any,Any}()
native(spec, want, args...) = get!(() -> prepare(spec; want), PREPARED, (spec, want))(args...)

# The portable runtime's ABI for vector inputs and one numerical output:
# `(data, length)` per input in HAVE order, then the output (a pointer to the
# scalar, or data, capacity and a pointer to the length); the status returns.
function call(handle, name, scalar::Bool, x, y; capacity = 4096)
    fn = Libdl.dlsym(handle, name)
    if scalar
        out = Ref(NaN)
        status = ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}),
                       x, length(x), y, length(y), out)
        return status, status == 0 ? out[] : nothing
    end
    out, n = fill(-99.0, capacity), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), y, length(y), out, capacity, n)
    return status, status == 0 ? out[1:n[]] : nothing
end
# The default runtime's pointer and length ABI; it throws on failure.
function call_exceptions(handle, name, scalar::Bool, x, y; capacity = 4096)
    fn = Libdl.dlsym(handle, name)
    scalar && return ccall(fn, Float64, (Ptr{Float64}, Int64, Ptr{Float64}, Int64), x, length(x), y, length(y))
    out = fill(-99.0, capacity)
    n = ccall(fn, Int64, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64),
              x, length(x), y, length(y), out, capacity)
    out[1:n]
end

signal(n) = [sin(0.7i) + 0.1i for i in 1:n]
weights(n) = [1 / i for i in 1:n]
# pocketfft and FFTA round differently.
close(a, b) = length(a) == length(b) && isapprox(a, b; rtol = 1e-12, atol = 1e-12 * max(1, length(a)))

const SIZES = (1, 2, 3, 5, 8, 17, 64, 97, 250, 257)

@testset "C++ Fourier transforms and complex numbers" begin
    @testset "emission" begin
        source = cpp_source(fft_convolution; want = :out, runtime = :portable)
        # pocketfft's header and its BSD notice are emitted with a transform only.
        @test occursin("RK_CPP_THIRD_PARTY_NOTICE", source) && occursin("Max-Planck-Society", source)
        @test occursin("POCKETFFT_NO_EXCEPTIONS", source) && occursin("pocketfft_r<T>", source)
        @test !occursin("#include <pocketfft", source)
        # Each transform is a call of its derivative rule's generated functions
        # (the AbstractFFTs extension, src/cpp_rules.jl), registered with
        # static Enzyme: two `rfft` calls and one `irfft`.
        rules = cpp_registered_rules(source)
        @test length(rules) == 2
        # Each activity dispatcher also calls its primal for an inactive input.
        @test sort([count(rule * "(rk_context", source) for rule in rules]) == [2, 3]
        for rule in rules, part in ("", "_emit")
            @test occursin("void* __enzyme_register_gradient_$(rule)$(part)[3]", source)
        end
        default = cpp_source(fft_convolution; want = :out, runtime = :exceptions)
        @test occursin("pocketfft_r<T>", default) && !occursin("#define POCKETFFT_NO_EXCEPTIONS", default)
        # pocketfft's fatal-error handler traps where pocketfft's own prints to
        # stderr and aborts, which R's `checking compiled code` refuses in a
        # package (snag vendored-src-rk-19820afd). Its twiddle angle is divided
        # in double, where pocketfft divides in long double (snag
        # cpp-fft-cbe-long-312f9ae7). The notice names both changes.
        for text in (source, default)
            @test count("__builtin_trap();", text) == 1 && occursin("follows with five changes", text)
            @test !occursin("std::abort", text) && !occursin("stderr, \"pocketfft", text)
            @test count("Thigh ang = Thigh(0.25)*pi/Thigh(n);", text) == 1 && !occursin("0.25L", text)
        end
        for runtime in (:exceptions, :portable)
            direct = cpp_source(fft_direct; want = :out, runtime)
            @test !occursin("pocketfft", direct) && !occursin("<complex>", direct)
            # Complex numbers alone bring `<complex>`, not the transforms.
            complex = cpp_source(complex_arithmetic; want = :re, runtime)
            @test occursin("#include <complex>", complex) && !occursin("pocketfft", complex)
        end
        for (spec, want) in ((fft_dims, :y), (fft_matrix, :y), (complex_division, :y), (complex_exp, :y),
                             (complex_unit, :y), (complex_integer, :y))
            @test_throws CppEmissionError cpp_source(spec; want, runtime = :portable)
        end
        for (spec,want) in ((complex_input,:y),(complex_output,:Y))
            @test_throws CppEmissionError cpp_source(spec; want, runtime=:exceptions)
            header = cpp_header(spec; want, runtime=:portable)
            @test occursin("rk_re",header) && occursin("rk_im",header)
        end
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end
    dir = mktempdir()
    libraries = Dict{Symbol,Any}()
    for runtime in (:portable, :exceptions)
        file = joinpath(dir, "fft_$runtime.cpp")
        library = joinpath(dir, "fft_$runtime." * Libdl.dlext)
        write(file, join((cpp_source(spec; want, name, runtime) for (spec, want, name) in ENTRIES), "\n"))
        flags = runtime === :portable ? ["-fno-exceptions"] : String[]
        run(`$compiler -std=c++17 -O2 -fPIC -shared -Wall $flags $file -o $library`)
        libraries[runtime] = Libdl.dlopen(library)
    end
    portable, default = libraries[:portable], libraries[:exceptions]

    # Neither library refers to a C symbol R's `checking compiled code`
    # flags in a package: pocketfft's own fatal-error handler referred to
    # `stderr`, `fprintf` and `abort` (snag vendored-src-rk-19820afd).
    @testset "symbols R CMD check refuses" begin
        nm = Sys.which("nm")
        if nm === nothing
            @test_skip "nm is needed to list the libraries' undefined symbols"
        else
            flagged = r"^_?(abort|exit|_exit|printf|__printf_chk|fprintf|__fprintf_chk|puts|putchar|sprintf|__sprintf_chk|vprintf|vsprintf|stderr|stdout|__stderrp|__stdoutp|rand|srand)$"
            for runtime in (:portable, :exceptions)
                library = joinpath(dir, "fft_$runtime." * Libdl.dlext)
                names = [first(split(last(split(line)), '@')) for line in readlines(`$nm -u $library`) if !isempty(strip(line))]
                @test !isempty(names) && filter(name -> occursin(flagged, name), names) == String[]
                # Nor does the portable library refer to the C++ runtime, so C
                # exported from it needs only the C library (todo 0aiokqj):
                # pocketfft's plans allocated with `operator new`, kept their
                # factors in a `std::vector` (libstdc++'s
                # `std::__throw_length_error`, which libc++ does not export) and
                # constructed a `std::runtime_error` on every failure path.
                # glibc itself defines `__cxa_finalize`, `__cxa_atexit` and
                # `__cxa_thread_atexit_impl`, which every shared library refers to.
                cxx_runtime(name) = startswith(name, "_Z") || name == "__gxx_personality_v0" ||
                    (startswith(name, "__cxa_") && name ∉ ("__cxa_finalize", "__cxa_atexit", "__cxa_thread_atexit_impl"))
                # The library with exceptions does refer to it, so the check sees it.
                if runtime === :portable
                    @test filter(cxx_runtime, names) == String[]
                else
                    @test any(cxx_runtime, names)
                end
            end
        end
    end
    # No `long double` arithmetic: on x86_64 it is x87's 80-bit format, which
    # C compilers elsewhere read differently and the maintainer C exporter
    # refuses. pocketfft divided its twiddle angle in it, for every transform
    # of either precision (snag cpp-fft-cbe-long-312f9ae7).
    @testset "no long double arithmetic" begin
        clang = Sys.which("clang++")
        if clang === nothing || Sys.ARCH !== :x86_64
            @test_skip "the long double check needs clang++ on x86_64"
        else
            file32 = joinpath(dir, "fft_float32.cpp")
            write(file32, cpp_source(fft_float32; want = :re, name = :fft_float32, runtime = :portable))
            for (file, flags) in ((joinpath(dir, "fft_portable.cpp"), ["-fno-exceptions"]),
                                  (joinpath(dir, "fft_exceptions.cpp"), String[]), (file32, ["-fno-exceptions"])),
                    level in ("-O0", "-O2")
                ir = joinpath(dir, "long_double.ll")
                run(`$clang -std=c++17 $level -S -emit-llvm $flags $file -o $ir`)
                @test !occursin("x86_fp80", read(ir, String))
            end
        end
    end
    scalar(spec, want) = native(spec, want, signal(2), signal(2)) isa Number
    # The portable entry and the default runtime's entry of one WANT agree
    # with the native kernel.
    function agree(spec, want, x, y)
        expected = native(spec, want, x, y)
        s, value = call(portable, entry_name(spec, want), expected isa Number, x, y)
        @test s == 0 && close(value, expected)
        @test close(call_exceptions(default, entry_name(spec, want), expected isa Number, x, y), expected)
    end

    @testset "convolution" begin
        for n in SIZES
            b, k = signal(n), weights(n)
            agree(fft_convolution, :out, b, k)
            # The transform computes the direct sum.
            @test close(native(fft_convolution, :out, b, k), native(fft_direct, :out, b, k))
        end
    end

    @testset "real transforms" begin
        for n in SIZES
            x = signal(n)
            for want in (:re, :im_part, :round_trip, :unscaled, :power)
                agree(fft_real, want, x, x)
            end
            # A length of `d` whose half matches: irfft pads or crops the signal.
            d = iseven(n) ? n + 1 : n - 1
            d >= 1 && agree(fft_real, :other, x, signal(d))
        end
    end

    @testset "complex transforms and arithmetic" begin
        for n in SIZES
            x, y = signal(n), weights(n)
            for want in (:re, :im_part, :back, :from_real)
                agree(fft_complex, want, x, y)
            end
            agree(fft_loss, :loss, x, y)
            for want in (:re, :im_part, :magnitude, :total, :same)
                agree(complex_arithmetic, want, x, y)
            end
        end
        # An empty vector of complex numbers is fine without a transform.
        agree(complex_arithmetic, :re, Float64[], Float64[])
    end

    @testset "failures" begin
        # An empty vector: DimensionMismatch, status 1.
        @test_throws DimensionMismatch native(fft_real, :re, Float64[], Float64[])
        @test first(call(portable, entry_name(fft_real, :re), false, Float64[], Float64[])) == 1
        @test_throws DimensionMismatch native(fft_complex, :re, Float64[], Float64[])
        @test first(call(portable, entry_name(fft_complex, :re), false, Float64[], Float64[])) == 1
        # A length whose half does not match: AssertionError, status 10.
        @test_throws AssertionError native(fft_real, :other, signal(8), signal(7))
        @test first(call(portable, entry_name(fft_real, :other), false, signal(8), signal(7))) == 10
        @test first(call(portable, entry_name(fft_real, :other), false, signal(8), Float64[])) == 10
        # `d == 0` with one frequency passes the assertion; the length is then
        # not positive: DimensionMismatch, status 1.
        @test_throws DimensionMismatch native(fft_real, :other, [2.0], Float64[])
        @test first(call(portable, entry_name(fft_real, :other), false, [2.0], Float64[])) == 1
    end

    @testset "Float32" begin
        for n in (1, 4, 9)
            x = Float32.(signal(n))
            @test native(fft_float32, :re, x) isa Vector{Float32}
        end
        source = cpp_source(fft_float32; want = :re, name = :fft_float32, runtime = :portable)
        @test occursin("rk_cpp::fft_r2c(", source) && occursin("std::complex<float>", source)
        mktempdir() do fdir
            file = joinpath(fdir, "f32.cpp")
            write(file, source)
            run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions $file -o $(joinpath(fdir, "f32." * Libdl.dlext))`)
        end
    end

    @testset "static Enzyme reverse" begin
        plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        if !isfile(plugin) || clang === nothing || opt === nothing
            @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        else
            # Each transform's reverse is its Fourier rule's (the AbstractFFTs
            # extension): static Enzyme calls the registered reverses and
            # differentiates none of pocketfft's own code. Checked with
            # libEnzyme `49e1ca7a` (native dogfood). Its ordinary reverse
            # through pocketfft, before the rules, stopped earlier builds
            # (Enzyme snag static-enzyme-ca-67b0e3a0; benchmark/cpp_fft_enzyme/).
            entries = ((fft_real, :power, :fft_power), (fft_loss, :loss, :fft_loss),
                       (fft_loss_real, :loss, :fft_loss_real))
            mktempdir() do gdir
                unit, primal, reverse_ll, log = (joinpath(gdir, "gradient" * s) for s in (".cpp", ".ll", ".e.ll", ".log"))
                library = joinpath(gdir, "gradient." * Libdl.dlext)
                write(unit, join((cpp_source(spec; want, name, runtime = :portable, gradient = :x)
                                  for (spec, want, name) in entries), "\n"))
                run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $unit -o $primal`)
                # Enzyme prints warnings here (`freeing without malloc`,
                # `Mismatched activity`); the log is shown only on failure.
                built = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse_ll`;
                                         stdout = devnull, stderr = log))
                built || print(read(log, String))
                @test built
                if built
                    ir = read(reverse_ll, String)
                    rules = cpp_registered_rules(read(unit, String))
                    @test !isempty(rules)
                    for rule in rules
                        @test occursin(Regex("call [^\\n]*$(rule)_reverse"), ir)
                    end
                    @test !occursin(r"define [^\n]*@(diffe|augmented|fakeaugmented)[^\n(]*pocketfft", ir)
                    run(`$clang -O2 -fPIC -shared $reverse_ll -o $library`)
                    handle = Libdl.dlopen(library)
                    for (spec, want, name) in entries, n in SIZES
                        x, k = signal(n), weights(n)
                        value, gradient = Ref(NaN), fill(NaN, n)
                        status = ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                                       (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                       x, n, k, n, value, gradient)
                        # Both values are quadratic in `x`: a unit central
                        # difference of the native kernel is exact up to rounding.
                        f = x -> native(spec, want, x, k)
                        difference = [(f(x .+ (1:n .== j)) - f(x .- (1:n .== j))) / 2 for j in 1:n]
                        @test status == 0 && value[] ≈ f(x) && isapprox(gradient, difference; rtol = 1e-9)
                    end
                    Libdl.dlclose(handle)
                end
            end
        end
    end

    # The maintainer C exporter (benchmark/cpp_export/export.py --cbe) lowers
    # a source that transforms, value and gradient entries: before 0.1.622 it
    # refused every one on x86_64 for pocketfft's long double twiddle angle
    # (snag cpp-fft-cbe-long-312f9ae7).
    @testset "maintainer C exporter" begin
        plugin, cbe = get(ENV, "RK_CPP_ENZYME_PLUGIN", ""), get(ENV, "RK_CPP_CBE", "")
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
        python, cc = Sys.which("python3"), Sys.which("cc")
        if !isfile(plugin) || isempty(cbe) || clang === nothing || opt === nothing || python === nothing ||
                cc === nothing
            @test_skip "the exporter check needs RK_CPP_ENZYME_PLUGIN, RK_CPP_CBE, clang++-21, opt-21, python3 and cc"
        else
            mktempdir() do edir
                unit, log, out = joinpath(edir, "unit.cpp"), joinpath(edir, "export.log"), joinpath(edir, "export")
                # Both directions of fftblue must compile without warnings.
                # Its former akf[0]*0 padding read drew -Wmaybe-uninitialized
                # in GCC 15's C build (snag cpp-fft-gcc-unin-cc0be62c).
                write(unit, cpp_source(fft_loss; want = :loss, name = :fft_loss, runtime = :portable, gradient = :x))
                export_py = joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_export", "export.py")
                exported = success(pipeline(`$python $export_py $unit $out --clang $clang --opt $opt --enzyme $plugin --cbe $cbe`;
                                            stdout = log, stderr = log))
                exported || print(read(log, String))
                @test exported && isfile(joinpath(out, "kernel.c"))
                exported && @test !occursin("x86_fp80", read(joinpath(out, "optimized.ll"), String))
                # The C compiles: -O2 makes getelementptrs over vectors of
                # pointers in pocketfft's radix passes, which llvm-cbe writes
                # lane by lane with benchmark/cpp_export/llvm-cbe-vector-gep.patch.
                object = joinpath(edir, "kernel.o")
                compile_log = joinpath(edir, "compile.log")
                compiled = exported && success(pipeline(`$cc -std=c11 -O2 -Wall -pedantic -Werror -fPIC -c $(joinpath(out, "kernel.c")) -o $object`;
                                                        stdout = compile_log, stderr = compile_log))
                exported && !compiled && print(read(compile_log, String))
                exported && @test compiled
                # It links against the C library and libm alone: the source
                # refers to no symbol of the C++ runtime (todo 0aiokqj). gcc
                # computes a twiddle factor's sine and cosine in one `sincos`.
                if compiled
                    undefined = Set(split(read(`nm -u --format=just-symbols $object`, String)))
                    @test setdiff(undefined, EXPORTED_C_SYMBOLS, ("sin", "cos", "sincos")) == Set()
                    library = joinpath(edir, "fft_c." * Libdl.dlext)
                    run(`$cc -shared $object -lm -o $library`)
                    handle = Libdl.dlopen(library)
                    try
                        # 257 selects Bluestein; small lengths retain the
                        # ordinary radix path. Check values and derivatives
                        # after the actual C translation and compilation.
                        for n in (1, 2, 17, 257)
                            x, k = signal(n), weights(n)
                            value, gradient = Ref(NaN), fill(NaN, n)
                            status = ccall(Libdl.dlsym(handle, :fft_loss_gradient), Cint,
                                           (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                           x, n, k, n, value, gradient)
                            f = x -> native(fft_loss, :loss, x, k)
                            difference = [(f(x .+ (1:n .== j)) - f(x .- (1:n .== j))) / 2 for j in 1:n]
                            @test status == 0 && value[] ≈ f(x) && isapprox(gradient, difference; rtol = 1e-9)
                        end
                    finally
                        Libdl.dlclose(handle)
                    end
                end
            end
        end
    end

    @testset "WebAssembly" begin
        sysroot = get(ENV, "RK_WASI_SYSROOT", "")
        node = Sys.which("node")
        wclang, wclangxx = Sys.which("clang-21"), Sys.which("clang++-21")
        wasmld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
        if !isdir(sysroot) || node === nothing || wclang === nothing ||
                wclangxx === nothing || wasmld === nothing
            @test_skip "the WebAssembly build needs RK_WASI_SYSROOT (wasi-sdk), clang-21, clang++-21, wasm-ld and Node"
        else
            mktempdir() do wdir
                entries = [cpp_entry(fft_convolution; want = :out, name = :fft_convolution)]
                target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
                cxx = [target; "-nostdinc++"; "-isystem"; joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1");
                       "-fno-exceptions"; "-std=c++17"; "-O2"; "-msimd128"]
                unit = joinpath(wdir, "unit.cpp")
                write(unit, join(getfield.(entries, :source), "\n"))
                run(`$wclangxx $cxx -c $unit -o $(joinpath(wdir, "kernel.o"))`)
                bindings = cpp_wasm_bindings(entries)
                write(joinpath(wdir, "shim.c"), bindings.c)
                write(joinpath(wdir, "bindings.mjs"), bindings.js)
                run(`$wclang $target -O2 -c $(joinpath(wdir, "shim.c")) -o $(joinpath(wdir, "shim.o"))`)
                lib = joinpath(sysroot, "lib", "wasm32-wasip1")
                module_path = joinpath(wdir, "module.wasm")
                # wasi-libc alone. No libc++ or libc++abi: the emitted pocketfft
                # allocates its plans with malloc, keeps their factors in place
                # and constructs no `std::runtime_error` (todo 0aiokqj). No
                # compiler-rt builtins: pocketfft divided its twiddle angle in
                # `long double`, software floating point on wasm32, which the
                # emitted header does in double (snag cpp-fft-cbe-long-312f9ae7).
                run(`$wasmld --no-entry -o $module_path $(joinpath(wdir, "kernel.o")) $(joinpath(wdir, "shim.o"))
                     $(joinpath(lib, "libc.a"))`)
                b, k = signal(97), weights(97)
                js(x::Vector) = "[" * join(repr.(x), ", ") * "]"
                write(joinpath(wdir, "driver.mjs"), """
                import { readFileSync } from 'node:fs';
                import { bind } from './bindings.mjs';
                const module = await WebAssembly.compile(readFileSync(process.argv[2]));
                const imports = {};
                for (const { module: m, name } of WebAssembly.Module.imports(module)) {
                  imports[m] ??= {};
                  imports[m][name] = () => { throw new Error(`import \${m}.\${name} called`); };
                }
                const rk = bind((await WebAssembly.instantiate(module, imports)).exports);
                const out = rk.fft_convolution({ b: $(js(b)), k: $(js(k)) });
                console.log(Array.from(out, v => v.toPrecision(17)).join(' '));
                """)
                line = only(readlines(`$node $(joinpath(wdir, "driver.mjs")) $module_path`))
                @test close(parse.(Float64, split(line)), native(fft_convolution, :out, b, k))
            end
        end
    end

    @testset "JAX" begin
        source = jax_source(fft_convolution; types = (b = Vector{Float64}, k = Vector{Float64}),
                            functions = (value = :out,))
        @test occursin("jnp.fft.rfft(", string(source)) && occursin("jnp.fft.irfft(", string(source))
        complex = jax_source(fft_complex; types = (x = Vector{Float64}, y = Vector{Float64}),
                             functions = (value = :back,))
        @test occursin("norm=\"forward\"", string(complex))
        if !rk_jax_available()
            @test_skip "the JAX parity checks need RK_JAX_PYTHON"
        else
            for n in (1, 2, 5, 8, 17)
                b, k = signal(n), weights(n)
                @test close(rk_jax_evaluate(source, :value, (b, k)).value, native(fft_convolution, :out, b, k))
                @test close(rk_jax_evaluate(complex, :value, (b, k)).value, native(fft_complex, :back, b, k))
            end
        end
    end
end

end
