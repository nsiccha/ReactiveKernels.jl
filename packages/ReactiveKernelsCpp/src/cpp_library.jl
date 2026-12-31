# From the C++ text of `cpp_source` to a shared library: the one place that
# knows the compiler calls, with Enzyme's pass for a source that differentiates.

"""
    cpp_library_tools() -> (; clang, opt, plugin)

The programs [`cpp_library`](@ref) builds with, `nothing` for one this host does
not have:

- `clang`: `ENV["RK_CPP_ENZYME_CLANG"]`, else `clang++-21`;
- `opt`: `ENV["RK_CPP_ENZYME_OPT"]`, else `opt-21`;
- `plugin`: Enzyme's LLVM plugin, the file `ENV["RK_CPP_ENZYME_PLUGIN"]` names. It
  must be built for the LLVM of `clang` and `opt`. A name without a file is an
  `ArgumentError`.

A gradient needs all three, so a test that builds one skips on
`any(isnothing, cpp_library_tools())`.
"""
cpp_library_tools

function Emission.emission(::CppTarget, ::typeof(cpp_library_tools))
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    isempty(plugin) || isfile(plugin) ||
        throw(ArgumentError("RK_CPP_ENZYME_PLUGIN names no file: $plugin"))
    (; clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")),
       opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21")),
       plugin = isempty(plugin) ? nothing : plugin)
end

"""
    cpp_library(source; gradient, exceptions = false, flags = String[], enzyme_flags = String[],
                link_flags = String[], dir = mktempdir(), name = "kernel", tools = cpp_library_tools())

Compile the C++ text `source`, one or several [`cpp_source`](@ref) results joined
together with any C++ of your own, into a shared library, and return its path.
`Libdl.dlopen` loads it.

- `gradient`: whether to run Enzyme's pass. By default, whether `source` calls
  `__enzyme_autodiff`, as a source with `gradient = ...` does.
- `exceptions`: whether the C++ may throw. Set it for `runtime = :exceptions`.
- `flags` go to the compiler, for example `["-isystem", eigen_include]` or a
  command such as `` `-O1 -g` ``.
  `enzyme_flags` go to the run of Enzyme's pass, `link_flags` to the last call,
  for example `["-lblas"]`. On Windows, clang for the MSVC target exports only the
  functions it is told to: `["-Wl,/EXPORT:energy"]` for an entry named `energy`.
- `dir` keeps every file of the build: `name.cpp`, `name.log`, and for a gradient
  the LLVM IR before (`name.ll`) and after (`name.enzyme.ll`) Enzyme's pass. The
  default is a temporary directory that Julia removes when it exits. Two libraries
  in one directory need different names: `dlopen` returns the one already open
  under a path.
- `tools`: the programs to use, see [`cpp_library_tools`](@ref).

A source without a gradient needs only a C++17 compiler: `tools.clang`, else `c++`.
A program that fails, or is missing, is a [`CppBuildError`](@ref) with its output.
"""
cpp_library

# All Windows code is position-independent, and clang refuses the option for the
# MSVC target.
const _CPP_PIC = Sys.iswindows() ? () : ("-fPIC",)

# One string would be taken apart into its characters. A `Cmd` is a list of words.
const _CppFlags = Union{AbstractVector,Tuple,Cmd}

function Emission.emission(::CppTarget, ::typeof(cpp_library), source::AbstractString; name::AbstractString = "kernel",
                           dir::AbstractString = mktempdir(), link_flags::_CppFlags = String[], options...)
    _cpp_build(source, name * "." * Base.Libc.Libdl.dlext; name, dir, link_flags = ["-shared", _CPP_PIC..., link_flags...],
               options...)
end

# `source` compiled and linked into the file `output` of `dir`: a library, or a
# program when `source` has a `main`.
function _cpp_build(source::AbstractString, output::AbstractString; name::AbstractString = "kernel",
                    dir::AbstractString = mktempdir(), gradient::Bool = occursin("__enzyme_autodiff", source),
                    exceptions::Bool = false, flags::_CppFlags = String[], enzyme_flags::_CppFlags = String[],
                    link_flags::_CppFlags = String[],
                    tools = cpp_library_tools())
    file, primal, reverse, optimized, log, result =
        joinpath.(dir, (name * ".cpp", name * ".ll", name * ".enzyme.ll", name * ".bc", name * ".log", output))
    mkpath(dir)
    write(file, source)
    rm(log; force = true)
    compile = ["-std=c++17", "-O2", _CPP_PIC..., (exceptions ? () : ("-fno-exceptions",))..., flags...]
    if !gradient
        compiler = something(tools.clang, Sys.which("c++"), Some(nothing))
        compiler === nothing && throw(CppBuildError("no C++ compiler",
            "Put `clang++-21` or `c++` on the PATH, or set ENV[\"RK_CPP_ENZYME_CLANG\"]."))
        _cpp_build_step("the C++ compiler failed", `$compiler $compile $file $link_flags -o $result`, log)
        return result
    end
    missing_tools = [String(tool) for tool in (:clang, :opt, :plugin) if getproperty(tools, tool) === nothing]
    isempty(missing_tools) || throw(CppBuildError("no " * join(missing_tools, " and no "),
        "A gradient needs clang++ and opt of one LLVM version and Enzyme's plugin for it: see `cpp_library_tools`."))
    (; clang, opt, plugin) = tools
    _cpp_build_step("the C++ compiler failed", `$clang $compile -S -emit-llvm $file -o $primal`, log)
    # `preserve-nvvm` makes the registered functions external while Enzyme reads
    # them, `preserve-nvvm-end` internal again, so that two libraries can be linked.
    _cpp_build_step("Enzyme's pass failed", `$opt -load-pass-plugin=$plugin $enzyme_flags
        -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $primal -o $reverse`, log)
    _cpp_build_step("the optimizer failed", `$opt -passes=default\<O2\> $reverse -o $optimized`, log)
    # Without -O2 clang writes unoptimized machine code for optimized bitcode.
    _cpp_build_step("the C++ compiler failed", `$clang -O2 $optimized $link_flags -o $result`, log)
    result
end

function _cpp_build_step(failure, command, log)
    ok = open(log; append = true) do io
        println(io, command)
        flush(io)
        try
            success(pipeline(command; stdout = io, stderr = io))
        catch e
            e isa Base.IOError || rethrow()     # no such program
            println(io, e.msg)
            false
        end
    end
    ok || throw(CppBuildError(failure, read(log, String)))
    nothing
end
