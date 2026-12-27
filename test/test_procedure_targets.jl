module ProcedureTargetTests

# A small complement to procedure_table.txt. Run the same inputs on every
# target, including WebAssembly and KernelAbstractions on a CPU. Only an
# emission or transform refusal is a table entry. Build and run errors fail.
# RK_JAX_PYTHON enables JAX. C++ needs cpp_library_tools(). WebAssembly
# also needs RK_WASI_SYSROOT, wasm-ld and Node. Without a runtime, check
# emission and every refusal, and report the execution as skipped.
using ReactiveKernels, ReactiveKernelsCpp
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using DifferentiationInterface: AutoEnzyme
import KernelAbstractions, Enzyme
using Test

include("procedure_cases.jl")
include("procedure_cpp_program.jl")
include("cpp_test_helpers.jl")
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@kernel energy(x::Float64) = begin
    value = x * x / 4
end
const slope = ad_value_and_gradient_kernel(energy, AutoEnzyme(); active = :x, want = :value)
@kernel descend(x::Float64) = begin
    value, gradient = slope(x)
    next = x - gradient
end
@kernel scale(x::Float64, factor::Float64) = begin
    next = factor * x
end

# The derivative and the bound factor halve the input. One item takes no
# steps. Keeping the old x too makes a wrong loop count visible in both outputs.
function halving(step)
    p = Procedure(:halving; inputs = [:x => Float64, :n => Int], outputs = (:x, :old),
        body = [Assign(:old, :x), Repeat(:n, [Assign(:old, :x), Call(:x, step, :x)])])
    inputs = [(4.0, 0), (-6.0, 1), (3.0, 3)]
    expected = [interpret(p, a...) for a in inputs]
    @test expected == [(x = x / 2^n, old = x / 2^max(0, n - 1)) for (x, n) in inputs]
    Derived(p, inputs, expected)
end

function examples()
    derivative = halving(KernelCallee(descend; want = :next))
    bound = halving(KernelCallee(scale; bound = (; factor = 0.5)))
    # Use the same entry lists, and the same reference for each entry of
    # a cut method, as the larger table.
    add = External(:add; inputs = (Float64, Float64), outputs = (Float64,))
    p = Procedure(:increase; inputs = [:x => Float64, :delta => Float64, :n => Int], outputs = :x,
        body = [Repeat(:n, [Call(:x, add, (:x, :delta))])])
    inputs = [(2.0, 0.5, 0), (-1.0, 0.25, 3)]
    open = Derived(p, inputs, [interpret(p, a...; externals = CASE_FUNCTIONS) for a in inputs])
    transform(name, d) = only(first(transformed(Val(name), d)))
    cut = transform(:cut, open)
    batch = transform(:batched, derivative)
    reused = transform(:in_place, batch)
    @test isempty(slice_copies(reused.procedure))
    @test any(step -> step isa Copy, reused.procedure.body)
    ["gradient in loop" => derivative, "bound data" => bound,
        "batch" => batch, "batch, in place" => reused,
        "cut" => cut, "cut, batch" => transform(:batched, cut)], p
end

# Capture only the refusals that an emitter or transform documents.
function attempt(f)
    try
        f()
    catch e
        e isa Union{ProcedureError,JAXEmissionError,CppEmissionError} || rethrow()
        e
    end
end

@noinline bytes(f::F, args::T) where {F,T} = @allocated f(args...)
function native(d)
    f = prepare(KernelSpec(d.procedure))
    single = prepare_nonallocating(d.procedure)
    for (a, expected) in zip(d.arguments, d.expected)
        kept = deepcopy(a)
        @test same_results(f(a...), expected)
        @test same_results(single(a...), expected)
        bytes(single, a)
        @test bytes(single, a) == 0
        @test isequal(a, kept)
    end
end

function device(d)
    p, n = d.procedure, length(d.arguments)
    storage = mergewith(max, (Dict{Type,Int}(storage_needed(p, a...)) for a in d.arguments)...)
    method = prepare_device(p, n; storage)
    stack(lists) = map(stacked_items, Tuple(zip(lists...)))
    inputs = stack(d.arguments)
    expected = stack(results_of.(d.expected))
    outputs = map(similar, expected)
    status = fill(-1, n)
    launch!(KernelAbstractions.CPU(), method, status, outputs, inputs)
    @test all(iszero, status)
    @test outputs == expected
    @test isequal(inputs, stack(d.arguments))
end

# One Python process. The method of a batch can return the error itself.
function jax_runs(dir, cases)
    script = IOBuffer()
    println(script, """
import jax, numpy as np
from jax.experimental import checkify

def check(f, args, expected):
    err, got = f(*args)
    err.throw()
    values = got if isinstance(got, tuple) else (got,)
    assert len(values) == len(expected)
    for x, y in zip(values, expected):
        np.testing.assert_array_equal(x, y, strict=True)
""")
    for (k, source, d) in cases
        write(joinpath(dir, "method$k.py"), source)
        checked = first(first(only(source.functions).outputs)) == "error" ? "method" : "checkify.checkify(method)"
        fixed = :items in d.procedure.inputs ? "(0,)" : "()"
        println(script, "from method$k import example as method\nf = jax.jit($checked, static_argnums=$fixed)")
        for (a, expected) in zip(d.arguments, d.expected)
            println(script, "check(f, ", _rk_py_input(a), ", ", _rk_py_input(results_of(expected)), ")")
        end
    end
    path = joinpath(dir, "check.py")
    write(path, take!(script))
    run(addenv(`$RK_JAX_PYTHON $path`, "JAX_PLATFORMS" => "cpu"))
end

# Run the portable C++ client under Node's WASI implementation. The same
# source and Enzyme pass serve both builds.
function wasm_command(source, dir, sysroot, node, ld, tools)
    lib = joinpath(sysroot, "lib", "wasm32-wasip1")
    headers = joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1")
    target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
    flags = [target; "-nostdinc++"; "-isystem"; headers; "-fno-pic"]
    link_flags = [target; "-nostdlib"; "-fuse-ld=$ld"; joinpath(lib, "crt1-command.o");
        joinpath(lib, "noeh", "libc++.a"); joinpath(lib, "noeh", "libc++abi.a"); joinpath(lib, "libc.a")]
    wasm = cpp_program(source; dir, flags, link_flags, tools)
    js = joinpath(dir, "run.mjs")
    write(js, """
import { WASI } from 'node:wasi';
import { readFileSync } from 'node:fs';
const wasi = new WASI({ version: 'preview1' });
const { instance } = await WebAssembly.instantiate(readFileSync(process.argv[2]),
    { wasi_snapshot_preview1: wasi.wasiImport });
process.exitCode = wasi.start(instance);
""")
    `$node $js $wasm`
end

function compiled(cases, sysroot, node, ld, tools)
    source = cpp_program_text((Symbol(:example, k), text, d.arguments, d.expected) for (k, text, d) in cases)
    wanted = [[0.0; flat(e)] for (_, _, d) in cases for e in d.expected]
    check(cmd) = @test [parse.(Float64, split(line)) for line in readlines(cmd)] == wanted
    mktempdir() do dir
        check(`$(cpp_program(source; dir, tools))`)
    end
    if !isempty(sysroot) && !isnothing(node) && !isnothing(ld)
        mktempdir() do dir
            check(wasm_command(source, dir, sysroot, node, ld, tools))
        end
        return true
    end
    @test_skip "WebAssembly needs RK_WASI_SYSROOT, Node and wasm-ld"
    false
end

# Compare the actual cells. A missing runtime still checks that the emitter
# produced code for a cell whose committed result is "same".
function check_table(rows, notes, ran)
    path = joinpath(@__DIR__, "procedure_targets.txt")
    saved = read(path, String)
    if !all(values(ran))
        body, messages = split(saved, "\n\n"; limit = 2)
        committed = table_rows(body)
        for (i, name) in enumerate(first(rows))
            get(ran, name, true) && continue
            for group in (rows, committed), r in group
                r[i] == "same" && (r[i] = "printed")
            end
        end
        saved = table_text(committed) * "\n" * messages
    end
    table = table_text(rows) * "\n" * join(("[$i] $m\n" for (i, m) in enumerate(notes)))
    table == saved || print("The table is now:\n", table)
    @test table == saved
end

@testset "the same transforms on all targets" begin
    cases, open = examples()
    rows = [["transform", "Julia", "no allocation", "KA CPU", "JAX", "C++", "wasm"]]
    notes = String[]
    function cell(result)
        result isa Exception || return "same"
        push!(notes, sprint(showerror, result))
        "refused [$(length(notes))]"
    end
    python, cpp = Tuple[], Tuple[]
    @testset "$name" for (k, (name, d)) in enumerate(cases)
        @test !isempty(d.arguments) && length(d.arguments) == length(d.expected)
        native(d)
        device(d)
        j = attempt(() -> jax_source(d.procedure; name = :example))
        c = attempt(() -> cpp_entry(KernelSpec(d.procedure); want = :result, name = Symbol(:example, k)).source)
        j isa Exception || push!(python, (k, j, d))
        c isa Exception || push!(cpp, (k, c, d))
        jax, portable = cell(j), cell(c)
        push!(rows, [name, "same", "same", "same", jax, portable, portable])
    end
    # Batching moves the open call into the loop over items. A cut at the
    # old name then fails before a target can run.
    refused = attempt(() -> cut_at(batched(open), :add))
    @test refused isa ProcedureError
    push!(rows, ["batch, cut"; fill(cell(refused), 6)])
    if rk_jax_available()
        mktempdir(dir -> jax_runs(dir, python))
    else
        @test_skip "set RK_JAX_PYTHON for JAX"
    end
    tools = cpp_library_tools()
    wasm = false
    if any(isnothing, tools)
        @test_skip "C++ and WebAssembly need clang++, opt and RK_CPP_ENZYME_PLUGIN"
    else
        ld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
        wasm = compiled(cpp, get(ENV, "RK_WASI_SYSROOT", ""), Sys.which("node"), ld, tools)
    end
    check_table(rows, notes, Dict("JAX" => rk_jax_available(), "C++" => !any(isnothing, tools), "wasm" => wasm))
end

end
