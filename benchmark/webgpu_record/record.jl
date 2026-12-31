# record.jl OUT TESTDIR FILE...
using ReactiveKernels, ReactiveKernelsWGSL, Test
using ReactiveKernels: Emission

const OUT = abspath(ARGS[1])
const TESTDIR = realpath(ARGS[2])
const DEVICE = get(ENV, "DEVICE", "0") == "1"
const CHROME = joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl")
mkpath(OUT)
isempty(readdir(OUT)) || error("$OUT is not empty")

# Forward each request once. Keep the shader or refusal that the caller sees,
# leaving the printer's constructors and its internal attempts alone.
struct Recorder <: Emission.Target
    printer::Emission.Target
    path::String
    counts::Dict{Tuple{Int,Symbol},Int}
end

function record(r, kind, text)
    frames = stacktrace()
    i = findfirst(frame -> String(frame.file) == r.path, frames)
    line = isnothing(i) ? 0 : frames[i].line
    n = r.counts[(line, kind)] = get(r.counts, (line, kind), 0) + 1
    file = first(splitext(basename(r.path)))
    name = "$(file)_$(lpad(line, 4, '0'))_$n.$kind"
    write(joinpath(OUT, name), text)
    kind === :refused && println("RECORD refused ", name, " ", first(replace(text, r"\s+" => " "), 200))
end

function Emission.emission(r::Recorder, request, program...; options...)
    answer = try
        Emission.emit(r.printer, request, program...; options...)
    catch e
        e isa WGSLEmissionError && record(r, :refused, e.message)
        rethrow()
    end
    answer isa WGSLSource && record(r, :wgsl, answer.shader)
    if answer isa WGSLRefusals
        for refusal in answer
            record(r, :refused, string(refusal.step, " — ", refusal.message))
        end
    end
    answer
end

function totals(tests)
    c = Test.get_test_counts(tests)
    # Julia 1.10 returns a tuple. Later versions name the counts.
    c isa Tuple && return ntuple(i -> c[i] + c[i + 4], 4)
    (c.passes + c.cumulative_passes, c.fails + c.cumulative_fails,
     c.errors + c.cumulative_errors, c.broken + c.cumulative_broken)
end

function run_file(path)
    # As in the package suite, two files may give the same name to different things.
    mod = Module(Symbol(:Run_, first(splitext(basename(path)))))
    Base.include(mod, CHROME)
    available = Base.invokelatest(getfield, mod, :RK_WGSL_AVAILABLE)
    DEVICE || (available[] = false)
    r = Recorder(Emission.TARGETS[:wgsl], path, Dict())
    Emission.register_target!(:wgsl, r)
    file = basename(path)
    pass, fail, errors, broken = try
        tests = @testset "$file" begin
            Base.include(mod, path)
        end
        totals(tests)
    catch e
        e isa Test.TestSetException || rethrow()
        (e.pass, e.fail, e.error, e.broken)
    finally
        Emission.register_target!(:wgsl, r.printer)
    end
    countof(kind) = sum((n for ((_, k), n) in r.counts if k === kind); init = 0)
    println("RECORD ", file, " passed ", pass, " failed ", fail, " errors ", errors,
            " broken ", broken, " shaders ", countof(:wgsl), " refusals ", countof(:refused),
            " device ", DEVICE ? something(available[], "not asked") : "off")
    flush(stdout)
    fail == errors == 0 && (!DEVICE || available[] === true)
end

println("RECORD Julia ", VERSION, " tests ", TESTDIR)
for pkg in (ReactiveKernels, ReactiveKernelsWGSL)
    println("RECORD ", nameof(pkg), " ", pkgversion(pkg), " ", pkgdir(pkg))
end
paths = [realpath(joinpath(TESTDIR, f)) for f in ARGS[3:end]]
allunique(basename.(paths)) || error("Give each test file a distinct name")
failed = [basename(path) for path in paths if !run_file(path)]
println("RECORD files ", length(paths), " unsuccessful ", length(failed), " ", join(failed, " "))
exit(isempty(failed) ? 0 : 1)
