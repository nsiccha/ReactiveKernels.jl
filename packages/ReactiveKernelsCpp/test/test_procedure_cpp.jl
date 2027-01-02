module ProcedureCppTests

# The C++ printer of the structured method form. Every shared case, under
# every order of transforms, and a few cases of its own are printed into one
# program, which is compiled once and run once. Results and failure statuses
# are compared with `interpret`.
#
# Values cross the boundary as raw bytes, through the program's standard input
# and output: both sides run on one machine, every bit of a number arrives
# (NaN and -0.0 too), and neither side has to format or parse one.
#
# The compiler is `CXX`, or else `g++` or `clang++` from `PATH`. `CXXFLAGS`
# adds options, for example `-fsanitize=address,undefined`.

using ReactiveKernels, ReactiveKernelsCpp
using ReactiveKernels.Procedures
using ReactiveKernelsCpp.ProceduresCpp
using Test

include("../../ReactiveKernels/test/procedure_cases.jl")

const V, M = Vector{Float64}, Matrix{Float64}
const State = NamedTuple{(:q, :h),Tuple{V,Float64}}

# --- the functions of the open calls ------------------------------------------------

const OWN_FUNCTIONS = (;
    nudge = (state, by) -> (; q = state.q .+ by, h = state.h / 2),
    refuses = (x, limit) -> x < limit ? x + 1 : error("too large"),
)
const FUNCTIONS = merge(CASE_FUNCTIONS, OWN_FUNCTIONS)

const CPP_FUNCTIONS = """
namespace open_calls {
using rk_cpp::array;
using rk_cpp::context;
using rk_cpp::matrix;
using rk_cpp::view;

template <class F>
array<double> each(context& ctx, view<double> x, F f) {
  auto out = rk_cpp::uninitialized<double>(ctx, x.n);
  for (int64_t i = 0; i < out.n; ++i) out.data[i] = f(i, x.data[i]);
  return out;
}

double add(context&, double x, double delta) { return x + delta; }
bool under(context&, double x, double limit) { return x < limit; }
double pair(context&, double x, double y) { return 10 * x + y; }
array<double> scale(context& ctx, view<double> row, double factor) {
  return each(ctx, row, [=](int64_t, double x) { return x * factor; });
}
double total(context&, view<double> row) { return rk_cpp::sum<double>(row); }
std::tuple<double, array<double>> gradient(context& ctx, view<double> q) {
  double squares = 0;
  for (double x : q) squares += x * x;
  return {-squares / 2, each(ctx, q, [](int64_t, double x) { return -x; })};
}
array<double> kick(context& ctx, view<double> p, view<double> g, double h) {
  return each(ctx, p, [=](int64_t i, double x) { return x + (h / 2) * g.data[i]; });
}
array<double> drift(context& ctx, view<double> q, view<double> p, double h) {
  return each(ctx, q, [=](int64_t i, double x) { return x + h * p.data[i]; });
}
matrix<double> zero_columns(context& ctx, view<double> col, int64_t n) {
  return rk_cpp::filled_matrix<double>(ctx, col.n, n, 0.0);
}
array<double> scale_index(context& ctx, view<double> col, int64_t i) {
  return each(ctx, col, [=](int64_t, double x) { return x * i; });
}

std::tuple<array<double>, double> nudge(context& ctx, const std::tuple<view<double>, double>& state, double by) {
  return {each(ctx, std::get<0>(state), [=](int64_t, double x) { return x + by; }), std::get<1>(state) / 2};
}
double refuses(context& ctx, double x, double limit) {
  if (x < limit) return x + 1;
  ctx.error = 10;
  return 0;
}
}
"""

# --- one program for many runs ------------------------------------------------------

const PROGRAM_HEAD = """
#include <cstdio>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

// Values as raw bytes: a number as it is, an array as its sizes and entries,
// a tuple as its fields. Arrays read stay in `inputs` until the run ends.
static std::vector<std::vector<unsigned char>> inputs;
static void get_bytes(void* to, size_t n) { if (n && std::fread(to, 1, n, stdin) != n) std::abort(); }
static void put_bytes(const void* from, size_t n) { if (n && std::fwrite(from, 1, n, stdout) != n) std::abort(); }

template <class T> struct wire {
  static T get() { T x; get_bytes(&x, sizeof(T)); return x; }
  static void put(T x) { put_bytes(&x, sizeof(T)); }
};
template <class T> const T* get_entries(int64_t n) {
  inputs.emplace_back(static_cast<size_t>(n) * sizeof(T));
  get_bytes(inputs.back().data(), inputs.back().size());
  return reinterpret_cast<const T*>(inputs.back().data());
}
template <class T> struct wire<rk_cpp::view<T>> {
  static rk_cpp::view<T> get() { auto n = wire<int64_t>::get(); return {get_entries<T>(n), n}; }
  static void put(rk_cpp::view<T> x) { wire<int64_t>::put(x.n); put_bytes(x.data, x.n * sizeof(T)); }
};
template <class T> struct wire<rk_cpp::matrix_view<T>> {
  static rk_cpp::matrix_view<T> get() {
    auto rows = wire<int64_t>::get();
    auto cols = wire<int64_t>::get();
    return {get_entries<T>(rows * cols), rows, cols};
  }
  static void put(rk_cpp::matrix_view<T> x) {
    wire<int64_t>::put(x.rows);
    wire<int64_t>::put(x.cols);
    put_bytes(x.data, x.rows * x.cols * sizeof(T));
  }
};
template <class T> struct wire<rk_cpp::cube_view<T>> {
  static rk_cpp::cube_view<T> get() {
    auto rows = wire<int64_t>::get();
    auto cols = wire<int64_t>::get();
    auto slices = wire<int64_t>::get();
    return {get_entries<T>(rows * cols * slices), rows, cols, slices};
  }
  static void put(rk_cpp::cube_view<T> x) {
    wire<int64_t>::put(x.rows);
    wire<int64_t>::put(x.cols);
    wire<int64_t>::put(x.slices);
    put_bytes(x.data, x.rows * x.cols * x.slices * sizeof(T));
  }
};
template <class... T> struct wire<std::tuple<T...>> {
  static std::tuple<T...> get() { return std::tuple<T...>{wire<T>::get()...}; }
  static void put(const std::tuple<T...>& x) { std::apply([](const auto&... field) { (wire<T>::put(field), ...); }, x); }
};
template <class T> T get() { return wire<T>::get(); }
template <class T> void put(const T& x) { wire<T>::put(x); }
static int64_t blocks(const rk_cpp::context& context) {
  int64_t n = 0;
  for (auto* block = context.first; block; block = block->next) ++n;
  return n;
}
"""

# One run: read the arguments, call, then write the status, the number of
# arrays the context still owns, the results if there are any, and the
# arguments as they are now.
function run_function(k, p::Procedure)
    arguments = ["a$i" for i in eachindex(p.inputs)]
    results = ["r$i" for i in eachindex(p.outputs)]
    functions = ["open_calls::$(callee_name(c))" for c in callees(p)]
    reads = ("  auto $a = get<$(ProceduresCpp.cpp_type(type_of(p, n)))>();\n" for (a, n) in zip(arguments, p.inputs))
    """
    static void run_$k() {
    $(join(reads))  rk_cpp::context context{0, nullptr, nullptr};
      auto result = procedure_$k($(join(["context"; functions; arguments], ", ")));
      put<int64_t>(context.error);
      put<int64_t>(blocks(context));
      if (!context.error) {
        $(length(results) == 1 ? "auto r1 = result;" : "auto [$(join(results, ", "))] = result;")
        $(join(("put($r);" for r in results), " "))
      }
      $(join(("put($a);" for a in arguments), " "))
      rk_cpp::release(context);
      inputs.clear();
    }
    """
end

program(procedures) = join([
    ReactiveKernelsCpp._cpp_portable_runtime(), ReactiveKernelsCpp._cpp_portable_matrix_runtime(),
    ReactiveKernelsCpp._cpp_cube_runtime(true), cpp_prelude(),
    CPP_FUNCTIONS, PROGRAM_HEAD,
    (cpp_function(p; name = "procedure_$k") * run_function(k, p) for (k, p) in enumerate(procedures))...,
    """
    int main() {
      void (*const runs[])() = {$(join(("run_$k" for k in eachindex(procedures)), ", "))};
    #ifdef _WIN32  // The numbers are bytes. In text mode, a byte 0x1A ends the input.
      _setmode(_fileno(stdin), _O_BINARY);
      _setmode(_fileno(stdout), _O_BINARY);
    #endif
      int64_t k;
      while (std::fread(&k, sizeof k, 1, stdin) == 1) runs[k - 1]();
      return 0;
    }
    """], "\n")

put(io, x::Number) = write(io, x)
put(io, x::AbstractArray) = (foreach(n -> write(io, Int64(n)), size(x)); write(io, x))
# Tuples go field by field: there are many tuple types here, and nothing is
# gained by compiling these functions for each.
fields(@nospecialize(x)) = Any[getfield(x, k) for k in 1:nfields(x)]
put(io, @nospecialize(x::Union{Tuple,NamedTuple})) = foreach(v -> put(io, v), fields(x))
take(io, ::Type{T}) where {T<:Number} = read(io, T)
take(io, ::Type{A}) where {T,N,A<:Array{T,N}} = read!(io, A(undef, ntuple(_ -> Int(read(io, Int64)), N)))
take(io, ::Type{T}) where {T<:Union{Tuple,NamedTuple}} = T(Tuple(take(io, F) for F in fieldtypes(T)))

struct CppRun
    status::Int
    blocks::Int
    results::Vector{Any}    # none after a failure
    arguments::Vector{Any}  # as they are after the call
end

"""
    cpp_runs(procedures, runs; compiler) -> Vector{CppRun}

Print `procedures` into one program, compile it, and make `runs`, each the
number of a procedure and its arguments, in one process.
"""
function cpp_runs(procedures, runs; compiler)
    mktempdir() do directory
        source, binary = joinpath(directory, "procedures.cpp"), joinpath(directory, "procedures")
        write(source, program(procedures))
        flags = split(get(ENV, "CXXFLAGS", ""))
        run(`$compiler -std=c++17 -O0 -ffp-contract=off -fno-exceptions $flags $source -o $binary`)
        given, returned = joinpath(directory, "given"), joinpath(directory, "returned")
        open(given, "w") do io
            for (k, arguments) in runs
                put(io, Int64(k))
                put(io, arguments)
            end
        end
        run(pipeline(`$binary`; stdin = given, stdout = returned))
        open(returned) do io
            made = map(runs) do (k, _)
                p = procedures[k]
                values(names) = Any[take(io, type_of(p, n)) for n in names]
                status, blocks = take(io, Int64), take(io, Int64)
                results = values(status == 0 ? p.outputs : Symbol[])
                CppRun(status, blocks, results, values(p.inputs))
            end
            @assert eof(io)
            made
        end
    end
end

# --- the cases ----------------------------------------------------------------------

# What the shared cases leave out and C++ could get wrong.
const OWN_CASES = let
    open_call(name, inputs, outputs...) = External(name; inputs, outputs)
    nudge = open_call(:nudge, (State, Float64), State)
    refuses = open_call(:refuses, (Float64, Float64), Float64)
    total = open_call(:total, (V,), Float64)
    kick = open_call(:kick, (V, V, Float64), V)
    out_of_range = ErrorSite(:argument, "indexed storage index is out of range")
    x, y, z = [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]
    cube = reshape(collect(1.0:24.0), 3, 2, 4)
    ProcedureCase[
        # A named tuple with an array in it, copied, carried and returned with others.
        ProcedureCase(Procedure(:nudged; inputs = [:state => State, :by => Float64, :n => Int], outputs = (:first, :state),
                body = [Copy(:first, :state), Repeat(:n, [Call(:state, nudge, (:state, :by))])]),
            [((; q = x, h = 1.0), 0.5, n) for n in (0, 1, 4)]),
        # Three arrays that change places in a branch, one of them made anew in every pass.
        ProcedureCase(Procedure(:rotated; inputs = [:x => V, :y => V, :z => V, :turn => Bool, :n => Int], outputs = (:x, :y, :z),
                body = [Literal(:h, 0.5), Repeat(:n, [If(:turn, Assign((:x, :y, :z), (:y, :z, :x))), Call(:x, kick, (:x, :y, :h))])]),
            [(x, y, z, turn, n) for turn in (false, true) for n in (0, 1, 2, 7)]),
        # An array updated entry by entry, from an index of a narrower type,
        # and an index at the end of its type.
        ProcedureCase(Procedure(:entries; inputs = [:v => V, :n => Int32], outputs = :v,
                body = [Repeat(:n, [ReadSlice(:e, :v, :i; dimension = 1), ReplaceSlice(:v, :v, :i, :e; dimension = 1, origin = 0)];
                    index = :i)]),
            [(collect(1.0:4.0), Int32(n)) for n in (0, 1, 3)];
            failures = [(collect(1.0:4.0), Int32(4)) => out_of_range]),
        ProcedureCase(Procedure(:entry; inputs = [:v => V, :i => Int], outputs = :e,
                body = [ReadSlice(:e, :v, :i; dimension = 1, origin = 0)]),
            [(x, 0), (x, 1)]; failures = [(x, i) => out_of_range for i in (typemax(Int), typemin(Int), -1, 2)]),
        # The matrix that an array with three axes has at a position along each
        # axis: read, replaced and added to.
        (ProcedureCase(Procedure(Symbol(:planes_, d); inputs = [:a => Array{Float64,3}, :m => M, :i => Int, :j => Int],
                outputs = (:page, :a),
                body = [ReadSlice(:page, :a, :i; dimension = d), ReplaceSlice(:a, :a, :i, :m; dimension = d),
                    ReplaceSlice(:a, :a, :j, :page; dimension = d, add = true)]),
            [(cube, plane, i, j) for i in 1:2, j in 1:2][:];
            failures = [(cube, plane, 9, 1) => out_of_range, (cube, plane[:, 1:1], 1, 1) => Procedures.SLICE_AXES,
                (cube, plane[1:1, :], 1, 1) => Procedures.SLICE_AXES])
         for (d, plane) in ((1, 10 .+ cube[1, :, :]), (2, 10 .+ cube[:, 1, :]), (3, 10 .+ cube[:, :, 1])))...,
        # An open call that fails in a later pass.
        ProcedureCase(Procedure(:refused; inputs = [:x => Float64, :limit => Float64, :n => Int], outputs = :x,
                body = [Repeat(:n, [Call(:x, refuses, (:x, :limit))])]),
            [(0.0, 9.0, 3)]; failures = [(0.0, 1.0, 3) => ErrorSite(:failure, "too large")]),
        # Names that C++ or the printed function has taken: a keyword, a name
        # of the runtime, a temporary, a callee, and one that is no identifier.
        ProcedureCase(Procedure(:names; inputs = [:double => V, :rk_context => Float64, :t1 => Int, Symbol("θ!") => Float64],
                outputs = (:total, :default), output_names = (:total, :class),
                body = [Call(:total, total, :double), Assign(:default, :rk_context), Repeat(:t1, [Assign(:default, Symbol("θ!"))])]),
            [(x, 1.0, n, 2.0) for n in (0, 1)]),
        # Literals at the ends of their types.
        ProcedureCase(Procedure(:literals; inputs = [:x => Float64], outputs = (:a, :b, :c, :d, :e, :f),
                types = (; f = Float32),
                body = [Literal(:a, -0.0), Literal(:b, Inf), Literal(:c, NaN), Literal(:d, typemin(Int)), Literal(:e, 0.1),
                    Literal(:f, 0.1)]),
            [(0.0,)]),
    ]
end

# A loop that ends at the last number of its type. Its result is written down:
# `interpret` counts past that number, wraps, and does not end.
const LAST_PASSES = Procedure(:last_passes; inputs = [:from => Int, :n => Int], outputs = (:passes, :i),
    body = [Literal(:passes, 0.0), Literal(:one, 1.0), Literal(:i, 0),
        Repeat(:n, [Call(:passes, External(:add; inputs = (Float64, Float64), outputs = (Float64,)), (:passes, :one))];
            first = :from, index = :i)])

# The status that C++ gives for what `interpret` throws; 0 when it returns.
status_of(::ArgumentError) = 1
status_of(::DimensionMismatch) = 1
status_of(::ErrorException) = 10
function reference(p, arguments)
    try
        0, interpret(p, arguments...; externals = FUNCTIONS)
    catch e
        status_of(e), nothing
    end
end

const COMPILER = let named = get(ENV, "CXX", "")
    isempty(named) ? something(Sys.which("g++"), Sys.which("clang++"), Some(nothing)) : named
end

# --- the tests ----------------------------------------------------------------------

# The runtime has arrays with up to three axes, as a batch of matrices is.
too_many_axes(p) = any(v -> v.type <: AbstractArray && ndims(v.type) > 3, p.variables)
# A method that calls kernels, as those `run_together` puts before a loop, is
# printed by `cpp_source(KernelSpec(p))`: `test_procedure_kernels_printed.jl`.
calls_kernels(p) = any(c -> c isa KernelCallee, callees(p))

# Prints the derived cases and the cases of this file into one program and runs
# it. Returns for each derived case how many runs differ, or `nothing` where no
# C++ is printed, as the table of transform orders takes it.
function cpp_check(cases)
    procedures, runs, expected = Procedure[], Tuple{Int,Tuple}[], Tuple{Int,Any}[]
    function add!(p, lists, results)
        push!(procedures, p)
        append!(runs, (length(procedures), a) for a in lists)
        append!(expected, results)
        length(runs)-length(lists)+1:length(runs)
    end
    of_case = map(cases) do d
        if too_many_axes(d.procedure)
            @test_throws "no C++ type for Array{Float64, 4}" cpp_function(d.procedure)
            nothing
        elseif calls_kernels(d.procedure)
            @test_throws "C++ is printed for open calls" cpp_function(d.procedure)
            nothing
        else
            add!(d.procedure, d.arguments, [(0, r) for r in d.expected])
        end
    end
    for case in [PROCEDURE_CASES; OWN_CASES], p in (case.procedure, update_in_place(case.procedure))
        lists = Tuple[case in OWN_CASES ? case.arguments : Tuple[]; first.(case.failures)]
        results = [reference(case.procedure, a) for a in lists]
        @test last(results, length(case.failures)) == [(status_of(Procedures.exception(site)), nothing) for (_, site) in case.failures]
        add!(p, lists, results)
    end
    add!(LAST_PASSES, [(typemax(Int) - 2, typemax(Int))], [(0, (; passes = 3.0, i = typemax(Int)))])
    made = cpp_runs(procedures, runs; compiler = COMPILER)
    right = map(runs, expected, made) do (k, arguments), (status, result), m
        name = procedures[k].name
        same = (m.status == status) & isequal(m.arguments, fields(arguments))
        if same && status == 0
            wanted = fields(results_of(result))
            same = length(m.results) == length(wanted) &&
                (name === :literals ? isequal(m.results, wanted) : all(map(same_value, m.results, wanted)))
        end
        # Names the procedure where a run differs.
        @test (name, same) == (name, true)
        same
    end
    # A loop frees what its passes drop: seven steps own no more than one.
    owned = Dict{Any,Int}()
    for ((k, arguments), m) in zip(runs, made)
        name = procedures[k].name
        name in (:leapfrog, :rotated, :nudged) && (owned[(name, last(arguments))] = m.blocks)
    end
    @test owned[(:leapfrog, 1)] == owned[(:leapfrog, 7)] == 4
    @test owned[(:nudged, 1)] == owned[(:nudged, 4)] == 2
    @test owned[(:rotated, 7)] == 3
    map(range -> range === nothing ? nothing : count(!, right[range]), of_case)
end

@testset "every case under every order of transforms gives the reference results in C++" begin
    if COMPILER === nothing
        @info "No C++ compiler: `g++` and `clang++` are not on PATH and CXX is not set. The printed C++ was not run."
        @test_skip COMPILER !== nothing
    else
        # The column `cpp` of `procedure_table.txt`.
        @test same_table(["cpp" => cpp_check])
    end
end

@testset "the printed C++ reads as written by hand" begin
    printed(name) = cpp_function(only(c.procedure for c in PROCEDURE_CASES if c.procedure.name === name))
    # A loop without a first pass of its own calls its target at one place.
    @test count("gradient(rk_context, q)", printed(:rounds)) == 1
    @test occursin("(int64_t t3 : rk_cpp::range{1, t2})", printed(:rounds))
    @test printed(:leapfrog) == ReactiveKernelsCpp._CPP_SEPARATE_ROUNDING * """
    struct leapfrog_result {
      rk_cpp::view<double> q;
      rk_cpp::view<double> p;
      double value;
    };
    template <class F1, class F2, class F3>
    leapfrog_result leapfrog(rk_cpp::context& rk_context, F1&& gradient, F2&& kick, F3&& drift,
                             rk_cpp::view<double> q, rk_cpp::view<double> p, double h, int64_t steps) {
      double value{};
      rk_cpp::view<double> g{};
      std::tie(value, g) = gradient(rk_context, q);
      if (rk_context.error) return {};
      int64_t t1 = steps;
      if (t1 < 0) { rk_context.error = 1; return {}; }  // repeat count must be nonnegative
      rk_cpp::owner* mark1 = rk_context.first;
      for (int64_t t2 : rk_cpp::range{1, t1}) {
        p = kick(rk_context, p, g, h);
        if (rk_context.error) return {};
        q = drift(rk_context, q, p, h);
        if (rk_context.error) return {};
        std::tie(value, g) = gradient(rk_context, q);
        if (rk_context.error) return {};
        p = kick(rk_context, p, g, h);
        if (rk_context.error) return {};
        rk_cpp::release_to(rk_context, mark1, p, q, g);
      }
      return {q, p, value};
    }
    """ * ReactiveKernelsCpp._CPP_COMPILER_ROUNDING
end

@testset "what has no C++ form is refused" begin
    body(callee) = [Call(:y, callee, :x)]
    of(callee) = Procedure(:of; inputs = [:x => V], outputs = :y, body = body(callee))
    @test_throws "`total` of `of` is a FunctionCallee" cpp_function(of(FunctionCallee(:total, sum)))
    @test_throws "is a Mapped" cpp_function(of(Mapped(External(:add; inputs = (Float64,), outputs = (Float64,)); mapped = [true])))
    @test_throws "no C++ type for String" cpp_function(Procedure(:s; inputs = [:x => String], outputs = :x, body = Step[]))
    @test_throws "no C++ type for Array{Float64, 4}" cpp_function(Procedure(:four; inputs = [:x => Array{Float64,4}],
        outputs = :x, body = Step[]))
    @test_throws "a counted loop over UInt64" cpp_function(Procedure(:u; inputs = [:n => UInt64], outputs = :n,
        body = [Repeat(:n, Step[])]))
    @test_throws "is not a name" cpp_function(PROCEDURE_CASES[1].procedure; name = "a b")
end

end
