# `plate_partition` and `plate_cell` in C++, in both runtimes: the cells one
# label holds, summed in one loop, and one cell at a run-time position. The
# gradient runs where `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin.
module CppPlatePartitionTests
using ReactiveKernels, ReactiveKernelsCpp, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
include("../../ReactiveKernels/test/plate_partition_cases.jl")
include("../../ReactiveKernels/test/array_cell_cases.jl")

const TYPES = (; label = Int)
const DATA = (:row, :y, :unit, :reading)
const chosen = plate_cell(readings, :fit; index = :at, name = :chosen, locality = :error)
# A kernel that calls the derivative of a partition.
const partition_slope = ad_value_and_gradient_kernel(both, AutoEnzyme(); active = :q, want = :total)
@kernel stepped(scale::Float64, q::Vector{Float64}, row::Vector{Int}, y::Vector{Float64},
                unit::Vector{Int}, reading::Vector{Int}, label::Int) = begin
    (value, slope) = partition_slope(scale, q, row, y, unit, reading, label)
    moved = q .+ 0.1 .* slope
end
# A cell that calls a kernel in one branch: its square root of a negative rate is
# an error, so the other branch must not reach it.
@kernel rooted(v::Float64) = begin
    root = sqrt(v)
end
@kernel guarded(q::Vector{Float64}, y::Vector{Float64}, row::Vector{Int}, reading::Vector{Int}) = begin
    level = q[row]
    fit = plate(y, level) do v, r
        r > 0 ? v * rooted(r) : -(v - r)^2
    end
end
const lazy = plate_partition(guarded, :fit; by = :reading, index = :label, name = :lazy)
const LAZY = (:q, :y, :row, :reading, :label)
const AT = (:scale, :q, :row, :y, :unit, :at)
braced(x::AbstractVector) = "{" * join(x, ", ") * "}"

const INPUTS = """
  const double scale = $(UNITS.scale);
  std::vector<double> q = $(braced(UNITS.q)), y = $(braced(UNITS.y));
  std::vector<int64_t> row = $(braced(UNITS.row)), unit = $(braced(UNITS.unit)), reading = $(braced(UNITS.reading));
"""
const THROWING = """
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "sources.hpp"
#define V(x) x.data(), (int64_t)x.size()
template<class F> void shown(F f) {
  try { std::printf("%.17g\\n", (double)f()); }
  catch (const std::invalid_argument& e) { std::printf("invalid: %s\\n", e.what()); }
  catch (const std::out_of_range&) { std::printf("outside\\n"); }
}
int main() {
$INPUTS
  std::vector<int64_t> none, twice = {10, 20, 20, 40}, far = $(braced([UNITS.row[1:5]; 99]));
  std::vector<int64_t> cut(reading.begin(), reading.end() - 1);
  std::vector<double> silent;
  for (int64_t label : {10, 20, 30, 40, 15}) shown([&] { return total(scale, V(q), V(row), V(y), V(unit), V(reading), label); });
  shown([&] { return total(scale, V(q), V(none), V(silent), V(unit), V(none), 20); });
  shown([&] { return total(scale, V(q), V(row), V(y), V(unit), V(cut), 20); });
  // Row 6 reads past the units, and only label 10 holds it.
  shown([&] { return total(scale, V(q), V(far), V(y), V(unit), V(reading), 20); });
  shown([&] { return total(scale, V(q), V(far), V(y), V(unit), V(reading), 10); });
  for (int64_t label : {20, 40}) shown([&] { return alone(scale, V(q), V(unit), label); });
  shown([&] { return alone(scale, V(q), V(twice), 20); });
  for (int64_t at : {1, 6, 7, 0}) shown([&] { return chosen(scale, V(q), V(row), V(y), V(unit), at); });
  for (int64_t label : {10, 20, 30}) shown([&] { return lazy(V(q), V(y), V(row), V(reading), label); });
  for (int64_t label : {10, 20, 30, 40, 15}) shown([&] { return selective(V(q), V(row), V(y), V(unit), V(reading), label); });
  // Unit 40 has no reading, so nothing asks for the second entry of a vector of one.
  std::vector<double> one = {q[3]};
  std::vector<int64_t> last = {40};
  for (int64_t label : {40, 10}) shown([&] { return selective(V(one), V(row), V(y), V(last), V(reading), label); });
}
"""
# The structs' arrays point into the vectors `main` holds. The tables are built
# once, then every label reads them.
const PORTABLE = """
#include <cstdio>
#include <vector>
#include "entries.hpp"
template<class S, class T> void set(S& s, std::vector<T>& v) { s.data = v.data(); s.length = (int64_t)v.size(); }
template<class S, class T> void room(S& s, std::vector<T>& v) { s.data = v.data(); s.capacity = (int64_t)v.size(); }
int main() {
$INPUTS
  tables_inputs data{};
  set(data.rk_unit, unit); set(data.rk_reading, reading); set(data.rk_row, row); set(data.rk_y, y);
  std::vector<int64_t> a(4), b(4), c(6), d(6);
  tables_outputs out{};
  room(out.rk__partition_table_prior.item_1, a); room(out.rk__partition_table_prior.item_2, b);
  room(out.rk__partition_table_fit.item_1, c); room(out.rk__partition_table_fit.item_2, d);
  if (int status = tables(&data, &out)) { std::printf("tables failed: %d\\n", status); return 1; }
  density_inputs in{};
  in.rk_scale = scale; set(in.rk_q, q); set(in.rk_row, row); set(in.rk_y, y); set(in.rk_unit, unit); set(in.rk_reading, reading);
  set(in.rk__partition_table_prior.item_1, a); set(in.rk__partition_table_prior.item_2, b);
  set(in.rk__partition_table_fit.item_1, c); set(in.rk__partition_table_fit.item_2, d);
  for (int64_t label : {10, 20, 30, 40, 15}) {
    in.rk_label = label;
    density_outputs density_out{};
    int status = density(&in, &density_out);
    if (status) std::printf("status %d\\n", status); else std::printf("%.17g\\n", density_out.rk_total);
  }
  // Tables of six readings, and five readings: label 10 holds the sixth, label 30 does not.
  // Then a table whose two arrays have different lengths.
  std::vector<double> less_y(y.begin(), y.end() - 1);
  std::vector<int64_t> less_row(row.begin(), row.end() - 1), less_reading(reading.begin(), reading.end() - 1), less_c(c.begin(), c.end() - 1);
  set(in.rk_y, less_y); set(in.rk_row, less_row); set(in.rk_reading, less_reading);
  for (int64_t label : {10, 30}) {
    in.rk_label = label;
    density_outputs density_out{};
    std::printf("status %d\\n", density(&in, &density_out));
  }
  set(in.rk__partition_table_fit.item_1, less_c);
  { density_outputs density_out{}; std::printf("status %d\\n", density(&in, &density_out)); }
  set(in.rk_y, y); set(in.rk_row, row); set(in.rk_reading, reading); set(in.rk__partition_table_fit.item_1, c);
#ifdef GRADIENT
  for (int64_t label : {10, 20, 30, 40}) {
    in.rk_label = label;
    double value = 0;
    std::vector<double> slope(q.size());
    int status = density_gradient(&in, &value, slope.data());
    std::printf("%d %.17g", status, value);
    for (double s : slope) std::printf(" %.17g", s);
    std::printf("\\n");
  }
  stepped_inputs step{};
  step.rk_scale = scale; set(step.rk_q, q); set(step.rk_row, row); set(step.rk_y, y); set(step.rk_unit, unit); set(step.rk_reading, reading);
  step.rk_label = 20;
  std::vector<double> moved(q.size());
  stepped_outputs step_out{};
  room(step_out.rk_moved, moved);
  // C++ may evaluate the arguments of one call in any order.
  const int step_status = stepped(&step, &step_out);
  std::printf("%d %.17g", step_status, step_out.rk_value);
  for (double m : moved) std::printf(" %.17g", m);
  std::printf("\\n");
#endif
  recorded_inputs rec{};
  set(rec.rk_q, q); set(rec.rk_data.rk_row, row); set(rec.rk_data.rk_y, y);
  set(rec.rk_data.rk_unit, unit); set(rec.rk_data.rk_reading, reading);
  set(rec.rk_data.rk__partition_table_prior.item_1, a); set(rec.rk_data.rk__partition_table_prior.item_2, b);
  set(rec.rk_data.rk__partition_table_fit.item_1, c); set(rec.rk_data.rk__partition_table_fit.item_2, d);
  for (int64_t label : {10, 20, 30, 40, 15}) {
    rec.rk_label = label;
    recorded_outputs rec_out{};
    int status = recorded(&rec, &rec_out);
    std::printf("recorded %d %.17g", status, status ? 0.0 : rec_out.rk_total);
#ifdef GRADIENT
    double value = 0;
    std::vector<double> slope(q.size());
    if (!status && !recorded_gradient(&rec, &value, slope.data())) for (double s : slope) std::printf(" %.17g", s);
#endif
    std::printf("\\n");
  }
}
"""

function throwing_lines(dir, compiler)
    sources = [cpp_source(both; have = HAVE, want = :total, types = TYPES, name = :total),
               cpp_source(alone; have = ALONE, want = :total, types = TYPES, name = :alone),
               cpp_source(chosen; have = AT, want = :chosen, types = (; at = Int), name = :chosen),
               cpp_source(lazy; have = LAZY, want = :lazy, types = TYPES, name = :lazy),
               cpp_source(chosen_values; have = SELECTIVE_HAVE, want = :total, types = TYPES, name = :selective)]
    write(joinpath(dir, "sources.hpp"), join(sources, "\n"))
    write(joinpath(dir, "main.cpp"), THROWING)
    run(`$compiler -std=c++17 -O1 -I$dir $(joinpath(dir, "main.cpp")) -o $(joinpath(dir, "main"))`)
    readlines(`$(joinpath(dir, "main"))`)
end
function portable_lines(dir, compiler; differentiate)
    split = cpp_data_split(both; data = DATA, have = HAVE, want = :total, types = TYPES)
    @test split.prepared == [:_partition_table_prior, :_partition_table_fit]
    # Both halves run in Julia too, on the same tables.
    tables = prepare(split.data)(UNITS.row, UNITS.y, UNITS.unit, UNITS.reading)
    varying = prepare(split.varying)
    @test [varying(UNITS..., label, tables...) for label in UNITS.unit] ≈ PARTITION_VALUES rtol = 1e-14
    @test_throws ArgumentError varying(UNITS..., 15, tables...)
    entries = [cpp_entry(split.data; types = split.types, name = :tables),
               cpp_entry(split.varying; types = split.types, name = :density, gradient = differentiate ? :q : ())]
    push!(entries, cpp_entry(RECORDED; types = RECORD_TYPES, name = :recorded, gradient = differentiate ? :q : ()))
    differentiate && push!(entries, cpp_entry(stepped; want = (:value, :moved), name = :stepped))
    write(joinpath(dir, "entries.hpp"), join(cpp_header.(entries), "\n"))
    source = join((e.source for e in entries), "\n")
    main, program = joinpath(dir, "portable.cpp"), joinpath(dir, "portable")
    write(main, PORTABLE)
    if differentiate
        run(`$compiler -std=c++17 -DGRADIENT -I$dir $main $(cpp_library(source; dir, name = "entries")) -o $program`)
    else
        file = joinpath(dir, "entries.cpp")
        write(file, source)
        run(`$compiler -std=c++17 -O1 -fno-exceptions -I$dir $file $main -o $program`)
    end
    readlines(`$program`)
end

@testset "C++ sums the cells of one label" begin
    # As in Julia, the cells of a partition are those of a vector.
    @test_throws "over vectors it is" cpp_source(table; have = (:level, :x, :unit, :label), want = :total, types = TYPES,
        runtime = :portable)
    planned = plate_partition(readings, :prior; by = :unit, index = :label, name = :total, plan = :rows)
    @test_throws "leave `plan` out" cpp_source(planned; have = (:scale, :q, :unit, :rows, :label), want = :total,
        types = (; TYPES..., rows = Vector{Int}))
    # The record's tables are read, not sorted again.
    recorded = prepare(RECORDED)
    @test !any(r -> r.op isa ReactiveKernels._PartitionOrder, recorded.plan.recipes)
    @test [recorded(UNITS.q, RECORD, label) for label in UNITS.unit] ≈ SELECTIVE_VALUES rtol = 1e-14
    # Only the program's own indices are literals of the source: data bound to a kernel are
    # refused there (CONTRIBUTING.md, numerical data stay run-time inputs).
    @test_throws "must remain runtime HAVE inputs" cpp_source(prepare(chosen_values; have = SELECTIVE_HAVE, want = :total,
        bound = (; row = UNITS.row)).plan; types = TYPES, name = :bound)
    prior(k) = -0.5 * (UNITS.q[k] / UNITS.scale)^2 - log(UNITS.scale)
    fit = prepare(readings; want = :fit)(UNITS...)
    number = s -> parse(Float64, s)
    compiler = Sys.which("c++")
    differentiate = !any(isnothing, cpp_library_tools())
    if compiler === nothing
        @test_skip "no C++ compiler"
    else
        lines = mktempdir(dir -> throwing_lines(dir, compiler))
        missing_label = "invalid: plate_partition: no cell has this key"
        @test number.(lines[1:4]) ≈ PARTITION_VALUES rtol = 1e-14
        @test lines[5] == missing_label
        @test number(lines[6]) ≈ prior(2)
        @test startswith(lines[7], "invalid: ")
        @test number(lines[8]) ≈ PARTITION_VALUES[2] rtol = 1e-14
        @test lines[9] == "outside"
        @test number.(lines[10:11]) ≈ prior.([2, 4])
        @test startswith(lines[12], "invalid: ")
        @test number.(lines[13:14]) ≈ fit[[1, 6]] rtol = 1e-14
        @test lines[15:16] == ["outside", "outside"]
        @test number.(lines[17:19]) ≈ [prepare(lazy; have = LAZY)(UNITS.q, UNITS.y, UNITS.row, UNITS.reading, label) for label in (10, 20, 30)]
        @test number.(lines[20:23]) ≈ SELECTIVE_VALUES rtol = 1e-14
        @test lines[24] == missing_label
        @test number(lines[25]) ≈ -0.5 * UNITS.q[4]^2
        @test lines[26] == "outside"
        lines = mktempdir(dir -> portable_lines(dir, compiler; differentiate))
        recorded_lines = [number.(Base.split(l)[2:end]) for l in lines if startswith(l, "recorded ")]
        @test first.(recorded_lines) == [0, 0, 0, 0, 1]
        @test [l[2] for l in recorded_lines[1:4]] ≈ SELECTIVE_VALUES rtol = 1e-14
        if differentiate
            h = 1e-6
            for (line, label) in zip(recorded_lines, UNITS.unit)
                at(j, d) = recorded(UNITS.q .+ d .* (eachindex(UNITS.q) .== j), RECORD, label)
                @test line[3:end] ≈ [(at(j, h) - at(j, -h)) / 2h for j in eachindex(UNITS.q)] atol = 1e-6
            end
        end
        @test number.(lines[1:4]) ≈ PARTITION_VALUES rtol = 1e-14
        @test lines[5:8] == ["status 1", "status 3", "status 0", "status 1"]
        if differentiate
            for (k, line) in enumerate(lines[9:12])
                status, value, slope... = number.(Base.split(line))
                @test status == 0 && value ≈ PARTITION_VALUES[k]
                h = 1e-6
                central = map(eachindex(UNITS.q)) do j
                    at(d) = native_partition(UNITS.scale, UNITS.q .+ d .* (eachindex(UNITS.q) .== j), Base.tail(Base.tail(Tuple(UNITS)))..., UNITS.unit[k])
                    (at(h) - at(-h)) / 2h
                end
                @test slope ≈ central atol = 1e-7
            end
            status, value, moved... = number.(Base.split(lines[13]))
            expected = prepare(stepped; want = (:value, :moved))(UNITS..., 20)
            @test status == 0
            @test value ≈ expected[1]
            @test moved ≈ expected[2]
        else
            @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        end
    end
end

# A producer's body may also be one call of a function.
called(a, t) = a * t
@testset "C++ cells read through a producer of one call" begin
    kernel = kernel_from_expr(:(plain_call(x::Vector{Float64}, s::Float64, picks::Vector{Int}) = begin
        values = plate(x, Ref(s)) do a, t
            called(a, t)
        end
        entries = plate(picks) do p
            exp(values[p])
        end
        return entries
    end); mod = @__MODULE__)
    spec = plate_cell(kernel, :entries; index = :row, name = :selected)
    @test occursin("exp", string(cpp_source(spec; have = (:x, :s, :picks, :row), want = :selected, types = (; row = Int))))
end

@testset "C++ reads one row of a dotted call over array cells" begin
    names, (x, y, g) = keys(ARRAY_CELL_CALLS), ARRAY_CELL_INPUTS
    sources = [cpp_source(array_cell_selection(call); have = (:x, :y, :g, :row), want = :selected, types = (; row = Int), name)
               for (name, call) in pairs(ARRAY_CELL_CALLS)]
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "no C++ compiler"
    else
        lines = mktempdir() do dir
            calls = join(("std::printf(\"%.17g\\n\", (double)$name(V(x), V(y), V(g), row));" for name in names), "\n    ")
            write(joinpath(dir, "main.cpp"), """
                #include <cstdio>
                #include <vector>
                $(join(sources, "\n"))
                #define V(x) x.data(), (int64_t)x.size()
                int main() {
                  std::vector<double> x = $(braced(x)), y = $(braced(y));
                  std::vector<int64_t> g = $(braced(g));
                  for (int64_t row = 1; row <= 4; ++row) {
                    $calls
                  }
                }
                """)
            run(`$compiler -std=c++17 -O1 $(joinpath(dir, "main.cpp")) -o $(joinpath(dir, "main"))`)
            readlines(`$(joinpath(dir, "main"))`)
        end
        values = reshape(parse.(Float64, lines), length(names), 4)
        @testset "$name" for (k, name) in enumerate(names)
            @test values[k, :] ≈ array_cell_entries(ARRAY_CELL_CALLS[name]) rtol = 1e-14
        end
    end
end

# Native cells read such an array only at the positions that the function gives.
# C++ reads the whole array, whatever the index is, and gives the same values.
place(a, r, j) = a[2 * (r - 1) + j]
@testset "C++ cells find their indices with a function" begin
    have, want, types = (:x, :a, :rows, :picks, :row), :selected, (; row = Int)
    x, a, rows, picks = [0.1, 0.2, 0.3, 0.4], [2, 3, 1, 2], [1, 2], [2, 1]
    sources, expected = String[], Any[]
    for cell in (:(sum(field[place(a, r, j)] for j in 1:2; init = 0.0)),
                 :(sum(field[end - place(a, r, j)] for j in 1:2; init = 0.0)),
                 :(sum(field[length(field) - place(a, r, j)] for j in 1:2; init = 0.0)),
                 :(sum(sum(field[[place(a, r, j), 1]]) for j in 1:2; init = 0.0))),
        bindings in ((;), (; place)), locality in (:ignore, :error)

        source = :(found_index(x::Vector{Float64}, a::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
            field = x[1:4]
            values = plate(rows) do r
                $cell
            end
            entries = plate(picks) do p
                exp(values[p])
            end
            return entries
        end)
        kernel = kernel_from_expr(source; mod = @__MODULE__, bindings)
        spec = plate_cell(kernel, :entries; index = :row, name = :selected, locality)
        native = prepare(spec; have, want, bound = (; a, rows, picks))
        @test length(partition_footprint(native, x, 1).x) < 4
        push!(sources, cpp_source(spec; have, want, types, name = Symbol(:cell, length(sources) + 1)))
        append!(expected, [native(x, row) for row in 1:2])
    end
    # An array without a row form is still refused by name, as in native preparation.
    whole = kernel_from_expr(:(found_whole(x::Vector{Float64}, a::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
        field = cumsum(x)
        values = plate(rows) do r
            sum(field[place(a, r, j)] for j in 1:2; init = 0.0)
        end
        entries = plate(picks) do p
            exp(values[p])
        end
        return entries
    end); mod = @__MODULE__)
    @test_throws PartitionLocalityError cpp_source(
        plate_cell(whole, :entries; index = :row, name = :selected, locality = :error); have, want, types)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "no C++ compiler"
    else
        calls = join(("shown([&] { return cell$k(V(x), V(a), V(rows), V(picks), $row); });" for k in eachindex(sources) for row in 1:2), "\n  ")
        lines = mktempdir() do dir
            write(joinpath(dir, "main.cpp"), """
            #include <cstdio>
            #include <stdexcept>
            #include <vector>
            $(join(sources, "\n"))
            #define V(x) x.data(), (int64_t)x.size()
            template<class F> void shown(F f) {
              try { std::printf("%.17g\\n", (double)f()); }
              catch (const std::out_of_range&) { std::printf("outside\\n"); }
            }
            int main() {
              std::vector<double> x = $(braced(x));
              std::vector<int64_t> a = $(braced(a)), rows = $(braced(rows)), picks = $(braced(picks));
              $calls
              a[0] = 9;
              shown([&] { return cell1(V(x), V(a), V(rows), V(picks), 2); });
              shown([&] { return cell1(V(x), V(a), V(rows), V(picks), 1); });
            }
            """)
            run(`$compiler -std=c++17 -O1 $(joinpath(dir, "main.cpp")) -o $(joinpath(dir, "main"))`)
            readlines(`$(joinpath(dir, "main"))`)
        end
        @test parse.(Float64, lines[1:length(expected)]) ≈ expected rtol = 1e-14
        # Row 1 now reads past the array, and only position 2 picks it.
        @test lines[end-1] == "outside"
        @test parse(Float64, lines[end]) ≈ expected[1] rtol = 1e-14
    end
end
end
