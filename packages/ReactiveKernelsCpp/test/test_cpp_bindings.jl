module CppBindingsTests
# R `.Call` and WebAssembly/JavaScript bindings of portable C++ entries
# (src/cpp_entry.jl, src/cpp_bindings.jl) and the vendoring tools beside
# benchmark/cpp_export/export.py. Text checks always run. The compiled checks
# need their tools and are skipped without them:
# - R: an R package built from the emitted C++ by R itself (value entries),
#   installed, called, and checked in isolation by check_binary.py;
# - R gradient entries: `export.py` (RK_CPP_ENZYME_PLUGIN, RK_CPP_CBE, LLVM 21)
#   and `vendor.py` into a package registered through Rcpp;
# - WebAssembly: RK_WASI_SYSROOT (a wasi-sysroot), clang-21, wasm-ld and Node;
#   gradient entries also through RK_WASM_ENZYME_PLUGIN (else
#   RK_CPP_ENZYME_PLUGIN). Results are compared with native Julia.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, SHA
import Eigen_jll

@kernel cb_density(q::Vector{Float64}, w::Float64, n::Int64, on::Bool) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += w * q[i] * q[i]
        end
        on ? s - n * log(q[1]) : s
    end
end
@kernel cb_scan(x::Vector{Float64}, a::Float64) = begin
    ys = scan(x; init = 0.0) do carry, item
        next = a * carry + item
        (next, next)
    end
end
@kernel cb_mixed(v::Vector{Int64}, s::Int32, f::Vector{Float32}, b::Vector{Bool}, flag::Bool) = begin
    total = begin
        t = 0.0
        for i in 1:length(v)
            t += b[i] ? v[i] * s * 1.0 : f[i] * 1.0
        end
        flag ? t : -t
    end
end
@kernel cb_single(x::Vector{Float32}, c::Float32) = begin
    y = begin
        s = 0.0f0
        for i in 1:length(x)
            s += c * x[i] * x[i]
        end
        s
    end
end
@kernel cb_range(n::Int64) = begin
    indices = 2:n
end
@kernel cb_int32(a::Int32, b::Int32) = begin
    r = a + b
end
@kernel cb_sign(x::Float64) = begin
    positive = x > 0.0
end
@traceable cb_integer_sum(x) = sum(item for item in x)
@kernel cb_count(v::Vector{Int64}) = begin
    total = cb_integer_sum(v)
end
@kernel cb_uint64(x::Vector{UInt64}, offset::UInt64) = begin
    y = x .+ offset
end
@kernel cb_uint32(x::Vector{UInt32}, offset::UInt32) = begin
    y = x .+ offset
end
@kernel cb_int32s(x::Vector{Int32}, offset::Int32) = begin
    y = x .+ offset
end
# Inputs whose byte (strcmp) order differs from their argument order, through
# case, shared prefixes, digits and underscores: the R binding finds a named
# list's elements by binary search in that order. Each input is one decimal
# digit of the result, so any mismatch changes it.
@kernel cb_wide(zeta::Float64, Zeta::Float64, a::Float64, ab::Float64, aB::Float64, a_b::Float64,
                a1::Float64, A::Float64, b::Float64, ba::Float64, x::Float64, X2::Float64) = begin
    digits = ((((((((((zeta * 10 + Zeta) * 10 + a) * 10 + ab) * 10 + aB) * 10 + a_b) * 10 + a1) * 10 + A) * 10 + b) * 10 + ba) * 10 + x) * 10 + X2
end
@kernel cb_record(t::Tuple{Float64,Float64}) = begin
    y = t[1] * t[2]
end
@kernel cb_labels(g::Vector{String}) = n = length(sort(unique(g)))
# A record-ABI gradient entry: a data matrix times the active vector.
@kernel cb_basis(q::Vector{Float64}, basis::Matrix{Float64}, s::Float64) = begin
    lp = begin
        noise = basis * q
        t = 0.0
        for i in 1:length(noise)
            t += noise[i] * noise[i]
        end
        -0.5 * s * t
    end
end
# Record-ABI entries: tuples, named tuples, matrices and several WANTs.
include("fixtures/cpp_aggregate_kernels.jl")
include("fixtures/cpp_nested_outputs.jl")
@kernel cb_mask(a::Matrix{Float64}, b::Matrix{Bool}, t::Float64) = begin
    above = [x > t for x in a]
    flipped = [!x for x in b]
end

const NATIVE = Dict{Any,Any}()
native(spec, want, args...) = get!(() -> prepare(spec; want), NATIVE, (spec, want))(args...)

value_entries() = [
    cpp_entry(cb_density; want = :lp, name = :cb_density),
    cpp_entry(cb_scan; want = :ys, name = :cb_scan),
    cpp_entry(cb_mixed; want = :total, name = :cb_mixed),
    cpp_entry(cb_single; want = :y, name = :cb_single),
    cpp_entry(cb_range; want = :indices, name = :cb_range),
    cpp_entry(cb_int32; want = :r, name = :cb_int32),
    cpp_entry(cb_sign; want = :positive, name = :cb_sign),
    cpp_entry(cb_count; want = :total, name = :cb_count),
    cpp_entry(cb_uint64; want = :y, name = :cb_uint64),
    cpp_entry(cb_uint32; want = :y, name = :cb_uint32),
]
record_entries() = [
    cpp_entry(aggregate_transition; want = (:result, :score), name = :agg_transition),
    cpp_entry(aggregate_named; want = :result, name = :agg_named),
    cpp_entry(aggregate_matrix; want = :result, name = :agg_matrix),
    cpp_entry(cb_mask; want = (:above, :flipped), name = :cb_mask),
    nested_output_entries()...,
    cpp_entry(cb_labels; want = :n, name = :cb_labels),
]
gradient_entries() = [
    cpp_entry(cb_density; want = :lp, name = :cb_density, gradient = (:q, :w)),
    cpp_entry(cb_single; want = :y, name = :cb_single, gradient = (:x, :c)),
    cpp_entry(cb_basis; want = :lp, name = :cb_basis, gradient = (:q, :s)),
]

const EXPORT = joinpath(pkgdir(ReactiveKernels), "..", "..", "benchmark", "cpp_export")

# Parse an R/Node result line value: hex floats, integers, logicals, or text.
parse_value(s) = s == "TRUE" ? true : s == "FALSE" ? false : parse(Float64, s)
parse_values(s) = isempty(s) ? Float64[] : [parse_value(x) for x in split(s, ",")]

function run_logged(command, log)
    ok = success(pipeline(command; stdout = log, stderr = log))
    ok || error("command failed: $command\n" * read(log, String))
end

const R_HELPERS = raw"""
args <- commandArgs(trailingOnly = TRUE)
ns <- asNamespace(args[1])
call <- function(f, inputs) .Call(get(f, envir = ns), inputs)
show <- function(x) {
  if (is.logical(x)) return(paste(ifelse(x, "TRUE", "FALSE"), collapse = ","))
  paste(sprintf("%a", as.numeric(x)), collapse = ",")
}
out <- function(key, x) cat(key, "|", show(x), "|", class(x)[1], "\n", sep = "")
fails <- function(key, expr) cat(key, "|", tryCatch({ force(expr); "NO ERROR" },
  error = function(e) conditionMessage(e)), "\n", sep = "")
"""

const R_VALUE_CHECKS = raw"""
out("density", call("rk_r_cb_density", list(q = c(0.5, 1.5, 2.5), w = 2, n = 4L, on = TRUE)))
out("density_named", call("rk_r_cb_density", list(on = TRUE, extra = "ignored", n = 4, w = 2L, q = c(0.5, 1.5, 2.5))))
out("density_positional", call("rk_r_cb_density", list(c(0.5, 1.5, 2.5), 2, 4L, TRUE)))
out("density_integer_q", call("rk_r_cb_density", list(q = c(1L, 2L), w = 0.5, n = 3L, on = FALSE)))
out("density_off", call("rk_r_cb_density", list(q = c(0.5, 1.5, 2.5), w = 2, n = 4L, on = 0)))
fails("density_domain", call("rk_r_cb_density", list(q = c(-1, 1), w = 2, n = 4L, on = TRUE)))
fails("density_missing", call("rk_r_cb_density", list(q = 1, w = 2, on = TRUE)))
fails("density_inexact", call("rk_r_cb_density", list(q = 1, w = 2, n = 1.5, on = TRUE)))
fails("density_na_bool", call("rk_r_cb_density", list(q = 1, w = 2, n = 1L, on = NA)))
fails("density_bool_two", call("rk_r_cb_density", list(q = 1, w = 2, n = 1L, on = 2)))
fails("density_length", call("rk_r_cb_density", list(q = 1, w = c(2, 3), n = 1L, on = TRUE)))
fails("density_positional_count", call("rk_r_cb_density", list(1, 2)))
fails("density_not_list", call("rk_r_cb_density", c(q = 1)))
fails("density_character", call("rk_r_cb_density", list(q = "a", w = 2, n = 1L, on = TRUE)))
out("scan", call("rk_r_cb_scan", list(x = c(1, 2, 3), a = 0.5)))
out("scan_empty", call("rk_r_cb_scan", list(x = numeric(0), a = 0.5)))
out("mixed", call("rk_r_cb_mixed", list(v = c(1, 2, 3), s = 2L, f = c(0.25, 0.5, 0.75), b = c(TRUE, FALSE, TRUE), flag = FALSE)))
out("mixed_numeric_bool", call("rk_r_cb_mixed", list(v = 4L, s = -3, f = 0.1, b = 1, flag = TRUE)))
fails("mixed_bounds", call("rk_r_cb_mixed", list(v = c(1, 2, 3), s = 2L, f = c(0.25, 0.5, 0.75), b = TRUE, flag = FALSE)))
fails("mixed_int32", call("rk_r_cb_mixed", list(v = 1, s = 2^31, f = 1, b = TRUE, flag = FALSE)))
fails("mixed_int64_na", call("rk_r_cb_mixed", list(v = NA_integer_, s = 1L, f = 1, b = TRUE, flag = FALSE)))
out("single", call("rk_r_cb_single", list(x = c(0.5, 1.5), c = 3)))
out("range", call("rk_r_cb_range", list(n = 5L)))
out("range_empty", call("rk_r_cb_range", list(n = 1L)))
out("int32", call("rk_r_cb_int32", list(a = 3L, b = 4L)))
fails("int32_na", call("rk_r_cb_int32", list(a = 2147483647L, b = 1L)))
out("sign_negative", call("rk_r_cb_sign", list(x = -1)))
out("sign_positive", call("rk_r_cb_sign", list(x = 2)))
out("count", call("rk_r_cb_count", list(v = c(1, 2, 3))))
out("uint64", call("rk_r_cb_uint64", list(x = c(2^53, 2^63), offset = 0)))
out("uint32", call("rk_r_cb_uint32", list(x = c(2^32 - 1, 0), offset = 1)))
out("count_large_exact", call("rk_r_cb_count", list(v = c(2^53, 2))))
fails("uint64_negative", call("rk_r_cb_uint64", list(x = -1, offset = 0)))
fails("uint64_rounded", call("rk_r_cb_uint64", list(x = 2^53, offset = 1)))
fails("uint32_range", call("rk_r_cb_uint32", list(x = 2^32, offset = 0)))
out("density_duplicate", call("rk_r_cb_density", list(q = c(0.5, 1.5, 2.5), w = 2, n = 4L, on = TRUE, q = "ignored", w = "ignored")))
na <- list(1, q = c(0.5, 1.5, 2.5), w = 2, n = 4L, on = TRUE); names(na)[1] <- NA
out("density_na_name", call("rk_r_cb_density", na))
wide <- list(zeta = 1, Zeta = 2, a = 3, ab = 4, aB = 5, a_b = 6, a1 = 7, A = 8, b = 9, ba = 1, x = 2, X2 = 3)
out("wide", call("rk_r_cb_wide", wide))
out("wide_reversed", call("rk_r_cb_wide", rev(wide)))
out("wide_positional", call("rk_r_cb_wide", unname(wide)))
out("wide_extras", call("rk_r_cb_wide", c(list(a0 = 0, B = 0, "a b" = 0, zz = 0, `_` = 0), rev(wide))))
fails("wide_missing", call("rk_r_cb_wide", wide[names(wide) != "aB"]))
# The reader searches a list's names again only when they change: another
# order, an earlier duplicate of a name it has placed, a missing input (which
# leaves no match behind), and lists made while every allocation collects.
digits <- call("rk_r_cb_wide", wide)
reads <- function(...) all(vapply(list(...), function(x) identical(call("rk_r_cb_wide", x), digits), NA))
padded <- c(list(other = 0), wide)
twice <- c(list(zeta = 1), replace(wide, "zeta", 9))
unnamed_key <- wide; names(unnamed_key)[1] <- "other"
refused <- function() tryCatch(call("rk_r_cb_wide", unnamed_key), error = conditionMessage) == "cb_wide: missing input 'zeta'"
kept <- reads(wide, wide, rev(wide), wide, padded, twice, padded, unname(wide), wide) &&
  refused() && refused() && reads(wide)
gctorture(TRUE)
kept <- kept && reads(wide, rev(wide), twice) && refused() && reads(padded, wide)
gctorture(FALSE)
cat("wide_remembered|", kept, "\n", sep = "")
q <- c(0.5, 1.5, 2.5); before <- serialize(q, NULL)
call("rk_r_cb_density", list(q = q, w = 2, n = 4L, on = TRUE))
cat("inputs_unchanged|", identical(serialize(q, NULL), before), "\n", sep = "")
"""

# Record entries, after R_VALUE_CHECKS (which call cb_scan twice). The package
# counts evaluations in RK_CALLS_<entry>.
const R_RECORD_CHECKS = raw"""
calls <- function(f) as.integer(Sys.getenv(paste0("RK_CALLS_", f), "0"))
flag <- function(key, x) cat(key, "|", isTRUE(x), "\n", sep = "")
labels <- function(g) call("rk_r_cb_labels", list(g = g))
out("labels", labels(c("z", "", "\u00e9", "e\u0301", "\U0001f600", "z", "", "\u03b1")))
out("labels_empty", labels(character()))
out("labels_latin", labels(c("\u00e9", iconv("\u00e9", "UTF-8", "latin1"))))
fails("labels_type", labels(list("z")))
fails("labels_na", labels(c("z", NA_character_)))
bad <- "\xff"
Encoding(bad) <- "UTF-8"
fails("labels_invalid", labels(bad))
Encoding(bad) <- "bytes"
fails("labels_bytes", labels(bad))
outside <- rawToChar(as.raw(c(0xf4, 0x90, 0x80, 0x80)))
Encoding(outside) <- "UTF-8"
fails("labels_outside", labels(outside))
single <- call("rk_r_only_rows", list(n = 0))
mixed <- call("rk_r_prep", list(n = 3))
flag("prepared", identical(single, list(numeric())) &&
  identical(mixed, list(result = 3, rows = list(c(1,2,3)))))
out("consumed", call("rk_r_consume", list(rows = mixed$rows)))
groups <- lapply(list(c(2,3), c(4,1), c(4,2), c(1,0,1), numeric(), 0, rep(1, 20000)),
  function(w) list(call("rk_r_grouped", list(widths = w)), calls("grouped")))
cat("group_calls|", paste(sapply(groups, `[[`, 2), collapse = ","), "\n", sep = "")
for (i in seq_along(groups)) {
  g <- groups[[i]][[1]]
  stopifnot(length(g$rows) == g$count, all(vapply(g$rows, is.double, logical(1))))
  out(paste0("group_total", i), call("rk_r_consume", list(rows = g$rows)))
  if (i < 7) out(paste0("group_widths", i), lengths(g$rows))
}
records <- list(list(blocks = list(c(2,3), numeric()), matrix = matrix(c(1,2), 1, 2)),
                list(blocks = list(5), matrix = matrix(numeric(), 0, 3)))
packed <- call("rk_r_packed", list(x = records, y = c(4,5)))
flag("packed", identical(packed, list(records, c(4,5))) &&
  identical(call("rk_r_packed", packed), packed))
bank <- matrix(c(0, 1, 2, 3, 4, 5), 3, 2)
transition <- function(...) {
  inputs <- list(pair = list(3, c(1, 2, 3)), bank = bank, steps = 4L, active = TRUE, row = 1L, theta = 2)
  changes <- list(...)
  inputs[names(changes)] <- changes
  call("rk_r_agg_transition", inputs)
}
tr <- transition()
out("transition_state", tr$result[[1]][[1]])
out("transition_bank", tr$result[[1]][[2]])
out("transition_total", tr$result[[2]]$total)
out("transition_values", tr$result[[2]]$values)
out("transition_score", tr$score)
flag("transition_shape", identical(names(tr), c("result", "score")) && is.null(names(tr$result)) &&
  is.null(names(tr$result[[1]])) && identical(names(tr$result[[2]]), c("total", "values")) &&
  identical(dim(tr$result[[1]][[2]]), c(3L, 2L)))
tr2 <- call("rk_r_agg_transition", list(theta = 2, row = 1, active = 1, steps = 4, bank = tr$result[[1]][[2]],
  pair = list(item_2 = tr$result[[2]]$values, extra = "ignored", item_1 = tr$result[[1]][[1]])))
out("transition_again", tr2$result[[1]][[2]])
fails("transition_missing", transition(pair = list(item_1 = 3)))
fails("transition_count", transition(pair = list(3)))
fails("transition_not_list", transition(pair = c(3, 1)))
fails("transition_not_matrix", transition(bank = c(1, 2)))
fails("transition_domain", transition(theta = -1))
named <- call("rk_r_agg_named", list(x = list(flag = TRUE, small = -4L, value = 0.5)))
flag("named", identical(named, list(flag = TRUE, small = -4L, value = 0.5, empty = list())))
flag("named_again", identical(call("rk_r_agg_named", list(x = named)), named))
fails("named_missing", call("rk_r_agg_named", list(x = list(flag = TRUE, value = 0.5))))
mask <- call("rk_r_cb_mask", list(a = matrix(c(1, 5, 2, 6), 2, 2), b = matrix(c(TRUE, FALSE, FALSE, TRUE), 2, 2), t = 1.5))
out("mask_above", mask$above)
out("mask_flipped", mask$flipped)
flag("mask_shape", identical(names(mask), c("above", "flipped")) && identical(dim(mask$flipped), c(2L, 2L)))
sizes <- list(c(2, 3), c(2, 3), c(1, 2), c(3, 3), c(0, 3), c(0, 3))
m <- lapply(sizes, function(d) list(call("rk_r_agg_matrix", list(rows = d[1], cols = d[2], theta = 0.5)), calls("agg_matrix")))
cat("matrix_calls|", paste(sapply(m, `[[`, 2), collapse = ","), "\n", sep = "")
out("matrix_small", m[[3]][[1]])
out("matrix_large", m[[4]][[1]])
cat("matrix_dims|", paste(sapply(m, function(r) paste(dim(r[[1]]), collapse = "x")), collapse = ","), "\n", sep = "")
before <- calls("cb_scan")
s <- lapply(list(c(1, 2, 3), c(1, 2, 3), c(1, 2), numeric(0), c(1, 2, 3, 4)),
  function(x) list(call("rk_r_cb_scan", list(x = x, a = 0.5)), calls("cb_scan") - before))
cat("scan_calls|", paste(sapply(s, `[[`, 2), collapse = ","), "\n", sep = "")
out("scan_shrunk", s[[3]][[1]])
out("scan_grown", s[[5]][[1]])
"""

const R_GRADIENT_CHECKS = raw"""
show_gradient <- function(key, r) {
  stopifnot(identical(names(r), c("value", "gradient")))
  out(paste0(key, "_value"), r$value)
  for (port in names(r$gradient)) out(paste0(key, "_d", port), r$gradient[[port]])
}
f <- function(name) get(paste0(".rk_", name), envir = ns)
out("density", f("cb_density")(list(q = c(0.5, 1.5, 2.5), w = 2, n = 4L, on = TRUE)))
show_gradient("density", f("cb_density_gradient")(list(q = c(0.5, 1.5, 2.5), w = 2, n = 4L, on = TRUE)))
show_gradient("density_empty", f("cb_density_gradient")(list(q = numeric(0), w = 2, n = 4L, on = FALSE)))
fails("density_domain", f("cb_density_gradient")(list(q = c(-1, 1), w = 2, n = 4L, on = TRUE)))
show_gradient("single", f("cb_single_gradient")(list(x = c(0.5, 1.5), c = 3)))
basis <- matrix(c(0.5, 1.5, -2, 0.1, -1, 0.25, 1, 0.2, 2, -0.5, 0.75, 0.3), 4, 3)
out("basis", f("cb_basis")(list(q = c(0.3, -1.2, 0.8), basis = basis, s = 1.5)))
show_gradient("basis", f("cb_basis_gradient")(list(q = c(0.3, -1.2, 0.8), basis = basis, s = 1.5)))
fails("basis_shape", f("cb_basis_gradient")(list(q = c(1, 2), basis = basis, s = 1)))
"""

# Lines `key|value|class` or `key|message` from an R or Node check.
function results(text)
    table = Dict{String,Vector{String}}()
    for line in split(chomp(text), "\n")
        parts = split(line, "|")
        table[parts[1]] = parts[2:end]
    end
    table
end
number(table, key) = only(parse_values(table[key][1]))
numbers(table, key) = parse_values(table[key][1])

# The record checks shared by R and Node, against native Julia. Booleans and
# hex floats print alike; structure checks print TRUE or FALSE.
function record_checks(t, host)
    @testset "$host record bindings" begin
        @test number(t, "labels") == native(cb_labels, :n, ["z", "", "é", "e\u0301", "😀", "z", "", "α"])
        @test number(t, "labels_empty") == 0
        @test t["prepared"][1] == "TRUE"
        @test number(t, "consumed") == native(read_rows, :total, [Int64[1, 2, 3]])
        @test t["packed"][1] == "TRUE"
        # Cumulative counts: every call evaluates its entry once, whether the
        # packed data or the descriptor table grow, shrink or stay.
        @test t["group_calls"][1] == "1,2,3,4,5,6,7"
        cases = ([2,3], [4,1], [4,2], [1,0,1], Int[], [0], fill(1, 20000))
        for (i, widths) in enumerate(cases)
            _, rows = native(grouped_rows, (:count, :rows), widths)
            @test number(t, "group_total$i") == native(read_rows, :total, rows)
            i < 7 && @test numbers(t, "group_widths$i") == length.(rows)
        end
        bank = [0.0 3.0; 1.0 4.0; 2.0 5.0]
        (state, (total, values)), score = native(aggregate_transition, (:result, :score), (3.0, [1.0, 2.0, 3.0]), bank, 4, true, 1, 2.0)
        @test number(t, "transition_state") == state[1]
        @test numbers(t, "transition_bank") == vec(state[2])
        @test number(t, "transition_total") == total && numbers(t, "transition_values") == values
        @test number(t, "transition_score") == score
        @test t["transition_shape"][1] == "TRUE"
        again = native(aggregate_transition, (:result, :score), (state[1], values), state[2], 4, true, 1, 2.0)
        @test numbers(t, "transition_again") == vec(again[1][1][2])
        @test t["transition_missing"][1] == "agg_transition: missing input 'pair.item_2'"
        @test t["transition_domain"][1] == "RK entry 'agg_transition' failed with status 4 (domain)"
        @test t["named"][1] == "TRUE" && t["named_again"][1] == "TRUE"
        @test t["named_missing"][1] == "agg_named: missing input 'x.small'"
        above, flipped = native(cb_mask, (:above, :flipped), [1.0 2.0; 5.0 6.0], [true false; false true], 1.5)
        @test parse_values(t["mask_above"][1]) == vec(above) && parse_values(t["mask_flipped"][1]) == vec(flipped)
        @test t["matrix_calls"][1] == "1,2,3,4,5,6"
        @test t["scan_calls"][1] == "1,2,3,4,5"
        @test t["matrix_dims"][1] == "2x3,2x3,1x2,3x3,0x3,0x3"
        @test numbers(t, "matrix_small") == vec(native(aggregate_matrix, :result, 1, 2, 0.5))
        @test numbers(t, "matrix_large") == vec(native(aggregate_matrix, :result, 3, 3, 0.5))
        @test numbers(t, "scan_shrunk") ≈ native(cb_scan, :ys, [1.0, 2.0], 0.5) rtol = 1e-15
        @test numbers(t, "scan_grown") ≈ native(cb_scan, :ys, [1.0, 2.0, 3.0, 4.0], 0.5) rtol = 1e-15
    end
end

# The record-ABI gradient binding of `cb_basis`, against the closed forms.
const BASIS = [0.5 -1.0 2.0; 1.5 0.25 -0.5; -2.0 1.0 0.75; 0.1 0.2 0.3]
function check_basis(t, number, numbers)
    q, s = [0.3, -1.2, 0.8], 1.5
    @test number(t, "basis") ≈ native(cb_basis, :lp, q, BASIS, s) rtol = 1e-14
    @test number(t, "basis_value") == number(t, "basis")
    @test numbers(t, "basis_dq") ≈ -s .* (BASIS' * (BASIS * q)) rtol = 1e-13
    @test number(t, "basis_ds") ≈ -0.5 * sum(abs2, BASIS * q) rtol = 1e-14
    @test t["basis_shape"][1] == "RK entry 'cb_basis_gradient' failed with status 1 (input shape)"
end

@testset "cpp_source bindings" begin
    values = value_entries()
    records = record_entries()
    gradients = gradient_entries()
    e = gradients[1]
    @test e isa CppEntry && e.name === :cb_density
    @test e.source == cpp_source(cb_density; want = :lp, name = :cb_density, runtime = :portable, gradient = (:q, :w))
    @test values[1].source == cpp_source(cb_density; want = :lp, name = :cb_density, runtime = :portable)
    @test cpp_header(e) == cpp_header(e.source)
    @test occursin("int cb_density(const double* rk_q_data, int64_t rk_q_size, double rk_w, int64_t rk_n, bool rk_on, double* rk_result_data);", cpp_header(e))
    @test sprint(show, e) == "CppEntry(:cb_density, 4 inputs, gradient = (q, w))"

    r = cpp_r_bindings(gradients)
    @test occursin("SEXP rk_r_cb_density(SEXP inputs) {", r)
    @test occursin("SEXP rk_r_cb_density_gradient(SEXP inputs) {", r)
    @test occursin(cpp_header(e), r)
    @test count("#ifndef RK_R_BINDINGS_RUNTIME_H", r) == 1
    # The source defines only the static functions its bindings call, directly
    # or through another: an unused one draws -Wunused-function under -Wall,
    # which R CMD check reports. Each runtime helper has a guard of its own.
    for bindings in (r, cpp_r_bindings(values), cpp_r_bindings(records))
        helpers = [m[1] for m in eachmatch(r"^static [^(]*?\b(rk_r_\w+)\("m, bindings)]
        @test !isempty(helpers)
        @test all(h -> count(Regex("\\b$h\\("), bindings) >= 2, helpers)
    end
    @test !occursin("rk_r_from_int32(", cpp_r_bindings(values[1]))
    @test occursin("#ifndef RK_R_DOUBLE_ELEMENT_DEFINED\n#define RK_R_DOUBLE_ELEMENT_DEFINED\n" *
        "static double rk_r_double_element(", r)
    @test cpp_r_bindings(cb_scan; want = :ys, name = :cb_scan) == cpp_r_bindings(values[2])
    # The reader looks up every input in one pass over a named list: its key
    # table in strcmp (byte) order, uppercase first and '1' < 'B' < '_' < 'b'.
    wide = cpp_r_bindings(cpp_entry(cb_wide; want = :digits, name = :cb_wide))
    @test occursin("    static const int rk_in_order[] = {7, 11, 1, 2, 6, 4, 5, 3, 8, 9, 10, 0};\n" *
        "    static SEXP rk_in_seen = NULL;\n    static R_xlen_t rk_in_at[12];\n    SEXP rk_in[12];\n" *
        "    rk_r_inputs(inputs, 12, rk_in_keys, rk_in_order, &rk_in_seen, rk_in_at, rk_in, NULL, \"cb_wide\");\n" *
        "    a->rk_0 = rk_r_double(rk_in[0], \"zeta\", \"cb_wide\");", wide)
    # A nested record's fields, the same way, inside its port's lookup.
    @test occursin("        rk_r_inputs(rk_in[0], 2, rk_f4_keys, rk_f4_order, &rk_f4_seen, rk_f4_at, rk_f4, \"pair\", \"agg_transition\");",
        cpp_r_bindings(records[1]))
    registration = cpp_r_registration(gradients; package = "rk.test")
    @test occursin("void R_init_rk_test(DllInfo *dll) {", registration)
    @test occursin("{\"rk_r_cb_single_gradient\", (DL_FUNC) &rk_r_cb_single_gradient, 1},", registration)
    rcpp = cpp_r_registration(gradients; package = "rktest", rcpp = true)
    @test occursin("// [[Rcpp::export(name = \".rk_cb_density_gradient\")]]\nSEXP rk_rcpp_cb_density_gradient(SEXP inputs) {\n" *
        "    return Rcpp::unwindProtect([&] { return rk_r_cb_density_gradient(inputs); });\n}", rcpp)
    wasm = cpp_wasm_bindings(gradients)
    @test occursin("__attribute__((export_name(\"cb_density_gradient\"))) int rk_wasm_cb_density_gradient(const double* rk_q_data, int64_t rk_q_size, double rk_w, int64_t rk_n, bool rk_on, double* rk_result_data, double* rk_q_gradient, double* rk_w_gradient) {", wasm.c)
    @test occursin("[\"cb_density\"]: { inputs: [[\"q\", \"f64\", true], [\"w\", \"f64\", false], [\"n\", \"i64\", false], [\"on\", \"bool\", false]], result: \"f64\", vector: false, gradient: [\"q\", \"w\"] },", wasm.js)
    @test cpp_wasm_bindings(cb_range; want = :indices, name = :cb_range).js == cpp_wasm_bindings(values[5]).js

    record = cpp_entry(cb_record; want = :y, name = :cb_record)
    @test record.record.have == [:t] && record.record.want == [:y]
    @test sprint(show, record) == "CppEntry(:cb_record, record ABI)"
    @test record.source == cpp_source(cb_record; want = :y, name = :cb_record, runtime = :portable)
    r = cpp_r_bindings(record)
    @test occursin(cpp_header(record), r) && occursin("SEXP rk_r_cb_record(SEXP inputs) {", r)
    @test occursin("{\"rk_r_cb_record\", (DL_FUNC) &rk_r_cb_record, 1},", cpp_r_registration(record; package = "rktest"))
    wasm = cpp_wasm_bindings([values[1], record])
    @test occursin("__attribute__((export_name(\"cb_record\"))) int rk_wasm_cb_record(const cb_record_inputs *inputs, " *
        "cb_record_outputs *outputs) {\n  return cb_record_ws(rk_wasm_cb_record_workspace(), inputs, outputs);\n}", wasm.c)
    @test occursin("_Static_assert(offsetof(cb_record_inputs, rk_t.item_2) == 8, ", wasm.c)
    # The table addresses wasm32 offsets: a 4-byte data pointer padded to 8.
    @test occursin("[\"cb_record\"]: { record: { inputs: { tuple: false, fields: [[\"t\", { tuple: true, fields: " *
        "[[\"item_1\", { kind: \"f64\", at: 0 }], [\"item_2\", { kind: \"f64\", at: 8 }]] }]] }, " *
        "outputs: { tuple: false, fields: [[\"y\", { kind: \"f64\", at: 0 }]] }, sizes: [16, 8] }, gradient: [] },", wasm.js)
    named = cpp_wasm_bindings(record_entries()[2]).js
    @test occursin("[\"x\", { tuple: false, fields: [[\"flag\", { kind: \"bool\", at: 0 }], " *
        "[\"small\", { kind: \"i32\", at: 4 }], [\"value\", { kind: \"f32\", at: 8 }]] }]", named)
    @test occursin("[\"empty\", { tuple: true, fields: [] }]", named)
    @test occursin("{ kind: \"f64\", at: 0, dims: 2 }", cpp_wasm_bindings(record_entries()[3]).js)
    # A record entry's gradient binding takes the same input record.
    rb = cpp_r_bindings(gradients[3])
    @test occursin("SEXP rk_r_cb_basis_gradient(SEXP inputs) {\n    int protections = 0;\n    cb_basis_inputs a;\n" *
        "    memset(&a, 0, sizeof a);\n    rk_r_cb_basis_read(inputs, &a, &protections);", rb)
    @test occursin("    rk_r_status(cb_basis_gradient_ws(rk_r_cb_basis_workspace(), &a, &value, d0, &d1), \"cb_basis_gradient\");", rb)
    @test occursin("{\"rk_r_cb_basis_gradient\", (DL_FUNC) &rk_r_cb_basis_gradient, 1},",
        cpp_r_registration(gradients[3]; package = "rktest"))
    wb = cpp_wasm_bindings(gradients[3])
    @test occursin("__attribute__((export_name(\"cb_basis_gradient\"))) int rk_wasm_cb_basis_gradient(const cb_basis_inputs *inputs, " *
        "double* value, double* rk_q_gradient, double* rk_s_gradient) {\n  return cb_basis_gradient_ws(rk_wasm_cb_basis_workspace(), inputs, value, rk_q_gradient, rk_s_gradient);\n}", wb.c)
    @test occursin("sizes: [48, 8] }, gradient: [\"q\", \"s\"] },", wb.js)
    @test_throws ArgumentError cpp_r_bindings([values[1], gradients[1]])
    # Generated symbols must remain distinct in C and the JS export table.
    @test_throws ArgumentError cpp_wasm_bindings([gradients[1],
        cpp_entry(cb_sign; want = :positive, name = :cb_density_gradient)])
    @test_throws ArgumentError cpp_wasm_bindings([values[2], cpp_entry(cb_sign; want = :positive, name = :cb_scan_hold)])
    # Only an entry with array results is evaluated and copied out in two steps.
    shim = cpp_wasm_bindings([values[1], values[2], records[3]]).c
    @test [m[1] for m in eachmatch(r"export_name\(\"(\w+_(?:hold|take))\"\)", shim)] ==
        ["cb_scan_hold", "cb_scan_take", "agg_matrix_hold", "agg_matrix_take"]
    @test occursin("int rk_wasm_cb_scan_hold(const double* rk_x_data, int64_t rk_x_size, double rk_a, int64_t* rk_result_length) {\n" *
        "  return cb_scan_hold(rk_wasm_cb_scan_workspace(), rk_x_data, rk_x_size, rk_a, rk_result_length);\n}", shim)
    @test_throws ArgumentError cpp_r_bindings(CppEntry[])
    @test_throws ArgumentError cpp_r_registration(values; package = "1bad")

    # The vendoring tool refuses an export whose files differ from its manifest.
    python = Sys.which("python3")
    if python !== nothing
        mktempdir() do dir
            dir = realpath(dir)  # as vendor.py resolves EXPORT_DIR
            export_dir, package = joinpath(dir, "export"), joinpath(dir, "pkg")
            mkpath(export_dir); mkpath(package)
            write(joinpath(package, "DESCRIPTION"), "Package: rkvendortest\nVersion: 0.0.1\n")
            write(joinpath(export_dir, "kernel.c"), "/* RK_CPP_THIRD_PARTY_NOTICE x */\nint f(void) { return 0; }\n")
            write(joinpath(export_dir, "kernel.h"), "int f(void);\n")
            digest(path) = bytes2hex(open(sha256, path))
            # The host paths an `export.py` manifest records, below this directory.
            manifest(artifacts) = write(joinpath(export_dir, "manifest.json"), """{"input": "$dir/model/m.cpp",
                "input_sha256": "i", "enzyme_plugin": "$dir/plugin/LLVMEnzyme-21.so", "enzyme_plugin_sha256": "e",
                "versions": {"clang": "clang version 21\\nInstalledDir: $dir/llvm/bin\\n"},
                "tool_binaries": {"clang": {"program": "$dir/bin/clang++-21", "path": "$dir/llvm/bin/clang", "sha256": "c"}},
                "commands": [["$dir/bin/clang++-21", "-isystem", "$dir/BH/include", "$dir/model/m.cpp",
                    "-o", "$export_dir/kernel.c"], ["$dir/llvm/bin/opt", "-load-pass-plugin=$dir/plugin/LLVMEnzyme-21.so"]],
                "artifacts": {$artifacts}}""")
            manifest("\"kernel.c\": \"$(digest(joinpath(export_dir, "kernel.c")))\", \"kernel.h\": \"0\"")
            vendor = `$python $(joinpath(EXPORT, "vendor.py")) $export_dir $package --package rkvendortest`
            log = joinpath(dir, "vendor.log")
            @test !success(pipeline(vendor; stdout = log, stderr = log))
            @test occursin("kernel.h differs from the export manifest", read(log, String))
            manifest(join(("\"$f\": \"$(digest(joinpath(export_dir, f)))\"" for f in ("kernel.c", "kernel.h")), ", "))
            # A host path no root covers (an `export.py --isystem` directory) is
            # not shipped: the refusal names it, and `--root` names its root.
            @test !success(pipeline(vendor; stdout = log, stderr = log))
            @test occursin("no root covers", read(log, String))
            @test occursin("$dir/BH/include", read(log, String))
            @test !success(pipeline(`$vendor --root 1BH=$dir/BH`; stdout = log, stderr = log))
            @test occursin("--root takes a new NAME=ABSOLUTE_PATH", read(log, String))
            vendor = `$vendor --root BH=$dir/BH`
            run_logged(vendor, log)
            @test read(joinpath(package, "src", "rk_kernel.c")) == read(joinpath(export_dir, "kernel.c"))
            @test read(joinpath(package, "inst", "rk", "NOTICE"), String) == "/* RK_CPP_THIRD_PARTY_NOTICE x */\n"
            @test isfile(joinpath(package, "inst", "rk", "licences", "ReactiveKernels-LICENSE.txt"))
            shipped = read(joinpath(package, "inst", "rk", "manifest.json"), String)
            provenance = read(joinpath(package, "inst", "rk", "provenance.json"), String)
            @test !occursin(dir, shipped) && !occursin(dir, provenance)
            # A tool's program (here a link) and its binary have roots of their own.
            for written in ("\"\${clang_dir}/clang++-21\"", "\"\${clang_binary_dir}/clang\"", "\"\${BH}/include\"",
                    "\"\${input_dir}/m.cpp\"", "\"\${export}/kernel.c\"",
                    "\"-load-pass-plugin=\${enzyme_plugin_dir}/LLVMEnzyme-21.so\"",
                    "\"\${clang_binary_dir}/opt\"", "InstalledDir: \${clang_binary_dir}\\n")
                @test occursin(written, shipped)
            end
            @test occursin("InstalledDir: \${clang_binary_dir}\\n", provenance)
            # The provenance keeps the digest of the export's own manifest.
            @test occursin(digest(joinpath(export_dir, "manifest.json")), provenance)
            run_logged(`$vendor --verify-against $(joinpath(package, "inst", "rk", "provenance.json"))`, log)
            @test occursin("VENDOR_VERIFY_PASS", read(log, String))
            # Producer tools may move; the tool bytes and vendored C may not.
            m = joinpath(export_dir, "manifest.json")
            write(m, replace(read(m, String), "$dir/llvm/bin" => "$dir/relocated/llvm-21/bin"))
            run_logged(`$vendor --verify-against $(joinpath(package, "inst", "rk", "provenance.json"))`, log)
            @test occursin("VENDOR_VERIFY_PASS", read(log, String))
            write(joinpath(export_dir, "kernel.h"), "int f(void); /* changed */\n")
            manifest(join(("\"$f\": \"$(digest(joinpath(export_dir, f)))\"" for f in ("kernel.c", "kernel.h")), ", "))
            @test !success(pipeline(`$vendor --verify-against $(joinpath(package, "inst", "rk", "provenance.json"))`; stdout = log, stderr = log))
            @test occursin("regeneration differs in files", read(log, String))

            git = Sys.which("git")
            if git !== nothing
                # Record real tracked bytes, then consume the inventory from a
                # source copy without its Git metadata, as on a build host.
                root = joinpath(dir, "tools")
                scripts = joinpath(root, "benchmark", "cpp_export")
                mkpath(scripts)
                core = mkpath(joinpath(root, "packages", "ReactiveKernels"))
                write(joinpath(core, "Project.toml"), "name = \"ReactiveKernels\"\nversion = \"0.0.1\"\n")
                cp(joinpath(pkgdir(ReactiveKernels), "..", "..", "LICENSE"), joinpath(root, "LICENSE"))
                for file in ("export.py", "vendor.py", "tool_inventory.py")
                    cp(joinpath(EXPORT, file), joinpath(scripts, file))
                end
                run_logged(`$git -C $root init`, log)
                run_logged(`$git -C $root add .`, log)
                run_logged(`$git -C $root -c user.name=RK -c user.email=rk@example.invalid -c commit.gpgsign=false commit -m fixture`, log)
                inventory = joinpath(dir, "inventory.toml")
                inventory_cmd = `$python $(joinpath(scripts, "tool_inventory.py")) $root $inventory`
                run_logged(inventory_cmd, log)
                mv(joinpath(root, ".git"), joinpath(dir, "git-metadata"))
                inventoried = `$python $(joinpath(scripts, "vendor.py")) $export_dir $package --package rkvendortest --root BH=$dir/BH --tool-inventory $inventory`
                run_logged(inventoried, log)
                open(io -> write(io, "\n# changed tool\n"), joinpath(scripts, "export.py"), "a")
                @test !success(pipeline(inventoried; stdout = log, stderr = log))
                @test occursin("export.py differs from the tool inventory", read(log, String))
                mv(joinpath(dir, "git-metadata"), joinpath(root, ".git"))
                @test !success(pipeline(inventory_cmd; stdout = log, stderr = log))
                @test occursin("tool checkout must be clean", read(log, String))
            end
        end
    end

    # `export.py`'s artifacts name none of the directories it is given: an export
    # elsewhere, with its input and --isystem directory elsewhere too, writes the
    # same bytes, and verifies against the first one's vendored provenance.
    let (; clang, opt, plugin) = cpp_library_tools(), cbe = get(ENV, "RK_CPP_CBE", "")
        if any(isnothing, (clang, opt, plugin)) || isempty(cbe) || python === nothing
            @test_skip "the export relocation check needs RK_CPP_ENZYME_PLUGIN, RK_CPP_CBE, python3 and LLVM 21"
        else
            mktempdir() do dir
                dir = realpath(dir)
                # (input directory, --isystem directory, export directory). The
                # first nests the export in the input's directory, as a package
                # regeneration into a fresh directory does.
                layouts = [(joinpath(dir, "a"), joinpath(dir, "a", "include"), joinpath(dir, "a", "export")),
                    (joinpath(dir, "b", "model"), joinpath(dir, "headers", "include"), joinpath(dir, "out", "export"))]
                log = joinpath(dir, "export.log")
                for (input, headers, export_dir) in layouts
                    mkpath(input); mkpath(headers)
                    # A header's __FILE__ is the path clang found it at.
                    write(joinpath(headers, "rk_probe.h"), "inline const char *rk_probe_where() { return __FILE__; }\n")
                    write(joinpath(input, "unit.cpp"), "#include <rk_probe.h>\n" * gradients[1].source *
                        "\nextern \"C\" const char *rk_probe(void) { return rk_probe_where(); }\n")
                    run_logged(`$python $(joinpath(EXPORT, "export.py")) $(joinpath(input, "unit.cpp")) $export_dir --clang $clang --opt $opt --enzyme $plugin --cbe $cbe --isystem $headers`, log)
                end
                first_export, second_export = last.(layouts)
                for artifact in ("translation-unit.ii", "primal.ll", "enzyme.ll", "optimized.ll", "kernel.c", "kernel.h")
                    bytes = read(joinpath(first_export, artifact))
                    @test bytes == read(joinpath(second_export, artifact))
                    @test !occursin(dir, String(bytes))
                end
                @test occursin("\"rk-isystem-1/rk_probe.h\"", read(joinpath(first_export, "kernel.c"), String))
                package = joinpath(dir, "pkg")
                mkpath(package)
                write(joinpath(package, "DESCRIPTION"), "Package: rkrelocated\nVersion: 0.0.1\n")
                vendor((_, headers, export_dir)) =
                    `$python $(joinpath(EXPORT, "vendor.py")) $export_dir $package --package rkrelocated --root INC=$headers`
                run_logged(vendor(layouts[1]), log)
                run_logged(`$(vendor(layouts[2])) --verify-against $(joinpath(package, "inst", "rk", "provenance.json"))`, log)
                @test occursin("VENDOR_VERIFY_PASS", read(log, String))
            end
        end
    end

    R = Sys.which("R")
    if R === nothing
        @test_skip "R bindings need R"
    else
        # Preserve R's default user library as well as explicitly configured
        # libraries when selecting the scratch installation.
        r_libraries = split(read(`Rscript --vanilla -e "cat(.libPaths(), sep='\n')"`, String), '\n'; keepempty = false)
        r_library_path(library) = join([library; r_libraries], Sys.iswindows() ? ';' : ':')
        # Under CRAN's -Wall -pedantic, R's own compiler compiles the bindings
        # without a warning (R's headers are system headers here), also two
        # sources whose runtimes differ in one translation unit.
        r_cc = split(strip(read(`R CMD config CC`, String)))
        r_include = read(`Rscript --vanilla -e "cat(R.home('include'))"`, String)
        mktempdir() do dir
            sources = (cpp_r_bindings(values), cpp_r_bindings(records), cpp_r_bindings(gradients),
                cpp_r_bindings(values[1]) * cpp_r_bindings(records))
            for (k, source) in enumerate(sources)
                file, log = joinpath(dir, "bindings$k.c"), joinpath(dir, "bindings$k.log")
                write(file, source)
                compiled = success(pipeline(`$r_cc -isystem $r_include -O2 -Wall -pedantic -Werror -c $file -o $file.o`;
                    stdout = log, stderr = log))
                compiled || print(read(log, String))
                @test compiled
            end
        end
        mktempdir() do dir
            package, library = joinpath(dir, "rkbindvalue"), joinpath(dir, "library")
            mkpath(joinpath(package, "src")); mkpath(library)
            write(joinpath(package, "DESCRIPTION"),
                "Package: rkbindvalue\nVersion: 0.0.1\nTitle: Test\nDescription: Test.\nLicense: MIT\nAuthor: RK\nMaintainer: RK <rk@example.invalid>\n")
            write(joinpath(package, "NAMESPACE"), "useDynLib(rkbindvalue, .registration = TRUE)\n")
            write(joinpath(package, "src", "Makevars"), "CXX_STD = CXX17\nPKG_CXXFLAGS = -fno-exceptions\n")
            bound = [values; records; cpp_entry(cb_wide; want = :digits, name = :cb_wide)]
            # Selected entries are renamed and called through counters: the
            # bindings evaluate them through `name_hold`.
            counted = [bound[findfirst(e -> e.name === f, bound)] for f in (:agg_matrix, :cb_scan, :grouped)]
            write(joinpath(package, "src", "kernels.cpp"), join("#define $(e.name)_hold $(e.name)_impl\n" for e in counted) *
                join(getfield.(bound, :source), "\n"))
            write(joinpath(package, "src", "counting.c"), "#define _POSIX_C_SOURCE 200809L\n#include <stdio.h>\n#include <stdlib.h>\n" *
                join(cpp_header.(counted)) * raw"""
                int agg_matrix_impl(rk_cpp_workspace *, const agg_matrix_inputs *, agg_matrix_outputs *);
                int grouped_impl(rk_cpp_workspace *, const grouped_inputs *, grouped_outputs *);
                int cb_scan_impl(rk_cpp_workspace *, const double *, int64_t, double, int64_t *);
                static void count(const char *name) {
                    char key[64], value[32];
                    snprintf(key, sizeof key, "RK_CALLS_%s", name);
                    const char *old = getenv(key);
                    snprintf(value, sizeof value, "%d", (old ? atoi(old) : 0) + 1);
                    setenv(key, value, 1);
                }
                int agg_matrix_hold(rk_cpp_workspace *w, const agg_matrix_inputs *a, agg_matrix_outputs *b) {
                    count("agg_matrix");
                    return agg_matrix_impl(w, a, b);
                }
                int grouped_hold(rk_cpp_workspace *w, const grouped_inputs *a, grouped_outputs *b) {
                    count("grouped");
                    return grouped_impl(w, a, b);
                }
                int cb_scan_hold(rk_cpp_workspace *w, const double *x, int64_t n, double a, int64_t *length) {
                    count("cb_scan");
                    return cb_scan_impl(w, x, n, a, length);
                }
                """)
            write(joinpath(package, "src", "bindings.c"), cpp_r_bindings(bound))
            write(joinpath(package, "src", "registration.c"), cpp_r_registration(bound; package = "rkbindvalue"))
            log = joinpath(dir, "install.log")
            run_logged(Cmd(`$R CMD INSTALL --build --library=$library $package`; dir), log)
            script = joinpath(dir, "check.R")
            write(script, R_HELPERS * R_VALUE_CHECKS * R_RECORD_CHECKS)
            text = withenv("R_LIBS_USER" => r_library_path(library)) do
                read(`Rscript --vanilla $script rkbindvalue`, String)
            end
            t = results(text)
            record_checks(t, "R")
            @test number(t, "labels_latin") == 1
            @test occursin("character vector", t["labels_type"][1])
            @test occursin("non-missing text", t["labels_na"][1])
            @test occursin("non-missing text", t["labels_bytes"][1])
            @test occursin("UTF-8", t["labels_invalid"][1])
            @test occursin("UTF-8", t["labels_outside"][1])
            @test t["transition_count"][1] == "agg_transition: an unnamed list for input 'pair' holds its 2 fields in order, not 1"
            @test t["transition_not_list"][1] == "agg_transition: input 'pair' must be a list"
            @test t["transition_not_matrix"][1] == "agg_transition: input 'bank' must be a matrix"
            q = [0.5, 1.5, 2.5]
            expected = native(cb_density, :lp, q, 2.0, 4, true)
            @test number(t, "density") ≈ expected rtol = 1e-14
            @test t["density"][2] == "numeric"
            @test number(t, "density_named") == number(t, "density") == number(t, "density_positional")
            # A named list's first element of each name is read; NA names are skipped.
            @test number(t, "density_duplicate") == number(t, "density_na_name") == number(t, "density")
            @test number(t, "wide") == native(cb_wide, :digits, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0, 2.0, 3.0) == 123456789123
            @test number(t, "wide_reversed") == number(t, "wide_positional") == number(t, "wide_extras") == number(t, "wide")
            @test t["wide_missing"][1] == "cb_wide: missing input 'aB'"
            @test t["wide_remembered"][1] == "TRUE"
            @test number(t, "density_integer_q") ≈ native(cb_density, :lp, [1.0, 2.0], 0.5, 3, false) rtol = 1e-14
            @test number(t, "density_off") ≈ native(cb_density, :lp, q, 2.0, 4, false) rtol = 1e-14
            @test t["density_domain"][1] == "RK entry 'cb_density' failed with status 4 (domain)"
            @test t["density_missing"][1] == "cb_density: missing input 'n'"
            @test t["density_inexact"][1] == "cb_density: input 'n' must hold integers representable as Int64"
            @test t["density_na_bool"][1] == "cb_density: input 'on' cannot represent NA as Bool"
            @test t["density_bool_two"][1] == "cb_density: input 'on' must be TRUE, FALSE, zero or one"
            @test t["density_length"][1] == "cb_density: input 'w' must have length one"
            @test t["density_positional_count"][1] == "cb_density: an unnamed input list holds the entry's 4 inputs in order, not 2"
            @test t["density_not_list"][1] == "cb_density: the inputs must be a list"
            @test t["density_character"][1] == "cb_density: input 'q' must be a numeric vector"
            @test numbers(t, "scan") ≈ native(cb_scan, :ys, [1.0, 2.0, 3.0], 0.5) rtol = 1e-15
            @test numbers(t, "scan_empty") == Float64[] && t["scan_empty"][2] == "numeric"
            @test number(t, "mixed") ≈ native(cb_mixed, :total, [1, 2, 3], Int32(2), Float32[0.25, 0.5, 0.75], [true, false, true], false) rtol = 1e-15
            @test number(t, "mixed_numeric_bool") ≈ native(cb_mixed, :total, [4], Int32(-3), Float32[0.1], [true], true) rtol = 1e-15
            @test t["mixed_bounds"][1] == "RK entry 'cb_mixed' failed with status 3 (bounds)"
            @test t["mixed_int32"][1] == "cb_mixed: input 's' must hold integers representable as Int32"
            @test t["mixed_int64_na"][1] == "cb_mixed: input 'v' cannot represent NA as Int64"
            @test number(t, "single") == Float64(native(cb_single, :y, Float32[0.5, 1.5], 3.0f0))
            @test numbers(t, "range") == [2.0, 3.0, 4.0, 5.0] && t["range"][2] == "numeric"
            @test numbers(t, "range_empty") == Float64[]
            @test number(t, "int32") == 7 && t["int32"][2] == "integer"
            @test t["int32_na"][1] == "cb_int32: the Int32 result -2147483648 is R's integer NA"
            @test t["sign_negative"][1] == "FALSE" && t["sign_positive"][1] == "TRUE" && t["sign_positive"][2] == "logical"
            @test number(t, "count") == 6
            @test t["inputs_unchanged"][1] == "TRUE"
            @test numbers(t, "uint64") == [2.0^53, 2.0^63]
            @test numbers(t, "uint32") == [0, 1]
            @test number(t, "count_large_exact") == 2.0^53 + 2
            @test occursin("representable as UInt64", t["uint64_negative"][1])
            @test occursin("no exact R double", t["uint64_rounded"][1])
            @test occursin("representable as UInt32", t["uint32_range"][1])

            # The built binary installs and runs with network and compilers blocked.
            python = Sys.which("python3")
            # AppArmor can forbid a process that already runs inside `bwrap` to start another one.
            isolates = Sys.which("bwrap") !== nothing &&
                success(pipeline(`bwrap --unshare-net --ro-bind / / true`; stderr = devnull))
            if python === nothing || !isolates || Sys.which("strace") === nothing
                @test_skip "check_binary.py needs python3, strace and a bwrap that can create a network namespace"
            else
                archive = only(filter(f -> startswith(f, "rkbindvalue_") && endswith(f, ".tar.gz"), readdir(dir)))
                check = joinpath(dir, "isolated.R")
                input = joinpath(dir, "input with 'quotes'.txt")
                write(input, "fixture\n")
                write(check, "library(rkbindvalue)\nstopifnot(.Call(rkbindvalue:::rk_r_cb_count, list(v = c(1, 2))) == 3)\n" *
                    "stopifnot(identical(readLines(commandArgs(trailingOnly = TRUE)), 'fixture'))\ncat('ISOLATED_OK\\n')\n")
                run_logged(`$python $(joinpath(EXPORT, "check_binary.py")) $(joinpath(dir, archive)) $(joinpath(library, "rkbindvalue")) $(joinpath(dir, "isolation")) --package rkbindvalue --check $check --input $input`, log)
                @test occursin("BINARY_ISOLATION_PASS", read(log, String))
                @test occursin("ISOLATED_OK", read(joinpath(dir, "isolation", "check.log"), String))
            end
        end

        (; clang, opt, plugin) = cpp_library_tools()
        cbe = get(ENV, "RK_CPP_CBE", "")
        python = Sys.which("python3")
        if any(isnothing, (clang, opt, plugin)) || isempty(cbe) || python === nothing
            @test_skip "R gradient bindings need RK_CPP_ENZYME_PLUGIN, RK_CPP_CBE, python3 and LLVM 21"
        else
            mktempdir() do dir
                unit = joinpath(dir, "unit.cpp")
                write(unit, join(getfield.(gradients, :source), "\n"))
                log = joinpath(dir, "export.log")
                run_logged(`$python $(joinpath(EXPORT, "export.py")) $unit $(joinpath(dir, "export")) --clang $clang --opt $opt --enzyme $plugin --cbe $cbe`, log)
                package, library = joinpath(dir, "rkbindgrad"), joinpath(dir, "library")
                mkpath(package); mkpath(library)
                write(joinpath(package, "DESCRIPTION"),
                    "Package: rkbindgrad\nVersion: 0.0.1\nTitle: Test\nDescription: Test.\nLicense: MIT\nAuthor: RK\nMaintainer: RK <rk@example.invalid>\nImports: Rcpp\nLinkingTo: Rcpp\n")
                write(joinpath(package, "NAMESPACE"), "useDynLib(rkbindgrad, .registration = TRUE)\nimportFrom(Rcpp, sourceCpp)\n")
                write(joinpath(dir, "rk_bindings.c"), cpp_r_bindings(gradients))
                write(joinpath(dir, "rk_registration.cpp"), cpp_r_registration(gradients; package = "rkbindgrad", rcpp = true))
                run_logged(`$python $(joinpath(EXPORT, "vendor.py")) $(joinpath(dir, "export")) $package --package rkbindgrad --source $(joinpath(dir, "rk_bindings.c")) --source $(joinpath(dir, "rk_registration.cpp"))`, log)
                provenance = joinpath(package, "inst", "rk", "provenance.json")
                @test occursin("\"src/rk_kernel.c\"", read(provenance, String))
                # The export ran below `dir`; no path below it ships.
                @test !occursin(realpath(dir), read(joinpath(package, "inst", "rk", "manifest.json"), String))
                run_logged(`$python $(joinpath(EXPORT, "vendor.py")) $(joinpath(dir, "export")) $package --package rkbindgrad --source $(joinpath(dir, "rk_bindings.c")) --source $(joinpath(dir, "rk_registration.cpp")) --verify-against $provenance`, log)
                @test occursin("VENDOR_VERIFY_PASS", read(log, String))
                run_logged(`Rscript --vanilla -e "Rcpp::compileAttributes('$package')"`, log)
                run_logged(`$R CMD INSTALL --library=$library $package`, joinpath(dir, "install.log"))
                script = joinpath(dir, "check.R")
                write(script, R_HELPERS * R_GRADIENT_CHECKS)
                text = withenv("R_LIBS_USER" => r_library_path(library)) do
                    read(`Rscript --vanilla $script rkbindgrad`, String)
                end
                t = results(text)
                q, w, n = [0.5, 1.5, 2.5], 2.0, 4
                @test number(t, "density") ≈ native(cb_density, :lp, q, w, n, true) rtol = 1e-14
                @test number(t, "density_value") == number(t, "density")
                @test numbers(t, "density_dq") ≈ [2w * q[i] - (i == 1 ? n / q[1] : 0.0) for i in 1:3] rtol = 1e-14
                @test number(t, "density_dw") ≈ sum(abs2, q) rtol = 1e-14
                @test number(t, "density_empty_value") == 0 && numbers(t, "density_empty_dq") == Float64[]
                @test t["density_domain"][1] == "RK entry 'cb_density_gradient' failed with status 4 (domain)"
                x, c = Float32[0.5, 1.5], 3.0f0
                @test number(t, "single_value") == Float64(native(cb_single, :y, x, c))
                @test numbers(t, "single_dx") ≈ Float64.(2c .* x) rtol = 1e-7
                @test number(t, "single_dc") ≈ Float64(sum(abs2, x)) rtol = 1e-7
                check_basis(t, number, numbers)
            end
        end
    end

    sysroot = get(ENV, "RK_WASI_SYSROOT", "")
    node = Sys.which("node")
    wclang, wclangxx = Sys.which("clang-21"), Sys.which("clang++-21")
    wasmld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
    if isempty(sysroot) || node === nothing || wclang === nothing || wclangxx === nothing || wasmld === nothing
        @test_skip "WebAssembly bindings need RK_WASI_SYSROOT, clang-21, wasm-ld and Node"
    else
        wplugin = get(ENV, "RK_WASM_ENZYME_PLUGIN", get(ENV, "RK_CPP_ENZYME_PLUGIN", ""))
        wopt = Sys.which("opt-21")
        with_gradient = !isempty(wplugin) && wopt !== nothing
        with_gradient || @test_skip "WebAssembly gradient bindings need an Enzyme plugin (RK_WASM_ENZYME_PLUGIN)"
        mktempdir() do dir
            target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
            cxx = [target; "-nostdinc++"; "-isystem"; joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1");
                   "-isystem"; joinpath(Eigen_jll.artifact_dir, "include", "eigen3");
                   "-fno-exceptions"; "-std=c++17"; "-O2"]
            # The value entries; the gradient entries replace two of them.
            entries = [with_gradient ? [gradients; values[[2, 3, 5, 6, 7, 8, 9, 10]]] : values; records]
            push!(entries, cpp_entry(cb_sign; want = :positive, name = :__proto__))
            unit = joinpath(dir, "unit.cpp")
            write(unit, join(getfield.(entries, :source), "\n"))
            log = joinpath(dir, "build.log")
            objects = String[]
            if with_gradient
                run_logged(`$wclangxx $cxx -S -emit-llvm $unit -o $(joinpath(dir, "primal.ll"))`, log)
                run_logged(`$wopt -load-pass-plugin=$wplugin -passes=preserve-nvvm,enzyme -S $(joinpath(dir, "primal.ll")) -o $(joinpath(dir, "enzyme.ll"))`, log)
                run_logged(`$wopt -passes=default\<O2\> $(joinpath(dir, "enzyme.ll")) -o $(joinpath(dir, "optimized.bc"))`, log)
                run_logged(`$wclang $target -O2 -c $(joinpath(dir, "optimized.bc")) -o $(joinpath(dir, "kernel.o"))`, log)
            else
                run_logged(`$wclangxx $cxx -c $unit -o $(joinpath(dir, "kernel.o"))`, log)
            end
            bindings = cpp_wasm_bindings(entries)
            write(joinpath(dir, "shim.c"), bindings.c)
            write(joinpath(dir, "bindings.mjs"), bindings.js)
            run_logged(`$wclang $target -O2 -c $(joinpath(dir, "shim.c")) -o $(joinpath(dir, "shim.o"))`, log)
            module_path = joinpath(dir, "module.wasm")
            lib = joinpath(sysroot, "lib", "wasm32-wasip1")
            # Eigen's allocation-failure path references `operator new`.
            link = `$wasmld --no-entry $(joinpath(dir, "kernel.o")) $(joinpath(dir, "shim.o"))
                    $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`
            run_logged(`$link -o $module_path`, log)
            # A small memory limit makes the last few pages testable without allocating GiBs.
            run_logged(`$link --export=sbrk --initial-memory=$(15 * 65536) --max-memory=$(21 * 65536)
                        -o $(joinpath(dir, "limited.wasm"))`, log)
            driver = joinpath(dir, "driver.mjs")
            write(driver, raw"""
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
import { bind, entries, RKEntryError } from './bindings.mjs';
const bytes = readFileSync(process.argv[2]);
const module = await WebAssembly.compile(bytes);
const imports = {};
for (const { module: m, name } of WebAssembly.Module.imports(module)) {
  imports[m] ??= {};
  imports[m][name] = () => { throw new Error(`import ${m}.${name} called`); };
}
// Count actual memory growths instead of timing a particular browser. Check
// the live blocks after growth, then reuse their space for one large block.
{
  const instance = await WebAssembly.instantiate(module, imports);
  const { memory, rk_wasm_alloc: alloc, rk_wasm_free: free } = instance.exports;
  const blocks = [];
  let grows = 0;
  for (let i = 0; i < 128; i++) {
    const before = memory.buffer.byteLength;
    const p = alloc(100000);
    assert.ok(p);
    if (memory.buffer.byteLength !== before) grows++;
    const bytes = new Uint8Array(memory.buffer, p, 100000);
    bytes[0] = bytes[99999] = i + 1;
    blocks.push(p);
  }
  assert.ok(grows > 0 && grows < blocks.length / 2);
  const size = memory.buffer.byteLength;
  blocks.forEach((p, i) => {
    const bytes = new Uint8Array(memory.buffer, p, 100000);
    assert.equal(bytes[0], i + 1);
    assert.equal(bytes[99999], i + 1);
    free(p);
  });
  const p = alloc(12000000);
  assert.ok(p);
  assert.equal(memory.buffer.byteLength, size);
  free(p);
}
{
  const limited = readFileSync(new URL('./limited.wasm', import.meta.url));
  const { instance: { exports: { memory, sbrk } } } = await WebAssembly.instantiate(limited, imports);
  const page = 65536;
  assert.equal(sbrk(page), 15 * page);
  assert.equal(memory.buffer.byteLength, 18 * page);
  assert.equal(sbrk(3 * page), 16 * page); // four pages do not fit, two do
  assert.equal(memory.buffer.byteLength, 20 * page);
  assert.equal(sbrk(3 * page), -1); // only two pages remain, one already reserved
  assert.equal(sbrk(0), 19 * page);
  assert.equal(sbrk(2 * page), 19 * page); // only the exact page fits
  assert.equal(memory.buffer.byteLength, 21 * page);
  assert.equal(sbrk(page), -1);
  assert.equal(sbrk(0), 21 * page);

  const other = (await WebAssembly.instantiate(limited, imports)).instance.exports;
  assert.equal(other.sbrk(page), 15 * page);
  other.memory.grow(3); // the host owns these pages
  assert.equal(other.sbrk(0), 21 * page);
  assert.equal(other.sbrk(page), -1);
}
const instance = await WebAssembly.instantiate(module, imports);
const rk = bind(instance.exports);
const hex = (x) => {
  if (typeof x === 'boolean') return x ? 'TRUE' : 'FALSE';
  if (typeof x === 'bigint') return x.toString();
  if (Number.isNaN(x)) return 'NaN';
  const v = new DataView(new ArrayBuffer(8)); v.setFloat64(0, x);
  return '0x' + v.getBigUint64(0).toString(16);
};
const show = (x) => (x !== null && typeof x === 'object' && 'length' in x) ? Array.from(x, hex).join(',') : hex(x);
const out = (key, x) => console.log(`${key}|${show(x)}|${Array.isArray(x) ? 'Array' : x?.constructor?.name ?? typeof x}`);
const fails = (key, f) => {
  try { f(); console.log(`${key}|NO ERROR`); }
  catch (e) { console.log(`${key}|${e.message}|${e instanceof RKEntryError ? e.status : e.name}`); }
};
const gradient = 'cb_density_gradient' in rk;
out('density', rk.cb_density({ q: [0.5, 1.5, 2.5], w: 2, n: 4n, on: true }));
out('density_positional', rk.cb_density([new Float64Array([0.5, 1.5, 2.5]), 2, 4, true]));
fails('density_domain', () => rk.cb_density({ q: [-1, 1], w: 2, n: 4, on: true }));
fails('density_missing', () => rk.cb_density({ q: [1], w: 2, on: true }));
fails('density_inexact', () => rk.cb_density({ q: [1], w: 2, n: 1.5, on: true }));
out('scan', rk.cb_scan({ x: [1, 2, 3], a: 0.5 }));
out('scan_empty', rk.cb_scan({ x: [], a: 0.5 }));
out('mixed', rk.cb_mixed({ v: [1, 2, 3], s: 2, f: [0.25, 0.5, 0.75], b: [true, false, true], flag: false }));
fails('mixed_bounds', () => rk.cb_mixed({ v: [1, 2, 3], s: 2, f: [0.25, 0.5, 0.75], b: [true], flag: false }));
fails('mixed_int32', () => rk.cb_mixed({ v: [1], s: 2 ** 31, f: [1], b: [1], flag: 0 }));
out('single', rk.cb_single({ x: [0.5, 1.5], c: 3 }));
out('range', rk.cb_range({ n: 5 }));
out('int32', rk.cb_int32({ a: 2147483647, b: 1 }));
out('sign', rk.cb_sign({ x: -1 }));
out('prototype_name', rk.__proto__({ x: 1 }));
out('count', rk.cb_count({ v: [1n, 2n, 3n] }));
out('labels', rk.cb_labels({ g: ['z', '', 'é', 'e\u0301', '😀', 'z', '', 'α'] }));
out('labels_empty', rk.cb_labels({ g: [] }));
out('labels_nul', rk.cb_labels({ g: ['a', 'a\0', 'a\0b', 'a\0b'] }));
fails('labels_type', () => rk.cb_labels({ g: ['z', 1] }));
fails('labels_invalid', () => rk.cb_labels({ g: ['\ud800', '\ufffd'] }));
out('labels_again', rk.cb_labels({ g: ['z', 'a', 'z'] }));
out('uint64', rk.cb_uint64({ x: new BigUint64Array([2n ** 64n - 1n, 0n]), offset: 1n }));
out('uint32', rk.cb_uint32({ x: new Uint32Array([2 ** 32 - 1, 0]), offset: 1 }));
fails('uint64_negative', () => rk.cb_uint64({ x: [-1n], offset: 0n }));
fails('uint32_range', () => rk.cb_uint32({ x: [2 ** 32], offset: 0 }));
fails('invalid_length', () => rk.cb_scan({ x: { length: -1 }, a: 1 }));
fails('oversize_buffer', () => rk.cb_scan({ x: { length: 2 ** 30 }, a: 1 }));
console.log(`entries|${Object.keys(entries).join(',')}`);
const flag = (key, x) => console.log(`${key}|${x ? 'TRUE' : 'FALSE'}`);
const bank = { data: [0, 1, 2, 3, 4, 5], rows: 3, cols: 2 };
const transition = (changes) => rk.agg_transition({ pair: [3, [1, 2, 3]], bank, steps: 4, active: true, row: 1, theta: 2, ...changes });
const tr = transition({});
out('transition_state', tr.result[0][0]);
out('transition_bank', tr.result[0][1].data);
out('transition_total', tr.result[1].total);
out('transition_values', tr.result[1].values);
out('transition_score', tr.score);
flag('transition_shape', Object.keys(tr).join() === 'result,score' && Array.isArray(tr.result) && Array.isArray(tr.result[0]) &&
  Object.keys(tr.result[1]).join() === 'total,values' && tr.result[0][1].rows === 3 && tr.result[0][1].cols === 2);
const tr2 = rk.agg_transition({ theta: 2, row: 1n, active: 1, steps: 4, bank: tr.result[0][1],
  pair: { item_2: tr.result[1].values, extra: 'ignored', item_1: tr.result[0][0] } });
out('transition_again', tr2.result[0][1].data);
const positional = rk.agg_transition([[3, new Float64Array([1, 2, 3])], { data: new Float64Array(bank.data), rows: 3, cols: 2 }, 4n, true, 1, 2]);
out('transition_positional', positional.result[0][1].data);
fails('transition_missing', () => transition({ pair: { item_1: 3 } }));
fails('transition_count', () => transition({ pair: [3] }));
fails('transition_not_object', () => transition({ pair: 3 }));
fails('transition_matrix_size', () => transition({ bank: { data: [1, 2], rows: 3, cols: 2 } }));
fails('transition_matrix_missing', () => transition({ bank: [1, 2] }));
fails('transition_domain', () => transition({ theta: -1 }));
const named = rk.agg_named({ x: { flag: true, small: -4, value: 0.5 } });
flag('named', JSON.stringify(named) === '{"flag":true,"small":-4,"value":0.5,"empty":[]}');
flag('named_again', JSON.stringify(rk.agg_named({ x: named })) === JSON.stringify(named));
fails('named_missing', () => rk.agg_named({ x: { flag: true, value: 0.5 } }));
const mask = rk.cb_mask({ a: { data: [1, 5, 2, 6], rows: 2, cols: 2 }, b: { data: new Uint8Array([1, 0, 0, 1]), rows: 2, cols: 2 }, t: 1.5 });
out('mask_above', mask.above.data);
out('mask_flipped', mask.flipped.data);
flag('mask_shape', Object.keys(mask).join() === 'above,flipped' && mask.flipped.rows === 2 && mask.flipped.cols === 2);
// Count the evaluations behind a fresh binding.
const calls = { agg_matrix: 0, cb_scan: 0, grouped: 0 };
const counted = { ...instance.exports };
for (const f of Object.keys(calls))
  for (const g of [f, `${f}_hold`]) counted[g] = (...a) => { calls[f]++; return instance.exports[g](...a); };
const rc = bind(counted);
const empty = rc.only_rows({ n: 0 }), mixed = rc.prep({ n: 3 });
flag('prepared', empty.length === 1 && empty[0] instanceof BigInt64Array && empty[0].length === 0 &&
  mixed.result === 3n && mixed.rows.length === 1 && mixed.rows[0].join() === '1,2,3');
out('consumed', rc.consume({ rows: mixed.rows }));
const groups = [[2,3], [4,1], [4,2], [1,0,1], [], [0], Array(20000).fill(1)]
  .map(widths => [rc.grouped({ widths }), calls.grouped]);
console.log('group_calls|' + groups.map(([, k]) => k).join(','));
groups.forEach(([g], i) => {
  if (BigInt(g.rows.length) !== g.count || !g.rows.every(row => row instanceof BigInt64Array)) throw Error('row type');
  out('group_total' + (i + 1), rc.consume({ rows: g.rows }));
  // The driver prints Numbers as float bits and BigInts as decimal integers.
  if (i < 6) out('group_widths' + (i + 1), g.rows.map(r => BigInt(r.length)));
});
const records = [{ blocks: [[2,3], []], matrix: { data: [1,2], rows: 1, cols: 2 } },
                 { blocks: [[5]], matrix: { data: [], rows: 0, cols: 3 } }];
const packed = rc.packed(rc.packed({ x: records, y: [4,5] }));
flag('packed', packed[0][0].blocks[0].join() === '2,3' && packed[0][0].blocks[1].length === 0 &&
  packed[0][1].blocks[0][0] === 5n && packed[0][0].matrix.data.join() === '1,2' &&
  packed[0][1].matrix.rows === 0 && packed[0][1].matrix.cols === 3 && packed[1].join() === '4,5');
const m = [[2, 3], [2, 3], [1, 2], [3, 3], [0, 3], [0, 3]].map(([rows, cols]) => [rc.agg_matrix({ rows, cols, theta: 0.5 }), calls.agg_matrix]);
console.log(`matrix_calls|${m.map(([, k]) => k).join(',')}`);
out('matrix_small', m[2][0].data);
out('matrix_large', m[3][0].data);
console.log(`matrix_dims|${m.map(([r]) => `${r.rows}x${r.cols}`).join(',')}`);
const s = [[1, 2, 3], [1, 2, 3], [1, 2], [], [1, 2, 3, 4]].map((x) => [rc.cb_scan({ x, a: 0.5 }), calls.cb_scan]);
console.log(`scan_calls|${s.map(([, k]) => k).join(',')}`);
out('scan_shrunk', s[2][0]);
out('scan_grown', s[4][0]);
// The exports of a module built before `name_hold` and `name_take`.
const older = bind(Object.fromEntries(Object.entries(counted).filter(([f]) => !/_(hold|take)$/.test(f))));
const evaluations = (f, run) => [4, 4, 8, 8, 4, 8, 16, 16, 4, 16].map((n) => {
  const before = calls[f];
  if (run(n) !== n) throw Error(`${f}: wrong size`);
  return calls[f] - before;
}).join(',');
console.log(`older_scan|${evaluations('cb_scan', (n) => older.cb_scan({ x: new Float64Array(n), a: 0.5 }).length)}`);
console.log(`older_matrix|${evaluations('agg_matrix', (n) => older.agg_matrix({ rows: 2, cols: n / 2, theta: 0.5 }).data.length)}`);
if (gradient) {
  const r = rk.cb_density_gradient({ q: [0.5, 1.5, 2.5], w: 2, n: 4, on: true });
  out('density_value', r.value); out('density_dq', r.gradient.q); out('density_dw', r.gradient.w);
  fails('density_gradient_domain', () => rk.cb_density_gradient({ q: [-1, 1], w: 2, n: 4, on: true }));
  const s = rk.cb_single_gradient({ x: [0.5, 1.5], c: 3 });
  out('single_value', s.value); out('single_dx', s.gradient.x); out('single_dc', s.gradient.c);
  const basis = { data: [0.5, 1.5, -2, 0.1, -1, 0.25, 1, 0.2, 2, -0.5, 0.75, 0.3], rows: 4, cols: 3 };
  out('basis', rk.cb_basis({ q: [0.3, -1.2, 0.8], basis, s: 1.5 }));
  const b = rk.cb_basis_gradient({ q: [0.3, -1.2, 0.8], basis, s: 1.5 });
  out('basis_value', b.value); out('basis_dq', b.gradient.q); out('basis_ds', b.gradient.s);
  fails('basis_shape', () => rk.cb_basis_gradient({ q: [1, 2], basis, s: 1 }));
}
""")
            text = read(`$node $driver $module_path`, String)
            t = results(text)
            q = [0.5, 1.5, 2.5]
            bits(key) = [reinterpret(Float64, parse(UInt64, x)) for x in split(t[key][1], ",") if !isempty(x)]
            @test only(bits("density")) ≈ native(cb_density, :lp, q, 2.0, 4, true) rtol = 1e-14
            @test bits("density_positional") == bits("density")
            @test t["density_domain"][1] == "RK entry 'cb_density' failed with status 4 (domain)" && t["density_domain"][2] == "4"
            @test t["density_missing"][1] == "cb_density: missing input 'n'"
            @test t["density_inexact"][1] == "cb_density: input 'n' must hold integers representable as Int64"
            @test bits("scan") ≈ native(cb_scan, :ys, [1.0, 2.0, 3.0], 0.5) rtol = 1e-15
            @test t["scan"][2] == "Float64Array" && t["scan_empty"][1] == ""
            @test only(bits("mixed")) ≈ native(cb_mixed, :total, [1, 2, 3], Int32(2), Float32[0.25, 0.5, 0.75], [true, false, true], false) rtol = 1e-15
            @test t["mixed_bounds"][1] == "RK entry 'cb_mixed' failed with status 3 (bounds)"
            @test t["mixed_int32"][1] == "cb_mixed: input 's' must hold integers representable as Int32"
            @test only(bits("single")) == Float64(native(cb_single, :y, Float32[0.5, 1.5], 3.0f0))
            @test t["range"][1] == "2,3,4,5" && t["range"][2] == "BigInt64Array"
            @test t["int32"][1] == "0x" * string(reinterpret(UInt64, Float64(typemin(Int32))); base = 16)
            @test t["sign"][1] == "FALSE"
            @test t["prototype_name"][1] == "TRUE"
            @test t["count"][1] == "6"
            @test t["uint64"] == ["0,1", "BigUint64Array"]
            @test bits("uint32") == [0, 1] && t["uint32"][2] == "Uint32Array"
            @test occursin("representable as UInt64", t["uint64_negative"][1])
            @test occursin("representable as UInt32", t["uint32_range"][1])
            # Negative/fractional lengths and buffers exceeding wasm32 must not
            # wrap the allocator's i32 byte count and permit out-of-bounds writes.
            @test t["invalid_length"][2] == "RangeError"
            @test t["oversize_buffer"][2] == "RangeError"
            @test t["entries"][1] == join(string.(getfield.(entries, :name)), ",")
            for key in ("transition_state", "transition_bank", "transition_total", "transition_values", "transition_score",
                        "transition_again", "transition_positional", "matrix_small", "matrix_large", "scan_shrunk", "scan_grown")
                t[key][1] = join(bits(key), ",")  # hex bit patterns, as R prints them
            end
            record_checks(t, "Node")
            @test number(t, "labels_nul") == 3
            @test t["labels_type"][2] == t["labels_invalid"][2] == "TypeError"
            @test number(t, "labels_again") == 2
            @test t["transition_positional"] == t["transition_bank"]
            @test t["transition_count"][1] == "agg_transition: an array for input 'pair' holds its 2 fields in order, not 1"
            @test t["transition_not_object"][1] == "agg_transition: input 'pair' must be an object or an array"
            @test t["transition_matrix_size"][1] == "agg_transition: input 'bank' holds 2 elements, not 3 x 2" &&
                t["transition_matrix_size"][2] == "RangeError"
            @test t["transition_matrix_missing"][1] == "agg_transition: missing input 'bank.rows'"
            @test t["transition_domain"][2] == "4"
            # A module without `name_hold` and `name_take`: the largest sizes so far.
            @test t["older_scan"][1] == t["older_matrix"][1] == "2,1,3,1,1,1,3,1,1,1"
            if with_gradient
                @test only(bits("density_value")) ≈ native(cb_density, :lp, q, 2.0, 4, true) rtol = 1e-14
                @test bits("density_dq") ≈ [4.0 * q[i] - (i == 1 ? 4 / q[1] : 0.0) for i in 1:3] rtol = 1e-14
                @test only(bits("density_dw")) ≈ sum(abs2, q) rtol = 1e-14
                @test t["density_gradient_domain"][1] == "RK entry 'cb_density_gradient' failed with status 4 (domain)"
                x = Float32[0.5, 1.5]
                @test only(bits("single_value")) == Float64(native(cb_single, :y, x, 3.0f0))
                @test bits("single_dx") ≈ Float64.(6.0f0 .* x) rtol = 1e-7
                @test only(bits("single_dc")) ≈ Float64(sum(abs2, x)) rtol = 1e-7
                check_basis(t, (t, key) -> only(bits(key)), (t, key) -> bits(key))
            end
        end
    end
end

# The JavaScript bindings copy a typed array input whose every element the
# port accepts in one step (`target.set`), and anything else element by
# element with its checks. Both must write the same bytes and refuse the same
# values: each typed array of every type, for a vector input of every kind and
# a matrix's data, against the same values as a plain array. The entries run
# against stand-in exports that record the bytes of their array inputs, so
# this needs Node only (snag wasm-bindings-st-81ce0b47).
@testset "wasm bindings copy typed arrays as their elements" begin
    node = Sys.which("node")
    if node === nothing
        @test_skip "the JavaScript bindings need Node"
    else
        entries = [cpp_entry(cb_scan; want = :ys, name = :cb_scan), cpp_entry(cb_single; want = :y, name = :cb_single),
                   cpp_entry(cb_count; want = :total, name = :cb_count), cpp_entry(cb_uint64; want = :y, name = :cb_uint64),
                   cpp_entry(cb_uint32; want = :y, name = :cb_uint32), cpp_entry(cb_int32s; want = :y, name = :cb_int32s),
                   cpp_entry(cb_mixed; want = :total, name = :cb_mixed),
                   cpp_entry(cb_mask; want = (:above, :flipped), name = :cb_mask)]
        js = cpp_wasm_bindings(entries).js
        @test occursin("target.set(value)", js)
        mktempdir() do dir
            write(joinpath(dir, "bindings.mjs"), js)
            write(joinpath(dir, "runtime.mjs"), cpp_wasm_runtime())
            driver = joinpath(dir, "driver.mjs")
            write(driver, raw"""
import { bind, entries } from './bindings.mjs';
import * as runtime from './runtime.mjs';
const SIZE = { f64: 8, f32: 4, i64: 8, i32: 4, u64: 8, u32: 4, bool: 1 };
const memory = new WebAssembly.Memory({ initial: 1, maximum: 4096 });
let top = 8;
let seen = {};
const bytes = (kind, ptr, n) => Array.from(new Uint8Array(memory.buffer, ptr, n * SIZE[kind]));
const exports = {
  memory,
  rk_wasm_alloc: (size) => {
    const ptr = top;
    top += Math.ceil(size / 8) * 8 + 8;
    if (top > memory.buffer.byteLength) memory.grow(Math.ceil((top - memory.buffer.byteLength) / 65536));
    return ptr;
  },
  rk_wasm_free: () => {},
};
// Each entry records the bytes of its array inputs and returns empty or zero results.
for (const [name, entry] of Object.entries(entries)) {
  exports[name] = (...args) => {
    seen = {};
    if (entry.record) {
      const m = new DataView(memory.buffer);
      for (const [port, node] of entry.record.inputs.fields) {
        if (node.dims !== 2) continue;
        const n = Number(m.getBigInt64(args[0] + node.at + 8, true) * m.getBigInt64(args[0] + node.at + 16, true));
        seen[port] = bytes(node.kind, m.getUint32(args[0] + node.at, true), n);
      }
      return 0;
    }
    let k = 0;
    for (const [port, kind, vector] of entry.inputs) {
      if (vector) seen[port] = bytes(kind, args[k], Number(args[k + 1]));
      k += vector ? 2 : 1;
    }
    if (entry.vector) new BigInt64Array(memory.buffer, args[k + 2], 1)[0] = 0n;
    return 0;
  };
}
const rk = bind(exports);
// The same entries through the runtime alone, their layout read from JSON.
const other = runtime.bind(exports, JSON.parse(JSON.stringify(entries)));
if ('entries' in runtime) console.log('mismatch|the runtime has entries of its own');
const types = ['Float64Array', 'Float32Array', 'Float16Array', 'Int8Array', 'Uint8Array', 'Uint8ClampedArray',
  'Int16Array', 'Uint16Array', 'Int32Array', 'Uint32Array', 'BigInt64Array', 'BigUint64Array']
  .filter((t) => typeof globalThis[t] === 'function');
const numbers = [0, -0, 1, -1, 0.5, -2.5, 1e-310, 3.4028235e38, 1e300, -1e300, Infinity, -Infinity, NaN, 127, 128, 255, 256,
  32767, 32768, 65535, 65536, 2 ** 31 - 1, 2 ** 31, 2 ** 32 - 1, 2 ** 32, -(2 ** 31), -(2 ** 31) - 1, 2 ** 53 - 1, 16777217];
const bigs = [0n, 1n, -1n, 2n ** 31n, 2n ** 32n, 2n ** 63n - 1n, -(2n ** 63n), 2n ** 63n, 2n ** 64n - 1n];
const scalar = { f64: 1, f32: 1, i64: 1n, u64: 1n, i32: 1, u32: 1, bool: true };
// The bytes each array input of the call was copied to, or the error.
const run = (name, inputs, bound = rk) => {
  try {
    bound[name](inputs);
    return seen;
  } catch (e) {
    return `${e.name}: ${e.message}`;
  }
};
// Every array input of every entry: a vector port, or a matrix's data.
const ports = [];
for (const [name, entry] of Object.entries(entries)) {
  const list = entry.record ? entry.record.inputs.fields.map(([port, node]) => [port, node.kind, node.dims ? 2 : 0])
    : entry.inputs.map(([port, kind, vector]) => [port, kind, vector ? 1 : 0]);
  const base = Object.fromEntries(list.map(([port, kind, dims]) =>
    [port, dims === 2 ? { data: [], rows: 0, cols: 0 } : dims === 1 ? [] : scalar[kind]]));
  for (const [port, kind, dims] of list) if (dims) ports.push([name, port, kind, dims, base]);
}
let compared = 0, refused = 0;
const kinds = new Set();
for (const [name, port, kind, dims, base] of ports) {
  kinds.add(kind);
  for (const type of types) {
    const values = type.startsWith('Big') ? bigs : numbers;
    for (const v of [...values.map((x) => [x]), values]) {
      const typed = globalThis[type].from(v);
      const input = (data) => ({ ...base, [port]: dims === 2 ? { data, rows: data.length, cols: 1 } : data });
      const got = run(name, input(typed)), want = run(name, input(Array.from(typed)));
      compared++;
      if (typeof got === 'string') refused++;
      else if (got[port]?.length !== v.length * SIZE[kind]) console.log(`uncopied|${name}.${port} ${type}`);
      const [g, w] = [got, want].map((x) => JSON.stringify(x));
      if (g !== w) console.log(`mismatch|${name}.${port} ${type} [${v.join(',')}]: ${g.slice(0, 80)} != ${w.slice(0, 80)}`);
      if (JSON.stringify(run(name, input(typed), other)) !== g) console.log(`mismatch|${name}.${port} ${type}: the runtime alone differs`);
    }
  }
}
console.log(`kinds|${[...kinds].sort().join(',')}`);
console.log(`compared|${compared}`);
console.log(`refused|${refused}`);
""")
            text = read(`$node $driver`, String)
            lines = split(chomp(text), "\n")
            t = Dict(first(split(l, "|"; limit = 2)) => last(split(l, "|"; limit = 2)) for l in lines)
            @test filter(l -> startswith(l, "mismatch|") || startswith(l, "uncopied|"), lines) == String[]
            # Every kind is a vector input, and bool and f64 also a matrix's data.
            @test t["kinds"] == "bool,f32,f64,i32,i64,u32,u64"
            @test parse(Int, t["compared"]) >= 10 * 11 * 30
            # Some values are refused, by both paths alike.
            @test parse(Int, t["refused"]) > 0
        end
    end
end
end
