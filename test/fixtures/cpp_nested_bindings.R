dyn.load(commandArgs(trailingOnly = TRUE)[1])
score <- function(q, rows, enabled = TRUE) {
    .Call("rk_r_nested_score", list(q = q, rows = rows, enabled = enabled))
}
q <- c(0.2, -0.5, 1.1)
rows <- list(c(1L, 3L), integer(0), c(2L, 1L))
saved <- serialize(rows, NULL)
stopifnot(isTRUE(all.equal(score(q, rows), 1.54)))
stopifnot(identical(score(q, list()), 0))
stopifnot(identical(score(numeric(0), list(integer(0))), 0))
stopifnot(identical(score(q, list(100L), FALSE), 0))
stopifnot(identical(serialize(rows, NULL), saved))
stopifnot(inherits(try(score(q, list("wrong")), silent = TRUE), "try-error"))
stopifnot(inherits(try(score(q, 1:3), silent = TRUE), "try-error"))
# More leaves than R's default protection stack: conversion storage must
# remain call-owned instead of consuming one PROTECT slot per row.
for (leaf in list(c(1.0, 2.0), c(1L, 2L))) {
    blocks <- list(rep(list(leaf), 60000L))
    stopifnot(identical(.Call("rk_r_nested_cube", list(blocks = blocks)), 180000))
}
cat("nested binding checks passed\n")
