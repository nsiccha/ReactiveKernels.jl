# The sum of a plate

Where only the sum of a plate is needed, native preparation computes once what
all rows share. With an entry of `y` and of `mu` for each row, the sum of
`-0.5 * ((y - mu) / s)^2 - log(s)` over `n` rows is computed as
`-0.5 * inv(s)^2 * sum((y - mu)^2) - n * log(s)`. A sum of an input's entry and a
number that all rows share, such as `y - m`, stays in the row together with the
operations around it, because the subtraction is exact where the two are close
to each other.

A shared number beside a product leaves the row, and where the two nearly cancel
in every row, the total loses digits that a loop over the rows keeps. For
65,536 rows of `y = 2 + 2.0^-46` with `m = 1` and `b = 1.3 * 2.0^30`, the sum of
`abs(y - m) * b - b` is 1.3. The loop over the rows gives 1.297 and the
prepared kernel 0.078. `prepare(spec; simplify = false)` keeps the loop.

Factoring keeps integer data in the rows when moving a factor would introduce
an integer square or sum. Fixed-point numbers and large integer literals
can still wrap in a different place. The kernel checks the finished shared
factor. At extreme scales an intermediate product or power can overflow or
lose precision, changing the total or its gradient.
Use `prepare(spec; simplify = false)` to keep the arithmetic in the rows.

Check inputs before calling the kernel. A factored cell can skip a line
such as `t = sqrt(y)` when it does not use `t`, even when `y` is negative.
