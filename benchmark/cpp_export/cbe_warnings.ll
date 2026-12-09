; Reduced exporter regression for C that compiles without a warning under
; -Wall -pedantic, the flags CRAN checks a package's C with. Each function
; holds one form for which upstream llvm-cbe wrote C that GCC or Clang warns
; about. R CMD check reports some of those warnings as significant
; ("set but not used", "unused"), and a reviewer reads the others.
;
; unaligned: a <2 x double> load and store below the vector's alignment.
;   Upstream wrote them through a packed struct, and GCC warns that its
;   alignment is less than the vector type's (-Wpacked-not-aligned).
; punned: a local struct written as an i64 and read as a <2 x double>.
;   Upstream wrote *((T*)&local), which breaks C's aliasing rules
;   (-Wstrict-aliasing).
; infinities: double and float constants C cannot write as numbers. Upstream
;   read their bits through a pointer of another type (-Wstrict-aliasing).
; unused_results: calls whose results nothing reads, as memset's. Upstream
;   assigned each to a variable (-Wunused-but-set-variable) and declared
;   memset and memcpy with LLVM's types, which Clang calls an incompatible
;   redeclaration of a library function.
; undefined_incoming: phis that take undef or poison on one edge, and one
;   that takes undef on both. Upstream assigned nothing on such an edge, so
;   Clang sees a temporary read before it is set
;   (-Wsometimes-uninitialized; GCC's -Wmaybe-uninitialized reports the same
;   in larger functions).
; in_range: an i1 'and' of two comparisons that each read a call, tested by
;   an if. Clang warns about & between booleans with side effects
;   (-Wbitwise-instead-of-logical) and about the parentheses upstream doubled
;   around an equality (-Wparentheses-equality).
; high_product: a 128-bit product. Upstream defined every 128-bit comparison
;   helper, and Clang warns about the unused ones (-Wunused-function).
; kept: an internal function that only llvm.compiler.used names, as the
;   digamma that RK keeps for Enzyme's derivative of lgamma. Upstream wrote
;   a static function nothing calls (-Wunused-function).
; assumed: values that only an llvm.assume reads, through the comparison it
;   assumes, as in Enzyme's reverse passes: an index loaded from a cache
;   that is assumed not zero, and an llvm.umin assumed equal to a count.
;   Upstream erases llvm.assume and prints a comparison only where it is
;   used, so it assigned the load and the umin each to a variable that
;   nothing reads (-Wunused-but-set-variable).
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@llvm.compiler.used = appending global [2 x ptr] [ptr @kept, ptr @kept_alias], section "llvm.metadata"
@kept_alias = internal alias double (double), ptr @kept

declare ptr @memset(ptr, i32, i64)
declare ptr @memcpy(ptr, ptr, i64)
declare i64 @counted(i64)
declare i64 @bound(i64)
declare i64 @llvm.umin.i64(i64, i64)
declare void @llvm.assume(i1)

define internal double @kept(double %x) {
  %y = fmul double %x, 2.0
  ret double %y
}

; out[k] = in[k] + 1 for k = 0, 1, at addresses that are 8 but not 16 aligned.
define void @unaligned(ptr %in, ptr %out) {
  %v = load <2 x double>, ptr %in, align 8
  %w = fadd <2 x double> %v, <double 1.0, double 1.0>
  store <2 x double> %w, ptr %out, align 8
  ret void
}

; A three-double local is set to {a, b, c}, its first eight bytes are
; overwritten with the bits of the integer k, and its first two doubles are
; read as a vector: out = {bits(k), b}.
define void @punned(double %a, double %b, double %c, i64 %k, ptr %out) {
  %s = alloca { double, double, double }, align 8
  store double %a, ptr %s, align 8
  %p1 = getelementptr inbounds { double, double, double }, ptr %s, i32 0, i32 1
  store double %b, ptr %p1, align 8
  %p2 = getelementptr inbounds { double, double, double }, ptr %s, i32 0, i32 2
  store double %c, ptr %p2, align 8
  store i64 %k, ptr %s, align 8
  %v = load <2 x double>, ptr %s, align 8
  store <2 x double> %v, ptr %out, align 16
  ret void
}

; out = {-inf, x < 0 ? +inf as float, widened : x}.
define void @infinities(double %x, ptr %out) {
  store double 0xFFF0000000000000, ptr %out, align 8
  %neg = fcmp olt double %x, 0.0
  %f = select i1 %neg, float 0x7FF0000000000000, float 1.0
  %fd = fpext float %f to double
  %r = select i1 %neg, double %fd, double %x
  %p = getelementptr inbounds double, ptr %out, i64 1
  store double %r, ptr %p, align 8
  ret void
}

; Zeroes n bytes of dst, copies n bytes of src to dst + n, and calls counted
; twice, ignoring its result: returns counted(n) + 2 * dst[0].
define i64 @unused_results(ptr %dst, ptr %src, i64 %n) {
  %z = call ptr @memset(ptr %dst, i32 0, i64 %n)
  %d2 = getelementptr inbounds i8, ptr %dst, i64 %n
  %c = call ptr @memcpy(ptr %d2, ptr %src, i64 %n)
  %ignored = call i64 @counted(i64 1)
  %r = call i64 @counted(i64 %n)
  %b = load i8, ptr %dst, align 1
  %bw = zext i8 %b to i64
  %t = mul i64 %bw, 2
  %s = add i64 %r, %t
  ret i64 %s
}

; c != 0 ? x : 7 through an i64 phi that takes undef from the entry, and
; c != 0 ? {x, x} : {0.5, 0.5} through a vector phi that takes poison. A phi
; of undef alone is masked to zero, which any value of it gives.
define i64 @undefined_incoming(i64 %c, i64 %x, ptr %out) {
entry:
  %t = icmp ne i64 %c, 0
  br i1 %t, label %set, label %join

set:
  %xd = sitofp i64 %x to double
  %v0 = insertelement <2 x double> poison, double %xd, i64 0
  %v1 = insertelement <2 x double> %v0, double %xd, i64 1
  br label %join

join:
  %p = phi i64 [ %x, %set ], [ undef, %entry ]
  %pv = phi <2 x double> [ %v1, %set ], [ poison, %entry ]
  %u = phi i64 [ undef, %set ], [ undef, %entry ]
  %masked = and i64 %u, 0
  %s = select i1 %t, i64 %p, i64 7
  %r = add i64 %s, %masked
  %rv = select i1 %t, <2 x double> %pv, <2 x double> <double 0.5, double 0.5>
  store <2 x double> %rv, ptr %out, align 16
  ret i64 %r
}

; 1 if x < bound(y) + 24 and n + x > y (unsigned, wrapping), 2 if x == y,
; else 0. llvm-cbe writes each add through a helper function, so both
; operands of the C & call a function, as in the kernels Clang warned about.
define i64 @in_range(i64 %x, i64 %y, i64 %n) {
entry:
  %b = call i64 @bound(i64 %y)
  %limit = add i64 %b, 24
  %below = icmp ult i64 %x, %limit
  %end = add i64 %n, %x
  %above = icmp ugt i64 %end, %y
  %both = and i1 %below, %above
  br i1 %both, label %yes, label %other

yes:
  ret i64 1

other:
  %same = icmp eq i64 %x, %y
  br i1 %same, label %equal, label %no

equal:
  ret i64 2

no:
  ret i64 0
}

; The high 64 bits of x * x.
define i64 @high_product(i64 %x) {
  %w = zext i64 %x to i128
  %m = mul i128 %w, %w
  %h = lshr i128 %m, 64
  %r = trunc i128 %h to i64
  ret i64 %r
}

; The sum of value[i] for i from n - 1 down to 0, for n >= 1, read backwards
; as a reverse pass reads its tape: index[i] is not zero, and the loop's
; first i, n - 1, is the smaller of n and n - 1.
define i64 @assumed(ptr %index, ptr %value, i64 %n) {
entry:
  %last = add nsw i64 %n, -1
  %umin = call i64 @llvm.umin.i64(i64 %n, i64 %last)
  %first = icmp eq i64 %last, %umin
  call void @llvm.assume(i1 %first)
  br label %loop

loop:
  %i = phi i64 [ %last, %entry ], [ %next, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %sum, %loop ]
  %pi = getelementptr inbounds i64, ptr %index, i64 %i
  %k = load i64, ptr %pi, align 8
  %nonzero = icmp ne i64 %k, 0
  call void @llvm.assume(i1 %nonzero)
  %pv = getelementptr inbounds i64, ptr %value, i64 %i
  %x = load i64, ptr %pv, align 8
  %sum = add i64 %acc, %x
  %done = icmp eq i64 %i, 0
  %next = add nsw i64 %i, -1
  br i1 %done, label %exit, label %loop

exit:
  ret i64 %sum
}
