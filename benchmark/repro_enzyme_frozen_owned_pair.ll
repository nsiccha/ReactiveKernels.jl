; Backend-only reproduction, no ReactiveKernels dependency: static Enzyme
; Reverse through a freeze of a {data, length} pair that a function returns.
; Clang -O2 leaves such a freeze on the result of RK's portable
; `rk_cpp::filled` when a later loop writes into the array (see the .md).
;
; f(x, n) stores x into the fresh array and returns the square of the stored
; value when n > 0, so df/dx = 2x. main checks df(1.5, 4) == 3.
@enzyme_const = external global i32

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

define internal { ptr, i64 } @filled(i64 %n) noinline {
entry:
  %bytes = shl i64 %n, 3
  %p = call noalias ptr @malloc(i64 %bytes)
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 %bytes, i1 false)
  %r0 = insertvalue { ptr, i64 } undef, ptr %p, 0
  %r1 = insertvalue { ptr, i64 } %r0, i64 %n, 1
  ret { ptr, i64 } %r1
}

define double @f(double %x, i64 %n) noinline {
entry:
  %a = call { ptr, i64 } @filled(i64 %n)
  %fa = freeze { ptr, i64 } %a
  %p = extractvalue { ptr, i64 } %fa, 0
  %c = icmp sgt i64 %n, 0
  br i1 %c, label %use, label %skip

use:
  store double %x, ptr %p, align 8
  %y = load double, ptr %p, align 8
  %z = fmul double %y, %y
  br label %done

skip:
  br label %done

done:
  %r = phi double [ %z, %use ], [ 0.0, %skip ]
  call void @free(ptr %p)
  ret double %r
}

declare double @__enzyme_autodiff(ptr, ...)

define double @df(double %x, i64 %n) {
entry:
  %c = load i32, ptr @enzyme_const, align 4
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @f, double %x, i32 %c, i64 %n)
  ret double %r
}

define i32 @main() {
entry:
  %d = call double @df(double 1.5, i64 4)
  %ok = fcmp oeq double %d, 3.0
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
