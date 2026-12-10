; Opaque pointers loaded from caller-owned records retain their call types.
; The callback can change the next callback while the loop runs. A null
; cleanup pointer is guarded, and both void and non-void calls are exercised.
; Also cover variadic calls and floating-point arguments/results. Compare
; the emitted C with this module compiled directly by LLVM.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%callbacks = type { ptr, ptr }

define i64 @callback_loop(ptr %table, ptr %state, i64 %n) {
entry:
  %active = icmp sgt i64 %n, 0
  br i1 %active, label %loop, label %done
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi i64 [ 0, %entry ], [ %updated, %loop ]
  %slot = getelementptr %callbacks, ptr %table, i64 0, i32 1
  %step = load ptr, ptr %slot
  %value = call i64 %step(ptr %state, i64 %i)
  %updated = add i64 %sum, %value
  %next = add i64 %i, 1
  %more = icmp slt i64 %next, %n
  br i1 %more, label %loop, label %done
done:
  %result = phi i64 [ 0, %entry ], [ %updated, %loop ]
  %cleanup = load ptr, ptr %table
  %present = icmp ne ptr %cleanup, null
  br i1 %present, label %destroy, label %exit
destroy:
  call void %cleanup(ptr %state)
  br label %exit
exit:
  ret i64 %result
}

define double @callback_float(ptr %f, double %x) {
  %r = tail call double %f(double %x, double 2.5)
  ret double %r
}

define i32 @callback_variadic(ptr %f) {
  %r = call i32 (i32, ...) %f(i32 3, i32 4, i32 7, i32 9)
  ret i32 %r
}

; A constant cast of a known function must keep a function-pointer source,
; rather than writeOperand's generic void* representation of a global.
define i64 @callback_known_target(i64 %x) {
  %r = add i64 %x, 1
  ret i64 %r
}
define i64 @callback_known_cast(i64 %x) {
  %r = call addrspace(1) i64 addrspacecast (ptr @callback_known_target to ptr addrspace(1))(i64 %x)
  ret i64 %r
}
