; Opaque pointers loaded from caller-owned records retain their call types.
; The callback can change the next callback while the loop runs. A null
; cleanup pointer is guarded, and both void and non-void calls are exercised.
; Also cover variadic calls and floating-point arguments/results. Compare
; the emitted C with this module compiled directly by LLVM.
; The other half of the file uses the address of a known function as a value:
; stored (as a pooled gradient stores the pool's destructor in its workspace),
; passed, kept in a constant table, aliased, selected, compared and converted
; to an integer.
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

@callback_table = constant [2 x ptr] [ptr @callback_known_target, ptr @callback_alias]
@callback_alias = alias i64 (i64), ptr @callback_other_target
define i64 @callback_other_target(i64 %x) nounwind {
  %r = sub i64 %x, 1
  ret i64 %r
}
; Only the external caller uses this alias. Its local target must survive.
@callback_local_alias = alias i64 (i64), ptr @local_target
define internal i64 @local_target(i64 %x) {
  %r = add i64 %x, 7
  ret i64 %r
}
declare void @callback_destroy(ptr)
declare extern_weak void @callback_absent(ptr)
declare i32 @callback_tick()

define void @callback_store(ptr %table) {
  store ptr @callback_destroy, ptr %table
  ret void
}
define internal i64 @callback_apply(ptr %f, i64 %x) noinline {
  %r = call i64 %f(i64 %x)
  ret i64 %r
}
define i64 @callback_argument(i64 %x) {
  ; Clang -O0 initializes an unread return slot in main. A later write
  ; can be dead too, even when computing its value has an effect.
  %slot = alloca i32
  store i32 0, ptr %slot
  %tick = call i32 @callback_tick()
  store i32 %tick, ptr %slot
  %r = call i64 @callback_apply(ptr @callback_other_target, i64 %x)
  ret i64 %r
}
define i64 @callback_through_table(i64 %i, i64 %x) {
  %slot = getelementptr [2 x ptr], ptr @callback_table, i64 0, i64 %i
  %f = load ptr, ptr %slot
  %r = call i64 %f(i64 %x)
  ret i64 %r
}
define i64 @callback_through_alias(i64 %x) {
  %r = call i64 @callback_alias(i64 %x)
  ret i64 %r
}
define ptr @callback_select(i1 zeroext %c) {
  %f = select i1 %c, ptr @callback_known_target, ptr @callback_other_target
  ret ptr %f
}
define zeroext i1 @callback_compare(ptr %f) {
  %c = icmp eq ptr %f, @callback_known_target
  ret i1 %c
}
define i64 @callback_integer() {
  ret i64 ptrtoint (ptr @callback_other_target to i64)
}
define zeroext i1 @callback_is_absent() {
  %c = icmp eq ptr @callback_absent, null
  ret i1 %c
}
