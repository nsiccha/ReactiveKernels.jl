; Reduced exporter regression for thread-local variables and for variables
; that every translation unit may define (linkonce_odr). It is linked with
; cbe_thread_locals_other.ll, which defines the same shared variables.
;
; Thread-local variables of every linkage: an external declaration, which the
; driver defines; external definitions with and without an initializer;
; internal ones, which cbe_thread_locals_other.ll also has under the same
; name; linkonce_odr ones in a comdat, as Enzyme's allocation pool keeps its
; state (@__enzyme_pool1_state); and a weak_odr one. tl_bump reaches each of
; them through llvm.threadlocal.address, as Clang emits every access to a
; C or C++ thread-local variable, and tl_read loads each directly, as Enzyme
; does. shared_init and shared_zero are linkonce_odr variables that are not
; thread-local, with and without an initializer.
;
; tl_read writes the values to out[0..9] in the order the globals are listed.
; tl_bump adds k to each thread-local variable.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

$tl_shared = comdat any
$tl_shared_init = comdat any
$shared_init = comdat any
$shared_zero = comdat any

@tl_extern = external thread_local global i64, align 8
@tl_visible = thread_local global i64 5, align 8
@tl_visible_zero = thread_local global i64 0, align 8
@tl_local = internal thread_local global i64 7, align 8
@tl_local_zero = internal thread_local global i64 0, align 8
@tl_shared = linkonce_odr thread_local global i64 0, comdat, align 8
@tl_shared_init = linkonce_odr thread_local global i64 11, comdat, align 8
@tl_weak = weak_odr thread_local global i64 13, align 8
@shared_init = linkonce_odr global i64 17, comdat, align 8
@shared_zero = linkonce_odr global i64 0, comdat, align 8

define void @tl_read(ptr %out) {
  %v0 = load i64, ptr @tl_extern, align 8
  store i64 %v0, ptr %out, align 8
  %v1 = load i64, ptr @tl_visible, align 8
  %p1 = getelementptr inbounds i64, ptr %out, i64 1
  store i64 %v1, ptr %p1, align 8
  %v2 = load i64, ptr @tl_visible_zero, align 8
  %p2 = getelementptr inbounds i64, ptr %out, i64 2
  store i64 %v2, ptr %p2, align 8
  %v3 = load i64, ptr @tl_local, align 8
  %p3 = getelementptr inbounds i64, ptr %out, i64 3
  store i64 %v3, ptr %p3, align 8
  %v4 = load i64, ptr @tl_local_zero, align 8
  %p4 = getelementptr inbounds i64, ptr %out, i64 4
  store i64 %v4, ptr %p4, align 8
  %v5 = load i64, ptr @tl_shared, align 8
  %p5 = getelementptr inbounds i64, ptr %out, i64 5
  store i64 %v5, ptr %p5, align 8
  %v6 = load i64, ptr @tl_shared_init, align 8
  %p6 = getelementptr inbounds i64, ptr %out, i64 6
  store i64 %v6, ptr %p6, align 8
  %v7 = load i64, ptr @tl_weak, align 8
  %p7 = getelementptr inbounds i64, ptr %out, i64 7
  store i64 %v7, ptr %p7, align 8
  %v8 = load i64, ptr @shared_init, align 8
  %p8 = getelementptr inbounds i64, ptr %out, i64 8
  store i64 %v8, ptr %p8, align 8
  %v9 = load i64, ptr @shared_zero, align 8
  %p9 = getelementptr inbounds i64, ptr %out, i64 9
  store i64 %v9, ptr %p9, align 8
  ret void
}

define void @tl_bump(i64 %k) {
  %a0 = call ptr @llvm.threadlocal.address.p0(ptr @tl_extern)
  %o0 = load i64, ptr %a0, align 8
  %n0 = add i64 %o0, %k
  store i64 %n0, ptr %a0, align 8
  %a1 = call ptr @llvm.threadlocal.address.p0(ptr @tl_visible)
  %o1 = load i64, ptr %a1, align 8
  %n1 = add i64 %o1, %k
  store i64 %n1, ptr %a1, align 8
  %a2 = call ptr @llvm.threadlocal.address.p0(ptr @tl_visible_zero)
  %o2 = load i64, ptr %a2, align 8
  %n2 = add i64 %o2, %k
  store i64 %n2, ptr %a2, align 8
  %a3 = call ptr @llvm.threadlocal.address.p0(ptr @tl_local)
  %o3 = load i64, ptr %a3, align 8
  %n3 = add i64 %o3, %k
  store i64 %n3, ptr %a3, align 8
  %a4 = call ptr @llvm.threadlocal.address.p0(ptr @tl_local_zero)
  %o4 = load i64, ptr %a4, align 8
  %n4 = add i64 %o4, %k
  store i64 %n4, ptr %a4, align 8
  %a5 = call ptr @llvm.threadlocal.address.p0(ptr @tl_shared)
  %o5 = load i64, ptr %a5, align 8
  %n5 = add i64 %o5, %k
  store i64 %n5, ptr %a5, align 8
  %a6 = call ptr @llvm.threadlocal.address.p0(ptr @tl_shared_init)
  %o6 = load i64, ptr %a6, align 8
  %n6 = add i64 %o6, %k
  store i64 %n6, ptr %a6, align 8
  %a7 = call ptr @llvm.threadlocal.address.p0(ptr @tl_weak)
  %o7 = load i64, ptr %a7, align 8
  %n7 = add i64 %o7, %k
  store i64 %n7, ptr %a7, align 8
  ret void
}

declare ptr @llvm.threadlocal.address.p0(ptr)
