; Second module of the thread-local regression (see cbe_thread_locals.ll).
; It defines the same linkonce_odr and weak_odr variables, so a program that
; links the C of both modules has each of them once only if the exporter
; writes them so that a linker merges them. Its internal thread-local
; tl_local has the name of the first module's and must stay a variable of
; its own.
;
; other_read writes tl_shared, tl_shared_init, tl_weak, shared_init,
; shared_zero and its own tl_local to out[0..5]. other_bump adds k to each.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

$tl_shared = comdat any
$tl_shared_init = comdat any
$shared_init = comdat any
$shared_zero = comdat any

@tl_shared = linkonce_odr thread_local global i64 0, comdat, align 8
@tl_shared_init = linkonce_odr thread_local global i64 11, comdat, align 8
@tl_weak = weak_odr thread_local global i64 13, align 8
@shared_init = linkonce_odr global i64 17, comdat, align 8
@shared_zero = linkonce_odr global i64 0, comdat, align 8
@tl_local = internal thread_local global i64 70, align 8

define void @other_read(ptr %out) {
  %v0 = load i64, ptr @tl_shared, align 8
  store i64 %v0, ptr %out, align 8
  %v1 = load i64, ptr @tl_shared_init, align 8
  %p1 = getelementptr inbounds i64, ptr %out, i64 1
  store i64 %v1, ptr %p1, align 8
  %v2 = load i64, ptr @tl_weak, align 8
  %p2 = getelementptr inbounds i64, ptr %out, i64 2
  store i64 %v2, ptr %p2, align 8
  %v3 = load i64, ptr @shared_init, align 8
  %p3 = getelementptr inbounds i64, ptr %out, i64 3
  store i64 %v3, ptr %p3, align 8
  %v4 = load i64, ptr @shared_zero, align 8
  %p4 = getelementptr inbounds i64, ptr %out, i64 4
  store i64 %v4, ptr %p4, align 8
  %v5 = load i64, ptr @tl_local, align 8
  %p5 = getelementptr inbounds i64, ptr %out, i64 5
  store i64 %v5, ptr %p5, align 8
  ret void
}

define void @other_bump(i64 %k) {
  %o0 = load i64, ptr @tl_shared, align 8
  %n0 = add i64 %o0, %k
  store i64 %n0, ptr @tl_shared, align 8
  %o1 = load i64, ptr @tl_shared_init, align 8
  %n1 = add i64 %o1, %k
  store i64 %n1, ptr @tl_shared_init, align 8
  %o2 = load i64, ptr @tl_weak, align 8
  %n2 = add i64 %o2, %k
  store i64 %n2, ptr @tl_weak, align 8
  %o3 = load i64, ptr @shared_init, align 8
  %n3 = add i64 %o3, %k
  store i64 %n3, ptr @shared_init, align 8
  %o4 = load i64, ptr @shared_zero, align 8
  %n4 = add i64 %o4, %k
  store i64 %n4, ptr @shared_zero, align 8
  %o5 = load i64, ptr @tl_local, align 8
  %n5 = add i64 %o5, %k
  store i64 %n5, ptr @tl_local, align 8
  ret void
}
