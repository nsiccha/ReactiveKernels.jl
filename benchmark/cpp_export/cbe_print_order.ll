; Reduced exporter regression for the order of llvm-cbe's declarations.
; llvm-cbe writes the functions first. Meanwhile it collects a typedef for
; each call through a pointer, the structs and vectors the functions use, and
; a helper for each vector operation, and it prints them before the functions.
; Upstream printed the typedefs in the hash order of the calls' addresses and
; the rest in the order of the types' addresses, so the order followed the
; exporter's heap: the same module gave different C from run to run under
; address-space randomization, or with another malloc configuration or
; another environment. Each must follow the order in which the functions
; first use it.
;
; calls: eight calls through a pointer, each with its own typedef
;   l_fptr_1 ... l_fptr_8 of the same type, numbered in the order of the calls.
; use_b, use_a: a load of %b's struct, then of %a's, though %a is made first.
; vec_i32, vec_i64: a vector add of <4 x i32>, then of <2 x i64>, though
;   %vectors makes <2 x i64> first. Nothing uses %vectors.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%a = type { double, i32 }
%b = type { i32, double }
%vectors = type { <2 x i64>, <4 x i32> }

define void @calls(ptr %f, ptr %p) {
  call void %f(ptr %p, i32 1)
  call void %f(ptr %p, i32 2)
  call void %f(ptr %p, i32 3)
  call void %f(ptr %p, i32 4)
  call void %f(ptr %p, i32 5)
  call void %f(ptr %p, i32 6)
  call void %f(ptr %p, i32 7)
  call void %f(ptr %p, i32 8)
  ret void
}

define double @use_b(ptr %p) {
  %s = load %b, ptr %p, align 8
  %i = extractvalue %b %s, 0
  %x = extractvalue %b %s, 1
  %f = sitofp i32 %i to double
  %r = fsub double %x, %f
  ret double %r
}

define double @use_a(ptr %p) {
  %s = load %a, ptr %p, align 8
  %x = extractvalue %a %s, 0
  %i = extractvalue %a %s, 1
  %f = sitofp i32 %i to double
  %r = fadd double %x, %f
  ret double %r
}

define void @vec_i32(ptr %p, ptr %q) {
  %v = load <4 x i32>, ptr %p, align 16
  %w = load <4 x i32>, ptr %q, align 16
  %s = add <4 x i32> %v, %w
  store <4 x i32> %s, ptr %p, align 16
  ret void
}

define void @vec_i64(ptr %p, ptr %q) {
  %v = load <2 x i64>, ptr %p, align 16
  %w = load <2 x i64>, ptr %q, align 16
  %s = add <2 x i64> %v, %w
  store <2 x i64> %s, ptr %p, align 16
  ret void
}
