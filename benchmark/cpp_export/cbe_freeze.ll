; Reduced exporter regression for the LLVM freeze instruction.
; https://llvm.org/docs/LangRef.html#freeze-instruction
;
; freeze_*: a well defined operand is returned unchanged, also inside an
;   aggregate or a vector.
; stable_*: the operand is undef. Every function returns a number that is the
;   same for each value freeze may choose, as long as all uses see one value.
; loaded_i1: an i1 read from a byte that no i1 store wrote.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%pair = type { i32, i1 }
%mixed = type { i1, i8, i64, double, ptr, [3 x i16], %pair }
%grid = type [2 x [3 x %pair]]

declare ptr @malloc(i64)
declare void @free(ptr)

define zeroext i1 @freeze_i1(i1 zeroext %x) {
  %f = freeze i1 %x
  ret i1 %f
}
define zeroext i7 @freeze_i7(i7 zeroext %x) {
  %f = freeze i7 %x
  ret i7 %f
}
define zeroext i8 @freeze_i8(i8 zeroext %x) {
  %f = freeze i8 %x
  ret i8 %f
}
define zeroext i16 @freeze_i16(i16 zeroext %x) {
  %f = freeze i16 %x
  ret i16 %f
}
define i32 @freeze_i32(i32 %x) {
  %f = freeze i32 %x
  ret i32 %f
}
define zeroext i33 @freeze_i33(i33 zeroext %x) {
  %f = freeze i33 %x
  ret i33 %f
}
define i64 @freeze_i64(i64 %x) {
  %f = freeze i64 %x
  ret i64 %f
}
define float @freeze_float(float %x) {
  %f = freeze float %x
  ret float %f
}
define double @freeze_double(double %x) {
  %f = freeze double %x
  ret double %f
}
define ptr @freeze_ptr(ptr %x) {
  %f = freeze ptr %x
  ret ptr %f
}
define void @freeze_i128(ptr %out, ptr %in) {
  %x = load i128, ptr %in
  %f = freeze i128 %x
  store i128 %f, ptr %out
  ret void
}
define void @freeze_mixed(ptr %out, ptr %in) {
  %x = load %mixed, ptr %in
  %f = freeze %mixed %x
  store %mixed %f, ptr %out
  ret void
}
define void @freeze_grid(ptr %out, ptr %in) {
  %x = load %grid, ptr %in
  %f = freeze %grid %x
  store %grid %f, ptr %out
  ret void
}
define void @freeze_vector(ptr %out, ptr %in) {
  %x = load <4 x i32>, ptr %in
  %f = freeze <4 x i32> %x
  store <4 x i32> %f, ptr %out
  ret void
}
; Elements of a frozen <4 x i1>, widened so that memory holds whole integers.
define void @freeze_vector_i1(ptr %out, ptr %in) {
  %x = load <4 x i32>, ptr %in
  %odd = trunc <4 x i32> %x to <4 x i1>
  %f = freeze <4 x i1> %odd
  %wide = zext <4 x i1> %f to <4 x i32>
  store <4 x i32> %wide, ptr %out
  ret void
}

; (f & 1) + ((f ^ 1) & 1) is 1 for every single value f.
define i32 @stable_heap_i32() {
  %p = call ptr @malloc(i64 4)
  %v = load i32, ptr %p
  %f = freeze i32 %v
  call void @free(ptr %p)
  %a = and i32 %f, 1
  %n = xor i32 %f, 1
  %b = and i32 %n, 1
  %s = add i32 %a, %b
  ret i32 %s
}
define i32 @stable_stack_i32() {
  %slot = alloca i32
  %v = load i32, ptr %slot
  %f = freeze i32 %v
  %a = and i32 %f, 1
  %n = xor i32 %f, 1
  %b = and i32 %n, 1
  %s = add i32 %a, %b
  ret i32 %s
}
; The undef arrives through a PHI when %defined is false.
define i32 @stable_phi_i32(i1 zeroext %defined, i32 %x) {
entry:
  br i1 %defined, label %set, label %join
set:
  br label %join
join:
  %v = phi i32 [ %x, %set ], [ undef, %entry ]
  %f = freeze i32 %v
  %a = and i32 %f, 1
  %n = xor i32 %f, 1
  %b = and i32 %n, 1
  %s = add i32 %a, %b
  ret i32 %s
}
; zext(f) + zext(not f) is 1 for an i1; select agrees with zext.
define i32 @stable_heap_i1() {
  %p = call ptr @malloc(i64 1)
  %v = load i1, ptr %p
  %f = freeze i1 %v
  call void @free(ptr %p)
  %z = zext i1 %f to i32
  %not = xor i1 %f, true
  %nz = zext i1 %not to i32
  %sum = add i32 %z, %nz
  %picked = select i1 %f, i32 1, i32 0
  %same = icmp eq i32 %picked, %z
  %agree = zext i1 %same to i32
  %twice = shl i32 %agree, 1
  %r = or i32 %sum, %twice
  ret i32 %r
}
define i32 @loaded_i1(ptr %p) {
  %v = load i1, ptr %p
  %f = freeze i1 %v
  %z = zext i1 %f to i32
  %not = xor i1 %f, true
  %nz = zext i1 %not to i32
  %sum = add i32 %z, %nz
  %picked = select i1 %f, i32 1, i32 0
  %same = icmp eq i32 %picked, %z
  %agree = zext i1 %same to i32
  %twice = shl i32 %agree, 1
  %r = or i32 %sum, %twice
  ret i32 %r
}
; Only the i64 and the double of a %mixed are written. They must survive, and
; the unwritten i8, i1 and nested i32 must each be one value.
; Result bits: 1 written i64 kept, 2 written double kept, 4 i8 stable,
; 8 i1 stable, 16 nested i32 stable.
define i32 @stable_heap_mixed(i64 %a, double %b) {
  %p = call ptr @malloc(i64 48)
  %pa = getelementptr inbounds %mixed, ptr %p, i32 0, i32 2
  store i64 %a, ptr %pa
  %pb = getelementptr inbounds %mixed, ptr %p, i32 0, i32 3
  store double %b, ptr %pb
  %x = load %mixed, ptr %p
  %f = freeze %mixed %x
  call void @free(ptr %p)

  %fa = extractvalue %mixed %f, 2
  %keep.a = icmp eq i64 %fa, %a
  %r1 = zext i1 %keep.a to i32

  %fb = extractvalue %mixed %f, 3
  %bits.fb = bitcast double %fb to i64
  %bits.b = bitcast double %b to i64
  %keep.b = icmp eq i64 %bits.fb, %bits.b
  %zb = zext i1 %keep.b to i32
  %r2 = shl i32 %zb, 1

  %byte = extractvalue %mixed %f, 1
  %byte.a = and i8 %byte, 1
  %byte.n = xor i8 %byte, 1
  %byte.b = and i8 %byte.n, 1
  %byte.s = add i8 %byte.a, %byte.b
  %byte.ok = icmp eq i8 %byte.s, 1
  %zbyte = zext i1 %byte.ok to i32
  %r4 = shl i32 %zbyte, 2

  %flag = extractvalue %mixed %f, 0
  %flag.z = zext i1 %flag to i32
  %flag.not = xor i1 %flag, true
  %flag.nz = zext i1 %flag.not to i32
  %flag.s = add i32 %flag.z, %flag.nz
  %flag.ok = icmp eq i32 %flag.s, 1
  %zflag = zext i1 %flag.ok to i32
  %r8 = shl i32 %zflag, 3

  %word = extractvalue %mixed %f, 6, 0
  %word.a = and i32 %word, 1
  %word.n = xor i32 %word, 1
  %word.b = and i32 %word.n, 1
  %word.s = add i32 %word.a, %word.b
  %word.ok = icmp eq i32 %word.s, 1
  %zword = zext i1 %word.ok to i32
  %r16 = shl i32 %zword, 4

  %r12 = or i32 %r1, %r2
  %r48 = or i32 %r4, %r8
  %r = or i32 %r12, %r48
  %all = or i32 %r, %r16
  ret i32 %all
}
