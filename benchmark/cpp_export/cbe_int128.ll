; Reduced exporter regression for 128-bit integers. LLVM's loop optimisations
; compute trip counts in i128, as umin and smax of sign- and zero-extended i64
; values, and the exported C must compile wherever the C compiler provides
; 128-bit integers, also where long has 32 bits (LLP64, 64-bit Windows).
; Upstream llvm-cbe used native 128-bit types only under __GNUC__ and __LP64__
; and otherwise a struct of two words whose operations call functions defined
; nowhere.
;
; trip_count: trunc(umin(smax(sext a + 1, sext b) - sext b, zext n)), frozen,
;   the form of the static Enzyme gradients' trip counts.
; compare: the ten integer comparisons of two i128 values, one bit each.
; minmax: umin, umax, smin and smax of two i128 values.
; multiply: the 128-bit products of two zero- and two sign-extended i64 values.
; shifts: shl, lshr and ashr of an i128 value.
; divide: udiv, urem, sdiv and srem of two i128 values.
; pair_field: an i128 after an i8 in a global struct, initialised by a 128-bit
;   constant and read at LLVM's byte offset 16, which needs the C type's
;   16-byte alignment.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; 3 * 2^64 + 7
@pair = internal global { i8, i128 } { i8 5, i128 55340232221128654855 }, align 16

declare i128 @llvm.umin.i128(i128, i128)
declare i128 @llvm.umax.i128(i128, i128)
declare i128 @llvm.smin.i128(i128, i128)
declare i128 @llvm.smax.i128(i128, i128)

define internal i128 @join(i64 %hi, i64 %lo) {
  %h = zext i64 %hi to i128
  %hs = shl i128 %h, 64
  %l = zext i64 %lo to i128
  %v = or i128 %hs, %l
  ret i128 %v
}

define i64 @trip_count(i64 %a, i64 %b, i64 %n) {
  %sa = sext i64 %a to i128
  %first = add i128 %sa, 1
  %sb = sext i64 %b to i128
  %hi = call i128 @llvm.smax.i128(i128 %first, i128 %sb)
  %span = sub i128 %hi, %sb
  %limit = zext i64 %n to i128
  %count = call i128 @llvm.umin.i128(i128 %span, i128 %limit)
  %frozen = freeze i128 %count
  %r = trunc i128 %frozen to i64
  ret i64 %r
}

define i64 @compare(i64 %ahi, i64 %alo, i64 %bhi, i64 %blo) {
  %a = call i128 @join(i64 %ahi, i64 %alo)
  %b = call i128 @join(i64 %bhi, i64 %blo)
  %c0 = icmp eq i128 %a, %b
  %c1 = icmp ne i128 %a, %b
  %c2 = icmp ult i128 %a, %b
  %c3 = icmp ule i128 %a, %b
  %c4 = icmp ugt i128 %a, %b
  %c5 = icmp uge i128 %a, %b
  %c6 = icmp slt i128 %a, %b
  %c7 = icmp sle i128 %a, %b
  %c8 = icmp sgt i128 %a, %b
  %c9 = icmp sge i128 %a, %b
  %z0 = zext i1 %c0 to i64
  %z1 = zext i1 %c1 to i64
  %z2 = zext i1 %c2 to i64
  %z3 = zext i1 %c3 to i64
  %z4 = zext i1 %c4 to i64
  %z5 = zext i1 %c5 to i64
  %z6 = zext i1 %c6 to i64
  %z7 = zext i1 %c7 to i64
  %z8 = zext i1 %c8 to i64
  %z9 = zext i1 %c9 to i64
  %s1 = shl i64 %z1, 1
  %s2 = shl i64 %z2, 2
  %s3 = shl i64 %z3, 3
  %s4 = shl i64 %z4, 4
  %s5 = shl i64 %z5, 5
  %s6 = shl i64 %z6, 6
  %s7 = shl i64 %z7, 7
  %s8 = shl i64 %z8, 8
  %s9 = shl i64 %z9, 9
  %r1 = or i64 %z0, %s1
  %r2 = or i64 %r1, %s2
  %r3 = or i64 %r2, %s3
  %r4 = or i64 %r3, %s4
  %r5 = or i64 %r4, %s5
  %r6 = or i64 %r5, %s6
  %r7 = or i64 %r6, %s7
  %r8 = or i64 %r7, %s8
  %r9 = or i64 %r8, %s9
  ret i64 %r9
}

define void @minmax(i64 %ahi, i64 %alo, i64 %bhi, i64 %blo, ptr %out) {
  %a = call i128 @join(i64 %ahi, i64 %alo)
  %b = call i128 @join(i64 %bhi, i64 %blo)
  %umin = call i128 @llvm.umin.i128(i128 %a, i128 %b)
  %umax = call i128 @llvm.umax.i128(i128 %a, i128 %b)
  %smin = call i128 @llvm.smin.i128(i128 %a, i128 %b)
  %smax = call i128 @llvm.smax.i128(i128 %a, i128 %b)
  store i128 %umin, ptr %out, align 16
  %p1 = getelementptr inbounds i8, ptr %out, i64 16
  store i128 %umax, ptr %p1, align 16
  %p2 = getelementptr inbounds i8, ptr %out, i64 32
  store i128 %smin, ptr %p2, align 16
  %p3 = getelementptr inbounds i8, ptr %out, i64 48
  store i128 %smax, ptr %p3, align 16
  ret void
}

define void @multiply(i64 %a, i64 %b, ptr %out) {
  %za = zext i64 %a to i128
  %zb = zext i64 %b to i128
  %u = mul i128 %za, %zb
  %sa = sext i64 %a to i128
  %sb = sext i64 %b to i128
  %s = mul nsw i128 %sa, %sb
  store i128 %u, ptr %out, align 16
  %p1 = getelementptr inbounds i8, ptr %out, i64 16
  store i128 %s, ptr %p1, align 16
  ret void
}

define void @shifts(i64 %hi, i64 %lo, i64 %by, ptr %out) {
  %a = call i128 @join(i64 %hi, i64 %lo)
  %b = zext i64 %by to i128
  %shl = shl i128 %a, %b
  %lshr = lshr i128 %a, %b
  %ashr = ashr i128 %a, %b
  store i128 %shl, ptr %out, align 16
  %p1 = getelementptr inbounds i8, ptr %out, i64 16
  store i128 %lshr, ptr %p1, align 16
  %p2 = getelementptr inbounds i8, ptr %out, i64 32
  store i128 %ashr, ptr %p2, align 16
  ret void
}

define void @divide(i64 %ahi, i64 %alo, i64 %bhi, i64 %blo, ptr %out) {
  %a = call i128 @join(i64 %ahi, i64 %alo)
  %b = call i128 @join(i64 %bhi, i64 %blo)
  %udiv = udiv i128 %a, %b
  %urem = urem i128 %a, %b
  %sdiv = sdiv i128 %a, %b
  %srem = srem i128 %a, %b
  store i128 %udiv, ptr %out, align 16
  %p1 = getelementptr inbounds i8, ptr %out, i64 16
  store i128 %urem, ptr %p1, align 16
  %p2 = getelementptr inbounds i8, ptr %out, i64 32
  store i128 %sdiv, ptr %p2, align 16
  %p3 = getelementptr inbounds i8, ptr %out, i64 48
  store i128 %srem, ptr %p3, align 16
  ret void
}

define i64 @pair_field(i64 %x, ptr %out) {
  %tag = load i8, ptr @pair, align 16
  %field = getelementptr inbounds i8, ptr @pair, i64 16
  %v = load i128, ptr %field, align 16
  %zx = zext i64 %x to i128
  %sum = add i128 %v, %zx
  store i128 %sum, ptr %out, align 16
  %r = zext i8 %tag to i64
  ret i64 %r
}
