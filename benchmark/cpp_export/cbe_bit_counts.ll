; Reduced exporter regression for the bit-count intrinsics llvm.ctpop,
; llvm.ctlz and llvm.cttz, https://llvm.org/docs/LangRef.html#llvm-ctpop-intrinsic
;
; ctpop_*, ctlz_*, cttz_*: one call each, for i8, i16, i32 and i64. The second
;   argument of ctlz and cttz is false, so a zero operand gives the bit width.
; ctlz_nonzero_*, cttz_nonzero_*: the second argument is true, so LLVM leaves
;   the result for zero unspecified. The driver passes nonzero operands only.
; *_v4i32, *_v2i64: the same calls on vectors, through memory.
; grow_checks: bookkeeping in the shape of a buffer that doubles its capacity,
;   a ctpop in every iteration of a runtime loop and a ctlz when it grows.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define zeroext i8 @ctpop_i8(i8 zeroext %x) {
  %count = call i8 @llvm.ctpop.i8(i8 %x)
  ret i8 %count
}
define zeroext i8 @ctlz_i8(i8 zeroext %x) {
  %count = call i8 @llvm.ctlz.i8(i8 %x, i1 false)
  ret i8 %count
}
define zeroext i8 @ctlz_nonzero_i8(i8 zeroext %x) {
  %count = call i8 @llvm.ctlz.i8(i8 %x, i1 true)
  ret i8 %count
}
define zeroext i8 @cttz_i8(i8 zeroext %x) {
  %count = call i8 @llvm.cttz.i8(i8 %x, i1 false)
  ret i8 %count
}
define zeroext i8 @cttz_nonzero_i8(i8 zeroext %x) {
  %count = call i8 @llvm.cttz.i8(i8 %x, i1 true)
  ret i8 %count
}
define zeroext i16 @ctpop_i16(i16 zeroext %x) {
  %count = call i16 @llvm.ctpop.i16(i16 %x)
  ret i16 %count
}
define zeroext i16 @ctlz_i16(i16 zeroext %x) {
  %count = call i16 @llvm.ctlz.i16(i16 %x, i1 false)
  ret i16 %count
}
define zeroext i16 @ctlz_nonzero_i16(i16 zeroext %x) {
  %count = call i16 @llvm.ctlz.i16(i16 %x, i1 true)
  ret i16 %count
}
define zeroext i16 @cttz_i16(i16 zeroext %x) {
  %count = call i16 @llvm.cttz.i16(i16 %x, i1 false)
  ret i16 %count
}
define zeroext i16 @cttz_nonzero_i16(i16 zeroext %x) {
  %count = call i16 @llvm.cttz.i16(i16 %x, i1 true)
  ret i16 %count
}
define i32 @ctpop_i32(i32 %x) {
  %count = call i32 @llvm.ctpop.i32(i32 %x)
  ret i32 %count
}
define i32 @ctlz_i32(i32 %x) {
  %count = call i32 @llvm.ctlz.i32(i32 %x, i1 false)
  ret i32 %count
}
define i32 @ctlz_nonzero_i32(i32 %x) {
  %count = call i32 @llvm.ctlz.i32(i32 %x, i1 true)
  ret i32 %count
}
define i32 @cttz_i32(i32 %x) {
  %count = call i32 @llvm.cttz.i32(i32 %x, i1 false)
  ret i32 %count
}
define i32 @cttz_nonzero_i32(i32 %x) {
  %count = call i32 @llvm.cttz.i32(i32 %x, i1 true)
  ret i32 %count
}
define i64 @ctpop_i64(i64 %x) {
  %count = call i64 @llvm.ctpop.i64(i64 %x)
  ret i64 %count
}
define i64 @ctlz_i64(i64 %x) {
  %count = call i64 @llvm.ctlz.i64(i64 %x, i1 false)
  ret i64 %count
}
define i64 @ctlz_nonzero_i64(i64 %x) {
  %count = call i64 @llvm.ctlz.i64(i64 %x, i1 true)
  ret i64 %count
}
define i64 @cttz_i64(i64 %x) {
  %count = call i64 @llvm.cttz.i64(i64 %x, i1 false)
  ret i64 %count
}
define i64 @cttz_nonzero_i64(i64 %x) {
  %count = call i64 @llvm.cttz.i64(i64 %x, i1 true)
  ret i64 %count
}

define void @ctpop_v4i32(ptr %out, ptr %in) {
  %x = load <4 x i32>, ptr %in, align 4
  %count = call <4 x i32> @llvm.ctpop.v4i32(<4 x i32> %x)
  store <4 x i32> %count, ptr %out, align 4
  ret void
}
define void @ctlz_v4i32(ptr %out, ptr %in) {
  %x = load <4 x i32>, ptr %in, align 4
  %count = call <4 x i32> @llvm.ctlz.v4i32(<4 x i32> %x, i1 false)
  store <4 x i32> %count, ptr %out, align 4
  ret void
}
define void @cttz_v4i32(ptr %out, ptr %in) {
  %x = load <4 x i32>, ptr %in, align 4
  %count = call <4 x i32> @llvm.cttz.v4i32(<4 x i32> %x, i1 false)
  store <4 x i32> %count, ptr %out, align 4
  ret void
}
define void @ctpop_v2i64(ptr %out, ptr %in) {
  %x = load <2 x i64>, ptr %in, align 8
  %count = call <2 x i64> @llvm.ctpop.v2i64(<2 x i64> %x)
  store <2 x i64> %count, ptr %out, align 8
  ret void
}
define void @ctlz_v2i64(ptr %out, ptr %in) {
  %x = load <2 x i64>, ptr %in, align 8
  %count = call <2 x i64> @llvm.ctlz.v2i64(<2 x i64> %x, i1 false)
  store <2 x i64> %count, ptr %out, align 8
  ret void
}
define void @cttz_v2i64(ptr %out, ptr %in) {
  %x = load <2 x i64>, ptr %in, align 8
  %count = call <2 x i64> @llvm.cttz.v2i64(<2 x i64> %x, i1 false)
  store <2 x i64> %count, ptr %out, align 8
  ret void
}

; For every count i from 1 to n: when i has at most two bits set, add the
; capacity 8 * 2^(bits needed for i). n is at least 1 and below 2^59.
define i64 @grow_checks(i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 1, %entry ], [ %next, %latch ]
  %sum = phi i64 [ 0, %entry ], [ %sum.next, %latch ]
  %bits = call i64 @llvm.ctpop.i64(i64 %i)
  %few = icmp ult i64 %bits, 3
  br i1 %few, label %grow, label %latch
grow:
  %zeros = call i64 @llvm.ctlz.i64(i64 %i, i1 true)
  %width = sub nuw nsw i64 64, %zeros
  %capacity = shl i64 8, %width
  br label %latch
latch:
  %added = phi i64 [ %capacity, %grow ], [ 0, %loop ]
  %sum.next = add i64 %sum, %added
  %next = add nuw i64 %i, 1
  %more = icmp ule i64 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret i64 %sum.next
}

declare i8 @llvm.ctpop.i8(i8)
declare i8 @llvm.ctlz.i8(i8, i1 immarg)
declare i8 @llvm.cttz.i8(i8, i1 immarg)
declare i16 @llvm.ctpop.i16(i16)
declare i16 @llvm.ctlz.i16(i16, i1 immarg)
declare i16 @llvm.cttz.i16(i16, i1 immarg)
declare i32 @llvm.ctpop.i32(i32)
declare i32 @llvm.ctlz.i32(i32, i1 immarg)
declare i32 @llvm.cttz.i32(i32, i1 immarg)
declare i64 @llvm.ctpop.i64(i64)
declare i64 @llvm.ctlz.i64(i64, i1 immarg)
declare i64 @llvm.cttz.i64(i64, i1 immarg)
declare <4 x i32> @llvm.ctpop.v4i32(<4 x i32>)
declare <4 x i32> @llvm.ctlz.v4i32(<4 x i32>, i1 immarg)
declare <4 x i32> @llvm.cttz.v4i32(<4 x i32>, i1 immarg)
declare <2 x i64> @llvm.ctpop.v2i64(<2 x i64>)
declare <2 x i64> @llvm.ctlz.v2i64(<2 x i64>, i1 immarg)
declare <2 x i64> @llvm.cttz.v2i64(<2 x i64>, i1 immarg)
