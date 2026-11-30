; Reduced exporter regression for vectors of i1: llvm.experimental.cttz.elts,
; https://llvm.org/docs/LangRef.html#llvm-experimental-cttz-elts-intrinsic,
; bitcasts between such a vector and an integer or another vector, and the
; vector sext and trunc that create and read one.
;
; cttz_elts_*: the index of the first element, from element 0, that is not
;   zero, and the element count for an all-zero vector. The second argument is
;   false, except in cttz_elts_nonzero_v16i1, where LLVM leaves the result for
;   an all-zero vector poison; the driver passes it nonzero masks only.
; mask_v*i1: the mask of bytes that are not zero, bitcast to an integer.
; unmask_i16, mask_bytes, unmask_bytes: an integer or a vector of two bytes
;   bitcast to a vector of i1, or that vector bitcast to the two bytes.
; sext_v4i1, trunc_v4i1: a vector of i1 extended to all ones, or the low bit
;   of each element taken.
; first_zero: the index of the first zero byte, or n. Its vector loop has the
;   shape LLVM's vectorizer gives a loop with an early exit (vector.early.exit):
;   it tests a mask through a bitcast to i16 and finds the exiting lane with
;   llvm.experimental.cttz.elts and a variable extractelement. It returns -2 if
;   that lane did not exit.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i64 @cttz_elts_v16i1(ptr %p) {
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp ne <16 x i8> %v, zeroinitializer
  %r = call i64 @llvm.experimental.cttz.elts.i64.v16i1(<16 x i1> %m, i1 false)
  ret i64 %r
}
define i64 @cttz_elts_nonzero_v16i1(ptr %p) {
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp ne <16 x i8> %v, zeroinitializer
  %r = call i64 @llvm.experimental.cttz.elts.i64.v16i1(<16 x i1> %m, i1 true)
  ret i64 %r
}
define i64 @cttz_elts_v64i1(ptr %p) {
  %v = load <64 x i8>, ptr %p, align 1
  %m = icmp ne <64 x i8> %v, zeroinitializer
  %r = call i64 @llvm.experimental.cttz.elts.i64.v64i1(<64 x i1> %m, i1 false)
  ret i64 %r
}
define i32 @cttz_elts_v4i32(ptr %p) {
  %v = load <4 x i32>, ptr %p, align 1
  %r = call i32 @llvm.experimental.cttz.elts.i32.v4i32(<4 x i32> %v, i1 false)
  ret i32 %r
}
define zeroext i8 @cttz_elts_v8i8(ptr %p) {
  %v = load <8 x i8>, ptr %p, align 1
  %r = call i8 @llvm.experimental.cttz.elts.i8.v8i8(<8 x i8> %v, i1 false)
  ret i8 %r
}

define zeroext i8 @mask_v8i1(ptr %p) {
  %v = load <8 x i8>, ptr %p, align 1
  %m = icmp ne <8 x i8> %v, zeroinitializer
  %b = bitcast <8 x i1> %m to i8
  ret i8 %b
}
define zeroext i16 @mask_v16i1(ptr %p) {
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp ne <16 x i8> %v, zeroinitializer
  %b = bitcast <16 x i1> %m to i16
  ret i16 %b
}
define i32 @mask_v32i1(ptr %p) {
  %v = load <32 x i8>, ptr %p, align 1
  %m = icmp ne <32 x i8> %v, zeroinitializer
  %b = bitcast <32 x i1> %m to i32
  ret i32 %b
}
define i64 @mask_v64i1(ptr %p) {
  %v = load <64 x i8>, ptr %p, align 1
  %m = icmp ne <64 x i8> %v, zeroinitializer
  %b = bitcast <64 x i1> %m to i64
  ret i64 %b
}
define void @unmask_i16(ptr %out, i16 zeroext %x) {
  %m = bitcast i16 %x to <16 x i1>
  %v = zext <16 x i1> %m to <16 x i8>
  store <16 x i8> %v, ptr %out, align 1
  ret void
}
define void @mask_bytes(ptr %out, ptr %p) {
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp ne <16 x i8> %v, zeroinitializer
  %b = bitcast <16 x i1> %m to <2 x i8>
  store <2 x i8> %b, ptr %out, align 1
  ret void
}
define void @unmask_bytes(ptr %out, ptr %p) {
  %b = load <2 x i8>, ptr %p, align 1
  %m = bitcast <2 x i8> %b to <16 x i1>
  %v = zext <16 x i1> %m to <16 x i8>
  store <16 x i8> %v, ptr %out, align 1
  ret void
}
define void @sext_v4i1(ptr %out, ptr %p) {
  %v = load <4 x i32>, ptr %p, align 1
  %m = icmp ne <4 x i32> %v, zeroinitializer
  %s = sext <4 x i1> %m to <4 x i32>
  store <4 x i32> %s, ptr %out, align 1
  ret void
}
define void @trunc_v4i1(ptr %out, ptr %p) {
  %v = load <4 x i32>, ptr %p, align 1
  %m = trunc <4 x i32> %v to <4 x i1>
  %z = zext <4 x i1> %m to <4 x i32>
  store <4 x i32> %z, ptr %out, align 1
  ret void
}

define i64 @first_zero(ptr %p, i64 %n) {
entry:
  %n.vec = and i64 %n, -16
  %short = icmp eq i64 %n.vec, 0
  br i1 %short, label %scalar.ph, label %vector.body

vector.body:
  %index = phi i64 [ 0, %entry ], [ %index.next, %vector.body ]
  %address = getelementptr inbounds i8, ptr %p, i64 %index
  %v = load <16 x i8>, ptr %address, align 1
  %nonzero = icmp ne <16 x i8> %v, zeroinitializer
  %zero = xor <16 x i1> %nonzero, splat (i1 true)
  %bits = bitcast <16 x i1> %zero to i16
  %any = icmp ne i16 %bits, 0
  %index.next = add nuw i64 %index, 16
  %done = icmp eq i64 %index.next, %n.vec
  %leave = or i1 %any, %done
  br i1 %leave, label %middle.split, label %vector.body

middle.split:
  br i1 %any, label %vector.early.exit, label %scalar.ph

vector.early.exit:
  %first.active.lane = call i64 @llvm.experimental.cttz.elts.i64.v16i1(<16 x i1> %zero, i1 true)
  %lane.nonzero = extractelement <16 x i1> %nonzero, i64 %first.active.lane
  %found = add i64 %index, %first.active.lane
  %checked = select i1 %lane.nonzero, i64 -2, i64 %found
  ret i64 %checked

scalar.ph:
  %start = phi i64 [ 0, %entry ], [ %n.vec, %middle.split ]
  br label %scalar.loop

scalar.loop:
  %i = phi i64 [ %start, %scalar.ph ], [ %i.next, %scalar.body ]
  %end = icmp eq i64 %i, %n
  br i1 %end, label %not.found, label %scalar.body

scalar.body:
  %element = getelementptr inbounds i8, ptr %p, i64 %i
  %byte = load i8, ptr %element, align 1
  %is.zero = icmp eq i8 %byte, 0
  %i.next = add nuw i64 %i, 1
  br i1 %is.zero, label %found.scalar, label %scalar.loop

found.scalar:
  ret i64 %i

not.found:
  ret i64 %n
}

declare i64 @llvm.experimental.cttz.elts.i64.v16i1(<16 x i1>, i1 immarg)
declare i64 @llvm.experimental.cttz.elts.i64.v64i1(<64 x i1>, i1 immarg)
declare i32 @llvm.experimental.cttz.elts.i32.v4i32(<4 x i32>, i1 immarg)
declare i8 @llvm.experimental.cttz.elts.i8.v8i8(<8 x i8>, i1 immarg)
