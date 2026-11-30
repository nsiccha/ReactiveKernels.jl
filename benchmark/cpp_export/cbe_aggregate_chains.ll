; Reduced exporter regression for chains of insertvalue instructions.
; https://llvm.org/docs/LangRef.html#insertvalue-instruction
;
; LLVM builds a structure one field at a time: each insertvalue takes the
; previous one as its aggregate. Enzyme builds its reverse-pass tapes this way.
;
; wide_chain: 67 insertvalues fill a 536-byte structure. The exported C must
;   not hold one copy of the structure per insertvalue; the check script
;   compares its stack frame with the structure's size.
; shared_member: a member of a chain has a second use, which must still see
;   the member's own value after the chain continues.
; loop_chain: the chain's first members are outside a loop, the rest inside.
;   Every iteration must start again from the value built outside the loop.
; branch_chain: two chains continue one shared member in different blocks.
; phi_chain: a chain's result flows around a loop through a phi, and each
;   iteration's chain starts from the previous iteration's result.
; nested_chain: insertvalue with several indices into nested aggregates.
; empty_chain: inserting an empty structure leaves the aggregate unchanged.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%tail = type { double, i1 }
%wide = type { [64 x double], i64, %tail }
%triple = type { i64, i64, i64 }
%cell = type { i32, [3 x i16] }
%nest = type { [2 x %cell], double }
%holed = type { i32, {}, i32 }

define void @wide_chain(ptr %out, double %x) {
  %w0 = insertvalue %wide poison, double %x, 0, 0
  %w1 = insertvalue %wide %w0, double 1.5, 0, 1
  %w2 = insertvalue %wide %w1, double 2.5, 0, 2
  %w3 = insertvalue %wide %w2, double 3.5, 0, 3
  %w4 = insertvalue %wide %w3, double 4.5, 0, 4
  %w5 = insertvalue %wide %w4, double 5.5, 0, 5
  %w6 = insertvalue %wide %w5, double 6.5, 0, 6
  %w7 = insertvalue %wide %w6, double 7.5, 0, 7
  %w8 = insertvalue %wide %w7, double 8.5, 0, 8
  %w9 = insertvalue %wide %w8, double 9.5, 0, 9
  %w10 = insertvalue %wide %w9, double 10.5, 0, 10
  %w11 = insertvalue %wide %w10, double 11.5, 0, 11
  %w12 = insertvalue %wide %w11, double 12.5, 0, 12
  %w13 = insertvalue %wide %w12, double 13.5, 0, 13
  %w14 = insertvalue %wide %w13, double 14.5, 0, 14
  %w15 = insertvalue %wide %w14, double 15.5, 0, 15
  %w16 = insertvalue %wide %w15, double 16.5, 0, 16
  %w17 = insertvalue %wide %w16, double 17.5, 0, 17
  %w18 = insertvalue %wide %w17, double 18.5, 0, 18
  %w19 = insertvalue %wide %w18, double 19.5, 0, 19
  %w20 = insertvalue %wide %w19, double 20.5, 0, 20
  %w21 = insertvalue %wide %w20, double 21.5, 0, 21
  %w22 = insertvalue %wide %w21, double 22.5, 0, 22
  %w23 = insertvalue %wide %w22, double 23.5, 0, 23
  %w24 = insertvalue %wide %w23, double 24.5, 0, 24
  %w25 = insertvalue %wide %w24, double 25.5, 0, 25
  %w26 = insertvalue %wide %w25, double 26.5, 0, 26
  %w27 = insertvalue %wide %w26, double 27.5, 0, 27
  %w28 = insertvalue %wide %w27, double 28.5, 0, 28
  %w29 = insertvalue %wide %w28, double 29.5, 0, 29
  %w30 = insertvalue %wide %w29, double 30.5, 0, 30
  %w31 = insertvalue %wide %w30, double 31.5, 0, 31
  %w32 = insertvalue %wide %w31, double 32.5, 0, 32
  %w33 = insertvalue %wide %w32, double 33.5, 0, 33
  %w34 = insertvalue %wide %w33, double 34.5, 0, 34
  %w35 = insertvalue %wide %w34, double 35.5, 0, 35
  %w36 = insertvalue %wide %w35, double 36.5, 0, 36
  %w37 = insertvalue %wide %w36, double 37.5, 0, 37
  %w38 = insertvalue %wide %w37, double 38.5, 0, 38
  %w39 = insertvalue %wide %w38, double 39.5, 0, 39
  %w40 = insertvalue %wide %w39, double 40.5, 0, 40
  %w41 = insertvalue %wide %w40, double 41.5, 0, 41
  %w42 = insertvalue %wide %w41, double 42.5, 0, 42
  %w43 = insertvalue %wide %w42, double 43.5, 0, 43
  %w44 = insertvalue %wide %w43, double 44.5, 0, 44
  %w45 = insertvalue %wide %w44, double 45.5, 0, 45
  %w46 = insertvalue %wide %w45, double 46.5, 0, 46
  %w47 = insertvalue %wide %w46, double 47.5, 0, 47
  %w48 = insertvalue %wide %w47, double 48.5, 0, 48
  %w49 = insertvalue %wide %w48, double 49.5, 0, 49
  %w50 = insertvalue %wide %w49, double 50.5, 0, 50
  %w51 = insertvalue %wide %w50, double 51.5, 0, 51
  %w52 = insertvalue %wide %w51, double 52.5, 0, 52
  %w53 = insertvalue %wide %w52, double 53.5, 0, 53
  %w54 = insertvalue %wide %w53, double 54.5, 0, 54
  %w55 = insertvalue %wide %w54, double 55.5, 0, 55
  %w56 = insertvalue %wide %w55, double 56.5, 0, 56
  %w57 = insertvalue %wide %w56, double 57.5, 0, 57
  %w58 = insertvalue %wide %w57, double 58.5, 0, 58
  %w59 = insertvalue %wide %w58, double 59.5, 0, 59
  %w60 = insertvalue %wide %w59, double 60.5, 0, 60
  %w61 = insertvalue %wide %w60, double 61.5, 0, 61
  %w62 = insertvalue %wide %w61, double 62.5, 0, 62
  %twice = fmul double %x, 2.0
  %w63 = insertvalue %wide %w62, double %twice, 0, 63
  %w64 = insertvalue %wide %w63, i64 64, 1
  %w65 = insertvalue %wide %w64, double -1.0, 2, 0
  %w66 = insertvalue %wide %w65, i1 true, 2, 1
  store %wide %w66, ptr %out
  ret void
}

define void @shared_member(ptr %first, ptr %second, i64 %a, i64 %b) {
  %t0 = insertvalue %triple poison, i64 %a, 0
  %t1 = insertvalue %triple %t0, i64 %b, 1
  %t2 = insertvalue %triple %t1, i64 3, 2
  %t3 = insertvalue %triple %t1, i64 4, 2
  store %triple %t2, ptr %first
  store %triple %t3, ptr %second
  ret void
}

define void @loop_chain(ptr %out, i64 %n) {
entry:
  %r0 = insertvalue %triple poison, i64 100, 0
  %r1 = insertvalue %triple %r0, i64 200, 1
  %r2 = insertvalue %triple %r1, i64 300, 2
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %m0 = insertvalue %triple %r2, i64 %i, 0
  %square = mul i64 %i, %i
  %m1 = insertvalue %triple %m0, i64 %square, 1
  %slot = getelementptr %triple, ptr %out, i64 %i
  store %triple %m1, ptr %slot
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

define void @branch_chain(ptr %out, i1 zeroext %c, i64 %x) {
entry:
  %b0 = insertvalue %triple poison, i64 %x, 0
  br i1 %c, label %yes, label %no
yes:
  %y1 = insertvalue %triple %b0, i64 1, 1
  %y2 = insertvalue %triple %y1, i64 11, 2
  br label %join
no:
  %n1 = insertvalue %triple %b0, i64 2, 1
  %n2 = insertvalue %triple %n1, i64 22, 2
  br label %join
join:
  %p = phi %triple [ %y2, %yes ], [ %n2, %no ]
  store %triple %p, ptr %out
  ret void
}

define void @phi_chain(ptr %out, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %acc = phi %triple [ zeroinitializer, %entry ], [ %a2, %loop ]
  %f0 = extractvalue %triple %acc, 0
  %f1 = extractvalue %triple %acc, 1
  %s0 = add i64 %f0, %i
  %s1 = add i64 %f1, 1
  %a0 = insertvalue %triple %acc, i64 %s0, 0
  %a1 = insertvalue %triple %a0, i64 %s1, 1
  %a2 = insertvalue %triple %a1, i64 %i, 2
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  store %triple %a2, ptr %out
  ret void
}

define void @nested_chain(ptr %out, i32 %a, i16 %b) {
  %c0 = insertvalue %nest poison, i32 %a, 0, 0, 0
  %c1 = insertvalue %nest %c0, i16 %b, 0, 0, 1, 0
  %c2 = insertvalue %nest %c1, i16 2, 0, 0, 1, 1
  %c3 = insertvalue %nest %c2, i16 3, 0, 0, 1, 2
  %cell = insertvalue %cell { i32 7, [3 x i16] [i16 8, i16 9, i16 10] }, i16 %b, 1, 2
  %c4 = insertvalue %nest %c3, %cell %cell, 0, 1
  %c5 = insertvalue %nest %c4, i32 %a, 0, 1, 0
  %c6 = insertvalue %nest %c5, double 0.25, 1
  store %nest %c6, ptr %out
  ret void
}

define void @empty_chain(ptr %out, i32 %a, i32 %b) {
  %e0 = insertvalue %holed poison, i32 %a, 0
  %e1 = insertvalue %holed %e0, {} {}, 1
  %e2 = insertvalue %holed %e1, i32 %b, 2
  store %holed %e2, ptr %out
  ret void
}
