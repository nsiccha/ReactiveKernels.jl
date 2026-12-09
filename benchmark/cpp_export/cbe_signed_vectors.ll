; Reduced exporter regression for the vector operations whose result depends on
; the sign of their integer elements: sdiv, srem and ashr
; (https://llvm.org/docs/LangRef.html#sdiv-instruction, #srem-instruction,
; #ashr-instruction), the four signed comparisons of icmp
; (#icmp-instruction), and sext, sitofp and fptosi (#sext-to-instruction,
; #sitofp-to-instruction, #fptosi-to-instruction).
; llvm-cbe writes a vector as a struct with an array of the unsigned C
; integer of its width (struct l_vector_4_uint32_t) and each of these
; operations as a helper that computes one element at a time. Upstream
; computed every element on that unsigned type, so a negative element gave a
; wrong result without any diagnostic: sdiv <2 x i64> of -7 by 2 gave
; 9223372036854775804, icmp slt said -1 < 0 is false, sext <4 x i8> -1 to i32
; gave 255, sitofp of i32 -1 gave 4294967295.0, and fptosi of -1.0 converted a
; negative double to an unsigned integer, which C leaves undefined. The scalar
; forms of the same instructions already cast their operands to the signed
; type.
;
; div_*: sdiv, srem, udiv and urem of two vectors, at out, out + 16, out + 32
;   and out + 48.
; shift_*: ashr and lshr by a vector of amounts, and ashr by a constant vector
;   of amounts, at out, out + 16 and out + 32.
; cmp_*: the ten integer predicates, each result zero-extended to i8, at
;   out + 16 * k for predicate k in the order slt sle sgt sge ult ule ugt uge
;   eq ne.
; sext_*, sitofp_*, fptosi_*: four elements converted.
; cmp_ptr: slt and ult between two vectors of pointers, zero-extended to i8.
; The unsigned forms, eq and ne are controls that upstream already exported
; correctly. No operand is UB or poison in LLVM: no division by zero, no
; division of the minimum by -1, no shift by the width or more, and no
; conversion of a value out of range.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @div_v16i8(ptr %a, ptr %b, ptr %out) {
  %x = load <16 x i8>, ptr %a, align 16
  %y = load <16 x i8>, ptr %b, align 16
  %r0 = sdiv <16 x i8> %x, %y
  store <16 x i8> %r0, ptr %out, align 16
  %r1 = srem <16 x i8> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <16 x i8> %r1, ptr %o1, align 16
  %r2 = udiv <16 x i8> %x, %y
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <16 x i8> %r2, ptr %o2, align 16
  %r3 = urem <16 x i8> %x, %y
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <16 x i8> %r3, ptr %o3, align 16
  ret void
}

define void @shift_v16i8(ptr %a, ptr %b, ptr %out) {
  %x = load <16 x i8>, ptr %a, align 16
  %y = load <16 x i8>, ptr %b, align 16
  %r0 = ashr <16 x i8> %x, %y
  store <16 x i8> %r0, ptr %out, align 16
  %r1 = lshr <16 x i8> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <16 x i8> %r1, ptr %o1, align 16
  %r2 = ashr <16 x i8> %x, <i8 7, i8 0, i8 7, i8 2, i8 5, i8 0, i8 3, i8 6, i8 1, i8 4, i8 7, i8 2, i8 5, i8 0, i8 3, i8 6>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <16 x i8> %r2, ptr %o2, align 16
  ret void
}

define void @cmp_v16i8(ptr %a, ptr %b, ptr %out) {
  %x = load <16 x i8>, ptr %a, align 16
  %y = load <16 x i8>, ptr %b, align 16
  %c0 = icmp slt <16 x i8> %x, %y
  %z0 = zext <16 x i1> %c0 to <16 x i8>
  %o0 = getelementptr inbounds i8, ptr %out, i64 0
  store <16 x i8> %z0, ptr %o0, align 1
  %c1 = icmp sle <16 x i8> %x, %y
  %z1 = zext <16 x i1> %c1 to <16 x i8>
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <16 x i8> %z1, ptr %o1, align 1
  %c2 = icmp sgt <16 x i8> %x, %y
  %z2 = zext <16 x i1> %c2 to <16 x i8>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <16 x i8> %z2, ptr %o2, align 1
  %c3 = icmp sge <16 x i8> %x, %y
  %z3 = zext <16 x i1> %c3 to <16 x i8>
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <16 x i8> %z3, ptr %o3, align 1
  %c4 = icmp ult <16 x i8> %x, %y
  %z4 = zext <16 x i1> %c4 to <16 x i8>
  %o4 = getelementptr inbounds i8, ptr %out, i64 64
  store <16 x i8> %z4, ptr %o4, align 1
  %c5 = icmp ule <16 x i8> %x, %y
  %z5 = zext <16 x i1> %c5 to <16 x i8>
  %o5 = getelementptr inbounds i8, ptr %out, i64 80
  store <16 x i8> %z5, ptr %o5, align 1
  %c6 = icmp ugt <16 x i8> %x, %y
  %z6 = zext <16 x i1> %c6 to <16 x i8>
  %o6 = getelementptr inbounds i8, ptr %out, i64 96
  store <16 x i8> %z6, ptr %o6, align 1
  %c7 = icmp uge <16 x i8> %x, %y
  %z7 = zext <16 x i1> %c7 to <16 x i8>
  %o7 = getelementptr inbounds i8, ptr %out, i64 112
  store <16 x i8> %z7, ptr %o7, align 1
  %c8 = icmp eq <16 x i8> %x, %y
  %z8 = zext <16 x i1> %c8 to <16 x i8>
  %o8 = getelementptr inbounds i8, ptr %out, i64 128
  store <16 x i8> %z8, ptr %o8, align 1
  %c9 = icmp ne <16 x i8> %x, %y
  %z9 = zext <16 x i1> %c9 to <16 x i8>
  %o9 = getelementptr inbounds i8, ptr %out, i64 144
  store <16 x i8> %z9, ptr %o9, align 1
  ret void
}

define void @div_v8i16(ptr %a, ptr %b, ptr %out) {
  %x = load <8 x i16>, ptr %a, align 16
  %y = load <8 x i16>, ptr %b, align 16
  %r0 = sdiv <8 x i16> %x, %y
  store <8 x i16> %r0, ptr %out, align 16
  %r1 = srem <8 x i16> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <8 x i16> %r1, ptr %o1, align 16
  %r2 = udiv <8 x i16> %x, %y
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <8 x i16> %r2, ptr %o2, align 16
  %r3 = urem <8 x i16> %x, %y
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <8 x i16> %r3, ptr %o3, align 16
  ret void
}

define void @shift_v8i16(ptr %a, ptr %b, ptr %out) {
  %x = load <8 x i16>, ptr %a, align 16
  %y = load <8 x i16>, ptr %b, align 16
  %r0 = ashr <8 x i16> %x, %y
  store <8 x i16> %r0, ptr %out, align 16
  %r1 = lshr <8 x i16> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <8 x i16> %r1, ptr %o1, align 16
  %r2 = ashr <8 x i16> %x, <i16 15, i16 0, i16 7, i16 10, i16 13, i16 0, i16 3, i16 6>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <8 x i16> %r2, ptr %o2, align 16
  ret void
}

define void @cmp_v8i16(ptr %a, ptr %b, ptr %out) {
  %x = load <8 x i16>, ptr %a, align 16
  %y = load <8 x i16>, ptr %b, align 16
  %c0 = icmp slt <8 x i16> %x, %y
  %z0 = zext <8 x i1> %c0 to <8 x i8>
  %o0 = getelementptr inbounds i8, ptr %out, i64 0
  store <8 x i8> %z0, ptr %o0, align 1
  %c1 = icmp sle <8 x i16> %x, %y
  %z1 = zext <8 x i1> %c1 to <8 x i8>
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <8 x i8> %z1, ptr %o1, align 1
  %c2 = icmp sgt <8 x i16> %x, %y
  %z2 = zext <8 x i1> %c2 to <8 x i8>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <8 x i8> %z2, ptr %o2, align 1
  %c3 = icmp sge <8 x i16> %x, %y
  %z3 = zext <8 x i1> %c3 to <8 x i8>
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <8 x i8> %z3, ptr %o3, align 1
  %c4 = icmp ult <8 x i16> %x, %y
  %z4 = zext <8 x i1> %c4 to <8 x i8>
  %o4 = getelementptr inbounds i8, ptr %out, i64 64
  store <8 x i8> %z4, ptr %o4, align 1
  %c5 = icmp ule <8 x i16> %x, %y
  %z5 = zext <8 x i1> %c5 to <8 x i8>
  %o5 = getelementptr inbounds i8, ptr %out, i64 80
  store <8 x i8> %z5, ptr %o5, align 1
  %c6 = icmp ugt <8 x i16> %x, %y
  %z6 = zext <8 x i1> %c6 to <8 x i8>
  %o6 = getelementptr inbounds i8, ptr %out, i64 96
  store <8 x i8> %z6, ptr %o6, align 1
  %c7 = icmp uge <8 x i16> %x, %y
  %z7 = zext <8 x i1> %c7 to <8 x i8>
  %o7 = getelementptr inbounds i8, ptr %out, i64 112
  store <8 x i8> %z7, ptr %o7, align 1
  %c8 = icmp eq <8 x i16> %x, %y
  %z8 = zext <8 x i1> %c8 to <8 x i8>
  %o8 = getelementptr inbounds i8, ptr %out, i64 128
  store <8 x i8> %z8, ptr %o8, align 1
  %c9 = icmp ne <8 x i16> %x, %y
  %z9 = zext <8 x i1> %c9 to <8 x i8>
  %o9 = getelementptr inbounds i8, ptr %out, i64 144
  store <8 x i8> %z9, ptr %o9, align 1
  ret void
}

define void @div_v4i32(ptr %a, ptr %b, ptr %out) {
  %x = load <4 x i32>, ptr %a, align 16
  %y = load <4 x i32>, ptr %b, align 16
  %r0 = sdiv <4 x i32> %x, %y
  store <4 x i32> %r0, ptr %out, align 16
  %r1 = srem <4 x i32> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <4 x i32> %r1, ptr %o1, align 16
  %r2 = udiv <4 x i32> %x, %y
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <4 x i32> %r2, ptr %o2, align 16
  %r3 = urem <4 x i32> %x, %y
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <4 x i32> %r3, ptr %o3, align 16
  ret void
}

define void @shift_v4i32(ptr %a, ptr %b, ptr %out) {
  %x = load <4 x i32>, ptr %a, align 16
  %y = load <4 x i32>, ptr %b, align 16
  %r0 = ashr <4 x i32> %x, %y
  store <4 x i32> %r0, ptr %out, align 16
  %r1 = lshr <4 x i32> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <4 x i32> %r1, ptr %o1, align 16
  %r2 = ashr <4 x i32> %x, <i32 31, i32 0, i32 7, i32 10>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <4 x i32> %r2, ptr %o2, align 16
  ret void
}

define void @cmp_v4i32(ptr %a, ptr %b, ptr %out) {
  %x = load <4 x i32>, ptr %a, align 16
  %y = load <4 x i32>, ptr %b, align 16
  %c0 = icmp slt <4 x i32> %x, %y
  %z0 = zext <4 x i1> %c0 to <4 x i8>
  %o0 = getelementptr inbounds i8, ptr %out, i64 0
  store <4 x i8> %z0, ptr %o0, align 1
  %c1 = icmp sle <4 x i32> %x, %y
  %z1 = zext <4 x i1> %c1 to <4 x i8>
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <4 x i8> %z1, ptr %o1, align 1
  %c2 = icmp sgt <4 x i32> %x, %y
  %z2 = zext <4 x i1> %c2 to <4 x i8>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <4 x i8> %z2, ptr %o2, align 1
  %c3 = icmp sge <4 x i32> %x, %y
  %z3 = zext <4 x i1> %c3 to <4 x i8>
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <4 x i8> %z3, ptr %o3, align 1
  %c4 = icmp ult <4 x i32> %x, %y
  %z4 = zext <4 x i1> %c4 to <4 x i8>
  %o4 = getelementptr inbounds i8, ptr %out, i64 64
  store <4 x i8> %z4, ptr %o4, align 1
  %c5 = icmp ule <4 x i32> %x, %y
  %z5 = zext <4 x i1> %c5 to <4 x i8>
  %o5 = getelementptr inbounds i8, ptr %out, i64 80
  store <4 x i8> %z5, ptr %o5, align 1
  %c6 = icmp ugt <4 x i32> %x, %y
  %z6 = zext <4 x i1> %c6 to <4 x i8>
  %o6 = getelementptr inbounds i8, ptr %out, i64 96
  store <4 x i8> %z6, ptr %o6, align 1
  %c7 = icmp uge <4 x i32> %x, %y
  %z7 = zext <4 x i1> %c7 to <4 x i8>
  %o7 = getelementptr inbounds i8, ptr %out, i64 112
  store <4 x i8> %z7, ptr %o7, align 1
  %c8 = icmp eq <4 x i32> %x, %y
  %z8 = zext <4 x i1> %c8 to <4 x i8>
  %o8 = getelementptr inbounds i8, ptr %out, i64 128
  store <4 x i8> %z8, ptr %o8, align 1
  %c9 = icmp ne <4 x i32> %x, %y
  %z9 = zext <4 x i1> %c9 to <4 x i8>
  %o9 = getelementptr inbounds i8, ptr %out, i64 144
  store <4 x i8> %z9, ptr %o9, align 1
  ret void
}

define void @div_v2i64(ptr %a, ptr %b, ptr %out) {
  %x = load <2 x i64>, ptr %a, align 16
  %y = load <2 x i64>, ptr %b, align 16
  %r0 = sdiv <2 x i64> %x, %y
  store <2 x i64> %r0, ptr %out, align 16
  %r1 = srem <2 x i64> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <2 x i64> %r1, ptr %o1, align 16
  %r2 = udiv <2 x i64> %x, %y
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <2 x i64> %r2, ptr %o2, align 16
  %r3 = urem <2 x i64> %x, %y
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <2 x i64> %r3, ptr %o3, align 16
  ret void
}

define void @shift_v2i64(ptr %a, ptr %b, ptr %out) {
  %x = load <2 x i64>, ptr %a, align 16
  %y = load <2 x i64>, ptr %b, align 16
  %r0 = ashr <2 x i64> %x, %y
  store <2 x i64> %r0, ptr %out, align 16
  %r1 = lshr <2 x i64> %x, %y
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <2 x i64> %r1, ptr %o1, align 16
  %r2 = ashr <2 x i64> %x, <i64 63, i64 0>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <2 x i64> %r2, ptr %o2, align 16
  ret void
}

define void @cmp_v2i64(ptr %a, ptr %b, ptr %out) {
  %x = load <2 x i64>, ptr %a, align 16
  %y = load <2 x i64>, ptr %b, align 16
  %c0 = icmp slt <2 x i64> %x, %y
  %z0 = zext <2 x i1> %c0 to <2 x i8>
  %o0 = getelementptr inbounds i8, ptr %out, i64 0
  store <2 x i8> %z0, ptr %o0, align 1
  %c1 = icmp sle <2 x i64> %x, %y
  %z1 = zext <2 x i1> %c1 to <2 x i8>
  %o1 = getelementptr inbounds i8, ptr %out, i64 16
  store <2 x i8> %z1, ptr %o1, align 1
  %c2 = icmp sgt <2 x i64> %x, %y
  %z2 = zext <2 x i1> %c2 to <2 x i8>
  %o2 = getelementptr inbounds i8, ptr %out, i64 32
  store <2 x i8> %z2, ptr %o2, align 1
  %c3 = icmp sge <2 x i64> %x, %y
  %z3 = zext <2 x i1> %c3 to <2 x i8>
  %o3 = getelementptr inbounds i8, ptr %out, i64 48
  store <2 x i8> %z3, ptr %o3, align 1
  %c4 = icmp ult <2 x i64> %x, %y
  %z4 = zext <2 x i1> %c4 to <2 x i8>
  %o4 = getelementptr inbounds i8, ptr %out, i64 64
  store <2 x i8> %z4, ptr %o4, align 1
  %c5 = icmp ule <2 x i64> %x, %y
  %z5 = zext <2 x i1> %c5 to <2 x i8>
  %o5 = getelementptr inbounds i8, ptr %out, i64 80
  store <2 x i8> %z5, ptr %o5, align 1
  %c6 = icmp ugt <2 x i64> %x, %y
  %z6 = zext <2 x i1> %c6 to <2 x i8>
  %o6 = getelementptr inbounds i8, ptr %out, i64 96
  store <2 x i8> %z6, ptr %o6, align 1
  %c7 = icmp uge <2 x i64> %x, %y
  %z7 = zext <2 x i1> %c7 to <2 x i8>
  %o7 = getelementptr inbounds i8, ptr %out, i64 112
  store <2 x i8> %z7, ptr %o7, align 1
  %c8 = icmp eq <2 x i64> %x, %y
  %z8 = zext <2 x i1> %c8 to <2 x i8>
  %o8 = getelementptr inbounds i8, ptr %out, i64 128
  store <2 x i8> %z8, ptr %o8, align 1
  %c9 = icmp ne <2 x i64> %x, %y
  %z9 = zext <2 x i1> %c9 to <2 x i8>
  %o9 = getelementptr inbounds i8, ptr %out, i64 144
  store <2 x i8> %z9, ptr %o9, align 1
  ret void
}

define void @sext_i8_i16(ptr %a, ptr %out) {
  %x = load <4 x i8>, ptr %a, align 16
  %r = sext <4 x i8> %x to <4 x i16>
  store <4 x i16> %r, ptr %out, align 16
  ret void
}

define void @sext_i8_i32(ptr %a, ptr %out) {
  %x = load <4 x i8>, ptr %a, align 16
  %r = sext <4 x i8> %x to <4 x i32>
  store <4 x i32> %r, ptr %out, align 16
  ret void
}

define void @sext_i8_i64(ptr %a, ptr %out) {
  %x = load <4 x i8>, ptr %a, align 16
  %r = sext <4 x i8> %x to <4 x i64>
  store <4 x i64> %r, ptr %out, align 16
  ret void
}

define void @sext_i16_i32(ptr %a, ptr %out) {
  %x = load <4 x i16>, ptr %a, align 16
  %r = sext <4 x i16> %x to <4 x i32>
  store <4 x i32> %r, ptr %out, align 16
  ret void
}

define void @sext_i16_i64(ptr %a, ptr %out) {
  %x = load <4 x i16>, ptr %a, align 16
  %r = sext <4 x i16> %x to <4 x i64>
  store <4 x i64> %r, ptr %out, align 16
  ret void
}

define void @sext_i32_i64(ptr %a, ptr %out) {
  %x = load <4 x i32>, ptr %a, align 16
  %r = sext <4 x i32> %x to <4 x i64>
  store <4 x i64> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i8_float(ptr %a, ptr %out) {
  %x = load <4 x i8>, ptr %a, align 16
  %r = sitofp <4 x i8> %x to <4 x float>
  store <4 x float> %r, ptr %out, align 16
  ret void
}

define void @fptosi_float_i8(ptr %a, ptr %out) {
  %x = load <4 x float>, ptr %a, align 16
  %r = fptosi <4 x float> %x to <4 x i8>
  store <4 x i8> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i8_double(ptr %a, ptr %out) {
  %x = load <4 x i8>, ptr %a, align 16
  %r = sitofp <4 x i8> %x to <4 x double>
  store <4 x double> %r, ptr %out, align 16
  ret void
}

define void @fptosi_double_i8(ptr %a, ptr %out) {
  %x = load <4 x double>, ptr %a, align 16
  %r = fptosi <4 x double> %x to <4 x i8>
  store <4 x i8> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i16_float(ptr %a, ptr %out) {
  %x = load <4 x i16>, ptr %a, align 16
  %r = sitofp <4 x i16> %x to <4 x float>
  store <4 x float> %r, ptr %out, align 16
  ret void
}

define void @fptosi_float_i16(ptr %a, ptr %out) {
  %x = load <4 x float>, ptr %a, align 16
  %r = fptosi <4 x float> %x to <4 x i16>
  store <4 x i16> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i16_double(ptr %a, ptr %out) {
  %x = load <4 x i16>, ptr %a, align 16
  %r = sitofp <4 x i16> %x to <4 x double>
  store <4 x double> %r, ptr %out, align 16
  ret void
}

define void @fptosi_double_i16(ptr %a, ptr %out) {
  %x = load <4 x double>, ptr %a, align 16
  %r = fptosi <4 x double> %x to <4 x i16>
  store <4 x i16> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i32_float(ptr %a, ptr %out) {
  %x = load <4 x i32>, ptr %a, align 16
  %r = sitofp <4 x i32> %x to <4 x float>
  store <4 x float> %r, ptr %out, align 16
  ret void
}

define void @fptosi_float_i32(ptr %a, ptr %out) {
  %x = load <4 x float>, ptr %a, align 16
  %r = fptosi <4 x float> %x to <4 x i32>
  store <4 x i32> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i32_double(ptr %a, ptr %out) {
  %x = load <4 x i32>, ptr %a, align 16
  %r = sitofp <4 x i32> %x to <4 x double>
  store <4 x double> %r, ptr %out, align 16
  ret void
}

define void @fptosi_double_i32(ptr %a, ptr %out) {
  %x = load <4 x double>, ptr %a, align 16
  %r = fptosi <4 x double> %x to <4 x i32>
  store <4 x i32> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i64_float(ptr %a, ptr %out) {
  %x = load <4 x i64>, ptr %a, align 16
  %r = sitofp <4 x i64> %x to <4 x float>
  store <4 x float> %r, ptr %out, align 16
  ret void
}

define void @fptosi_float_i64(ptr %a, ptr %out) {
  %x = load <4 x float>, ptr %a, align 16
  %r = fptosi <4 x float> %x to <4 x i64>
  store <4 x i64> %r, ptr %out, align 16
  ret void
}

define void @sitofp_i64_double(ptr %a, ptr %out) {
  %x = load <4 x i64>, ptr %a, align 16
  %r = sitofp <4 x i64> %x to <4 x double>
  store <4 x double> %r, ptr %out, align 16
  ret void
}

define void @fptosi_double_i64(ptr %a, ptr %out) {
  %x = load <4 x double>, ptr %a, align 16
  %r = fptosi <4 x double> %x to <4 x i64>
  store <4 x i64> %r, ptr %out, align 16
  ret void
}

define void @cmp_ptr(ptr %a, ptr %b, ptr %out) {
  %x = load <2 x ptr>, ptr %a, align 16
  %y = load <2 x ptr>, ptr %b, align 16
  %c0 = icmp slt <2 x ptr> %x, %y
  %z0 = zext <2 x i1> %c0 to <2 x i8>
  store <2 x i8> %z0, ptr %out, align 1
  %c1 = icmp ult <2 x ptr> %x, %y
  %z1 = zext <2 x i1> %c1 to <2 x i8>
  %o1 = getelementptr inbounds i8, ptr %out, i64 2
  store <2 x i8> %z1, ptr %o1, align 1
  ret void
}
