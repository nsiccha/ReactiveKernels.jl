; Reduced exporter regression for the text of float and double constants.
; llvm-cbe writes a finite constant as the decimal APFloat prints, and C must
; read that text as the constant: the same value, of the same type.
; Upstream wrote a value without a fraction as an integer, so -0.0 became -0,
; which C reads as the int zero and converts to +0.0, and 1.0 passed to a
; variadic function became the int 1. It wrote a float as the shortest decimal
; of the float, which C reads as a double; where the constant is compared, in
; double, that double is not the float: fcmp oeq float 0.1, 0.1 was false.
;
; ret_*, add_*, sub_nz, mul_nz, sel_*: -0.0 returned, added (x + -0.0 is x,
;   also for x = -0.0), subtracted (-0.0 - -0.0 is +0.0), multiplied and
;   selected.
; store_nz, load_*: -0.0 stored, and read from global constants: scalars, an
;   array and a struct. (A global vector is printed the same way, but its
;   initializer lacks the braces of the vector's array, which GCC's
;   -Wmissing-braces reports whatever its elements.)
; vec_*: a vector constant with -0.0 as an operand.
; va: a variadic call passing doubles with and without a fraction, defined by
;   the driver, which reads them as doubles.
; cmp_f32: float comparisons with constants that are not the double of their
;   shortest decimal, and with exact ones; cmp_f64 the same for doubles.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@g = constant double -0.0, align 8
@gf = constant float -0.0, align 4
@ga = constant [3 x float] [float -0.0, float 2.0, float 0.0], align 4
@gs = constant { double, float } { double -0.0, float -0.0 }, align 8

define double @ret_nz() {
  ret double -0.0
}

define float @ret_nzf() {
  ret float -0.0
}

define double @add_nz(double %x) {
  %r = fadd double %x, -0.0
  ret double %r
}

define float @add_nzf(float %x) {
  %r = fadd float %x, -0.0
  ret float %r
}

define double @sub_nz(double %x) {
  %r = fsub double %x, -0.0
  ret double %r
}

define double @mul_nz(double %x) {
  %r = fmul double %x, -0.0
  ret double %r
}

define double @sel_nz(i32 %c, double %x) {
  %b = icmp ne i32 %c, 0
  %r = select i1 %b, double -0.0, double %x
  ret double %r
}

define float @sel_nzf(i32 %c, float %x) {
  %b = icmp ne i32 %c, 0
  %r = select i1 %b, float -0.0, float %x
  ret float %r
}

define void @store_nz(ptr %d, ptr %f) {
  store double -0.0, ptr %d, align 8
  store float -0.0, ptr %f, align 4
  ret void
}

define double @load_g() {
  %v = load double, ptr @g, align 8
  ret double %v
}

define float @load_gf() {
  %v = load float, ptr @gf, align 4
  ret float %v
}

define void @load_ga(ptr %out) {
  %v = load [3 x float], ptr @ga, align 4
  store [3 x float] %v, ptr %out, align 4
  ret void
}

define void @load_gs(ptr %d, ptr %f) {
  %v = load { double, float }, ptr @gs, align 8
  %a = extractvalue { double, float } %v, 0
  %b = extractvalue { double, float } %v, 1
  store double %a, ptr %d, align 8
  store float %b, ptr %f, align 4
  ret void
}

define void @vec_nz(ptr %in, ptr %out) {
  %x = load <2 x double>, ptr %in, align 8
  %r = fadd <2 x double> %x, <double -0.0, double -0.0>
  store <2 x double> %r, ptr %out, align 8
  ret void
}

define void @vec_nzf(ptr %c, ptr %in, ptr %out) {
  %m = load <4 x i8>, ptr %c, align 1
  %b = icmp ne <4 x i8> %m, zeroinitializer
  %x = load <4 x float>, ptr %in, align 4
  %r = select <4 x i1> %b, <4 x float> <float -0.0, float -0.0, float 1.0, float 3.0>, <4 x float> %x
  store <4 x float> %r, ptr %out, align 4
  ret void
}

declare void @record(i32, ...)

define void @va() {
  call void (i32, ...) @record(i32 6, double 1.0, double -0.0, double 2.0, double 100.0, double 9007199254740992.0, double 0.5)
  ret void
}

; out[3 * k + j] is oeq, olt and ogt (j = 0, 1, 2) of x and constant k:
; 0.1f, 1/3f, 0.7f, 1e-7f, the largest float, the smallest normal and the
; smallest subnormal float, -2.5 and 2^24.
define void @cmp_f32(float %x, ptr %out) {
  %c0 = fcmp oeq float %x, 0x3FB99999A0000000
  %z0 = zext i1 %c0 to i8
  store i8 %z0, ptr %out, align 1
  %c1 = fcmp olt float %x, 0x3FB99999A0000000
  %z1 = zext i1 %c1 to i8
  %p1 = getelementptr inbounds i8, ptr %out, i64 1
  store i8 %z1, ptr %p1, align 1
  %c2 = fcmp ogt float %x, 0x3FB99999A0000000
  %z2 = zext i1 %c2 to i8
  %p2 = getelementptr inbounds i8, ptr %out, i64 2
  store i8 %z2, ptr %p2, align 1
  %c3 = fcmp oeq float %x, 0x3FD5555560000000
  %z3 = zext i1 %c3 to i8
  %p3 = getelementptr inbounds i8, ptr %out, i64 3
  store i8 %z3, ptr %p3, align 1
  %c4 = fcmp olt float %x, 0x3FD5555560000000
  %z4 = zext i1 %c4 to i8
  %p4 = getelementptr inbounds i8, ptr %out, i64 4
  store i8 %z4, ptr %p4, align 1
  %c5 = fcmp ogt float %x, 0x3FD5555560000000
  %z5 = zext i1 %c5 to i8
  %p5 = getelementptr inbounds i8, ptr %out, i64 5
  store i8 %z5, ptr %p5, align 1
  %c6 = fcmp oeq float %x, 0x3FE6666660000000
  %z6 = zext i1 %c6 to i8
  %p6 = getelementptr inbounds i8, ptr %out, i64 6
  store i8 %z6, ptr %p6, align 1
  %c7 = fcmp olt float %x, 0x3FE6666660000000
  %z7 = zext i1 %c7 to i8
  %p7 = getelementptr inbounds i8, ptr %out, i64 7
  store i8 %z7, ptr %p7, align 1
  %c8 = fcmp ogt float %x, 0x3FE6666660000000
  %z8 = zext i1 %c8 to i8
  %p8 = getelementptr inbounds i8, ptr %out, i64 8
  store i8 %z8, ptr %p8, align 1
  %c9 = fcmp oeq float %x, 0x3E7AD7F2A0000000
  %z9 = zext i1 %c9 to i8
  %p9 = getelementptr inbounds i8, ptr %out, i64 9
  store i8 %z9, ptr %p9, align 1
  %c10 = fcmp olt float %x, 0x3E7AD7F2A0000000
  %z10 = zext i1 %c10 to i8
  %p10 = getelementptr inbounds i8, ptr %out, i64 10
  store i8 %z10, ptr %p10, align 1
  %c11 = fcmp ogt float %x, 0x3E7AD7F2A0000000
  %z11 = zext i1 %c11 to i8
  %p11 = getelementptr inbounds i8, ptr %out, i64 11
  store i8 %z11, ptr %p11, align 1
  %c12 = fcmp oeq float %x, 0x47EFFFFFE0000000
  %z12 = zext i1 %c12 to i8
  %p12 = getelementptr inbounds i8, ptr %out, i64 12
  store i8 %z12, ptr %p12, align 1
  %c13 = fcmp olt float %x, 0x47EFFFFFE0000000
  %z13 = zext i1 %c13 to i8
  %p13 = getelementptr inbounds i8, ptr %out, i64 13
  store i8 %z13, ptr %p13, align 1
  %c14 = fcmp ogt float %x, 0x47EFFFFFE0000000
  %z14 = zext i1 %c14 to i8
  %p14 = getelementptr inbounds i8, ptr %out, i64 14
  store i8 %z14, ptr %p14, align 1
  %c15 = fcmp oeq float %x, 0x3810000000000000
  %z15 = zext i1 %c15 to i8
  %p15 = getelementptr inbounds i8, ptr %out, i64 15
  store i8 %z15, ptr %p15, align 1
  %c16 = fcmp olt float %x, 0x3810000000000000
  %z16 = zext i1 %c16 to i8
  %p16 = getelementptr inbounds i8, ptr %out, i64 16
  store i8 %z16, ptr %p16, align 1
  %c17 = fcmp ogt float %x, 0x3810000000000000
  %z17 = zext i1 %c17 to i8
  %p17 = getelementptr inbounds i8, ptr %out, i64 17
  store i8 %z17, ptr %p17, align 1
  %c18 = fcmp oeq float %x, 0x36A0000000000000
  %z18 = zext i1 %c18 to i8
  %p18 = getelementptr inbounds i8, ptr %out, i64 18
  store i8 %z18, ptr %p18, align 1
  %c19 = fcmp olt float %x, 0x36A0000000000000
  %z19 = zext i1 %c19 to i8
  %p19 = getelementptr inbounds i8, ptr %out, i64 19
  store i8 %z19, ptr %p19, align 1
  %c20 = fcmp ogt float %x, 0x36A0000000000000
  %z20 = zext i1 %c20 to i8
  %p20 = getelementptr inbounds i8, ptr %out, i64 20
  store i8 %z20, ptr %p20, align 1
  %c21 = fcmp oeq float %x, -2.5
  %z21 = zext i1 %c21 to i8
  %p21 = getelementptr inbounds i8, ptr %out, i64 21
  store i8 %z21, ptr %p21, align 1
  %c22 = fcmp olt float %x, -2.5
  %z22 = zext i1 %c22 to i8
  %p22 = getelementptr inbounds i8, ptr %out, i64 22
  store i8 %z22, ptr %p22, align 1
  %c23 = fcmp ogt float %x, -2.5
  %z23 = zext i1 %c23 to i8
  %p23 = getelementptr inbounds i8, ptr %out, i64 23
  store i8 %z23, ptr %p23, align 1
  %c24 = fcmp oeq float %x, 0x4170000000000000
  %z24 = zext i1 %c24 to i8
  %p24 = getelementptr inbounds i8, ptr %out, i64 24
  store i8 %z24, ptr %p24, align 1
  %c25 = fcmp olt float %x, 0x4170000000000000
  %z25 = zext i1 %c25 to i8
  %p25 = getelementptr inbounds i8, ptr %out, i64 25
  store i8 %z25, ptr %p25, align 1
  %c26 = fcmp ogt float %x, 0x4170000000000000
  %z26 = zext i1 %c26 to i8
  %p26 = getelementptr inbounds i8, ptr %out, i64 26
  store i8 %z26, ptr %p26, align 1
  ret void
}

; out[3 * k + j] as for cmp_f32, with the doubles 0.1 and 1/3.
define void @cmp_f64(double %x, ptr %out) {
  %c0 = fcmp oeq double %x, 0x3FB999999999999A
  %z0 = zext i1 %c0 to i8
  store i8 %z0, ptr %out, align 1
  %c1 = fcmp olt double %x, 0x3FB999999999999A
  %z1 = zext i1 %c1 to i8
  %p1 = getelementptr inbounds i8, ptr %out, i64 1
  store i8 %z1, ptr %p1, align 1
  %c2 = fcmp ogt double %x, 0x3FB999999999999A
  %z2 = zext i1 %c2 to i8
  %p2 = getelementptr inbounds i8, ptr %out, i64 2
  store i8 %z2, ptr %p2, align 1
  %c3 = fcmp oeq double %x, 0x3FD5555555555555
  %z3 = zext i1 %c3 to i8
  %p3 = getelementptr inbounds i8, ptr %out, i64 3
  store i8 %z3, ptr %p3, align 1
  %c4 = fcmp olt double %x, 0x3FD5555555555555
  %z4 = zext i1 %c4 to i8
  %p4 = getelementptr inbounds i8, ptr %out, i64 4
  store i8 %z4, ptr %p4, align 1
  %c5 = fcmp ogt double %x, 0x3FD5555555555555
  %z5 = zext i1 %c5 to i8
  %p5 = getelementptr inbounds i8, ptr %out, i64 5
  store i8 %z5, ptr %p5, align 1
  ret void
}
