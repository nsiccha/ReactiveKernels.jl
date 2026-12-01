; Reduced exporter regression for llvm.is.fpclass,
; https://llvm.org/docs/LangRef.html#llvm-is-fpclass: true if the operand is in
; one of the classes the immediate test mask names. Bit k of the mask is the
; class k: 0 signaling NaN, 1 quiet NaN, 2 -infinity, 3 -normal,
; 4 -subnormal, 5 -0, 6 +0, 7 +subnormal, 8 +normal, 9 +infinity.
;
; fpclass_f64_M, fpclass_f32_M: the test with mask M of a double or a float,
;   zero extended to i32. M is no class, each single class, and the unions
;   NaN 3, infinity 516, normal 264, subnormal 144, zero 96, finite 504,
;   positive 960, negative 60, 1020 (not NaN) and 1023 (every class). 540 is
;   the guard Clang -O2 makes of `x < 0 || isinf(x) && x > 0` in the RK gamma
;   log density: -infinity, -normal, -subnormal or +infinity.
; fpclass_v2f64_M, fpclass_v4f32_M: the test of a vector loaded from the second
;   argument, each lane zero extended to a byte stored at the first.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @fpclass_f64_0(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 0)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_1(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 1)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_2(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 2)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_4(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 4)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_8(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 8)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_16(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 16)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_32(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 32)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_64(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 64)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_128(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 128)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_256(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 256)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_512(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 512)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_3(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 3)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_516(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 516)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_264(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 264)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_144(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 144)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_96(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 96)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_504(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 504)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_960(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 960)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_60(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 60)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_540(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 540)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_1020(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 1020)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f64_1023(double %x) {
  %r = call i1 @llvm.is.fpclass.f64(double %x, i32 1023)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_0(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 0)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_1(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 1)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_2(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 2)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_4(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 4)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_8(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 8)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_16(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 16)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_32(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 32)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_64(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 64)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_128(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 128)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_256(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 256)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_512(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 512)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_3(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 3)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_516(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 516)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_264(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 264)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_144(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 144)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_96(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 96)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_504(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 504)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_960(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 960)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_60(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 60)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_540(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 540)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_1020(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 1020)
  %z = zext i1 %r to i32
  ret i32 %z
}
define i32 @fpclass_f32_1023(float %x) {
  %r = call i1 @llvm.is.fpclass.f32(float %x, i32 1023)
  %z = zext i1 %r to i32
  ret i32 %z
}
define void @fpclass_v2f64_1(ptr %out, ptr %in) {
  %x = load <2 x double>, ptr %in, align 1
  %r = call <2 x i1> @llvm.is.fpclass.v2f64(<2 x double> %x, i32 1)
  %z = zext <2 x i1> %r to <2 x i8>
  store <2 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v2f64_2(ptr %out, ptr %in) {
  %x = load <2 x double>, ptr %in, align 1
  %r = call <2 x i1> @llvm.is.fpclass.v2f64(<2 x double> %x, i32 2)
  %z = zext <2 x i1> %r to <2 x i8>
  store <2 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v2f64_144(ptr %out, ptr %in) {
  %x = load <2 x double>, ptr %in, align 1
  %r = call <2 x i1> @llvm.is.fpclass.v2f64(<2 x double> %x, i32 144)
  %z = zext <2 x i1> %r to <2 x i8>
  store <2 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v2f64_540(ptr %out, ptr %in) {
  %x = load <2 x double>, ptr %in, align 1
  %r = call <2 x i1> @llvm.is.fpclass.v2f64(<2 x double> %x, i32 540)
  %z = zext <2 x i1> %r to <2 x i8>
  store <2 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v2f64_1023(ptr %out, ptr %in) {
  %x = load <2 x double>, ptr %in, align 1
  %r = call <2 x i1> @llvm.is.fpclass.v2f64(<2 x double> %x, i32 1023)
  %z = zext <2 x i1> %r to <2 x i8>
  store <2 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v4f32_1(ptr %out, ptr %in) {
  %x = load <4 x float>, ptr %in, align 1
  %r = call <4 x i1> @llvm.is.fpclass.v4f32(<4 x float> %x, i32 1)
  %z = zext <4 x i1> %r to <4 x i8>
  store <4 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v4f32_2(ptr %out, ptr %in) {
  %x = load <4 x float>, ptr %in, align 1
  %r = call <4 x i1> @llvm.is.fpclass.v4f32(<4 x float> %x, i32 2)
  %z = zext <4 x i1> %r to <4 x i8>
  store <4 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v4f32_144(ptr %out, ptr %in) {
  %x = load <4 x float>, ptr %in, align 1
  %r = call <4 x i1> @llvm.is.fpclass.v4f32(<4 x float> %x, i32 144)
  %z = zext <4 x i1> %r to <4 x i8>
  store <4 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v4f32_540(ptr %out, ptr %in) {
  %x = load <4 x float>, ptr %in, align 1
  %r = call <4 x i1> @llvm.is.fpclass.v4f32(<4 x float> %x, i32 540)
  %z = zext <4 x i1> %r to <4 x i8>
  store <4 x i8> %z, ptr %out, align 1
  ret void
}
define void @fpclass_v4f32_1023(ptr %out, ptr %in) {
  %x = load <4 x float>, ptr %in, align 1
  %r = call <4 x i1> @llvm.is.fpclass.v4f32(<4 x float> %x, i32 1023)
  %z = zext <4 x i1> %r to <4 x i8>
  store <4 x i8> %z, ptr %out, align 1
  ret void
}

declare i1 @llvm.is.fpclass.f64(double, i32 immarg)
declare i1 @llvm.is.fpclass.f32(float, i32 immarg)
declare <2 x i1> @llvm.is.fpclass.v2f64(<2 x double>, i32 immarg)
declare <4 x i1> @llvm.is.fpclass.v4f32(<4 x float>, i32 immarg)
