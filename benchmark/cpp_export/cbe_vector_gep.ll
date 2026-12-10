; Reduced exporter regression for getelementptr over vectors,
; https://llvm.org/docs/LangRef.html#vector-of-pointers. A GEP whose pointer or
; any index is a vector gives a vector of pointers; lane i is the scalar GEP of
; lane i of every vector operand, and a scalar operand stands for every lane.
; LLVM's SLP vectorizer writes such GEPs where two addresses at different
; offsets are formed together, as in pocketfft's real radix passes after
; export.py's default<O2>. Upstream llvm-cbe exported only a scalar pointer with
; one vector index, and wrote a vector of pointers as a cast of the whole
; vector struct to a pointer, which no C compiler accepts.
;
; pair_offsets: two pointers at the constant offsets 8 and 16 bytes, the form
;   pocketfft gives.
; pair_loads: the same addresses, read through their lanes only.
; vector_base_scalar_index: one run-time index for both pointers.
; vector_base_vector_index: a run-time index for each pointer.
; scalar_base_vector_index: one pointer, four run-time indices (the form
;   upstream already exported).
; narrow_constant_indices, narrow_runtime_indices: indices narrower than a
;   pointer, negative ones included, which LLVM sign-extends.
; struct_fields: a struct field of each lane, through a first index of zero
;   and through a first index of one and a constant vector index of a field.
; array_lanes: one pointer, a zero first index, a vector index into an array.
; constant_base: a constant vector of two globals and a run-time index.
; no_indices: a GEP without indices, which is its pointer.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@table0 = global [4 x i64] [i64 3, i64 5, i64 7, i64 11]
@table1 = global [4 x i64] [i64 100, i64 200, i64 300, i64 400]

define void @pair_offsets(ptr %a, ptr %b, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %g = getelementptr i8, <2 x ptr> %v, <2 x i64> <i64 8, i64 16>
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}

define double @pair_loads(ptr %a, ptr %b) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %g = getelementptr i8, <2 x ptr> %v, <2 x i64> <i64 16, i64 8>
  %p0 = extractelement <2 x ptr> %g, i64 0
  %p1 = extractelement <2 x ptr> %g, i64 1
  %x0 = load double, ptr %p0, align 8
  %x1 = load double, ptr %p1, align 8
  %d = fsub double %x0, %x1
  ret double %d
}

define void @vector_base_scalar_index(ptr %a, ptr %b, i64 %i, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %g = getelementptr double, <2 x ptr> %v, i64 %i
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}

define void @vector_base_vector_index(ptr %a, ptr %b, i64 %i, i64 %j, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %k0 = insertelement <2 x i64> poison, i64 %i, i64 0
  %k = insertelement <2 x i64> %k0, i64 %j, i64 1
  %g = getelementptr i32, <2 x ptr> %v, <2 x i64> %k
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}

define void @scalar_base_vector_index(ptr %p, ptr %indices, ptr %out) {
  %k = load <4 x i64>, ptr %indices, align 8
  %g = getelementptr double, ptr %p, <4 x i64> %k
  store <4 x ptr> %g, ptr %out, align 8
  ret void
}

define void @narrow_constant_indices(ptr %a, ptr %b, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %g = getelementptr i32, <2 x ptr> %v, <2 x i32> <i32 -3, i32 5>
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}

define void @narrow_runtime_indices(ptr %a, ptr %b, i16 %i, i16 %j, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %k0 = insertelement <2 x i16> poison, i16 %i, i64 0
  %k = insertelement <2 x i16> %k0, i16 %j, i64 1
  %g = getelementptr i64, <2 x ptr> %v, <2 x i16> %k
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}

define void @struct_fields(ptr %a, ptr %b, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %f = getelementptr { i32, double }, <2 x ptr> %v, <2 x i64> zeroinitializer, i32 1
  store <2 x ptr> %f, ptr %out, align 8
  %g = getelementptr { i32, [3 x double] }, <2 x ptr> %v, i64 1, <2 x i32> <i32 1, i32 1>, <2 x i64> <i64 2, i64 0>
  %out1 = getelementptr <2 x ptr>, ptr %out, i64 1
  store <2 x ptr> %g, ptr %out1, align 8
  ret void
}

define void @array_lanes(ptr %p, i64 %i, i64 %j, ptr %out) {
  %k0 = insertelement <2 x i64> poison, i64 %i, i64 0
  %k = insertelement <2 x i64> %k0, i64 %j, i64 1
  %g = getelementptr [4 x [3 x i32]], ptr %p, i64 0, <2 x i64> %k, i64 2
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}

define i64 @constant_base(i64 %i) {
  %g = getelementptr i64, <2 x ptr> <ptr @table0, ptr @table1>, i64 %i
  %p0 = extractelement <2 x ptr> %g, i64 0
  %p1 = extractelement <2 x ptr> %g, i64 1
  %x0 = load i64, ptr %p0, align 8
  %x1 = load i64, ptr %p1, align 8
  %s = add i64 %x0, %x1
  ret i64 %s
}

define void @no_indices(ptr %a, ptr %b, ptr %out) {
  %v0 = insertelement <2 x ptr> poison, ptr %a, i64 0
  %v = insertelement <2 x ptr> %v0, ptr %b, i64 1
  %g = getelementptr i8, <2 x ptr> %v
  store <2 x ptr> %g, ptr %out, align 8
  ret void
}
