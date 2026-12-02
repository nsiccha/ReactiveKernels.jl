; Reduced exporter regression for the two calls that pass a struct itself
; through a pointer: a struct-return call (sret), which llvm-cbe writes as an
; assignment of the call's result, and a by-value argument (byval), which it
; writes as the struct the pointer names. The call gives the struct's type.
; The pointer has none: its C expression is a void pointer, a byte pointer or
; a variable of another type whenever it is not a local variable of exactly
; that struct, and upstream llvm-cbe dereferenced it as it stood, which no C
; compiler accepts.
;
; make returns {null, a, 3 * a}; sum adds the two integers of its argument,
; so sum(make(a)) is 4 * a. Clang passes a struct in memory like this when it
; is larger than 16 bytes, as %triple is.
;
; same_type: the destination is a local variable of the struct's type, which
;   upstream already exported.
; into_array: the two elements of a local array, as C++ writes
;   T x[2] = {f(), f()}; the second through a byte offset.
; into_field: a field of a larger struct.
; into_bytes: a local byte buffer.
; through_pointer: the caller's pointer, a parameter.
; byval_from_array, byval_from_pointer: a by-value argument read from an
;   array element and from a parameter.
; unaligned: both calls on a pointer the call states as aligned to one byte,
;   one byte into a buffer.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%triple = type { ptr, i64, i64 }
%pair = type { %triple, %triple }

define internal void @make(ptr noalias sret(%triple) align 8 %out, i64 %a) noinline {
  store ptr null, ptr %out, align 8
  %f1 = getelementptr inbounds %triple, ptr %out, i64 0, i32 1
  store i64 %a, ptr %f1, align 8
  %f2 = getelementptr inbounds %triple, ptr %out, i64 0, i32 2
  %b = mul i64 %a, 3
  store i64 %b, ptr %f2, align 8
  ret void
}

define internal i64 @sum(ptr byval(%triple) align 8 %t) noinline {
  %f1 = getelementptr inbounds %triple, ptr %t, i64 0, i32 1
  %a = load i64, ptr %f1, align 8
  %f2 = getelementptr inbounds %triple, ptr %t, i64 0, i32 2
  %b = load i64, ptr %f2, align 8
  %s = add i64 %a, %b
  ret i64 %s
}

define internal void @make_unaligned(ptr noalias sret(%triple) align 1 %out, i64 %a) noinline {
  store ptr null, ptr %out, align 1
  %f1 = getelementptr inbounds %triple, ptr %out, i64 0, i32 1
  store i64 %a, ptr %f1, align 1
  %f2 = getelementptr inbounds %triple, ptr %out, i64 0, i32 2
  %b = mul i64 %a, 3
  store i64 %b, ptr %f2, align 1
  ret void
}

define internal i64 @sum_unaligned(ptr byval(%triple) align 1 %t) noinline {
  %f1 = getelementptr inbounds %triple, ptr %t, i64 0, i32 1
  %a = load i64, ptr %f1, align 1
  %f2 = getelementptr inbounds %triple, ptr %t, i64 0, i32 2
  %b = load i64, ptr %f2, align 1
  %s = add i64 %a, %b
  ret i64 %s
}

define i64 @same_type(i64 %a) {
  %x = alloca %triple, align 8
  call void @make(ptr sret(%triple) align 8 %x, i64 %a)
  %r = call i64 @sum(ptr byval(%triple) align 8 %x)
  ret i64 %r
}

; a + 3 * (a + 1): the first integer of x[0] and the second of x[1].
define i64 @into_array(i64 %a) {
  %x = alloca [2 x %triple], align 16
  call void @make(ptr sret(%triple) align 8 %x, i64 %a)
  %second = getelementptr inbounds i8, ptr %x, i64 24
  %a1 = add i64 %a, 1
  call void @make(ptr sret(%triple) align 8 %second, i64 %a1)
  %p1 = getelementptr inbounds i8, ptr %x, i64 8
  %v1 = load i64, ptr %p1, align 8
  %p2 = getelementptr inbounds i8, ptr %x, i64 40
  %v2 = load i64, ptr %p2, align 8
  %r = add i64 %v1, %v2
  ret i64 %r
}

; 3 * a
define i64 @into_field(i64 %a) {
  %s = alloca %pair, align 8
  %second = getelementptr inbounds %pair, ptr %s, i64 0, i32 1
  call void @make(ptr sret(%triple) align 8 %second, i64 %a)
  %p = getelementptr inbounds %pair, ptr %s, i64 0, i32 1, i32 2
  %v = load i64, ptr %p, align 8
  ret i64 %v
}

; 3 * a
define i64 @into_bytes(i64 %a) {
  %s = alloca [24 x i8], align 8
  call void @make(ptr sret(%triple) align 8 %s, i64 %a)
  %p = getelementptr inbounds i8, ptr %s, i64 16
  %v = load i64, ptr %p, align 8
  ret i64 %v
}

define void @through_pointer(ptr %dest, i64 %a) {
  call void @make(ptr sret(%triple) align 8 %dest, i64 %a)
  ret void
}

; 4 * (a + 1)
define i64 @byval_from_array(i64 %a) {
  %x = alloca [2 x %triple], align 16
  call void @make(ptr sret(%triple) align 8 %x, i64 %a)
  %second = getelementptr inbounds i8, ptr %x, i64 24
  %a1 = add i64 %a, 1
  call void @make(ptr sret(%triple) align 8 %second, i64 %a1)
  %r = call i64 @sum(ptr byval(%triple) align 8 %second)
  ret i64 %r
}

define i64 @byval_from_pointer(ptr %src) {
  %r = call i64 @sum(ptr byval(%triple) align 8 %src)
  ret i64 %r
}

; 4 * a
define i64 @unaligned(i64 %a) {
  %s = alloca [32 x i8], align 8
  %p = getelementptr inbounds i8, ptr %s, i64 1
  call void @make_unaligned(ptr sret(%triple) align 1 %p, i64 %a)
  %r = call i64 @sum_unaligned(ptr byval(%triple) align 1 %p)
  ret i64 %r
}
