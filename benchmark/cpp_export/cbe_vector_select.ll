; Reduced exporter regression for a select whose one condition chooses between
; two whole vectors, https://llvm.org/docs/LangRef.html#select-instruction.
; llvm-cbe exports a vector as a C struct and a vector select as a helper that
; takes one condition for each element. Upstream wrote this form through the
; same helper, passing the single condition where the helper takes a vector
; of them, which no C compiler accepts.
;
; whole_i64, whole_double: c ? x : y over four integers and over two doubles.
; whole_mask: c ? (bytes != 0) : none over sixteen i1, as an integer. LLVM's
;   vectorizer leaves this form where a guard decides whether a block of lanes
;   is tested at all.
; nested: a whole-vector select whose false operand is another one, with a
;   comparison as its condition.
; per_element: one condition for each element, which upstream already
;   exported.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @whole_i64(i64 %c, ptr %x, ptr %y, ptr %out) {
  %cond = icmp ne i64 %c, 0
  %a = load <4 x i64>, ptr %x, align 8
  %b = load <4 x i64>, ptr %y, align 8
  %s = select i1 %cond, <4 x i64> %a, <4 x i64> %b
  store <4 x i64> %s, ptr %out, align 8
  ret void
}

define void @whole_double(i64 %c, ptr %x, ptr %y, ptr %out) {
  %cond = icmp ne i64 %c, 0
  %a = load <2 x double>, ptr %x, align 8
  %b = load <2 x double>, ptr %y, align 8
  %s = select i1 %cond, <2 x double> %a, <2 x double> %b
  store <2 x double> %s, ptr %out, align 8
  ret void
}

define i64 @whole_mask(i64 %c, ptr %p) {
  %cond = icmp ne i64 %c, 0
  %v = load <16 x i8>, ptr %p, align 1
  %m = icmp ne <16 x i8> %v, zeroinitializer
  %s = select i1 %cond, <16 x i1> %m, <16 x i1> zeroinitializer
  %bits = bitcast <16 x i1> %s to i16
  %r = zext i16 %bits to i64
  ret i64 %r
}

define void @nested(i64 %c, i64 %d, ptr %x, ptr %y, ptr %z, ptr %out) {
  %first = icmp ne i64 %c, 0
  %second = icmp ult i64 %c, %d
  %a = load <4 x i64>, ptr %x, align 8
  %b = load <4 x i64>, ptr %y, align 8
  %e = load <4 x i64>, ptr %z, align 8
  %inner = select i1 %second, <4 x i64> %b, <4 x i64> %e
  %s = select i1 %first, <4 x i64> %inner, <4 x i64> %a
  store <4 x i64> %s, ptr %out, align 8
  ret void
}

define void @per_element(ptr %c, ptr %x, ptr %y, ptr %out) {
  %conditions = load <4 x i64>, ptr %c, align 8
  %m = icmp ne <4 x i64> %conditions, zeroinitializer
  %a = load <4 x i64>, ptr %x, align 8
  %b = load <4 x i64>, ptr %y, align 8
  %s = select <4 x i1> %m, <4 x i64> %a, <4 x i64> %b
  store <4 x i64> %s, ptr %out, align 8
  ret void
}
