; A signed i1 is 0 or -1. Pass bytes across the ABI and keep i1 values
; inside the functions so no test depends on packed vector loads or stores.
; The two functions write the same rows, one or four results at a time.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @scalar_i1(ptr %a, ptr %b, ptr %f, ptr %d, ptr %bits, ptr %fo, ptr %do) {
  %x8 = load i8, ptr %a, align 1
  %x = trunc i8 %x8 to i1
  %y8 = load i8, ptr %b, align 1
  %y = trunc i8 %y8 to i1
  %fin = load float, ptr %f, align 4
  %din = load double, ptr %d, align 8
  %sf = sitofp i1 %x to float
  %sd = sitofp i1 %x to double
  store float %sf, ptr %fo, align 4
  store double %sd, ptr %do, align 8

  %slt = icmp slt i1 %x, %y
  %slt8 = zext i1 %slt to i8
  store i8 %slt8, ptr %bits, align 1
  %sle = icmp sle i1 %x, %y
  %sle8 = zext i1 %sle to i8
  %o1 = getelementptr i8, ptr %bits, i64 1
  store i8 %sle8, ptr %o1, align 1
  %sgt = icmp sgt i1 %x, %y
  %sgt8 = zext i1 %sgt to i8
  %o2 = getelementptr i8, ptr %bits, i64 2
  store i8 %sgt8, ptr %o2, align 1
  %sge = icmp sge i1 %x, %y
  %sge8 = zext i1 %sge to i8
  %o3 = getelementptr i8, ptr %bits, i64 3
  store i8 %sge8, ptr %o3, align 1
  %ult = icmp ult i1 %x, %y
  %ult8 = zext i1 %ult to i8
  %o4 = getelementptr i8, ptr %bits, i64 4
  store i8 %ult8, ptr %o4, align 1
  %eq = icmp eq i1 %x, %y
  %eq8 = zext i1 %eq to i8
  %o5 = getelementptr i8, ptr %bits, i64 5
  store i8 %eq8, ptr %o5, align 1
  %fromf = fptosi float %fin to i1
  %fromf8 = zext i1 %fromf to i8
  %o6 = getelementptr i8, ptr %bits, i64 6
  store i8 %fromf8, ptr %o6, align 1
  %fromd = fptosi double %din to i1
  %fromd8 = zext i1 %fromd to i8
  %o7 = getelementptr i8, ptr %bits, i64 7
  store i8 %fromd8, ptr %o7, align 1
  %shift = ashr i1 %x, zeroinitializer
  %shift8 = zext i1 %shift to i8
  %o8 = getelementptr i8, ptr %bits, i64 8
  store i8 %shift8, ptr %o8, align 1
  ret void
}

define void @vector_i1(ptr %a, ptr %b, ptr %f, ptr %d, ptr %bits, ptr %fo, ptr %do) {
  %x8 = load <4 x i8>, ptr %a, align 4
  %x = trunc <4 x i8> %x8 to <4 x i1>
  %y8 = load <4 x i8>, ptr %b, align 4
  %y = trunc <4 x i8> %y8 to <4 x i1>
  %fin = load <4 x float>, ptr %f, align 16
  %din = load <4 x double>, ptr %d, align 32
  %sf = sitofp <4 x i1> %x to <4 x float>
  %sd = sitofp <4 x i1> %x to <4 x double>
  store <4 x float> %sf, ptr %fo, align 16
  store <4 x double> %sd, ptr %do, align 32

  %slt = icmp slt <4 x i1> %x, %y
  %slt8 = zext <4 x i1> %slt to <4 x i8>
  store <4 x i8> %slt8, ptr %bits, align 4
  %sle = icmp sle <4 x i1> %x, %y
  %sle8 = zext <4 x i1> %sle to <4 x i8>
  %o1 = getelementptr i8, ptr %bits, i64 4
  store <4 x i8> %sle8, ptr %o1, align 4
  %sgt = icmp sgt <4 x i1> %x, %y
  %sgt8 = zext <4 x i1> %sgt to <4 x i8>
  %o2 = getelementptr i8, ptr %bits, i64 8
  store <4 x i8> %sgt8, ptr %o2, align 4
  %sge = icmp sge <4 x i1> %x, %y
  %sge8 = zext <4 x i1> %sge to <4 x i8>
  %o3 = getelementptr i8, ptr %bits, i64 12
  store <4 x i8> %sge8, ptr %o3, align 4
  %ult = icmp ult <4 x i1> %x, %y
  %ult8 = zext <4 x i1> %ult to <4 x i8>
  %o4 = getelementptr i8, ptr %bits, i64 16
  store <4 x i8> %ult8, ptr %o4, align 4
  %eq = icmp eq <4 x i1> %x, %y
  %eq8 = zext <4 x i1> %eq to <4 x i8>
  %o5 = getelementptr i8, ptr %bits, i64 20
  store <4 x i8> %eq8, ptr %o5, align 4
  %fromf = fptosi <4 x float> %fin to <4 x i1>
  %fromf8 = zext <4 x i1> %fromf to <4 x i8>
  %o6 = getelementptr i8, ptr %bits, i64 24
  store <4 x i8> %fromf8, ptr %o6, align 4
  %fromd = fptosi <4 x double> %din to <4 x i1>
  %fromd8 = zext <4 x i1> %fromd to <4 x i8>
  %o7 = getelementptr i8, ptr %bits, i64 28
  store <4 x i8> %fromd8, ptr %o7, align 4
  %shift = ashr <4 x i1> %x, zeroinitializer
  %shift8 = zext <4 x i1> %shift to <4 x i8>
  %o8 = getelementptr i8, ptr %bits, i64 32
  store <4 x i8> %shift8, ptr %o8, align 4
  ret void
}

; Only 0 divided by -1 is defined. Keep the operands dynamic.
define void @div_i1(ptr %a, ptr %b, ptr %out) {
  %a4 = load <4 x i8>, ptr %a, align 4
  %b4 = load <4 x i8>, ptr %b, align 4
  %x4 = trunc <4 x i8> %a4 to <4 x i1>
  %y4 = trunc <4 x i8> %b4 to <4 x i1>
  %q4 = sdiv <4 x i1> %x4, %y4
  %r4 = srem <4 x i1> %x4, %y4
  %qbytes = zext <4 x i1> %q4 to <4 x i8>
  %rbytes = zext <4 x i1> %r4 to <4 x i8>
  store <4 x i8> %qbytes, ptr %out, align 4
  %o4 = getelementptr i8, ptr %out, i64 4
  store <4 x i8> %rbytes, ptr %o4, align 4
  %x = extractelement <4 x i1> %x4, i32 0
  %y = extractelement <4 x i1> %y4, i32 0
  %q = sdiv i1 %x, %y
  %r = srem i1 %x, %y
  %q8 = zext i1 %q to i8
  %r8 = zext i1 %r to i8
  %o8 = getelementptr i8, ptr %out, i64 8
  %o9 = getelementptr i8, ptr %out, i64 9
  store i8 %q8, ptr %o8, align 1
  store i8 %r8, ptr %o9, align 1
  ret void
}
