; llvm-cbe-fpclass.patch lowers llvm.is.fpclass of float and double only. The
; x87 80-bit encoding has an explicit integer bit and encodings that are none
; of the IEEE classes, so it is refused rather than read as an IEEE value.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i1 @unsupported_fpclass_fp80(x86_fp80 %x) {
  %r = call i1 @llvm.is.fpclass.f80(x86_fp80 %x, i32 540)
  ret i1 %r
}

declare i1 @llvm.is.fpclass.f80(x86_fp80, i32 immarg)
