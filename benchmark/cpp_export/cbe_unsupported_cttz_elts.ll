; llvm-cbe-bool-vectors.patch refuses llvm.experimental.cttz.elts of a
; scalable vector: C has no type for a vector whose length is only known at
; run time.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i64 @unsupported_cttz_elts(<vscale x 4 x i1> %mask) {
  %count = call i64 @llvm.experimental.cttz.elts.i64.nxv4i1(<vscale x 4 x i1> %mask, i1 false)
  ret i64 %count
}

declare i64 @llvm.experimental.cttz.elts.i64.nxv4i1(<vscale x 4 x i1>, i1 immarg)
