; llvm-cbe-fpclass.patch refuses llvm.is.fpclass of a scalable vector: C has
; no type for a vector whose length is only known at run time.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define <vscale x 2 x i1> @unsupported_fpclass_scalable(<vscale x 2 x double> %x) {
  %r = call <vscale x 2 x i1> @llvm.is.fpclass.nxv2f64(<vscale x 2 x double> %x, i32 540)
  ret <vscale x 2 x i1> %r
}

declare <vscale x 2 x i1> @llvm.is.fpclass.nxv2f64(<vscale x 2 x double>, i32 immarg)
