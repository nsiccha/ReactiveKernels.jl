; Reduced exporter regression for phis, https://llvm.org/docs/LangRef.html#phi-instruction.
; Upstream llvm-cbe gives every phi a temporary that each predecessor sets
; before its branch, one copy per phi and edge. A phi whose defined incoming
; values (those not undef or poison) are all one value reads that value at
; the start of its block instead, and another phi shares one variable with its
; incoming instructions where no two of their values are live at once, its
; constant edges setting that variable (llvm-cbe-phi-coalescing.patch). Each
; function below prints what LLVM's own code for it computes, also where a
; read or a shared variable would be wrong.
;
; fan_in: an exit with five predecessors, as RK's first-error exits. Each
;   cache pointer is set from the block that allocates it on, and the edges
;   before that give undef or poison; the status says which caches exist.
;   Other phis there take the argument, a constant, and one value per edge.
; realloc_loop: two values per phi, the pointer before and after realloc.
; swap: two phis of one header that exchange their values, and a phi reading
;   one of them, which must see its value from before the header.
; loop_value: a value defined in a loop, read after it and by the next
;   iteration's header phi; and a value used only by such a phi, which is
;   printed inline.
; aggregate: a structure and a vector from loads, and an insertvalue chain
;   that updates its variable in place.
; counter: counters that start at constants, which set the shared variable
;   on the edge into the loop.
; const_edge: a value that is one edge's incoming value and is used after the
;   phi's block, which a constant set on the other edge would overwrite.
; inline_compare: a comparison, which llvm-cbe prints where it is used, in
;   another block's branch, reads a loop value after its successor is computed;
;   and a value a phi's copy reads through an instruction printed inline (see
;   psq in loop_value).
; vector_update: a vector loop phi updated in place by insertelement whose
;   element expression reads the same phi; coalescing must omit the
;   self-assignment copy (Clang -Wself-assign).
; struct_update: a structure loop phi updated in place by a single insertvalue
;   (not an aggregate chain), an empty-field insertvalue, and a zero-index
;   getelementptr sharing its operand's variable.
; insert_clobber: two-statement insertelement and insertvalue instructions
;   whose element or field expression reads a loop phi while the aggregate or
;   vector operand is a different value; coalescing would overwrite the
;   variable before the second statement reads it, so both phis must keep
;   their temporaries.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%pair = type { i64, double }
%with_empty = type { i64, {} }

declare ptr @malloc(i64)
declare ptr @realloc(ptr, i64)
declare void @free(ptr)

define i64 @fan_in(i64 %n) {
entry:
  %e0 = icmp eq i64 %n, 0
  br i1 %e0, label %exit, label %b1

b1:
  %c1 = call ptr @malloc(i64 16)
  %v1 = mul i64 %n, 3
  store i64 %v1, ptr %c1, align 8
  %e1 = icmp eq i64 %n, 1
  br i1 %e1, label %exit, label %b2

b2:
  %c2 = call ptr @malloc(i64 16)
  %v2 = add i64 %v1, 7
  store i64 %v2, ptr %c2, align 8
  %e2 = icmp eq i64 %n, 2
  br i1 %e2, label %exit, label %b3

b3:
  %e3 = icmp eq i64 %n, 3
  br i1 %e3, label %exit, label %b4

b4:
  br label %exit

exit:
  %st = phi i64 [ 0, %entry ], [ 1, %b1 ], [ 2, %b2 ], [ 2, %b3 ], [ 2, %b4 ]
  %pc1 = phi ptr [ undef, %entry ], [ %c1, %b1 ], [ %c1, %b2 ], [ %c1, %b3 ], [ %c1, %b4 ]
  %pc2 = phi ptr [ poison, %entry ], [ undef, %b1 ], [ %c2, %b2 ], [ %c2, %b3 ], [ %c2, %b4 ]
  %pv2 = phi i64 [ undef, %entry ], [ undef, %b1 ], [ %v2, %b2 ], [ %v2, %b3 ], [ %v2, %b4 ]
  %pn = phi i64 [ %n, %entry ], [ %n, %b1 ], [ %n, %b2 ], [ %n, %b3 ], [ %n, %b4 ]
  %pk = phi i64 [ undef, %entry ], [ 42, %b1 ], [ 42, %b2 ], [ 42, %b3 ], [ 42, %b4 ]
  %has1 = icmp uge i64 %st, 1
  br i1 %has1, label %one, label %done

one:
  %x1 = load i64, ptr %pc1, align 8
  call void @free(ptr %pc1)
  %r1 = add i64 %x1, %pk
  %has2 = icmp uge i64 %st, 2
  br i1 %has2, label %two, label %done

two:
  %x2 = load i64, ptr %pc2, align 8
  call void @free(ptr %pc2)
  %r2a = mul i64 %r1, 1000
  %r2b = add i64 %r2a, %x2
  %r2 = add i64 %r2b, %pv2
  br label %done

done:
  %r = phi i64 [ -1, %exit ], [ %r1, %one ], [ %r2, %two ]
  %rn = mul i64 %r, 10
  %res = add i64 %rn, %pn
  ret i64 %res
}

define i64 @realloc_loop(i64 %n) {
entry:
  %p0 = call ptr @malloc(i64 8)
  store i64 5, ptr %p0, align 8
  %e = icmp ult i64 %n, 2
  br i1 %e, label %exit, label %loop

loop:
  %p = phi ptr [ %p0, %entry ], [ %p1, %loop ]
  %i = phi i64 [ 1, %entry ], [ %i1, %loop ]
  %i1 = add i64 %i, 1
  %size = shl i64 %i1, 3
  %p1 = call ptr @realloc(ptr %p, i64 %size)
  %slot = getelementptr i64, ptr %p1, i64 %i
  %prev = getelementptr i64, ptr %p1, i64 %i
  %before = getelementptr i64, ptr %prev, i64 -1
  %b = load i64, ptr %before, align 8
  %val = add i64 %b, %i1
  store i64 %val, ptr %slot, align 8
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  %q = phi ptr [ %p0, %entry ], [ %p1, %loop ]
  %len = phi i64 [ 1, %entry ], [ %i1, %loop ]
  %lastp = getelementptr i64, ptr %q, i64 %len
  %last = getelementptr i64, ptr %lastp, i64 -1
  %r = load i64, ptr %last, align 8
  call void @free(ptr %q)
  ret i64 %r
}

define i64 @swap(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %x = phi i64 [ 1, %entry ], [ %y, %loop ]
  %y = phi i64 [ 2, %entry ], [ %x, %loop ]
  %z = phi i64 [ undef, %entry ], [ %y, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc1, %loop ]
  %first = icmp eq i64 %i, 0
  %zz = select i1 %first, i64 5, i64 %z
  %t = mul i64 %acc, 100
  %u = mul i64 %x, 10
  %w = add i64 %t, %u
  %acc1 = add i64 %w, %zz
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret i64 %acc1
}

define i64 @loop_value(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %prev = phi i64 [ undef, %entry ], [ %v, %loop ]
  %psq = phi i64 [ undef, %entry ], [ %sq, %loop ]
  %acc = phi i64 [ 0, %entry ], [ %acc1, %loop ]
  %v = mul i64 %i, 3
  %w = add i64 %v, 1
  %sq = mul i64 %i, %i
  %first = icmp eq i64 %i, 0
  %d = select i1 %first, i64 100, i64 %prev
  %d2 = select i1 %first, i64 7, i64 %psq
  %t = mul i64 %acc, 7
  %t2 = add i64 %t, %d
  %acc1 = add i64 %t2, %d2
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  %last = phi i64 [ %w, %loop ]
  %out = mul i64 %acc1, 1000
  %res = add i64 %out, %last
  ret i64 %res
}

define double @aggregate(i64 %n, ptr %p, ptr %q) {
entry:
  %e = icmp eq i64 %n, 0
  br i1 %e, label %exit, label %make

make:
  %s = load %pair, ptr %p, align 8
  %vec = load <2 x double>, ptr %q, align 8
  %nf = sitofp i64 %n to double
  %a0 = insertvalue %pair undef, i64 %n, 0
  %a1 = insertvalue %pair %a0, double %nf, 1
  br label %exit

exit:
  %ps = phi %pair [ undef, %entry ], [ %s, %make ]
  %pv = phi <2 x double> [ poison, %entry ], [ %vec, %make ]
  %pa = phi %pair [ undef, %entry ], [ %a1, %make ]
  br i1 %e, label %none, label %some

none:
  ret double -1.0

some:
  %s0 = extractvalue %pair %ps, 0
  %s1 = extractvalue %pair %ps, 1
  %v0 = extractelement <2 x double> %pv, i64 0
  %v1 = extractelement <2 x double> %pv, i64 1
  %a0f = extractvalue %pair %pa, 0
  %a1f = extractvalue %pair %pa, 1
  %s0f = sitofp i64 %s0 to double
  %a0d = sitofp i64 %a0f to double
  %r1 = fadd double %s0f, %s1
  %r2 = fmul double %v0, %v1
  %r3 = fadd double %a0d, %a1f
  %r4 = fadd double %r1, %r2
  %r = fadd double %r4, %r3
  ret double %r
}

define i64 @counter(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %acc = phi i64 [ 1, %entry ], [ %acc2, %loop ]
  %acc1 = mul i64 %acc, 3
  %acc2 = add i64 %acc1, %i
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = mul i64 %acc2, 1000
  %res = add i64 %r, %i1
  ret i64 %res
}

define i64 @const_edge(i64 %n) {
entry:
  %a = add i64 %n, 1
  %c = icmp sgt i64 %n, 2
  br i1 %c, label %join, label %small

small:
  br label %join

join:
  %p = phi i64 [ %a, %entry ], [ 7, %small ]
  %r = mul i64 %p, 100
  %s = add i64 %r, %a
  ret i64 %s
}

define i64 @inline_compare(i64 %n) {
entry:
  %x0 = add i64 %n, 1
  br label %loop

loop:
  %x = phi i64 [ %x0, %entry ], [ %x1, %check ]
  %k = phi i64 [ 0, %entry ], [ %k1, %check ]
  %c = icmp ult i64 %x, 20
  %x1 = add i64 %x, 3
  %k1 = add i64 %k, 1
  br label %check

check:
  br i1 %c, label %loop, label %exit

exit:
  %r = mul i64 %k1, 1000
  %res = add i64 %r, %x1
  ret i64 %res
}

define double @vector_update(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %vu = phi <2 x double> [ <double 1.0, double 2.5>, %entry ], [ %vu1, %loop ]
  %e0 = extractelement <2 x double> %vu, i64 0
  %inc = fadd double %e0, 1.5
  %vu1 = insertelement <2 x double> %vu, double %inc, i64 0
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  %r0 = extractelement <2 x double> %vu1, i64 0
  %r1 = extractelement <2 x double> %vu1, i64 1
  %r = fadd double %r0, %r1
  ret double %r
}

define double @struct_update(i64 %n, ptr %p) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %su = phi %pair [ { i64 3, double 0.5 }, %entry ], [ %su1, %loop ]
  %eu = phi %with_empty [ { i64 7, {} zeroinitializer }, %entry ], [ %eu1, %loop ]
  %pu = phi ptr [ %p, %entry ], [ %pu1, %loop ]
  %f1 = extractvalue %pair %su, 1
  %f1n = fadd double %f1, 2.0
  %su1 = insertvalue %pair %su, double %f1n, 1
  %eu1 = insertvalue %with_empty %eu, {} undef, 1
  %pu1 = getelementptr i8, ptr %pu
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  %a = extractvalue %pair %su1, 0
  %b = extractvalue %pair %su1, 1
  %c = extractvalue %with_empty %eu1, 0
  %d = load double, ptr %pu1, align 8
  %ac = add i64 %a, %c
  %acf = sitofp i64 %ac to double
  %ab = fadd double %acf, %b
  %res = fadd double %ab, %d
  ret double %res
}

define double @insert_clobber(i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %cv = phi <2 x double> [ <double 3.0, double 4.0>, %entry ], [ %cv1, %loop ]
  %cs = phi %pair [ { i64 7, double 1.0 }, %entry ], [ %cs1, %loop ]
  %ve0 = extractelement <2 x double> %cv, i64 0
  %ve0p = fadd double %ve0, 1.0
  %cv1 = insertelement <2 x double> <double 100.0, double 200.0>, double %ve0p, i64 1
  %se0 = extractvalue %pair %cs, 0
  %se0p = add i64 %se0, 1
  %cs1 = insertvalue %pair { i64 99, double 2.0 }, i64 %se0p, 0
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  %v0 = extractelement <2 x double> %cv1, i64 0
  %v1 = extractelement <2 x double> %cv1, i64 1
  %s0 = extractvalue %pair %cs1, 0
  %s0f = sitofp i64 %s0 to double
  %vv = fadd double %v0, %v1
  %res = fadd double %vv, %s0f
  ret double %res
}
