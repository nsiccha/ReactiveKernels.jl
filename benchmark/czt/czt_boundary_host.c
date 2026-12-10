#include "kernel.h"
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

enum { CAP = 64 };

static czt_apply_inputs retained(const czt_prepare_outputs* p) {
  czt_apply_inputs in = {0};
#define PART(f, c) \
  in.rk_p.f.c.data = p->rk_p.f.c.data; \
  in.rk_p.f.c.length = p->rk_p.f.c.length
  PART(rk_aw, rk_re); PART(rk_aw, rk_im);
  PART(rk_fft_fv, rk_re); PART(rk_fft_fv, rk_im);
  PART(rk_wd, rk_re); PART(rk_wd, rk_im);
#undef PART
#define RANGE(f) \
  in.rk_p.rk_pad_ranges.f.rk_first = p->rk_p.rk_pad_ranges.f.rk_first; \
  in.rk_p.rk_pad_ranges.f.rk_last = p->rk_p.rk_pad_ranges.f.rk_last
  RANGE(item_1); RANGE(item_2);
#undef RANGE
  in.rk_p.rk_pad_value.rk_re = p->rk_p.rk_pad_value.rk_re;
  in.rk_p.rk_pad_value.rk_im = p->rk_p.rk_pad_value.rk_im;
  return in;
}

typedef struct {
  czt_apply_inputs in;
  int64_t n;
  double phase, step, scale;
} call_case;

static void* apply_checks(void* argument) {
  const call_case* t = argument;
  double re[CAP], im[CAP], x[CAP], xi[CAP];
  czt_apply_inputs in = t->in;
  for (int64_t k = 0; k < in.rk_x.rk_re.length; ++k) {
    x[k] = t->scale * in.rk_x.rk_re.data[k];
    xi[k] = t->scale * in.rk_x.rk_im.data[k];
  }
  in.rk_x.rk_re.data = x; in.rk_x.rk_im.data = xi;
  czt_apply_outputs out = {0};
  out.rk_y.rk_re.data = re; out.rk_y.rk_re.capacity = CAP;
  out.rk_y.rk_im.data = im; out.rk_y.rk_im.capacity = CAP;
  for (int repeat = 0; repeat < 8; ++repeat) {
    assert(czt_apply(&in, &out) == 0);
    assert(out.rk_y.rk_re.length == t->n && out.rk_y.rk_im.length == t->n);
    for (int64_t j = 0; j < t->n; ++j) {
      double rr = 0, ri = 0;
      for (int64_t k = 0; k < in.rk_x.rk_re.length; ++k) {
        double angle = k * (t->phase + j * t->step);
        rr += x[k] * cos(angle) - xi[k] * sin(angle);
        ri += x[k] * sin(angle) + xi[k] * cos(angle);
      }
      assert(fabs(re[j] - rr) < 2e-9 * (1 + fabs(rr)));
      assert(fabs(im[j] - ri) < 2e-9 * (1 + fabs(ri)));
    }
  }
  return NULL;
}

static void check_case(int64_t m, int64_t n, double phase, double step) {
  double zero[CAP] = {0}, x[CAP], xi[CAP], factors[6][CAP] = {{0}};
  for (int64_t k = 0; k < m; ++k) { x[k] = sin(k+1); xi[k] = cos(k+1); }
  czt_prepare_inputs prep = {0};
  prep.rk_template.rk_re.data = prep.rk_template.rk_im.data = zero;
  prep.rk_template.rk_re.length = prep.rk_template.rk_im.length = m;
  prep.rk_phase = phase; prep.rk_step = step; prep.rk_n = n;
  czt_prepare_outputs plan = {0};
  assert(czt_prepare(&prep, &plan) == 0); /* capacity query */
  assert(plan.rk_p.rk_aw.rk_re.length == m);
  assert(plan.rk_p.rk_wd.rk_re.length == n);
  assert(plan.rk_p.rk_fft_fv.rk_re.length == ((m && n) ? m+n-1 : 1));
#define BUFFER(f, c, k) plan.rk_p.f.c.data = factors[k]; plan.rk_p.f.c.capacity = CAP
  BUFFER(rk_aw, rk_re, 0); BUFFER(rk_aw, rk_im, 1);
  BUFFER(rk_fft_fv, rk_re, 2); BUFFER(rk_fft_fv, rk_im, 3);
  BUFFER(rk_wd, rk_re, 4); BUFFER(rk_wd, rk_im, 5);
#undef BUFFER
  assert(czt_prepare(&prep, &plan) == 0);
  double saved[6][CAP]; memcpy(saved, factors, sizeof(saved));
  call_case t = {retained(&plan), n, phase, step, 1};
  t.in.rk_x.rk_re.data = x; t.in.rk_x.rk_im.data = xi;
  t.in.rk_x.rk_re.length = t.in.rk_x.rk_im.length = m;
  apply_checks(&t);
  call_case u = t; u.scale = 2;
  pthread_t a, b;
  assert(pthread_create(&a, NULL, apply_checks, &t) == 0);
  assert(pthread_create(&b, NULL, apply_checks, &u) == 0);
  assert(pthread_join(a, NULL) == 0 && pthread_join(b, NULL) == 0);
  assert(memcmp(saved, factors, sizeof(saved)) == 0);
  for (int64_t k = 0; k < m; ++k) { assert(x[k] == sin(k+1)); assert(xi[k] == cos(k+1)); }

  double re[CAP], im[CAP];
  for (int k = 0; k < CAP; ++k) { re[k] = 123; im[k] = 456; }
  czt_apply_outputs out = {0};
  out.rk_y.rk_re.data = re; out.rk_y.rk_re.capacity = CAP;
  out.rk_y.rk_im.data = im; out.rk_y.rk_im.capacity = CAP;
  czt_apply_outputs before = out;
  t.in.rk_x.rk_im.length = m+1; /* component lengths must match exactly */
  assert(czt_apply(&t.in, &out) == 1);
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  t.in.rk_x.rk_im.length = m;
  if (n) {
    out.rk_y.rk_im.capacity = n-1; before = out;
    assert(czt_apply(&t.in, &out) == 6);
    assert(memcmp(&out, &before, sizeof(out)) == 0);
    out.rk_y.rk_im.capacity = CAP;
    out.rk_y.rk_im.data = re; before = out;
    assert(czt_apply(&t.in, &out) == 1);
    assert(memcmp(&out, &before, sizeof(out)) == 0);
  }
  for (int k = 0; k < CAP; ++k) { assert(re[k] == 123); assert(im[k] == 456); }
  assert(memcmp(saved, factors, sizeof(saved)) == 0);
}

int main(void) {
  const int64_t m[] = {0, 1, 7, 11}, n[] = {0, 1, 5, 13};
  const double steps[] = {-0.43, 0, 0.17, 7.3};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) check_case(m[i], n[j], 0.7, steps[k]);
  check_case(7, 13, -9.6, -0.43);
  puts("CZT C boundary checks passed");
  return 0;
}
