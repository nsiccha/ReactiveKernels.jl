#include "kernel.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef RK_AGGREGATE_AD
extern double agg_derivative(double theta, int64_t n, bool active);
#endif

static void transition_checks(void) {
  double x[32], bank[64], checkpoint[64], values[32];
  const int64_t lengths[] = {0, 1, 7, 32};
  for (int k = 0; k < 4; ++k) {
    int64_t n = lengths[k];
    for (int64_t i = 0; i < n; ++i) x[i] = (double)(i + 1);
    for (int64_t i = 0; i < 2 * n; ++i) bank[i] = (double)i;
    agg_transition_inputs in = {{3.0, {x, n}}, {bank, n, 2}, 4, n != 0, 1, 2.0};
    agg_transition_outputs out = {0};
    out.rk_result.item_1.item_2.data = checkpoint;
    out.rk_result.item_1.item_2.capacity = 64;
    out.rk_result.item_2.rk_values.data = values;
    out.rk_result.item_2.rk_values.capacity = 32;
    assert(agg_transition(&in, &out) == 0);
    assert(out.rk_result.item_1.item_1 == 11.0);
    assert(out.rk_result.item_1.item_2.rows == n && out.rk_result.item_1.item_2.cols == 2);
    assert(out.rk_result.item_2.rk_values.length == n);
    assert(out.rk_result.item_2.rk_total == n * (n + 1) / 2.0);
    assert(fabs(out.rk_score - (n ? log(2.0) : 2.0)) < 1e-14);
    for (int64_t i = 0; i < 2 * n; ++i) assert(checkpoint[i] == bank[i] + (i == n ? 8.0 : 0.0));
    for (int64_t i = 0; i < n; ++i) assert(values[i] == x[i]);

    /* Query every array, and mixed query/publication. */
    agg_transition_outputs query = {0};
    assert(agg_transition(&in, &query) == 0);
    assert(query.rk_result.item_1.item_2.rows == n);
    assert(query.rk_result.item_2.rk_values.length == n);
    query.rk_result.item_2.rk_values.data = values;
    query.rk_result.item_2.rk_values.capacity = 32;
    assert(agg_transition(&in, &query) == 0);

    /* Reusing the checkpoint's input storage is safe across repeated calls. */
    out.rk_result.item_1.item_2.data = bank;
    assert(agg_transition(&in, &out) == 0);
    assert(agg_transition(&in, &out) == 0);
    if (n) assert(bank[n] == n + 16.0);
  }

  agg_transition_inputs in = {{3.0, {x, 7}}, {bank, 7, 2}, 4, true, 1, 2.0};
  agg_transition_outputs out;
  memset(&out, 0, sizeof(out));
  out.rk_result.item_1.item_2.data = checkpoint;
  out.rk_result.item_1.item_2.capacity = 64;
  out.rk_result.item_2.rk_values.data = values;
  out.rk_result.item_2.rk_values.capacity = 6; /* last destination is too small */
  for (int i = 0; i < 64; ++i) checkpoint[i] = -99.0;
  for (int i = 0; i < 32; ++i) values[i] = -88.0;
  agg_transition_outputs before = out;
  assert(agg_transition(&in, &out) == 6);
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  for (int i = 0; i < 64; ++i) assert(checkpoint[i] == -99.0);
  for (int i = 0; i < 32; ++i) assert(values[i] == -88.0);

  out.rk_result.item_2.rk_values.capacity = 32;
  before = out;
  in.rk_row = 999;
  assert(agg_transition(&in, &out) == 3);
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  in.rk_row = 1; in.rk_theta = -2.0;
  assert(agg_transition(&in, &out) == 4);
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  in.rk_active = false; in.rk_row = INT64_MAX;
  assert(agg_transition(&in, &out) == 0); /* inactive invalid access and log */
  assert(out.rk_score == -2.0);

  before = out;
  in.rk_bank.rows = INT64_MAX;
  assert(agg_transition(&in, &out) == 1);
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  in.rk_bank.rows = -1;
  assert(agg_transition(&in, &out) == 1);
  in.rk_bank.rows = 7; in.rk_pair.item_2.data = NULL;
  assert(agg_transition(&in, &out) == 1);
  assert(agg_transition(NULL, &out) == 1);
  assert(agg_transition(&in, NULL) == 1);
}

static void alias_checks(void) {
  double x[] = {1, 2, 3}, y[] = {4, 5, 6};
  agg_swap_inputs in = {{x, 3}, {y, 3}};
  agg_swap_outputs out = {{{y, 3, 0}, {x, 3, 0}}};
  assert(agg_swap(&in, &out) == 0);
  for (int i = 0; i < 3; ++i) { assert(x[i] == i + 4); assert(y[i] == i + 1); }
  out.rk_result.item_2.data = y + 1;
  agg_swap_outputs before = out;
  assert(agg_swap(&in, &out) == 1); /* overlapping output destinations */
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  out.rk_result.item_2.data = (double*)&out;
  assert(agg_swap(&in, &out) == 1); /* destination overlaps metadata */
  double a[3] = {0}, b[3] = {0};
  in.rk_x.length = 1;
  out.rk_result.item_1.data = a; out.rk_result.item_2.data = b;
  assert(agg_swap(&in, &out) == 0);
  assert(out.rk_result.item_1.length == 1 && out.rk_result.item_2.length == 3);
  assert(a[0] == 4 && b[2] == 3);
  in.rk_x.data = NULL; in.rk_x.length = 0;
  assert(agg_swap(&in, &out) == 0);
  assert(out.rk_result.item_1.length == 0 && out.rk_result.item_2.length == 3);
}

static void allocation_checks(void) {
  double data[35];
  agg_matrix_inputs in = {5, 7, 2.0};
  agg_matrix_outputs out = {{data, 35, 0, 0}};
  assert(agg_matrix(&in, &out) == 0);
  assert(out.rk_result.rows == 5 && out.rk_result.cols == 7);
  for (int i = 0; i < 35; ++i) assert(data[i] == (i == 34 ? 3.0 : 2.0));
  in.rk_rows = 0;
  assert(agg_matrix(&in, &out) == 0);
  assert(out.rk_result.rows == 0 && out.rk_result.cols == 7);
  agg_matrix_outputs before = out;
  in.rk_rows = -1;
  assert(agg_matrix(&in, &out) == 2);
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  in.rk_rows = INT64_MAX;
  assert(agg_matrix(&in, &out) == 2);

  agg_named_inputs named_in = {{true, -4, 1.25f}};
  agg_named_outputs named_out = {0};
  assert(agg_named(&named_in, &named_out) == 0);
  assert(named_out.rk_result.rk_flag);
  assert(named_out.rk_result.rk_small == -4);
  assert(named_out.rk_result.rk_value == 1.25f);
  agg_port_name_inputs port_in = {{4.0, {data, 35}}};
  agg_port_name_outputs port_out = {0};
  assert(agg_port_name(&port_in, &port_out) == 0);
  assert(port_out.rk_result == 75.0);
}

static void input_overlap_checks(void) {
  /* The body writes the output record through a __restrict pointer, so an
     input array that overlaps the record is refused with status 1 and the
     record is unchanged. An empty array at the same address overlaps
     nothing, and one beside the record is an ordinary input. */
  double x[] = {1.0}, bank[] = {5.0}, checkpoint[2], values[1];
  agg_transition_outputs out;
  memset(&out, 0, sizeof(out));
  out.rk_result.item_1.item_2.data = checkpoint;
  out.rk_result.item_1.item_2.capacity = 2;
  out.rk_result.item_2.rk_values.data = values;
  out.rk_result.item_2.rk_values.capacity = 1;
  agg_transition_inputs in = {{3.0, {x, 1}}, {&out.rk_score, 1, 1}, 4, false, 1, 2.0};
  agg_transition_outputs before = out;
  assert(agg_transition(&in, &out) == 1); /* a matrix holds the record's score */
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  in.rk_bank.cols = 0;
  assert(agg_transition(&in, &out) == 0);
  assert(out.rk_result.item_1.item_1 == 11.0 && out.rk_result.item_1.item_2.cols == 0);
  assert(out.rk_score == 2.0);
  in.rk_bank.data = bank; in.rk_bank.cols = 1;
  in.rk_pair.item_2.data = &out.rk_score;
  before = out;
  assert(agg_transition(&in, &out) == 1); /* a vector holds the record's score */
  assert(memcmp(&out, &before, sizeof(out)) == 0);
  in.rk_pair.item_2.data = x;
  assert(agg_transition(&in, &out) == 0);
  assert(out.rk_result.item_2.rk_total == 1.0 && checkpoint[0] == 5.0);
}

int main(void) {
  transition_checks(); alias_checks(); allocation_checks(); input_overlap_checks();
#ifdef RK_AGGREGATE_AD
  const int64_t lengths[] = {0, 1, 7, 32};
  for (int i = 0; i < 4; ++i) for (int active = 0; active <= 1; ++active) {
    if (active && lengths[i] == 0) continue;
    double theta = 2.0, derivative = agg_derivative(theta, lengths[i], active != 0);
    assert(fabs(derivative - (active ? 8.5 : 5.0)) < 1e-12);
    printf("AD %lld %s %.17g %.17g\n", (long long)lengths[i], active ? "true" : "false", theta, derivative);
  }
#endif
  puts("aggregate C ABI checks passed");
  return 0;
}
