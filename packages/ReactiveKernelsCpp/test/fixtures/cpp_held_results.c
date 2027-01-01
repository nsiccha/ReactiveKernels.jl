// Results in two steps: `name_hold` evaluates and keeps, `name_take` copies out.
#undef NDEBUG
#include "kernel.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static long allocations;
#ifdef RK_COUNT_ALLOCATIONS
void *__real_malloc(size_t bytes);
void *__wrap_malloc(size_t bytes) { ++allocations; return __real_malloc(bytes); }
#endif

static void vector(void) {
    rk_cpp_workspace *w = scaled_workspace_new();
    assert(w);
    const double x[] = {1, 2, 3}, two = 7.38905609893065, one = 2.718281828459045;
    double y[3] = {-1, -1, -1}, plain[3], other[3];
    int64_t n = -7, m = -7;

    // Nothing is held yet, and holding needs a workspace and a place for the length.
    assert(scaled_take(w, y, 3, &n) == 1 && scaled_take(NULL, y, 3, &n) == 1);
    assert(scaled_hold(NULL, x, 3, two, &n) == 5 && scaled_hold(w, x, 3, two, NULL) == 1);
    assert(scaled_hold(w, x, -1, two, &n) == 1 && n == -7);

    assert(scaled(x, 3, two, plain, 3, &m) == 0 && m == 3);
    assert(scaled_hold(w, x, 3, two, &n) == 0 && n == 3);
    // A refused copy changes nothing and keeps the result.
    m = -7;
    assert(scaled_take(w, y, 2, &m) == 6 && m == -7 && y[0] == -1);
    assert(scaled_take(w, NULL, 3, &m) == 6 && scaled_take(w, y, 3, NULL) == 1);
    // Another entry cannot take it, and may use the workspace meanwhile.
    assert(shifted_take(w, y, 3, &m) == 1);
    assert(shifted_ws(w, x, 3, 0.5, other, 3, &m) == 0 && other[2] == 3.5);
    assert(scaled_take(w, y, 3, &m) == 0 && m == 3 && !memcmp(y, plain, sizeof y));
    assert(scaled_take(w, y, 3, &m) == 1);

    // The next hold replaces a result, also where it fails.
    assert(scaled_hold(w, x, 3, two, &n) == 0 && scaled_hold(w, x, 2, one, &n) == 0 && n == 2);
    assert(scaled_take(w, y, 3, &m) == 0 && m == 2 && y[0] == 1 && y[1] == 2);
    assert(scaled_hold(w, x, 3, two, &n) == 0);
    n = -7;
    assert(scaled_hold(w, x, 3, -1.0, &n) == 4 && n == -7 && scaled_take(w, y, 3, &m) == 1);
    assert(scaled_hold(w, x, 3, two, &n) == 0 && shifted_hold(w, x, 3, 0.5, &n) == 0);
    assert(scaled_take(w, y, 3, &m) == 1 && shifted_take(w, y, 3, &m) == 0 && y[0] == 1.5);

    // An empty result, and one that reads the input.
    assert(scaled_hold(w, NULL, 0, two, &n) == 0 && n == 0 && scaled_take(w, NULL, 0, &m) == 0 && m == 0);
    assert(tail_hold(w, x, 3, &n) == 0 && n == 2 && tail_take(w, y, 3, &m) == 0 && m == 2 && y[0] == 2 && y[1] == 3);

    // A repeated pair takes its memory from the workspace.
    allocations = 0;
    for (int i = 0; i < 100; ++i)
        assert(scaled_hold(w, x, 3, two, &n) == 0 && scaled_take(w, y, n, &m) == 0);
    assert(allocations == 0);

    // Freeing the workspace frees a result nobody took.
    assert(scaled_hold(w, x, 3, two, &n) == 0);
    scaled_workspace_free(w);
}

static void record(void) {
    rk_cpp_workspace *w = parts_workspace_new();
    assert(w);
    double x[] = {1, 2, 3}, y[] = {4, 5, 6};
    parts_inputs input = {{x, 3}, {y, 3}};
    parts_outputs out = {0};
    assert(parts_take(w, &out) == 1 && parts_hold(NULL, &input, &out) == 5);
    assert(parts_hold(w, NULL, &out) == 1 && parts_hold(w, &input, NULL) == 1);
    assert(parts_hold(w, &input, &out) == 0);
    assert(out.rk_total == 21 && out.rk_table.rows == 3 && out.rk_table.cols == 2);
    assert(out.rk_pair.item_1.length == 3 && out.rk_pair.item_2.length == 3 && !out.rk_table.data);

    // The results of `pair` read the inputs: exchange the two buffers.
    double table[6] = {0};
    out.rk_table.data = table;
    out.rk_table.capacity = 6;
    out.rk_pair.item_1.data = y;
    out.rk_pair.item_1.capacity = 3;
    out.rk_pair.item_2.data = y;
    out.rk_pair.item_2.capacity = 3;
    parts_outputs before;
    memcpy(&before, &out, sizeof out);
    assert(parts_take(w, &out) == 1 && !memcmp(&before, &out, sizeof out) && table[0] == 0);
    out.rk_pair.item_2.data = x;
    out.rk_pair.item_2.capacity = 2;
    assert(parts_take(w, &out) == 6 && table[0] == 0 && x[0] == 1);
    out.rk_pair.item_2.capacity = 3;
    assert(parts_take(w, NULL) == 1 && parts_take(w, &out) == 0);
    assert(y[0] == 1 && y[2] == 3 && x[0] == 4 && x[2] == 6);
    assert(table[0] == 1 && table[2] == 3 && table[3] == 4 && table[5] == 6 && out.rk_total == 21);
    assert(parts_take(w, &out) == 1);
    parts_workspace_free(w);
}

static void nested(void) {
    rk_cpp_workspace *w = grouped_workspace_new();
    assert(w);
    int64_t widths[] = {2, 0, 3};
    for (int round = 0; round < 3; ++round) {
        widths[1] = round;
        grouped_inputs input = {{widths, 3}};
        grouped_outputs out = {0};
        assert(grouped_hold(w, &input, &out) == 0);
        assert(out.rk_count == 3 && out.rk_rows.length == 3 && out.rk_rows.values.length == 5 + round);
        grouped_outputs_rk_rows_element rows[3] = {{0}};
        int64_t values[7] = {0};
        out.rk_rows.data = rows;
        out.rk_rows.capacity = 3;
        out.rk_rows.values.data = values;
        out.rk_rows.values.capacity = 4;
        assert(grouped_take(w, &out) == 6 && !rows[0].data);
        out.rk_rows.values.capacity = 5 + round;
        assert(grouped_take(w, &out) == 0);
        assert(rows[0].data == values && rows[1].length == round && rows[2].data == values + 2 + round);
        assert(rows[2].length == 3 && rows[2].data[2] == 3);
    }
    grouped_workspace_free(w);
}

int main(void) {
    vector();
    record();
    nested();
    return 0;
}
