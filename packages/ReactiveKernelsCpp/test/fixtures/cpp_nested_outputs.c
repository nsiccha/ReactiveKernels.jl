#include "kernel.h"
#include <assert.h>
#include <string.h>

static void preparation(void) {
    prep_inputs input = {3};
    prep_outputs out = {0};
    assert(prep(&input, &out) == 0);
    assert(out.rk_result == 3 && out.rk_rows.length == 1 && out.rk_rows.values.length == 3);
    prep_outputs_rk_rows_element row = {0};
    int64_t values[3] = {0};
    out.rk_rows.data = &row;
    out.rk_rows.capacity = 1;
    out.rk_rows.values.data = values;
    out.rk_rows.values.capacity = 3;
    assert(prep(&input, &out) == 0);
    assert(row.data == values && row.length == 3 && values[0] == 1 && values[2] == 3);
    consume_inputs_rk_rows_element borrowed = {row.data, row.length};
    consume_inputs next = {{&borrowed, 1}};
    consume_outputs sum = {0};
    assert(consume(&next, &sum) == 0 && sum.rk_total == 6);
    input.rk_n = 0;
    out.rk_rows.values.data = NULL;
    out.rk_rows.values.capacity = 0;
    assert(prep(&input, &out) == 0 && out.rk_result == 0);
    assert(out.rk_rows.length == 1 && row.length == 0 && row.data == NULL);
}

static void ragged(void) {
    int64_t widths[] = {2, 0, 3};
    grouped_inputs input = {{widths, 3}};
    grouped_outputs out = {0};
    assert(grouped(&input, &out) == 0);
    assert(out.rk_count == 3 && out.rk_rows.length == 3 && out.rk_rows.values.length == 5);
    grouped_outputs_rk_rows_element table[3] = {{0}};
    int64_t values[5] = {0};
    out.rk_rows.data = table;
    out.rk_rows.capacity = 3;
    out.rk_rows.values.data = values;
    out.rk_rows.values.capacity = 5;
    assert(grouped(&input, &out) == 0);
    assert(table[0].data == values && table[0].length == 2 && table[1].length == 0);
    assert(table[2].data == values + 2 && table[2].length == 3);
    assert(!memcmp(values, (int64_t[]){1,2,1,2,3}, sizeof values));

    // Neither a failed resize nor a conflicting destination can change the
    // record, descriptors or values. Exercise growth of each independently.
    unsigned char record[sizeof out], saved[sizeof table];
    memcpy(saved, table, sizeof table);
    widths[0] = 4;
    memcpy(record, &out, sizeof out);
    assert(grouped(&input, &out) == 6 && !memcmp(record, &out, sizeof out));
    widths[2] = 1;
    out.rk_rows.capacity = 2;
    memcpy(record, &out, sizeof out);
    assert(grouped(&input, &out) == 6 && !memcmp(record, &out, sizeof out));
    out.rk_rows.capacity = 3;
    out.rk_rows.values.data = (int64_t *)table;
    memcpy(record, &out, sizeof out);
    assert(grouped(&input, &out) == 1 && !memcmp(record, &out, sizeof out));
    out.rk_rows.values.data = &out.rk_count;
    memcpy(record, &out, sizeof out);
    assert(grouped(&input, &out) == 1 && !memcmp(record, &out, sizeof out));
    assert(!memcmp(saved, table, sizeof table));
    assert(!memcmp(values, (int64_t[]){1,2,1,2,3}, sizeof values));
    out.rk_rows.values.data = values;
    assert(grouped(&input, &out) == 0 && table[2].data == values + 4);
    assert(!memcmp(values, (int64_t[]){1,2,3,4,1}, sizeof values));
    input.rk_widths.length = 0;
    assert(grouped(&input, &out) == 0 && out.rk_count == 0);
    assert(out.rk_rows.length == 0 && out.rk_rows.values.length == 0);
}

static void aliasing(void) {
    int64_t data[] = {3, 4, 1, 2}, flat[] = {-1, -1};
    echo_rows_inputs_rk_rows_element rows[] = {{data + 2, 2}, {data, 2}};
    echo_rows_inputs input = {{rows, 2}, 9, true};
    echo_rows_outputs_rk_result_item_1_element table[2] = {{0}};
    echo_rows_outputs out = {0};
    out.rk_result.item_1.data = table;
    out.rk_result.item_1.capacity = 2;
    out.rk_result.item_1.values.data = data;
    out.rk_result.item_1.values.capacity = 4;
    out.rk_result.item_2.data = flat;
    out.rk_result.item_2.capacity = 2;
    assert(echo_rows(&input, &out) == 3);
    assert(!memcmp(data, (int64_t[]){3,4,1,2}, sizeof data) && flat[0] == -1 && !table[0].data);
    input.rk_enabled = false;
    assert(echo_rows(&input, &out) == 0);
    assert(!memcmp(data, (int64_t[]){1,2,3,4}, sizeof data) && flat[0] == 1 && flat[1] == 2);
    assert(table[0].data == data && table[1].data == data + 2);
}

int main(void) {
    preparation();
    ragged();
    aliasing();
    return 0;
}
