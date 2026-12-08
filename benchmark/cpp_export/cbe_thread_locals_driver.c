/* Driver for cbe_thread_locals.ll and cbe_thread_locals_other.ll. It links
 * either against the C that llvm-cbe generated from both modules or against
 * the modules compiled by LLVM itself (the reference); standard output is the
 * same for both. Linking at all shows that each shared variable is defined
 * once. Every value read is also compared with the value the modules define,
 * and a mismatch exits with status 1: each thread has its own thread-local
 * variables, starting from their initializers; the linkonce_odr and weak_odr
 * ones are one variable in both modules; each module's internal tl_local is
 * its own. */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The first module's external declaration. */
_Thread_local uint64_t tl_extern = 3;

void tl_read(uint64_t *out);
void tl_bump(uint64_t k);
void other_read(uint64_t *out);
void other_bump(uint64_t k);

enum { MAIN_VALUES = 10, OTHER_VALUES = 6, THREADS = 4 };

static const char *const main_names[MAIN_VALUES] = {
    "tl_extern", "tl_visible",     "tl_visible_zero", "tl_local",
    "tl_local_zero", "tl_shared",  "tl_shared_init",  "tl_weak",
    "shared_init", "shared_zero"};
static const char *const other_names[OTHER_VALUES] = {
    "tl_shared",   "tl_shared_init", "tl_weak",
    "shared_init", "shared_zero",    "tl_local of the other module"};

struct state {
  uint64_t main[MAIN_VALUES];
  uint64_t other[OTHER_VALUES];
};

/* What a thread reads after adding `mine` to the first module's thread-local
 * variables and `theirs` to the second's, while the variables that are not
 * thread-local have grown by `shared`. */
static void expected(struct state *s, uint64_t mine, uint64_t theirs,
                     uint64_t shared) {
  uint64_t both = mine + theirs;
  const uint64_t m[MAIN_VALUES] = {3 + mine,   5 + mine,    mine,
                                   7 + mine,   mine,        both,
                                   11 + both,  13 + both,   17 + shared,
                                   shared};
  const uint64_t o[OTHER_VALUES] = {both,        11 + both, 13 + both,
                                    17 + shared, shared,    70 + theirs};
  memcpy(s->main, m, sizeof m);
  memcpy(s->other, o, sizeof o);
}

static void snapshot(struct state *s) {
  tl_read(s->main);
  other_read(s->other);
}

static int failures;

static void report(const char *label, const struct state *got,
                   const struct state *want) {
  unsigned i;
  for (i = 0; i < MAIN_VALUES; ++i) {
    printf("%s: %s = %llu\n", label, main_names[i],
           (unsigned long long)got->main[i]);
    if (got->main[i] != want->main[i]) {
      fprintf(stderr, "%s: %s is %llu, expected %llu\n", label, main_names[i],
              (unsigned long long)got->main[i],
              (unsigned long long)want->main[i]);
      ++failures;
    }
  }
  for (i = 0; i < OTHER_VALUES; ++i) {
    printf("%s: other module's %s = %llu\n", label, other_names[i],
           (unsigned long long)got->other[i]);
    if (got->other[i] != want->other[i]) {
      fprintf(stderr, "%s: other module's %s is %llu, expected %llu\n", label,
              other_names[i], (unsigned long long)got->other[i],
              (unsigned long long)want->other[i]);
      ++failures;
    }
  }
}

struct job {
  uint64_t k;
  struct state got;
};

static void *run(void *arg) {
  struct job *job = arg;
  tl_bump(job->k);
  tl_bump(job->k);
  snapshot(&job->got);
  return NULL;
}

int main(void) {
  struct state got, want;
  struct job jobs[THREADS];
  pthread_t threads[THREADS];
  char label[32];
  unsigned t;

  snapshot(&got);
  expected(&want, 0, 0, 0);
  report("main at start", &got, &want);

  tl_bump(1);
  other_bump(10);
  snapshot(&got);
  expected(&want, 1, 10, 10);
  report("main after bumps", &got, &want);

  for (t = 0; t < THREADS; ++t) {
    jobs[t].k = t + 1;
    if (pthread_create(&threads[t], NULL, run, &jobs[t]) != 0) {
      fprintf(stderr, "pthread_create failed\n");
      return 2;
    }
  }
  for (t = 0; t < THREADS; ++t)
    pthread_join(threads[t], NULL);
  for (t = 0; t < THREADS; ++t) {
    snprintf(label, sizeof label, "thread %u", t + 1);
    expected(&want, 2 * jobs[t].k, 0, 10);
    report(label, &jobs[t].got, &want);
  }

  snapshot(&got);
  expected(&want, 1, 10, 10);
  report("main after threads", &got, &want);
  return failures ? 1 : 0;
}
