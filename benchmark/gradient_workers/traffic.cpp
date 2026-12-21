// Optional QBDI helper for traffic.jl. Count data references in one call.
// No trace of addresses or values leaves the process.
#include <QBDI.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fpu_control.h>
#include <future>
#include <poll.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {
using namespace QBDI;

struct Bytes {
    rword read, written;
    void add(MemoryAccessType type, rword size) {
        if (type & MEMORY_READ) read += size;
        if (type & MEMORY_WRITE) written += size;
    }
};

struct Span {
    rword begin, end;
    Bytes *count;
    std::vector<bool> reads, writes;

    void record(MemoryAccessType type, rword lo, rword hi) {
        auto first = std::max(begin, lo) - begin;
        auto last = std::min(end, hi) - begin;
        count->add(type, last - first);
        if (type & MEMORY_READ) std::fill(reads.begin()+first, reads.begin()+last, true);
        if (type & MEMORY_WRITE) std::fill(writes.begin()+first, writes.begin()+last, true);
    }
};
} // namespace

// One read/write pair for the callback, then n pairs for buffer access
// volume and n more for the number of distinct buffer bytes touched.
static int trace(rword callback, const rword *bounds, size_t n, Bytes *out) try {
    // QBDI 0.12 cannot preserve AVX-512 registers. A native Julia loop
    // or a library routine such as memmove can use them on these hosts.
    if (__builtin_cpu_supports("avx512f")) return 6;
    std::vector<Span> spans;
    for (size_t i = 0; i < n; ++i) {
        auto start = bounds[2*i], end = bounds[2*i+1];
        if (start < end) spans.push_back({start, end, &out[i+1], {}, {}});
    }
    std::sort(spans.begin(), spans.end(),
              [](const Span &a, const Span &b) { return a.begin < b.begin; });
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i-1].end > spans[i].begin) return 1;
    for (auto &s : spans) {
        s.reads.resize(s.end - s.begin);
        s.writes.resize(s.end - s.begin);
    }

    // A VEX-encoded write to XMM also clears the upper half of YMM.
    // QBDI 0.12 can miss that effect across blocks when it saves only
    // the registers explicitly used by the block. Always switch FP state.
    VM vm("", {}, OPT_DISABLE_MEMORYACCESS_VALUE | OPT_DISABLE_OPTIONAL_FPR);
    // Match the caller's rounding and handling of subnormal values.
    auto *fp = vm.getFPRState();
    fp->mxcsr = _mm_getcsr();
    _FPU_GETCW(fp->rfcw);
    if (!vm.instrumentAllExecutableMaps()) return 2;
    bool incomplete = false;
    auto transfer = [&](VMInstanceRef, const VMState *, GPRState *, FPRState *) {
        incomplete = true; // call into uninstrumented code
        return CONTINUE;
    };
    // QBDI 0.12 narrows the span of a repeated string instruction to
    // uint16_t without flagging overflow. Check the count before it runs.
    auto check_repeat = [&](VMInstanceRef v, GPRState *regs, FPRState *) {
        const auto *inst = v->getInstAnalysis(ANALYSIS_INSTRUCTION | ANALYSIS_DISASSEMBLY);
        auto width = std::max(inst->loadSize, inst->storeSize);
        if (width && regs->rcx > UINT16_MAX / width && std::strstr(inst->disassembly, "rep"))
            incomplete = true;
        return CONTINUE;
    };
    for (auto op : {"MOVS*", "STOS*", "CMPS*", "LODS*", "SCAS*"})
        if (vm.addMnemonicCB(op, PREINST, check_repeat) == INVALID_EVENTID) return 2;
    auto count = [&](VMInstanceRef v, GPRState *, FPRState *) {
        for (const auto &m : v->getInstMemoryAccess()) {
            if (!m.size || (m.flags & (MEMORY_UNKNOWN_SIZE | MEMORY_MINIMUM_SIZE))) {
                incomplete = true;
                continue;
            }
            out[0].add(m.type, m.size);
            // A vector access may straddle a payload boundary. Count only
            // the intersection, including repeated accesses to the same bytes.
            auto lo = m.accessAddress, hi = lo + m.size;
            auto it = std::upper_bound(spans.begin(), spans.end(), lo,
                                       [](rword a, const Span &b) { return a < b.end; });
            for (; it != spans.end() && it->begin < hi; ++it)
                it->record(m.type, lo, hi);
        }
        return CONTINUE;
    };
    if (vm.addVMEventCB(EXEC_TRANSFER_CALL, transfer) == INVALID_EVENTID ||
        vm.addMemAccessCB(MEMORY_READ_WRITE, count) == INVALID_EVENTID) return 2;
    rword returned = 0;
    if (!vm.switchStackAndCall(&returned, callback) || returned != 1) return 3;
    if (incomplete) return 4;
    for (const auto &s : spans) {
        s.count[n].read = std::count(s.reads.begin(), s.reads.end(), true);
        s.count[n].written = std::count(s.writes.begin(), s.writes.end(), true);
    }
    return 0;
} catch (...) {
    return 5;
}

// A blocked native call can't run a Julia timer or another QBDI callback.
// Never unwind through a suspended allocator or resume a partial gradient.
extern "C" int gradient_traffic_bounded_v2(rword callback, const rword *bounds,
                                           size_t n, Bytes *out, int seconds) try {
    std::promise<void> done;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    std::thread guard([deadline, ready = done.get_future()] {
        if (ready.wait_until(deadline) == std::future_status::timeout) {
            constexpr char msg[] = "incomplete trace: native QBDI timeout, discard this run\n";
            // Don't wait for a full stderr pipe on the failure path.
            pollfd err{STDERR_FILENO, POLLOUT, 0};
            if (poll(&err, 1, 0) > 0 && (err.revents & POLLOUT)) {
                [[maybe_unused]] auto sent = write(err.fd, msg, sizeof(msg) - 1);
            }
            _exit(124);
        }
    });
    int status = trace(callback, bounds, n, out);
    done.set_value();
    guard.join();
    return status;
} catch (...) {
    return 5;
}
