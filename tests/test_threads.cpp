// Copyright (c) 2026 SalatielBM22 (HwyMyPFFFT)
// Licensed under BSD 3-Clause License (see LICENSE).
//
// One Plan shared by several threads. Every thread has its own input and
// output, and each result must be bit-identical to the single-thread result.

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "hwymypffft/hwymypffft.hpp"

namespace {

using hwymypffft::Direction;
using hwymypffft::Plan;
using hwymypffft::Status;
using hwymypffft::TransformKind;

constexpr int kThreads = 4;

enum class Op { kOrderedFwd, kOrderedBwd, kUnorderedFwd, kUnorderedBwd, kReorderInPlace };
constexpr Op kOps[] = {Op::kOrderedFwd, Op::kOrderedBwd, Op::kUnorderedFwd, Op::kUnorderedBwd,
                       Op::kReorderInPlace};

const char* name_of(Op op) {
  switch (op) {
    case Op::kOrderedFwd: return "ordered fwd";
    case Op::kOrderedBwd: return "ordered bwd";
    case Op::kUnorderedFwd: return "unordered fwd";
    case Op::kUnorderedBwd: return "unordered bwd";
    case Op::kReorderInPlace: return "reorder in place";
  }
  return "?";
}

template <typename T>
Status run(const Plan<T>& plan, Op op, const std::vector<T>& in, std::vector<T>& out, T* scratch) {
  switch (op) {
    case Op::kOrderedFwd:
      return plan.transform_ordered(in.data(), out.data(), scratch, Direction::kForward);
    case Op::kOrderedBwd:
      return plan.transform_ordered(in.data(), out.data(), scratch, Direction::kBackward);
    case Op::kUnorderedFwd:
      return plan.transform_unordered(in.data(), plan.bind_spectrum(out.data()), scratch,
                                      Direction::kForward);
    case Op::kUnorderedBwd:
      return plan.transform_unordered(in.data(), plan.bind_spectrum(out.data()), scratch,
                                      Direction::kBackward);
    case Op::kReorderInPlace:
      // reorder takes no scratch argument: in place it uses the plan's own memory.
      std::copy(in.begin(), in.end(), out.begin());
      return plan.reorder(plan.bind_spectrum(static_cast<const T*>(out.data())), out.data(),
                          Direction::kForward);
  }
  return Status::kNotImplemented;
}

// `busy_allowed`: the call may refuse (kPlanBusy), leaving the output untouched,
// but must never return a wrong result nor leave the plan busy afterwards.
template <typename T>
bool shared_plan_case(TransformKind kind, std::size_t n, Op op, bool own_scratch,
                      bool busy_allowed) {
  Plan<T> plan;
  if (Plan<T>::try_create(n, kind, plan) != Status::kOk) return false;
  const std::size_t count = plan.scratch_elements();
  const std::size_t iterations = std::max<std::size_t>(100u, 1000000u / n);

  std::barrier sync(kThreads);
  std::atomic<long> wrong{0};
  std::atomic<long> failed{0};
  auto worker = [&](int seed) {
    std::vector<T> in(count), out(count), expected(count), scratch(count);
    for (std::size_t i = 0; i < count; ++i) {
      in[i] = static_cast<T>(std::sin(0.37 * static_cast<double>(i) * seed + seed));
    }
    T* work = own_scratch ? scratch.data() : nullptr;
    // Reference, computed one thread at a time (no contention yet).
    for (int turn = 0; turn < kThreads; ++turn) {
      sync.arrive_and_wait();
      if (turn == seed - 1 && run(plan, op, in, expected, work) != Status::kOk) ++failed;
    }
    sync.arrive_and_wait();
    const std::vector<T> untouched(count, static_cast<T>(-12345));
    for (std::size_t it = 0; it < iterations; ++it) {
      // In place, the output holds the input, so only the other ops can be marked.
      if (op != Op::kReorderInPlace) out = untouched;
      const Status st = run(plan, op, in, out, work);
      if (st == Status::kPlanBusy && busy_allowed) {
        const std::vector<T>& before = op == Op::kReorderInPlace ? in : untouched;
        if (std::memcmp(out.data(), before.data(), count * sizeof(T)) != 0) ++wrong;
        continue;
      }
      if (st != Status::kOk) {
        ++failed;
      } else if (std::memcmp(out.data(), expected.data(), count * sizeof(T)) != 0) {
        ++wrong;
      }
    }
    // Alone again, one thread at a time: nobody may find the plan still busy.
    for (int turn = 0; turn < kThreads; ++turn) {
      sync.arrive_and_wait();
      if (turn != seed - 1) continue;
      if (run(plan, op, in, out, work) != Status::kOk) {
        ++failed;
      } else if (std::memcmp(out.data(), expected.data(), count * sizeof(T)) != 0) {
        ++wrong;
      }
    }
  };
  std::vector<std::thread> threads;
  for (int t = 1; t <= kThreads; ++t) threads.emplace_back(worker, t);
  for (auto& t : threads) t.join();

  if (wrong.load() == 0 && failed.load() == 0) return true;
  std::fprintf(stderr, "FAIL: f%zu %s N=%zu %s, %s scratch: %ld wrong, %ld errors\n",
               sizeof(T) * 8u, kind == TransformKind::kReal ? "real" : "complex", n, name_of(op),
               own_scratch ? "caller" : "no", wrong.load(), failed.load());
  return false;
}

// Plan memory of at most this many bytes is never shared between calls.
constexpr std::size_t kStackScratchBytes = 16u * 1024u;

template <typename T>
int run_precision() {
  int failures = 0;
  for (TransformKind kind : {TransformKind::kReal, TransformKind::kComplex}) {
    for (std::size_t n : {std::size_t{64}, std::size_t{1024}, std::size_t{16384}}) {
      const std::size_t bytes = n * (kind == TransformKind::kReal ? 1u : 2u) * sizeof(T);
      for (Op op : kOps) {
        // With its own scratch a transform must always succeed. Without one it
        // must succeed up to the stack limit, and may refuse above it.
        if (op != Op::kReorderInPlace) {
          failures += !shared_plan_case<T>(kind, n, op, true, false);
        }
        failures += !shared_plan_case<T>(kind, n, op, false, bytes > kStackScratchBytes);
      }
    }
  }
  return failures;
}

}  // namespace

int main() {
  const int failures = run_precision<float>() + run_precision<double>();
  std::printf("threads: %d failing case(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
