#include "generic_init.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <string>

namespace {

int test_seed;

// Two 2x3 matrices with ld=4 and batch stride=15.
using Buffer = std::array<float, 30>;
constexpr int logical_offsets[] = {0, 1, 4, 5, 8, 9, 15, 16, 19, 20, 23, 24};

bool test_strided_constant() {
  Buffer actual;
  actual.fill(-99.0f);
  Buffer expected = actual;
  for (int offset : logical_offsets) expected[offset] = 2.5f;

  void *buffers[] = {actual.data()};
  initHost<float>{}(MBLAS_R_32F, "constant", buffers, 2, 3, 4, 2, 15, 1, false, 2.5f);
  for (size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != expected[i]) {
      std::cerr << "constant at offset " << i << ": expected " << expected[i]
                << ", got " << actual[i] << '\n';
      return false;
    }
  }
  return true;
}

bool test_rotating_trig(bool sine) {
  Buffer actual[2];
  for (auto &buffer : actual) buffer.fill(-99.0f);
  void *buffers[] = {actual[0].data(), actual[1].data()};
  initHost<float>{}(MBLAS_R_32F, "trig_float", buffers, 2, 3, 4, 2, 15, 2, sine, 0.5f);
  for (size_t rotation = 0; rotation < std::size(actual); ++rotation) {
    for (int offset : logical_offsets) {
      // The phase advances by the logical element count, not the padded size.
      const double phase = rotation * std::size(logical_offsets) + offset;
      const double expected = 0.5 * (sine ? std::sin(phase) : std::cos(phase));
      const float value = actual[rotation][offset];
      if (!(std::abs(value - expected) <= 1e-6)) {
        std::cerr << (sine ? "sin" : "cos") << " rotation " << rotation << " at offset "
                  << offset << ": expected " << expected << ", got " << value << '\n';
        return false;
      }
    }
  }
  return true;
}

template <typename Storage>
std::array<Storage, 64> seeded_fill(const std::string &mode, mblas_data_type type, int seed) {
  test_seed = seed;
  std::array<Storage, 64> values{};
  void *buffers[] = {values.data()};
  // FP8 also dispatches through initHost<float>, but native fills write raw bytes.
  initHost<float>{}(type, mode, buffers, 8, 8, 8, 1, 64, 1, true);
  return values;
}

template <typename Storage>
bool test_seeded_fill(const std::string &mode, mblas_data_type type) {
  const auto first = seeded_fill<Storage>(mode, type, 42);
  const auto repeat = seeded_fill<Storage>(mode, type, 42);
  const auto other = seeded_fill<Storage>(mode, type, 43);
  const size_t bytes = first.size() * sizeof(Storage);
  if (std::memcmp(first.data(), repeat.data(), bytes) != 0) {
    std::cerr << mode << ": seed 42 did not reproduce the same bytes\n";
    return false;
  }
  if (std::memcmp(first.data(), other.data(), bytes) == 0) {
    std::cerr << mode << ": seeds 42 and 43 produced identical bytes\n";
    return false;
  }
  return true;
}

bool test_alternating_rand_int() {
  const auto first = seeded_fill<float>("rand_int", MBLAS_R_32F, 42);
  for (size_t i = 0; i < first.size(); ++i) {
    const float magnitude = (i % 8 + i / 8) % 2 ? first[i] : -first[i];
    if (!(magnitude >= 1 && magnitude <= 10 && std::trunc(magnitude) == magnitude)) {
      std::cerr << "rand_int: unexpected alternating value " << first[i] << " at offset " << i << '\n';
      return false;
    }
  }
  return true;
}

}  // namespace

int mblas_init_detail::seed() { return test_seed; }

int main() {
  if (!test_strided_constant()) return 1;
  if (!test_rotating_trig(true) || !test_rotating_trig(false)) return 1;
  for (const char *mode : {"norm_dist_0.34375_0.08", "uniform_dist_-3_3", "pow2_binomial_10",
                           "uniform_trig", "rand_int"}) {
    if (!test_seeded_fill<float>(mode, MBLAS_R_32F)) return 1;
  }
  if (!test_seeded_fill<uint8_t>("uniform_native", MBLAS_R_8F_E4M3)) return 1;
  if (!test_alternating_rand_int()) return 1;
  return 0;
}
