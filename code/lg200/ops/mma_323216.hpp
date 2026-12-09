#pragma once

#include <array>
#include <cstdint>

namespace lgpu::test {

using Mma323216Source = std::array<std::array<std::uint32_t, 32>, 4>;
using Mma323216Result = std::array<std::array<std::uint32_t, 32>, 32>;

// Tuples are indexed by register, then by hardware lane. The inputs are
// packed least-significant byte first. This models a converged 32-lane wave.
inline Mma323216Result oracle_v_mma_323216(const Mma323216Source& a,
                                          const Mma323216Source& b,
                                          Mma323216Result accumulator,
                                          bool signed_a, bool signed_b) {
  auto element = [](std::uint32_t word, unsigned k, bool is_signed) {
    const int byte = (word >> (8 * (k % 4))) & 0xff;
    return is_signed && byte >= 128 ? byte - 256 : byte;
  };
  for (unsigned word = 0; word < 32; ++word) {
    for (unsigned lane = 0; lane < 32; ++lane) {
      const unsigned row = 8 * (word / 8) + lane / 4;
      const unsigned col = 8 * ((word % 8) / 2) + 2 * (lane % 4) + word % 2;
      for (unsigned k = 0; k < 16; ++k) {
        const unsigned a_lane = 4 * (row % 8) + k / 4;
        const unsigned b_lane = 4 * (col % 8) + k / 4;
        accumulator[word][lane] += element(a[row / 8][a_lane], k, signed_a) *
                                   element(b[col / 8][b_lane], k, signed_b);
      }
    }
  }
  return accumulator;
}

}  // namespace lgpu::test
