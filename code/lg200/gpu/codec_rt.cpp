// Round-trip every exact variant through this tree's own codec: decode the
// variant's words, re-encode the operands the decoder produced, and compare the
// words.  A field that moves under that trip is invisible to a case vector -
// the model, the carrier and the decoder all agree on the same wrong layout, and
// the hardware is the only side that disagrees.
//
//   codec_rt --all            every variant, mismatch count and the first few
//   codec_rt --id <variant>   one variant, with both words
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "codec/codec.hpp"

using lgpu::isa::DecodedInst;
using lgpu::isa::EncodedInst;
using lgpu::isa::Operand;

namespace {

int check(const lgpu::isa::ExactVariant& variant, bool verbose) {
  DecodedInst decoded;
  std::string error;
  if (!lgpu::isa::decode_instruction(variant.words.lo, variant.words.hi, decoded,
                                     error)) {
    std::printf("DECODE FAIL %-32s %s\n", variant.variant_id.c_str(),
                error.c_str());
    return 1;
  }
  EncodedInst again;
  if (!lgpu::isa::encode_instruction(decoded.mnemonic, decoded.operands, again,
                                     error)) {
    std::printf("ENCODE FAIL %-32s %s\n", variant.variant_id.c_str(),
                error.c_str());
    return 1;
  }
  const bool same = again.lo == variant.words.lo && again.hi == variant.words.hi;
  if (!same || verbose) {
    std::printf("%s %-32s expect lo=0x%08x hi=0x%08x got lo=0x%08x hi=0x%08x\n",
                same ? "ok  " : "DIFF", variant.variant_id.c_str(),
                variant.words.lo, variant.words.hi, again.lo, again.hi);
    if (!same) {
      std::printf("      text  %s\n", variant.assembly.c_str());
      std::printf("      read  %s\n", decoded.assembly.c_str());
    }
  }
  return same ? 0 : 1;
}

// The word the wave carrier's load builds, and what this tree reads back out of
// it.  The operand list is the carrier's own (predicate, destination, index,
// descriptor, offset register, immediate, then the modifiers), so a field in the
// wrong place shows here before it shows on a device.
int wave_load() {
  std::vector<Operand> operands = {
      lgpu::isa::op_reg(lgpu::isa::predicate(0)),
      lgpu::isa::op_reg(lgpu::isa::vgpr(10)),
      lgpu::isa::op_reg(lgpu::isa::vgpr(28)),
      lgpu::isa::op_reg(lgpu::isa::sgpr(4, 4)),
      lgpu::isa::op_reg(lgpu::isa::zero_reg()),
      lgpu::isa::op_imm(0x20u),
      lgpu::isa::op_modifier("offen", 1),
      lgpu::isa::op_modifier("idxen", 1)};
  EncodedInst word;
  std::string error;
  if (!lgpu::isa::encode_instruction("load.v.buff.b32", operands, word, error)) {
    std::printf("ENCODE FAIL %s\n", error.c_str());
    return 1;
  }
  auto field = [&](unsigned lo_bit, unsigned width) {
    return (word.lo >> lo_bit) & ((1u << width) - 1u);
  };
  std::printf("wave load word lo=0x%08x hi=0x%08x\n", word.lo, word.hi);
  std::printf("  RK8=%u RJ8x4=%u VQ8=%u VD8=%u UO12=0x%x offen=%u idxen=%u\n",
              field(0, 8), field(8, 8), field(16, 8), field(24, 8),
              word.hi & 0xfffu, (word.hi >> 12) & 1u, (word.hi >> 13) & 1u);
  DecodedInst decoded;
  if (lgpu::isa::decode_instruction(word.lo, word.hi, decoded, error))
    std::printf("  reads back as: %s\n", decoded.assembly.c_str());
  else
    std::printf("  decode failed: %s\n", error.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const auto variants = lgpu::isa::codec_variants();
  if (argc >= 3 && std::strcmp(argv[1], "--operands") == 0) {
    for (const auto& variant : variants) {
      if (variant.variant_id != argv[2]) continue;
      DecodedInst decoded;
      std::string error;
      if (!lgpu::isa::decode_instruction(variant.words.lo, variant.words.hi,
                                         decoded, error)) {
        std::printf("DECODE FAIL %s\n", error.c_str());
        return 1;
      }
      std::printf("%s -> %s\n  %zu operands\n", variant.assembly.c_str(),
                  decoded.assembly.c_str(), decoded.operands.size());
      for (const auto& operand : decoded.operands)
        std::printf("  kind=%d cls=%d index=%u width=%u value=0x%x field=%s\n",
                    static_cast<int>(operand.kind),
                    static_cast<int>(operand.reg.cls), operand.reg.index,
                    operand.reg.width, operand.value, operand.field.c_str());
      return 0;
    }
    std::fprintf(stderr, "no such variant: %s\n", argv[2]);
    return 2;
  }
  if (argc >= 3 && std::strcmp(argv[1], "--id") == 0) {
    for (const auto& variant : variants)
      if (variant.variant_id == argv[2]) return check(variant, true);
    std::fprintf(stderr, "no such variant: %s\n", argv[2]);
    return 2;
  }
  // One raw word in, its operands out: how the carrier's emission reads back,
  // field by field, without a device.  --words <lo> <hi> [mnemonic].
  if (argc >= 4 && std::strcmp(argv[1], "--words") == 0) {
    const std::uint32_t lo = static_cast<std::uint32_t>(
        std::strtoul(argv[2], nullptr, 0));
    const std::uint32_t hi = static_cast<std::uint32_t>(
        std::strtoul(argv[3], nullptr, 0));
    DecodedInst decoded;
    std::string error;
    if (!lgpu::isa::decode_instruction(lo, hi, decoded, error)) {
      std::printf("DECODE FAIL %s\n", error.c_str());
      return 1;
    }
    std::printf("%s -> %s\n  %zu operands\n",
                (argc >= 5 ? argv[4] : "word"), decoded.assembly.c_str(),
                decoded.operands.size());
    for (const auto& operand : decoded.operands)
      std::printf("  kind=%d cls=%d index=%u width=%u value=0x%x field=%s\n",
                  static_cast<int>(operand.kind),
                  static_cast<int>(operand.reg.cls), operand.reg.index,
                  operand.reg.width, operand.value, operand.field.c_str());
    return 0;
  }
  if (argc >= 2 && std::strcmp(argv[1], "--wave") == 0) return wave_load();
  if (argc < 2 || std::strcmp(argv[1], "--all") != 0) {
    std::fprintf(stderr, "usage: codec_rt --all | --id <variant>\n");
    return 2;
  }
  // A baseline, not a tolerance: the count may only go down.  The eleven
  // mismatches recorded when this gate was written are real codec defects (the
  // buffer atomics decode an operand list the encoder rejects, and two
  // immediates decode wider than their field), and this is what keeps a new one
  // from arriving unnoticed among them.
  int max_bad = 0;
  if (argc >= 4 && std::strcmp(argv[2], "--max") == 0) max_bad = std::atoi(argv[3]);
  int bad = 0;
  for (const auto& variant : variants) bad += check(variant, false);
  std::printf("%zu variants, %d do not survive decode->encode (baseline %d)\n",
              variants.size(), bad, max_bad);
  return bad <= max_bad ? 0 : 1;
}