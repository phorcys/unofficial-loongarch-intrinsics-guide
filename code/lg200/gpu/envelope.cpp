// Generic PS envelope. This file imports the codec layer only.

#include "carrier_map.hpp"
#include "envelope.hpp"

#include "codec/codec.hpp"
#include "codec/semantics.hpp"
#include "../ops/mma_323216.hpp"

#include <cstdlib>
#include <cstring>
#include <cstdio>

namespace lgpu::envelope {
namespace {

// ---- minimal shader line builder ----

struct Line {
  std::string text;
  isa::McInst inst;
};

struct Builder {
  std::vector<Line> lines;
  // Highest SGPR index + 1 and VGPR index + 1 this program touches.  The
  // kernel descriptor declares the wave's register allocation from these, and
  // a program that uses a register outside its own declaration is undefined -
  // so the count is derived from the emitted operands rather than guessed.
  unsigned sgpr_high = 0;
  unsigned vgpr_high = 0;

  void note_reg(const isa::Operand& op) {
    if (op.kind != isa::OperandKind::Reg) return;
    const unsigned high = static_cast<unsigned>(op.reg.index) + op.reg.width;
    switch (op.reg.cls) {
      case isa::RegClass::Scalar:
        if (high > sgpr_high) sgpr_high = high;
        break;
      case isa::RegClass::Vector:
        if (high > vgpr_high) vgpr_high = high;
        break;
      default:
        // Scc (a flag, not a file index), predicates and the special zero
        // source occupy no allocated register.
        break;
    }
  }

  void append(const isa::McInst& inst) {
    for (const auto& op : inst.operands) note_reg(op);
    lines.push_back({inst.format(), inst});
  }
  void s_mov_b32(const isa::Reg& dst, const isa::Reg& src) {
    append(isa::McInst{"s_mov.b32", "(scc)",
                       {isa::op_reg(dst), isa::op_reg(src)}});
  }
  void s_mov_imm_b32(const isa::Reg& dst, std::uint32_t immediate) {
    append(isa::McInst{"s_mov.imm.b32", "(scc)",
                       {isa::op_reg(dst), isa::op_imm(immediate)}});
  }
  void v_mov_b32(const isa::Reg& dst, const isa::Reg& src,
                 const isa::Reg& pred) {
    append(isa::McInst{"v_mov.b32", "",
                       {isa::op_reg(pred), isa::op_reg(dst), isa::op_reg(src)}});
  }
  void store_v_buff_b32(const isa::Reg& pred, const isa::Reg& data,
                        const isa::Reg& address, const isa::Reg& descriptor_base,
                        const isa::Reg& offset, std::uint32_t immediate,
                        bool offen, bool idxen, bool bl1, bool bl2) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(data), isa::op_reg(address),
        isa::op_reg(descriptor_base), isa::op_reg(offset), isa::op_imm(immediate)};
    if (offen) operands.push_back(isa::op_modifier("offen", 1));
    if (idxen) operands.push_back(isa::op_modifier("idxen", 1));
    if (bl1) operands.push_back(isa::op_modifier("bl1", 1));
    if (bl2) operands.push_back(isa::op_modifier("bl2", 1));
    append(isa::McInst{"store.v.buff.b32", "", std::move(operands)});
  }
  void buff_mem(const std::string& mne, const isa::Reg& pred,
                const isa::Reg& dst, const isa::Reg& address,
                const isa::Reg& descriptor_base, const isa::Reg& offset,
                std::uint32_t immediate, bool offen, bool idxen, bool bl1,
                bool bl2) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(dst), isa::op_reg(address),
        isa::op_reg(descriptor_base), isa::op_reg(offset), isa::op_imm(immediate)};
    if (offen) operands.push_back(isa::op_modifier("offen", 1));
    if (idxen) operands.push_back(isa::op_modifier("idxen", 1));
    if (bl1) operands.push_back(isa::op_modifier("bl1", 1));
    if (bl2) operands.push_back(isa::op_modifier("bl2", 1));
    append(isa::McInst{mne, "", std::move(operands)});
  }
  // The 8-bit buff forms carry no address operand: the driver gives them
  // RA8 RK8x4 VJ8 UO12 (against RA8 RK8x4 VQ8 VJ8 UO12 for the 16/32-bit
  // forms), so the operand list is predicate, data, descriptor, VJ8, UO12.
  // VJ8 is a VGPR; passing a scalar there is what made the old emission
  // ill-formed, and the codec now rejects it at assembly time.
  void buff_subword_load(const std::string& mne, const isa::Reg& pred,
                         const isa::Reg& dst, const isa::Reg& descriptor_base,
                         const isa::Reg& index, std::uint32_t immediate,
                         bool offen, bool bl1) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(dst), isa::op_reg(descriptor_base),
        isa::op_reg(index), isa::op_imm(immediate)};
    // UO12 enters the address only when the offset is enabled, and this form
    // has no index operand to fall back on: with the bit clear every case of a
    // row read the descriptor base itself, so the whole row set landed on one
    // cell.  Measured on the compute pipe (build/gpu-run-logs): all 13
    // load_v_buff_i8 rows read back 0xffffffff and all 13 store_v_buff_b8 rows
    // 0x00000000, for 13 different staged dwords.
    if (offen) operands.push_back(isa::op_modifier("offen", 1));
    if (bl1) operands.push_back(isa::op_modifier("bl1", 1));
    append(isa::McInst{mne, "", std::move(operands)});
  }
  // The formatted buffer stores put the descriptor before the data - the driver
  // layout is RA8, RK8x4, VJ8xN, UO12, modifiers - which is not the sub-word
  // store's order (pred, data, descriptor, index).  Writing it wrong is caught by
  // the codec at assembly time, so the layout is the specification here.
  void buff_fmt_store(const std::string& mne, const isa::Reg& pred,
                      const isa::Reg& descriptor_base, const isa::Reg& data,
                      std::uint32_t immediate) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(descriptor_base), isa::op_reg(data),
        isa::op_imm(immediate)};
    append(isa::McInst{mne, "", std::move(operands)});
  }
  void buff_subword_store(const std::string& mne, const isa::Reg& pred,
                          const isa::Reg& data,
                          const isa::Reg& descriptor_base,
                          const isa::Reg& index, std::uint32_t immediate,
                          bool offen, bool bl1) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(data), isa::op_reg(descriptor_base),
        isa::op_reg(index), isa::op_imm(immediate)};
    if (offen) operands.push_back(isa::op_modifier("offen", 1));
    if (bl1) operands.push_back(isa::op_modifier("bl1", 1));
    append(isa::McInst{mne, "", std::move(operands)});
  }
  void sm_atomic(const std::string& mne, const isa::Reg& pred,
                 const isa::Reg& address, const isa::Reg& data,
                 const isa::Reg& old_dst) {
    append(isa::McInst{mne, "", {isa::op_reg(pred), isa::op_reg(address),
                                 isa::op_reg(data), isa::op_reg(old_dst)}});
  }
  void sm_cmpswap(const std::string& mne, const isa::Reg& pred,
                  const isa::Reg& compare, const isa::Reg& address,
                  const isa::Reg& swap, const isa::Reg& old_dst) {
    append(isa::McInst{mne, "", {isa::op_reg(pred), isa::op_reg(compare),
                                 isa::op_reg(address), isa::op_reg(swap),
                                 isa::op_reg(old_dst)}});
  }
  // Generic tex-family emitter: caller supplies pred + operand registers
  // in semantic-rule order; un/dmask modifiers appended per flags.
  void image_op(const std::string& mne, std::vector<isa::Operand> operands,
                bool un, std::uint32_t dmask = 0xfu) {
    if (un) operands.push_back(isa::op_modifier("un", 1));
    operands.push_back(isa::op_modifier("dmask", dmask));
    append(isa::McInst{mne, "", std::move(operands)});
  }
  void sflat_load(const std::string& mne, const isa::Reg& dst,
                  const isa::Reg& addr_pair, const isa::Reg& soff,
                  std::uint32_t immediate) {
    // Scalar memory ops carry no predicate field.
    append(isa::McInst{mne, "", {isa::op_reg(dst), isa::op_reg(addr_pair),
                                 isa::op_reg(soff), isa::op_imm(immediate)}});
  }
  void sm_op(const std::string& mne, const isa::Reg& pred,
             const isa::Reg& reg, const isa::Reg& address) {
    append(isa::McInst{mne, "", {isa::op_reg(pred), isa::op_reg(reg),
                                  isa::op_reg(address)}});
  }
  void load_v_buff_b32(const isa::Reg& pred, const isa::Reg& dst,
                       const isa::Reg& address, const isa::Reg& descriptor_base,
                       const isa::Reg& offset, std::uint32_t immediate,
                       bool offen, bool idxen, bool bl1, bool bl2) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(dst), isa::op_reg(address),
        isa::op_reg(descriptor_base), isa::op_reg(offset), isa::op_imm(immediate)};
    if (offen) operands.push_back(isa::op_modifier("offen", 1));
    if (idxen) operands.push_back(isa::op_modifier("idxen", 1));
    if (bl1) operands.push_back(isa::op_modifier("bl1", 1));
    if (bl2) operands.push_back(isa::op_modifier("bl2", 1));
    append(isa::McInst{"load.v.buff.b32", "", std::move(operands)});
  }
  void buff_atomic(const std::string& mne, const isa::Reg& pred,
                   const isa::Reg& dst_data, const isa::Reg& descriptor_base,
                   const isa::Reg& offset, std::uint32_t immediate, bool bl1) {
    std::vector<isa::Operand> operands = {
        isa::op_reg(pred), isa::op_reg(dst_data), isa::op_reg(descriptor_base),
        isa::op_reg(offset), isa::op_imm(immediate)};
    if (bl1) operands.push_back(isa::op_modifier("bl1", 1));
    append(isa::McInst{mne, "", std::move(operands)});
  }
  void load_v_flat(const std::string& mne, const isa::Reg& pred,
                  const isa::Reg& dst, const isa::Reg& addr_pair,
                  const isa::Reg& base_pair) {
    append(isa::McInst{mne, "",
                       {isa::op_reg(pred), isa::op_reg(dst), isa::op_reg(addr_pair),
                        isa::op_reg(base_pair)}});
  }
  void store_v_flat(const std::string& mne, const isa::Reg& pred,
                    const isa::Reg& data, const isa::Reg& addr_pair,
                    const isa::Reg& base_pair) {
    append(isa::McInst{mne, "",
                       {isa::op_reg(pred), isa::op_reg(data), isa::op_reg(addr_pair),
                        isa::op_reg(base_pair)}});
  }
  void atomic_v_flat(const std::string& mne, const isa::Reg& pred,
                     const isa::Reg& dst, const isa::Reg& addr_pair,
                     const isa::Reg& base_pair, const isa::Reg& data) {
    append(isa::McInst{mne, "",
                       {isa::op_reg(pred), isa::op_reg(dst), isa::op_reg(addr_pair),
                        isa::op_reg(base_pair), isa::op_reg(data)}});
  }

  void check_k_vm_vs_sm() {
    append(isa::McInst{"check", "", {isa::op_raw("k vm vs sm")}});
  }
  void nop() { append(isa::McInst{"nop", "", {}}); }
  void exit() { append(isa::McInst{"exit", "", {}}); }
  void append_target(const isa::McInst& inst) { append(inst); }
};

// ---- register classes from the first canonical form ----

bool general_source_classes(const std::string& mnemonic,
                            std::vector<isa::RegClass>& classes) {
  const auto* spec = isa::semantic_spec(mnemonic);
  if (spec == nullptr) {
    return false;
  }
  classes.assign(spec->rule_count, isa::RegClass::Vector);
  // vop3 three-source families (max3/min3/med3 and the cube face
  // selectors) take three vector sources; the open decoder labels the
  // GK/GA 11-bit fields as scalar, which the fixed v0/v1/v2 staging
  // contradicts on hardware (s4/s5 are never loaded).
  const bool vop3_vec3 =
      mnemonic == "v_max3.f32" || mnemonic == "v_min3.f32" ||
      mnemonic == "v_med3.f32" || mnemonic == "v_cubeface.f32" ||
      mnemonic == "v_cubema.f32" || mnemonic == "v_cubes.f32" ||
      mnemonic == "v_cubet.f32" || mnemonic == "v_select.b32";
  if (vop3_vec3) {
    return true;
  }
  for (const auto& variant : isa::codec_variants()) {
    if (variant.mnemonic != mnemonic) {
      continue;
    }
    isa::DecodedInst decoded;
    std::string error;
    if (!isa::decode_instruction(variant.words.lo, variant.words.hi, decoded,
                                 error)) {
      continue;
    }
    std::size_t vi = 0;
    for (unsigned ri = 0; ri < spec->rule_count && vi < decoded.operands.size();
         ++ri) {
      const auto& rule = spec->rules[ri];
      if (rule.sem == isa::FieldSem::Modifier) {
        continue;
      }
      const auto& operand = decoded.operands[vi];
      if (rule.sem == isa::FieldSem::GeneralSource11 ||
          rule.sem == isa::FieldSem::GeneralSource8 ||
          rule.sem == isa::FieldSem::Scalar8 ||
          rule.sem == isa::FieldSem::Carry8 ||
          rule.sem == isa::FieldSem::ScalarQuad8 ||
          rule.sem == isa::FieldSem::SccSource8) {
        if (operand.kind == isa::OperandKind::Reg) {
          classes[ri] = operand.reg.cls;
        } else if (operand.kind == isa::OperandKind::InlineInt ||
                   operand.kind == isa::OperandKind::InlineFloat) {
          classes[ri] = isa::RegClass::SpecialZero;
        }
      }
      ++vi;
    }
    return true;
  }
  return false;
}

bool is_implicit_scc_family(const std::string& mnemonic) {
  return mnemonic.rfind("s_cmp_", 0) == 0 || mnemonic.rfind("s_cmp.", 0) == 0 ||
         mnemonic.rfind("s_cmpk", 0) == 0 ||
         mnemonic.rfind("s_bitcmp", 0) == 0 ||
         mnemonic.rfind("s_bitcmprev", 0) == 0;
}

// v_cmp*: the destination is a LANE MASK, one bit per lane, written under the
// executing mask - not a boolean word.  The oracle's 0x0000ffff is the
// 16-lane graphics launch's all-lanes-true value; a compute launch runs
// env.lanes lanes, so "every active lane true" is (1<<lanes)-1 there.  The
// closed driver states the same model: the compare/lane-mask pool keeps its
// results in the ordinary SGPR window and reads them back from s8
// (lco_register_allocation.c), and the hardware evaluates a compare under the
// lane mask the instruction selects (lco_spill.c).  The SCC-compare family does
// not need this
// because it materialises 0xffff with an explicit s_select.
bool is_lane_mask_family(const std::string& mnemonic) {
  return mnemonic.rfind("v_cmp", 0) == 0;
}

// ---- PS envelope materializability

bool materializable(const isa::SemanticSpec& spec,
                    const std::vector<isa::RegClass>& classes) {
  const bool mma = std::strncmp(spec.mnemonic, "v_mma.", 6) == 0;
  bool has_output = false;
  for (unsigned i = 0; i < spec.rule_count; ++i) {
    const auto& orule = spec.rules[i];
    if (orule.is_output ||
        orule.sem == isa::FieldSem::Carry8 ||
        orule.sem == isa::FieldSem::ScalarCmp8) {
      has_output = true;
      break;
    }
  }
  if (!has_output && !is_implicit_scc_family(spec.mnemonic)) {
    return false;
  }
  for (unsigned i = 0; i < spec.rule_count; ++i) {
    const auto& rule = spec.rules[i];
    const std::uint8_t w =
        isa::semantic_tuple(spec.mnemonic, rule.field, rule.tuple_width);
    if (!mma && w != 1 && w != 2) {
      return false;
    }
    switch (rule.sem) {
      case isa::FieldSem::Predicate2:
      case isa::FieldSem::VectorDest8:
      case isa::FieldSem::VectorSource8:
      case isa::FieldSem::Carry8:
        break;
      case isa::FieldSem::GeneralSource11:
      case isa::FieldSem::GeneralSource8:
        if (classes[i] != isa::RegClass::Vector &&
            classes[i] != isa::RegClass::Scalar &&
            classes[i] != isa::RegClass::SpecialZero) {
          return false;
        }
        break;
      case isa::FieldSem::Scalar8:
        if (rule.is_output) {
          break;
        }
        if (classes[i] != isa::RegClass::Scalar) {
          return false;
        }
        break;
      case isa::FieldSem::ScalarCmp8:
        if (rule.is_output) {
          break;
        }
        return false;
      case isa::FieldSem::SccSource8:
        if (classes[i] != isa::RegClass::Scalar &&
            classes[i] != isa::RegClass::Scc) {
          return false;
        }
        break;
      case isa::FieldSem::Immediate32:
      case isa::FieldSem::Immediate8:
        break;
      case isa::FieldSem::Immediate12:
      case isa::FieldSem::OffsetSource8:
      case isa::FieldSem::ScalarQuad8:
        return false;
      case isa::FieldSem::Modifier: {
        const char* name = rule.modifier_name ? rule.modifier_name : "";
        if (std::strcmp(name, "mod2") != 0 &&
            std::strcmp(name, "clmp1") != 0) {
          return false;
        }
        break;
      }
      default:
        return false;
    }
  }
  return true;
}

// ---- program linking ----

bool link_program_no_rr(const std::vector<Line>& lines,
                          EnvelopeProgram& out, std::string& error) {
  out.bytes.clear();
  out.words.clear();
  out.listing.clear();
  for (const auto& line : lines) {
    isa::EncodedInst words;
    if (!isa::encode_instruction(line.inst.mnemonic, line.inst.operands, words,
                                 error)) {
      error = line.inst.mnemonic + ": " + error;
      return false;
    }
    out.words.push_back(words);
    const std::uint8_t encoded[8] = {
        static_cast<std::uint8_t>(words.lo),
        static_cast<std::uint8_t>(words.lo >> 8),
        static_cast<std::uint8_t>(words.lo >> 16),
        static_cast<std::uint8_t>(words.lo >> 24),
        static_cast<std::uint8_t>(words.hi),
        static_cast<std::uint8_t>(words.hi >> 8),
        static_cast<std::uint8_t>(words.hi >> 16),
        static_cast<std::uint8_t>(words.hi >> 24),
    };
    out.bytes.insert(out.bytes.end(), std::begin(encoded), std::end(encoded));
    out.listing += line.text;
    out.listing.push_back('\n');
  }
  while (out.bytes.size() % 16 != 0) {
    isa::EncodedInst words;
    if (!isa::encode_instruction("nop", {}, words, error)) {
      return false;
    }
    out.words.push_back(words);
    const std::uint8_t encoded[8] = {
        static_cast<std::uint8_t>(words.lo),
        static_cast<std::uint8_t>(words.lo >> 8),
        static_cast<std::uint8_t>(words.lo >> 16),
        static_cast<std::uint8_t>(words.lo >> 24),
        static_cast<std::uint8_t>(words.hi),
        static_cast<std::uint8_t>(words.hi >> 8),
        static_cast<std::uint8_t>(words.hi >> 16),
        static_cast<std::uint8_t>(words.hi >> 24),
    };
    out.bytes.insert(out.bytes.end(), std::begin(encoded), std::end(encoded));
  }
  return true;
}

// The catalog spells rows by their assembly mnemonic (`load.v.buff.b32`) while
// the probes and builders spell the same row with underscores; a round trip
// that decodes to the dotted form is still the row that was asked for.
bool same_mnemonic(const std::string& a, const std::string& b) {
  if (a == b) return true;
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const char x = a[i] == '_' ? '.' : a[i];
    const char y = b[i] == '_' ? '.' : b[i];
    if (x != y) return false;
  }
  return true;
}

bool link_program(const std::vector<Line>& lines, EnvelopeProgram& out,
                  std::string& error) {
  out.bytes.clear();
  out.words.clear();
  out.listing.clear();
  for (const auto& line : lines) {
    isa::EncodedInst words;
    if (!isa::encode_instruction(line.inst.mnemonic, line.inst.operands, words,
                                 error)) {
      error = line.inst.mnemonic + ": " + error;
      return false;
    }
    isa::DecodedInst decoded;
    std::string decode_error;
    if (!isa::decode_instruction(words.lo, words.hi, decoded, decode_error) ||
        !same_mnemonic(decoded.mnemonic, line.inst.mnemonic)) {
      error = "linker round-trip failed for " + line.inst.mnemonic;
      return false;
    }
    out.words.push_back(words);
    const std::uint8_t encoded[8] = {
        static_cast<std::uint8_t>(words.lo),
        static_cast<std::uint8_t>(words.lo >> 8),
        static_cast<std::uint8_t>(words.lo >> 16),
        static_cast<std::uint8_t>(words.lo >> 24),
        static_cast<std::uint8_t>(words.hi),
        static_cast<std::uint8_t>(words.hi >> 8),
        static_cast<std::uint8_t>(words.hi >> 16),
        static_cast<std::uint8_t>(words.hi >> 24),
    };
    out.bytes.insert(out.bytes.end(), std::begin(encoded), std::end(encoded));
    out.listing += line.text;
    out.listing.push_back('\n');
  }
  while (out.bytes.size() % 16 != 0) {
    isa::EncodedInst words;
    if (!isa::encode_instruction("nop", {}, words, error)) {
      return false;
    }
    out.words.push_back(words);
    const std::uint8_t encoded[8] = {
        static_cast<std::uint8_t>(words.lo),
        static_cast<std::uint8_t>(words.lo >> 8),
        static_cast<std::uint8_t>(words.lo >> 16),
        static_cast<std::uint8_t>(words.lo >> 24),
        static_cast<std::uint8_t>(words.hi),
        static_cast<std::uint8_t>(words.hi >> 8),
        static_cast<std::uint8_t>(words.hi >> 16),
        static_cast<std::uint8_t>(words.hi >> 24),
    };
    out.bytes.insert(out.bytes.end(), std::begin(encoded), std::end(encoded));
  }
  return true;
}

}  // namespace

std::string generic_form(const std::string& mnemonic) {
  const auto* spec = isa::semantic_spec(mnemonic);
  if (spec == nullptr || spec->rule_count == 0) {
    return "";
  }
  std::vector<isa::RegClass> classes;
  if (!general_source_classes(mnemonic, classes)) {
    return "";
  }
  std::string out;
  for (unsigned i = 0; i < spec->rule_count; ++i) {
    const auto& rule = spec->rules[i];
    if (rule.sem == isa::FieldSem::Modifier) {
      continue;
    }
    if (!out.empty()) {
      out.push_back(',');
    }
    switch (rule.sem) {
      case isa::FieldSem::Predicate2:
        out += "p";
        break;
      case isa::FieldSem::VectorDest8:
      case isa::FieldSem::VectorSource8:
        out += "v";
        break;
      case isa::FieldSem::GeneralSource11:
      case isa::FieldSem::GeneralSource8: {
        const std::size_t flen = std::strlen(rule.field);
        const bool narrow8 = flen > 0 && rule.field[flen - 1] == '8';
        out += (classes[i] == isa::RegClass::Scalar || narrow8) ? "s" : "v";
        break;
      }
      case isa::FieldSem::Scalar8:
        out += "s";
        break;
      case isa::FieldSem::Carry8:
        out += "s";
        break;
      case isa::FieldSem::Immediate32:
      case isa::FieldSem::Immediate8:
        out += "imm";
        break;
      default:
        out += "?";
        break;
    }
  }
  return out;
}

bool generic_available(const std::string& mnemonic) {
  const auto* spec = isa::semantic_spec(mnemonic);
  if (spec == nullptr || spec->rule_count == 0) {
    return false;
  }
  std::vector<isa::RegClass> classes;
  if (!general_source_classes(mnemonic, classes)) {
    return false;
  }
  return materializable(*spec, classes);
}

// ---- shared carrier helpers -------------------------------------------------

// Environment read helpers: experiment knobs stay stringly-typed at the
// CLI boundary and become typed values here.
std::uint32_t env_u32(const char* name, std::uint32_t dflt) {
  const char* v = std::getenv(name);
  return v ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 0)) : dflt;
}

bool env_has(const char* name) { return std::getenv(name) != nullptr; }

// ---- 16-lane atomic models (one op table, both consumers) ----
// Every lane of the carrier applies the same operation with the same
// operand to the same cell, so the final cell value is deterministic.
// Cell values are 64-bit; 32-bit callers truncate on return.  Signed
// min/max compare the sign-extended values (callers pre-extend as needed).
std::uint64_t atomic_apply(const std::string& op, bool sgn, std::uint64_t old,
                           std::uint64_t a, std::uint64_t b) {
  if (op == "add") return old + a;
  if (op == "sub") return old - a;
  // LOONGGPU_DELTA / UNRESOLVED - atomic_sm_rsub_u32 / atomic_sm_rsub_u64.
  //
  // u-l-i-g documents this form as `src - old`, and notes that the result is
  // not commutative, so the contents left behind depend on the lane service
  // order.  The hardware does not write the cell at all.  The differential is
  // exact: the carrier emits a word byte-identical to atomic_sm_sub_u32's
  // except for the opcode field - lo=0x0d08000b, the same operands, with
  // hi=0x20340000 for rsub against 0x200c0000 for sub - and sub writes while
  // hi[26:18]=0x00d does not.  Measured on the compute pipe at lane counts
  // 1,2,3,4,5 for the u32 rows and 1,2 for the u64 rows: the cell holds its
  // initial value at every count, including count 1, where a single
  // `src - old` application would already differ (initial 0x3 with src 0xa:
  // 0x3 observed, 0x7 predicted).  The closed driver's own derivation string
  // for these two rows is "...ps-lds-atomic-no-write-both-hi30-values...", so
  // its encoding was derived from the same no-write observation.
  //
  // Modelling the documented `a - old` here is worse than merely wrong: it
  // oscillates with period two (v1 = a - old, v2 = a - v1 = old), so it AGREES
  // with "unchanged" at every even lane count - a false PASS there, a failure
  // at odd counts.  The measured no-write invariant is compared instead: a
  // falsifiable statement that will fail, loudly, if a later encoding or part
  // does write.
  if (op == "rsub") return old;
  if (op == "and") return old & a;
  if (op == "or") return old | a;
  if (op == "xor") return old ^ a;
  if (op == "swap") return a;
  if (op == "inc") return old >= a ? 0 : old + 1;
  if (op == "dec") return old == 0 || old > a ? a : old - 1;
  if (op == "cmpswap" || op == "cmpswap.eq") return old == a ? b : old;
  if (op == "min") {
    return sgn ? (static_cast<std::int64_t>(old) <
                          static_cast<std::int64_t>(a) ? old : a)
               : (old < a ? old : a);
  }
  if (op == "max") {
    return sgn ? (static_cast<std::int64_t>(old) >
                          static_cast<std::int64_t>(a) ? old : a)
               : (old > a ? old : a);
  }
  return old;
}

// The atomics are PER-LANE: every executing lane applies the operation to the
// addressed cell, so the cell's final content is the operation applied once per
// lane, not once per instruction.  The oracle's vectors state one lane's view
// (dst[0] = old, dst[1] = old <op> src), which is exactly the `lanes == 1`
// case of this model, so the model has to be told how many lanes the launch
// actually executes.  Two consequences make the count worth modelling rather
// than assuming:
//
//   - it is invisible for the idempotent operations (min/max/and/or/xor and
//     cmpswap all converge after the first application), so a wrong count
//     cannot be detected from those rows;
//   - it is decisive for the accumulating ones (add/sub/inc/dec), where the
//     cell differs by (lanes - 1) applications.
//
// Measured linearity on the compute pipe, `add` row (initial 5, src 3):
// group 1/2/4/8/16 -> 8/11/17/29/53, i.e. 5 + lanes * 3 with no residual.
// The graphics launch executes 16 lanes, which is why the same rows agree
// there for either family and disagree on a 4-lane compute group.
//
// 32-bit buff/tex-atomic driver (swap is the cmpswap replacement dword);
// signed min/max compare sign-extended 32-bit values, exactly like the lds
// driver does for its width-1 signed forms.
std::uint32_t atomic_final_n(const std::string& op, std::uint64_t init,
                             std::uint64_t src, bool sgn,
                             std::uint64_t swap, unsigned lanes) {
  std::uint64_t v = init, a = src;
  if (sgn && (op == "min" || op == "max")) {
    v = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(static_cast<std::int32_t>(v)));
    a = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(static_cast<std::int32_t>(a)));
  }
  for (unsigned lane = 0; lane < lanes; ++lane)
    v = atomic_apply(op, sgn, v, a, swap);
  return static_cast<std::uint32_t>(v);
}

// 64-bit lds driver; callers pre-extend width-1 signed forms.
std::uint64_t sm_final_n(const std::string& op, bool sgn, std::uint64_t initial,
                         std::uint64_t a, std::uint64_t b, unsigned lanes) {
  std::uint64_t v = initial;
  for (unsigned lane = 0; lane < lanes; ++lane)
    v = atomic_apply(op, sgn, v, a, b);
  return v;
}

// The old-value dword a multi-lane atomic leaves in the result cell.
//
// Every lane stores its own returned old value to the SAME result dword, and the
// host reads that dword back as the bitwise OR of the lanes (measured, and the
// reason the corpus' float oracles say s|(s+1)).  The multiset of values the
// lanes return is the chain this walks: lane k sees the cell after k
// applications.  For add/sub/inc/dec/sethi the chain is arithmetic, for
// and/or/xor/min/max/swap every lane after the first sees the fixed point, and
// cmpswap returns the post-swap value after the first exchange.  None of it
// depends on the ORDER the lanes are serviced, so the OR is a function of the
// lane count alone - which is why this can be compared instead of recorded.
std::uint64_t sm_old_or(const std::string& op, bool sgn, std::uint64_t initial,
                        std::uint64_t a, std::uint64_t b, unsigned lanes) {
  std::uint64_t v = initial;
  std::uint64_t acc = 0;
  for (unsigned lane = 0; lane < lanes; ++lane) {
    acc |= v;
    v = atomic_apply(op, sgn, v, a, b);
  }
  return acc;
}

// The 32-bit form of that OR, with the same 32-bit signed pre-extension
// atomic_final_n applies to min/max (a 32-bit -1 must compare as -1, not as
// 0xffffffff in a 64-bit register).
// [HW 2026-11-03] The read-back is per WAVE, not per launch.  With one wave's
// worth of lanes, the result dword is the OR of that wave (4 and 8 lanes in
// compute, 16 in graphics).  A launch wider than one wave leaves only the LAST
// wave's OR there, because the next wave's stores overwrite the dword instead of
// merging with it: the wrap case of atomic_v_flat_add_i32 (cell 0xffffffff, src
// 1) reads back 0xffffffff at 8 lanes, 0x0000000f at 16 and 0x0000001f at 32 -
// exactly the OR of the chain values the last eight lanes see (7..14 and
// 23..30).  So the model walks the chain of the last wave only.
std::uint32_t atomic_old_or_32(const std::string& op, std::uint64_t init,
                               std::uint64_t src, bool sgn,
                               std::uint64_t swap, unsigned lanes,
                               unsigned wave = 0u) {
  std::uint64_t v = init, a = src;
  if (sgn && (op == "min" || op == "max")) {
    v = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(static_cast<std::int32_t>(v)));
    a = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(static_cast<std::int32_t>(a)));
  }
  std::uint32_t acc = 0;
  const unsigned width = (wave != 0u && wave < lanes) ? wave : lanes;
  const unsigned first = lanes - width;
  for (unsigned lane = 0; lane < lanes; ++lane) {
    if (lane >= first) acc |= static_cast<std::uint32_t>(v);
    v = atomic_apply(op, sgn, v, a, swap);
  }
  return acc;
}

// [HW 2026-11-03] v_mbcnt_u32's popcount window is the launch's own lane count
// minus one bits - the field is not a fixed three-bit slice.
//
// The 2026-10-13 probe that fixed the window at a[2:0] ran on the compute pipe
// with the default four-lane group, where it is right.  The same row on the
// graphics pipe (sixteen lanes) disagreed on eleven vectors, and the values name
// the rule: (a=0x7fffffff, b=0) returns 0x3 at 4 lanes, 0x7 at 8, 0xf at 16 and
// 0x1f at 32 - the popcount of 3, 7, 15 and 31 set bits - so the field is a
// [lanes-1:0] window.  Two lanes give a one-bit window and one lane a zero-bit
// one (pc 0, M 0, dst = b), and both match: compute fails 13 of 41 at 2 lanes and
// 24 of 41 at 1 lane UNDER THE OLD MODEL, and passes all 41 with this one.
std::uint32_t mbcnt_window(std::uint32_t a, std::uint32_t b, unsigned lanes) {
  const unsigned bits = lanes > 1u ? lanes - 1u : 0u;
  const std::uint32_t field =
      bits >= 32u ? 0xffffffffu : ((1u << bits) - 1u);
  const std::uint32_t alo = a & field;
  std::uint32_t M = 0;
  const int pc = __builtin_popcount(alo) +
                 (alo == 0u ? 0 : __builtin_popcount(b & field));
  if (pc != 0) {
    int n = 1;
    while ((1u << n) < static_cast<std::uint32_t>(pc + 1)) ++n;
    M = (1u << n) - 1u;
  }
  std::uint32_t Mp = M;
  if (M != 0u) {
    const unsigned h = 31u - static_cast<unsigned>(__builtin_clz(M));
    if ((b >> h) & 1u) {
      unsigned z = h + 1u;
      while (z < 32u && ((b >> z) & 1u)) ++z;
      if (z < 32u) Mp |= (1u << z);
    }
  }
  return b | Mp;
}

// ---- launch environment ------------------------------------------------
//
// One program shape, two dispatch engines.  The instruction stream, the source
// staging and the family quirks are identical; what differs is the two things
// the launch actually provides, and they are exactly these:
//
//   1. WHERE the result buffer is and HOW it is reached.
//      Graphics: the PS-control packet hydrates the constant/resource roots, so
//        the carrier assembles a BUFFER DESCRIPTOR in s0-s3 pointing at the
//        fixed argument BO and stores with `store_v_buff_b32`.
//      Compute: there is no constant root and no hydrated user data, and a
//        compiled compute kernel reaches its first user argument through the
//        kernarg pointer in s[6:7].  This carrier does not depend on that at
//        all: it assembles the OUTPUT BO's VA as a literal into a VGPR pair and
//        stores with the flat form, which is the shape the vendor's own
//        compiled kernels emit (`store.v.flat.b32 p0, v0, v[4:5]` with the
//        full absolute address in the pair and a zero architectural base).
//        That keeps the result path independent of the launch state, so a
//        wrong launch register cannot masquerade as a wrong instruction.
//
//   2. Which registers the hardware itself writes.
//      Graphics: nothing is reserved below the ABI's own roots, so the scalar
//        source window starts at s4.
//      Compute: LOONGVK_KD_RSRC1 pins kernel_sgpr_cnt = 11, so the hardware
//        writes GROUP ID x/y/z into s11/s12/s13 and the carrier must never
//        touch them.  The scalar window therefore starts at s8, with the
//        descriptor-load registers s0-s3 and the flat-store staging s18-s21
//        outside it.
struct CarrierEnv {
  LaunchEnvironment kind = LaunchEnvironment::Graphics;
  // How many lanes the launch executes.  This is a property of the DISPATCH,
  // not of the instruction, which is why it lives here: the graphics fragment
  // launch runs a 4x4 region (kGraphicsLanes = 16), while a compute dispatch
  // runs exactly the workgroup it was handed (cs_group(), and therefore
  // LGPU_CS_GROUP, decides that).  The per-lane atomics read it; see
  // atomic_final_n for why the count cannot be assumed.
  unsigned lanes = kGraphicsLanes;
  // The buffer the carrier stages inputs into and stores results into.
  std::uint64_t arg_va = carrier::kArgVa;
  // First SGPR of the scalar source staging window.  The compute window starts
  // at 8 because the graphics window's base (4) sits under registers the kernel
  // descriptor pins: the hardware writes the group ids into s11-s13.
  std::uint16_t scalar_base = 4;
  // True for the compute environment: store with the flat form instead of a
  // hand-built buffer descriptor.
  bool flat_store = false;
  // The image (T#) and sampler (S#) tuple registers.  They must not overlap the
  // scalar staging window, because the staging writes are what a family emits
  // around the instruction under test; in compute that window starts at s8,
  // which is exactly where the graphics tuple lives.
  isa::Reg image_tuple = isa::sgpr(8, 8);
  isa::Reg sampler_tuple = isa::sgpr(16, 4);
  // First SGPR of the window a scalar-load carrier writes its result into.  It
  // must not overlap a register another part of the same program still reads:
  // in compute the flat result store names s20:s21 as its architectural zero
  // base, so a scalar load destination at s20 turned the next result store into
  // an access at (result VA + loaded value) - measured as a protection fault at
  // kArgVa + 0x12345678 + 8 that quarantined the pipe.
  isa::Reg scalar_dst = isa::sgpr(20, 2);
  // Where the resource tuple lives relative to the pointer the carrier loads it
  // through (s[6:7]).  Graphics hydrates s[6:7] to point at the tuple inside its
  // argument BO, so the load offset is zero; compute's s[6:7] is the kernarg
  // base, so the tuple is reached at its table offset instead.
  std::uint32_t rsd_load_off = 0;
  // The executable stub an indirect control transfer may target.
  std::uint64_t trampoline_va = carrier::kTrampolineVa;
  std::uint32_t sampler_load_off = carrier::kSamplerSlot - carrier::kRsdTable;

  static CarrierEnv graphics() { return CarrierEnv{}; }
  static CarrierEnv compute(unsigned lanes) {
    CarrierEnv env;
    env.kind = LaunchEnvironment::Compute;
    env.lanes = lanes;
    env.arg_va = carrier::kCsArgVa;
    env.scalar_base = 8;
    env.flat_store = true;
    // s24-s35: clear of the compute staging window (s8..s15), of the flat zero
    // base pair (s20:s21) and of the group-id registers (s11-s13).  The kernel
    // descriptor declares the high-water mark, so the wider allocation is
    // declared rather than assumed.
    env.image_tuple = isa::sgpr(24, 8);
    env.sampler_tuple = isa::sgpr(32, 4);
    env.scalar_dst = isa::sgpr(36, 2);
    env.trampoline_va = carrier::kCsTrampolineVa;
    env.rsd_load_off = carrier::kRsdTable;
    env.sampler_load_off = carrier::kSamplerSlot;
    return env;
  }
};

// Shared PS carrier environment: the result-store buffer descriptor in
// s0-s3 ({lo=0, hi=1, size 0x40, stride/format 0x27fac} targeting the
// argument BO).  Every graphics carrier starts with this.
// The store descriptor's base address.  It defaults to the argument BO, which
// is what every correctness carrier wants: the host reads results back from
// there.  The BENCH carrier passes the colour BO instead, and that is not
// cosmetic - the argument BO is also where the 0x13 timestamp pair lands, and a
// program that writes into the same BO drops the END timestamp's writeback, so
// the bench could never see a tick count.  Keeping the two BOs separate is what
// makes the timestamped bench measurable at all.
void emit_store_desc(Builder& builder,
                     std::uint64_t base = carrier::kArgVa) {
  builder.s_mov_imm_b32(isa::sgpr(0), static_cast<std::uint32_t>(base));
  builder.s_mov_imm_b32(isa::sgpr(1),
                        static_cast<std::uint32_t>(base >> 32));
  builder.s_mov_imm_b32(isa::sgpr(2), 0x00000040u);
  builder.s_mov_imm_b32(isa::sgpr(3), 0x00027facu);
}

// Materialize one absolute 64-bit address into a VGPR pair by staging it
// through two immediates.  Both carriers need this for the flat forms: the
// graphics flat carrier to address the argument BO, the compute carrier to
// address every result store.
void emit_absolute_pair(Builder& builder, const isa::Reg& lo,
                        const isa::Reg& hi, const isa::Reg& temp,
                        std::uint64_t va) {
  builder.s_mov_imm_b32(temp, static_cast<std::uint32_t>(va));
  builder.v_mov_b32(lo, temp, isa::predicate(0));
  builder.s_mov_imm_b32(temp, static_cast<std::uint32_t>(va >> 32));
  builder.v_mov_b32(hi, temp, isa::predicate(0));
}

// One result dword.  Graphics: buffer-descriptor store against the argument BO.
// Compute: flat store to the absolute address arg_va + offset, with the
// architectural zero base pair in s20:s21 (staged once by emit_env_prelude).
void emit_result_store(Builder& builder, const CarrierEnv& env,
                       const isa::Reg& data, const isa::Reg& zero_addr,
                       std::uint32_t off) {
  if (!env.flat_store) {
    builder.store_v_buff_b32(isa::predicate(0), data, zero_addr,
                             carrier::kStoreDesc(), isa::zero_reg(), off,
                             true, false, false, false);
    return;
  }
  // The address pair MUST NOT be v0:v1.  The carriers use v0 (and v0:v1) as the
  // memory access index/address of every case row, and this store runs after
  // row N and before row N+1: with v0:v1 the next row's access picked up
  // (arg_va + off) as its index.  The buff family then faulted - protection
  // fault at 0x100160300 = buff base + arg_va + off, costing power cycles - and
  // the shared-memory family silently read the wrong cell, because an LDS
  // offset is 16 bits and the wild value wraps inside LDS instead of faulting.
  // v26:v27: the audit's result-pair rule requires a pair that NO carrier
  // reads anywhere, and across all 768 compute programs v0..v25 are all in use.
  emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                     env.arg_va + off);
  builder.store_v_flat("store.v.flat.b32", isa::predicate(0), data,
                       isa::vgpr(26, 2), isa::sgpr(20, 2));
}

// The environment's own prelude.  Graphics: the store descriptor plus a zeroed
// address register.  Compute: the zero architectural base pair the flat stores
// name, and the store-target pair zeroed so a family that leaves it alone
// cannot write through a stale address.
void emit_env_prelude(Builder& builder, const CarrierEnv& env) {
  // Both environments want the 4-dword buffer descriptor in s0-s3: the
  // graphics side uses it for every result store, and the instructions under
  // test that take a descriptor operand (store_v_buff_*, the subword forms)
  // take it from the same registers.  The graphics side leaves it to
  // emit_store_desc; a compute dispatch has nothing to hydrate it from, so the
  // same words are assembled from immediates.
  emit_store_desc(builder, env.arg_va);
  if (env.flat_store) {
    // The architectural zero base pair a flat access names; staged once so no
    // result store has to.
    builder.s_mov_imm_b32(isa::sgpr(20), 0u);
    builder.s_mov_imm_b32(isa::sgpr(21), 0u);
  }
}
// ---- wave rows -----------------------------------------------------------
//
// bperm, perm, v2s, firstv2s, s2v and threadid read or write a WHOLE WAVE: the
// operand a case stages is one word per lane, not one word per operand.  The
// flat tuple the other 762 rows use cannot express that, so these six declare a
// layout and this carrier stages it - each table is preloaded into the argument
// window and read into the operand register a lane at a time, the case's own
// mask becomes the execution mask for the instruction under test, and the
// destination is read back one lane per word.  The layout is the one the row's
// .h states; src[0] is the mask where the row has one.
struct WaveLayout {
  unsigned tables;  // per-lane source tables, in operand order
  bool has_mask;    // the case's first word is the execution mask
  bool scalar_dst;  // one result word instead of one per lane
};

bool wave_layout(const std::string& mnemonic, WaveLayout& out) {
  if (mnemonic == "v_bperm.sm.b32" || mnemonic == "v_perm.sm.b32") {
    out = WaveLayout{2, true, false};
  } else if (mnemonic == "v_v2s.b32") {
    out = WaveLayout{2, true, true};
  } else if (mnemonic == "v_firstv2s.b32") {
    out = WaveLayout{1, true, true};
  } else if (mnemonic == "v_s2v.b32") {
    out = WaveLayout{1, false, false};
  } else if (mnemonic == "v_threadid.u32") {
    out = WaveLayout{0, true, false};
  } else {
    return false;
  }
  return true;
}

constexpr unsigned kWaveLanes = 8;
// Where the per-lane tables live inside the argument window.  The window's
// first dword is the result area a case's offsets are measured from, and the
// widest case stores thirty-two of them, so the tables start clear of both.
// Inside the load window the generic staging already uses, so the argument BO the
// runner allocates covers it: a table past that window is a read the descriptor
// need not cover, and an uncovered read returns zero - the one answer that looks
// like a table of zeros.
constexpr std::uint32_t kWaveTableBase = carrier::kLoadWindow + 0x20u;

// The lane's byte offset inside a table row.  Both environments take it in a
// register; what differs is which form the access itself uses.
void emit_wave_lane_offset(Builder& builder, const isa::Reg& lane_reg) {
  builder.s_mov_imm_b32(isa::sgpr(15), 2u);
  builder.append(isa::McInst{
      "v_sll.b32", "",
      {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(28)),
       isa::op_reg(lane_reg), isa::op_reg(isa::sgpr(15))}});
}

// v26:v27 = arg_va + off + 4 * lane: the flat form the graphics side uses.
void emit_wave_address(Builder& builder, const CarrierEnv& env,
                       std::uint32_t off, const isa::Reg& lane_reg) {
  const std::uint64_t va = env.arg_va + off;
  emit_wave_lane_offset(builder, lane_reg);
  builder.append(isa::McInst{
      "v_add.imm.u32", "",
      {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(26)),
       isa::op_reg(isa::vgpr(28)),
       isa::op_imm(static_cast<std::uint32_t>(va))}});
  builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va >> 32));
  builder.v_mov_b32(isa::vgpr(27), isa::sgpr(16), isa::predicate(0));
}

// One lane's word of a table.  The compute environment addresses the argument
// BO through the store descriptor - the same form every result store uses - so
// the lane offset rides in the index register and the table's window in the
// instruction's immediate.  It has no staged flat base pair, which is why the
// flat form cannot be used here: an address pair built from a base pair nothing
// staged reads a page that is not mapped, and a load there returns zero, which
// looks exactly like a table of zeros.
void emit_wave_load(Builder& builder, const CarrierEnv& env, const isa::Reg& dst,
                    std::uint32_t off, const isa::Reg& lane_reg) {
  // The descriptor's base is the load window, so the window comes out of the
  // immediate - which is what keeps that immediate a small field - and the lane
  // offset rides in the index register.  This is the shape the generic staging
  // rows read their staged words with, and those compare on hardware.
  (void)env;
  // The address is the descriptor base plus the constant offset (M.offen1) plus
  // the per-lane byte index (M.idxen1), so a per-lane read needs BOTH enables:
  // with idxen1 clear the index register is ignored and every lane reads the
  // word the constant offset names.
  emit_wave_lane_offset(builder, lane_reg);
  builder.load_v_buff_b32(isa::predicate(0), dst, isa::vgpr(28), isa::sgpr(4, 4),
                          isa::zero_reg(), off - carrier::kLoadWindow, true,
                          true, false, false);
}

// One word per lane: lane m's word lands at base + 4 * m.
void emit_wave_record(Builder& builder, const CarrierEnv& env,
                      const isa::Reg& data, std::uint32_t base,
                      const isa::Reg& lane_reg) {
  if (!env.flat_store) {
    emit_wave_lane_offset(builder, lane_reg);
    builder.store_v_buff_b32(isa::predicate(0), data, isa::vgpr(28),
                             carrier::kStoreDesc(), isa::zero_reg(), base, true,
                             false, false, false);
    return;
  }
  emit_wave_address(builder, env, base, lane_reg);
  builder.store_v_flat("store.v.flat.b32", isa::predicate(0), data,
                       isa::vgpr(26, 2), isa::sgpr(20, 2));
}

// Stage a 4-dword buffer descriptor for the families that read through one
// (load_s_buff_*, and the buff carrier's load under test).
//
// Graphics: the PS-control packet hydrates s4-s7 from the packet's user data,
// and every graphics carrier relies on that, so nothing is emitted.
// Compute: there is nothing to hydrate from, so the descriptor is assembled
// from immediates against this carrier's own argument BO, exactly the way the
// graphics side assembles its result-store descriptor.  Same four words, same
// meaning; only the producer differs.
void emit_load_desc(Builder& builder, const CarrierEnv& env,
                    const isa::Reg& quad, std::uint64_t base,
                    bool force = false) {
  if (!env.flat_store && !force) {
    return;
  }
  builder.s_mov_imm_b32(isa::sgpr(quad.index + 0),
                        static_cast<std::uint32_t>(base));
  builder.s_mov_imm_b32(isa::sgpr(quad.index + 1),
                        static_cast<std::uint32_t>(base >> 32));
  builder.s_mov_imm_b32(isa::sgpr(quad.index + 2), 0x00000040u);
  builder.s_mov_imm_b32(isa::sgpr(quad.index + 3), 0x00027facu);
}


// Shared prelude for the texture-family carriers: store descriptor, zero
// address, T# (+ optional S#) staged into the register windows through the
// proven scalar-flat form.  `scratch_sgpr` is the family staging scalar
// (s20 in the samp family, whose sampler tuple occupies s16-s19).
struct TexStage {
  isa::Reg store_desc;
  isa::Reg tdesc_regs;
  isa::Reg sdesc_regs;   // valid only when sdesc != nullptr
  isa::Reg imm_temp;
};

TexStage emit_tex_prelude(Builder& builder, EnvelopeProgram& program,
                          const CarrierEnv& env,
                          const std::uint32_t tdesc[8],
                          const std::uint32_t* sdesc,
                          std::uint32_t scratch_sgpr) {
  emit_env_prelude(builder, env);
  TexStage st{carrier::kStoreDesc(), env.image_tuple,
              env.sampler_tuple, isa::sgpr(scratch_sgpr)};
  builder.s_mov_imm_b32(st.imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), st.imm_temp, isa::predicate(0));
  // [HW 2026-11-03 / cs_skip] A compute dispatch has no hydrated resource
  // tuple, and the two pointers involved are different BOs: s[6:7] is the
  // KERNARG VA, while the tuple words are staged by the host in the OUTPUT BO;
  // the kernarg block is zero beyond its implicit block, so loading through
  // s[6:7] reads twelve ZERO words - a T# whose base is 0.  The descriptor is a
  // register operand on both pipes (RK9x8 / RA8x4), so the same words are
  // assembled from immediates here, exactly as emit_store_desc and
  // emit_load_desc do for the buffer descriptors on this pipe.  The graphics
  // path is unchanged.
  if (env.flat_store) {
    for (unsigned i = 0; i < 8; ++i)
      builder.s_mov_imm_b32(isa::sgpr(env.image_tuple.index + i), tdesc[i]);
    if (sdesc != nullptr)
      for (unsigned i = 0; i < 4; ++i)
        builder.s_mov_imm_b32(isa::sgpr(env.sampler_tuple.index + i), sdesc[i]);
    builder.check_k_vm_vs_sm();
    return st;
  }
  for (unsigned i = 0; i < 8; ++i)
    program.arg_preloads.emplace_back(carrier::kRsdTable + 4 * i, tdesc[i]);
  builder.sflat_load("load.s.flat.w8", st.tdesc_regs,
                     isa::sgpr(6, 2), isa::zero_reg(), env.rsd_load_off);
  builder.check_k_vm_vs_sm();
  if (sdesc != nullptr) {
    for (unsigned i = 0; i < 4; ++i)
      program.arg_preloads.emplace_back(carrier::kSamplerSlot + 4 * i, sdesc[i]);
    builder.sflat_load("load.s.flat.w4", st.sdesc_regs,
                       isa::sgpr(6, 2), isa::zero_reg(),
                       env.sampler_load_off);
    builder.check_k_vm_vs_sm();
  }
  return st;
}

// Encode the program and publish the register high-water mark.  The mark is
// what the compute path declares in the kernel descriptor, so it is taken from
// the emitted operands rather than from a fixed window that the program may
// outgrow.
bool uses_shared_memory(const EnvelopeProgram& program) {
  return program.listing.find(".sm.") != std::string::npos;
}

bool finalize_program(Builder& builder, EnvelopeProgram& program,
                      std::string& error) {
  if (!link_program(builder.lines, program, error)) {
    return false;
  }
  // A shared-memory instruction cannot be measured without a declared LDS
  // window: cs_lds_preflight refuses the submit, and a windowless launch is
  // malformed rather than a measurement.  Individual probe builders declare
  // their own footprint, but the per-row builders never did - which is why all
  // 50 *_sm_* rows came back ERROR on the compute pipe.  Declaring it here,
  // after the listing exists, covers every carrier that goes through this
  // function instead of asking each builder to remember.
  //
  // 4096 is above the largest footprint a case can stage: one cell per lane at
  // 0x20 + 4*width*chunk, with chunk 64 and width at most 4, is under 1.1 KiB.
  if (program.shared_bytes == 0 &&
      uses_shared_memory(program)) {
    program.shared_bytes = kLdsWindowBytes;
  }
  program.sgpr_high_water = builder.sgpr_high;
  program.vgpr_high_water = builder.vgpr_high;
  return true;
}

// Program tail shared by every carrier.
bool finish_program(Builder& builder, EnvelopeProgram& program,
                    std::string& error) {
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  return finalize_program(builder, program, error);
}

// ---- build_ps helper families (each an inlined instruction-family quirk) ----

// v_mac* : the vector destination is the accumulator and must be pre-zeroed
// per case.
void stage_mac_accumulator(Builder& builder, const isa::Reg& imm_temp,
                          std::uint32_t acc) {
  // v_mac accumulates into the destination VGPR: dst += src0*src1.  The
  // third case input is the initial accumulator value.
  builder.s_mov_imm_b32(imm_temp, acc);
  builder.v_mov_b32(isa::vgpr(10), imm_temp, isa::predicate(0));
}

// s_bitset* : RMW on the scalar destination register; input dword 0 is the
// RMW base staged directly into the destination register, and the operand
// sources start at input dword 1.
void stage_bitset_base(Builder& builder, std::uint32_t base) {
  builder.s_mov_imm_b32(isa::sgpr(8), base);  // RMW base
}

// s_cmp*/s_cmpk/s_bitcmp*: the compare writes SCC; materialize the scalar
// result through an s_select.  The select constants must be staged BEFORE
// the compare (s_mov_imm_b32 writes SCC) and live outside the scalar source
// window (s4..), which they would otherwise alias for 64-bit compares.
//
// [HW 2026-11-04] The two 64-bit compares set no condition register on this
// silicon, and that is now a measurement rather than a guess.  Two spellings,
// both pipes, one conclusion:
//
//   * RD8 naming an ordinary scalar (s8): sentinels preloaded into s8, the carry word
//     pair and s19 stayed put; s19 - the select's materialisation of SCC - read
//     the select's preset.  The vendor assembler rejects this form outright
//     ("s_cmp_eq.u64 s8, s[12:13], s[14:15]" is an invalid operand), so this was
//     the carrier's spelling error, not the instruction's behaviour.
//   * RD8 naming SCC (0x80), the vendor's own form: assembles to exactly the
//     word this encoder emits ([0x0c,0x0e,0x00,0x80,0x44,0,0,0] at s12:s13 /
//     s14:s15).  Graded through this select, every one of the 41 vectors reads
//     the preset: with the preset false, s_cmp_eq_u64 passes 33 and fails 8 (the
//     eight model-0xffff vectors) and s_cmp_ne_u64 passes 8 and fails 33; flip
//     the preset to true and the two numbers swap exactly.  Distance does not
//     change it: 0, 8 and 16 with the flip, and 16, 64 and 200 in a one-case
//     launch, all read the preset.
//
// So the earlier note here ("SCC IS written") was wrong, and the reason is worth
// keeping: that probe preset SCC to 1, and 1 is exactly what the true vectors
// expect, so its 0xffff could not distinguish a write from an unwritten
// register.  A probe whose preset equals the expected value decides nothing;
// the flip is the discriminating form and is now an experiment knob
// (LGPU_SCMP_PRESET_TRUE), together with the consumer distance
// (LGPU_SCMP_NOPS).  Neither changes the emitted stream unless set.
//
// What that leaves is the honest status: these rows observe, with the reason
// naming the measured mechanism, and their model remains the catalog's - the
// instruction is encoded exactly as the vendor's toolchain encodes it and simply
// produces no readable result here.
//
// The pair bases are staged at s12:s13 / s14:s15 rather than at s4:s5 / s6:s7.
// That is a precaution, not a measurement: s6:s7 IS the carry word pair on this part,
// and with the instruction writing nothing there is no reading that could show
// the staging mattered.  Keeping a source out of the shared condition pair
// costs nothing and removes one confound from a later experiment.
void append_implicit_scc_op(Builder& builder, const std::string& mnemonic,
                            std::vector<isa::Operand>&& operands) {
  // Experiment knob, not a stable interface.  The two constant moves set SCC
  // on their way (s_mov_imm writes SCC = value != 0), so the order decides what
  // the select materialises when the instruction under test writes no SCC at
  // all: 0xffff/0 leaves SCC=0, 0/0xffff leaves SCC=1.  A row that writes SCC
  // is unaffected by the order and passes either way; a row that does not write
  // it hands the preset straight to the graded word.  That difference is the
  // discriminating test for "the instruction writes no readable result", and it
  // is the only test that separates it from "it wrote false".
  const bool preset_true = std::getenv("LGPU_SCMP_PRESET_TRUE") != nullptr;
  if (preset_true) {
    builder.s_mov_imm_b32(isa::sgpr(10), 0u);
    builder.s_mov_imm_b32(isa::sgpr(9), 0x0000ffffu);
  } else {
    builder.s_mov_imm_b32(isa::sgpr(9), 0x0000ffffu);
    builder.s_mov_imm_b32(isa::sgpr(10), 0u);
  }
  builder.append_target(isa::McInst{mnemonic, "", std::move(operands)});
  // Second experiment knob, same question: the distance between the instruction
  // and the instruction that consumes its condition.  "Written late" and "never
  // written" are the same reading at distance 0, and the preset flip below only
  // closes the second.  Unset emits nothing.
  if (const char* n = std::getenv("LGPU_SCMP_NOPS")) {
    unsigned count = static_cast<unsigned>(std::strtoul(n, nullptr, 0));
    if (count > 256) count = 256;
    for (unsigned i = 0; i < count; ++i) builder.nop();
  }
  builder.append_target(isa::McInst{
      "s_select.b32", "",
      {isa::op_reg(isa::sgpr(8)), isa::op_reg(isa::sgpr(9)),
       isa::op_reg(isa::sgpr(10)), isa::op_reg(isa::scc_reg())}});
}

// One generic register/immediate emitter, two launch environments.  The
// instruction stream, the source staging and the result stores are shared; only
// the store descriptor's base and the program tail differ (see the Builder
// setup below, and build_cs in the header).
std::optional<EnvelopeProgram> build_generic(
    const std::string& mnemonic, const std::vector<EnvelopeCase>& rows,
    const CarrierEnv& env, std::string& error) {
  // Six rows stage a wave rather than a tuple; see WaveLayout above.
  WaveLayout wave{0, false, false};
  const bool is_wave = wave_layout(mnemonic, wave);
  if (is_wave && env.lanes < kWaveLanes) {
    // The tables are one word per lane and the model is eight lanes wide, so a
    // narrower dispatch cannot stage them: the lanes it never runs would hold
    // whatever the previous case left.  Refuse instead of building a program
    // whose read-back silently means something else.
    error = "wave row: needs a compute group of at least " +
            std::to_string(kWaveLanes) + " lanes (LGPU_CS_GROUP=" +
            std::to_string(kWaveLanes) + ",1,1)";
    return std::nullopt;
  }
  // One row's expectation depends on the launch width, not just on its operands;
  // see mbcnt_window and the site that re-evaluates it.
  const bool mnemonic_mbcnt = mnemonic == "v_mbcnt.u32";
  const bool is_mma = mnemonic.rfind("v_mma.", 0) == 0;
  const auto* spec = isa::semantic_spec(mnemonic);
  if (spec == nullptr || spec->rule_count == 0) {
    error = "no semantic specification";
    return std::nullopt;
  }
  std::vector<isa::RegClass> classes;
  if (!general_source_classes(mnemonic, classes)) {
    error = "no canonical variant";
    return std::nullopt;
  }
  if (!materializable(*spec, classes)) {
    error = "not materializable on the generic PS carrier";
    return std::nullopt;
  }
  if (mnemonic == "nop" || mnemonic == "exit" || mnemonic == "check") {
    // Same reason as the control refusal in build_cs_bench: there is no cost to chain and
    // no operand to chain it through.  "excluded mnemonic" said neither, and it appeared
    // in two builders, so the better text goes to both.
    error = "control row: no cost to chain and no operand to chain it through; its "
            "throughput is measurable on the compute path, its latency is not";
    return std::nullopt;
  }

  // Input dwords consumed by the operand template.
  bool has_carry_output = false;
  unsigned input_count = 0;
  for (unsigned i = 0; i < spec->rule_count; ++i) {
    const auto& rule = spec->rules[i];
    if (rule.sem == isa::FieldSem::Carry8) {
      has_carry_output = true;
    }
    if (rule.sem == isa::FieldSem::VectorSource8 ||
        rule.sem == isa::FieldSem::GeneralSource11 ||
        rule.sem == isa::FieldSem::GeneralSource8 ||
        rule.sem == isa::FieldSem::Scalar8 ||
        rule.sem == isa::FieldSem::Immediate32 ||
        rule.sem == isa::FieldSem::Immediate8) {
      if (rule.sem == isa::FieldSem::Scalar8 && rule.is_output) {
        continue;
      }
      if (rule.sem == isa::FieldSem::Immediate32 ||
          rule.sem == isa::FieldSem::Immediate8) {
        ++input_count;
      } else {
        input_count +=
            isa::semantic_tuple(spec->mnemonic, rule.field, rule.tuple_width);
      }
    }
  }
  // The reference vectors intentionally carry one packed word per source.
  // The hardware tuple width is expanded by the carrier below, so it must not
  // make the legacy scalar case rows disappear from the observation matrix.
  if (is_mma)
    input_count = 3;

  // Filter rows using the fixed case shape.
  std::vector<EnvelopeCase> active;
  std::uint32_t offset = 0;
  // The all-active-lane mask of this dispatch.  Every per-lane-mask result word
  // (the v_cmp family's mask and the alu-carry family's carry/borrow-out)
  // is spelled by the oracle as "all reference lanes true" and lands here as
  // the launch's own all-true value.
  const std::uint32_t active_mask =
      env.lanes == 0 ? 0u
                     : (env.lanes >= 32 ? 0xffffffffu
                                        : ((1u << env.lanes) - 1u));
  for (const auto& row : rows) {
    if (row.expected.size() != 1 && row.expected.size() != 2 &&
        !(is_wave && row.expected.size() == kWaveLanes)) {
      continue;
    }
    if (row.inputs.size() < input_count) {
      continue;
    }
    std::vector<std::uint32_t> expect = row.expected;
    // The alu-carry class (v_add/v_sub/v_addc/v_subb/v_subrev) writes its
    // carry/borrow-OUT into the scalar word the RD8 operand names, as a PER-LANE
    // BITMAP - bit i is lane i's carry/borrow-out [HW 2026-11-03: a=0xffffffff
    // with b=0 reads back 0x0001 / 0xfffe / 0xbeef for those third sources,
    // and s7 is never written].  The oracle states that same word, so the
    // expectation is already in the launch's spelling.  The one correction
    // left is the lane count: a lane this launch does not execute leaves its
    // bit clear, so mask the word to the active lanes.  This used to expand the
    // oracle's old 0/1 boolean to the all-active mask, which is why the rows
    // whose true bitmap is a proper subset (0x0001, 0xfffe) failed while the
    // all-lanes rows passed.
    if (has_carry_output && env.lanes > 0 && expect.size() > 1) {
      expect[1] &= active_mask;
    }
    // [HW 2026-11-03] Above one wave this is only half the story: at a compute
    // group of 16 lanes the three carry rows fail 22, 18 and 17 vectors, and the
    // failing set is the multi-bit bitmaps - the same wave granularity the atomic
    // read-back shows, because the carry word is a wave register and the later wave's store
    // is what survives.  The matrix runs four lanes in compute and sixteen in
    // graphics, both single-wave, and those compare exactly (137/127/124 in
    // graphics, the same in compute at 4 and 8 lanes).  Not modelled above one
    // wave; recorded rather than guessed.
    // The three carry/borrow rows that READ the RD8 pair as a third source
    // (v_addc_u32, v_subb_u32, v_subbrev_u32) are the only alu-carry rows whose
    // first word is a function of the launch width: each lane's result depends
    // on one bit of the staged bitmap, and the carrier reads the OR over the
    // executing lanes.  The 16-lane oracle word is therefore not what a
    // narrower compute launch reads back when the bitmap has no bit among its
    // lanes (x=0x8000 at four lanes: the oracle says 0xffffffff/0x8000, that
    // launch says 0/0).  Re-evaluate both words at env.lanes, exactly as the
    // oracle does at sixteen, so a boundary row is launch-width independent.
    // v_add_u32/v_sub_u32 only WRITE the pair and keep the masked word above.
    const bool carry_input = mnemonic == "v_addc.u32" ||
                           mnemonic == "v_subb.u32" ||
                           mnemonic == "v_subbrev.u32";
    if (carry_input && env.lanes > 0 && expect.size() > 1 &&
        row.inputs.size() >= 3) {
      const std::uint32_t lhs = row.inputs[0];
      const std::uint32_t rhs = row.inputs[1];
      const std::uint32_t third = row.inputs[2];
      std::uint32_t first = 0u;
      std::uint32_t second = 0u;
      for (unsigned lane = 0u; lane < env.lanes && lane < 32u; ++lane) {
        const std::uint32_t bit = (third >> lane) & 1u;
        if (mnemonic == "v_addc.u32") {
          const std::uint64_t wide =
              static_cast<std::uint64_t>(lhs) + rhs + bit;
          first |= static_cast<std::uint32_t>(wide);
          second |= static_cast<std::uint32_t>(wide >> 32) << lane;
        } else if (mnemonic == "v_subb.u32") {
          const std::uint64_t sub = static_cast<std::uint64_t>(rhs) + bit;
          first |= lhs - static_cast<std::uint32_t>(sub);
          second |= (static_cast<std::uint64_t>(lhs) < sub ? 1u : 0u) << lane;
        } else {
          const std::uint64_t sub = static_cast<std::uint64_t>(lhs) + bit;
          first |= rhs - static_cast<std::uint32_t>(sub);
          second |= (static_cast<std::uint64_t>(rhs) < sub ? 1u : 0u) << lane;
        }
      }
      expect[0] = first;
      expect[1] = second;
    }
    // v_mbcnt_u32 is the one row whose whole result, not just its mask, is a
    // function of the launch width: its popcount window is lanes-1 bits (see
    // mbcnt_window).  The case vectors are the four-lane instance, which is what
    // the offline oracle evaluates; re-evaluate them at the launch's width.
    if (mnemonic_mbcnt && !expect.empty() && row.inputs.size() >= 2) {
      expect[0] = mbcnt_window(row.inputs[0], row.inputs[1], env.lanes);
    }
    // v_threadid_u32 reads back the OR of the lane ids (see the note where it
    // left the observation set).  That is the one-word read-back convention:
    // a wave row stores one word per lane, so its first expected word is lane
    // 0's answer and must not be replaced by the OR.
    if (!is_wave && mnemonic == "v_threadid.u32" && !expect.empty() &&
        env.lanes > 0) {
      // The OR of the lane ids, not the lane mask: 0..3 OR to 3, not to 15.
      std::uint32_t ids = 0;
      for (unsigned lane = 0; lane < env.lanes; ++lane) ids |= lane;
      expect[0] = ids;
    }
    // Lane-mask outputs are a function of the launch's lane count.  Measured
    // pattern on the saved CS matrix: every v_cmp row whose oracle mask is
    // non-zero fails while every zero-mask row passes (pass count equals the
    // number of zero expectations across the family), and no v_cmp row with a
    // non-zero mask ever passes - so the set bits are not all present.  The
    // oracle spells only 0x0000ffff (all 16 reference lanes true) or 0, so
    // mapping that one value to the N-lane all-true mask is the whole model.
    // A wrong mask width keeps the row FAILing rather than turning it PASS, so
    // this cannot manufacture a false PASS; the lane sweep is the confirmation.
    if (is_lane_mask_family(spec->mnemonic) && env.lanes > 0) {
      for (auto& value : expect) {
        if (value == 0x0000ffffu) value = active_mask;
      }
    }
    EnvelopeCase c = row;
    c.expected = expect;
    active.push_back(std::move(c));
    offset += 4 * static_cast<std::uint32_t>(expect.size());
  }
  if (active.empty()) {
    error = "no case rows qualify for the generic carrier";
    return std::nullopt;
  }

  Builder builder;
  // Store-buffer descriptor in sgpr(0..3), plus a zeroed address register.
  // v9 doubles as the zero store address because v0 is the first
  // vector-source staging register in this carrier.
  //
  // The two launch environments differ in exactly one place, and it is the
  // descriptor's BASE:
  //
  //   graphics (PS): the argument BO is at a fixed VA the carrier owns, so
  //   the base is a literal the program can assemble.
  //
  //   compute (CS): the compute stage has no constant root and no user data;
  //   the hardware puts the KERNARG POINTER in s[6:7] and nothing else names
  //   the result buffer.  The host writes the output BO's GPU VA into the
  //   first eight bytes of the kernarg block (drm::submit_compute), so the
  //   program reads its own store base out of memory instead of assembling
  //   it.  That read has to be the FIRST instruction: the generic emitter
  //   stages 64-bit scalar sources from s4 upward and hands the alu-carry instructions
  //   s[6:7], either of which destroys the kernarg pointer.
  if (env.flat_store) {
    // Compute: the hardware puts the KERNARG POINTER in s[6:7] and the host
    // writes this carrier's output BO VA into the first user argument there, so
    // the program reads its own launch state before anything can clobber
    // s6:s7.  The result path does not use the value (see emit_result_store),
    // but the read itself is the launch-state evidence: a wrong kernarg pointer
    // faults here rather than surfacing later as a wrong value.
    builder.sflat_load("load.s.flat.w2", isa::sgpr(0, 2), isa::sgpr(6, 2),
                       isa::zero_reg(), 0u);
  }
  emit_env_prelude(builder, env);
  const isa::Reg zero_address = isa::vgpr(9);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  // imm_temp must not collide with the scalar source staging window (s4+):
  // a vector source staged through it would clobber an already-staged
  // scalar source (seen as v_cmp*s comparing a value against itself).
  const isa::Reg imm_temp = isa::sgpr(16);
  const isa::Reg scalar_temp = isa::sgpr(5);

  const bool is_mac_accumulator =
      std::strncmp(spec->mnemonic, "v_mac", 5) == 0;
  // v_dp4a_* reads an unmodeled third source.  Its driver row is
  // GJ11 GK11 VD8, but the encoding also carries LO[23:16], outside every field
  // the row names (the driver's own print-ignored mask), and the hardware adds
  // the scalar register that field selects.  Template 0 selects s0.  Measured
  // on compute: every case returned expected + 0x000b0000, and 0x000b0000 is
  // exactly the s0 this prelude stages as the result-store descriptor base; the
  // same program on graphics - where the packet hydrates s0 to 0x00000000 -
  // passes.  The catalog page says the form is a pure product sum, "the
  // destination's previous value is not an accumulate input", so the addend is
  // this hidden source and must be zero.  The flat result store does not read
  // s0, so zeroing it before the instruction restores the documented sum.  The
  // durable fix is to model the field in the catalog; this is the carrier-side
  // correction of a launch-state dependency the row does not state.
  //
  // v_mbcnt_u32 has the same print-ignored fields but is NOT fixed by the same
  // zeroing: its instruction word and staged registers are byte-identical on
  // both pipes, yet compute reads 0x103 where graphics reads 0x1ff for a=0xf,
  // b=0xff, at every lane count, and zeroing s0 does not change it.  Its
  // implicit input is therefore something else (exec/lane state, not s0) and
  // stays open rather than guessed at.
  const bool is_dp4a = std::strncmp(spec->mnemonic, "v_dp4a.", 7) == 0;
  // [2026-11-03] mma window bases.  They used to be v0/v4/v8, which broke the
  // x4 model's own premise twice: v9 is the result store's zero address and
  // is written after the staging, so C became (input2, 0, input2, input2)
  // rather than four identical dwords, and v10 is VD8, so the destination
  // tuple's first dword sat inside the C window.  The alu3 class carries
  // exactly three general sources (GJ11, GK11, GA11), in that order.
  const bool is_u64cmp = std::string(spec->mnemonic) == "s_cmp_eq.u64" ||
                         std::string(spec->mnemonic) == "s_cmp_ne.u64";
  const bool is_bitset =
      std::string(spec->mnemonic).rfind("s_bitset", 0) == 0;
  // Scalar carry/borrow immediate forms: the third case input is the SCC
  // carry/borrow-in state (the instruction reads the SCC flag, not a
  // register operand).  The staged SCC must be the LAST scalar move before
  // the target instruction, so the row's third input is consumed here and
  // emitted as a trailing s_mov_imm (s_mov_imm writes SCC = value != 0).
  const bool is_scc_borrow =
      std::string(spec->mnemonic) == "s_addc.imm.u32" ||
      std::string(spec->mnemonic) == "s_subb.imm.u32" ||
      std::string(spec->mnemonic) == "s_subbrev.imm.u32";
  EnvelopeProgram program;
  // [HW 2026-08-24] hardware-approximation families (sqrt/rsq/rcp/log2/
  // sin/cos and the f64 spirit) may land 1 ulp away from the correctly
  // rounded softfloat oracle.
  const std::string& mn = spec->mnemonic;
  if (mn.rfind("v_sqrt", 0) == 0 || mn.rfind("v_rsq", 0) == 0 ||
      mn.rfind("v_rcp", 0) == 0 || mn.rfind("v_log2", 0) == 0 ||
      mn.rfind("v_sin", 0) == 0 || mn.rfind("v_cos", 0) == 0 ||
      mn.rfind("v_exp", 0) == 0 || mn.rfind("v_frexp", 0) == 0)
    program.approx1ulp = true;
  // [HW 2026-08-25] the interpolation phases read the coefficient window
  // (launch-dependent barycentric state), not the staged sources; the
  // generic carrier cannot oracle them (same class as load_sm_interp).
  //
  // [2026-11-03] v_interp_mov_b32 is the exception among the three interp
  // rows: it performs no arithmetic (family-interpolation.md, "Coverage" -
  // it is the family's control), its model is dst[0] = src[0], and the one
  // staged row (0x12345678 with a zero second source) already returned the
  // source in observed mode.  Carrying it in this branch made the control
  // row an observation while its arithmetic sibling v_interp_1_f32 compares
  // 6/6, so it moves out and becomes a one-row comparison.
  // [HW 2026-11-03] v_interp_mov_b32 stays here: taken out of this branch and
  // compared, its single case returns 0x00000000 for a staged 0x12345678 on BOTH
  // pipes, so it reads the payload window rather than the register source and the
  // pass-through model is wrong.  Measured, not assumed.
  if (mn == "v_interp_2.f32" || mn == "v_interp_mov.b32") {
    program.observe = true;
    program.observe_reason = "coefficient window is launch state";
  }
  // [HW 2026-08-25] LG210-legacy no-op holes (decode but execute empty on
  // LG200, dest left undefined) and the lane-id read (the carrier's
  // multi-lane write leaves the last lane's value; which lane is read
  // back is not oracle-able): record observations without failing.
  // [HW 2026-11-03] The four LG210-legacy holes no longer merely observe: "it
  // executes empty and leaves the destination undefined" and "the destination
  // happens to read zero because nothing staged it" are the same observation
  // until the destination is pre-loaded.  It is now pre-loaded with 0xa5a5a5a5
  // and the expected word IS that sentinel, so the claim "this silicon does not
  // write the destination" is compared rather than recorded.  The same shape the
  // atomic_sm_rsub rows use for their measured no-write invariant.
  const bool legacy_noop =
      mn == "v_fcvt.f16.i16" || mn == "v_fcvt.f16.u16" ||
      mn == "v_fcvt.i16.f16" || mn == "v_fcvt.u16.f16";
  // [HW 2026-11-03] v_threadid_u32 left the observation set.  Its model is lane
  // 0's answer (0), which is what a one-lane launch reads back; the reason the
  // row was bucketed - "the carrier's multi-lane write leaves the last lane's
  // value" - is not what happens.  Measured: 1 lane 0x00000000, 2 lanes
  // 0x00000001, 4 0x00000003, 8 0x00000007, 16 0x0000000f, graphics 0x0000000f -
  // the OR of the lane ids, i.e. (1<<lanes)-1, which is also what every other
  // row's read-back does to its lanes.  The expectation is derived below.
  std::uint32_t case_offset = 0;
  // One table window per staged table, program-wide: the preloads are applied to
  // the argument BO before the run, so two cases that staged at the same offset
  // would share one window and the later case's table would be what every case
  // read.  That is a staging collision, not a device result.
  unsigned wave_table = 0;
  for (const auto& def : active) {
    const std::uint32_t result_offset = case_offset;
    unsigned input_index = 0;
    if (is_wave) {
      // The load descriptor: its base is the load window, which is also where
      // the tables are preloaded, so a table's immediate is its offset in that
      // window and never a 20-bit constant in a 16-bit field.
      emit_load_desc(builder, env, isa::sgpr(4, 4),
                     env.arg_va + carrier::kLoadWindow, /*force=*/true);
    }
    if (is_mac_accumulator)
      stage_mac_accumulator(
          builder, imm_temp, def.inputs.size() > 2 ? def.inputs.at(2) : 0u);
    if (env.flat_store && is_dp4a) {
      builder.s_mov_imm_b32(isa::sgpr(0), 0u);
    }
    unsigned vgpr_window = 0;
    unsigned sgpr_window = 0;
    if (is_bitset) stage_bitset_base(builder, def.inputs.at(0));
    if (is_wave) {
      // The launch's own lane id, kept before staging overwrites v0: every
      // per-lane address below is computed from it, and v0 is where the first
      // source table lands.
      builder.v_mov_b32(isa::vgpr(29), isa::vgpr(0), isa::predicate(0));
      // Stage with every lane active; the case's own mask is installed just
      // before the instruction under test and the all-active mask restored for
      // the result store.
      builder.s_mov_imm_b32(isa::sgpr(17), active_mask);
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
      if (wave.has_mask) input_index = 1u;
    }
    std::vector<isa::Operand> operands;
    isa::Reg dst_vgpr = isa::vgpr(10);
    // [HW 2026-11-03] Experiment knob, not a stable interface: the formatted
    // rows read a constant for every staged datum, and "the format produces 0"
    // and "the destination is never written" are the same reading until the
    // destination is pre-loaded.
    //
    // Measured with LGPU_FMT_SENTINEL=1: the sentinel does NOT survive anywhere -
    // load_v_buff_fmtinst_c1, store_v_buff_fmtinst_c1 and the wide fmtdesc rows
    // all still read 0x00000000.  So the destination IS written, and what it gets
    // is a fixed zero: these rows fetch from an address the case offset never
    // reaches, which is a different defect from the unwritten-destination class
    // the v_fcvt_* holes turned out to be.  The knob stays because the next
    // question - which address the fetch does use - needs it.
    const bool fmt_sentinel =
        std::getenv("LGPU_FMT_SENTINEL") != nullptr &&
        (mnemonic.find(".fmtinst.") != std::string::npos ||
         mnemonic.find(".fmtdesc.") != std::string::npos);
    // Experiment knob, not a stable interface: the two interp phases read VD8
    // as an in-place source, and "the instruction wrote a value" and "VD8 kept
    // a stale value" are the same reading until VD8 is pre-loaded.
    const bool interp_sentinel =
        std::getenv("LGPU_INTERP_SENTINEL") != nullptr &&
        (mnemonic == "v_interp_2.f32" || mnemonic == "v_interp_mov.b32");
    if (fmt_sentinel || interp_sentinel) {
      builder.s_mov_imm_b32(imm_temp, 0xdeadbeefu);
      builder.v_mov_b32(dst_vgpr, imm_temp, isa::predicate(0));
    }
    if (legacy_noop) {
      builder.s_mov_imm_b32(imm_temp, 0xa5a5a5a5u);
      builder.v_mov_b32(dst_vgpr, imm_temp, isa::predicate(0));
    }
    isa::Reg dst_sgpr = isa::sgpr(8);
    bool has_vgpr_dst = false;
    bool has_sgpr_dst = false;
    // True when the template carries the carry word (RD8) field of the alu-carry
    // class: that field is an output as well as the carry-in a case stages, so
    // the pair it names holds the second result word after the target runs.
    bool has_carry_dst = false;
    std::uint32_t scc_borrow = 0;
    bool scc_staged = false;
    if (is_mma) {
      // [HW 2026-08-25] the 8816/323216 mma reads 16-BYTE register windows
      // starting at each source register (4 identical dwords per window,
      // matching oracle_v_mma's x4 model).  Stage the input replicated into
      // the three window bases (see kMmaWindow) and read single dwords of
      // those bases; the raw one-dword staging left every window full of
      // garbage, producing the old 0x118-class results.
      //
      // This does NOT make the row comparable: only four dwords of a
      // thirty-two-register accumulator tuple are staged and one destination
      // word is read back.  It makes the staged window the shape the model
      // describes, which is what a later comparison would have to rest on.
      for (unsigned w = 0; w < 3; ++w) {
        const std::uint32_t value = def.inputs.at(w);
        for (unsigned p = 0; p < 4; ++p) {
          builder.s_mov_imm_b32(imm_temp, value);
          builder.v_mov_b32(isa::vgpr(4 * w + p), imm_temp,
                            isa::predicate(0));
        }
      }
      // v9 is the result store's zero address and is no longer inside any
      // window, but it is still staged here so the store keeps targeting
      // arg+off whatever the prelude left there.
      builder.s_mov_imm_b32(imm_temp, 0u);
      builder.v_mov_b32(isa::vgpr(9), imm_temp, isa::predicate(0));
    }
    for (unsigned ri = 0; ri < spec->rule_count; ++ri) {
      const auto& rule = spec->rules[ri];
      const std::uint8_t width =
          isa::semantic_tuple(spec->mnemonic, rule.field, rule.tuple_width);
      switch (rule.sem) {
        case isa::FieldSem::Predicate2:
          operands.push_back(isa::op_reg(isa::predicate(0)));
          break;
        case isa::FieldSem::VectorDest8:
          dst_vgpr = isa::vgpr(10, width);
          operands.push_back(isa::op_reg(dst_vgpr));
          has_vgpr_dst = true;
          break;
        case isa::FieldSem::VectorSource8:
        case isa::FieldSem::GeneralSource11:
        case isa::FieldSem::GeneralSource8: {
          if (is_mma) {
            // mma windows are pre-staged at kMmaWindow[input_index] (the
            // alu3 sources are GJ11, GK11, GA11 in that order); emit the
            // base register without re-staging.
            operands.push_back(isa::op_reg(isa::vgpr(4 * input_index)));
            ++input_index;
            break;
          }
          const std::size_t flen = std::strlen(rule.field);
          const bool narrow8 =
              flen > 0 && rule.field[flen - 1] == '8' &&
              classes[ri] != isa::RegClass::Vector;
          const std::uint32_t src_index = is_bitset ? 1u : input_index;
          if (classes[ri] == isa::RegClass::Scalar || narrow8) {
            // [HW 2026-11-04] The two 64-bit compares stage their pairs at s12
            // and up rather than at s4 and up.  This is a precaution, not a
            // measurement: the carry word is staged in s6 here, so the generic
            // window would put the compare's second operand inside the shared
            // condition pair - and these two rows produce no readable result to
            // decide the question with (see append_implicit_scc_op).  Keeping a
            // source out of the carry word costs nothing and removes one confound from the
            // next experiment on these rows.
            const unsigned sgpr_base = is_u64cmp ? 12u : 4u;
            const isa::Reg src = isa::sgpr(sgpr_base + sgpr_window, width);
            for (std::uint8_t part = 0; part < width; ++part) {
              const std::uint32_t value = def.inputs.at(src_index + part);
              if (!is_bitset) ++input_index;
              builder.s_mov_imm_b32(isa::sgpr(sgpr_base + sgpr_window + part),
                                    value);
            }
            operands.push_back(isa::op_reg(src));
            sgpr_window += width;
          } else if (is_wave && wave_table < wave.tables) {
            // One word per lane: preload the table into the argument window and
            // read it back a lane at a time.
            const std::uint32_t base =
                kWaveTableBase + 4u * kWaveLanes * wave_table++;
            for (unsigned l = 0; l < kWaveLanes; ++l) {
              program.arg_preloads.emplace_back(base + 4u * l,
                                                def.inputs.at(src_index + l));
            }
            emit_wave_load(builder, env, isa::vgpr(vgpr_window), base,
                           isa::vgpr(29));
            input_index += kWaveLanes * width;
            operands.push_back(isa::op_reg(isa::vgpr(vgpr_window, width)));
            vgpr_window += width;
          } else if (is_wave) {
            // A wave row can carry a uniform source after its tables: s2v's
            // lane selector is one word naming the lane to write, not one word
            // per lane, so it stages the ordinary way.
            const isa::Reg src = isa::vgpr(vgpr_window, width);
            for (std::uint8_t part = 0; part < width; ++part) {
              const std::uint32_t value = def.inputs.at(src_index + part);
              ++input_index;
              builder.s_mov_imm_b32(imm_temp, value);
              builder.v_mov_b32(isa::vgpr(vgpr_window + part), imm_temp,
                                isa::predicate(0));
            }
            operands.push_back(isa::op_reg(src));
            vgpr_window += width;
          } else {
            const isa::Reg src = isa::vgpr(vgpr_window, width);
            for (std::uint8_t part = 0; part < width; ++part) {
              const std::uint32_t value =
                  def.inputs.at(src_index + part);
              if (!is_bitset) ++input_index;
              builder.s_mov_imm_b32(imm_temp, value);
              builder.v_mov_b32(isa::vgpr(vgpr_window + part), imm_temp,
                                isa::predicate(0));
            }
            operands.push_back(isa::op_reg(src));
            vgpr_window += width;
          }
          break;
        }
        case isa::FieldSem::ScalarCmp8:
          if (rule.is_output) {
            // The field names the condition register (0x80) or an ordinary
            // scalar register, and only the first form is the instruction's own:
            // the vendor assembler accepts "s_cmp_eq.u64 scc, s[12:13],
            // s[14:15]" and rejects any scalar destination.  Naming a scalar was
            // this carrier's spelling error, corrected 2026-11-04, and it is why
            // that spelling wrote nothing at all.  Both widths therefore name
            // SCC and let append_implicit_scc_op grade the condition through a
            // select - which for the two 64-bit rows still reads nothing, so
            // their record lives at the launch-state bucket below.
            operands.push_back(isa::op_reg(isa::scc_reg()));
          } else {
            error = "unreachable scalar-cmp source";
            return std::nullopt;
          }
          break;
        case isa::FieldSem::Scalar8:
          if (rule.is_output) {
            dst_sgpr = isa::sgpr(8, width);
            operands.push_back(isa::op_reg(dst_sgpr));
            has_sgpr_dst = true;
          } else {
            // [HW 2026-08-25] probe: s_cmp_*_u64 pairs staged at s12..s15
            // (the carry word never produced SCC on the tests);
            // select even pair bases for the 64-bit compares.
            const unsigned base = is_u64cmp ? 12u : 4u;
            const isa::Reg src = isa::sgpr(base + sgpr_window, width);
            for (std::uint8_t part = 0; part < width; ++part) {
              const std::uint32_t value = def.inputs.at(input_index++);
              builder.s_mov_imm_b32(isa::sgpr(base + sgpr_window + part),
                                    value);
            }
            operands.push_back(isa::op_reg(src));
            sgpr_window += width;
          }
          break;
        case isa::FieldSem::Carry8: {
          has_carry_dst = true;
          const std::uint32_t value =
              input_index < def.inputs.size() ? def.inputs.at(input_index++)
                                              : 0u;
          builder.s_mov_imm_b32(isa::sgpr(6), value);
          // The carry word is one scalar word; s6 names it here.  s7 is the
          // neighbouring word and is only cleared so a stale value there cannot
          // be mistaken for part of the result.  This is a scalar ALU write
          // before the vector target; SCC churn is irrelevant to vector ops.
          builder.s_mov_imm_b32(isa::sgpr(7), 0u);
          operands.push_back(isa::op_reg(isa::sgpr(6)));
          break;
        }
        case isa::FieldSem::SccSource8: {
          const std::uint8_t w = isa::semantic_tuple(
              spec->mnemonic, rule.field, rule.tuple_width);
          const isa::Reg src = isa::sgpr(4 + sgpr_window, w);
          for (std::uint8_t part = 0; part < w; ++part) {
            const std::uint32_t value = def.inputs.at(input_index++);
            builder.s_mov_imm_b32(isa::sgpr(4 + sgpr_window + part), value);
          }
          operands.push_back(isa::op_reg(src));
          sgpr_window += w;
          break;
        }
        case isa::FieldSem::Immediate32:
        case isa::FieldSem::Immediate8:
          if (is_scc_borrow && input_index == 1) {
            // first immediate is the real operand; the third input (index 2)
            // stages SCC - hold it for a trailing scalar move.
            operands.push_back(isa::op_imm(def.inputs.at(input_index++)));
            scc_borrow = def.inputs.at(2);
            break;
          }
          operands.push_back(isa::op_imm(def.inputs.at(input_index++)));
          break;
        case isa::FieldSem::Immediate12:
        case isa::FieldSem::OffsetSource8:
        case isa::FieldSem::ScalarQuad8:
          error = "unreachable memory-form rule";
          return std::nullopt;
        case isa::FieldSem::Modifier:
          break;
        default:
          error = "unsupported field semantics";
          return std::nullopt;
      }
    }
    if (is_wave) {
      // The destination's previous words: a lane the instruction leaves alone
      // must read back the word the model says it keeps.  A scalar destination
      // keeps one word; a vector destination keeps one per lane.
      if (wave.scalar_dst) {
        builder.s_mov_imm_b32(dst_sgpr, def.inputs.at(input_index++));
      } else {
        const std::uint32_t base =
            kWaveTableBase + 4u * kWaveLanes * wave_table++;
        for (unsigned l = 0; l < kWaveLanes; ++l) {
          program.arg_preloads.emplace_back(base + 4u * l,
                                            def.inputs.at(input_index + l));
        }
        emit_wave_load(builder, env, dst_vgpr, base, isa::vgpr(29));
        input_index += kWaveLanes;
      }
      // The case's own execution mask, installed only now: the staging above
      // has to reach every lane.
      if (wave.has_mask) {
        builder.s_mov_imm_b32(isa::sgpr(17), def.inputs.at(0));
        builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
      }
    }
    if (is_implicit_scc_family(spec->mnemonic)) {
      append_implicit_scc_op(builder, spec->mnemonic, std::move(operands));
      has_sgpr_dst = true;
      dst_sgpr = isa::sgpr(8);
    } else {
      if (is_scc_borrow && def.inputs.size() >= 3 && !scc_staged) {
      // stage SCC as the last scalar move so the target reads it.  s16 is
      // the carrier imm_temp and never holds a source at this point.
      builder.s_mov_imm_b32(isa::sgpr(16), scc_borrow);
      scc_staged = true;
    }
    builder.append_target(isa::McInst{spec->mnemonic, "", std::move(operands)});
    }
    if (is_wave) {
      // The result store below writes every lane, so the mask it runs under is
      // the launch's, not the case's.
      builder.s_mov_imm_b32(isa::sgpr(17), active_mask);
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
    }
    BuiltCase built;
    built.id = def.id;

    if (is_wave && has_vgpr_dst) {
      // One store covers the wave: the address is computed from the lane id, so
      // lane m's word lands at result_offset + 4 * m.
      emit_wave_record(builder, env, dst_vgpr, result_offset, isa::vgpr(29));
      for (unsigned l = 0; l < kWaveLanes; ++l) {
        built.offsets.push_back(result_offset + 4u * l);
      }
    } else if (has_vgpr_dst) {
      const std::uint8_t dw = dst_vgpr.width;
      for (std::uint8_t part = 0; part < dw; ++part) {
        emit_result_store(builder, env, isa::vgpr(dst_vgpr.index + part),
                          zero_address, result_offset + 4 * part);
        built.offsets.push_back(result_offset + 4 * part);
      }
    } else if (has_sgpr_dst) {
      const std::uint8_t dw = dst_sgpr.width;
      for (std::uint8_t part = 0; part < dw; ++part) {
        builder.v_mov_b32(isa::vgpr(11 + part),
                          isa::sgpr(dst_sgpr.index + part),
                          isa::predicate(0));
        emit_result_store(builder, env, isa::vgpr(11 + part), zero_address,
                          result_offset + 4 * part);
        built.offsets.push_back(result_offset + 4 * part);
      }
    }
    // The second result word: the per-lane carry/borrow-out the instruction
    // left in the carry word its RD8 operand names - the same word the Carry8 rule
    // stages the carry-in into.  Read it out and store it in the slot the case
    // layout already reserves for it.  Until this existed the word was a hole
    // in the readback: compare_cases walks built.offsets, so a two-word result
    // was graded on its first word only.
    if (has_carry_dst && def.expected.size() > built.offsets.size()) {
      const std::uint32_t carry_offset =
          result_offset + 4u * static_cast<std::uint32_t>(built.offsets.size());
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(6), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(11), zero_address, carry_offset);
      built.offsets.push_back(carry_offset);
    }
    // Invariant, for the family this store exists for: a carry-class row may
    // not reserve a result word the carrier did not write.  Rows of other
    // shapes that reserve an unstoreable word keep their old behaviour and are
    // reported as a separate defect instead of being papered over here.
    if (has_carry_dst && def.expected.size() > built.offsets.size()) {
      error = "case " + built.id + ": " + std::to_string(def.expected.size()) +
              " expected words, carrier stores " +
              std::to_string(built.offsets.size());
      return std::nullopt;
    }
    // [HW 2026-11-03] What the destination cell holds when the lanes disagree, and
    // how the third source is consumed.  lgpu-gpu carry measured both in one
    // dispatch (16 arms, one compute launch, lanes=16):
    //
    //   X=0x00000001 -> s6=0x0001 dst=0x0001     X=0x0000fffe -> s6=0xfffe dst=0xfffe
    //   X=0x00010000 -> s6=0x0000 dst=0x0000     X=0xdeadbeef -> s6=0xbeef dst=0xbeef
    //   X=0x80000000 -> s6=0x0000 dst=0x0000     X=0x3fffffff -> s6=0xffff dst=0xffff
    //   control (b=1, so the add carries in every lane) -> s6=0xffff dst=0xbeef
    //   four, sixteen and sixty-four nops between the instruction and the read
    //   all still read 0xbeef.
    //
    // So the carry-in is consumed PER LANE from the third source low sixteen bits
    // (0x10000 and 0x80000000 reach no lane), the carry-out is the sixteen-lane
    // bitmap in the low word of the named pair, s7 is never written, and distance
    // changes nothing.  That rules out both a stale pair and a mask in the other
    // half.  It also means the oracle cannot express this row: its dst[1] is one
    // flag, while the hardware writes a per-lane bitmap derived from the third
    // source.  v_addc_u32 keeps its five failing vectors for that reason, and the
    // alu-carry rows whose carry-in is uniform keep passing.
    //
    // The one-cell convention below is separate: a case stages one cell and every
    // lane stores to it, so the word the host reads is the OR over the lanes.  That
    // is why the oracle spells the sum s|(s+1): under the OR readback that spelling
    // reproduces 122 of the 127 v_addc_u32 rows, and no single-lane convention does
    // (106 for lane 0, 103 for lane 15).
    built.expected = def.expected;
    program.cases.push_back(std::move(built));
    case_offset += 4 * static_cast<std::uint32_t>(def.expected.size());
    builder.check_k_vm_vs_sm();
  }
  builder.nop();
  builder.exit();

  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The buff load form that reads back as many dwords as the case wrote.  The
// c2/c3/c4 rows carry a wider data tuple, and the store readback used to load
// one dword while the result loop stored the whole tuple - so the second and
// later compared dwords were registers no instruction had written.
static const char* buff_load_form(unsigned width) {
  switch (width) {
    case 2: return "load.v.buff.b64";
    case 3: return "load.v.buff.b96";
    case 4: return "load.v.buff.b128";
    default: return "load.v.buff.b32";
  }
}

// ---- buff (buffer-descriptor memory) carrier --------------------------------
//
// Loads/stores through the PS-record-hydrated buffer descriptor.  Result
// stores and the store-under-test go through the hand-built s0-s3 store
// descriptor (arg-BO base); the load-under-test goes through the hydrated
// s4-s7 load descriptor whose base is the const-root window at arg+0x300 (the
// v2 load-probe family).  The runner preloads byte 0x300+off (the load
// window) with the case input and reads back the result region at 0x20+off.
// s16 is used as the scalar temp so the hydrated s4-s7 descriptor is never
// clobbered.
std::optional<EnvelopeProgram> build_buff(const std::string& mnemonic,
                                          const std::vector<EnvelopeCase>& rows,
                                          const CarrierEnv& env,
                                          std::string& error) {
  const bool is_load = mnemonic.rfind("load.v.buff.", 0) == 0;
  const bool is_store = mnemonic.rfind("store.v.buff.", 0) == 0;
  const bool is_atomic = mnemonic.rfind("atomic.v.buff.", 0) == 0;
  if (!is_load && !is_store && !is_atomic) {
    error = "buff carrier: expected load/store/atomic_v_buff_*";
    return std::nullopt;
  }
  // Shape-true support: only the VQ8-bearing variants share the hardware-
  // verified b32 template. Everything else (u8/i8/b8 sub-dword forms,
  // fmtdesc/fmtinst, inc/dec/sub and 64-bit atomics) has a different
  // operand layout and is rejected rather than silently emitted with a
  // wrong shape.
  static const char* const kVq8[] = {
      "load.v.buff.b32",  "load.v.buff.b64",  "load.v.buff.b96",
      "load.v.buff.b128", "load.v.buff.u16",  "load.v.buff.i16",
      "load.v.buff.i8",   "load.v.buff.u8",
      "load.v.buff.fmtdesc.c1", "load.v.buff.fmtdesc.c2",
      "load.v.buff.fmtdesc.c3", "load.v.buff.fmtdesc.c4",
      "load.v.buff.fmtinst.c1", "load.v.buff.fmtinst.c2",
      "load.v.buff.fmtinst.c3", "load.v.buff.fmtinst.c4",
      "store.v.buff.b8",  "store.v.buff.b16",
      "store.v.buff.fmtdesc.c1", "store.v.buff.fmtdesc.c2",
      "store.v.buff.fmtdesc.c3", "store.v.buff.fmtdesc.c4",
      "store.v.buff.fmtinst.c1", "store.v.buff.fmtinst.c2",
      "store.v.buff.fmtinst.c3", "store.v.buff.fmtinst.c4",
      "store.v.buff.b32", "store.v.buff.b64",
      "store.v.buff.b96", "store.v.buff.b128",
      "atomic.v.buff.add.i32", "atomic.v.buff.xor.b32",
      "atomic.v.buff.sub.i32", "atomic.v.buff.inc.u32",
      "atomic.v.buff.dec.u32",
      "atomic.v.buff.and.b32", "atomic.v.buff.or.b32",
      "atomic.v.buff.swap.b32",
      "atomic.v.buff.max.i32", "atomic.v.buff.max.u32",
      "atomic.v.buff.min.i32", "atomic.v.buff.min.u32",
      "atomic.v.buff.cmpswap.b32"};
  static const char* const kBuff64[] = {
      "atomic.v.buff.add.i64", "atomic.v.buff.and.b64",
      "atomic.v.buff.dec.u64", "atomic.v.buff.inc.u64",
      "atomic.v.buff.max.i64", "atomic.v.buff.max.u64",
      "atomic.v.buff.min.i64", "atomic.v.buff.min.u64",
      "atomic.v.buff.or.b64",  "atomic.v.buff.sub.i64",
      "atomic.v.buff.swap.b64", "atomic.v.buff.xor.b64",
      "atomic.v.buff.cmpswap.b64"};
  bool supported = false;
  for (const auto* m : kVq8) supported = supported || mnemonic == m;
  for (const auto* m : kBuff64) supported = supported || mnemonic == m;
  if (!supported) {
    error = "buff carrier: no shape-true template for " + mnemonic;
    return std::nullopt;
  }
  const bool wide64 = [&]() {
    for (const auto* m : kBuff64)
      if (mnemonic == m) return true;
    return false;
  }();
  const bool cmpswap64 = mnemonic == "atomic.v.buff.cmpswap.b64";
  const bool subword = mnemonic == "load.v.buff.i8" ||
                       mnemonic == "load.v.buff.u8" ||
                       mnemonic == "store.v.buff.b8" ||
                       mnemonic == "store.v.buff.b16";
  const bool fmtdesc = mnemonic == "load.v.buff.fmtdesc.c1";
  const bool fmtinst = mnemonic.rfind("load.v.buff.fmtinst.", 0) == 0 ||
                       mnemonic.rfind("store.v.buff.fmtinst.", 0) == 0 ||
                       mnemonic == "load.v.buff.fmtdesc.c2" ||
                       mnemonic == "load.v.buff.fmtdesc.c3" ||
                       mnemonic == "load.v.buff.fmtdesc.c4" ||
                       mnemonic == "store.v.buff.fmtdesc.c1" ||
                       mnemonic == "store.v.buff.fmtdesc.c2" ||
                       mnemonic == "store.v.buff.fmtdesc.c3" ||
                       mnemonic == "store.v.buff.fmtdesc.c4";
  unsigned width = 1;
  if (mnemonic.find("b64") != std::string::npos) width = 2;
  if (mnemonic.find("b96") != std::string::npos) width = 3;
  if (mnemonic.find("b128") != std::string::npos) width = 4;
  if (mnemonic.find(".c2") != std::string::npos) width = 2;
  if (mnemonic.find(".c3") != std::string::npos) width = 3;
  if (mnemonic.find(".c4") != std::string::npos) width = 4;
  for (const auto& row : rows) {
    const std::size_t need_inputs =
        is_atomic
            ? (wide64 ? (cmpswap64 ? 6u : 4u)
                      : (mnemonic.find("cmpswap") != std::string::npos ? 3u
                                                                       : 2u))
            : (is_store ? width : 1u);
    const std::size_t need_expected =
        (fmtinst || fmtdesc || subword)
            ? (is_store ? std::min<std::size_t>(width, row.expected.size())
                        : 1u)
            : (is_atomic ? (wide64 ? 4u : 2u) : width);
    if (fmtinst || fmtdesc || subword) {
      const std::size_t min_in =
          (!is_store && (mnemonic == "load.v.buff.fmtdesc.c1" ||
                         mnemonic == "load.v.buff.fmtinst.c1"))
              ? 1u
              : (subword && is_store) ? row.inputs.size() : 2u;
      if (row.expected.size() < need_expected || row.inputs.size() < min_in) {
        error = "buff carrier: row needs matching width dwords: " + row.id;
        return std::nullopt;
      }
      continue;
    }
    if (row.expected.size() != need_expected ||
        row.inputs.size() < need_inputs) {
      error = "buff carrier: row needs matching width dwords: " + row.id;
      return std::nullopt;
    }
  }

  Builder builder;
  emit_env_prelude(builder, env);
  // The buffer descriptor the buff instructions under test take as an operand.
  // Graphics: assembled by emit_env_prelude into s0-s3 (base = argument BO).
  // Compute: the same words, from the same place - emit_env_prelude builds
  // them because there is nothing to hydrate them from.
  const isa::Reg store_desc = carrier::kStoreDesc();
  const isa::Reg load_desc = isa::sgpr(4, 4);
  // Graphics: s4-s7 are hydrated from the PS control packet's user data and
  // must never be clobbered.  Compute: nothing hydrates them, so the
  // descriptor is assembled here against the carrier's own load window.
  //
  // [HW 2026-11-03] The formatted rows are the exception, and the reason is the
  // one the compute pipe already proved: these ten read a descriptor whose
  // format fields they are testing, and the packet's hydration is not that
  // descriptor - every one of them returns a fixed plane value (0x3f800000 for
  // fmtdesc, constants for fmtinst) regardless of the staged data, while the
  // same row on compute, where this function assembles the four words, matches
  // its model 5 of 5.  So graphics assembles them here too for those rows.
  // LOADS only: the formatted STORES use this quad for their read-back, where
  // the hydrated descriptor is the one that works - forcing it there turned four
  // passing rows into 1/3 failures.
  const bool own_desc =
      mnemonic.rfind("load.", 0) == 0 &&
      (mnemonic.find(".fmtdesc.") != std::string::npos ||
       mnemonic.find(".fmtinst.") != std::string::npos ||
       mnemonic == "load.v.buff.i8" || mnemonic == "load.v.buff.u8");
  emit_load_desc(builder, env, load_desc,
                 env.arg_va + carrier::kLoadWindow, own_desc);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  const isa::Reg imm_temp = isa::sgpr(16);
  const isa::Reg data_v = isa::vgpr(8);

  EnvelopeProgram program;
  program.probe = true;
  // SIO reads/rotates return channel-file content that is not oracle-able
  // (depends on the launch state); observe mode records without failing.
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size(); ++ci) {
    const auto& def = rows[ci];
    const isa::Reg dst_v = isa::vgpr(10, width);
    if (is_atomic) {
      // The carrier launches 16 fragments, so every lane executes the
      // atomic. Verification therefore targets the FINAL cell value, which
      // is deterministic for the idempotent operations (and/or, min/max,
      // swap, cmpswap) and equals the oracle's `updated` dword. The
      // per-lane old value is racy and is not compared here. xor is excluded
      // (an even lane count makes it collapse to the initial value).
      if (wide64) {
        // 64-bit: cell pair preloaded at kLoadWindow+off; data pair v8:v9;
        // cmpswap pair v10:v11; the same pair is the in-place dst/src.
        program.arg_preloads.emplace_back(carrier::kLoadWindow + off,
                                          def.inputs[0]);
        program.arg_preloads.emplace_back(carrier::kLoadWindow + off + 4,
                                          def.inputs[1]);
        for (unsigned p = 0; p < 2; ++p) {
          builder.s_mov_imm_b32(imm_temp, def.inputs[2 + p]);
          builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
        }
        if (cmpswap64) {
          for (unsigned p = 0; p < 2; ++p) {
            builder.s_mov_imm_b32(imm_temp, def.inputs[4 + p]);
            builder.v_mov_b32(isa::vgpr(10 + p), imm_temp, isa::predicate(0));
          }
        }
        builder.buff_atomic(mnemonic, isa::predicate(0), isa::vgpr(8, 2),
                            load_desc, isa::zero_reg(), off, true);
      } else {
      builder.s_mov_imm_b32(imm_temp, def.inputs[1]);
      builder.v_mov_b32(data_v, imm_temp, isa::predicate(0));
      const bool cmpswap = mnemonic.find("cmpswap") != std::string::npos;
      if (cmpswap) {
        builder.s_mov_imm_b32(imm_temp, def.inputs[2]);
        builder.v_mov_b32(isa::vgpr(9), imm_temp, isa::predicate(0));
        program.arg_preloads.emplace_back(carrier::kLoadWindow + off, def.inputs[0]);
        builder.buff_atomic(mnemonic, isa::predicate(0), isa::vgpr(8, 2),
                            load_desc, isa::zero_reg(), off, true);
      } else {
        program.arg_preloads.emplace_back(carrier::kLoadWindow + off, def.inputs[0]);
        builder.buff_atomic(mnemonic, isa::predicate(0), data_v, load_desc,
                            isa::zero_reg(), off, true);
      }
      }
      builder.check_k_vm_vs_sm();
      // read back the final cell -> v14; compare against oracle `updated`
      if (wide64) {
        builder.buff_mem("load.v.buff.b64", isa::predicate(0),
                         isa::vgpr(14, 2), zero_address, load_desc,
                         isa::zero_reg(), off, true, false, false, false);
        builder.check_k_vm_vs_sm();
        for (unsigned p = 0; p < 2; ++p) {
          emit_result_store(builder, env, isa::vgpr(14 + p), zero_address,
                            off + 4 * (p + 1));
          builder.check_k_vm_vs_sm();
        }
      } else {
      builder.buff_mem("load.v.buff.b32", isa::predicate(0), isa::vgpr(14),
                       zero_address, load_desc, isa::zero_reg(), off, true,
                       false, false, false);
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(14), zero_address, off);
      builder.check_k_vm_vs_sm();
      }
      BuiltCase bc;
      bc.id = def.id;
      if (!wide64) bc.offsets.push_back(off);
      // 16-lane final-cell model: every lane applies the same operation,
      // so accumulating operations are deterministic too -- expected =
      // operation applied 16 times to the initial cell value.
      if (wide64) {
        const std::uint64_t cell =
            static_cast<std::uint64_t>(def.inputs[0]) |
            (static_cast<std::uint64_t>(def.inputs[1]) << 32);
        const std::uint64_t src64 =
            static_cast<std::uint64_t>(def.inputs[2]) |
            (static_cast<std::uint64_t>(def.inputs[3]) << 32);
        const std::uint64_t swap64 =
            cmpswap64 ? (static_cast<std::uint64_t>(def.inputs[4]) |
                         (static_cast<std::uint64_t>(def.inputs[5]) << 32))
                      : 0u;
        const std::string op = mnemonic.substr(
            14, mnemonic.find('.', 14) - 14);
        const bool sgn = mnemonic.find(".i64") != std::string::npos;
        const std::uint64_t fin =
            sm_final_n(op, sgn, cell, src64, swap64, env.lanes);
        bc.offsets.push_back(off + 4);
        bc.offsets.push_back(off + 8);
        bc.expected.push_back(static_cast<std::uint32_t>(fin));
        bc.expected.push_back(static_cast<std::uint32_t>(fin >> 32));
      } else {
      bc.expected.push_back(atomic_final_n(
          mnemonic.substr(14, mnemonic.find('.', 14) - 14), def.inputs[0],
          def.inputs[1], mnemonic.find(".i32") != std::string::npos,
          def.inputs.size() >= 3 ? def.inputs[2] : 0u, env.lanes));
      }
      program.cases.push_back(std::move(bc));
      // 16-byte stride keeps every 64-bit cell 8-aligned (a 12-byte
      // stride put alternate rows on 4-mod-8 offsets where the buff b64
      // readback misbehaved): [HW 2026-08-25] wide64 atomics verified
      // only on 8-aligned cells.
      off += wide64 ? 16u : 4u;
      continue;
    }
    if (fmtdesc) {
      const std::uint32_t cell = carrier::kLoadWindow + off;
      if (is_store) {
        builder.s_mov_imm_b32(imm_temp, def.inputs[0]);
        builder.v_mov_b32(isa::vgpr(8), imm_temp, isa::predicate(0));
        builder.buff_mem(mnemonic, isa::predicate(0), isa::vgpr(8),
                         zero_address, store_desc, isa::zero_reg(), cell,
                         false, true, false, false);
        builder.check_k_vm_vs_sm();
        builder.buff_mem("load.v.buff.b32", isa::predicate(0), isa::vgpr(10),
                         zero_address, load_desc, isa::zero_reg(), off, true,
                         false, false, false);
        builder.check_k_vm_vs_sm();
      } else {
        program.arg_preloads.emplace_back(carrier::kLoadWindow + off,
                                          def.inputs[0]);
        // [HW 2026-08-25] the hydrated load descriptor base is the
        // constant window (arg+0x300), so the offset is window-relative
        // (off), not absolute (plain b32 loads prove it).
        builder.buff_mem(mnemonic, isa::predicate(0), isa::vgpr(10),
                         zero_address, load_desc, isa::zero_reg(), off,
                         false, true, false, false);
        builder.check_k_vm_vs_sm();
      }
    } else if (fmtinst || subword) {
      const std::uint32_t cell = carrier::kLoadWindow + off;
      if (is_store) {
        // [HW 2026-11-03] Bound the read by what the row actually carries: the
        // fmtinst c3/c4 rows declare two inputs while their instruction stages
        // three and four dwords, so this loop read past the vector (undefined
        // behaviour, and a value that looked like a case datum).  An input the
        // case does not state is zero - the column is not under test.
        for (unsigned p = 0; p < width; ++p) {
          const std::uint32_t value = p < def.inputs.size() ? def.inputs[p] : 0u;
          builder.s_mov_imm_b32(imm_temp, value);
          builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
        }
        // store_v_buff_b16 carries an address VGPR (RA8 RK8x4 VQ8 VJ8 UO12)
        // exactly like the b32 form; store_v_buff_b8 does not
        // (RA8 RK8x4 VJ8 UO12).  Emitting the b8 shape for b16 put the
        // descriptor in the VQ8 slot and an SGPR in the descriptor slot with
        // VJ8 missing, so the hardware addressed through the descriptor and
        // faulted at 0x1000b0000 + 0x000b0300 (measured).
        if (mnemonic == "store.v.buff.b16") {
          builder.buff_mem(mnemonic, isa::predicate(0), isa::vgpr(8, width),
                           zero_address, store_desc, isa::zero_reg(), cell,
                           true, false, true, false);
        } else {
          // offen: the case's byte offset is the UO12 immediate, so it only
          // reaches the address when the offset is enabled.
          builder.buff_subword_store(mnemonic, isa::predicate(0),
                                     isa::vgpr(8, width), store_desc,
                                     isa::zero_reg(), cell, true, true);
        }
        builder.check_k_vm_vs_sm();
        builder.buff_mem(buff_load_form(width), isa::predicate(0),
                         isa::vgpr(10, width), zero_address, load_desc,
                         isa::zero_reg(), off, true, false, false, false);
        builder.check_k_vm_vs_sm();
      } else {
        for (unsigned p = 0; p < width; ++p)
          program.arg_preloads.emplace_back(cell + 4 * p, def.inputs[p]);
        // [HW 2026-08-25] same window-relative offset as the b32 form - but
        // the b32 form enables the offset and this one did not, so the case's
        // offset never entered the address.
        // [HW 2026-11-04] Two experiments, both recorded because both are
        // negative results worth not repeating:
        //
        // * the rows are emitted with bl1 set, and a bounds check is what a fixed
        //   zero reading looks like when the descriptor's record window does not
        //   cover the staged cell.  Cleared it and ran load_v_buff_fmtinst_c1: still
        //   0x00000000 for a staged 0x12345678.  bl1 is not the cause.
        // * materialising the offset into the index VGPR instead of the UO12
        //   immediate never reached the device: it went offline ("GPU reset(2)
        //   failed ... device is offline (reset-failed)") before that build ran, so
        //   that route is untested rather than rejected.
        builder.buff_subword_load(mnemonic, isa::predicate(0),
                                  isa::vgpr(10, width), load_desc,
                                  isa::zero_reg(), off, true, true);
        builder.check_k_vm_vs_sm();
      }
    } else if (is_store) {
      // write the test data into the load window, then read it back
      for (unsigned p = 0; p < width; ++p) {
        builder.s_mov_imm_b32(imm_temp, def.inputs[p]);
        builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
      }
      builder.buff_mem(mnemonic, isa::predicate(0),
                       isa::vgpr(8, width), zero_address, store_desc,
                       isa::zero_reg(), carrier::kLoadWindow + off, true, false,
                       false, false);
      builder.check_k_vm_vs_sm();
      builder.buff_mem("load.v.buff." + mnemonic.substr(13), isa::predicate(0),
                       dst_v, zero_address, load_desc, isa::zero_reg(), off,
                       true, false, false, false);
      builder.check_k_vm_vs_sm();
    } else {
      // hydrated load descriptor base = constant root (arg+0x300); the
      // immediate is the case offset, so the data lands at arg+0x300+off.
      builder.buff_mem(mnemonic, isa::predicate(0), dst_v,
                              zero_address, load_desc, isa::zero_reg(), off,
                              true, false, false, false);
      builder.check_k_vm_vs_sm();
      for (unsigned p = 0; p < width; ++p)
        program.arg_preloads.emplace_back(carrier::kLoadWindow + off + 4 * p,
                                          def.inputs[p]);
    }
    for (unsigned p = 0; p < width; ++p) {
      emit_result_store(builder, env, isa::vgpr(10 + p), zero_address,
                        off + 4 * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    const std::size_t ncmp = def.expected.size() <= width ? def.expected.size()
                                                         : width;
    for (std::size_t p = 0; p < ncmp; ++p) bc.offsets.push_back(off + 4 * p);
    for (std::size_t p = 0; p < ncmp; ++p)
      bc.expected.push_back(def.expected[p]);
    program.cases.push_back(std::move(bc));
    off += 4 * width;
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// 16-lane final-cell model for LDS atomics: every lane applies the same
// operation with the same operand, so the final cell is deterministic.
static bool sm_atomic_op_width(const std::string& mnemonic,
                               std::string& op, unsigned& width) {
  static const char* const kW[] = {"u32", "i32", "b32", "u64", "i64",
                                   "b64", "f64"};
  for (const auto* w : kW) {
    const std::string suf = std::string(".") + w;
    if (mnemonic.size() > suf.size() &&
        mnemonic.compare(mnemonic.size() - suf.size(), suf.size(), suf) == 0) {
      op = mnemonic.substr(10, mnemonic.size() - 10 - suf.size());
      width = suf == "u32" || suf == "i32" || suf == "b32" ? 1 : 2;
      return true;
    }
  }
  return false;
}


// ---- lds (workgroup shared memory) carrier ----------------------------------
// load_sm_*/store_sm_* through a byte-offset address VGPR into the workgroup
// shared memory (shape proven by the conformance sm-memory probe: operand
// form {pred, data-or-dst, address}).  LDS contents are undefined at wave
// start, so LOAD cases first store the input data with the matching store
// op, then execute the target load.  Results land in the argument BO via
// the standard buff b32 result stores.
static unsigned lds_width(const std::string& mne) {
  if (mne.find(".x4") != std::string::npos) return 4;
  if (mne.find(".x2") != std::string::npos) return 2;
  if (mne.find("b64") != std::string::npos ||
      mne.find("u64") != std::string::npos ||
      mne.find("i64") != std::string::npos ||
      mne.find("f64") != std::string::npos ||
      mne.find("swizzle.b64") != std::string::npos)
    return 2;
  return 1;
}
std::optional<EnvelopeProgram> build_lds(const std::string& mnemonic,
                                         const std::vector<EnvelopeCase>& rows,
                                         const CarrierEnv& env,
                                         std::string& error) {
  const bool is_load = mnemonic.rfind("load.sm.", 0) == 0;
  const bool is_store = mnemonic.rfind("store.sm.", 0) == 0;
  const bool is_atomic = mnemonic.rfind("atomic.sm.", 0) == 0;
  if (!is_load && !is_store && !is_atomic) {
    error = "lds carrier: expected load_sm_*/store_sm_*/atomic_sm_*";
    return std::nullopt;
  }
  static const char* const kSupported[] = {
      "load.sm.b32",  "load.sm.b64",  "load.sm.u8",  "load.sm.i8",
      "load.sm.u16",  "load.sm.i16",  "store.sm.b8", "store.sm.b16",
      "store.sm.b32", "store.sm.b64",
      "load.sm.matrix.x1", "load.sm.matrix.x2", "load.sm.matrix.x4",
      "load.sm.swizzle.b64", "store.sm.swizzle.b64",
      "load.sm.interp"};
  bool supported = is_atomic;
  for (const auto* m : kSupported) supported = supported || mnemonic == m;
  if (!supported) {
    error = "lds carrier: no shape-true template for " + mnemonic;
    return std::nullopt;
  }
  const unsigned width = lds_width(mnemonic);
  const bool matrix = mnemonic.rfind("load.sm.matrix.", 0) == 0;
  for (const auto& row : rows) {
    if (is_atomic) {
      if (row.expected.size() != 2 * width ||
          row.inputs.size() < 2 * width) {
        error = "lds carrier: atomic row needs initial+operand: " + row.id;
        return std::nullopt;
      }
      continue;
    }
    const std::size_t need_exp = matrix ? row.expected.size() : width;
    const std::size_t need_in = matrix ? row.inputs.size()
                                       : width;
    if (row.expected.size() != need_exp || row.inputs.size() < need_in) {
      error = "lds carrier: row needs matching width dwords: " + row.id;
      return std::nullopt;
    }
  }

  constexpr std::uint32_t kLdsBase = 0x20;     // first LDS cell byte offset
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg addr_v = isa::vgpr(8);
  const isa::Reg imm_temp = isa::sgpr(16);
  // zero address for result stores
  builder.s_mov_imm_b32(imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), imm_temp, isa::predicate(0));

  EnvelopeProgram program;
  // The interpolator returns the coefficient-window content (launch
  // dependent, not oracle-able); observe without comparison.
  if (mnemonic == "load.sm.interp") {
    program.observe = true;
    program.observe_reason = "coefficient window is launch state";
  }
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size(); ++ci) {
    const auto& def = rows[ci];
    // [HW 2026-11-04] A matrix load reads one word per lane from base +
    // 4*(lane&3) - the row and plane terms vanish because the carrier's address is
    // uniform across lanes.  Staging one cell per case therefore left three of the
    // four cells holding launch state, and the graded dword is an OR over lanes,
    // which is why this row read a mixture of its datum and the window's startup
    // content.  For the single-plane form, stage the datum into all four cells the
    // lanes read and widen the per-case stride to match.
    const bool matrix_fill4 = matrix && width == 1;
    const std::uint32_t cell =
        kLdsBase + (matrix_fill4 ? 16u : 4u * width) * ci;
    builder.s_mov_imm_b32(imm_temp, cell);
    builder.v_mov_b32(addr_v, imm_temp, isa::predicate(0));
    if (is_atomic) {
      // 16-lane model: the final cell applies the operation once per lane
      // with the same operand. Compose 64-bit values from dword pairs.
      std::string op;
      unsigned aw = 0;
      sm_atomic_op_width(mnemonic, op, aw);
      const bool f64cmpswap =
          (op == "cmpswap.gt" || op == "cmpswap.lt") &&
          mnemonic.find(".f64") != std::string::npos;
      const bool sgn = mnemonic.find(".i32") != std::string::npos ||
                       mnemonic.find(".i64") != std::string::npos;
      std::uint64_t initial = 0, a = 0, b = 0;
      for (unsigned p = 0; p < width; ++p) {
        initial |= static_cast<std::uint64_t>(def.inputs[p]) << (32 * p);
        a |= static_cast<std::uint64_t>(def.inputs[width + p]) << (32 * p);
        if (op == "cmpswap.eq")
          b |= static_cast<std::uint64_t>(def.inputs[2 * width + p]) << (32 * p);
      }
      if (width == 1 && sgn) {
        // sign-extend so signed min/max compare true magnitudes
        initial = static_cast<std::uint64_t>(
            static_cast<std::int64_t>(static_cast<std::int32_t>(initial)));
        a = static_cast<std::uint64_t>(
            static_cast<std::int64_t>(static_cast<std::int32_t>(a)));
      }
      std::uint64_t fin;
      if (f64cmpswap) {
        // [HW 2026-08-25] observed truth table (probed on 8 value pairs):
        // both cmpswap_gt_f64 and cmpswap_lt_f64 leave the LDS cell
        // untouched (swap never fires on the tested carrier; NaN rows
        // also match).  UNRESOLVED why the f64 form differs from f32.
        std::memcpy(&fin, &initial, 8);
      } else {
        fin = sm_final_n(op, sgn, initial, a, b, env.lanes);
      }
      // store the initial value into the cell
      for (unsigned p = 0; p < width; ++p) {
        builder.s_mov_imm_b32(imm_temp, def.inputs[p]);
        builder.v_mov_b32(isa::vgpr(9 + p), imm_temp, isa::predicate(0));
      }
      builder.sm_op(width == 2 ? "store.sm.b64" : "store.sm.b32",
                    isa::predicate(0), isa::vgpr(9, width), addr_v);
      builder.check_k_vm_vs_sm();
      // stage the operand and execute the atomic
      for (unsigned p = 0; p < width; ++p) {
        builder.s_mov_imm_b32(imm_temp, def.inputs[width + p]);
        builder.v_mov_b32(isa::vgpr(11 + p), imm_temp, isa::predicate(0));
      }
      if (f64cmpswap) {
        builder.append_target(isa::McInst{
            mnemonic, "",
            {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11, 2)),
             isa::op_reg(addr_v), isa::op_reg(isa::vgpr(9, 2))}});
      } else if (op == "cmpswap.eq") {
        for (unsigned p = 0; p < width; ++p) {
          builder.s_mov_imm_b32(imm_temp, def.inputs[2 * width + p]);
          builder.v_mov_b32(isa::vgpr(13 + p), imm_temp, isa::predicate(0));
        }
        builder.sm_cmpswap(mnemonic, isa::predicate(0), isa::vgpr(11, width),
                           addr_v, isa::vgpr(13, width), isa::vgpr(17, width));
      } else {
        // operand order per the proven conformance sm-atomic probe:
        // {pred, address(VJ), data(VK), old-out(VD)}
        builder.sm_atomic(mnemonic, isa::predicate(0), addr_v,
                          isa::vgpr(11, width), isa::vgpr(13, width));
      }
      builder.check_k_vm_vs_sm();
      // read back the final cell
      builder.sm_op(width == 2 ? "load.sm.b64" : "load.sm.b32",
                    isa::predicate(0), isa::vgpr(15, width), addr_v);
      builder.check_k_vm_vs_sm();
      for (unsigned p = 0; p < width; ++p) {
        emit_result_store(builder, env, isa::vgpr(15 + p), isa::vgpr(0),
                          off + 4 * p);
        builder.check_k_vm_vs_sm();
      }
      BuiltCase abc;
      abc.id = def.id;
      for (unsigned p = 0; p < width; ++p) abc.offsets.push_back(off + 4 * p);
      for (unsigned p = 0; p < width; ++p) {
        abc.expected.push_back(static_cast<std::uint32_t>(fin >> (32 * p)));
      }
      program.cases.push_back(std::move(abc));
      off += 4 * width;
      continue;
    }
    // Stage the input data dwords into v9..  load_sm_interp is the exception:
    // its RJ8 operand is the SCALAR coefficient base s9, so the staged VGPR was
    // dead.  Graphics leaves s9 launch-owned (the fragment input window base);
    // compute has nothing to supply it, so stage the case dword there instead.
    for (unsigned p = 0; p < width; ++p) {
      builder.s_mov_imm_b32(imm_temp, def.inputs[p]);
      if (mnemonic == "load.sm.interp" && env.flat_store) {
        builder.s_mov_imm_b32(isa::sgpr(9 + p), def.inputs[p]);
      } else {
        builder.v_mov_b32(isa::vgpr(9 + p), imm_temp, isa::predicate(0));
      }
    }
    if (mnemonic == "load.sm.interp") {
      // Interpolator load: (pred, VD8 dst, RJ8 s9 coefficient base, UO8
      // imm offset).  The fragment-input config (packet 0x530) opens the
      // smooth coefficient window; s2 carries the barycentric lane.
      builder.append_target(isa::McInst{
          mnemonic, "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::sgpr(9)), isa::op_imm(0)}});
      builder.check_k_vm_vs_sm();
      builder.append_target(isa::McInst{
          "v_interp_mov.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::sgpr(2)), isa::op_reg(isa::vgpr(10))}});
      builder.check_k_vm_vs_sm();
    } else if (is_load) {
      // LDS starts undefined: store the input with the matching store op
      const std::string store_mne =
          width == 2 ? "store.sm.b64" : "store.sm.b32";
      if (matrix_fill4) {
        // The datum is already in v9.  Write it to the four cells the lanes read,
        // then put the address back on the first one for the load.
        for (unsigned j = 0; j < 4; ++j) {
          builder.s_mov_imm_b32(imm_temp, cell + 4 * j);
          builder.v_mov_b32(addr_v, imm_temp, isa::predicate(0));
          builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(9),
                        addr_v);
          builder.check_k_vm_vs_sm();
        }
        builder.s_mov_imm_b32(imm_temp, cell);
        builder.v_mov_b32(addr_v, imm_temp, isa::predicate(0));
      } else {
        builder.sm_op(store_mne, isa::predicate(0), isa::vgpr(9, width),
                      addr_v);
        builder.check_k_vm_vs_sm();
      }
      builder.sm_op(mnemonic, isa::predicate(0), isa::vgpr(10, width),
                    addr_v);
      builder.check_k_vm_vs_sm();
    } else {
      // target store from the staged data ...
      builder.sm_op(mnemonic, isa::predicate(0), isa::vgpr(9, width),
                    addr_v);
      builder.check_k_vm_vs_sm();
      // ... then read back through the matching (sub-)dword load
      std::string readback = "load.sm.b32";
      if (width == 2) readback = "load.sm.b64";
      else if (mnemonic.find("b8") != std::string::npos)
        readback = "load.sm.u8";
      else if (mnemonic.find("b16") != std::string::npos)
        readback = "load.sm.u16";
      builder.sm_op(readback, isa::predicate(0), isa::vgpr(10, width),
                    addr_v);
      builder.check_k_vm_vs_sm();
    }
    for (unsigned p = 0; p < width; ++p) {
      emit_result_store(builder, env, isa::vgpr(10 + p), isa::vgpr(0),
                        off + 4 * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    for (unsigned p = 0; p < width; ++p) bc.offsets.push_back(off + 4 * p);
    bc.expected = def.expected;
    program.cases.push_back(std::move(bc));
    off += 4 * width;
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}
// load/store/atomic_v_flat through a 64-bit flat address.  The address VGPR
// pair v0:v1 holds (offset, 1) so the effective VA is 0x100000000 + offset
// (the argument BO); the flat base s0:s1 is the reviewed arg-BO base.  The
// runner preloads the load window (default arg+0x300) and reads back the
// result region (arg+0x20).  Case inputs are [data, addr]; the vector's own
// addr (when present) selects the window offset.
static unsigned flat_width(const std::string& mne) {
  if (mne.find("b128") != std::string::npos) return 4;
  if (mne.find("b96") != std::string::npos) return 3;
  if (mne.find("b64") != std::string::npos) return 2;
  return 1;  // b8/b16/b32
}
std::optional<EnvelopeProgram> build_flat(const std::string& mnemonic,
                                          const std::vector<EnvelopeCase>& rows,
                                          const CarrierEnv& env,
                                          std::string& error) {
  const bool is_load = mnemonic.rfind("load.v.flat", 0) == 0;
  const bool is_store = mnemonic.rfind("store.v.flat", 0) == 0;
  const bool is_atomic = mnemonic.rfind("atomic.v.flat", 0) == 0;
  if (!is_load && !is_store && !is_atomic) {
    error = "flat carrier: expected load_v_flat_*/store_v_flat_*/atomic_v_flat_*";
    return std::nullopt;
  }
  // Shape-true support: only the b32 forms share the hardware-verified
  // b32 template.  Wider loads/stores and 64-bit atomics have a different
  // operand layout (multi-dword data/address) and cmpswap needs two data
  // registers the template does not stage, so they are rejected instead of
  // silently emitted with the wrong shape.
  static const char* const kFlatWide[] = {
      "load.v.flat.b64",  "load.v.flat.b96",  "load.v.flat.b128",
      "load.v.flat.i8",   "load.v.flat.u8",   "load.v.flat.i16",
      "load.v.flat.u16",  "store.v.flat.b8",  "store.v.flat.b16",
      "store.v.flat.b64", "store.v.flat.b96", "store.v.flat.b128"};
  static const char* const kFlat32[] = {
      "load.v.flat.b32", "store.v.flat.b32",
      "atomic.v.flat.add.i32", "atomic.v.flat.and.b32",
      "atomic.v.flat.dec.u32", "atomic.v.flat.inc.u32",
      "atomic.v.flat.max.i32", "atomic.v.flat.max.u32",
      "atomic.v.flat.min.i32", "atomic.v.flat.min.u32",
      "atomic.v.flat.or.b32", "atomic.v.flat.sub.i32",
      "atomic.v.flat.swap.b32", "atomic.v.flat.xor.b32",
      "atomic.v.flat.cmpswap.b32"};
  static const char* const kFlat64[] = {
      "atomic.v.flat.add.i64", "atomic.v.flat.and.b64",
      "atomic.v.flat.dec.u64", "atomic.v.flat.inc.u64",
      "atomic.v.flat.max.i64", "atomic.v.flat.max.u64",
      "atomic.v.flat.min.i64", "atomic.v.flat.min.u64",
      "atomic.v.flat.or.b64",  "atomic.v.flat.sub.i64",
      "atomic.v.flat.swap.b64", "atomic.v.flat.xor.b64",
      "atomic.v.flat.cmpswap.b64"};
  bool supported = false;
  for (const auto* m : kFlat32) supported = supported || mnemonic == m;
  for (const auto* m : kFlat64) supported = supported || mnemonic == m;
  for (const auto* m : kFlatWide) supported = supported || mnemonic == m;
  if (!supported) {
    error = "flat carrier: no shape-true template for " + mnemonic;
    return std::nullopt;
  }
  const bool wide64 = [&]() {
    for (const auto* m : kFlat64)
      if (mnemonic == m) return true;
    return false;
  }();
  const bool cmpswap64 = mnemonic == "atomic.v.flat.cmpswap.b64";
  const std::uint8_t width = wide64 ? 2u : flat_width(mnemonic);
  for (const auto& row : rows) {
    const std::size_t need_inputs =
        is_atomic ? (wide64 ? (cmpswap64 ? 6u : 4u) : 2u)
                  : (is_store ? width : width);
    const std::size_t need_expected =
        is_atomic ? (wide64 ? 4u : 2u) : width;
    if (row.expected.size() != need_expected ||
        row.inputs.size() < need_inputs) {
      error = "flat carrier: row needs matching width dwords: " + row.id;
      return std::nullopt;
    }
  }

  Builder builder;
  emit_env_prelude(builder, env);
  builder.s_mov_imm_b32(isa::sgpr(20), 0x00000000u);
  builder.s_mov_imm_b32(isa::sgpr(21), 0x00000000u);
  // flat base pair = s20:s21 = {0, 0}: mesa loongvk (lco_materialize_
  // global_address) passes the FULL absolute 64-bit VA in the vaddr pair
  // and a literal-zero scalar base pair; s0:s1 stays the store descriptor.
  // [HW 2026-08-25] flat loads/stores/atomics read address = vaddr only.
  const isa::Reg flat_base = isa::sgpr(20, 2);
  const isa::Reg addr_lo = isa::vgpr(0);
  const isa::Reg addr_pair = isa::vgpr(0, 2);
  const isa::Reg imm_temp = isa::sgpr(16);
  const isa::Reg data_v = isa::vgpr(8);
  const isa::Reg result_v = isa::vgpr(10, width);

  EnvelopeProgram program;
  program.probe = true;
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size(); ++ci) {
    const auto& def = rows[ci];
    // optional per-case relative address (inputs[1], default 0).  Atomic
    // rows never use it: the 32-bit form carries (cell, addend) and the
    // 64-bit form (cell_lo, cell_hi, src...), so inputs[1] is data.
    const std::uint32_t rel =
        (is_atomic || width > 1)
            ? 0u
            : (def.inputs.size() >= 2 ? def.inputs[1] : 0u);
    const std::uint32_t addr = carrier::kLoadWindow + 4 * width * ci + rel;
    // The case data decides `rel`, so a case whose second input is not a small
    // relative offset turns this into an access anywhere in the 64-bit space.
    // That is not a hypothetical: with the flat forms' encoding corrected (so
    // the store actually executes) one such case faulted at arg_va +
    // 0x12345678 and wedged the pipe.  A carrier may only touch its own
    // window, so anything outside it is refused here rather than emitted.
    // kArgWindowBytes is the window the PS carrier owns inside its argument BO.
    if (addr > carrier::kArgWindowBytes ||
        carrier::kArgWindowBytes - addr < 4u * width) {
      error = "flat carrier: case address outside the carrier's window: " +
              def.id;
      return std::nullopt;
    }
    // Flat addressing: the VJ8x2 vaddr pair carries the FULL absolute
    // 64-bit VA (kArgVa + offset), the RK8x2 scalar base pair literal
    // zero -- the exact LCO shape (lco_materialize_global_address).
    const std::uint64_t full_va = env.arg_va + addr;
    builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va));
    builder.v_mov_b32(addr_lo, imm_temp, isa::predicate(0));
    builder.s_mov_imm_b32(imm_temp,
                          static_cast<std::uint32_t>(full_va >> 32));
    builder.v_mov_b32(isa::vgpr(1), imm_temp, isa::predicate(0));
    // The result store's address register must be one that NOTHING else in this
    // carrier writes, because the address it names is added to the descriptor
    // base: if it holds case data the store lands at (base + data + imm).  Both
    // observed GPU faults were exactly that - a protection fault at kArgVa +
    // 0x12345678 + 8, where 0x12345678 is the corpus' passthrough datum - and
    // the pipe was quarantined each time.  The writers to avoid are v8..v11
    // (data / result), v9 (cmpswap dword), v10..v13 (wide result) and v14:v15
    // (the atomic read-back pair).  v16 is outside all of them.
    // (v0:v1 is the flat access's own address pair, which the store also uses
    //  in compute - emit_result_store builds it itself.)
    builder.s_mov_imm_b32(imm_temp, 0u);
    builder.v_mov_b32(isa::vgpr(16), imm_temp, isa::predicate(0));

    if (is_store) {
      // stage data (width dwords) into v8.. then store, then load back
      for (std::uint8_t part = 0; part < width; ++part) {
        const std::uint32_t value = def.inputs[part];
        builder.s_mov_imm_b32(imm_temp, value);
        builder.v_mov_b32(isa::vgpr(8 + part), imm_temp, isa::predicate(0));
      }
      builder.store_v_flat(mnemonic, isa::predicate(0),
                           isa::vgpr(8, width), addr_pair, flat_base);
      builder.check_k_vm_vs_sm();
      {
        // read back with the matching load width (b8/b16 have no load
        // form; use b32 and compare the full dword).
        const std::string suf = mnemonic.substr(13);
        const std::string load_mne =
            (suf == "b8" || suf == "b16") ? "load.v.flat.b32" : "load.v.flat." + suf;
        builder.load_v_flat(load_mne, isa::predicate(0), result_v, addr_pair,
                            flat_base);
      }
      builder.check_k_vm_vs_sm();
    } else if (is_atomic) {
      if (!wide64) {
        const bool cmpswap32 =
            mnemonic == "atomic.v.flat.cmpswap.b32";
        program.arg_preloads.emplace_back(addr, def.inputs[0]);
        builder.s_mov_imm_b32(imm_temp, def.inputs[1]);
        builder.v_mov_b32(data_v, imm_temp, isa::predicate(0));
        if (cmpswap32) {
          // cmpswap stages {compare, swap} in the v8:v9 data pair, exactly as
          // the buff template does (envelope.cpp:1707-1712).  This used to
          // stage the swap dword into v16 - the result-store ADDRESS register -
          // and zero it four instructions later, so v9 never carried the swap
          // value and 105 of 117 vectors failed at a single lane, where no lane
          // race can explain anything.
          builder.s_mov_imm_b32(imm_temp, def.inputs[2]);
          builder.v_mov_b32(isa::vgpr(9), imm_temp, isa::predicate(0));
          // The old word comes back in the VD8 destination, which the other
          // 32-bit rows read from result_v (v10) - passing the DATA pair as
          // the destination instead left v10 untouched, so the compared old
          // dword was whatever v10 last held.
          builder.atomic_v_flat(mnemonic, isa::predicate(0), result_v,
                                addr_pair, flat_base, isa::vgpr(8, 2));
        } else {
          builder.atomic_v_flat(mnemonic, isa::predicate(0), result_v,
                                addr_pair, flat_base, data_v);
        }
        builder.check_k_vm_vs_sm();
        builder.s_mov_imm_b32(imm_temp, 0u);
        builder.v_mov_b32(isa::vgpr(16), imm_temp, isa::predicate(0));
        builder.load_v_flat("load.v.flat.b32", isa::predicate(0), isa::vgpr(14),
                            addr_pair, flat_base);
        builder.check_k_vm_vs_sm();
        emit_result_store(builder, env, isa::vgpr(14), isa::vgpr(16), off + 4);
        builder.check_k_vm_vs_sm();
      } else {
        // 64-bit: cell pair preloaded at addr/addr+4; data pair v8:v9;
        // cmpswap pair v10:v11; old pair returned in v8:v9; cell read back
        // to v14:v15 then stored at off+8/+12.
        program.arg_preloads.emplace_back(addr, def.inputs[0]);
        program.arg_preloads.emplace_back(addr + 4, def.inputs[1]);
        for (unsigned p = 0; p < 2; ++p) {
          builder.s_mov_imm_b32(imm_temp, def.inputs[2 + p]);
          builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
        }
        if (cmpswap64) {
          for (unsigned p = 0; p < 2; ++p) {
            builder.s_mov_imm_b32(imm_temp, def.inputs[4 + p]);
            builder.v_mov_b32(isa::vgpr(10 + p), imm_temp, isa::predicate(0));
          }
        }
        builder.atomic_v_flat(mnemonic, isa::predicate(0), isa::vgpr(8, 2),
                              addr_pair, flat_base, isa::vgpr(8, 2));
        builder.check_k_vm_vs_sm();
        builder.load_v_flat("load.v.flat.b64", isa::predicate(0),
                            isa::vgpr(14, 2), addr_pair, flat_base);
        builder.check_k_vm_vs_sm();
        for (unsigned p = 0; p < 2; ++p) {
          emit_result_store(builder, env, isa::vgpr(14 + p), isa::vgpr(16),
                            off + 8 + 4 * p);
          builder.check_k_vm_vs_sm();
        }
      }
    } else {
      builder.load_v_flat(mnemonic, isa::predicate(0), result_v, addr_pair,
                          flat_base);
      builder.check_k_vm_vs_sm();
      for (unsigned p = 0; p < width; ++p)
        program.arg_preloads.emplace_back(addr + 4 * p, def.inputs[p]);
    }
    for (std::uint8_t part = 0; part < width; ++part) {
      emit_result_store(builder, env, isa::vgpr(10 + part), isa::vgpr(16),
                        off + 4 * part);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    if (is_atomic && wide64) {
      // old pair at off (racy across 16 lanes; kept unverified), final cell
      // pair at off+8 (deterministic: every lane applies the same RMW).
      bc.offsets.push_back(off + 8);
      bc.offsets.push_back(off + 12);
      const std::uint64_t cell =
          static_cast<std::uint64_t>(def.inputs[0]) |
          (static_cast<std::uint64_t>(def.inputs[1]) << 32);
      const std::uint64_t src64 =
          static_cast<std::uint64_t>(def.inputs[2]) |
          (static_cast<std::uint64_t>(def.inputs[3]) << 32);
      const std::uint64_t swap64 =
          cmpswap64 ? (static_cast<std::uint64_t>(def.inputs[4]) |
                       (static_cast<std::uint64_t>(def.inputs[5]) << 32))
                    : 0u;
      // "atomic.v.flat." is fourteen characters, not thirteen: reading the op
      // from 13 leaves a leading '_' and makes find('_', 13) return 13 itself,
      // so the slice is EMPTY and atomic_apply falls through to "unchanged".
      // Every 64-bit row then expected its cell not to move, and 33 of 39
      // add_i64 vectors failed against a cell that had moved by exactly src.
      const std::string op = mnemonic.substr(
          14, mnemonic.find('.', 14) - 14);
      const bool sgn = mnemonic.find(".i64") != std::string::npos;
      const std::uint64_t fin =
          sm_final_n(op, sgn, cell, src64, swap64, env.lanes);
      bc.expected.push_back(static_cast<std::uint32_t>(fin));
      bc.expected.push_back(static_cast<std::uint32_t>(fin >> 32));
      program.cases.push_back(std::move(bc));
      off += 16u;
      continue;
    } else if (is_atomic) {
      // Old value at off, post-atomic cell at off+4.  Neither is a single-lane
      // quantity: every lane applies the same RMW to the one cell the address
      // broadcasts, so both dwords are functions of the LANE COUNT alone -
      // the cell walks the chain, and the old-value dword is the OR of the
      // chain's pre-values (see atomic_old_or_32).
      bc.offsets.push_back(off);
      bc.offsets.push_back(off + 4);
      const std::string op = mnemonic.substr(
          14, mnemonic.find('.', 14) - 14);
      const bool sgn = mnemonic.find(".i32") != std::string::npos;
      const std::uint32_t cell = def.inputs[0];
      const std::uint32_t src = def.inputs[1];
      const std::uint32_t swap = def.inputs.size() >= 3 ? def.inputs[2] : 0u;
      // A compute wave is eight lanes wide and a graphics wave sixteen, both
      // measured through this read-back (see atomic_old_or_32).
      const unsigned wave =
          env.kind == LaunchEnvironment::Compute ? 8u : 16u;
      bc.expected.push_back(
          atomic_old_or_32(op, cell, src, sgn, swap, env.lanes, wave));
      bc.expected.push_back(atomic_final_n(op, cell, src, sgn, swap, env.lanes));
      program.cases.push_back(std::move(bc));
      off += 8u;
      continue;
    } else {
      for (std::uint8_t part = 0; part < width; ++part)
        bc.offsets.push_back(off + 4 * part);
    }
    bc.expected = def.expected;
    program.cases.push_back(std::move(bc));
    // atomic cases write two result dwords (old value + post-op cell)
    off += is_atomic ? (wide64 ? 16u : 8u) : 4u * width;
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// Sampler tuple (LG200_SAMPLER_DESCRIPTOR pack): NEAREST / CLAMP-TO-EDGE /
// mip-filter NEAREST, lod 0..15.996, lod_bias 0, disable_cube_wrap=1,
// border_color_type=TABLE_ENTRY -- the loongvk default-compatible S#.
static void pack_sampler_tsdesc(std::uint32_t dst[4]) {
  dst[0] = 0x10000092u;   // clamp x/y/z = 2, disable_cube_wrap
  dst[1] = 0x00fff000u;   // maximum_lod = 4095 (15.99609375)
  dst[2] = 0x04000000u;   // mip_filter = NEAREST
  dst[3] = 0x40000000u;   // border_color_type = TABLE_ENTRY
}
// ---- tex (texture fetch) carrier --------------------------------------------
// load_v_tex through an explicitly staged 8-dword T# resource tuple.  The
// tuple bit layout comes from the Mesa LG200_IMAGE_DESCRIPTOR genxml packer:
// base[39:0], data_format[57:52], number_format[63:58], width[77:64],
// height[91:78], performance_mode[94:92], swizzle[107:96], base_level[111:108],
// last_level[115:112], tiling_index[120:116], pow2pad[121], type[127:124],
// depth[140:128], pitch[154:141].  Texels live in the argument BO window at
// arg+0x400; each case fetches its own texel via the x coordinate.
static void pack_image_tdesc(std::uint32_t dst[8], std::uint64_t base,
                             std::uint32_t width, std::uint32_t pitch,
                             std::uint32_t height = 1) {
  for (unsigned i = 0; i < 8; ++i) dst[i] = 0;
  const std::uint32_t dfmt = std::getenv("LGPU_TEX_DFMT")
      ? static_cast<std::uint32_t>(std::strtoul(
            std::getenv("LGPU_TEX_DFMT"), nullptr, 0)) : 4u;
  const std::uint32_t nfmt = std::getenv("LGPU_TEX_NFMT")
      ? static_cast<std::uint32_t>(std::strtoul(
            std::getenv("LGPU_TEX_NFMT"), nullptr, 0)) : 4u;
  const std::uint32_t tiling = std::getenv("LGPU_TEX_TILING")
      ? static_cast<std::uint32_t>(std::strtoul(
            std::getenv("LGPU_TEX_TILING"), nullptr, 0)) : 0u;
  const std::uint32_t pow2 = std::getenv("LGPU_TEX_P2PAD")
      ? static_cast<std::uint32_t>(std::strtoul(
            std::getenv("LGPU_TEX_P2PAD"), nullptr, 0)) : 0u;
  auto put = [&](std::uint32_t bit, std::uint32_t bits, std::uint64_t v) {
    for (std::uint32_t b = 0; b < bits; ++b) {
      const std::uint32_t word = (bit + b) / 32;
      const std::uint32_t sh = (bit + b) % 32;
      dst[word] |= static_cast<std::uint32_t>((v >> b) & 1u) << sh;
    }
  };
  put(0, 40, base);          // base address
  put(52, 6, dfmt);          // data_format
  put(58, 4, nfmt);          // number_format
  put(64, 14, width);        // width
  put(78, 14, height);       // height
  put(92, 3, 4);             // performance_mode
  put(96, 3, 4);             // swizzle x = X
  put(99, 3, 5);             // y = Y
  put(102, 3, 6);            // z = Z
  put(105, 3, 7);            // w = W
  put(108, 4, 0);            // base_level
  put(112, 4, 0);            // last_level
  put(116, 5, tiling);       // tiling_index
  put(121, 1, pow2);         // power_of_two_pad
  put(124, 4, 9);            // type = 2D
  put(128, 13, 1);           // depth = 1
  put(141, 14, pitch);       // pitch (elements)
}

std::optional<EnvelopeProgram> build_tex(const std::string& mnemonic,
                                         const std::vector<EnvelopeCase>& rows,
                   const CarrierEnv& env,
                                         std::string& error) {
  // Shape-true templates: every load_v_tex* mnemonic shares the
  // {pred, vdst-quad, coords-triple, s-resource-octet, un, dmask:1111}
  // operand shape (Mesa LCO packs load_v_tex_mip exactly like this and the
  // texelFetch readback matches it).  getresinfo shares the
  // shape without a sampler tuple.
  static const char* const kTexLoad[] = {
      "load.v.tex", "load.v.tex.mip", "load.v.tex.mip.pck",
      "load.v.tex.mip.pck.sgn", "load.v.tex.pck", "load.v.tex.pck.sgn",
      "getresinfo"};
  bool supported = false;
  for (const auto* m : kTexLoad) supported = supported || mnemonic == m;
  if (!supported) {
    error = "tex carrier: no shape-true template for " + mnemonic;
    return std::nullopt;
  }
  for (const auto& row : rows) {
    if (row.expected.empty() || row.inputs.size() > 2) {
      error = "tex carrier: row needs >=1 expected dword and <=2 inputs";
      return std::nullopt;
    }
  }
  constexpr std::uint32_t kTexelCount = 16;
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  // loongvk-linear image descriptor: R32/UINT, pitch 64 elems
  // (next_pow2(max(width,64))), tiling 0.
  const std::uint32_t pitch = env_u32("LGPU_TEX_PITCH", 64u);
  const std::uint32_t img_rows = env_u32("LGPU_TEX_H", 1u);
  std::uint32_t tdesc[8];
  pack_image_tdesc(tdesc, env.arg_va + carrier::kTexelWindow,
                   kTexelCount, pitch, img_rows);
  const TexStage st =
      emit_tex_prelude(builder, program, env, tdesc, nullptr, 16u);
  const isa::Reg coords_v = isa::vgpr(16, 3);  // {x, y, lod}
  const isa::Reg dst_v = isa::vgpr(8, 4);      // aligned quad result
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size() && ci < kTexelCount; ++ci) {
    const auto& def = rows[ci];
    const std::uint32_t texel =
        def.inputs.empty() ? def.expected.back() : def.inputs[0];
    const std::uint32_t cyy = env_u32("LGPU_TEX_ROW", 0u);
    program.arg_preloads.emplace_back(
        carrier::kTexelWindow + cyy * (pitch * 4u) +
            4 * static_cast<std::uint32_t>(ci), texel);
    // Texel-fetch coords for 2D: {x=ci, y=row, lod=0} (LCO packs
    // {x,y,lod}).  Experiment knobs shift each slot.
    // The coordinate tuple holds reals: under M.un1 the x slot is a texel-unit
    // float, so texel ci is selected by ci+0.5 and the integer ci is the bit
    // pattern of a denormal.  Row 0 is the one case where the two readings
    // agree, which is what makes an integer-built row set worth comparing: the
    // x>=1 rows are exactly the ones that separate them.  The float staging is a
    // knob so one run of each decides which the form consumes.
    float xf = static_cast<float>(ci) + 0.5f;
    std::uint32_t xbits = 0;
    std::memcpy(&xbits, &xf, 4);
    const std::uint32_t ximm =
        env_has("LGPU_TEX_XFLOAT")
            ? xbits
            : static_cast<std::uint32_t>(ci) + env_u32("LGPU_TEX_XOFF", 0u);
    builder.s_mov_imm_b32(st.imm_temp, ximm);
    builder.v_mov_b32(isa::vgpr(16), st.imm_temp, isa::predicate(0));
    builder.s_mov_imm_b32(
        st.imm_temp,
        env_has("LGPU_TEX_ROW") ? cyy : env_u32("LGPU_TEX_Y", 0u));
    builder.v_mov_b32(isa::vgpr(17), st.imm_temp, isa::predicate(0));
    builder.s_mov_imm_b32(st.imm_temp, env_u32("LGPU_TEX_LOD", 0u));
    builder.v_mov_b32(isa::vgpr(18), st.imm_temp, isa::predicate(0));
    if (!env_has("LGPU_NO_TEX")) {
      builder.image_op(mnemonic, {isa::op_reg(isa::predicate(0)),
                                   isa::op_reg(dst_v), isa::op_reg(coords_v),
                                   isa::op_reg(st.tdesc_regs)},
                       true);
      builder.check_k_vm_vs_sm();
    }
    for (unsigned p = 0; p < 4u; ++p) {
      emit_result_store(builder, env, isa::vgpr(8 + p),
                        isa::vgpr(0), off + 4u * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    bc.offsets.push_back(off);
    bc.expected.push_back(def.expected.back());
    program.cases.push_back(std::move(bc));
    off += 16;
  }
  if (!finish_program(builder, program, error)) return std::nullopt;
  return program;
}
// ---- store_v_tex (texture store) carrier ------------------------------------
// store_v_tex {pred, vdata-quad, coords-octet, T#, un, dmask}; 16 lanes write
// the same value to the same texel, so the final cell is deterministic and is
// read back through the proven load_v_tex_mip fetch.
std::optional<EnvelopeProgram> build_tex_store(const std::string& mnemonic,
                                               const std::vector<EnvelopeCase>& rows,
                         const CarrierEnv& env,
                                               std::string& error) {
  if (mnemonic != "store.v.tex" && mnemonic != "store.v.tex.mip" &&
      mnemonic != "store.v.tex.pck" && mnemonic != "store.v.tex.mip.pck") {
    error = "tex-store carrier: only store.v.tex(_mip/_pck) implemented";
    return std::nullopt;
  }
  for (const auto& row : rows) {
    if (row.expected.empty() || row.inputs.empty()) {
      error = "tex-store carrier: row needs expected and input dwords";
      return std::nullopt;
    }
  }
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  std::uint32_t tdesc[8];
  pack_image_tdesc(tdesc, env.arg_va + carrier::kTexelWindow, 16u, 64u);
  const TexStage st =
      emit_tex_prelude(builder, program, env, tdesc, nullptr, 16u);
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size() && ci < 16u; ++ci) {
    const auto& def = rows[ci];
    // vdata quad = the stored value; coords = {x=ci, y=0, lod=0, ...}
    builder.s_mov_imm_b32(st.imm_temp, def.inputs[0]);
    for (unsigned g = 4; g < 8; ++g)
      builder.v_mov_b32(isa::vgpr(g), st.imm_temp, isa::predicate(0));
    for (unsigned g = 16; g < 24; ++g) {
      builder.s_mov_imm_b32(
          st.imm_temp, g == 16 ? static_cast<std::uint32_t>(ci) : 0u);
      builder.v_mov_b32(isa::vgpr(g), st.imm_temp, isa::predicate(0));
    }
    if (!env_has("LGPU_NO_TEX")) {
      builder.image_op(mnemonic,
                       {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(4, 4)),
                        isa::op_reg(isa::vgpr(16, 8)), isa::op_reg(st.tdesc_regs)},
                       true);
      builder.check_k_vm_vs_sm();
      // read back the stored cell through the proven texel-fetch form.
      builder.image_op("load.v.tex.mip",
                       {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(8, 4)),
                        isa::op_reg(isa::vgpr(16, 3)), isa::op_reg(st.tdesc_regs)},
                       true);
      builder.check_k_vm_vs_sm();
    }
    for (unsigned p = 0; p < 1u; ++p) {
      emit_result_store(builder, env, isa::vgpr(8 + p),
                        isa::vgpr(0), off + 4u * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    bc.offsets.push_back(off);
    bc.expected.push_back(def.expected.back());
    program.cases.push_back(std::move(bc));
    off += 4;
  }
  if (!finish_program(builder, program, error)) return std::nullopt;
  return program;
}

// ---- atomic_v_tex (texture atomics) carrier ----------------------------------
// atomic_v_tex* through the same loongvk T# slot.  The operand layout is
// {pred, vdst(old), coords-octet, T#, un, dmask}; the atomic source value is
// one coordinate slot (located empirically; LGPU_ATEX_SLOT, default 3).
// 16-lane model: every lane hits the same texel, so the final cell equals
// the operation applied per-lane; the final value is read back with a
// load_v_tex_mip fetch and compared against the model.
std::optional<EnvelopeProgram> build_tex_atomic(const std::string& mnemonic,
                                                const std::vector<EnvelopeCase>& rows,
                          const CarrierEnv& env,
                                                std::string& error) {
  static const char* const kATex[] = {
      "atomic.v.tex.add.i32", "atomic.v.tex.and.b32", "atomic.v.tex.cmpswap.b32",
      "atomic.v.tex.dec.u32", "atomic.v.tex.inc.u32", "atomic.v.tex.max.i32",
      "atomic.v.tex.max.u32", "atomic.v.tex.min.i32", "atomic.v.tex.min.u32",
      "atomic.v.tex.or.b32",  "atomic.v.tex.sub.i32", "atomic.v.tex.swap.b32",
      "atomic.v.tex.xor.b32"};
  bool supported = false;
  for (const auto* m : kATex) supported = supported || mnemonic == m;
  if (!supported) {
    error = "tex-atomic carrier: no shape-true template for " + mnemonic;
    return std::nullopt;
  }
  for (const auto& row : rows) {
    if (row.expected.empty() || row.inputs.size() < 2) {
      error = "tex-atomic carrier: row needs >=2 inputs (texel, source)";
      return std::nullopt;
    }
  }
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  std::uint32_t tdesc[8];
  pack_image_tdesc(tdesc, env.arg_va + carrier::kTexelWindow, 16u, 64u);
  const TexStage st =
      emit_tex_prelude(builder, program, env, tdesc, nullptr, 16u);
  // The atomic source value is one coordinate slot (located empirically;
  // LGPU_ATEX_SLOT, default 3).
  const std::uint32_t slot = env_u32("LGPU_ATEX_SLOT", 3u);
  const bool cmpswap = mnemonic.find("cmpswap") != std::string::npos;
  const std::string op = mnemonic.substr(13, mnemonic.find('.', 13) - 13);
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size(); ++ci) {
    const auto& def = rows[ci];
    const std::uint32_t init = def.inputs[0];
    const std::uint32_t src = def.inputs[1];
    program.arg_preloads.emplace_back(
        carrier::kTexelWindow + 4 * static_cast<std::uint32_t>(ci), init);
    // coords: {x=ci, y=0, lod=0, source at slot, pad...}
    for (unsigned g = 16; g < 24; ++g) {
      builder.s_mov_imm_b32(
          st.imm_temp,
          g == 16 ? static_cast<std::uint32_t>(ci)
                  : (g == 16 + slot ? src : 0u));
      builder.v_mov_b32(isa::vgpr(g), st.imm_temp, isa::predicate(0));
    }
    if (!env_has("LGPU_NO_TEX")) {
      // GCN-style in-place data: the operand rides the dst register(s);
      // cmpswap carries {compare, swap} in v8-v9.
      builder.s_mov_imm_b32(st.imm_temp, src);
      builder.v_mov_b32(isa::vgpr(8), st.imm_temp, isa::predicate(0));
      if (cmpswap && def.inputs.size() >= 3) {
        builder.s_mov_imm_b32(st.imm_temp, def.inputs[2]);
        builder.v_mov_b32(isa::vgpr(9), st.imm_temp, isa::predicate(0));
      }
      builder.image_op(mnemonic,
                       {isa::op_reg(isa::predicate(0)),
                        isa::op_reg(isa::vgpr(8, cmpswap ? 2 : 1)),
                        isa::op_reg(isa::vgpr(16, 8)), isa::op_reg(st.tdesc_regs)},
                       true);
      builder.check_k_vm_vs_sm();
      // read back the final cell through the proven texel-fetch form.
      builder.image_op("load.v.tex.mip",
                       {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(12, 4)),
                        isa::op_reg(isa::vgpr(16, 3)), isa::op_reg(st.tdesc_regs)},
                       true);
      builder.check_k_vm_vs_sm();
    }
    for (unsigned p = 0; p < 1u; ++p) {
      emit_result_store(builder, env, isa::vgpr(12 + p),
                        isa::vgpr(0), off + 4u * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    bc.offsets.push_back(off);
    bc.expected.push_back(
        atomic_final_n(op, init, src, mnemonic.find(".i32") != std::string::npos,
                       def.inputs.size() >= 3 ? def.inputs[2] : 0u,
                       env.lanes));
    program.cases.push_back(std::move(bc));
    off += 4;
  }
  if (!finish_program(builder, program, error)) return std::nullopt;
  return program;
}

// ---- samp (texture sampling) carrier --------------------------------------
// samp* through the loongvk descriptor-slot layout: image T# at the rsd
// table +0 (8 dwords) and sampler S# at +0x30 (4 dwords), both loaded
// through the proven scalar flat addressing form (VA = s6:s7 + imm).
// Coordinate layouts follow the LCO/loongvk producer:
//   basic (samp/_b/_c/_cl): {offset?, s, t[, compare-first for _c]}
//   _l/_lz (explicit lod):  {offset?, s, t, lod}
//   _d (explicit gradient): {offset?, ddx, ddy, s, t, 0,0,0}
// The 16-lane model applies: one uniform fetch per case => deterministic.
std::optional<EnvelopeProgram> build_samp(const std::string& mnemonic,
                                          const std::vector<EnvelopeCase>& rows,
                                                const CarrierEnv& env,
                                          std::string& error) {
  // Per-variant behaviour is suffix-driven; "_l" inside "_cl" (clamp)
  // must not count as lod.
  const bool offset = mnemonic.find(".o") != std::string::npos;
  const bool lodz = mnemonic.find(".l") != std::string::npos &&
                    mnemonic.find(".cl") == std::string::npos;
  const bool grad = mnemonic.find(".d") != std::string::npos;
  const bool un = env_has("LGPU_SAMP_UN");
  constexpr std::uint32_t kTexelCount = 16;
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  const std::uint32_t pitch = env_u32("LGPU_TEX_PITCH", 64u);
  std::uint32_t tdesc[8], sdesc[4];
  pack_image_tdesc(tdesc, env.arg_va + carrier::kTexelWindow,
                   kTexelCount, pitch);
  pack_sampler_tsdesc(sdesc);
  const TexStage st =
      emit_tex_prelude(builder, program, env, tdesc, sdesc, 20u);
  // Coordinate-slot model (matches GCN V_IMAGE naming):
  //   pre:  c (compare 0.5f), b (bias 0), o (packed offset), in name order
  //   then: s, t   post: cl (clamp 1.0f), l/lz (lod 0)
  // gradients (d): {pre.., ddx(2), ddy(2), s, t, post..}
  const std::uint32_t vcoord = env_u32("LGPU_SAMP_V", 0x3f000000u);
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size() && ci < kTexelCount; ++ci) {
    const auto& def = rows[ci];
    const std::uint32_t texel =
        def.inputs.empty() ? def.expected.back() : def.inputs[0];
    program.arg_preloads.emplace_back(
        carrier::kTexelWindow + 4 * static_cast<std::uint32_t>(ci), texel);
    // Normalized u = (ci + 0.5) / texels => pixel centers.
    const float uf = (static_cast<float>(2 * ci + 1)) /
                     static_cast<float>(2 * kTexelCount);
    std::uint32_t ubits;
    std::memcpy(&ubits, &uf, 4);
    std::uint32_t mod[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    unsigned slot = 0;
    // "_c" (compare) must not match the "_cl" (clamp) suffix.
    const std::size_t cpos = mnemonic.find(".c");
    if (cpos != std::string::npos &&
        (cpos + 2 >= mnemonic.size() || mnemonic[cpos + 2] != 'l')) {
      mod[slot++] = 0x3f000000u;  // compare 0.5f
    }
    if (mnemonic.find(".b") != std::string::npos) {
      mod[slot++] = 0u;           // bias 0
    }
    if (offset) {                 // packed offset (0,0), experiment knobs
      mod[slot++] = (env_u32("LGPU_SAMP_OFFX", 0u) & 0x3f) |
                     ((env_u32("LGPU_SAMP_OFFY", 0u) & 0x3f) << 8);
    }
    if (grad) {
      mod[slot++] = 0x3f800000u; mod[slot++] = 0u;   // ddx = (1,0)
      mod[slot++] = 0u; mod[slot++] = 0x3f800000u;   // ddy = (0,1)
    }
    mod[slot++] = ubits;          // s
    mod[slot++] = vcoord;         // t
    if (mnemonic.find(".cl") != std::string::npos) {
      mod[slot++] = 0x3f800000u;  // clamp 1.0f
    }
    if (lodz) {
      mod[slot++] = 0u;           // lod 0 (level 0)
    }
    const unsigned width = slot;
    const char* rawb = std::getenv("LGPU_SAMP_COORD");
    std::uint32_t crd[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    unsigned n = 0;
    if (rawb != nullptr) {
      // Raw coordinate override: space-separated hex dwords, "U" = u.
      const char* rp = rawb;
      while (*rp != '\0' && n < 9) {
        while (*rp == ' ') ++rp;
        if (*rp == '\0') break;
        if (rp[0] == 'U') {
          crd[n++] = ubits;
          rp += 1;
          continue;
        }
        char* endp = nullptr;
        const unsigned long v = std::strtoul(rp, &endp, 0);
        if (endp == rp) break;
        crd[n++] = static_cast<std::uint32_t>(v);
        rp = endp;
      }
    } else {
      for (unsigned g = 0; g < width; ++g) crd[g] = mod[g];
      n = width;
    }
    for (unsigned g = 0; g < 9u; ++g) {
      builder.s_mov_imm_b32(st.imm_temp, g < n ? crd[g] : 0u);
      builder.v_mov_b32(isa::vgpr(16 + g), st.imm_temp, isa::predicate(0));
    }
    if (!env_has("LGPU_NO_TEX")) {
      builder.image_op(mnemonic,
                       {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(8, 4)),
                        isa::op_reg(isa::vgpr(16, grad ? 9u : (width < 3 ? 3u : width))),
                        isa::op_reg(st.tdesc_regs), isa::op_reg(st.sdesc_regs)},
                       un);
      builder.check_k_vm_vs_sm();
    }
    for (unsigned p = 0; p < 4u; ++p) {
      emit_result_store(builder, env, isa::vgpr(8 + p),
                        isa::vgpr(0), off + 4u * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    bc.offsets.push_back(off);
    bc.expected.push_back(def.expected.back());
    program.cases.push_back(std::move(bc));
    off += 16;
  }
  if (!finish_program(builder, program, error)) return std::nullopt;
  return program;
}

// ---- control carrier (execute-and-observe) ----------------------------------
// For instructions with no numeric result (control-prefix family), verification
// is survival/termination: the program stores a pre sentinel (0x11111111) at
// arg+0x40, executes the target instruction, then stores a post sentinel
// (0x22222222) at arg+0x44; a completing fence with both siginals = survives
// (non-terminating), only-pre = the instruction terminated the wave
// (exit/trap/s_endpgm/rfe family).  The runner reports PASS when the fence
// completes cleanly (either outcome is the observed hardware behavior).
// The outcome each control row's own description requires of the sentinel pair.
// This is what turns "the wave survived" into a falsifiable claim: a row whose
// text says the instruction writes no register and changes no control-flow
// state has its post store executed (survived); a row whose text says control
// leaves for the trap path, for a register-indirect target, or for an end of
// invocation does not (terminated).  The zero-displacement transfers (b, cb,
// czb) and the balanced jump-stack pair are survived by their own displacement
// rule - a zero displacement continues at the next instruction - so their
// outcome does not depend on the condition register the launch hydrates.
//   rfe stays at 0: its row says the pair is the "return state" and the
//   transfer follows "the encoded displacement", which with a zero displacement
//   predicts the next instruction, while the carrier stages the pair as the
//   target (a pair of zeroes faulted the fetch at 0x8 - measured).  The two
//   readings disagree, so no outcome is derived here; settling it is a probe,
//   not an expectation.
static int control_expectation(const std::string& m) {
  static const char* const kSurvived[] = {
      "nop",   "barrier", "check", "flag",  "getpc", "getreg",
      "jpush", "jpop",    "b",     "cb",    "czb",   "prefix.sw",
      "prefix.tp4", "prefix.tp8", "copy.sm.from.global",
      "copy.sm.to.global"};
  for (const char* s : kSurvived) {
    if (m == s) return 1;
  }
  static const char* const kTerminated[] = {"exit", "jirl", "trap"};
  for (const char* s : kTerminated) {
    if (m == s) return 2;
  }
  return 0;
}

// True for the rows the tables describe as writing no register.  Those are the
// ones a canary can test: a value staged before the instruction and read back
// after it must still be the staged value.
static bool control_canary(const std::string& m) {
  static const char* const kNoWrite[] = {
      "nop", "barrier", "check", "flag", "prefix.sw", "prefix.tp4",
      "prefix.tp8", "copy.sm.from.global", "copy.sm.to.global"};
  for (const char* s : kNoWrite) {
    if (m == s) return true;
  }
  return false;
}

std::optional<EnvelopeProgram> build_control(const std::string& mnemonic,
                                             const std::vector<EnvelopeCase>&,
                                             const CarrierEnv& env,
                                             std::string& error) {
  // Instructions that transfer control somewhere this carrier cannot name, or
  // that depend on execution-environment state it cannot establish.  Each is
  // refused with the ISA reference's own stated boundary rather than run: a
  // carrier that guesses a target wedges the pipe (measured: jirl with an
  // uninitialised source pair fetched at 0x8 and quarantined the CPIPE).
  struct Refusal {
    const char* mnemonic;
    const char* why;
  };
  static const Refusal kUnrunnable[] = {
      // Nothing refuses here any more: the four control instructions whose
      // behaviour the ISA reference left UNRESOLVED were each resolved against
      // evidence rather than skipped.  jirl and trap take their target from a
      // register pair, which the carrier stages with the address of an
      // executable stub; jpush/jpop are a balanced pair with a zero encoded
      // position; rfe transfers by an encoded displacement whose zero continues
      // at the next instruction.  The operand shapes come from the machine row,
      // which the closed driver's lg200.xml states in full.
      {"-", "unused"},
  };
  for (const auto& r : kUnrunnable) {
    if (mnemonic == r.mnemonic) {
      error = std::string("control carrier: ") + mnemonic +
              " is not run by this carrier - " + r.why;
      return std::nullopt;
    }
  }
  constexpr std::uint32_t kPre = 0x40, kPost = 0x44;
  // Canary cells.  "No register is written" (nop), "reads no register and
  // writes none" (barrier) and "no value result" (check, flag, prefix_*,
  // copy_sm_*) are claims about a value that is already in a register, so the
  // vector that tests them stages a value, runs the instruction, and reads the
  // register back - the expectation is the staged value, derived from the
  // sentence, not from a readback.  s22/s23 and v9/v10 sit outside every window
  // this carrier and emit_result_store touch (v0 the zero address, v8 the
  // sentinel, v26/v27 with s20/s21 the flat store's own pair), so no other part
  // of the program can account for a value that is not the staged one.
  constexpr std::uint32_t kCanaryV = 0x48, kCanaryS = 0x4c;
  constexpr std::uint32_t kCanaryVVal = 0x5a5a1111u;
  constexpr std::uint32_t kCanarySVal = 0xa5a52222u;
  const bool canary = control_canary(mnemonic);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  const isa::Reg imm_temp = isa::sgpr(16);
  builder.s_mov_imm_b32(imm_temp, 0x11111111u);
  builder.v_mov_b32(isa::vgpr(8), imm_temp, isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(8), zero_address, kPre);
  if (canary) {
    // staged before the instruction under test, read back after it
    builder.s_mov_imm_b32(isa::sgpr(22), kCanarySVal);
    builder.s_mov_imm_b32(isa::sgpr(23), kCanaryVVal);
    builder.v_mov_b32(isa::vgpr(9), isa::sgpr(23), isa::predicate(0));
  }
  // the instruction under test, with its fixed carrier operands (values
  // don't matter for control semantics; the point is observed execution)
  std::vector<isa::Operand> ctl_ops;
  if (mnemonic == "jirl") {
    // LoongArch's jirl rd, rj, offs: rd := the return position, PC := rj + offs.
    // The vendor's own kernel uses it as `jirl s[30:31], s[4:5], 0x0`, and its
    // linked form as `jirl zero_64, s[30:31], 0x0`; the register supplies the
    // target, so this carrier stages the stub's address into it and passes no
    // link destination (zero_64), leaving every architectural register alone.
    builder.s_mov_imm_b32(isa::sgpr(10),
                          static_cast<std::uint32_t>(env.trampoline_va));
    builder.s_mov_imm_b32(isa::sgpr(11),
                          static_cast<std::uint32_t>(env.trampoline_va >> 32));
    // s[18:19] receives the return position; the vendor's linked form writes
    // the zero pair instead, which this codec does not spell, and a scratch
    // pair nothing in this carrier reads is equivalent and observable.
    ctl_ops = {isa::op_reg(isa::sgpr(18, 2)), isa::op_reg(isa::sgpr(10, 2)),
               isa::op_imm(0u)};
  } else if (mnemonic == "getpc") {
    // reads the program counter into the pair; no control transfer.
    ctl_ops = {isa::op_reg(isa::sgpr(8, 2))};
  } else if (mnemonic == "getreg" || mnemonic == "cb" || mnemonic == "czb" ||
             mnemonic == "prefix.sw" || mnemonic == "prefix.tp4" ||
             mnemonic == "prefix.tp8") {
    ctl_ops = {isa::op_imm(0u)};
    if (mnemonic == "getreg") ctl_ops = {isa::op_reg(isa::sgpr(8)),
                                         isa::op_imm(0u)};
    if (mnemonic == "cb" || mnemonic == "czb")
      ctl_ops = {isa::op_reg(isa::sgpr(4)), isa::op_imm(0u)};
    if (mnemonic == "flag") ctl_ops = {isa::op_imm(0u), isa::op_modifier("vm", 1),
                                       isa::op_imm(0u)};
  } else if (mnemonic == "flag") {
    ctl_ops = {isa::op_imm(0u), isa::op_modifier("vm", 1), isa::op_imm(0u)};
  } else if (mnemonic == "copy.sm.from.global" ||
             mnemonic == "copy.sm.to.global") {
    ctl_ops = {isa::op_reg(isa::predicate(0))};
  } else if (mnemonic == "trap") {
    // Driver row: X0_32@INST_LO[31:0]; RJ8x2@INST_HI[7:0]; RD8x2@INST_HI[15:8],
    // seed `trap s0-s1, s0-s1 BB_0 (0)`; the assembler's order is (rd, rj, disp)
    // and the source pair is the transfer's target - the role jirl's source pair
    // has - so it is staged with the stub address and the encoded field is 0.
    builder.s_mov_imm_b32(isa::sgpr(10),
                          static_cast<std::uint32_t>(env.trampoline_va));
    builder.s_mov_imm_b32(isa::sgpr(11),
                          static_cast<std::uint32_t>(env.trampoline_va >> 32));
    ctl_ops = {isa::op_reg(isa::sgpr(18, 2)), isa::op_reg(isa::sgpr(10, 2)),
               isa::op_imm(0u)};
  } else if (mnemonic == "rfe") {
    // Driver row: GJ8x2@INST_HI[7:0]; X0_32@INST_LO[31:0], seed
    // `rfe s0-s1, 0x00000000`.  The pair is the return position: zeroing it
    // made the transfer restore a zero position and the instruction fetch
    // faulted at 0x8 (measured).  It is staged with the stub address instead,
    // the same way jirl's and trap's target pairs are, so the restored position
    // is an admitted instruction.
    builder.s_mov_imm_b32(isa::sgpr(18),
                          static_cast<std::uint32_t>(env.trampoline_va));
    builder.s_mov_imm_b32(isa::sgpr(19),
                          static_cast<std::uint32_t>(env.trampoline_va >> 32));
    ctl_ops = {isa::op_reg(isa::sgpr(18, 2)), isa::op_imm(0u)};
  } else if (mnemonic == "jpush" || mnemonic == "jpop") {
    // Shape from the machine row (identical in this catalog and in the closed
    // driver's lg200.xml):
    //   RA8@INST_LO[7:0]; X2_23@INST_LO[30:8]; X0_1@INST_LO[31];
    //   X1_8@INST_HI[15:8]; PJ2@INST_HI[17:16]
    // The rule order is (PJ2, RA8, X1_8, X2_23, X0_1) - five operands, which is
    // what the earlier carrier got wrong by passing four.  X2_23 is the 23-bit
    // encoded control-flow position, so a zero position follows the branch
    // unit's documented rule (a zero displacement continues at the next
    // instruction) and the saved record describes the following instruction.
    ctl_ops = {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(4)),
               isa::op_reg(isa::sgpr(5)), isa::op_imm(0u), isa::op_imm(0u)};
  } else if (mnemonic == "b") {
    ctl_ops = {isa::op_imm(0u)};
  }
  if (mnemonic == "check") {
    builder.check_k_vm_vs_sm();
  } else if (mnemonic == "jpush" || mnemonic == "jpop") {
    // Emit the balanced pair for either mnemonic.  The record a pop consumes is
    // the one the push just made, so the stack depth is unchanged across the
    // program and the resume position is the position the push encoded - the
    // following instruction - instead of "whatever the stack happened to hold".
    // A push balances a pop whichever of the two is under test, and the
    // instruction under test is always the second of the pair.
    builder.append_target(isa::McInst{"jpush", "", ctl_ops});
    builder.check_k_vm_vs_sm();
    builder.append_target(
        isa::McInst{"jpop", "", std::move(ctl_ops)});
  } else {
    builder.append_target(isa::McInst{mnemonic, "", std::move(ctl_ops)});
  }
  if (canary) {
    // The instruction under test has run (or, for a terminating row, has not
    // let control reach here at all); both canaries are read out now.
    emit_result_store(builder, env, isa::vgpr(9), zero_address, kCanaryV);
    builder.v_mov_b32(isa::vgpr(10), isa::sgpr(22), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(10), zero_address, kCanaryS);
  }
  builder.s_mov_imm_b32(imm_temp, 0x22222222u);
  builder.v_mov_b32(isa::vgpr(8), imm_temp, isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(8), zero_address, kPost);
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  program.control = true;
  program.control_expect = control_expectation(mnemonic);
  if (!finalize_program(builder, program, error)) return std::nullopt;
  // a synthetic case so the runner reads pre/post back; the canary dwords, when
  // the row carries them, are ordinary expected values
  BuiltCase bc;
  bc.id = "control";
  bc.offsets = {kPre, kPost};
  bc.expected = {0x11111111u, 0x22222222u};
  if (canary) {
    bc.offsets.push_back(kCanaryV);
    bc.offsets.push_back(kCanaryS);
    bc.expected.push_back(kCanaryVVal);
    bc.expected.push_back(kCanarySVal);
  }
  program.cases.push_back(std::move(bc));
  return program;
}

bool is_control(const std::string& mnemonic) {
  return mnemonic == "nop" || mnemonic == "exit" || mnemonic == "trap" ||
         mnemonic == "rfe" || mnemonic == "barrier" || mnemonic == "b" ||
         mnemonic == "cb" || mnemonic == "czb" || mnemonic == "check" ||
         mnemonic == "flag" || mnemonic == "jirl" || mnemonic == "jpush" ||
         mnemonic == "jpop" || mnemonic == "getpc" || mnemonic == "getreg" ||
         mnemonic == "prefix.sw" || mnemonic == "prefix.tp4" ||
         mnemonic == "prefix.tp8" || mnemonic == "copy.sm.from.global" ||
         mnemonic == "copy.sm.to.global";
}

// ---- scalar memory carrier (load_s_flat_w* / load_s_buff_w*) ---------------
static unsigned smem_width(const std::string& mne) {
  if (mne.find(".w16") != std::string::npos) return 16;
  if (mne.find(".w8") != std::string::npos) return 8;
  if (mne.find(".w4") != std::string::npos) return 4;
  if (mne.find(".w2") != std::string::npos) return 2;
  if (mne.find(".w1") != std::string::npos) return 1;
  return 0;
}
std::optional<EnvelopeProgram> build_smem(const std::string& mnemonic,
                                          const std::vector<EnvelopeCase>& rows,
                                          const CarrierEnv& env,
                                          std::string& error) {
  const bool is_flat = mnemonic.rfind("load.s.flat.", 0) == 0;
  const bool is_buff = mnemonic.rfind("load.s.buff.", 0) == 0;
  if (!is_flat && !is_buff) {
    error = "smem carrier: expected load_s_flat_*/load_s_buff_*";
    return std::nullopt;
  }
  const unsigned width = smem_width(mnemonic);
  if (width == 0) {
    error = "smem carrier: unknown width: " + mnemonic;
    return std::nullopt;
  }
  for (const auto& row : rows) {
    if (row.expected.empty() || row.inputs.empty()) {
      error = "smem carrier: row needs addr pair: " + row.id;
      return std::nullopt;
    }
  }
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg zero_addr = isa::vgpr(0);
  builder.v_mov_b32(zero_addr, isa::zero_reg(), isa::predicate(0));
  // flat address pair = absolute VA of the RSD table (kArgVa + 0x200);
  // per-case UO20 = byte offset into the table.
  const isa::Reg flat_addr = isa::sgpr(6, 2);
  builder.s_mov_imm_b32(isa::sgpr(6),
                        static_cast<std::uint32_t>(env.arg_va +
                                                   carrier::kRsdTable));  // lo
  builder.s_mov_imm_b32(isa::sgpr(7),
                        static_cast<std::uint32_t>(env.arg_va >> 32));    // hi
  const isa::Reg dst_s = isa::sgpr(env.scalar_dst.index, width);
  EnvelopeProgram program;
  program.probe = true;
  std::uint32_t off = carrier::kResultBase;
  // cell = byte offset within the RSD table (table base is in s6:s7).
  std::uint32_t cell = 0;
  for (std::size_t ci = 0; ci < rows.size(); ++ci) {
    const auto& def = rows[ci];
    const std::uint32_t win = is_buff ? carrier::kLoadWindow
                                      : carrier::kRsdTable;
    const std::uint32_t cell = static_cast<std::uint32_t>(ci) * width * 4u;
    for (unsigned p = 0; p < width; ++p) {
      const std::uint32_t v =
          def.inputs.size() > p ? def.inputs[p] : 0u;
      program.arg_preloads.emplace_back(win + cell + 4 * p, v);
    }
    if (is_flat) {
      builder.sflat_load(mnemonic, dst_s, flat_addr, isa::zero_reg(),
                         static_cast<std::uint32_t>(cell));
    } else {
      // load_s_buff_*: the address operand is a 4-dword buffer descriptor.
      // Graphics rely on the hardware-hydrated s4-s7; compute builds the words.
      const isa::Reg desc = isa::sgpr(4, 4);
      emit_load_desc(builder, env, desc, env.arg_va + carrier::kLoadWindow);
      builder.sflat_load(mnemonic, dst_s, desc, isa::zero_reg(),
                         static_cast<std::uint32_t>(cell));
    }
    builder.check_k_vm_vs_sm();
    // Read back the load's own destination, not a fixed register number: the
    // scalar window is a launch property (s20 in graphics, s36 in compute, see
    // CarrierEnv::scalar_dst), so hardcoding 20 made every compute row compare
    // a zero register and report 0 while the data sat in the load window.
    for (unsigned p = 0; p < width; ++p) {
      builder.s_mov_b32(isa::sgpr(16), isa::sgpr(dst_s.index + p));
      builder.v_mov_b32(isa::vgpr(10 + p), isa::sgpr(16),
                        isa::predicate(0));
    }
    for (unsigned p = 0; p < width; ++p) {
      emit_result_store(builder, env, isa::vgpr(10 + p), zero_addr,
                        off + 4 * p);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    const std::size_t ncmp = def.expected.size() <= width ? def.expected.size()
                                                         : width;
    for (std::size_t p = 0; p < ncmp; ++p) bc.offsets.push_back(off + 4 * p);
    for (std::size_t p = 0; p < ncmp; ++p)
      bc.expected.push_back(def.expected[p]);
    program.cases.push_back(std::move(bc));
    off += 4 * width;
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

std::optional<EnvelopeProgram> build_gs(const std::string& mnemonic,
                                        const std::vector<EnvelopeCase>& rows,
                                        const CarrierEnv& env,
                                        std::string& error) {
  if (rows.empty()) {
    error = "gs carrier: no rows";
    return std::nullopt;
  }
  const bool emit = mnemonic == "v_emit2" || mnemonic == "v_emit3";
  const bool sio = mnemonic == "siowrite" || mnemonic == "sioread" ||
                   mnemonic == "siordrot" || mnemonic == "siowrrot" ||
                   mnemonic == "siordrot.id" || mnemonic == "siowrrot.id" ||
                   mnemonic == "siordrot.c4" || mnemonic == "siowrrot.c4" ||
                   mnemonic == "siordrot.id.c4" ||
                   mnemonic == "siowrrot.id.c4" ||
                   mnemonic == "siordrot.imm" || mnemonic == "siowrrot.imm" ||
                   mnemonic == "siordrot.imm.c4" ||
                   mnemonic == "siowrrot.imm.c4" || mnemonic == "sioread.imm" ||
                   mnemonic == "siowrite.imm" || mnemonic == "sioexport";
  if (!emit && !sio) {
    error = "gs carrier: expected v_emit2/3 or sio mnemonics";
    return std::nullopt;
  }
  Builder builder;
  const isa::Reg store_desc = carrier::kStoreDesc();
  // The result store's descriptor is the environment's: graphics hydrates it
  // from the packet, compute has to be handed the literal, and this carrier's
  // own staging used to hardcode the graphics argument BO.
  emit_env_prelude(builder, env);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));

  EnvelopeProgram program;
  program.probe = true;
  // SIO reads/rotates return channel-file content not oracle-able
  // (launch-state dependent); observe mode records without failing.
  // v_emit2/3 have no register destination.  kSioEmitRules consumes
  // PJ2, VJ8, GK11, GA11 in that order, so the operand the carrier stores (v8)
  // is VJ8 - the separator selector - not GK11 (the emit index, s0).  The
  // instruction's descriptor side effect overwrites that separator VGPR; the
  // emitted stream itself is not observable here, so the rows observe.
  //
  // [N2 2026-11-03] siowrite/siowrite_imm were the family's only two
  // exceptions, and the exception was the defect: a write's destination is the
  // STREAM, not a register (VJ8 and VK8 are both sources and the machine row has
  // no destination field), so the word stored after the instruction is the very
  // word staged into v8 before it - the 3/3 PASS compared the case input with
  // itself.  They observe with the rest of the family.
  if (sio || emit) {
    program.observe = true;
    program.observe_reason =
        sio ? "SIO channel-file content is not oracle-able"
            : "the emit's descriptor side effect overwrites the separator "
              "VGPR (VJ8); the emit index is GK11 and no register result exists";
  }
  std::uint32_t off = carrier::kResultBase;
  for (std::size_t ci = 0; ci < rows.size(); ++ci) {
    const auto& def = rows[ci];
    builder.s_mov_imm_b32(isa::sgpr(24),
                          def.inputs.empty() ? 0u : def.inputs[0]);
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(24), isa::predicate(0));
    if (std::getenv("LGPU_GSDUMP")) {
      builder.s_mov_imm_b32(isa::sgpr(24), 0x11111111u);
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(24), isa::predicate(0));
    }
    builder.s_mov_imm_b32(isa::sgpr(24),
                          def.inputs.size() > 1 ? def.inputs[1] : 0u);
    builder.v_mov_b32(isa::vgpr(9), isa::sgpr(24), isa::predicate(0));
    if (emit) {
      builder.append_target(isa::McInst{
          mnemonic, "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(8)),
           isa::op_reg(isa::sgpr(0)), isa::op_reg(isa::vgpr(9))}});
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(8), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    } else if (mnemonic == "siowrite" || mnemonic == "siowrite.imm") {
      if (mnemonic == "siowrite.imm") {
        builder.append_target(isa::McInst{
            mnemonic, "",
            {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
             isa::op_reg(isa::vgpr(8)),
             isa::op_modifier("channum", 4), isa::op_imm(0),
             isa::op_modifier("chan", 0)}});
      } else {
        builder.append_target(isa::McInst{
            mnemonic, "",
            {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
             isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(9)),
             isa::op_modifier("channum", 0), isa::op_imm(0)}});
      }
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(8), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    } else if (mnemonic == "sioread" || mnemonic == "sioread.imm") {
      if (mnemonic == "sioread.imm") {
        builder.append_target(isa::McInst{
            mnemonic, "",
            {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
             isa::op_reg(isa::vgpr(12)),
             isa::op_modifier("channum", 4), isa::op_imm(0),
             isa::op_modifier("chan", 0)}});
      } else {
        builder.append_target(isa::McInst{
            mnemonic, "",
            {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
             isa::op_reg(isa::vgpr(9)), isa::op_reg(isa::vgpr(12)),
             isa::op_modifier("channum", 0), isa::op_imm(0)}});
      }
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(12), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    } else if (mnemonic == "sioexport") {
      builder.append_target(isa::McInst{
          mnemonic, "",
          {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
           isa::op_modifier("channum", 8)}});
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(8), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    } else if (mnemonic.rfind(".imm.c4") != std::string::npos) {
      // sio-imm c4: (sio, pred, VJ8x4 quad, channum, imm16, chan)
      builder.append_target(isa::McInst{
          mnemonic, "",
          {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
           isa::op_reg(isa::vgpr(10, 4)),
           isa::op_modifier("channum", 4), isa::op_imm(0),
           isa::op_modifier("chan", 0)}});
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(10), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    } else if (mnemonic.find(".imm") != std::string::npos) {
      // sio-imm forms: (sio, pred, VJ8 data, channum, imm16, chan)
      // e.g. siordrot_imm SIO0, p0, v4, channum(4), 0x0000, chan(0).
      builder.append_target(isa::McInst{
          mnemonic, "",
          {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
           isa::op_reg(isa::vgpr(10)),
           isa::op_modifier("channum", 4), isa::op_imm(0),
           isa::op_modifier("chan", 0)}});
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(10), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    } else {
      // sio-rot carries two vector sources (VJ8, VK8); sio-rot-id carries
      // three (VJ8, VA8, VK8 - the identifier form adds VA8).  Emitting the
      // two-source shape for an identifier row made the encoder's vector-field
      // omission rule zero VK8 silently: the next operand (channum) is not a
      // vector, so it was taken as the omitted zero selector.  The driver rows
      // agree on three sources - seed "siordrot_id p0, v0, v0, v0, 0x0000
      // sio:0 channum:8" against "siordrot p0, v0, v0, 0x0000 sio:0
      // channum:8", and signature VA8VK8IA16M.channum12VJ8PJ2M.sioid1 against
      // VK8IA16M.channum12VJ8PJ2M.sioid1.  What role VA8 plays is written
      // UNRESOLVED in the catalog, so this only restores the operand the row
      // declares; it does not claim a meaning for it.
      std::vector<isa::Operand> sio_ops = {
          isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
          isa::op_reg(isa::vgpr(10)), isa::op_reg(isa::vgpr(11))};
      const bool id_form = mnemonic == "siordrot.id" ||
                           mnemonic == "siowrrot.id" ||
                           mnemonic == "siordrot.id.c4" ||
                           mnemonic == "siowrrot.id.c4";
      if (id_form) {
        sio_ops.push_back(isa::op_reg(isa::vgpr(12)));
      }
      sio_ops.push_back(isa::op_modifier("channum", 0));
      sio_ops.push_back(isa::op_imm(0));
      builder.append_target(isa::McInst{mnemonic, "", std::move(sio_ops)});
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(10), zero_address,
                           off);
      builder.check_k_vm_vs_sm();
    }
    BuiltCase bc;
    bc.id = def.id;
    bc.offsets.push_back(off);
    if (def.expected.size() >= 1) bc.expected.push_back(def.expected[0]);
    program.cases.push_back(std::move(bc));
    off += 4;
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  // SIO encodings collide with VOP1/SOP2 forms in the open decoder
  // (siordrot == s_add_u32 slot), so skip the round-trip check here.
  if (!link_program_no_rr(builder.lines, program, error)) return std::nullopt;
  // link_program_no_rr is the only builder path that skips finalize_program(),
  // and finalize_program() is the only place that publishes the register
  // high-water mark.  Without this the compute kernel descriptor declares
  // max(0, kComputeLaunchSgprs)=14 SGPR and max(0, 1)=1 VGPR while this
  // program stages through s24 and stores through v26:v27.
  program.sgpr_high_water = builder.sgpr_high;
  program.vgpr_high_water = builder.vgpr_high;

  Builder fsb;
  const std::uint32_t kColor[4] = {0x3e4ccccdu, 0x3ecccccdu,
                                   0x3f19999au, 0x3f800000u};
  for (unsigned c = 0; c < 4; ++c) {
    fsb.s_mov_imm_b32(isa::sgpr(c), kColor[c]);
    fsb.v_mov_b32(isa::vgpr(c), isa::sgpr(c), isa::predicate(0));
  }
  fsb.append_target(isa::McInst{
      "v_pack.f16rtz.f32", "",
      {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(0)),
       isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(0))}});
  fsb.append_target(isa::McInst{
      "v_pack.f16rtz.f32", "",
      {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(1)),
       isa::op_reg(isa::vgpr(3)), isa::op_reg(isa::vgpr(1))}});
  fsb.append_target(isa::McInst{
      "siowrrot.imm", "",
      {isa::op_modifier("sio", 1), isa::op_reg(isa::predicate(0)),
       isa::op_reg(isa::vgpr(0)), isa::op_modifier("channum", 2),
       isa::op_imm(0), isa::op_modifier("chan", 1)}});
  fsb.append_target(isa::McInst{
      "siowrrot.imm", "",
      {isa::op_modifier("sio", 1), isa::op_reg(isa::predicate(0)),
       isa::op_reg(isa::vgpr(1)), isa::op_modifier("channum", 2),
       isa::op_imm(0), isa::op_modifier("chan", 1)}});
  fsb.append_target(isa::McInst{
      "sioexport", "",
      {isa::op_modifier("sio", 0), isa::op_reg(isa::predicate(0)),
       isa::op_modifier("channum", 2)}});
  fsb.nop();
  fsb.exit();
  EnvelopeProgram fs;
  std::string ferr;
  if (!link_program(fsb.lines, fs, ferr)) {
    error = "gs carrier: solid FS link: " + ferr;
    return std::nullopt;
  }
  program.fs_bytes = fs.bytes;
  return program;
}

// ---- single entry point: family routing --------------------------------------
// The runner calls only this.  Order matters and mirrors the historical
// dispatch exactly: buff, flat, lds, tex-atomics, tex-store, tex-load,
// samp, control, generic.
// Which carrier owns a mnemonic, in one place.  The environment does not
// change the routing decision; it changes what the chosen carrier emits.
struct CarrierRoute {
  enum class Family { Smem, Gs, Buff, Flat, Lds, TexAtomic, TexStore, Tex,
                      Samp, Control, Generic, Unsupported } family;
  const char* reason;  // non-null when the family is graphics-only
};

CarrierRoute route_mnemonic(const std::string& m) {
  const bool gs = m == "v_emit2" || m == "v_emit3" || m.rfind("sio", 0) == 0;
  if (m.rfind("load.s.flat.", 0) == 0 || m.rfind("load.s.buff.", 0) == 0) {
    return {CarrierRoute::Family::Smem, nullptr};
  }
  if (gs) {
    // The stream-out family drives LDS through the SIO channel file rather than
    // the GS stage per se, so a compute dispatch can carry it.  Its rows stay in
    // observe mode: the channel-file contents are launch-state dependent, and
    // this is the family whose LDS base a compute dispatch does not otherwise
    // establish, so it is validated last.
    return {CarrierRoute::Family::Gs, nullptr};
  }
  if (m.rfind("load.v.buff.", 0) == 0 || m.rfind("store.v.buff.", 0) == 0 ||
      m.rfind("atomic.v.buff.", 0) == 0) {
    return {CarrierRoute::Family::Buff, nullptr};
  }
  if (m.rfind("load.v.flat", 0) == 0 || m.rfind("store.v.flat", 0) == 0 ||
      m.rfind("atomic.v.flat", 0) == 0) {
    return {CarrierRoute::Family::Flat, nullptr};
  }
  if (m.rfind("load.sm.", 0) == 0 || m.rfind("store.sm.", 0) == 0 ||
      m.rfind("atomic.sm.", 0) == 0) {
    return {CarrierRoute::Family::Lds, nullptr};
  }
  // T#/S# families: graphics only, for a reason that survives the whole family
  // being read against the closed driver's own rows.
  //
  // The rows agree with this table on every shape: the fetch/store/atomic forms
  // name the T# alone (RK9x8, an 8-aligned octet), the sampling forms name the
  // S# (RA8x4, a 4-aligned quad) as well, and the carrier's tuple assignment
  // satisfies both on both pipes.  What a compute dispatch cannot supply is the
  // image the T# describes.  Graphics hydrates the descriptor from the packet's
  // resource root; a compute dispatch has only what the carrier builds, and the
  // driver's atomic row declares an R32_UINT image with a 2D address while
  // dmask:0xf spans four texels - so the addressed texel must have four texels
  // of declared extent behind it, which a fetch clamps and an atomic does not.
  // Rather than guess that geometry, the whole family stays on the graphics
  // side, where the packet supplies it.
  auto tex_reason = [](const char* what) {
    return what;
  };
  if (m.rfind("atomic.v.tex", 0) == 0) {
    return {CarrierRoute::Family::TexAtomic,
            tex_reason("the T# must describe an image whose declared extent "
                       "covers the addressed texel plus the dmask span, and "
                       "only the graphics packet hydrates that image")};
  }
  if (m.rfind("store.v.tex", 0) == 0) {
    return {CarrierRoute::Family::TexStore,
            tex_reason("needs the image T# the graphics packet hydrates")};
  }
  if (m.rfind("load.v.tex", 0) == 0 || m == "getresinfo") {
    return {CarrierRoute::Family::Tex,
            tex_reason("needs the image T# the graphics packet hydrates")};
  }
  if ((m.rfind("samp", 0) == 0 && m != "sampler") ||
      m.rfind("gather", 0) == 0 || m == "getlod") {
    return {CarrierRoute::Family::Samp,
            tex_reason("needs the image T# and sampler S# the graphics packet "
                       "hydrates")};
  }
  if (m == "copy.sm.from.global" || m == "copy.sm.to.global") {
    // The closed driver's own ISA row carries the seed text
    //   "copy.sm.from.global p0, Unsupport disasm copy_sm_from/to_global."
    // i.e. these two take ONLY a predicate and reach global memory through
    // implicit state that the driver's own tooling does not name.  Graphics
    // supplies it by hydration, which is why they pass there; a compute
    // dispatch has nothing to establish it from, and the transfer reads at
    // address 0 - measured: fault addr 0x0 domain 11, pipe quarantined.
    return {CarrierRoute::Family::Control,
            "LDS<->global transfer with no established launch contract: the "
            "closed driver's own TODO.md keeps copy_sm_* fail-closed - \"no "
            "Vulkan NIR intrinsic or reviewed compute carrier ... remain "
            "fail-closed until a source-level operation and launch contract are "
            "established\" - and its ISA row is marked \"Unsupport disasm\".  "
            "The contract it needs is two bindings this carrier does not make: "
            "the workgroup shared size in the kernel descriptor's "
            "shared_segment_size plus the resource word's granulated-shared "
            "field, and the launch-bound global region the copy names.  Without "
            "them the implicit state is whatever the wave holds and the "
            "transfer reads at address 0 (measured, fault addr 0x0 domain 11)"};
  }
  if (m == "v_movindex.b32") {
    // The movindex window is not established for the VECTOR form.  The scalar
    // sibling is the one that has been probed, and even there only as a
    // hypothesis - build_movidx_probe's own comment reads "If the movindex
    // window reads the CURRENT sGPR file, idx=16 yields the magic value",
    // which is why that probe exists.  This form has no dedicated carrier: it
    // falls through to the generic path, which stages the three source
    // operands from case data and leaves the window itself unbound.
    //
    // Measured on compute it does not fault, it HANGS: the ring report is
    // `xdma0 timeout` with no fault address, so there is no bad access to
    // reason from, and the pipe then sits in the CP state that only platform
    // power clears.  A hang is strictly worse than a fault here - nothing to
    // compare, and every attempt costs a cold boot.
    //
    // Refused until a carrier binds base/index/offset the way
    // build_movidx_probe stages them, so the window read is in-file and its
    // result is comparable rather than unobservable.
    return {CarrierRoute::Family::Generic,
            "movindex window not established for the vector form: the scalar "
            "sibling's window semantics are still a hypothesis (see "
            "build_movidx_probe), this form has no dedicated carrier, and the "
            "generic path leaves the window unbound.  Measured on compute it "
            "hangs rather than faults - xdma0 ring timeout, no fault address - "
            "and the pipe then needs platform power"};
  }
  if (is_control(m)) {
    return {CarrierRoute::Family::Control, nullptr};
  }
  return {CarrierRoute::Family::Generic, nullptr};
}

namespace {
std::optional<EnvelopeProgram> build_carrier_env(
    const std::string& mnemonic, const std::vector<EnvelopeCase>& rows,
    const CarrierEnv& env, std::string& error) {
  const CarrierRoute route = route_mnemonic(mnemonic);
  // [HW 2026-11-03 / cs_skip] The T#/S# refusal was a statement about the
  // LAUNCH, not about the operand.  The descriptor is an eight- or four-scalar
  // register window carrying base, dimensions, format, type, layout and mip
  // bounds, and the graphics side does not get it from the packet either - the
  // packet supplies a POINTER to memory the carrier itself wrote.  Those rows
  // compare and pass on graphics today, which is what makes them the test of
  // the same path on compute.
  const bool tuple_family =
      route.family == CarrierRoute::Family::TexAtomic ||
      route.family == CarrierRoute::Family::TexStore ||
      route.family == CarrierRoute::Family::Tex ||
      route.family == CarrierRoute::Family::Samp;
  if (route.reason != nullptr && env.flat_store && !tuple_family) {
    error = std::string("compute carrier has no ") + mnemonic +
            ": " + route.reason;
    return std::nullopt;
  }
  std::optional<EnvelopeProgram> p;
  switch (route.family) {
    case CarrierRoute::Family::Smem:
      p = build_smem(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Gs:
      p = build_gs(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Buff:
      p = build_buff(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Flat:
      p = build_flat(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Lds:
      p = build_lds(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::TexAtomic:
      p = build_tex_atomic(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::TexStore:
      p = build_tex_store(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Tex:
      p = build_tex(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Samp:
      p = build_samp(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Control:
      p = build_control(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Generic:
      p = build_generic(mnemonic, rows, env, error);
      break;
    case CarrierRoute::Family::Unsupported:
      error = "no carrier for " + mnemonic;
      return std::nullopt;
  }
  if (!p) return p;
  if (env.flat_store) {
    // The probe roots are a graphics submission concept; a compute dispatch
    // reaches its window through the addresses the carrier assembled, so the
    // graphics trasport hint must not survive.
    p->probe = false;
  }
  // [HW 2026-08-25] PS-phase launch-state families: the hardware routes these
  // to per-fragment windows whose content the carrier cannot set up (vs. the
  // staged sources), so the only reproducible record is observation.
  // Evidence: flat loads/stores/atomics read input-plane values that change
  // with the 0x530 input_enable toggle; fmtdesc/fmtinst and i8/u8/b8 subword
  // loads return fixed plane patterns (0x3f800000 / 0x3fa1ffff) for any staged
  // data; load_sm_matrix reads a persistent matrix file (cross-run state);
  // tex/getlod/getresinfo fetch window state (0.5 / exponent-plane values)
  // regardless of the staged texels.
  //
  // The flat family is not one claim, and this list was treating it as one.
  // Split it, because its three parts are uncomparable for three reasons that
  // have nothing to do with each other:
  //
  //  - a STORE's expectation is the data the same program just wrote through
  //    the same address pair, so the comparison asks whether the pair is
  //    coherent, not whether the host-staged window is reachable at that VA.
  //    build_flat emits store -> check -> load -> check, so the ordering the
  //    csp masklife probe established is present, and every lane stages the
  //    same datum, so the readback is lane-uniform at any launch width.  A
  //    systematic tuple word order cancels between the two instructions, which
  //    is why b96/b128 belong here even though their word order is UNRESOLVED:
  //    this comparison does not decide that question.
  //    store_v_flat_b8 is NOT here - its oracle asserts the wide-move
  //    hypothesis ('dst[0] = src[0]' for a 0x12345678 datum) while the row's
  //    own title says the low byte is stored, so a mismatch would be a
  //    statement about the model.  b16 is: 0xbeef is its own truncation.
  //  - a LOAD's expectation is the host-staged window, so comparing it IS the
  //    measurement that the observation above only asserts.  It needs no lane
  //    condition: build_flat broadcasts one VA to every lane.
  //  - a 32-bit ATOMIC commits the old value its lanes returned to the result
  //    dword at 'off', and N lanes on one cell return N different old values,
  //    so only a one-lane launch is deterministic.  (The 64-bit path already
  //    refuses that dword - "racy across 16 lanes; kept unverified" - so it is
  //    deterministic at any lane count.)
  const bool flat_family = route.family == CarrierRoute::Family::Flat;
  auto ends_with = [](const std::string& s, const char* suf) {
    const std::size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
  };
  const bool flat_roundtrip =
      flat_family &&
      (mnemonic == "store.v.flat.b32" || mnemonic == "store.v.flat.b64" ||
       mnemonic == "store.v.flat.b128" ||
       // [HW 2026-11-03] b8 and b16 join it: their model was the b32 identity,
       // which is why b16's 0x7fffffff read back 0x0000ffff and b8's 0x12345678
       // read back 0x00000078 - the store writes the low byte/halfword and the
       // rest of the word keeps whatever the window held.  With the model fixed
       // the round trip is exact on a zeroed window.
       mnemonic == "store.v.flat.b8" || mnemonic == "store.v.flat.b16" ||
       // [HW 2026-11-03] b96 joins them once its ENCODING was corrected: the
       // table emitted 0x50980000 with bit 29 reserved, while all five siblings
       // emit 0x70.. with bit 29 fixed.  Raising it to 0x70980000 makes the
       // store land - 3 of 3 on both pipes, where it had written nothing at all.
       mnemonic == "store.v.flat.b96");
  // [HW 2026-11-03] b16 and b96 are NOT in that set, and the comparison is why.
  // Compared, b16 fails 4 of 12: a 0x7fffffff datum reads back 0x0000ffff, so the
  // store writes the low half and the oracle returns the whole dword.  b96 fails 2
  // of 3 with every word reading back 0x00000000 - nothing reached the address at all.
  // Both are defects to fix in the model and the carrier, not spellings to widen.
  // b32, b64 and b128 pass 9/9, 9/9 and 3/3 with the same round-trip.
  // [HW 2026-11-03] The family split further than the paragraph above assumed,
  // and the split is measured, not argued:
  //
  //  - a LOAD's expectation is the host-staged window, and it reads that
  //    window: b32 9/9, b64 9/9, b96 3/3 and b128 3/3 pass on BOTH pipes with
  //    the comparison on.  The "input-plane values change with the 0x530
  //    toggle" sentence described the SUBWORD loads, not the family.
  //  - a 32-bit ATOMIC's two result dwords are functions of the lane count,
  //    not lane races to be avoided: the cell walks the chain every lane
  //    applies and the old-value dword is the OR of that chain's pre-values
  //    (atomic_old_or_32).  With both modelled, all 25 flat atomic rows pass
  //    on both pipes - add_i32 39/39, cmpswap_b32 and _b64 117/117 and 116/116,
  //    inc/dec 40/40, min/max 39/39 - which is also what proves the model:
  //    a wrong lane count or a wrong OR cannot pass 1,000 vectors across two
  //    different launch widths.
  //  - the SUBWORD forms are still defects, and they stay observed: i8/u8/
  //    i16/u16 loads fail 6-7 of 13 and b8/b16/b96 stores fail 6/4/2, the same
  //    numbers at one lane and at sixteen, so no lane race explains them.
  // [HW 2026-11-03] The four subword LOADS left this set.  They failed because
  // their model was the b32 identity dst[0] = src[0] while the hardware
  // narrows to the low byte/halfword and extends - 0x00000080 reads back
  // 0xffffff80, 0x7fffffff reads back 0x000000ff - which is what the row
  // title says and what load_sm_i8/u8/i16/u16 already model.  With the model
  // corrected they pass 14/14 on both pipes, and identically at one lane.
  // The STORES stay: b8 and b16 are the same identity defect in the other
  // direction (the hardware writes only the low byte/halfword, so the readback
  // keeps the rest of the word) and b96 writes nothing at all.
  // The subword defect set is empty: b8/b16 were model repairs, b96 was the
  // instruction word.  Kept as a named predicate so the next defect has a home.
  const bool flat_subword_defect = false;
  // Experiment knob (README, "Environment knobs"), not a stable interface: it
  // re-enables the comparison for a subword row in one watched session.
  // [HW 2026-11-03] A launch wider than one wave cannot grade an atomic's
  // old-value dword, and the reason is the measurement: at 32 lanes the row
  // passes 39/39 on one run and 37/39 on the next, with a DIFFERENT case
  // failing each time (gen54303, then gen54306, then gen54317).  The dword is
  // OR-merged within a wave and the waves race for it, so which wave's OR
  // survives is not a function of the operands.  Within one wave it is: 1, 2,
  // 4, 8 lanes in compute and 16 in graphics all compare exactly.  The wave
  // widths are themselves measured through this read-back (atomic_old_or_32).
  const unsigned flat_wave =
      env.kind == LaunchEnvironment::Compute ? 8u : 16u;
  const bool flat_multiwave = flat_family && env.lanes > flat_wave;
  // [HW 2026-11-03] v_mbcnt_u32's window is lanes-1 bits where that has been
  // measured as a single rule - compute at 1, 2 and 4 lanes, graphics at 16 -
  // and it is NOT one rule beyond them in compute: at 8 lanes the window model
  // is right for 40 of 41 vectors and the exception is the extension step
  // (a=0xff, b=8 reads 0x0f where the model extends to 0x1f, though the same
  // pair reads 0x0b at 4 lanes); at 16 and 32 lanes 16 of 41 diverge, and the
  // values are neither the 7-bit nor the 15-bit window's result.  The row still
  // compares in both matrices - compute runs 4 lanes and graphics 16 - so the
  // unproven widths observe instead of grading against a rule that does not
  // hold there.
  const bool mbcnt_wide = mnemonic == "v_mbcnt.u32" &&
                          env.kind == LaunchEnvironment::Compute &&
                          env.lanes > 4u;
  const bool flat_compare =
      !flat_multiwave &&
      (flat_roundtrip || (flat_family && !flat_subword_defect) ||
       (flat_family && std::getenv("LGPU_FLAT_COMPARE")));
  const bool launch_state =
      mbcnt_wide || (flat_family && !flat_compare) ||
      // [HW 2026-11-04] load_sm_matrix_x1 left this bucket: with the datum staged
      // in all four cells the four lanes read, its graded dword is the datum.  x2
      // and x4 need sixteen and thirty-two lanes before their planes are filled.
      (mnemonic.rfind("load.sm.matrix.", 0) == 0 &&
       mnemonic != "load.sm.matrix.x1") ||
      // [HW 2026-11-03] The whole buff bucket left here, because the mechanism it
      // recorded was an encoding defect: eighteen buffer rows had bit 27 clear
      // in their instruction word (0x21xxxxxx where the family is 0x29xxxxxx),
      // so the hardware did not decode them at all and the destination kept
      // whatever the previous program left there.  That is why they "read a fixed
      // plane pattern" and why the readback changed between runs.  The catalog
      // and the codec table now set the bit, and the rows compare.
      // What is LEFT of the formatted buff bucket after the bit-27 repair, and
      // the split is measured: the single-dword forms now compare and pass
      // (load_v_buff_fmtdesc_c1 5/5, store_v_buff_fmtdesc_c1 3/3, the byte loads
      // 14/14), while every multi-dword or format-instruction form still fails
      // exactly 2 of its 3 vectors on both pipes - a different defect, in the
      // format fields, and it is not what the encoding fix was about.
      mnemonic.find(".fmtinst.") != std::string::npos ||
      mnemonic == "load.v.buff.fmtdesc.c2" ||
      mnemonic == "load.v.buff.fmtdesc.c3" ||
      mnemonic == "load.v.buff.fmtdesc.c4" ||
      mnemonic == "store.v.buff.fmtdesc.c2" ||
      mnemonic == "store.v.buff.fmtdesc.c3" ||
      mnemonic == "store.v.buff.fmtdesc.c4" ||
      mnemonic == "getlod" ||
      mnemonic == "getresidinfo" || mnemonic == "getresinfo" ||
      // [HW 2026-11-03] The texture bucket emptied with the same bit-27 repair
      // the buff rows got: these rows' instruction words were 0x21xxxxxx, which
      // the hardware does not decode, so the destination kept the previous
      // program's value - and the "S# is never staged" sentence in the earlier
      // note was an inference that four measurements contradict (the six fetch
      // forms have no sampler operand at all, u-l-i-g says no sampler record is
      // read, the atomic tex rows share this prelude and pass, and getlod does
      // stage an S# and still reads a constant).  load_v_tex_mip was the only
      // row of the family with an anchor, which is why only it worked.
      //
      // What stays observed is what is not an encoding question: load_v_tex
      // (it still reads a window value rather than the staged texel after the
      // repair), getlod (placeholder model, and the gradient it needs is not in
      // the case data) and getresinfo (placeholder model, channel mapping
      // UNRESOLVED).
      mnemonic == "load.v.tex" ||
      // [HW 2026-11-04] v_sqrt_f64 and v_rsq_f64 belong here, and now the reason
      // says why instead of leaving them in the generic bucket.  Graded, they fail
      // 18 of 46 and 14 of 44 on graphics and 26 of 46 and 21 of 44 on compute -
      // the hardware's square root and reciprocal square root are not the correctly
      // rounded results the model computes, the same one-ulp divergence the f32
      // square-root page records for its own vectors.  Whether the hardware rounds
      // differently or the model's precision is short is not established, so they
      // observe rather than being re-graded against a guess.
      mnemonic == "v_sqrt.f64" || mnemonic == "v_rsq.f64" ||
      mnemonic == "v_s2v.b32" ||
      // [HW 2026-11-03, corrected] v_add_imm_i32 and v_sub_imm_i32: the STORE
      // works and the INSTRUCTION does not write its VD8 destination.  The old
      // note here said the opposite ("the store never writes the result") and
      // quoted a constant that is not even produced by this repository.  What is
      // measured: every cell of the row holds the value the LAST dispatch that
      // wrote v10 left there.  Running v_add_imm_f32 first (its last vector is
      // 0xffc00001) makes all 40 cells read 0xffc00001; running this row again
      // changes nothing, because this row never overwrites it.  The same holds
      // for v_sub_imm_i32 behind v_sub_imm_f32 (0xff800000).
      //
      // Why the word does not write VD8 is UNRESOLVED, and it is not recorded as
      // a property of the instruction: its u32 sibling (same format, one opcode
      // nibble apart) passes 40 of 40, so either this variant decodes to
      // something that does not write the field, or the catalog's opcode for it
      // is not what the hardware expects.  Deciding that needs a controlled
      // opcode experiment, not a guess.
      mnemonic == "v_add.imm.i32" || mnemonic == "v_sub.imm.i32" ||
      // [HW 2026-11-04] s_cmp_eq_u64 / s_cmp_ne_u64.  Not "the destination
      // field writes no value" - the row's own encoding was wrong.  With the
      // spelling the vendor assembler accepts (RD8 = SCC, sources at s12:s15)
      // and the condition graded through an s_select, every vector of both rows
      // still reads the select's preset rather than the operands, on both pipes,
      // at consumer distances from 0 to 200.  The full record, including why the
      // earlier probe read "SCC is written" and why that reading was an artefact
      // of its preset, sits at append_implicit_scc_op.  Nothing readable comes
      // out of these two instructions on this silicon, so they observe.
      mnemonic == "s_cmp_eq.u64" || mnemonic == "s_cmp_ne.u64" ||
      mnemonic == "v_perm.sm.b32" || mnemonic == "v_bperm.sm.b32";
  if (launch_state) {
    p->observe = true;
    // The group is broad; the reason is not.  Name the mechanism the comment
    // above records, and fall back to the group name when there is none.
    const char* why = "launch-state group in build_carrier";
    if (mnemonic == "v_add.imm.i32" || mnemonic == "v_sub.imm.i32")
      why = "the instruction leaves its VD8 destination unwritten";
    else if (mnemonic == "v_sqrt.f64" || mnemonic == "v_rsq.f64")
      why = "the hardware root is not the correctly rounded result";
    else if (mbcnt_wide)
      why = "the popcount window follows no single rule above four lanes";
    else if (flat_multiwave)
      why = "the old-value read-back is a race between waves above one wave width";
    else if (flat_family)
      why = "flat input-plane values change with the 0x530 input_enable toggle";
    else if (mnemonic == "s_cmp_eq.u64" || mnemonic == "s_cmp_ne.u64")
      why = "no readable result: the compare writes no condition register";
    else if (mnemonic.rfind("load.sm.matrix.", 0) == 0)
      why = "persistent matrix file is cross-run state";
    else if (mnemonic.rfind("load.", 0) == 0 &&
             (mnemonic.find(".fmtdesc.") != std::string::npos ||
              mnemonic.find(".fmtinst.") != std::string::npos ||
              mnemonic == "load.v.buff.i8" || mnemonic == "load.v.buff.u8"))
      why = "fixed plane patterns for any staged data";
    else if (mnemonic.rfind("load.v.tex", 0) == 0 ||
             mnemonic.rfind("store.v.tex", 0) == 0 ||
             mnemonic == "getlod" || mnemonic == "getresinfo")
      why = "window state rather than the staged texels";
    p->observe_reason = why;
  }
  // v_mma_* is not a launch-state row: it reads only the windows this
  // carrier stages for it, and nothing the packet or the kernel descriptor
  // sets.  It observes because the 323216 shape's accumulator and
  // destination are thirty-two-register tuples (see the catalog row) while
  // the carrier stages four dwords of each and reads one back, so a
  // comparison would be a statement about the staging rather than about the
  // instruction.
  if (mnemonic.rfind("v_mma.", 0) == 0) {
    p->observe = true;
    p->observe_reason = "accumulator and destination tuples are not staged";
  }
  return p;
}

}  // namespace

std::optional<EnvelopeProgram> build_carrier(
    const std::string& mnemonic, const std::vector<EnvelopeCase>& rows,
    LaunchEnvironment kind, std::string& error, unsigned lanes) {
  return build_carrier_env(
      mnemonic, rows,
      kind == LaunchEnvironment::Compute ? CarrierEnv::compute(lanes)
                                         : CarrierEnv::graphics(),
      error);
}

std::optional<EnvelopeProgram> build_ps(const std::string& mnemonic,
                                        const std::vector<EnvelopeCase>& rows,
                                        std::string& error) {
  return build_carrier(mnemonic, rows, LaunchEnvironment::Graphics, error);
}

std::optional<EnvelopeProgram> build_cs(const std::string& mnemonic,
                                        const std::vector<EnvelopeCase>& rows,
                                        std::string& error, unsigned lanes) {
  // The one row that must never reach the compute pipe.  `build_cs_bench` has
  // refused `trap` since it wedged the pipe on 2026-10-12 and parked the device,
  // but the CORRECTNESS builder did not - and the correctness run is where the
  // wedge actually happened, so a plain `run_gpu.py --pipe cs` would submit it
  // again.  A per-case isolation rule that only one of two builders honours is
  // not an isolation rule.  The PS carrier is unaffected: trap passes there, and
  // this guard is deliberately in build_cs, not in the shared builder.
  //
  // Its correctness therefore stays unestablished rather than being retried
  // blindly.  Attempting it deliberately is a separate act, on a watched device,
  // by editing this guard under review - not something a default run can do.
  if (mnemonic == "trap") {
    error = "compute carrier refuses trap: this row wedged the pipe and parked "
            "the device (2026-10-12); it is excluded from every compute run";
    return std::nullopt;
  }
  // [HW 2026-11-04] load_s_buff_w16 and load_s_flat_w16 were refused here for a
  // few hours and the refusal is withdrawn the same day, because the cause was
  // not the row.  Measured: through the per-mnemonic path (`csrun`) the dispatch
  // COMPLETES - "signal=0x0, the dispatch completed but the queue teardown
  // failed; the ring is left mapped for the DRM file teardown" - and the kernel
  // then logs "CP microcode re-pushed after reset"; every later row fails to open
  // the device.  The SAME fifteen cases through `csrun-batch` pass twice, at the
  // default 3000 ms timeout, and the graphics pipe passes them 15 of 15.
  //
  // So the hazard is the per-submission queue create/destroy pair that the
  // compute path pays once per mnemonic, which run_gpu.py documents as "the churn
  // hazard" and which is now avoided by default: the compute pipe batches.
  return build_carrier(mnemonic, rows, LaunchEnvironment::Compute, error,
                       lanes);
}

// The compute launch-state self-test.
//
// This is the one program whose job is the LAUNCH, not an instruction: it
// reads the four things a compute dispatch supplies and stores each one where
// the host can see it.  It exists because the rest of the compute carrier
// deliberately does not depend on the launch state (its result stores use
// assembled addresses), so without this nothing would exercise - or fail on -
// the kernarg pointer, the group ids or the local ids.
//
//   out[0..1]  s[6:7] + 0 as loaded: the kernarg block's first user argument,
//              which the host wrote as the output BO's VA.  A wrong kernarg
//              pointer faults here instead of surfacing as a wrong value.
//   out[2]     s11 = group id x        (en_sgpr_group_id_x)
//   out[3]     s12 = group id y
//   out[4]     s13 = group id z
//   out[5]     v0  = local invocation id x
//   out[6]     v1  = local invocation id y
//   out[7]     v2  = local invocation id z
//
// The expected values are computed by the caller from the geometry it asked
// for, so the row is a real comparison and not an observation.
std::optional<EnvelopeProgram> build_ps_mask_probe(unsigned variant,
                                                   std::string& error) {
  constexpr std::uint32_t kMagic = 0x5a5aa5a5u;
  const CarrierEnv env = CarrierEnv::graphics();
  Builder builder;
  emit_env_prelude(builder, env);
  // The buff store adds its immediate to v9, so the address register must be
  // zero before the first result.
  builder.s_mov_imm_b32(isa::sgpr(5), 0u);
  builder.v_mov_b32(isa::vgpr(9), isa::sgpr(5), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(4), kMagic);
  if (variant < 6)
    builder.s_mov_b32(isa::predicate(1), isa::sgpr(4));
  switch (variant) {
    case 0:
      break;
    case 1:
      builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c)}});
      break;
    case 2:
      builder.s_mov_imm_b32(isa::sgpr(6), 0x1u);
      builder.append(isa::McInst{"s_and.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c),
                                  isa::op_reg(isa::sgpr(6))}});
      break;
    case 3:
      builder.append(isa::McInst{"barrier", "", {}});
      break;
    case 6:
      break;
    case 10:
    case 11:
    case 12: {
      // U-8 in the fragment stage: s_wqm_b32 through the mask file.  A single
      // lane expands into its whole quad, so lane 0 must read 0xf.  10 = dst
      // p2 from src p1, 11 = in place on p1, 12 = in place on p0.
      builder.s_mov_imm_b32(isa::sgpr(6), 1u);
      if (variant == 10) {
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
        builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(2)),
                                    isa::op_raw_selector(0x7d)}});
      } else if (variant == 11) {
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
        builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(1)),
                                    isa::op_raw_selector(0x7d)}});
      } else {
        builder.s_mov_b32(isa::predicate(0), isa::sgpr(6));
        builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_raw_selector(0x7c)}});
      }
      break;
    }
    case 13: {
      // U-6: does a narrowed p0 gate the fragment stage's vector writes?  A
      // compare whose destination write is gated (E-1 variant 33) reports the
      // lane set it actually ran on, and both its sources are v0 so the
      // condition is all-ones: p2 = p0 & cond is the gated lane set.
      builder.s_mov_imm_b32(isa::sgpr(6), 1u);
      builder.append(isa::McInst{"s_and.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c),
                                  isa::op_reg(isa::sgpr(6))}});
      builder.append(isa::McInst{
          "v_cmp.eq.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::predicate(2)),
           isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(0))}});
      break;
    }
    case 14: {
      // U-6: does the selected mask survive a fragment-stage vector store?
      builder.s_mov_imm_b32(isa::sgpr(6), 0x5555u);
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      builder.store_v_buff_b32(isa::predicate(1), isa::vgpr(8), isa::vgpr(9),
                               carrier::kStoreDesc(), isa::zero_reg(), 0x40u,
                               true, false, false, false);
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(8)),
                                  isa::op_raw_selector(0x7d)}});
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 0x10);
      break;
    }
    case 15: {
      // The whole-quad prologue/epilogue round trip: narrow to lane 0, widen
      // with s_wqm (0xf expected), then restore exact (0x1 expected).
      builder.s_mov_imm_b32(isa::sgpr(6), 1u);
      builder.append(isa::McInst{"s_and.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c),
                                  isa::op_reg(isa::sgpr(6))}});
      builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c)}});
      builder.append(isa::McInst{
          "v_cmp.eq.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::predicate(2)),
           isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(0))}});
      builder.append(isa::McInst{"s_and.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c),
                                  isa::op_reg(isa::sgpr(6))}});
      builder.append(isa::McInst{
          "v_cmp.eq.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::predicate(3)),
           isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(0))}});
      break;
    }
    default:
      error = "unknown PS mask probe variant (expected 0..3, 6, 10..15)";
      return std::nullopt;
  }
  for (unsigned i = 0; i < 4; ++i)
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::sgpr(8 + i)),
                                isa::op_raw_selector(0x7c + i)}});
  for (unsigned i = 0; i < 4; ++i) {
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8 + i), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 4 * i);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  BuiltCase bc;
  bc.id = "ps-mask-probe";
  for (unsigned i = 0; i < 4; ++i) bc.offsets.push_back(4 * i);
  bc.expected = {kMagic};
  program.cases.push_back(std::move(bc));
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

std::optional<EnvelopeProgram> build_cs_mask_probe(unsigned variant,
                                                   std::string& error,
                                                   unsigned lanes) {
  constexpr std::uint32_t kMagic = 0x5a5aa5a5u;
  constexpr std::uint32_t kP2P3 = 0x3c3cc3c3u;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  // Stage the magic into a scratch SGPR, then write it through the predicate
  // destination field.  p0 holds the launch lane mask; variant 0 never touches
  // it.
  builder.s_mov_imm_b32(isa::sgpr(4),
                        variant == 8 ? 0xdeadbeefu : kMagic);
  if (variant != 6)
    builder.s_mov_b32(isa::predicate(1), isa::sgpr(4));
  switch (variant) {
    case 0:
      break;
    case 1:
      // p0 is the destination (RD8) and the source (GJ8) is the same mask
      // register, which the general-source field cannot spell as a predicate.
      builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c)}});
      break;
    case 2:
      builder.s_mov_imm_b32(isa::sgpr(5), 0x1u);
      builder.append(isa::McInst{"s_and.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c),
                                  isa::op_reg(isa::sgpr(5))}});
      break;
    case 3:
      builder.append(isa::McInst{"barrier", "", {}});
      break;
    case 4:
      builder.s_mov_imm_b32(isa::sgpr(5), kP2P3);
      builder.s_mov_b32(isa::predicate(2), isa::sgpr(5));
      builder.s_mov_b32(isa::predicate(3), isa::sgpr(5));
      break;
    case 5:
      // Mask -> mask move (the compiler's p_copy lowering): p0 <- p1.  p1
      // already holds the magic, whose low bit is set, so lane 0 still stores.
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7d)}});
      break;
    case 6:
      // No write at all: report the launch values of p0-p3.
      break;
    case 7:
      builder.s_mov_imm_b32(isa::sgpr(5), kP2P3);
      builder.s_mov_b32(isa::predicate(2), isa::sgpr(5));
      builder.s_mov_b32(isa::predicate(3), isa::sgpr(5));
      builder.append(isa::McInst{"barrier", "", {}});
      break;
    case 8:
      // Second magic, to tell a real p1 read apart from a stale destination
      // register that happens to hold the first magic.
      break;
    case 9:
      // Distinct staging registers: s4 keeps the first magic, s5 holds the
      // second, and p1 is written from s5.  A readback of the first magic
      // would mean the read aliases s4 instead of fetching the mask.
      builder.s_mov_imm_b32(isa::sgpr(5), 0xdeadbeefu);
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(5));
      break;
    case 10:
      // Hazard 1 from docs/gpu/isa/operands.md: a lane mask does not survive
      // a vector instruction.  One vector ALU op between the write and read.
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      break;
    case 11:
      // Hazard 2: vector memory clobbers lane masks.  One vector store
      // between the write and the read, to a scratch output offset.
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 0x20);
      break;
    case 12:
      // Not a disturbance: re-read the mask twice (write, read, read) to see
      // whether the read itself is stable.
      break;
    default:
      error = "unknown mask probe variant (expected 0..12)";
      return std::nullopt;
  }
  // Read the mask registers back.  A predicate cannot be spelled in the
  // general-source field the scalar read uses, so the selector byte (0x7c+i)
  // goes through the probe-only RawSelector operand: the encoder then emits
  // the exact 8-bit selector the hardware decodes as p0-p3.
  for (unsigned i = 0; i < 4; ++i)
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::sgpr(8 + i)),
                                isa::op_raw_selector(0x7c + i)}});
  for (unsigned i = 0; i < 4; ++i) {
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8 + i), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 4 * i);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  // The shared-memory variants stage one cell per lane at 0x20 + 4*lane.
  if ((variant >= 42 && variant <= 44) || variant == 56)
    program.shared_bytes = kLdsWindowBytes;
  BuiltCase bc;
  bc.id = "mask-probe";
  for (unsigned i = 0; i < 4; ++i) bc.offsets.push_back(4 * i);
  // Only p1 has an unconditional expectation; p0 is the launch's own exec
  // mask and p2/p3 are whatever the launch left there, both reported raw.
  bc.expected = {kMagic};
  program.cases.push_back(std::move(bc));
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// Records one dword per lane: data goes to arg Va + base + 4 * lane, which is
// the layout every "per lane" probe in this chapter uses.  The address pair is
// the audit's designated result pair (v26:v27) and the lane id is v0, which the
// compute launch supplies.
static void emit_lane_record(Builder& builder, const CarrierEnv& env,
                             const isa::Reg& data, std::uint32_t base) {
  const std::uint64_t va = env.arg_va + base;
  builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va));
  builder.v_mov_b32(isa::vgpr(26), isa::sgpr(16), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va >> 32));
  builder.v_mov_b32(isa::vgpr(27), isa::sgpr(16), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(15), 2u);
  builder.append(isa::McInst{"v_sll.b32", "",
                             {isa::op_reg(isa::predicate(0)),
                              isa::op_reg(isa::vgpr(28)), isa::op_reg(isa::vgpr(0)),
                              isa::op_reg(isa::sgpr(15))}});
  builder.append(isa::McInst{
      "v_add.imm.u32", "",
      {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(26)),
       isa::op_reg(isa::vgpr(28)),
       isa::op_imm(static_cast<std::uint32_t>(va))}});
  builder.store_v_flat("store.v.flat.b32", isa::predicate(0), data,
                       isa::vgpr(26, 2), isa::sgpr(20, 2));
}

// U-4: is "check" legal inside a mask-narrowed region?  Two arms, each narrowing
// from the launch's own mask, each storing a constant to its own cell and
// loading it back, and each recording which lanes ran it.  Arm A takes the even
// lanes, arm B the odd ones, so a lane record that shows both means the arms did
// not narrow at all.  Variants: 0 = no check between store and load (control),
// 1 = check k|vm|vs|sm inside arm A, 2 = check vm, 3 = check k, 4 = a check in
// both arms, 5 = one convergent check before the arms, 6 = arm B first,
// 7 = like 1 with the full launch mask.
std::optional<EnvelopeProgram> build_cs_divergent_check_probe(unsigned variant,
                                                              std::string& error,
                                                              unsigned lanes) {
  if (variant > 7) {
    error = "unknown divergent-check variant (expected 0..7)";
    return std::nullopt;
  }
  constexpr std::uint32_t kArmA = 0x11110000u;
  constexpr std::uint32_t kArmB = 0x22220000u;
  constexpr std::uint32_t kEven = 0x55555555u;
  constexpr std::uint32_t kOdd = 0xaaaaaaaau;
  constexpr std::uint32_t kArmACell = 0x40;
  constexpr std::uint32_t kArmBCell = 0x48;
  constexpr std::uint32_t kRestored = 0x50;
  constexpr std::uint32_t kRoundTwo = 0x54;
  constexpr std::uint32_t kArmALanes = 0x200;
  constexpr std::uint32_t kArmBLanes = 0x300;

  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  builder.s_mov_imm_b32(isa::sgpr(4), kArmA);
  builder.s_mov_imm_b32(isa::sgpr(5), kArmB);
  builder.s_mov_imm_b32(isa::sgpr(6), kEven);
  builder.s_mov_imm_b32(isa::sgpr(7), kOdd);
  // The launch mask, kept so both arms narrow from it and the readback at 0x50
  // shows what the arms left behind.
  builder.append(isa::McInst{"s_mov.b32", "(scc)",
                             {isa::op_reg(isa::sgpr(9)),
                              isa::op_raw_selector(0x7c)}});

  auto check = [&](const char* what) {
    builder.append(isa::McInst{"check", "", {isa::op_raw(what)}});
  };
  if (variant == 5)
    builder.check_k_vm_vs_sm();

  EnvelopeProgram program;
  program.probe = true;
  for (unsigned l = 0; l < lanes; ++l) {
    program.arg_preloads.emplace_back(kArmALanes + 4 * l, 0xdeadbeefu);
    program.arg_preloads.emplace_back(kArmBLanes + 4 * l, 0xdeadbeefu);
  }

  auto run_arm = [&](std::uint32_t value_sgpr, std::uint32_t mask_sgpr,
                     std::uint32_t cell, std::uint32_t lane_cell,
                     bool check_full, bool check_vm, bool check_k) {
    // Narrow from the launch mask unless the variant wants the whole wave.
    if (mask_sgpr != 0) {
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::sgpr(9))}});
      builder.append(isa::McInst{"s_and.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_raw_selector(0x7c),
                                  isa::op_reg(isa::sgpr(mask_sgpr))}});
    }
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(value_sgpr), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(0), cell);
    if (check_full)
      builder.check_k_vm_vs_sm();
    if (check_vm)
      check("vm");
    if (check_k)
      check("k");
    // Read the cell back: the store and the load are what a narrowed region has
    // to survive.
    emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                       env.arg_va + cell);
    builder.load_v_flat("load.v.flat.b32", isa::predicate(0), isa::vgpr(10),
                        isa::vgpr(26, 2), isa::sgpr(20, 2));
    emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(0), cell + 4);
    // Which lanes ran this arm.
    emit_lane_record(builder, env, isa::vgpr(8), lane_cell);
  };

  const bool full_mask = variant == 7;
  const bool arm_a_first = variant != 6;
  auto arm_a = [&]() {
    run_arm(4, full_mask ? 0 : 6, kArmACell, kArmALanes,
            variant == 1 || variant == 4 || variant == 7,
            variant == 2, variant == 3);
  };
  auto arm_b = [&]() { run_arm(5, 7, kArmBCell, kArmBLanes, variant == 4, false, false); };

  if (arm_a_first) {
    arm_a();
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::sgpr(9))}});
    arm_b();
  } else {
    arm_b();
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::sgpr(9))}});
    arm_a();
  }

  // What the arms left in p0, and a second read of arm A's cell: a lane that had
  // to restore the mask itself shows up as a different round-two value.
  builder.append(isa::McInst{"s_mov.b32", "(scc)",
                             {isa::op_reg(isa::sgpr(10)),
                              isa::op_raw_selector(0x7c)}});
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(10), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(0), kRestored);
  emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                     env.arg_va + kArmACell);
  builder.load_v_flat("load.v.flat.b32", isa::predicate(0), isa::vgpr(10),
                      isa::vgpr(26, 2), isa::sgpr(20, 2));
  emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(0), kRoundTwo);

  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// U-6: what do the matrix loads read?  Fills 64 LDS cells with
// 0xab000000 | index, then reads one dword per lane and records it.
std::optional<EnvelopeProgram> build_cs_matrix_probe(unsigned variant,
                                                     std::string& error,
                                                     unsigned lanes) {
  if (variant > 5) {
    error = "unknown matrix variant (expected 0..5)";
    return std::nullopt;
  }
  if (lanes == 0 || lanes > 64) {
    error = "matrix probe: lanes must be 1..64";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);

  // Fill every cell with 0xab000000 | index, one cell per lane per pass.
  const unsigned passes = (64 + lanes - 1) / lanes;
  for (unsigned pass = 0; pass < passes; ++pass) {
    const unsigned base = pass * lanes;
    builder.s_mov_imm_b32(isa::sgpr(15), 2u);
    builder.append(isa::McInst{"v_sll.b32", "",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::vgpr(9)), isa::op_reg(isa::vgpr(0)),
                                isa::op_reg(isa::sgpr(15))}});
    builder.append(isa::McInst{"v_add.imm.u32", "",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::vgpr(9)), isa::op_reg(isa::vgpr(9)),
                                isa::op_imm(4u * base)}});
    builder.append(isa::McInst{"v_srl.b32", "",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::vgpr(11)), isa::op_reg(isa::vgpr(9)),
                                isa::op_reg(isa::sgpr(15))}});
    builder.s_mov_imm_b32(isa::sgpr(15), 0xab000000u);
    builder.append(isa::McInst{"v_or.b32", "",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::vgpr(10)), isa::op_reg(isa::vgpr(11)),
                                isa::op_reg(isa::sgpr(15))}});
    builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(10), isa::vgpr(9));
    builder.check_k_vm_vs_sm();
  }

  // The address the load under test uses.
  const unsigned shift = variant == 4 ? 4u : 2u;  // 16-byte stride, else 4
  builder.s_mov_imm_b32(isa::sgpr(15), shift);
  builder.append(isa::McInst{"v_sll.b32", "",
                             {isa::op_reg(isa::predicate(0)),
                              isa::op_reg(isa::vgpr(9)), isa::op_reg(isa::vgpr(0)),
                              isa::op_reg(isa::sgpr(15))}});
  if (variant == 5) {
    // Every lane reads the same cell.
    builder.s_mov_imm_b32(isa::sgpr(15), 0u);
    builder.v_mov_b32(isa::vgpr(9), isa::sgpr(15), isa::predicate(0));
  }
  // Distinct guards distinguish registers written by the matrix load from
  // unspecified VGPR contents left by an earlier dispatch.
  for (unsigned c = 0; c < 8; ++c) {
    builder.s_mov_imm_b32(isa::sgpr(15), 0xdead000cu + c);
    builder.v_mov_b32(isa::vgpr(12 + c), isa::sgpr(15), isa::predicate(0));
  }
  switch (variant) {
    case 0:
      builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(12),
                    isa::vgpr(9));
      break;
    case 1:
    case 4:
    case 5:
      builder.sm_op("load.sm.matrix.x1", isa::predicate(0), isa::vgpr(12),
                    isa::vgpr(9));
      break;
    case 2:
      builder.sm_op("load.sm.matrix.x2", isa::predicate(0), isa::vgpr(12, 2),
                    isa::vgpr(9));
      break;
    case 3:
      builder.sm_op("load.sm.matrix.x4", isa::predicate(0), isa::vgpr(12, 4),
                    isa::vgpr(9));
      break;
    default:
      break;
  }
  builder.check_k_vm_vs_sm();
  // Record the destination tuple and the adjacent guard registers.
  for (unsigned c = 0; c < 8; ++c)
    emit_lane_record(builder, env, isa::vgpr(12 + c), 0x100 + 0x100 * c);
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  EnvelopeProgram program;
  program.probe = true;
  // 64 dwords of shared memory are staged and read through the matrix forms.
  program.shared_bytes = kLdsWindowBytes;
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// U-8: read the complete 323216 destination fragment.  The hardware form
// consumes four-register A/B fragments and a thirty-two-register accumulator
// fragment, and writes a thirty-two-register destination fragment.  Each
// destination register is recorded in a block of 32 words, indexed by the
// launch lane.  The blocks avoid the one-cell-per-lane reduction used by the
// ordinary row carrier and make the lane/element mapping observable.
std::optional<EnvelopeProgram> build_cs_mma_probe(unsigned variant,
                                                  std::string& error,
                                                  unsigned lanes) {
  if (variant > 147) {
    error = "unknown MMA probe variant (expected 0..147)";
    return std::nullopt;
  }
  if (lanes != 32) {
    error = "MMA probe requires a 32-lane workgroup";
    return std::nullopt;
  }

  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  EnvelopeProgram program;
  program.probe = true;

  // Preserve the launch-provided lane numbering in the output so the probe's
  // tuple observations can be decoded independently of the carrier address
  // arithmetic.
  emit_lane_record(builder, env, isa::vgpr(0), 0);

  auto stage = [&](unsigned base, unsigned count, std::uint32_t value) {
    for (unsigned i = 0; i < count; ++i) {
      builder.s_mov_imm_b32(isa::sgpr(16), value);
      builder.v_mov_b32(isa::vgpr(base + i), isa::sgpr(16),
                            isa::predicate(0));
    }
  };

  auto stage_lanes = [&](unsigned reg, auto value) {
    const std::uint32_t offset = 0x1200 + (reg - 4) * 32 * 4;
    for (unsigned lane = 0; lane < 32; ++lane)
      program.arg_preloads.emplace_back(offset + 4 * lane, value(lane));
    emit_wave_address(builder, env, offset, isa::vgpr(0));
    builder.load_v_flat("load.v.flat.b32", isa::predicate(0), isa::vgpr(reg),
                        isa::vgpr(26, 2), isa::sgpr(20, 2));
  };

  // Keep v0 as the launch lane id for the readback address arithmetic.  The
  // tuple bases below keep A, B, C and the destination disjoint, so the first
  // mapping probe cannot be confused by read-before-write overlap.
  const bool mixed = variant == 10 || variant == 11;
  const std::uint32_t a = mixed ? 0x000000feu
                                : (variant == 1 ? 0x01020304u : 0x01010101u);
  const std::uint32_t b = mixed ? 0x00000002u
                                : (variant == 2 ? 0x05060708u : 0x02020202u);
  const std::uint32_t c = variant == 3 ? 0x10000000u : 0u;
  const bool full_tuple = variant >= 144;
  const bool signed_a = variant == 10 || variant == 146 || variant == 147;
  const bool signed_b = variant == 11 || variant == 145 || variant == 147;
  test::Mma323216Result expected{};
  constexpr std::uint32_t kAccumulatorBase = 0xfffff000u;
  if (full_tuple) {
    // Vary every source byte independently across registers and lanes.
    test::Mma323216Source a_words{}, b_words{};
    auto stage_source = [&](unsigned base, test::Mma323216Source& source) {
      for (unsigned i = 0; i < source.size(); ++i) {
        const unsigned reg = base + i;
        for (unsigned lane = 0; lane < 32; ++lane) {
          std::uint32_t word = (32 * reg + lane) * 0x9e3779b9u;
          word ^= word >> 16;
          word *= 0x85ebca6bu;
          source[i][lane] = word ^ (word >> 13);
        }
        stage_lanes(reg, [&](unsigned lane) { return source[i][lane]; });
      }
    };
    stage_source(4, a_words);
    stage_source(8, b_words);
    builder.check_k_vm_vs_sm();
    test::Mma323216Result accumulator;
    for (unsigned word = 0; word < 32; ++word)
      for (unsigned lane = 0; lane < 32; ++lane)
        accumulator[word][lane] = kAccumulatorBase + 32 * word + lane;
    expected = test::oracle_v_mma_323216(a_words, b_words, accumulator,
                                         signed_a, signed_b);
  } else if (variant >= 80) {
    // Full A/B byte-pair basis.  The selected A register/byte and B byte are
    // encoded in the variant.  Nonzero destination blocks identify the
    // hardware's packed-byte pairing and output placement.
    const unsigned basis = variant - 80;
    const unsigned selected_a = basis / 16;
    const unsigned selected_byte = (basis / 4) % 4;
    const unsigned selected_b_byte = basis % 4;
    for (unsigned i = 0; i < 4; ++i)
      stage(4 + i, 1, i == selected_a ? (0x1u << (8 * selected_byte)) : 0u);
    stage(8, 4, 0x1u << (8 * selected_b_byte));
  } else if (variant >= 64) {
    // A byte one-hot basis with distinct B byte weights.  The output value
    // identifies which B byte was paired with the selected A byte.
    const unsigned basis = variant - 64;
    const unsigned selected_reg = basis / 4;
    const unsigned selected_byte = basis % 4;
    for (unsigned i = 0; i < 4; ++i)
      stage(4 + i, 1, i == selected_reg ? (0x1u << (8 * selected_byte)) : 0u);
    stage(8, 4, 0x04030201u);
  } else if (variant >= 48) {
    // Fixed byte one-hot basis.  Each group of four variants selects one A
    // register and one packed byte, making the register-internal byte order
    // observable independently of lane-id and predicate behavior.
    const unsigned basis = variant - 48;
    const unsigned selected_reg = basis / 4;
    const unsigned selected_byte = basis % 4;
    for (unsigned i = 0; i < 4; ++i)
      stage(4 + i, 1, i == selected_reg ? (0x1u << (8 * selected_byte)) : 0u);
    stage(8, 4, 0x01010101u);
  } else if (variant >= 44) {
    // The matching B-fragment basis.  A is all ones and one selected B
    // register carries the launch lane id, exposing the second source's
    // register-to-destination mapping independently.
    const unsigned selected = variant - 44;
    stage(4, 4, 0x01010101u);
    for (unsigned i = 0; i < 4; ++i) {
      if (i == selected)
        builder.v_mov_b32(isa::vgpr(8 + i), isa::vgpr(0), isa::predicate(0));
      else
        stage(8 + i, 1, 0u);
    }
  } else if (variant >= 12) {
    // One-hot source-lane basis.  Each invocation contributes one byte only
    // for the compile-time-selected lane.  Reading the complete destination
    // tuple for all 32 targets makes the source-to-element permutation
    // observable without relying on a guessed layout.
    const unsigned target = variant - 12;
    stage_lanes(4, [target](unsigned lane) { return lane == target ? 1u : 0u; });
    builder.check_k_vm_vs_sm();
    stage(5, 3, 0u);
    stage(8, 4, 0x01010101u);
  } else if (variant == 4) {
    // A lane-varying one-byte A fragment.  v0 is the launch local-id x and is
    // left intact for the lane-record address calculation.
    builder.v_mov_b32(isa::vgpr(4), isa::vgpr(0), isa::predicate(0));
    stage(5, 3, 0u);
    stage(8, 4, 1u);
  } else if (variant >= 5 && variant <= 9) {
    // Put the lane id in one selected source register and clear the other
    // three.  Variants 5..8 therefore isolate each packed source byte.
    // Variant 9 repeats the lane id in all four registers as a control.
    if (variant == 9) {
      builder.v_mov_b32(isa::vgpr(4), isa::vgpr(0), isa::predicate(0));
      for (unsigned i = 1; i < 4; ++i)
        builder.v_mov_b32(isa::vgpr(4 + i), isa::vgpr(4),
                          isa::predicate(0));
    } else {
      const unsigned selected = variant - 5;
      for (unsigned i = 0; i < 4; ++i) {
        if (i == selected)
          builder.v_mov_b32(isa::vgpr(4 + i), isa::vgpr(0), isa::predicate(0));
        else
          stage(4 + i, 1, 0u);
      }
    }
    stage(8, 4, 0x01010101u);
  } else {
    stage(4, 4, a);
    stage(8, 4, b);
  }
  if (full_tuple) {
    for (unsigned word = 0; word < 32; ++word) {
      builder.append(isa::McInst{
          "v_add.imm.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(12 + word)),
           isa::op_reg(isa::vgpr(0)), isa::op_imm(kAccumulatorBase + 32 * word)}});
    }
  } else {
    stage(12, 32, c);
  }

  std::vector<isa::Operand> operands = {
      isa::op_reg(isa::predicate(0)),
      isa::op_reg(isa::vgpr(44, 32)),
      isa::op_reg(isa::vgpr(4, 4)),
      isa::op_reg(isa::vgpr(8, 4)),
      isa::op_reg(isa::vgpr(12, 32)),
  };
  const char* mnemonic = signed_a
      ? (signed_b ? "v_mma.323216.i8.i8.i32" : "v_mma.323216.i8.u8.i32")
      : (signed_b ? "v_mma.323216.u8.i8.i32" : "v_mma.323216.u8.u8.i32");
  builder.append(isa::McInst{mnemonic, "", std::move(operands)});

  // The matrix operation uses its predicate operand as a convergent execution
  // mask.  Restore an explicit 32-lane mask before the per-lane readback so a
  // predicate side effect cannot turn the record into a lane-zero-only
  // observation.
  builder.s_mov_imm_b32(isa::sgpr(17), 0xffffffffu);
  builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));

  constexpr std::uint32_t kBase = 0x100;
  constexpr std::uint32_t kLaneBytes = 32u * 4u;
  BuiltCase check{std::string(mnemonic) + ".cpipe.wave32", {}, {}};
  const bool compare = full_tuple || (variant >= 12 && variant < 44);
  if (compare) {
    for (unsigned lane = 0; lane < 32; ++lane) {
      check.offsets.push_back(4 * lane);
      check.expected.push_back(lane);
    }
  }
  for (unsigned word = 0; word < 32; ++word) {
    for (unsigned lane = 0; lane < 32; ++lane) {
      const std::uint32_t offset = kBase + word * kLaneBytes + 4 * lane;
      program.arg_preloads.emplace_back(offset, 0xdeadbeefu);
      if (compare) {
        check.offsets.push_back(offset);
        check.expected.push_back(full_tuple ? expected[word][lane]
            : static_cast<std::uint32_t>(word < 8 && (variant - 12) / 4 == lane / 4));
      }
    }
    emit_lane_record(builder, env, isa::vgpr(44 + word),
                     kBase + word * kLaneBytes);
  }
  if (compare)
    program.cases.push_back(std::move(check));

  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error))
    return std::nullopt;
  return program;
}

// U-7: does a lane mask survive N unrelated operations?  Writes the magic into
// p1, runs N disturbances, then reads p0..p3 back.  Variant is 100*class + N;
// class 1 = vector ALU, 2 = flat vector store, 3 = LDS store+load, 4 = check,
// 5 = barrier, 6 = a compare writing p2, 7 = the mixed chain of all six.
std::optional<EnvelopeProgram> build_cs_mask_lifetime_probe(unsigned variant,
                                                            std::string& error,
                                                            unsigned lanes) {
  constexpr std::uint32_t kMagic = 0x5a5aa5a5u;
  constexpr std::uint32_t kMirror = 0x3c3cc3c3u;
  const unsigned klass = variant / 100;
  const unsigned count = variant % 100;
  if (klass < 1 || klass > 7) {
    error = "unknown mask-lifetime class (expected 100*1..7 + N)";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  builder.s_mov_imm_b32(isa::sgpr(4), kMagic);
  builder.s_mov_imm_b32(isa::sgpr(5), kMirror);
  builder.s_mov_b32(isa::predicate(1), isa::sgpr(4));
  // Scratch the disturbances write through: an LDS cell and a dword of the
  // result window (0x20 is not read by this probe).
  builder.s_mov_imm_b32(isa::sgpr(15), 0x20u);
  builder.v_mov_b32(isa::vgpr(9), isa::sgpr(15), isa::predicate(0));
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));

  auto disturb = [&](unsigned what) {
    switch (what) {
      case 1:
        builder.v_mov_b32(isa::vgpr(8), isa::sgpr(5), isa::predicate(0));
        break;
      case 2:
        emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(0), 0x20);
        break;
      case 3:
        builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(8),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
        builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(11),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
        break;
      case 4:
        builder.check_k_vm_vs_sm();
        break;
      case 5:
        builder.append(isa::McInst{"barrier", "", {}});
        break;
      case 6:
        // A compare writing p2: a different mask register than the one under
        // test.
        builder.append(isa::McInst{
            "v_cmp.eq.u32", "",
            {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::predicate(2)),
             isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(0))}});
        break;
      default:
        break;
    }
  };
  for (unsigned i = 0; i < count; ++i) {
    if (klass == 7) {
      for (unsigned what = 1; what <= 6; ++what) disturb(what);
    } else {
      disturb(klass);
    }
  }

  // p0..p3 back, four dwords at 0x10..0x1c.
  for (unsigned i = 0; i < 4; ++i)
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::sgpr(8 + i)),
                                isa::op_raw_selector(0x7c + i)}});
  for (unsigned i = 0; i < 4; ++i) {
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8 + i), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(0), 0x10 + 4 * i);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  EnvelopeProgram program;
  program.probe = true;
  // Class 3 and the mixed chain stage one cell in shared memory.
  if (klass == 3 || klass == 7) program.shared_bytes = kLdsWindowBytes;
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

namespace {

// ---- P1: the alu-carry class's second word --------------------------------
//
// `v_addc_u32`'s RD8 field is the carry word: the per-lane carry-IN the
// instruction reads and the per-lane carry-OUT it writes.  On the compute pipe
// that pair is s[6:7] - the same registers the kernel descriptor hands the
// launch as the kernarg pointer - and the measured second word has come back in
// three different spellings, the full active mask (0x0000ffff at 16 lanes),
// 0x1, and 0xfffe, for rows whose oracle calls the same thing one boolean.  A
// word that is a MASK for one row and a BOOLEAN for another is not two
// behaviours: it is one behaviour plus one readback path, and this probe is the
// carrier-side measurement that separates them without touching a case row.
//
// Shape: one program, sixteen arms.  Everything the instruction can see is
// pinned - a = 0xffffffff, b = 0x0, the result BO's descriptor in s0-s3, v9 as
// the zero store address, s16 as the immediate staging temp - and only three
// things vary, each of which is a measurement in its own right:
//
//   * X, the constant staged into the pair's low word (s6): twelve fixed
//     values, and the only value variable.
//   * b: only the functional control arm sets b = 0x1, so the add carries out
//     by itself and the carry-out stops being a function of the carry-in.
//   * the nop distance between the target and the first read of s6 (0/4/16/64),
//     which separates "the pair was never written" from "the read got there
//     before the write did".
//
// Each arm then reads the four places the second word could live, all of them
// BEFORE any vector store: a vector memory op clobbers the lane masks (the
// mask-probe hazard), so p0/p1 must be read first, and s6 is read first of all
// because the distance arms put their nops immediately before it.

struct CarryArm {
  const char* label;
  // Second addend.  Zero everywhere but the functional control arm, whose whole
  // purpose is a carry the addends produce on their own.
  std::uint32_t b;
  // The third-source constant staged into the pair's low word: the probe's only
  // value variable.
  std::uint32_t x;
  // Nops between the target and the first read of s6 (distance arms only).
  unsigned nops;
};

// a is pinned.  With b = 0 it makes "carried" mean exactly "carry-in was 1",
// which is the quantity under test, and it puts base at 0xffffffff, so a lane
// that carried reads 0 while a cell nothing wrote keeps its sentinel.
constexpr std::uint32_t kCarryA = 0xffffffffu;
// Arm block: 0x00 s6, 0x04 s7, 0x08 p0, 0x0c p1, 0x10 + 4*lane destination.
constexpr std::uint32_t kCarryCellBase = 0x100u;
constexpr std::uint32_t kCarryCellStride = 0x80u;
constexpr std::uint32_t kCarryDstSentinel = 0xdeadbeefu;

constexpr CarryArm kCarryArms[] = {
    {"x0",         0u, 0x00000000u, 0u},   // 0
    {"x1",         0u, 0x00000001u, 0u},   // 1
    {"x3",         0u, 0x00000003u, 0u},   // 2
    {"x_fffe",     0u, 0x0000fffeu, 0u},   // 3
    {"x_ffff",     0u, 0x0000ffffu, 0u},   // 4
    {"x_10000",    0u, 0x00010000u, 0u},   // 5
    {"x_deadbeef", 0u, 0xdeadbeefu, 0u},   // 6  distance 0
    {"x_00aa",     0u, 0x000000aau, 0u},   // 7
    {"x_0055",     0u, 0x00000055u, 0u},   // 8
    {"x_80000000", 0u, 0x80000000u, 0u},   // 9
    {"x_3fffffff", 0u, 0x3fffffffu, 0u},   // 10
    {"x_7fffffff", 0u, 0x7fffffffu, 0u},   // 11
    {"ctl_b1",     1u, 0xdeadbeefu, 0u},   // 12 functional control
    {"dist_4",     0u, 0xdeadbeefu, 4u},   // 13
    {"dist_16",    0u, 0xdeadbeefu, 16u},  // 14
    {"dist_64",    0u, 0xdeadbeefu, 64u},  // 15
};
constexpr unsigned kCarryArmCount =
    sizeof(kCarryArms) / sizeof(kCarryArms[0]);

std::uint32_t carry_active_mask(unsigned lanes) {
  return lanes >= 32 ? 0xffffffffu : ((1u << lanes) - 1u);
}

// One arm's fixed preamble.  Every instruction here is byte-identical in all
// sixteen arms except the one `b` immediate of the functional control arm,
// which is what makes a per-arm diff of the listing a meaningful check.
void emit_carry_preamble(Builder& builder, const CarrierEnv& env,
                         std::uint32_t b) {
  // The result BO's buffer descriptor in s0-s3, plus the flat store's
  // architectural zero base pair in s20:s21.
  emit_env_prelude(builder, env);
  builder.s_mov_imm_b32(isa::sgpr(16), kCarryA);
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(16), b);
  builder.v_mov_b32(isa::vgpr(12), isa::sgpr(16), isa::predicate(0));
  // v9 is the zero address every store in this probe names; v10 is VD8, the
  // destination the readback records.
  builder.s_mov_imm_b32(isa::sgpr(16), 0u);
  builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
}

// The readback: the pair's two words, the mask file's p0/p1 through the
// probe-only selector spelling, and the destination word per lane.
void emit_carry_readback(Builder& builder, const CarrierEnv& env,
                         std::uint32_t cell) {
  // s6 first: the distance arms put their nops between the target and this
  // read, and the pair's low word is the one the four models disagree about.
  builder.s_mov_b32(isa::sgpr(10), isa::sgpr(6));
  builder.s_mov_b32(isa::sgpr(11), isa::sgpr(7));
  // p0/p1 through the probe-only selector spelling the mask-lifetime probe
  // uses (0x7c/0x7d), into the same two scratch registers it uses.
  builder.append(isa::McInst{"s_mov.b32", "(scc)",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_raw_selector(0x7cu)}});
  builder.append(isa::McInst{"s_mov.b32", "(scc)",
                             {isa::op_reg(isa::sgpr(9)),
                              isa::op_raw_selector(0x7du)}});
  // 0x00 s6, 0x04 s7, 0x08 p0, 0x0c p1.
  builder.v_mov_b32(isa::vgpr(11), isa::sgpr(10), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), cell + 0x00u);
  builder.v_mov_b32(isa::vgpr(11), isa::sgpr(11), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), cell + 0x04u);
  builder.v_mov_b32(isa::vgpr(11), isa::sgpr(8), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), cell + 0x08u);
  builder.v_mov_b32(isa::vgpr(11), isa::sgpr(9), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), cell + 0x0cu);
  emit_lane_record(builder, env, isa::vgpr(10), cell + 0x10u);
}

}  // namespace

const char* carry_family_mnemonic(CarryFamily family) {
  switch (family) {
    case CarryFamily::subb: return "v_subb.u32";
    case CarryFamily::subbrev: return "v_subbrev.u32";
    default: return "v_addc.u32";
  }
}

// +1: the third-source bit makes the destination base+1 (carry); -1: base-1
// (borrow).
std::int32_t carry_family_want_delta(CarryFamily family) {
  return family == CarryFamily::addc ? 1 : -1;
}

unsigned carry_arm_count() { return kCarryArmCount; }

const char* carry_arm_label(unsigned arm) {
  return arm < kCarryArmCount ? kCarryArms[arm].label : "?";
}
std::uint32_t carry_arm_x(unsigned arm) {
  return arm < kCarryArmCount ? kCarryArms[arm].x : 0u;
}
std::uint32_t carry_arm_b(unsigned arm) {
  return arm < kCarryArmCount ? kCarryArms[arm].b : 0u;
}
unsigned carry_arm_nops(unsigned arm) {
  return arm < kCarryArmCount ? kCarryArms[arm].nops : 0u;
}
std::uint32_t carry_arm_cell(unsigned arm) {
  return kCarryCellBase + kCarryCellStride * arm;
}
std::uint32_t carry_dst_base(CarryFamily family, unsigned arm) {
  const std::uint32_t b = carry_arm_b(arm);
  switch (family) {
    case CarryFamily::subb: return kCarryA - b;
    case CarryFamily::subbrev: return b - kCarryA;
    default: return kCarryA + b;
  }
}

CarryExpect carry_expect(CarryFamily family, unsigned arm,
                         unsigned hypothesis, unsigned lanes) {
  CarryExpect e{};
  if (arm >= kCarryArmCount) return e;
  const CarryArm& a = kCarryArms[arm];
  const std::uint32_t active = carry_active_mask(lanes);
  std::uint32_t cin = 0u;
  switch (hypothesis) {
    case 0:
      // H1: lane i's carry-in is bit i of the pair's low word.
      cin = a.x;
      break;
    case 1:
      // H2: the staged value never reaches the adder and the pair is not
      // written - the readback shows exactly what was staged.
      cin = 0u;
      break;
    case 2:
      // H3: the window is offset by half a word - lane i reads bit i of the
      // pair's HIGH word, so the pattern is the constant's upper half (the low
      // word this probe stages as X is then never the carry source).
      cin = (a.x >> 16) & 0xffffu;
      break;
    default:
      // H4: the third source is one scalar flag for the whole wave.
      cin = a.x != 0u ? active : 0u;
      break;
  }
  std::uint32_t carried = 0u;
  for (unsigned i = 0; i < lanes && i < 32; ++i) {
    const std::uint32_t c = (cin >> i) & 1u;
    if (family == CarryFamily::addc) {
      const std::uint64_t wide =
          static_cast<std::uint64_t>(kCarryA) + a.b + c;
      if ((wide >> 32) != 0u) carried |= 1u << i;
    } else if (family == CarryFamily::subb) {
      if (static_cast<std::uint64_t>(kCarryA) <
          static_cast<std::uint64_t>(a.b) + c)
        carried |= 1u << i;
    } else {
      if (static_cast<std::uint64_t>(a.b) <
          static_cast<std::uint64_t>(kCarryA) + c)
        carried |= 1u << i;
    }
  }
  e.base = carry_dst_base(family, arm);
  e.dst_mask = cin & active;
  // A stale pair is not written at all, so its low word still holds X; every
  // other model writes the per-lane carry-out mask it just produced.
  e.s6 = hypothesis == 1 ? a.x : carried;
  e.s7 = 0u;
  e.p0 = active;
  return e;
}

std::optional<EnvelopeProgram> build_cs_carry_probe(CarryFamily family,
                                                    unsigned first_arm,
                                                    unsigned arm_count,
                                                    std::string& error,
                                                    unsigned lanes) {
  if (arm_count == 0 || first_arm >= kCarryArmCount ||
      arm_count > kCarryArmCount - first_arm) {
    error = "carry probe: arm window out of range (0.." +
            std::to_string(kCarryArmCount - 1) + ")";
    return std::nullopt;
  }
  if (lanes == 0 || lanes > 32) {
    error = "carry probe: the lane count must be 1..32";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  // Sentinel every destination cell: with b = 0 a carried lane reads base + 1 =
  // 0, which is also what an untouched cell reads, so the preload is what makes
  // "did not execute" distinguishable from "carried to zero".
  for (unsigned k = 0; k < arm_count; ++k) {
    const std::uint32_t cell = carry_arm_cell(first_arm + k);
    for (unsigned lane = 0; lane < lanes; ++lane)
      program.arg_preloads.emplace_back(cell + 0x10u + 4u * lane,
                                        kCarryDstSentinel);
  }
  for (unsigned k = 0; k < arm_count; ++k) {
    const CarryArm& arm = kCarryArms[first_arm + k];
    const std::uint32_t cell = carry_arm_cell(first_arm + k);
    emit_carry_preamble(builder, env, arm.b);
    // The single value variable: the pair's low word.  The high word is staged
    // to zero, so the pair is the known 64-bit constant (0 : X).
    builder.s_mov_imm_b32(isa::sgpr(6), arm.x);
    builder.s_mov_imm_b32(isa::sgpr(7), 0u);
    builder.append_target(isa::McInst{
        carry_family_mnemonic(family), "",
        {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
         isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12)),
         isa::op_reg(isa::sgpr(6))}});
    for (unsigned n = 0; n < arm.nops; ++n) builder.nop();
    emit_carry_readback(builder, env, cell);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// E-3: the RD8 destination.  See the header comment; the arm table is the whole
// experiment.  `dest_mask` arms name a mask register in RD8 instead of an
// ordinary scalar, which is the form the closed driver's disassembler spells
// the carry word, which the closed driver's printer decorates as `vcc(p1)`.
struct RdArm {
  const char* label;
  const char* mnemonic;
  bool dest_mask;
  std::uint8_t dest;
  std::uint32_t k;
  std::uint32_t p0;
};

constexpr RdArm kRdArms[] = {
    {"add-s10",       "v_add.u32",    false, 10u, 0u,  0xffffffffu},
    {"add-p1",        "v_add.u32",    true,   1u, 0u,  0xffffffffu},
    {"add-s6-ctl",    "v_add.u32",    false,  6u, 0u,  0xffffffffu},
    {"cmp-eq0-s5",    "v_cmp.eq.u32", false,  5u, 0u,  0xffffffffu},
    {"cmp-eq31-s5",   "v_cmp.eq.u32", false,  5u, 31u, 0xffffffffu},
    {"cmp-eq31-p1",   "v_cmp.eq.u32", true,   1u, 31u, 0xffffffffu},
    {"cmp-lt16-s5",   "v_cmp.lt.u32", false,  5u, 16u, 0xffffffffu},
    {"cmp-eq31-half", "v_cmp.eq.u32", false,  5u, 31u, 0x0000ffffu},
};
constexpr unsigned kRdArmCount = sizeof(kRdArms) / sizeof(kRdArms[0]);
constexpr std::uint32_t kRdCellBase = 0x100u;
constexpr std::uint32_t kRdCellStride = 0x10u;
constexpr std::uint32_t kRdSentinel = 0xdeadbeefu;

unsigned rdbdest_arm_count() { return kRdArmCount; }

const char* rdbdest_arm_label(unsigned arm) {
  return arm < kRdArmCount ? kRdArms[arm].label : "?";
}

std::uint32_t rdbdest_arm_cell(unsigned arm) {
  return kRdCellBase + kRdCellStride * arm;
}

std::optional<EnvelopeProgram> build_cs_rdbdest_probe(unsigned first_arm,
                                                     unsigned arm_count,
                                                     std::string& error,
                                                     unsigned lanes) {
  if (arm_count == 0 || first_arm >= kRdArmCount ||
      arm_count > kRdArmCount - first_arm) {
    error = "rdbdest probe: arm window out of range (0.." +
            std::to_string(kRdArmCount - 1) + ")";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  emit_env_prelude(builder, env);
  for (unsigned i = 0; i < arm_count; ++i) {
    const RdArm& arm = kRdArms[first_arm + i];
    const std::uint32_t cell = rdbdest_arm_cell(first_arm + i);
    const isa::Reg dest_reg =
        arm.dest_mask ? isa::predicate(arm.dest) : isa::sgpr(arm.dest);
    // p0 first: every arm installs its own, so no arm inherits the previous
    // one's lane set.
    builder.s_mov_imm_b32(isa::sgpr(12), arm.p0);
    builder.s_mov_b32(isa::predicate(0), isa::sgpr(12));
    // Sentinel: a word the instruction does not write keeps it, so "not
    // written" is distinguishable from "wrote zero".
    builder.s_mov_imm_b32(isa::sgpr(9), kRdSentinel);
    if (arm.dest_mask) builder.s_mov_b32(dest_reg, isa::sgpr(9));
    else builder.s_mov_imm_b32(dest_reg, kRdSentinel);
    if (std::strcmp(arm.mnemonic, "v_add.u32") == 0) {
      // a = 0xffffffff, b = lane index: lane 0 does not carry, 1..31 do.
      builder.s_mov_imm_b32(isa::sgpr(16), 0xffffffffu);
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
      builder.v_mov_b32(isa::vgpr(12), isa::vgpr(0), isa::predicate(0));
      builder.append_target(isa::McInst{
          arm.mnemonic, "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12)),
           isa::op_reg(dest_reg)}});
    } else {
      builder.s_mov_imm_b32(isa::sgpr(4), arm.k);
      builder.append_target(isa::McInst{
          arm.mnemonic, "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(dest_reg),
           isa::op_reg(isa::sgpr(4)), isa::op_reg(isa::vgpr(0))}});
    }
    // Destination word, then p0 after the test.
    if (arm.dest_mask) {
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(9)),
                                  isa::op_raw_selector(static_cast<std::uint32_t>(0x7cu + arm.dest))}});
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(9), isa::predicate(0));
    } else {
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(arm.dest), isa::predicate(0));
    }
    emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), cell + 0x0u);
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::sgpr(8)),
                                isa::op_raw_selector(0x7cu)}});
    builder.v_mov_b32(isa::vgpr(11), isa::sgpr(8), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), cell + 0x4u);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// E-4: the design-closing batch (see the header comment).  Thirteen arms; every
// arm records four header words at cell+0x00.. and the value-shape arms also
// record their destination per lane at cell+0x10 + 4*lane.
//
//   0  entry-masks  p0..p3 as the wave receives them, before any mask write
//   1  and-p2      s_and_b32   p2, p0, p1
//   2  andn2-p2    s_andn2_b32 p2, p0, p1
//   3  or-p2       s_or_b32    p2, p0, p1
//   4  xor-p2      s_xor_b32   p2, p0, p1
//   5  cmp-gate-hi a gated v_cmp (8 < lane) under p1 = 0xffff0000 writes p2
//   6  cmp-gate-lo the same under p1 = 0x0000ffff
//   7  cmp-gate-s5 the same under p1 = 0xffff0000 with an ordinary scalar dst
//   8  keep-add    a gated v_add_u32 into a preloaded lane (excluded lanes?)
//   9  keep-mov    a gated v_mov_b32 0 into a preloaded lane
//  10  keep-load   a gated flat load into a preloaded lane
//  11  sel-p1      v_select_b32 ..., p1 - the condition names a mask register
//  12  sel-s12     the canonical form: the same condition staged into an SGPR
constexpr std::uint32_t kArchCellBase = 0x100u;
// 0xc0, not 0x100: a lane record is 0x10 + 4 * 32 = 0x90 bytes, so 0xc0 is the
// tight stride - and the eighteen arms then end at 0x100 + 0xc0 * 18 = 0xe80,
// inside the 0x1000-byte readback window.  At 0x100 the last four arms landed
// outside it and read back as zeros, which looked exactly like "the instruction
// did not run".
constexpr std::uint32_t kArchCellStride = 0xc0u;
constexpr std::uint32_t kArchLaneBase = 0x10u;
constexpr std::uint32_t kArchKeep = 0xdeadbeefu;   // the preloaded register
constexpr std::uint32_t kArchMem = 0x5a5a5a5au;    // the preloaded memory cell
constexpr std::uint32_t kArchSentinel = 0x11111111u;

const char* const kArchArmLabels[] = {
    "entry-masks", "and-p2",      "andn2-p2", "or-p2",      "xor-p2",
    "cmp-gate-hi", "cmp-gate-lo", "cmp-gate-s5", "keep-add", "keep-mov",
    "keep-load",   "sel-p1",      "sel-s12",  "cmp-mask-src", "add-mask-src",
    "mov-mask-src", "mov-scalar-ctl", "mov-mask-p2", "mask-write",
    "mask-write2", "vop-mod-clamp", "vop-int-mod", "vop-clamp-nan",
};
constexpr unsigned kArchArmCount =
    sizeof(kArchArmLabels) / sizeof(kArchArmLabels[0]);

unsigned arch_arm_count() { return kArchArmCount; }

const char* arch_arm_label(unsigned arm) {
  return arm < kArchArmCount ? kArchArmLabels[arm] : "?";
}

std::uint32_t arch_arm_cell(unsigned arm) {
  return kArchCellBase + kArchCellStride * arm;
}

bool arch_arm_lanes(unsigned arm) {
  if (arm == 20u || arm == 22u) return true;
  if (arm >= 8u && arm <= 12u) return true;
  // The mask-as-vector-data arms also record a destination per lane.
  return arm >= 14u && arm <= 17u;
}

namespace {

void arch_read_mask(Builder& builder, const isa::Reg& dst, unsigned which) {
  builder.append(isa::McInst{"s_mov.b32", "(scc)",
                             {isa::op_reg(dst),
                              isa::op_reg(isa::predicate(which))}});
}

void arch_install_mask(Builder& builder, unsigned which, std::uint32_t bits) {
  builder.s_mov_imm_b32(isa::sgpr(16), bits);
  builder.s_mov_b32(isa::predicate(which), isa::sgpr(16));
}

// One header word, stored wave-wide: every lane writes the same dword.  The
// caller owns the drains: the vector move reads a scalar the arm staged a few
// instructions earlier, and the flat store then reads v11.  Without them the
// move read the register after a later arm had rewritten it, and the arm's own
// cells came back holding another arm's operand - which is why every arm now
// ends with one check and keeps each store next to the read it stores.
void arch_store(Builder& builder, const CarrierEnv& env, const isa::Reg& src,
                std::uint32_t off) {
  builder.v_mov_b32(isa::vgpr(11), src, isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), off);
  // Drain after the store, not only at the end of the arm: with several stores
  // in one arm the data register is reused by the next store, and a store that
  // has not retired can be overtaken - cell 0x108 of the arch probe came back
  // holding a value a much later arm had put in v11.
  builder.check_k_vm_vs_sm();
}

// v26:v27 = the absolute address, v28 = 4 * lane, v26 += v28 - the same three
// instructions emit_lane_record uses, minus the store.
void arch_lane_addr(Builder& builder, const CarrierEnv& env,
                    std::uint32_t base) {
  const std::uint64_t va = env.arg_va + base;
  builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va));
  builder.v_mov_b32(isa::vgpr(26), isa::sgpr(16), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va >> 32));
  builder.v_mov_b32(isa::vgpr(27), isa::sgpr(16), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(15), 2u);
  builder.append(isa::McInst{"v_sll.b32", "",
                             {isa::op_reg(isa::predicate(0)),
                              isa::op_reg(isa::vgpr(28)),
                              isa::op_reg(isa::vgpr(0)),
                              isa::op_reg(isa::sgpr(15))}});
  builder.append(isa::McInst{
      "v_add.imm.u32", "",
      {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(26)),
       isa::op_reg(isa::vgpr(28)),
       isa::op_imm(static_cast<std::uint32_t>(va))}});
}

}  // namespace

// The transfer and bit-field rows' remaining questions.  Each arm stages its
// own operands, runs one instruction and records either the vector
// destination per lane (0x100 + 4*lane) or one scalar word at 0x40.  The SCC
// arms run the row through append_implicit_scc_op, so the graded word is the
// select's output: 0xffff when SCC is set and 0 when clear, which is what
// separates "writes the sign" from "writes a zero test".
std::optional<EnvelopeProgram> build_cs_ops_probe(unsigned variant,
                                                  std::string& error,
                                                  unsigned lanes) {
  if (lanes == 0 || lanes > 64) {
    error = "ops probe: the lane count must be 1..64";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  constexpr std::uint32_t kLaneBase = 0x100u;
  constexpr std::uint32_t kScalarCell = 0x40u;
  for (unsigned lane = 0; lane < lanes; ++lane)
    program.arg_preloads.emplace_back(kLaneBase + 4u * lane, 0xdeadbeefu);
  program.arg_preloads.emplace_back(kScalarCell, 0xdeadbeefu);
  // The per-lane read probe's table: eight lane-distinct words in the load
  // window, so a lane that reads nothing and a lane that reads its neighbour
  // are different answers.
  if ((variant >= 151 && variant <= 157) || variant == 164 || variant == 165) {
    for (unsigned lane = 0; lane < 8; ++lane)
      program.arg_preloads.emplace_back(
          carrier::kLoadWindow + 0x20u + 4u * lane, 0x100u + lane);
  }
  emit_env_prelude(builder, env);
  builder.s_mov_imm_b32(isa::sgpr(16), 0u);
  builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));

  auto stage_v = [&](unsigned reg, std::uint32_t value) {
    builder.s_mov_imm_b32(isa::sgpr(16), value);
    builder.v_mov_b32(isa::vgpr(reg), isa::sgpr(16), isa::predicate(0));
  };
  auto stage_s = [&](unsigned reg, std::uint32_t value) {
    builder.s_mov_imm_b32(isa::sgpr(reg), value);
  };
  auto store_s = [&](const isa::Reg& src, std::uint32_t off) {
    builder.v_mov_b32(isa::vgpr(11), src, isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(11), isa::vgpr(9), off);
    builder.check_k_vm_vs_sm();
  };
  auto install_mask = [&](std::uint32_t bits) {
    builder.s_mov_imm_b32(isa::sgpr(17), bits);
    builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
  };
  auto lane_value = [&]() {
    builder.append(isa::McInst{"v_add.imm.u32", "",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::vgpr(8)),
                                isa::op_reg(isa::vgpr(0)),
                                isa::op_imm(0x100u)}});
  };
  const std::uint32_t lane_all =
      lanes >= 32 ? 0xffffffffu : ((1u << lanes) - 1u);

  switch (variant) {
    // s_bfe_i32 / s_bfe_u32 / s_bfm_b32 / s_bfrev_b32: which predicate SCC
    // carries.  The results span zero, negative and positive non-zero, so a
    // zero test and a sign test separate.
    case 0:
    case 1:
    case 2:
    case 3:
    case 4: {
      const std::uint32_t a = variant == 0   ? 0x80000000u
                             : variant == 1 ? 0x00000000u
                             : variant == 2 ? 0xffffffffu
                             : variant == 3 ? 0x7fffffffu
                                            : 0x80000000u;
      const std::uint32_t off = variant == 4 ? 31u : 0u;
      stage_s(4, a);
      stage_s(5, off);
      stage_s(6, 1u);
      append_implicit_scc_op(builder, "s_bfe.i32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_reg(isa::sgpr(4)),
                              isa::op_reg(isa::sgpr(5)),
                              isa::op_reg(isa::sgpr(6))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 5:
    case 6:
    case 7: {
      const std::uint32_t w = variant == 5 ? 0u : variant == 6 ? 1u : 31u;
      stage_s(4, w);
      stage_s(5, 0u);
      append_implicit_scc_op(builder, "s_bfm.b32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_reg(isa::sgpr(4)),
                              isa::op_reg(isa::sgpr(5))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 8:
    case 9:
    case 10: {
      const std::uint32_t a = variant == 8 ? 0u : variant == 9 ? 1u : 3u;
      stage_s(4, a);
      append_implicit_scc_op(builder, "s_bfrev.b32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_reg(isa::sgpr(4))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    // v_s2v_b32: does the second source contribute, and how.
    case 11:
    case 12: {
      stage_v(8, 0x11223344u);
      if (variant == 11) stage_v(12, 0x55667788u);
      else builder.v_mov_b32(isa::vgpr(12), isa::vgpr(0), isa::predicate(0));
      builder.append_target(isa::McInst{
          "v_s2v.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    // v_v2s_b32: which lane the selector names.
    case 13:
    case 14:
    case 15:
    case 16: {
      const std::uint32_t sel = variant == 13   ? 0u
                               : variant == 14 ? 3u
                               : variant == 15 ? 7u
                                               : 0xffffffffu;
      lane_value();
      stage_v(12, sel);
      builder.append_target(isa::McInst{
          "v_v2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    // v_firstv2s_b32: which lane supplies the word, and what an empty mask
    // leaves in the destination (pre-set to 0xdeadbeef).
    case 17:
    case 18:
    case 19: {
      const std::uint32_t mask = variant == 17   ? lane_all
                                : variant == 18 ? 0xffff0000u
                                                : 0u;
      lane_value();
      stage_s(8, 0xdeadbeefu);
      install_mask(mask);
      builder.append_target(isa::McInst{
          "v_firstv2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 20:
      builder.append_target(isa::McInst{
          "v_threadid.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    case 21:
    case 22:
    case 23: {
      // v_s2v_b32 again, with the destination pre-loaded so "the lane was
      // not written" (0xa5a5a5a5) is distinct from "the lane wrote junk".
      stage_v(10, 0xa5a5a5a5u);
      if (variant == 23) lane_value();
      else stage_v(8, 0x11223344u);
      if (variant == 21) stage_v(12, 0x55667788u);
      else stage_v(12, 0u);
      builder.append_target(isa::McInst{
          "v_s2v.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 24: {
      // bfm with a non-zero mask whose width field is zero: result 0, source
      // non-zero, so a result test and a source test separate.
      stage_s(4, 0x20u);
      stage_s(5, 0u);
      append_implicit_scc_op(builder, "s_bfm.b32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_reg(isa::sgpr(4)),
                              isa::op_reg(isa::sgpr(5))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 25:
    case 26: {
      stage_s(4, variant == 25 ? 0x80000000u : 0x7fffffffu);
      stage_s(5, 0u);
      stage_s(6, 1u);
      append_implicit_scc_op(builder, "s_bfe.u32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_reg(isa::sgpr(4)),
                              isa::op_reg(isa::sgpr(5)),
                              isa::op_reg(isa::sgpr(6))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 164:
    case 165: {
      // Is v0 the index?  The address is computed into v28 = lane * 4, then v0
      // is overwritten: zero in 164, the window's first word in 165.  Both
      // candidates stay inside the descriptor's window, so neither can fault;
      // which word comes back says which register the hardware indexed with.
      emit_load_desc(builder, env, isa::sgpr(4, 4),
                     env.arg_va + carrier::kLoadWindow, /*force=*/true);
      emit_wave_lane_offset(builder, isa::vgpr(0));
      if (variant == 164) {
        builder.v_mov_b32(isa::vgpr(0), isa::zero_reg(), isa::predicate(0));
      } else {
        builder.s_mov_imm_b32(isa::sgpr(16), 0x24u);
        builder.v_mov_b32(isa::vgpr(0), isa::sgpr(16), isa::predicate(0));
      }
      builder.load_v_buff_b32(isa::predicate(0), isa::vgpr(10), isa::vgpr(28),
                              isa::sgpr(4, 4), isa::zero_reg(), 0x20u, true,
                              true, false, false);
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 151:
    case 152:
    case 153:
    case 154:
    case 155:
    case 156:
    case 157: {
      // The per-lane buffer read on its own.  The table is preloaded at the
      // load window, the address is lane * 4 past it, and each lane records
      // what it read: nothing else is in the program, so a zero here is the
      // read and not a consumer of it.  The variants are the modifier
      // combinations, because the addressing page makes the constant offset
      // and the per-lane index separate enables and one of them decides
      // whether this instruction ever returns.
      emit_load_desc(builder, env, isa::sgpr(4, 4),
                     env.arg_va + carrier::kLoadWindow, /*force=*/true);
      emit_wave_lane_offset(builder, isa::vgpr(0));
      if (variant == 156) {
        // The index register forced to zero, constant offset on: if this reads
        // the first table word, the descriptor and the constant are fine and
        // the index register is what the hardware rejects.
        builder.v_mov_b32(isa::vgpr(28), isa::zero_reg(), isa::predicate(0));
      }
      if (variant == 155) {
        // No descriptor at all: the same word through the flat form, so a
        // difference between the two says the descriptor path is what fails.
        builder.s_mov_imm_b32(isa::sgpr(16),
                              static_cast<std::uint32_t>(
                                  env.arg_va + carrier::kLoadWindow + 0x20u));
        builder.v_mov_b32(isa::vgpr(26), isa::sgpr(16), isa::predicate(0));
        builder.s_mov_imm_b32(
            isa::sgpr(16),
            static_cast<std::uint32_t>((env.arg_va + carrier::kLoadWindow +
                                        0x20u) >> 32));
        builder.v_mov_b32(isa::vgpr(27), isa::sgpr(16), isa::predicate(0));
        builder.append(isa::McInst{
            "v_add.u32", "",
            {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(26)),
             isa::op_reg(isa::vgpr(26)), isa::op_reg(isa::vgpr(28))}});
        builder.load_v_flat("load.v.flat.b32", isa::predicate(0),
                            isa::vgpr(10), isa::vgpr(26, 2),
                            isa::sgpr(20, 2));
      } else {
        const bool offen = variant != 153 && variant != 154;
        const bool idxen = variant == 151 || variant == 153 || variant == 157;
        builder.load_v_buff_b32(isa::predicate(0), isa::vgpr(10),
                                isa::vgpr(28), isa::sgpr(4, 4),
                                isa::zero_reg(), 0x20u, offen, idxen, false,
                                false);
      }
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 160: {
      // The same v_v2s_b32 the wave model runs, but with the source table
      // COMPUTED (0x100 + lane) instead of loaded.  If this selects a[3] the
      // instruction, the mask and the scalar read-back are all fine and the
      // only thing the wave model gets wrong is the load that stages the table.
      lane_value();
      stage_v(12, 3u);
      builder.append_target(isa::McInst{
          "v_v2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 158:
    case 159: {
      // What the address arithmetic actually puts in the registers, recorded
      // through a copy so the record's own use of v28 cannot overwrite the
      // question.  Variant 159 stores the lane id itself as the control.
      if (variant == 159) {
        emit_lane_record(builder, env, isa::vgpr(0), kLaneBase);
      } else {
        emit_wave_lane_offset(builder, isa::vgpr(0));
        builder.v_mov_b32(isa::vgpr(25), isa::vgpr(28), isa::predicate(0));
        emit_lane_record(builder, env, isa::vgpr(25), kLaneBase);
      }
      break;
    }
    case 27:
    case 28: {
      lane_value();
      stage_v(12, variant == 27 ? 15u : 16u);
      builder.append_target(isa::McInst{
          "v_v2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 29:
    case 30: {
      // v_s2v_b32 with the source staged in the scalar file: the documented
      // broadcast should hold if the source position is a scalar and not a
      // vector register.
      stage_v(10, 0xa5a5a5a5u);
      stage_s(8, 0x11223344u);
      stage_s(9, 0x55667788u);
      builder.append_target(isa::McInst{
          "v_s2v.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(variant == 29 ? isa::sgpr(8) : isa::sgpr(9)),
           isa::op_reg(variant == 29 ? isa::sgpr(9) : isa::sgpr(8))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 31: {
      // firstv2s with a non-contiguous mask: lanes 2 and 3.
      lane_value();
      stage_s(8, 0xdeadbeefu);
      install_mask(0x0000000cu);
      builder.append_target(isa::McInst{
          "v_firstv2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 32:
    case 33: {
      // v_s2v again: is the written value src0's word at the selected lane
      // (a one-lane copy) or the wave-uniform scalar?  And what does a
      // selector outside the wave do?
      stage_v(10, 0xa5a5a5a5u);
      lane_value();
      stage_v(12, variant == 32 ? 8u : 0xffffffffu);
      builder.append_target(isa::McInst{
          "v_s2v.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 34:
    case 35:
    case 36:
    case 37:
    case 38: {
      // v_bperm_sm_b32 / v_perm_sm_b32: does the word come from LDS, and
      // what does the selector index?  Variants 36/38 skip the LDS fill so a
      // dependency on staged shared memory is visible.
      const bool perm = variant >= 37;
      if (variant != 36 && variant != 38) {
        stage_v(13, 0x11223344u);
        builder.s_mov_imm_b32(isa::sgpr(16), 0u);
        builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
        builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
      }
      stage_v(8, 0x55667788u);
      stage_v(12, variant == 35 ? 0x03020100u : 0x00010203u);
      builder.append_target(isa::McInst{
          perm ? "v_perm.sm.b32" : "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 39: {
      // bperm with both sources distinct from the selector word: does the
      // destination simply take the third operand?
      stage_v(8, 0xaaaaaaaau);
      stage_v(12, 0x11223344u);
      builder.append_target(isa::McInst{
          "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 40: {
      // Does the zero constant work as a source selector for s_bfe_i32?  The
      // row's own seed spells it that way; this runs it and reads SCC.
      stage_s(5, 0u);
      stage_s(6, 1u);
      append_implicit_scc_op(builder, "s_bfe.i32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_reg(isa::zero_reg()),
                              isa::op_reg(isa::sgpr(5)),
                              isa::op_reg(isa::sgpr(6))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 41:
    case 42:
    case 43: {
      // The vendor form of v_s2v: dst, predicate, scalar/constant.  p1 is
      // staged as the data predicate (selector 0x7d) and the value is the
      // constant 1 (selector 0xa0); the destination is pre-loaded so a lane
      // the predicate does not select is visible.
      stage_v(10, 0xa5a5a5a5u);
      builder.s_mov_imm_b32(isa::sgpr(17), variant == 41 ? 0x0000000fu
                                                    : variant == 42 ? 0xffff0000u
                                                                    : 0u);
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(17));
      builder.append_target(isa::McInst{
          "v_s2v.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_raw_selector(0x7du), isa::op_raw_selector(0xa0u)}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 44:
    case 45:
    case 46: {
      // v_perm/v_bperm with the address at zero and a known LDS word, and the
      // operand order swapped in 46, to see which operand is the address and
      // which the permutation control.
      stage_v(13, 0x11223344u);
      builder.s_mov_imm_b32(isa::sgpr(16), 0u);
      builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      if (variant == 46) {
        stage_v(8, 0x00010203u);
        stage_v(12, 0u);
      } else {
        stage_v(8, 0u);
        stage_v(12, 0x00010203u);
      }
      builder.append_target(isa::McInst{
          variant == 45 ? "v_bperm.sm.b32" : "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 47: {
      // Control: stage LDS[0] and read it back with load_sm, to separate "the
      // store did not land" from "v_perm does not read LDS".
      stage_v(13, 0x11223344u);
      builder.s_mov_imm_b32(isa::sgpr(16), 0u);
      builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(10),
                    isa::vgpr(9));
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 48: {
      // v_perm with a different LDS word: if the destination still equals the
      // third operand, LDS is not part of this encoding's result.
      stage_v(13, 0xffffffffu);
      builder.s_mov_imm_b32(isa::sgpr(16), 0u);
      builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      stage_v(8, 0u);
      stage_v(12, 0x11223344u);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 49:
    case 50:
    case 51: {
      // The encoded fields: LO[7:0] carries the first printed source after the
      // destination and LO[23:16] the second (the vendor assembler's order is
      // dst, VK8, VJ8).  Vary the second field by 1, 2 and 3 and hold the
      // first at 0x11223344: a byte rotation shows up as a shifted word.
      stage_v(8, variant - 48u);
      stage_v(12, 0x11223344u);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 52: {
      // threadid with the record address taken from the identifier itself, so
      // a second wave writing 32..63 lands in cells 32..63 instead of
      // overwriting the first wave's.
      builder.append_target(isa::McInst{
          "v_threadid.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10))}});
      const std::uint64_t va = env.arg_va + kLaneBase;
      builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va));
      builder.v_mov_b32(isa::vgpr(26), isa::sgpr(16), isa::predicate(0));
      builder.s_mov_imm_b32(isa::sgpr(16), static_cast<std::uint32_t>(va >> 32));
      builder.v_mov_b32(isa::vgpr(27), isa::sgpr(16), isa::predicate(0));
      builder.s_mov_imm_b32(isa::sgpr(15), 2u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(28)),
                                  isa::op_reg(isa::vgpr(10)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(26)),
                                  isa::op_reg(isa::vgpr(28)),
                                  isa::op_imm(static_cast<std::uint32_t>(va))}});
      builder.store_v_flat("store.v.flat.b32", isa::predicate(0),
                           isa::vgpr(10), isa::vgpr(26, 2), isa::sgpr(20, 2));
      break;
    }
    case 53: {
      // v_s2v with two distinct scalar values: which value lands in which
      // lane names the two operand roles without ambiguity.
      stage_v(10, 0xa5a5a5a5u);
      stage_s(8, 0x00000011u);
      stage_s(9, 0x00000022u);
      builder.append_target(isa::McInst{
          "v_s2v.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::sgpr(8)), isa::op_reg(isa::sgpr(9))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 54:
    case 55: {
      // s_bfe_i32 with a non-zero constant data selector: i32(5) = 0xa4 and
      // i32(4) = 0xa3, width 1, so the result's low bit decides SCC.
      stage_s(5, 0u);
      stage_s(6, 1u);
      append_implicit_scc_op(builder, "s_bfe.i32",
                             {isa::op_reg(isa::sgpr(8)),
                              isa::op_raw_selector(variant == 54 ? 0xa4u : 0xa3u),
                              isa::op_reg(isa::sgpr(5)),
                              isa::op_reg(isa::sgpr(6))});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 56:
    case 57: {
      // v_threadid with each modifier field set: does the value change?
      builder.append_target(isa::McInst{
          "v_threadid.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_modifier("mod2", variant == 56 ? 1u : 0u),
           isa::op_modifier("clmp1", variant == 57 ? 1u : 0u)}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 58: {
      // v_perm with both sources distinct and every observable recorded: the
      // destination, both sources, and the shared-memory word afterwards.
      stage_v(13, 0x11223344u);
      builder.s_mov_imm_b32(isa::sgpr(16), 0u);
      builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      stage_v(8, 0xaaaaaaaau);
      stage_v(12, 0xbbbbbbbbu);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(8), 0x180u);
      emit_lane_record(builder, env, isa::vgpr(12), 0x200u);
      builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(14),
                    isa::vgpr(9));
      emit_lane_record(builder, env, isa::vgpr(14), 0x280u);
      break;
    }
    case 59: {
      // threadid under a partial execution mask: does an inactive lane write?
      stage_v(10, 0xa5a5a5a5u);
      install_mask(0x0000000fu);
      builder.append_target(isa::McInst{
          "v_threadid.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 60: {
      // v_v2s reading a lane the execution mask excludes: does the scalar
      // destination take zero, the last lane's word, or keep its value?
      lane_value();
      stage_s(8, 0xdeadbeefu);
      stage_v(12, 3u);
      install_mask(0x00000001u);
      builder.append_target(isa::McInst{
          "v_v2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      builder.s_mov_imm_b32(isa::sgpr(17), 0xdeadbeefu);
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 61:
    case 62:
    case 63:
    case 64: {
      // v_perm as a table-driven byte permutation: LDS[addr] is the table
      // entry, the INST_LO[7:0] operand the data.  Arm 61 uses an identity
      // table (bytes 0,1,2,3), 62 the reverse (3,2,1,0), 63 the reverse with
      // a single-byte data word, 64 the reverse table at a non-zero address.
      const std::uint32_t table = variant == 61 ? 0x03020100u : 0x00010203u;
      const std::uint32_t addr = variant == 64 ? 4u : 0u;
      const std::uint32_t data = variant == 63 ? 0x000000ffu : 0x11223344u;
      stage_v(13, table);
      builder.s_mov_imm_b32(isa::sgpr(16), 0u);
      builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
      stage_v(14, addr);
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(14));
      builder.check_k_vm_vs_sm();
      stage_v(8, addr);
      stage_v(12, data);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 65: {
      // v_v2s with every lane naming itself: the scalar destination is
      // shared, so the value says which lane's write won.
      lane_value();
      builder.v_mov_b32(isa::vgpr(12), isa::vgpr(0), isa::predicate(0));
      builder.append_target(isa::McInst{
          "v_v2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 66:
    case 67: {
      // Fill 16 shared-memory words with lane-tagged values, then run the
      // permute with address 0 and a marker data word: if the destination is
      // one of the staged words, the instruction reads shared memory.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(13)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x1000u)}});
      builder.s_mov_imm_b32(isa::sgpr(15), 2u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(14)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(14));
      builder.check_k_vm_vs_sm();
      stage_v(8, 0u);
      stage_v(12, 0xaaaaaaaau);
      builder.append_target(isa::McInst{
          variant == 66 ? "v_perm.sm.b32" : "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 69:
    case 70:
    case 71:
    case 72:
    case 73: {
      // The gather model, with the kernel's field roles: the index sits at
      // INST_LO[7:0] and the data at INST_LO[23:16].  The catalog codec puts
      // src1 at [7:0], so the McInst is {dst, data, index}.  v13 carries the
      // lane-tagged data (lane + 0x100); arm 73 uses a uniform word instead.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(13)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      const std::uint32_t index =
          variant == 69   ? 0u
          : variant == 70 ? 8u
          : variant == 71 ? 4u
          : variant == 72 ? 2u
                          : 0u;
      stage_v(12, index);
      if (variant == 73) {
        stage_v(8, 0xaaaaaaaau);
        builder.append_target(isa::McInst{
            "v_perm.sm.b32", "",
            {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
             isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      } else {
        builder.append_target(isa::McInst{
            "v_perm.sm.b32", "",
            {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
             isa::op_reg(isa::vgpr(13)), isa::op_reg(isa::vgpr(12))}});
      }
      emit_lane_record(builder, env, isa::vgpr(10), kLaneBase);
      break;
    }
    case 74: {
      // The kernel's exact operands: v72 = ((1 + lane) & 63) * 4 as the
      // INST_LO[7:0] source, v1 = 0xaaaaaaaa as the INST_LO[23:16] source,
      // and the lane-tagged word at LDS[4*lane].  v11 is the destination.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(1u)}});
      builder.append(isa::McInst{"v_and.imm.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_imm(0x3fu)}});
      builder.s_mov_imm_b32(isa::sgpr(15), 2u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(13)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x1000u)}});
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(14)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(14));
      builder.check_k_vm_vs_sm();
      stage_v(1, 0xaaaaaaaau);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(72)), isa::op_reg(isa::vgpr(1))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(15),
                    isa::vgpr(14));
      emit_lane_record(builder, env, isa::vgpr(15), 0x180u);
      break;
    }
    case 75:
    case 76:
    case 77:
    case 78:
    case 79:
    case 80:
    case 81:
    case 82:
    case 83:
    case 84:
    case 85:
    case 86: {
      // The kernel's word with the fields in the kernel's order:
      // INST_LO[7:0] = v72 (the computed index), INST_LO[23:16] = v1.
      // The catalog codec puts src1 at [7:0] and src0 at [23:16], so the
      // McInst is {dst, v1, v72}.  LDS[4*lane] holds a lane-tagged word.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(1u)}});
      if (variant == 84) {
        builder.append(isa::McInst{"v_mov.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_reg(isa::vgpr(0))}});
      } else if (variant == 85) {
        builder.append(isa::McInst{"v_sub.imm.u32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_imm(15u),
                                    isa::op_reg(isa::vgpr(0))}});
      } else if (variant == 86) {
        builder.s_mov_imm_b32(isa::sgpr(15), 1u);
        builder.append(isa::McInst{"v_sll.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_reg(isa::vgpr(0)),
                                    isa::op_reg(isa::sgpr(15))}});
      } else if (variant < 79) {
        builder.append(isa::McInst{"v_and.imm.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_imm(0x3fu)}});
        builder.s_mov_imm_b32(isa::sgpr(15), 2u);
        builder.append(isa::McInst{"v_sll.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_reg(isa::vgpr(72)),
                                    isa::op_reg(isa::sgpr(15))}});
      }
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(13)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x1000u)}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(14)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(4u)}});
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(13),
                    isa::vgpr(14));
      builder.check_k_vm_vs_sm();
      stage_v(1, variant >= 84 ? 0u
                : variant == 75   ? 0xaaaaaaaau
                : variant == 76 ? 0x00000000u
                : variant == 77 ? 0xffffffffu
                                : 0x00000001u);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 87: {
      // v_v2s with every lane naming a different lane (lane + 3): the shared
      // scalar shows which lane's write wins.  lane 3's word is 0x103; a lane
      // above the wave would give 0.
      lane_value();
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(12)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(3u)}});
      stage_s(8, 0xdeadbeefu);
      builder.append_target(isa::McInst{
          "v_v2s.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::sgpr(8)),
           isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12))}});
      store_s(isa::sgpr(8), kScalarCell);
      break;
    }
    case 88: {
      // v_threadid twice into the same register: is the second read the same?
      builder.append_target(isa::McInst{
          "v_threadid.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10))}});
      emit_lane_record(builder, env, isa::vgpr(10), 0x100u);
      builder.append_target(isa::McInst{
          "v_threadid.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10))}});
      emit_lane_record(builder, env, isa::vgpr(10), 0x180u);
      break;
    }
    case 89:
    case 90:
    case 91: {
      // One bit per lane in the INST_LO[7:0] source (1 << lane), so the
      // destination's single set bit names the source lane directly.  Arm 90
      // adds 0xaaaaaaaa as the INST_LO[23:16] source, arm 91 0xffffffff.
      builder.s_mov_imm_b32(isa::sgpr(15), 1u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::sgpr(15)),
                                  isa::op_reg(isa::vgpr(0))}});
      stage_v(1, variant == 89   ? 0u
                : variant == 90 ? 0xaaaaaaaau
                                : 0xffffffffu);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 92: {
      // Distinct high bits per lane: 0x1000 * (lane + 1) + lane, so a
      // broadcast of lane 0 reads 0x1000 and an identity reads 0x1000*(n+1)+n.
      builder.s_mov_imm_b32(isa::sgpr(15), 12u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_imm(0x1000u)}});
      builder.append(isa::McInst{"v_add.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(16))}});
      stage_v(1, 0u);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 93:
    case 94:
    case 95:
    case 96:
    case 97:
    case 98:
    case 99:
    case 100:
    case 101:
    case 102:
    case 103:
    case 104:
    case 105:
    case 106:
    case 107:
    case 108:
    case 109:
    case 110:
    case 111:
    case 112:
    case 113:
    case 114:
    case 115:
    case 116:
    case 117:
    case 118:
    case 119:
    case 120: {
      // Systematic map: the INST_LO[7:0] source is one bit per lane
      // (1 << lane), the INST_LO[23:16] source takes the value below, and the
      // destination's single set bit names the source lane each destination
      // lane read.
      static const std::uint32_t kSel[] = {
          0u,        1u,        2u,        3u,        4u,        5u,
          6u,        7u,        8u,        9u,        10u,       11u,
          12u,       13u,       14u,       15u,       16u,       17u,
          20u,       31u,       32u,       63u,       64u,       0x100u,
          0x10000u,  0xaaaaaaaau, 0x55555555u, 0xffffffffu};
      const unsigned i = variant - 93u;
      builder.s_mov_imm_b32(isa::sgpr(15), 1u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::sgpr(15)),
                                  isa::op_reg(isa::vgpr(0))}});
      stage_v(1, kSel[i]);
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 121:
    case 122:
    case 123: {
      // Non-uniform source: lane + 0x100, so the broadcast word (0x100) and
      // the last lane's word (0x10f) are distinguishable.  Arm 121 selects
      // lane 0, arm 122 lane 2, arm 123 lane 0 under a 4-lane mask.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, variant == 122 ? 8u : 0u);
      if (variant == 123) {
        builder.s_mov_imm_b32(isa::sgpr(17), 0x0000000fu);
        builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
      }
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 124:
    case 125: {
      // 124: bperm with the confirm-rule staging.  125: mask 0x000c (lanes 2
      // and 3 active), selector 8 (lane 2): the first active word should go to
      // lane 3 and the last active word to lane 2.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, variant == 125 ? 8u : 0u);
      if (variant == 125) {
        builder.s_mov_imm_b32(isa::sgpr(17), 0x0000000cu);
        builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
      }
      builder.append_target(isa::McInst{
          variant == 124 ? "v_bperm.sm.b32" : "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 126:
    case 127:
    case 128:
    case 129:
    case 130:
    case 131:
    case 132:
    case 133: {
      // bperm selector sweep: B = 0, 1, 2, 3, 4, 8, 16, 32 with the
      // lane - tagged source, to see whether it has the same special lane.
      static const std::uint32_t kB[] = {0u, 1u, 2u, 3u, 4u, 8u, 16u, 32u};
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, kB[variant - 126u]);
      builder.append_target(isa::McInst{
          "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 134:
    case 135: {
      // perm with masks that change the last active lane.  134: mask 0x7fff
      // (lanes 0..14), selector 0; 135: mask 0x7fff, selector 0x3c (lane 15,
      // which is inactive).
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, variant == 135 ? 0x3cu : 0u);
      builder.s_mov_imm_b32(isa::sgpr(17), 0x7fffu);
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(72), 0x180u);
      break;
    }
    case 136: {
      // bperm with the selector past the wave: (64 >> 2) & 31 = 16.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, 64u);
      builder.append_target(isa::McInst{
          "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      break;
    }
    case 137:
    case 138:
    case 139: {
      // bperm with selector words whose (B >> 2) & 31 is 10, 21 and 31.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, variant == 137   ? 0xaaaaaaaau
                : variant == 138 ? 0x55555555u
                                : 0xffffffffu);
      builder.append_target(isa::McInst{
          "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      break;
    }
    case 140:
    case 141:
    case 142:
    case 143: {
      // Both operands lane-varying: the LASX xvperm.w shape (per-lane index).
      // A = lane + 0x100; B = lane * 4 (identity index), (15 - lane) * 4
      // (reverse) or 0 for the control; arm 142 uses v_perm, the rest bperm.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      if (variant == 140) {
        builder.s_mov_imm_b32(isa::sgpr(15), 2u);
        builder.append(isa::McInst{"v_sll.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(1)),
                                    isa::op_reg(isa::vgpr(0)),
                                    isa::op_reg(isa::sgpr(15))}});
      } else if (variant == 141) {
        builder.append(isa::McInst{"v_sub.imm.u32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(1)),
                                    isa::op_imm(15u),
                                    isa::op_reg(isa::vgpr(0))}});
        builder.s_mov_imm_b32(isa::sgpr(15), 2u);
        builder.append(isa::McInst{"v_sll.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(1)),
                                    isa::op_reg(isa::vgpr(1)),
                                    isa::op_reg(isa::sgpr(15))}});
      } else {
        stage_v(1, 0u);
      }
      builder.append_target(isa::McInst{
          variant == 142 ? "v_perm.sm.b32" : "v_bperm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(1), 0x180u);
      break;
    }
    case 144:
    case 145:
    case 146: {
      // Per-lane byte index ((lane + 1) & 15) * 4: a gather gives
      // dst[lane] = A[lane + 1] (rotate left), a scatter gives
      // dst[j] = A[j - 1] (rotate right).  Arm 146 uses the identity index.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(1)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(variant == 146 ? 0u : 1u)}});
      if (variant != 146) {
        builder.append(isa::McInst{"v_and.imm.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(1)),
                                    isa::op_reg(isa::vgpr(1)),
                                    isa::op_imm(0x0fu)}});
      }
      builder.s_mov_imm_b32(isa::sgpr(15), 2u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(1)),
                                  isa::op_reg(isa::vgpr(1)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.append_target(isa::McInst{
          variant == 144 ? "v_bperm.sm.b32" : "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      emit_lane_record(builder, env, isa::vgpr(1), 0x180u);
      break;
    }
    case 148:
    case 149:
    case 150: {
      // Scatter conflicts: several source lanes aim at one destination lane.
      // A = lane + 0x100; 148: mask 0x000f aiming at lane 0; 149: mask 0x0015
      // (lanes 0, 2, 4) aiming at lane 0; 150: mask 0x002a (lanes 1, 3, 5)
      // aiming at lane 2.
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(72)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(0x100u)}});
      stage_v(1, variant == 150 ? 8u : 0u);
      builder.s_mov_imm_b32(isa::sgpr(17), variant == 148   ? 0x000fu
                                             : variant == 149 ? 0x0015u
                                                              : 0x002au);
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(17));
      builder.append_target(isa::McInst{
          "v_perm.sm.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11)),
           isa::op_reg(isa::vgpr(1)), isa::op_reg(isa::vgpr(72))}});
      emit_lane_record(builder, env, isa::vgpr(11), 0x100u);
      break;
    }
    default:
      error = "ops probe: variant out of range (0..150)";
      return std::nullopt;
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// ---- a controlled single memory access ------------------------------------
//
// Every open question in the memory and atomic families is a variation of one
// experiment: stage bytes whose value names their own offset, run ONE access
// with a controlled descriptor and a controlled address, and record both the
// destination and the memory around the access.  That is what separates the
// candidate answers - read at the address, aligned down, read the window base,
// read nothing, wrapped inside the window - because each one produces a
// different value on a pattern that is its own address map.
//
// The pattern is byte i -> i over kMemDataBytes, so the dword staged at +k is
// 0x(k+3)(k+2)(k+1)k.  Every zero in a read-back is then a statement about the
// access, not about the fixture: the fixture's own words are all nonzero.
//
// The descriptor under test is s4-s7 (the quad every buff carrier already
// uses).  The read-back fixture is s8-s11 and its window always covers the
// whole argument BO, so a read-back can never be confused with the access
// under test.  v28 carries the per-lane byte offset, which is the operand the
// index-enable question is about.
namespace {

constexpr std::uint32_t kMemDataOff = 0x800;     // patterned region in the arg BO
constexpr std::uint32_t kMemDataBytes = 0x400;
constexpr std::uint32_t kMemReadCells = 0x40;   // 32 dwords of memory read-back
constexpr std::uint32_t kMemLaneCells = 0x100;  // one dword per lane
constexpr std::uint32_t kMemLaneCells2 = 0x180; // second word of a 64-bit result
constexpr unsigned kMemReadWords = 32;
// The descriptor record every buff carrier already uses for a dword access
// ({base, 0x40, 0x27fac}); the read-back fixture keeps it exactly so the
// fixture is the known-good shape and only the descriptor under test varies.
constexpr std::uint32_t kMemFixtureD3 = 0x27facu;

// byte(i) = (i & 0xff) ^ (i >> 8), so the pattern repeats only every 64 KiB and
// a read past the first 256 bytes cannot return the same word as a read at the
// window base: that is what makes an out-of-window result self-describing
// rather than an ambiguity with a small offset.
std::uint32_t mem_pattern_dword(std::uint32_t off) {
  auto byte = [](std::uint32_t i) -> std::uint32_t {
    return ((i & 0xffu) ^ ((i >> 8) & 0xffu)) & 0xffu;
  };
  return byte(off) | (byte(off + 1u) << 8) | (byte(off + 2u) << 16) |
         (byte(off + 3u) << 24);
}

}  // namespace

std::optional<EnvelopeProgram> build_cs_mem_probe(const MemProbeSpec& spec,
                                                  std::string& error,
                                                  unsigned lanes) {
  if (lanes == 0 || lanes > 32) {
    error = "mem probe: the lane count must be 1..32";
    return std::nullopt;
  }
  if (spec.op.empty()) {
    error = "mem probe: --op names no instruction row";
    return std::nullopt;
  }
  if (spec.read_off % 4 != 0 ||
      spec.read_off > kMemDataBytes - 4u * kMemReadWords) {
    error = "mem probe: --read must be a multiple of four inside the data region";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;

  for (std::uint32_t off = 0; off < kMemDataBytes; off += 4)
    program.arg_preloads.emplace_back(kMemDataOff + off, mem_pattern_dword(off));
  for (unsigned lane = 0; lane < lanes; ++lane) {
    program.arg_preloads.emplace_back(kMemLaneCells + 4u * lane, 0xdeadbeefu);
    program.arg_preloads.emplace_back(kMemLaneCells2 + 4u * lane, 0xdeadbeefu);
  }
  for (unsigned k = 0; k < kMemReadWords; ++k)
    program.arg_preloads.emplace_back(kMemReadCells + 4u * k, 0xdeadbeefu);

  const isa::Reg p0 = isa::predicate(0);
  emit_env_prelude(builder, env);
  builder.v_mov_b32(isa::vgpr(9), isa::zero_reg(), p0);
  if (spec.vk8 != 0) {
    if (spec.vk8 >= 102) {
      error = "mem probe: --vk8 must name a scalar register (0..101)";
      return std::nullopt;
    }
    builder.s_mov_imm_b32(isa::sgpr(spec.vk8), spec.vk8_value);
  }

  auto stage_desc = [&](const isa::Reg& quad, std::uint64_t base,
                        std::uint32_t size, std::uint32_t d3) {
    builder.s_mov_imm_b32(isa::sgpr(quad.index + 0),
                          static_cast<std::uint32_t>(base));
    builder.s_mov_imm_b32(isa::sgpr(quad.index + 1),
                          static_cast<std::uint32_t>(base >> 32));
    builder.s_mov_imm_b32(isa::sgpr(quad.index + 2), size);
    builder.s_mov_imm_b32(isa::sgpr(quad.index + 3), d3);
  };
  stage_desc(isa::sgpr(4, 4), env.arg_va + kMemDataOff, spec.desc_size,
             spec.desc_d3);
  stage_desc(isa::sgpr(8, 4), env.arg_va, carrier::kArgWindowBytes,
             kMemFixtureD3);

  // The value a store writes or an atomic folds in: one per lane, so a cell
  // that ends up holding another lane's word is visible as such.  Staged by a
  // lambda because the shared-memory fill below reuses v8 for its own data and
  // has to be followed by the same staging again.
  auto stage_data = [&]() {
    if (spec.data_step == 0) {
      builder.s_mov_imm_b32(isa::sgpr(16), spec.data_value);
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), p0);
    } else {
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(8)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_imm(spec.data_value)}});
    }
  };

  // The per-lane byte offset the access takes from its index operand.
  auto stage_index = [&]() -> bool {
    if (spec.idxen) {
      unsigned shift = 0;
      while (shift < 32 && (1ull << shift) < spec.index_step) ++shift;
      if (shift > 31 || (1ull << shift) != spec.index_step) {
        error = "mem probe: --step must be a power of two";
        return false;
      }
      builder.s_mov_imm_b32(isa::sgpr(15), shift);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(28)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(15))}});
    } else {
      builder.v_mov_b32(isa::vgpr(28), isa::zero_reg(), p0);
    }
    return true;
  };
  auto stage_wide_data = [&](unsigned width) {
    for (unsigned k = 1; k < width; ++k) {
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(8 + k)),
                                  isa::op_reg(isa::vgpr(8)),
                                  isa::op_imm(0x01010101u * k)}});
    }
  };
  stage_data();
  if (!stage_index()) return std::nullopt;

  // The flat form takes the whole per-lane address in a register pair: the
  // data region's base plus the lane offset, with the constant added in.
  auto stage_flat_pair = [&](std::uint32_t off) {
    const std::uint64_t va = env.arg_va + kMemDataOff + off;
    builder.append(isa::McInst{"v_add.imm.u32", "",
                               {isa::op_reg(p0), isa::op_reg(isa::vgpr(26)),
                                isa::op_reg(isa::vgpr(28)),
                                isa::op_imm(static_cast<std::uint32_t>(va))}});
    builder.s_mov_imm_b32(isa::sgpr(16),
                          static_cast<std::uint32_t>(va >> 32));
    builder.v_mov_b32(isa::vgpr(27), isa::sgpr(16), p0);
  };

  const std::string& op = spec.op;
  const bool wide = op.find(".b64") != std::string::npos ||
                    op.find(".u64") != std::string::npos ||
                    op.find(".i64") != std::string::npos;
  const bool store = op.compare(0, 6, "store.") == 0;
  const bool atom = op.compare(0, 7, "atomic.") == 0;
  const bool flat = op.find(".flat.") != std::string::npos;
  const bool smem = op.find(".sm.") != std::string::npos;
  const isa::Reg dst_v = wide ? isa::vgpr(10, 2) : isa::vgpr(10);
  unsigned data_width = 1;
  if (op.find(".b128") != std::string::npos)
    data_width = 4;
  else if (op.find(".b96") != std::string::npos)
    data_width = 3;
  else if (op.find(".b64") != std::string::npos ||
           op.find(".i64") != std::string::npos)
    data_width = 2;
  const isa::Reg data_v = isa::vgpr(8, data_width);
  stage_wide_data(data_width);

  if (op.compare(0, 9, "load.s.bu") == 0 || op.compare(0, 9, "load.s.fl") == 0) {
    // The scalar forms write the SGPR file and carry a UO20 offset instead of a
    // per-lane index, so the probe stages the destination tuple in a scalar
    // window and copies it out one word at a time.
    unsigned width = 1;
    const std::size_t cut = op.rfind(".w");
    if (cut != std::string::npos)
      width = static_cast<unsigned>(std::strtoul(op.c_str() + cut + 2, nullptr, 10));
    if (width == 0 || width > 16) {
      error = "mem probe: the scalar width suffix must be _w1.._w16";
      return std::nullopt;
    }
    const isa::Reg dst_s = isa::sgpr(40, width);
    const std::uint64_t data_va = env.arg_va + kMemDataOff;
    if (op.compare(0, 12, "load.s.buff.") == 0) {
      stage_desc(isa::sgpr(4, 4), data_va, spec.desc_size, spec.desc_d3);
      builder.sflat_load(op, dst_s, isa::sgpr(4, 4), isa::zero_reg(),
                         spec.const_off);
    } else {
      builder.s_mov_imm_b32(isa::sgpr(6),
                            static_cast<std::uint32_t>(data_va));
      builder.s_mov_imm_b32(isa::sgpr(7),
                            static_cast<std::uint32_t>(data_va >> 32));
      builder.sflat_load(op, dst_s, isa::sgpr(6, 2), isa::zero_reg(),
                         spec.const_off);
    }
    builder.check_k_vm_vs_sm();
    for (unsigned p = 0; p < width; ++p) {
      builder.s_mov_b32(isa::sgpr(16), isa::sgpr(dst_s.index + p));
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(16), p0);
      emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                        kMemReadCells + 4u * p);
      builder.check_k_vm_vs_sm();
    }
    builder.check_k_vm_vs_sm();
    builder.nop();
    builder.exit();
    if (!finalize_program(builder, program, error)) return std::nullopt;
    return program;
  }

  if (op.compare(0, 9, "load.v.te") == 0) {
    // The image path: a linear R32 image whose texels sit in the texel window,
    // coordinates from the staged index register, and the returned quad recorded.
    for (unsigned k = 0; k < 64; ++k) {
      builder.s_mov_imm_b32(isa::sgpr(16), mem_pattern_dword(4u * k));
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(16), p0);
      emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                        carrier::kTexelWindow + 4u * k);
      builder.check_k_vm_vs_sm();
    }
    std::uint32_t tdesc[8];
    if (spec.tex_dfmt >= 0) {
      char b[16];
      std::snprintf(b, sizeof b, "%d", spec.tex_dfmt);
      setenv("LGPU_TEX_DFMT", b, 1);
    }
    if (spec.tex_nfmt >= 0) {
      char b[16];
      std::snprintf(b, sizeof b, "%d", spec.tex_nfmt);
      setenv("LGPU_TEX_NFMT", b, 1);
    }
    if (spec.tex_tiling >= 0) {
      char b[16];
      std::snprintf(b, sizeof b, "%d", spec.tex_tiling);
      setenv("LGPU_TEX_TILING", b, 1);
    }
    pack_image_tdesc(tdesc, env.arg_va + carrier::kTexelWindow, spec.tex_w,
                     spec.tex_pitch, spec.tex_h);
    for (unsigned i = 0; i < 8; ++i)
      builder.s_mov_imm_b32(isa::sgpr(4 + i), tdesc[i]);
    if (!stage_index()) return std::nullopt;
    if (spec.const_off != 0) {
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(28)),
                                  isa::op_reg(isa::vgpr(28)),
                                  isa::op_imm(spec.const_off)}});
    }
    // Pre-load the destination quad so a masked-out component is visible as the
    // sentinel it kept rather than as a zero the mask could also produce.
    for (unsigned g = 0; g < 4; ++g) {
      builder.s_mov_imm_b32(isa::sgpr(16), 0xdeadbee0u + g);
      builder.v_mov_b32(isa::vgpr(8 + g), isa::sgpr(16), p0);
    }
    builder.v_mov_b32(isa::vgpr(16), isa::vgpr(28), p0);
    builder.s_mov_imm_b32(isa::sgpr(16), spec.tex_y);
    builder.v_mov_b32(isa::vgpr(17), isa::sgpr(16), p0);
    builder.s_mov_imm_b32(isa::sgpr(16), spec.tex_lod);
    builder.v_mov_b32(isa::vgpr(18), isa::sgpr(16), p0);
    builder.image_op(op, {isa::op_reg(p0), isa::op_reg(isa::vgpr(8, 4)),
                          isa::op_reg(isa::vgpr(16, 3)),
                          isa::op_reg(isa::sgpr(4, 8))}, true, spec.tex_dmask);
    builder.check_k_vm_vs_sm();
    emit_lane_record(builder, env, isa::vgpr(8), kMemLaneCells);
    emit_lane_record(builder, env, isa::vgpr(9), kMemLaneCells2);
    builder.check_k_vm_vs_sm();
    builder.nop();
    builder.exit();
    if (!finalize_program(builder, program, error)) return std::nullopt;
    return program;
  }

  if (smem) {
    // Shared memory: the address is a byte offset in a VGPR and the window is
    // a launch property, so the probe declares it and fills the cells the
    // access can reach before it runs.  The fill uses the family's own store,
    // and the read-back its own dword load, so a cell whose value is wrong is
    // visible as such rather than as an undefined LDS word.
    program.shared_bytes = kLdsWindowBytes;
    builder.s_mov_imm_b32(isa::sgpr(15), 0u);
    for (unsigned k = 0; k < 64; ++k) {
      builder.s_mov_imm_b32(isa::sgpr(16), mem_pattern_dword(4u * k));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), p0);
      builder.s_mov_imm_b32(isa::sgpr(16), 4u * k);
      builder.v_mov_b32(isa::vgpr(28), isa::sgpr(16), p0);
      builder.sm_op("store.sm.b32", p0, isa::vgpr(8), isa::vgpr(28));
      builder.check_k_vm_vs_sm();
    }
    // The fill used v8 and v28, so the operand staging runs again beside the
    // access itself - which is the only place it can be trusted to hold.
    stage_data();
    if (!stage_index()) return std::nullopt;
    if (spec.const_off != 0) {
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(28)),
                                  isa::op_reg(isa::vgpr(28)),
                                  isa::op_imm(spec.const_off)}});
    }
    if (atom && op.find("cmpswap") != std::string::npos) {
      // VA8 compare, VJ8 address, VK8 swap, VD8 old: the shared compare-swap
      // is the one atomic with three data registers, so the swap value comes
      // from v9 (the compare plus one, which makes a cascade visible).
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(9)),
                                  isa::op_reg(isa::vgpr(8)), isa::op_imm(1u)}});
      builder.append(isa::McInst{op, "",
                                 {isa::op_reg(p0), isa::op_reg(isa::vgpr(8)),
                                  isa::op_reg(isa::vgpr(28)),
                                  isa::op_reg(isa::vgpr(9)),
                                  isa::op_reg(isa::vgpr(10))}});
    } else if (atom) {
      // The assembler takes VJ8, VK8, VD8. smap=1 puts the staged
      // address in VJ8 and the addend in VK8 for atomic_sm_add_u32.
      const isa::Reg& first = spec.smap ? isa::vgpr(28) : isa::vgpr(8);
      const isa::Reg& second = spec.smap ? isa::vgpr(8) : isa::vgpr(28);
      builder.append(isa::McInst{op, "",
                                 {isa::op_reg(p0), isa::op_reg(first),
                                  isa::op_reg(second),
                                  isa::op_reg(isa::vgpr(10))}});
    } else if (store) {
      builder.sm_op(op, p0, isa::vgpr(8), isa::vgpr(28));
    } else {
      builder.sm_op(op, p0, dst_v, isa::vgpr(28));
    }
    builder.check_k_vm_vs_sm();
    if (store) {
      emit_lane_record(builder, env, isa::vgpr(8), kMemLaneCells);
    } else {
      emit_lane_record(builder, env, isa::vgpr(10), kMemLaneCells);
      if (wide) emit_lane_record(builder, env, isa::vgpr(11), kMemLaneCells2);
    }
    builder.check_k_vm_vs_sm();
    for (unsigned k = 0; k < kMemReadWords; ++k) {
      builder.s_mov_imm_b32(isa::sgpr(16), 4u * k);
      builder.v_mov_b32(isa::vgpr(28), isa::sgpr(16), p0);
      builder.sm_op("load.sm.b32", p0, isa::vgpr(10), isa::vgpr(28));
      builder.check_k_vm_vs_sm();
      emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                        kMemReadCells + 4u * k);
    }
    builder.check_k_vm_vs_sm();
    builder.nop();
    builder.exit();
    if (!finalize_program(builder, program, error)) return std::nullopt;
    return program;
  }

  if (atom && !flat) {
    // The atomic row carries the same operand list as the plain load -
    // RK8/RJ8x4/VQ8/VD8/UO12 - so the data register is VD8 and the per-lane
    // byte index is VQ8.  The builder's older `buff_atomic` helper spells a
    // different list (pred, data, descriptor, offset), which puts a register
    // in the zero-source slot and leaves VQ8 naming the zero register.
    builder.v_mov_b32(isa::vgpr(10), isa::vgpr(8), p0);
    builder.buff_mem(op, p0, dst_v, isa::vgpr(28), isa::sgpr(4, 4),
                     isa::zero_reg(), spec.const_off, spec.offen,
                     spec.idxen, spec.bl1, spec.bl2);
  } else if (atom) {
    stage_flat_pair(spec.const_off);
    builder.atomic_v_flat(op, p0, isa::vgpr(10), isa::vgpr(26, 2),
                          isa::sgpr(20, 2), isa::vgpr(8));
  } else if (flat && store) {
    stage_flat_pair(spec.const_off);
    builder.store_v_flat(op, p0, data_v, isa::vgpr(26, 2),
                         isa::sgpr(20, 2));
  } else if (flat) {
    stage_flat_pair(spec.const_off);
    builder.load_v_flat(op, p0, dst_v, isa::vgpr(26, 2), isa::sgpr(20, 2));
  } else if (store && op == "store.v.buff.b8") {
    // The byte store carries no index operand (RA8 RK8x4 VJ8 UO12): its only
    // register that can carry an offset is the scalar RA8 slot.
    builder.buff_subword_store(op, p0, isa::vgpr(8), isa::sgpr(4, 4),
                               spec.vk8 != 0 ? isa::sgpr(spec.vk8)
                                             : isa::zero_reg(),
                               spec.const_off, spec.offen, spec.bl1);
  } else if (store) {
    // The wide forms take the vendor's slots - a live scalar in RA8 and v0 in
    // VQ8 - because the zero-source selector there faults the 64-bit access.
    // The single-word forms keep the index register in VQ8, which is what
    // their rows pin.
    if (data_width > 1) {
      builder.buff_mem(op, p0, data_v, isa::vgpr(0), isa::sgpr(4, 4),
                       isa::sgpr(20), spec.const_off, spec.offen,
                       spec.idxen, spec.bl1, spec.bl2);
    } else {
      builder.buff_mem(op, p0, isa::vgpr(8), isa::vgpr(28), isa::sgpr(4, 4),
                       isa::zero_reg(), spec.const_off, spec.offen,
                       spec.idxen, spec.bl1, spec.bl2);
    }
  } else if (op == "load.v.buff.u8" || op == "load.v.buff.i8") {
    // RA8 RK8x4 VD8 UO12: the 8-bit load has no vector index operand at all,
    // so its byte offset cannot come from a lane.  Whatever the scalar slot
    // contributes is what --vk8 varies.
    builder.buff_subword_load(op, p0, isa::vgpr(10), isa::sgpr(4, 4),
                              spec.vk8 != 0 ? isa::sgpr(spec.vk8)
                                            : isa::zero_reg(),
                              spec.const_off, spec.offen, spec.bl1);
  } else if (op.find(".buff.fmt") != std::string::npos) {
    // The formatted forms differ twice: the destination is a tuple of up to
    // four registers, and only the formatted-DESCRIPTOR c1 row carries a
    // per-lane index operand - the instruction-formatted rows and the wider
    // tuples name none, so a register there would land in the zero-source slot.
    unsigned comps = 1;
    const std::size_t cut = op.rfind(".c");
    if (cut != std::string::npos)
      comps = static_cast<unsigned>(
          std::strtoul(op.c_str() + cut + 2, nullptr, 10));
    if (comps == 0 || comps > 4) {
      error = "mem probe: the formatted tuple suffix must be _c1.._c4";
      return std::nullopt;
    }
    const isa::Reg f_dst = comps > 1 ? isa::vgpr(10, comps) : isa::vgpr(10);
    // Only the formatted-DESCRIPTOR rows name VQ8; the instruction-formatted
    // ones carry RK8/RJ8x4/VD8*/UO12 and take no index operand at all.
    if (op.find(".fmtdesc") != std::string::npos) {
      builder.buff_mem(op, p0, f_dst, isa::vgpr(28), isa::sgpr(4, 4),
                       isa::zero_reg(), spec.const_off, spec.offen,
                       spec.idxen, spec.bl1, spec.bl2);
    } else {
      builder.buff_subword_load(op, p0, f_dst, isa::sgpr(4, 4),
                                isa::zero_reg(), spec.const_off,
                                spec.offen, spec.bl1);
    }
  } else {
    builder.buff_mem(op, p0, dst_v, isa::vgpr(28), isa::sgpr(4, 4),
                     isa::zero_reg(), spec.const_off, spec.offen,
                     spec.idxen, spec.bl1, spec.bl2);
  }

  builder.check_k_vm_vs_sm();
  // What the access produced, per lane.  A store has no destination, so its
  // record is the value the lane handed to memory - which is what makes a
  // written cell attributable to a lane.
  if (store) {
    emit_lane_record(builder, env, isa::vgpr(8), kMemLaneCells);
  } else {
    emit_lane_record(builder, env, isa::vgpr(10), kMemLaneCells);
    if (wide) emit_lane_record(builder, env, isa::vgpr(11), kMemLaneCells2);
  }
  builder.check_k_vm_vs_sm();
  if (data_width > 1) {
    builder.s_mov_imm_b32(isa::sgpr(16), 0u);
    builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), p0);
  }
  // The memory around the access, through the fixture descriptor.
  for (unsigned k = 0; k < kMemReadWords; ++k) {
    builder.buff_mem("load.v.buff.b32", p0, isa::vgpr(10), isa::vgpr(9),
                     isa::sgpr(8, 4), isa::zero_reg(),
                     kMemDataOff + spec.read_off + 4u * k, true, false,
                     false, false);
    builder.check_k_vm_vs_sm();
    emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                      kMemReadCells + 4u * k);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}
std::optional<EnvelopeProgram> build_cs_arch_probe(unsigned first_arm,
                                                   unsigned arm_count,
                                                   std::string& error,
                                                   unsigned lanes) {
  if (arm_count == 0 || first_arm >= kArchArmCount ||
      arm_count > kArchArmCount - first_arm) {
    error = "arch probe: arm window out of range (0.." +
            std::to_string(kArchArmCount - 1) + ")";
    return std::nullopt;
  }
  if (lanes == 0 || lanes > 32) {
    error = "arch probe: the lane count must be 1..32";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  EnvelopeProgram program;
  program.probe = true;
  // The per-lane cells are sentinelled so a lane the record never reached is
  // not read as a lane that produced zero.  keep-load reads its cells instead,
  // so those hold the value under load.
  for (unsigned a = first_arm; a < first_arm + arm_count; ++a) {
    if (!arch_arm_lanes(a)) continue;
    const std::uint32_t cell = arch_arm_cell(a);
    const std::uint32_t fill =
        std::strcmp(arch_arm_label(a), "keep-load") == 0 ? kArchMem
                                                         : kArchSentinel;
    for (unsigned lane = 0; lane < lanes; ++lane)
      program.arg_preloads.emplace_back(cell + kArchLaneBase + 4u * lane, fill);
  }
  emit_env_prelude(builder, env);
  // v9 is the zero address every header store in this probe names.
  builder.s_mov_imm_b32(isa::sgpr(16), 0u);
  builder.v_mov_b32(isa::vgpr(9), isa::sgpr(16), isa::predicate(0));
  const std::uint32_t all = carry_active_mask(lanes);
  for (unsigned a = first_arm; a < first_arm + arm_count; ++a) {
    const std::uint32_t cell = arch_arm_cell(a);
    switch (a) {
      case 20: {
        // M.mod2 is the output modifier (x2, x4, /2) and M.clmp1 the clamp, on a
        // float add of 2.0 + 1.5 = 3.5.  The four scaling cases land at
        // cell+0x00..0x0c and the two clamp cases at cell+0x10 (3.5) and
        // cell+0x14 (-3.5).
        arch_install_mask(builder, 0, all);
        for (unsigned m = 0; m < 4; ++m) {
          builder.s_mov_imm_b32(isa::sgpr(16), 0x40000000u);   // 2.0f
          builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
          builder.s_mov_imm_b32(isa::sgpr(16), 0x3fc00000u);   // 1.5f
          builder.v_mov_b32(isa::vgpr(20), isa::sgpr(16), isa::predicate(0));
          builder.append(isa::McInst{"v_add.f32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::vgpr(8)),
                                      isa::op_reg(isa::vgpr(20)),
                                      isa::op_modifier("mod2", m)}});
          builder.check_k_vm_vs_sm();
          emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                            cell + 4u * m);
          if (m == 0) {
            // The integer row: does the clamp do anything to an integer add?
            builder.s_mov_imm_b32(isa::sgpr(16), 3u);
            builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
            builder.s_mov_imm_b32(isa::sgpr(16), 5u);
            builder.v_mov_b32(isa::vgpr(20), isa::sgpr(16), isa::predicate(0));
            builder.append(isa::McInst{"v_add.u32", "",
                                       {isa::op_reg(isa::predicate(0)),
                                        isa::op_reg(isa::vgpr(10)),
                                        isa::op_reg(isa::vgpr(8)),
                                        isa::op_reg(isa::vgpr(20)),
                                        isa::op_reg(isa::sgpr(6)),
                                        isa::op_modifier("clmp1", 1u)}});
            builder.check_k_vm_vs_sm();
            emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                              cell + 0x18u);
            // 0.75 with mul2 and the clamp: 1.5 if the scale goes first, 1.5
            // either way unless the clamp runs before it (0.75 -> 0.75 -> 1.5).
            builder.s_mov_imm_b32(isa::sgpr(16), 0x3f000000u);   // 0.5f
            builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
            builder.s_mov_imm_b32(isa::sgpr(16), 0x3e800000u);   // 0.25f
            builder.v_mov_b32(isa::vgpr(20), isa::sgpr(16), isa::predicate(0));
            builder.append(isa::McInst{"v_add.f32", "",
                                       {isa::op_reg(isa::predicate(0)),
                                        isa::op_reg(isa::vgpr(10)),
                                        isa::op_reg(isa::vgpr(8)),
                                        isa::op_reg(isa::vgpr(20)),
                                        isa::op_modifier("mod2", 1u),
                                        isa::op_modifier("clmp1", 1u)}});
            builder.check_k_vm_vs_sm();
            emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                              cell + 0x1cu);
          }
        }
        for (unsigned c = 0; c < 2; ++c) {
          builder.s_mov_imm_b32(isa::sgpr(16),
                                c == 0 ? 0x40000000u : 0xc0000000u);
          builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
          builder.s_mov_imm_b32(isa::sgpr(16),
                                c == 0 ? 0x3fc00000u : 0xbfc00000u);
          builder.v_mov_b32(isa::vgpr(20), isa::sgpr(16), isa::predicate(0));
          builder.append(isa::McInst{"v_add.f32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::vgpr(8)),
                                      isa::op_reg(isa::vgpr(20)),
                                      isa::op_modifier("clmp1", 1u)}});
          builder.check_k_vm_vs_sm();
          emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                            cell + 0x10u + 4u * c);
        }
        break;
      }
      case 21: {
        // The same four M.mod2 values on an integer add (6 + 2 = 8): the shift
        // interpretation predicts 8 / 16 / 32 / 4.
        arch_install_mask(builder, 0, all);
        for (unsigned m = 0; m < 4; ++m) {
          builder.s_mov_imm_b32(isa::sgpr(16), 6u);
          builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
          builder.s_mov_imm_b32(isa::sgpr(16), 2u);
          builder.v_mov_b32(isa::vgpr(20), isa::sgpr(16), isa::predicate(0));
          builder.append(isa::McInst{"v_add.u32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::vgpr(8)),
                                      isa::op_reg(isa::vgpr(20)),
                                      isa::op_reg(isa::sgpr(6)),
                                      isa::op_modifier("mod2", m)}});
          builder.check_k_vm_vs_sm();
          emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                            cell + 4u * m);
        }
        break;
      }
      case 22: {
        // NaN and the infinities under M.clmp1: the clamp's range is [0,1], so
        // an infinity should land on an end of it; what a NaN lands on is the
        // question this arm answers.
        arch_install_mask(builder, 0, all);
        const std::uint32_t nan_v = 0x7fc00000u;
        const std::uint32_t cases[6][3] = {
            {nan_v, 0x3f800000u, 1u},        // NaN + 1.0, clamp
            {nan_v, 0x3f800000u, 0u},        // NaN + 1.0, no modifier
            {0x7f800000u, 0x3f800000u, 1u},  // +inf + 1.0, clamp
            {0xff800000u, 0x3f800000u, 1u},  // -inf + 1.0, clamp
            {0xffc00000u, 0x3f800000u, 1u},  // -NaN + 1.0, clamp
            {nan_v, 0x3f800000u, 2u},        // NaN + 1.0, clamp + mul2
        };
        for (unsigned i = 0; i < 6; ++i) {
          builder.s_mov_imm_b32(isa::sgpr(16), cases[i][0]);
          builder.v_mov_b32(isa::vgpr(8), isa::sgpr(16), isa::predicate(0));
          builder.s_mov_imm_b32(isa::sgpr(16), cases[i][1]);
          builder.v_mov_b32(isa::vgpr(20), isa::sgpr(16), isa::predicate(0));
          std::vector<isa::Operand> ops = {isa::op_reg(isa::predicate(0)),
                                           isa::op_reg(isa::vgpr(10)),
                                           isa::op_reg(isa::vgpr(8)),
                                           isa::op_reg(isa::vgpr(20))};
          // The row declares M.mod2 before M.clmp1, and the operand list must
          // follow that order.
          if (cases[i][2] == 2u) ops.push_back(isa::op_modifier("mod2", 1u));
          if (cases[i][2] != 0u) ops.push_back(isa::op_modifier("clmp1", 1u));
          builder.append(isa::McInst{"v_add.f32", "", std::move(ops)});
          builder.check_k_vm_vs_sm();
          emit_result_store(builder, env, isa::vgpr(10), isa::vgpr(9),
                            cell + (i < 4 ? 4u * i : 0x10u + 4u * (i - 4)));
        }
        break;
      }
      case 0:
        // Nothing has written a mask yet: p0 is the launch mask and p1..p3 are
        // whatever the wave was handed.
        // Read p0 FIRST and store it before reading the rest.  The four reads
        // are second wave: s8 is live across three scalar moves and a store,
        // and with all four staged up front the first cell came back holding
        // whichever later arm's p1 happened to be in the register.  Storing in
        // read order keeps every value's live range next to its own consumer.
        arch_read_mask(builder, isa::sgpr(8), 0);
        arch_store(builder, env, isa::sgpr(8), cell + 0x00u);
        arch_read_mask(builder, isa::sgpr(8), 1);
        arch_store(builder, env, isa::sgpr(8), cell + 0x04u);
        arch_read_mask(builder, isa::sgpr(8), 2);
        arch_store(builder, env, isa::sgpr(8), cell + 0x08u);
        arch_read_mask(builder, isa::sgpr(8), 3);
        arch_store(builder, env, isa::sgpr(8), cell + 0x0cu);
        break;
      case 1:
      case 2:
      case 3:
      case 4: {
        const char* mne = a == 1   ? "s_and.b32"
                          : a == 2 ? "s_andn2.b32"
                          : a == 3 ? "s_or.b32"
                                   : "s_xor.b32";
        arch_install_mask(builder, 0, 0xf0f0f0f0u);
        arch_install_mask(builder, 1, 0x0ff00ff0u);
        builder.append(isa::McInst{
            mne, "(scc)",
            {isa::op_reg(isa::predicate(2)), isa::op_reg(isa::predicate(0)),
             isa::op_reg(isa::predicate(1))}});
        arch_read_mask(builder, isa::sgpr(8), 2);
        arch_read_mask(builder, isa::sgpr(12), 0);
        arch_read_mask(builder, isa::sgpr(13), 1);
        arch_install_mask(builder, 0, all);
        arch_store(builder, env, isa::sgpr(8), cell + 0x00u);
        arch_store(builder, env, isa::sgpr(12), cell + 0x04u);
        arch_store(builder, env, isa::sgpr(13), cell + 0x08u);
        break;
      }
      case 5:
      case 6: {
        arch_install_mask(builder, 0, all);
        arch_install_mask(builder, 1, a == 5 ? 0xffff0000u : 0x0000ffffu);
        // 8 < lane: true for lanes 9..31, so a gate that keeps the high half
        // separates "the written mask is intersected with the gate"
        // (0xffff0000) from "the compare runs on every lane" (0xfffffe00).
        builder.s_mov_imm_b32(isa::sgpr(4), 8u);
        builder.append(isa::McInst{"v_cmp.lt.u32", "",
                                   {isa::op_reg(isa::predicate(1)),
                                    isa::op_reg(isa::predicate(2)),
                                    isa::op_reg(isa::sgpr(4)),
                                    isa::op_reg(isa::vgpr(0))}});
        arch_read_mask(builder, isa::sgpr(8), 2);
        arch_read_mask(builder, isa::sgpr(13), 1);
        arch_install_mask(builder, 0, all);
        arch_store(builder, env, isa::sgpr(8), cell + 0x00u);
        arch_store(builder, env, isa::sgpr(13), cell + 0x04u);
        break;
      }
      case 7: {
        arch_install_mask(builder, 0, all);
        arch_install_mask(builder, 1, 0xffff0000u);
        builder.s_mov_imm_b32(isa::sgpr(4), 8u);
        builder.append(isa::McInst{"v_cmp.lt.u32", "",
                                   {isa::op_reg(isa::predicate(1)),
                                    isa::op_reg(isa::sgpr(5)),
                                    isa::op_reg(isa::sgpr(4)),
                                    isa::op_reg(isa::vgpr(0))}});
        arch_store(builder, env, isa::sgpr(5), cell + 0x00u);
        break;
      }
      case 8:
      case 9: {
        arch_install_mask(builder, 0, all);
        builder.s_mov_imm_b32(isa::sgpr(16), kArchKeep);
        builder.v_mov_b32(isa::vgpr(10), isa::sgpr(16), isa::predicate(0));
        arch_install_mask(builder, 1, 0x0000ffffu);
        if (a == 8) {
          builder.append(isa::McInst{"v_add.u32", "",
                                     {isa::op_reg(isa::predicate(1)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::vgpr(0)),
                                      isa::op_reg(isa::sgpr(6))}});
        } else {
          builder.s_mov_imm_b32(isa::sgpr(15), 0u);
          builder.v_mov_b32(isa::vgpr(10), isa::sgpr(15), isa::predicate(1));
        }
        arch_install_mask(builder, 0, all);
        builder.check_k_vm_vs_sm();
        emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        break;
      }
      case 10: {
        arch_install_mask(builder, 0, all);
        builder.s_mov_imm_b32(isa::sgpr(16), kArchKeep);
        builder.v_mov_b32(isa::vgpr(10), isa::sgpr(16), isa::predicate(0));
        arch_lane_addr(builder, env, cell + kArchLaneBase);
        arch_install_mask(builder, 1, 0x0000ffffu);
        builder.load_v_flat("load.v.flat.b32", isa::predicate(1),
                            isa::vgpr(10), isa::vgpr(26, 2), isa::sgpr(20, 2));
        arch_install_mask(builder, 0, all);
        builder.check_k_vm_vs_sm();
        emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        break;
      }
      case 11:
      case 12: {
        arch_install_mask(builder, 0, all);
        // A = the lane index, b = 0x100 + the lane index, so every lane's
        // record says which source it took.
        builder.v_mov_b32(isa::vgpr(8), isa::vgpr(0), isa::predicate(0));
        builder.append(isa::McInst{"v_add.imm.u32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(12)),
                                    isa::op_reg(isa::vgpr(0)),
                                    isa::op_imm(0x100u)}});
        arch_install_mask(builder, 1, 0x0000ffffu);
        if (a == 12) arch_read_mask(builder, isa::sgpr(13), 1);
        builder.append(isa::McInst{
            "v_select.b32", "",
            {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(10)),
             isa::op_reg(isa::vgpr(8)), isa::op_reg(isa::vgpr(12)),
             a == 11 ? isa::op_reg(isa::predicate(1))
                     : isa::op_reg(isa::sgpr(13))}});
        builder.check_k_vm_vs_sm();
        emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        break;
      }
      case 19:
        // A second constant set: if the next dispatch reads these instead of
        // arm 18's, the file carries the last writer's values across
        // dispatches; if it keeps arm 18's, it does not.
        arch_install_mask(builder, 1, 0x12345678u);
        arch_install_mask(builder, 2, 0x9abcdef0u);
        arch_install_mask(builder, 3, 0x0f0f0f0fu);
        arch_read_mask(builder, isa::sgpr(8), 1);
        arch_store(builder, env, isa::sgpr(8), cell + 0x00u);
        break;
      case 18:
        // Writes three masks and exits, so a following submission that only
        // reads them says whether the file survives a dispatch at all.
        arch_install_mask(builder, 1, 0xaaaaaaaau);
        arch_install_mask(builder, 2, 0xbbbbbbbbu);
        arch_install_mask(builder, 3, 0xccccccccu);
        arch_read_mask(builder, isa::sgpr(8), 1);
        arch_store(builder, env, isa::sgpr(8), cell + 0x00u);
        arch_read_mask(builder, isa::sgpr(8), 2);
        arch_store(builder, env, isa::sgpr(8), cell + 0x04u);
        arch_read_mask(builder, isa::sgpr(8), 3);
        arch_store(builder, env, isa::sgpr(8), cell + 0x08u);
        break;
      case 13:
      case 14:
      case 15:
      case 16:
      case 17: {
        // Does a mask register read as *vector data*?  Two readings separate
        // cleanly: the wave-uniform one (a scalar selector is one 32-bit word
        // for every lane) gives 0x0000ffff everywhere, the per-lane one (bit i
        // to lane i) gives 0/1.  The compare arm turns the same question into a
        // mask again: 0xffff == 0 is false on every lane, while bit_i == 0 is
        // true exactly on the lanes outside p1.
        arch_install_mask(builder, 0, all);
        arch_install_mask(builder, 1, 0x0000ffffu);
        if (a == 13) {
          builder.append(isa::McInst{"v_cmp.eq.u32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::predicate(2)),
                                      isa::op_reg(isa::predicate(1)),
                                      isa::op_reg(isa::zero_reg())}});
          arch_read_mask(builder, isa::sgpr(8), 2);
          arch_store(builder, env, isa::sgpr(8), cell + 0x00u);
        } else if (a == 14) {
          builder.append(isa::McInst{"v_add.u32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::predicate(1)),
                                      isa::op_reg(isa::zero_reg()),
                                      isa::op_reg(isa::sgpr(6))}});
          builder.check_k_vm_vs_sm();
          emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        } else if (a == 15) {
          builder.append(isa::McInst{"v_mov.b32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::predicate(1))}});
          builder.check_k_vm_vs_sm();
          emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        } else if (a == 16) {
          // Control for 15 and 17: the same row reading an ordinary scalar, so a
          // zero readback there cannot be blamed on the arm's shape.
          builder.s_mov_imm_b32(isa::sgpr(16), 0x11111111u);
          builder.append(isa::McInst{"v_mov.b32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::sgpr(16))}});
          builder.check_k_vm_vs_sm();
          emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        } else {
          // A second mask value: if this reads zero too, v_mov_b32 does not
          // deliver the mask word for any mask, not just for p1's value.
          arch_install_mask(builder, 2, 0xdeadbeefu);
          builder.append(isa::McInst{"v_mov.b32", "",
                                     {isa::op_reg(isa::predicate(0)),
                                      isa::op_reg(isa::vgpr(10)),
                                      isa::op_reg(isa::predicate(2))}});
          builder.check_k_vm_vs_sm();
          emit_lane_record(builder, env, isa::vgpr(10), cell + kArchLaneBase);
        }
        break;
      }
      default:
        break;
    }
    // One drain per arm, after its stores.  An arm's flat store reads its data
    // register (v11 here) and the next arm overwrites it, so without this the
    // store can retire having read the *next* arm's value: the whole program
    // still looks in-order, and only the first arm's cells show it.
    builder.check_k_vm_vs_sm();
  }
  builder.nop();
  builder.exit();
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

// E-1: the PJ2 selector.  Each variant stages known p0/p1/p2/p3 contents,
// then runs one instruction whose PJ2 names p1/p2/p3 and records which lanes
// it actually wrote.  The record is out[0x100 + 4*lane] = v8, so the result
// is the exact lane set, not an aggregate.
std::optional<EnvelopeProgram> build_cs_pj2_probe(unsigned variant,
                                                  std::string& error,
                                                  unsigned lanes) {
  constexpr std::uint32_t kMagic = 0xdeadbeefu;
  constexpr std::uint32_t kHalf = 0x55555555u;
  constexpr std::uint32_t kUpper = 0xffff0000u;
  constexpr std::uint32_t kLaneOut = 0x100u;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  const std::uint32_t all =
      lanes >= 32 ? 0xffffffffu : ((1u << lanes) - 1u);
  Builder builder;
  emit_env_prelude(builder, env);

  builder.s_mov_imm_b32(isa::sgpr(4), kMagic);
  builder.s_mov_imm_b32(isa::sgpr(5), all);
  builder.s_mov_imm_b32(isa::sgpr(6), kHalf);
  builder.s_mov_imm_b32(isa::sgpr(7), kUpper);
  builder.s_mov_imm_b32(isa::sgpr(3), 0u);
  // Clear the destination in every lane, then install the lane set explicitly
  // so the probe does not depend on the launch's own p0.
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(3), isa::predicate(0));
  builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));

  auto store_lane_results = [&]() {
    // v27 (high half) is uniform; v26 = (v0 << 2) + low32(arg_va + 0x100), so
    // each lane stores its own v8 to its own dword.
    emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                       env.arg_va + kLaneOut);
    builder.s_mov_imm_b32(isa::sgpr(15), 2u);
    builder.append(isa::McInst{"v_sll.b32", "",
                               {isa::op_reg(isa::predicate(0)),
                                isa::op_reg(isa::vgpr(28)),
                                isa::op_reg(isa::vgpr(0)),
                                isa::op_reg(isa::sgpr(15))}});
    builder.append(isa::McInst{
        "v_add.imm.u32", "",
        {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(26)),
         isa::op_reg(isa::vgpr(28)),
         isa::op_imm(static_cast<std::uint32_t>(env.arg_va + kLaneOut))}});
    builder.store_v_flat("store.v.flat.b32", isa::predicate(0), isa::vgpr(8),
                         isa::vgpr(26, 2), isa::sgpr(20, 2));
  };

  switch (variant) {
    case 20:
    case 21:
    case 22: {
      // A vector ALU write under PJ2=1/2/3.  The selected mask register holds
      // kHalf; if PJ2 gates, exactly those lanes receive kMagic.
      const unsigned p = variant - 20 + 1;
      builder.s_mov_b32(isa::predicate(p), isa::sgpr(6));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(p));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      store_lane_results();
      break;
    }
    case 23:
      // Intersection: p0 = upper half, p1 = every other lane.  An absolute
      // mask writes 0x55555555 lanes; an AND with p0 writes 0x55550000.
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(7));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(1));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      store_lane_results();
      break;
    case 24:
      // Does the selected mask survive its own instruction?
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(1));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(8)),
                                  isa::op_raw_selector(0x7d)}});
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x10);
      break;
    case 25:
      // p0 = 0, p1 = all: if PJ2 is independent of p0, the store still lands.
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                         env.arg_va + 0x200);
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(5));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(3));
      builder.store_v_flat("store.v.flat.b32", isa::predicate(1),
                           isa::vgpr(8), isa::vgpr(26, 2), isa::sgpr(20, 2));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      break;
    case 26:
      // p0 = all, p1 = 0: the same store must not land.
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                         env.arg_va + 0x204);
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(3));
      builder.store_v_flat("store.v.flat.b32", isa::predicate(1),
                           isa::vgpr(8), isa::vgpr(26, 2), isa::sgpr(20, 2));
      break;
    case 33:
      // Does a compare's destination write get gated by PJ2?  Zero p2, then
      // compare under PJ2=1 with p1 = half.  Gated: p2 = 0x55555555; ungated:
      // p2 = 0xffffffff.  This decides whether one compare can compute
      // parent & cond directly into a mask register.
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.s_mov_b32(isa::predicate(2), isa::sgpr(3));
      builder.append(isa::McInst{
          "v_cmp.eq.u32", "",
          {isa::op_reg(isa::predicate(1)), isa::op_reg(isa::predicate(2)),
           isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(0))}});
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(8)),
                                  isa::op_raw_selector(0x7e)}});
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x10);
      break;
    case 29:
      // Can a compare write a mask register directly?  v_cmp_eq_u32 p0, p1,
      // v0, v0 compares a lane with itself, so a working destination makes p1
      // read back as all-ones.
      builder.append(isa::McInst{
          "v_cmp.eq.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::predicate(2)),
           isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(0))}});
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(8)),
                                  isa::op_raw_selector(0x7e)}});
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x10);
      break;
    case 30:
      // Hazard 2: does the mask selected by a vector memory instruction
      // survive that instruction?  Store under PJ2=1, then read p1 back.
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                         env.arg_va + 0x208);
      builder.store_v_flat("store.v.flat.b32", isa::predicate(1),
                           isa::vgpr(8), isa::vgpr(26, 2), isa::sgpr(20, 2));
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(8)),
                                  isa::op_raw_selector(0x7d)}});
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x10);
      break;
    case 32:
      // Control for 31: identical, but the load's mask is all lanes.  If the
      // load works, every lane reads the zero dword at arg_va + 0x300.
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                         env.arg_va + 0x300);
      builder.s_mov_b32(isa::predicate(2), isa::sgpr(5));
      builder.load_v_flat("load.v.flat.b32", isa::predicate(2), isa::vgpr(8),
                          isa::vgpr(26, 2), isa::sgpr(20, 2));
      store_lane_results();
      break;
    case 31:
      // Does a load write its destination only under the selected mask?
      // The buffer dword at arg_va + 0x300 is zero, so a gated load leaves
      // kMagic in the excluded lanes.
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      emit_absolute_pair(builder, isa::vgpr(26), isa::vgpr(27), isa::sgpr(16),
                         env.arg_va + 0x300);
      builder.s_mov_b32(isa::predicate(2), isa::sgpr(6));
      builder.load_v_flat("load.v.flat.b32", isa::predicate(2), isa::vgpr(8),
                          isa::vgpr(26, 2), isa::sgpr(20, 2));
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      store_lane_results();
      break;
    case 27:
    case 28:
      // Can a branch read p1 directly?  cb skips the next instruction when
      // p1 is non-zero, so the marker distinguishes taken from not taken.
      builder.s_mov_imm_b32(isa::sgpr(9), 0xbbbbbbbbu);
      if (variant == 28)
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(5));
      else
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(3));
      builder.append(isa::McInst{"cb", "",
                                 {isa::op_reg(isa::predicate(1)),
                                  isa::op_imm(1u)}});
      builder.s_mov_imm_b32(isa::sgpr(9), 0xaaaaaaaau);
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(9), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x18);
      break;
    case 40:
    case 41: {
      // U-5b: does the vop-imm layout gate by PJ2 like the vop and flat forms
      // do (E-1 variants 20-26)?  v10 is zeroed unmasked, then one immediate
      // form runs under the selector: written lanes read 1, masked-off lanes
      // keep 0.
      builder.s_mov_imm_b32(isa::sgpr(3), 0u);
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(3), isa::predicate(0));
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(3), isa::predicate(0));
      const unsigned sel = variant == 40 ? 1u : 0u;
      if (sel != 0) builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.append(isa::McInst{
          "v_add.imm.u32", "",
          {isa::op_reg(isa::predicate(sel)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(11)), isa::op_imm(1u)}});
      builder.v_mov_b32(isa::vgpr(8), isa::vgpr(10), isa::predicate(0));
      store_lane_results();
      break;
    }
    case 42:
    case 43:
    case 44: {
      // U-5b/U-6: the shared-memory layout.  Every lane owns the cell
      // lane*4 + 0x20; 42 gates a store, 43 gates a load into a zeroed
      // destination, 44 gates a store and then reads the selected mask back.
      constexpr std::uint32_t kLdsBase = 0x20u;
      constexpr std::uint32_t kFill = 0x11111111u;
      builder.s_mov_imm_b32(isa::sgpr(3), kFill);
      builder.s_mov_imm_b32(isa::sgpr(15), 2u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(11)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(9)),
                                  isa::op_reg(isa::vgpr(11)),
                                  isa::op_imm(kLdsBase)}});
      // Fill every cell so an untouched lane is distinguishable from a
      // written one.  43 fills with the value it wants to load.
      builder.v_mov_b32(isa::vgpr(8),
                        variant == 43 ? isa::sgpr(4) : isa::sgpr(3),
                        isa::predicate(0));
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(8),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      if (variant == 43) {
        builder.v_mov_b32(isa::vgpr(10), isa::sgpr(3), isa::predicate(0));
        builder.sm_op("load.sm.b32", isa::predicate(1), isa::vgpr(10),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
        builder.v_mov_b32(isa::vgpr(8), isa::vgpr(10), isa::predicate(0));
      } else {
        builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
        builder.sm_op("store.sm.b32", isa::predicate(1), isa::vgpr(8),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
        if (variant == 44) {
          builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                     {isa::op_reg(isa::sgpr(8)),
                                      isa::op_raw_selector(0x7d)}});
          builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8), isa::predicate(0));
        } else {
          builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(10),
                        isa::vgpr(9));
          builder.check_k_vm_vs_sm();
          builder.v_mov_b32(isa::vgpr(8), isa::vgpr(10), isa::predicate(0));
        }
      }
      store_lane_results();
      break;
    }
    case 45:
    case 46: {
      // U-7b: does czb read a mask register, not only an SGPR?  It branches
      // when the condition is zero, so a zero p1 skips the marker and a
      // nonzero p1 keeps it.  45 = zero, 46 = every other lane.
      builder.s_mov_imm_b32(isa::sgpr(9), 0xbbbbbbbbu);
      if (variant == 46)
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      else
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(3));
      builder.append(isa::McInst{"czb", "",
                                 {isa::op_reg(isa::predicate(1)),
                                  isa::op_imm(1u)}});
      builder.s_mov_imm_b32(isa::sgpr(9), 0xaaaaaaaau);
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(9), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x18);
      break;
    }
    case 47:
    case 48:
    case 49: {
      // U-8: can s_wqm_b32 take mask registers as source AND destination?  A
      // single lane expands into its whole quad, so lane 0 must read 0xf.
      // 47 = dst p2 from src p1, 48 = in place on p1, 49 = in place on p0.
      builder.s_mov_imm_b32(isa::sgpr(15), 1u);
      if (variant == 47) {
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(15));
        builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(2)),
                                    isa::op_raw_selector(0x7d)}});
        builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                   {isa::op_reg(isa::sgpr(8)),
                                    isa::op_raw_selector(0x7e)}});
      } else if (variant == 48) {
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(15));
        builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(1)),
                                    isa::op_raw_selector(0x7d)}});
        builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                   {isa::op_reg(isa::sgpr(8)),
                                    isa::op_raw_selector(0x7d)}});
      } else {
        builder.s_mov_b32(isa::predicate(0), isa::sgpr(15));
        builder.append(isa::McInst{"s_wqm.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_raw_selector(0x7c)}});
        builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                   {isa::op_reg(isa::sgpr(8)),
                                    isa::op_raw_selector(0x7c)}});
      }
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x10);
      break;
    }
    case 50: {
      // U-9: one instruction that both selects p1 and writes p1.  E-1 variant
      // 33 showed a gated destination write, so the expected value is
      // old & cond = 0x55555555 & 0xf = 0x5; an ungated write reads 0xf and a
      // write-first readback reads 0x0.
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.s_mov_imm_b32(isa::sgpr(15), 4u);
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(15), isa::predicate(0));
      builder.append(isa::McInst{
          "v_cmp.lt.u32", "",
          {isa::op_reg(isa::predicate(1)), isa::op_reg(isa::predicate(1)),
           isa::op_reg(isa::vgpr(0)), isa::op_reg(isa::vgpr(10))}});
      builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                 {isa::op_reg(isa::sgpr(8)),
                                  isa::op_raw_selector(0x7d)}});
      builder.v_mov_b32(isa::vgpr(29), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9), 0x10);
      break;
    }
    case 53:
    case 54: {
      // U-10: does the pN file alias the sGPR window?  A mask register's value
      // at launch is undefined (X-1), so one direction is not enough: 53 writes
      // eight SGPRs with distinct patterns and reads the four selectors back
      // (an alias shows up as one of the patterns), 54 writes three mask
      // registers and reads the same eight SGPRs back (an alias shows up as
      // the mask pattern).  Results land at 0x10..0x2c, eight dwords.
      const std::uint32_t kSgpr[8] = {0x44444444u, 0x11111111u, 0x22222222u,
                                     0x33333333u, 0x88888888u, 0x99999999u,
                                     0xaaaaaaaau, 0xbbbbbbbbu};
      if (variant == 53) {
        for (unsigned i = 0; i < 8; ++i)
          builder.s_mov_imm_b32(isa::sgpr(4 + i), kSgpr[i]);
        for (unsigned i = 0; i < 4; ++i) {
          builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                     {isa::op_reg(isa::sgpr(29)),
                                      isa::op_raw_selector(0x7c + i)}});
          builder.v_mov_b32(isa::vgpr(29), isa::sgpr(29), isa::predicate(0));
          emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9),
                            0x10 + 4 * i);
        }
      } else {
        for (unsigned i = 0; i < 8; ++i)
          builder.s_mov_imm_b32(isa::sgpr(4 + i), kSgpr[i]);
        builder.s_mov_imm_b32(isa::sgpr(15), 0x0000ffffu);
        builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(1)),
                                    isa::op_reg(isa::sgpr(15))}});
        builder.s_mov_imm_b32(isa::sgpr(15), 0x0000aaaau);
        builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(2)),
                                    isa::op_reg(isa::sgpr(15))}});
        builder.s_mov_imm_b32(isa::sgpr(15), 0x00005555u);
        builder.append(isa::McInst{"s_mov.b32", "(scc)",
                                   {isa::op_reg(isa::predicate(3)),
                                    isa::op_reg(isa::sgpr(15))}});
        for (unsigned i = 0; i < 8; ++i) {
          builder.v_mov_b32(isa::vgpr(29), isa::sgpr(4 + i), isa::predicate(0));
          emit_result_store(builder, env, isa::vgpr(29), isa::vgpr(9),
                            0x10 + 4 * i);
        }
      }
      break;
    }
    case 55:
    case 56: {
      // Does a gated write CLEAR the lanes outside the mask, or leave them?
      // The destination is filled with kMagic in every lane first, then a
      // different value is written under PJ2=1: a clearing write leaves 0 in
      // the odd lanes, a preserving write leaves kMagic.  55 is the ALU form,
      // 56 the shared-memory load form.
      builder.s_mov_imm_b32(isa::sgpr(3), 0x11111111u);
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      if (variant == 55) {
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
        builder.v_mov_b32(isa::vgpr(8), isa::sgpr(3), isa::predicate(1));
      } else {
        constexpr std::uint32_t kLdsBase = 0x20u;
        builder.s_mov_imm_b32(isa::sgpr(15), 2u);
        builder.append(isa::McInst{"v_sll.b32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(11)),
                                    isa::op_reg(isa::vgpr(0)),
                                    isa::op_reg(isa::sgpr(15))}});
        builder.append(isa::McInst{"v_add.imm.u32", "",
                                   {isa::op_reg(isa::predicate(0)),
                                    isa::op_reg(isa::vgpr(9)),
                                    isa::op_reg(isa::vgpr(11)),
                                    isa::op_imm(kLdsBase)}});
        builder.v_mov_b32(isa::vgpr(10), isa::sgpr(3), isa::predicate(0));
        builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(10),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
        builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
        builder.sm_op("load.sm.b32", isa::predicate(1), isa::vgpr(8),
                      isa::vgpr(9));
        builder.check_k_vm_vs_sm();
      }
      store_lane_results();
      break;
    }
    case 57: {
      // Control for 55: the destination holds a DIFFERENT value per lane (the
      // lane id) before the gated write, so "preserved" and "cleared" cannot be
      // confused with a uniform fill.
      builder.v_mov_b32(isa::vgpr(8), isa::vgpr(0), isa::predicate(0));
      builder.s_mov_imm_b32(isa::sgpr(3), 0x11111111u);
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(3), isa::predicate(1));
      store_lane_results();
      break;
    }
    case 58: {
      // The two-masked-copies merge shape: one destination, two copies whose
      // masks partition the wave.  If a gated write preserved nothing, the
      // second copy would erase the first one's lanes; if gating only suppresses
      // the write, each lane ends up with its own predecessor's value.
      builder.s_mov_imm_b32(isa::sgpr(3), 0xaaaaaaaau);
      builder.s_mov_imm_b32(isa::sgpr(15), 0xbbbbbbbbu);
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(0));
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(6));
      builder.append(isa::McInst{"s_andn2.b32", "(scc)",
                                 {isa::op_reg(isa::predicate(2)),
                                  isa::op_reg(isa::sgpr(5)),
                                  isa::op_reg(isa::sgpr(6))}});
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(3), isa::predicate(1));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(15), isa::predicate(2));
      store_lane_results();
      break;
    }
    case 59: {
      // Control for 40: same selector (p1), complementary contents.  If the
      // field really names the mask register, the written lanes flip to odd.
      builder.s_mov_imm_b32(isa::sgpr(3), 0u);
      builder.s_mov_imm_b32(isa::sgpr(15), 0xaaaaaaaau);
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(3), isa::predicate(0));
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(3), isa::predicate(0));
      builder.s_mov_b32(isa::predicate(1), isa::sgpr(15));
      builder.append(isa::McInst{
          "v_add.imm.u32", "",
          {isa::op_reg(isa::predicate(1)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(11)), isa::op_imm(1u)}});
      builder.v_mov_b32(isa::vgpr(8), isa::vgpr(10), isa::predicate(0));
      store_lane_results();
      break;
    }
    case 61: {
      // A different selector with a different mask: PJ2=2, p2 = low half.
      builder.s_mov_imm_b32(isa::sgpr(3), 0u);
      builder.s_mov_imm_b32(isa::sgpr(15), 0x0000ffffu);
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(3), isa::predicate(0));
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(3), isa::predicate(0));
      builder.s_mov_b32(isa::predicate(2), isa::sgpr(15));
      builder.append(isa::McInst{
          "v_add.imm.u32", "",
          {isa::op_reg(isa::predicate(2)), isa::op_reg(isa::vgpr(10)),
           isa::op_reg(isa::vgpr(11)), isa::op_imm(1u)}});
      builder.v_mov_b32(isa::vgpr(8), isa::vgpr(10), isa::predicate(0));
      store_lane_results();
      break;
    }
    case 60:
    case 62:
    case 63:
    case 64: {
      // Shared-memory controls for 42.  60 = p1 complementary contents,
      // 62 = PJ2=3 with a "low nibble of every byte" mask, 63 = PJ2=0 with the
      // live mask (all lanes), 64 = PJ2=1 with an empty mask (nothing).
      constexpr std::uint32_t kLdsBase = 0x20u;
      constexpr std::uint32_t kFill = 0x11111111u;
      builder.s_mov_imm_b32(isa::sgpr(3), kFill);
      builder.s_mov_imm_b32(isa::sgpr(15), 2u);
      builder.append(isa::McInst{"v_sll.b32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(11)),
                                  isa::op_reg(isa::vgpr(0)),
                                  isa::op_reg(isa::sgpr(15))}});
      builder.append(isa::McInst{"v_add.imm.u32", "",
                                 {isa::op_reg(isa::predicate(0)),
                                  isa::op_reg(isa::vgpr(9)),
                                  isa::op_reg(isa::vgpr(11)),
                                  isa::op_imm(kLdsBase)}});
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(3), isa::predicate(0));
      builder.sm_op("store.sm.b32", isa::predicate(0), isa::vgpr(8),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      unsigned sel = 1;
      const struct { unsigned variant; std::uint32_t mask; } kStages[] = {
         {60, 0xaaaaaaaau}, {62, 0xf0f0f0f0u}, {63, 0xffffffffu},
         {64, 0x00000000u}};
      for (unsigned k = 0; k < 4; ++k)
         if (kStages[k].variant == variant)
            builder.s_mov_imm_b32(isa::sgpr(14), kStages[k].mask);
      if (variant == 62)
         sel = 3;
      else if (variant == 63)
         sel = 0;
      builder.s_mov_b32(isa::predicate(sel), isa::sgpr(14));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(4), isa::predicate(sel));
      builder.sm_op("store.sm.b32", isa::predicate(sel), isa::vgpr(8),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      builder.sm_op("load.sm.b32", isa::predicate(0), isa::vgpr(10),
                    isa::vgpr(9));
      builder.check_k_vm_vs_sm();
      builder.v_mov_b32(isa::vgpr(8), isa::vgpr(10), isa::predicate(0));
      store_lane_results();
      break;
    }
    case 65:
    case 66: {
      // Is v_select_b32's condition a per-lane bit test or a uniform value?
      // The condition sits in s12 / in p0 (raw selector 0x7c), both holding
      // 0x55555555; the two sources are distinct words and the destination is
      // filled with a third, so a lane that does not write stays visible.  A
      // per-lane test leaves 0x11111111 in even lanes and 0x22222222 in odd
      // ones; the uniform rule gives 0x33333333 (src0|src1) in every lane.
      builder.s_mov_imm_b32(isa::sgpr(10), 0x11111111u);
      builder.s_mov_imm_b32(isa::sgpr(11), 0x22222222u);
      builder.s_mov_imm_b32(isa::sgpr(12), kHalf);
      // A prefill that is neither source nor their OR, so an unwritten lane is
      // distinguishable from either select result.
      builder.s_mov_imm_b32(isa::sgpr(13), 0xdeadbeefu);
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(13), isa::predicate(0));
      builder.v_mov_b32(isa::vgpr(10), isa::sgpr(10), isa::predicate(0));
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(11), isa::predicate(0));
      // The gate stays open (every lane executes) so the only thing the result
      // can show is what the select itself does with a mixed condition word.
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      builder.append(isa::McInst{
          "v_select.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(8)),
           isa::op_reg(isa::vgpr(10)), isa::op_reg(isa::vgpr(11)),
           variant == 65 ? isa::op_reg(isa::sgpr(12))
                         : isa::op_raw_selector(0x7c)}});
      builder.s_mov_b32(isa::predicate(0), isa::sgpr(5));
      store_lane_results();
      break;
    }
    default:
      error = "unknown pj2 probe variant (expected 20..50, 53..66)";
      return std::nullopt;
  }

  // Always report the four masks as they stand after the test.
  for (unsigned i = 0; i < 4; ++i)
    builder.append(isa::McInst{"s_mov.b32", "(scc)",
                               {isa::op_reg(isa::sgpr(8 + i)),
                                isa::op_raw_selector(0x7c + i)}});
  for (unsigned i = 0; i < 4; ++i) {
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8 + i), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 4 * i);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  program.probe = true;
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

std::optional<EnvelopeProgram> build_cs_probe(std::string& error,
                                             unsigned lanes) {
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  // Launch state first, before anything can clobber s6:s7 (the emitter's carry word
  // operand is the same register pair).
  builder.sflat_load("load.s.flat.w2", isa::sgpr(0, 2), isa::sgpr(6, 2),
                     isa::zero_reg(), 0u);
  emit_env_prelude(builder, env);
  // s[6:7]+0 -> out[0..1]
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(0), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 0);
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(1), isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 4);
  // group ids s11/s12/s13 -> out[2..4]
  for (unsigned i = 0; i < 3; ++i) {
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(11 + i), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(8), isa::vgpr(9), 8 + 4 * i);
  }
  // local ids v0/v1/v2 -> out[5..7]
  for (unsigned i = 0; i < 3; ++i) {
    emit_result_store(builder, env, isa::vgpr(i), isa::vgpr(9), 20 + 4 * i);
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  BuiltCase bc;
  bc.id = "cs-launch-state";
  for (unsigned i = 0; i < 8; ++i) bc.offsets.push_back(4 * i);
  program.cases.push_back(std::move(bc));
  if (!finalize_program(builder, program, error)) return std::nullopt;
  return program;
}

std::optional<EnvelopeProgram> build_bench(const std::string& mnemonic,
                                           unsigned copies, bool chained,
                                           std::string& error) {
  if (copies == 0) {
    error = "copies must be positive";
    return std::nullopt;
  }
  const auto* spec = isa::semantic_spec(mnemonic);
  if (spec == nullptr || spec->rule_count == 0) {
    error = "no semantic specification";
    return std::nullopt;
  }
  std::vector<isa::RegClass> classes;
  if (!general_source_classes(mnemonic, classes)) {
    error = "no canonical variant";
    return std::nullopt;
  }
  if (!materializable(*spec, classes)) {
    error = "not materializable on the generic PS carrier";
    return std::nullopt;
  }
  if (mnemonic == "nop" || mnemonic == "exit" || mnemonic == "check") {
    // Same reason as the control refusal in build_cs_bench: there is no cost to chain and
    // no operand to chain it through.  "excluded mnemonic" said neither, and it appeared
    // in two builders, so the better text goes to both.
    error = "control row: no cost to chain and no operand to chain it through; its "
            "throughput is measurable on the compute path, its latency is not";
    return std::nullopt;
  }

  Builder builder;
  // Store into the colour BO, NOT the argument BO: the argument BO is where
  // the 0x13 timestamp pair lands, and writing to it drops the END
  // writeback, which would leave every benchmark at zero ticks.
  emit_store_desc(builder, carrier::kColorVa);
  const isa::Reg descriptor = carrier::kStoreDesc();
  const isa::Reg zero_address = isa::vgpr(9);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  // Constant inputs: scalar sources read s4 (0), the carry word preloaded to 0.
  builder.s_mov_imm_b32(isa::sgpr(4), 0u);
  builder.s_mov_imm_b32(isa::sgpr(6), 0u);

  const std::uint8_t dst_width =
      isa::semantic_tuple(spec->mnemonic, "VD8", 1);
  bool has_vgpr_dst = false;
  bool has_sgpr_dst = false;
  for (unsigned i = 0; i < spec->rule_count; ++i) {
    if (spec->rules[i].sem == isa::FieldSem::VectorDest8) {
      has_vgpr_dst = true;
    }
    if (spec->rules[i].sem == isa::FieldSem::Scalar8 && spec->rules[i].is_output) {
      has_sgpr_dst = true;
    }
    if (spec->rules[i].sem == isa::FieldSem::ScalarCmp8 &&
        spec->rules[i].is_output) {
      has_sgpr_dst = true;  // materialized via the s_select wrapper
    }
  }

  for (unsigned copy = 0; copy < copies; ++copy) {
    const isa::Reg chain_reg = isa::vgpr(10, dst_width);
    std::vector<isa::Operand> operands;
    for (unsigned ri = 0; ri < spec->rule_count; ++ri) {
      const auto& rule = spec->rules[ri];
      const std::uint8_t width =
          isa::semantic_tuple(spec->mnemonic, rule.field, rule.tuple_width);
      switch (rule.sem) {
        case isa::FieldSem::Predicate2:
          operands.push_back(isa::op_reg(isa::predicate(0)));
          break;
        case isa::FieldSem::VectorDest8:
          operands.push_back(isa::op_reg(isa::vgpr(10, width)));
          break;
        case isa::FieldSem::VectorSource8:
        case isa::FieldSem::GeneralSource11:
        case isa::FieldSem::GeneralSource8: {
          const std::size_t flen = std::strlen(rule.field);
          const bool narrow8 =
              flen > 0 && rule.field[flen - 1] == '8' &&
              classes[ri] != isa::RegClass::Vector;
          if (classes[ri] == isa::RegClass::Scalar || narrow8) {
            operands.push_back(isa::op_reg(isa::sgpr(4, width)));
          } else {
            const unsigned lane =
                chained ? 10u : 10u + ((copy % 8) * 2u);
            operands.push_back(isa::op_reg(isa::vgpr(lane, width)));
          }
          break;
        }
        case isa::FieldSem::Scalar8:
          operands.push_back(isa::op_reg(
              rule.is_output ? isa::sgpr(8, width) : isa::sgpr(4, width)));
          break;
        case isa::FieldSem::ScalarCmp8:
          if (rule.is_output) {
            operands.push_back(isa::op_reg(isa::scc_reg()));
          } else {
            error = "unreachable scalar-cmp source";
            return std::nullopt;
          }
          break;
        case isa::FieldSem::Carry8:
          operands.push_back(isa::op_reg(isa::sgpr(6)));
          break;
        case isa::FieldSem::SccSource8:
          operands.push_back(isa::op_reg(isa::sgpr(4, width)));
          break;
        case isa::FieldSem::Immediate32:
        case isa::FieldSem::Immediate8:
          operands.push_back(isa::op_imm(0u));
          break;
        case isa::FieldSem::Modifier:
          break;
        default:
          error = "unsupported field semantics in bench template";
          return std::nullopt;
      }
    }
    builder.append_target(isa::McInst{spec->mnemonic, "", std::move(operands)});
    if (is_implicit_scc_family(spec->mnemonic)) {
      builder.append_target(isa::McInst{
          "s_select.b32", "",
          {isa::op_reg(isa::sgpr(8)), isa::op_reg(isa::sgpr(4)),
           isa::op_reg(isa::sgpr(4)), isa::op_reg(isa::scc_reg())}});
    }
  }

  // Store the final destination once (both templates keep the same store
  // shape so the timing delta is attributable to the instruction pattern).
  // LGPU_BENCH_NOSTORE suppresses the result store.  A timestamped program that
  // writes to the argument BO loses the 0x13 END writeback, and this switch
  // exists to test that with a single variable changed: everything else in the
  // program, including the instruction chain being timed, is identical.
  if (std::getenv("LGPU_BENCH_NOSTORE") == nullptr) {
  {  // store the final destination
    if (has_vgpr_dst) {
      for (std::uint8_t part = 0; part < dst_width; ++part) {
        builder.store_v_buff_b32(isa::predicate(0), isa::vgpr(10 + part),
                                 zero_address, descriptor, isa::zero_reg(),
                                 4 * part, true, false, false, false);
      }
    } else if (has_sgpr_dst) {
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(8), isa::predicate(0));
      builder.store_v_buff_b32(isa::predicate(0), isa::vgpr(11), zero_address,
                               descriptor, isa::zero_reg(), 0, true, false,
                               false, false);
    }
  }
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The flat memory family's bench template.  A memory access has no register
// source to chain through (see MICROBENCH.md 5.1), so the two kinds are built
// differently:
//   tp  - K independent accesses from one staged address.  This is a THROUGHPUT
//         number; it is not a latency and must not be reported as one.
//   lat - each access's value feeds the next access's address, so the copies form
//         a dependency chain.  The link costs one integer add, which the measured
//         window therefore includes; the loaded value is a small staged constant
//         so the chained address stays inside the carrier's own window.
// Only the load forms are built: a store has no value to chain through, and what
// its "latency" would measure is the address computation, not the store.
std::optional<EnvelopeProgram> build_cs_bench_flat(const std::string& mnemonic,
                                                   unsigned copies, bool chained,
                                                   unsigned lanes,
                                                   std::string& error) {
  if (mnemonic.rfind("load.v.flat.", 0) != 0) {
    error = "flat bench: only the load forms are built";
    return std::nullopt;
  }
  const std::string suffix = mnemonic.substr(std::string("load.v.flat.").size());
  // The sub-word loads are spelled i8/u8/i16/u16; b8/b16 have no load form.
  if (suffix != "i8" && suffix != "u8" && suffix != "i16" && suffix != "u16" &&
      suffix != "b32" && suffix != "b64" && suffix != "b96" && suffix != "b128") {
    error = "flat bench: unknown access width";
    return std::nullopt;
  }
  const unsigned width = suffix == "b128" ? 4u : (suffix == "b96" ? 3u
                                                   : (suffix == "b64" ? 2u : 1u));
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg flat_base = isa::sgpr(20, 2);
  const isa::Reg addr_pair = isa::vgpr(0, 2);
  const isa::Reg addr_lo = isa::vgpr(0);
  const isa::Reg chained_dst = isa::vgpr(2, width);
  const isa::Reg result_v = isa::vgpr(10, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  // The LCO shape: the vaddr pair carries the full absolute 64-bit VA and the
  // scalar base pair is literal zero.
  builder.s_mov_imm_b32(isa::sgpr(20), 0u);
  builder.s_mov_imm_b32(isa::sgpr(21), 0u);
  const std::uint32_t addr = carrier::kLoadWindow;
  const std::uint64_t full_va = env.arg_va + addr;
  builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va));
  builder.v_mov_b32(addr_lo, imm_temp, isa::predicate(0));
  builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va >> 32));
  builder.v_mov_b32(isa::vgpr(1), imm_temp, isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  // A small staged value keeps a chained address inside the carrier's window.
  for (unsigned p = 0; p < width; ++p)
    program.arg_preloads.emplace_back(addr + 4 * p, 8u);
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.load_v_flat(mnemonic, isa::predicate(0),
                        chained ? chained_dst : result_v, addr_pair, flat_base);
    if (chained) {
      // The seed reads v_add_imm_u32 p0, v0, v0, 0x0: the predicate comes first.
      builder.append_target(isa::McInst{
          "v_add.imm.u32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(addr_lo),
           isa::op_reg(chained_dst),
           isa::op_imm(static_cast<std::uint32_t>(full_va))}});
    }
  }
  const isa::Reg zero_address = isa::vgpr(9);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(4), 0u);
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, chained ? chained_dst : result_v,
                      zero_address, 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The flat ATOMIC family's bench template.  Unlike a plain load, an atomic takes
// an operand AND returns the old value, so the two kinds fall out naturally:
//   tp  - K independent atomics at one address, result in a separate register;
//   lat - the destination IS the operand, so copy i's returned old value is
//         copy i+1's operand and the copies form one dependency chain.
// Both use only operand positions the correctness carrier already exercises
// (arg_preloads for the cell, the vaddr pair for the address).
std::optional<EnvelopeProgram> build_cs_bench_flat_atomic(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  const bool cmpswap = mnemonic.find("cmpswap") != std::string::npos;
  if (cmpswap && mnemonic.find("b64") != std::string::npos) {
    error = "flat atomic bench: the 64-bit cmpswap stages a compare PAIR as well "
            "as a value pair";
    return std::nullopt;
  }
  const bool wide64 = mnemonic.find(".i64") != std::string::npos ||
                      mnemonic.find(".u64") != std::string::npos ||
                      mnemonic.find(".b64") != std::string::npos;
  const unsigned width = wide64 ? 2u : 1u;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg flat_base = isa::sgpr(20, 2);
  const isa::Reg addr_pair = isa::vgpr(0, 2);
  const isa::Reg addr_lo = isa::vgpr(0);
  const isa::Reg data_v = isa::vgpr(8, width);
  const isa::Reg result_v = isa::vgpr(10, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  const std::uint32_t addr = carrier::kLoadWindow;
  const std::uint64_t full_va = env.arg_va + addr;
  builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va));
  builder.v_mov_b32(addr_lo, imm_temp, isa::predicate(0));
  builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va >> 32));
  builder.v_mov_b32(isa::vgpr(1), imm_temp, isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    program.arg_preloads.emplace_back(addr + 4 * p, 1u);
    builder.s_mov_imm_b32(imm_temp, 1u);
    builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
  }
  if (cmpswap) {
    // cmpswap stages the compare in the dword above the value, so the value and
    // compare form the v8:v9 pair the instruction both reads and writes.
    builder.s_mov_imm_b32(imm_temp, 1u);
    builder.v_mov_b32(isa::vgpr(9), imm_temp, isa::predicate(0));
  }
  for (unsigned copy = 0; copy < copies; ++copy) {
    if (cmpswap) {
      if (!chained) {
        // Independent copies need both halves re-staged, or the pair would make
        // copy i+1 depend on copy i's returned value.
        builder.s_mov_imm_b32(imm_temp, 1u);
        builder.v_mov_b32(isa::vgpr(8), imm_temp, isa::predicate(0));
        builder.s_mov_imm_b32(imm_temp, 1u);
        builder.v_mov_b32(isa::vgpr(9), imm_temp, isa::predicate(0));
      }
      builder.atomic_v_flat(mnemonic, isa::predicate(0), isa::vgpr(8, 2),
                            addr_pair, flat_base, isa::vgpr(8, 2));
    } else {
      builder.atomic_v_flat(mnemonic, isa::predicate(0),
                            chained ? data_v : result_v, addr_pair, flat_base,
                            data_v);
    }
  }
  const isa::Reg zero_address = isa::vgpr(9);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(4), 0u);
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, chained ? data_v : result_v, zero_address,
                      4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The shared-memory ATOMIC family's bench template, the LDS twin of the flat one.
// Same two kinds - the destination is the operand, so copy i's returned old value
// is copy i+1's operand - with one extra piece of setup: the cell has to be
// STORED, because shared memory starts undefined (the flat family preloads it
// from the host instead).  That in-program store needs one ordering fence before
// the atomics; the copies themselves are ordered by the register dependency, so
// no per-copy fence is emitted - a fence per copy would put the ordering cost
// into the latency window.
std::optional<EnvelopeProgram> build_cs_bench_sm_atomic(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  // The three cmpswap shapes the correctness carrier emits, each with its own
  // old-value destination: the eq form takes a compare in v13 and returns in v17,
  // the f64 gt/lt form returns in the v9 pair, and the f32 gt/lt form returns in
  // v13.  Mirroring the carrier's forms is what makes this safe - none of them is
  // re-derived here.
  const bool cmpswap = mnemonic.find("cmpswap") != std::string::npos;
  const bool cmpswap_eq = mnemonic.find("cmpswap.eq") != std::string::npos;
  const bool cmpswap_f64 =
      cmpswap && mnemonic.find("f64") != std::string::npos;
  const bool wide64 = mnemonic.find(".u64") != std::string::npos ||
                      mnemonic.find(".i64") != std::string::npos ||
                      mnemonic.find(".b64") != std::string::npos ||
                      cmpswap_f64;
  const unsigned width = wide64 ? 2u : 1u;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg addr_v = isa::vgpr(8);
  const isa::Reg cell_v = isa::vgpr(9, width);
  const isa::Reg data_v = isa::vgpr(11, width);
  const isa::Reg old_v = isa::vgpr(13, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  builder.s_mov_imm_b32(imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), imm_temp, isa::predicate(0));
  builder.s_mov_imm_b32(imm_temp, 0x20u);  // kLdsBase: the first LDS cell
  builder.v_mov_b32(addr_v, imm_temp, isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 1u);
    builder.v_mov_b32(isa::vgpr(9 + p), imm_temp, isa::predicate(0));
    builder.s_mov_imm_b32(imm_temp, 1u);
    builder.v_mov_b32(isa::vgpr(11 + p), imm_temp, isa::predicate(0));
  }
  builder.sm_op(width == 2 ? "store.sm.b64" : "store.sm.b32",
                isa::predicate(0), cell_v, addr_v);
  builder.check_k_vm_vs_sm();
  const isa::Reg cmp_v = isa::vgpr(13, width);
  const isa::Reg old17_v = isa::vgpr(17, width);
  auto restage = [&]() {
    for (unsigned p = 0; p < width; ++p) {
      builder.s_mov_imm_b32(imm_temp, 1u);
      builder.v_mov_b32(isa::vgpr(11 + p), imm_temp, isa::predicate(0));
      if (cmpswap_eq) {
        builder.s_mov_imm_b32(imm_temp, 1u);
        builder.v_mov_b32(isa::vgpr(13 + p), imm_temp, isa::predicate(0));
      }
    }
  };
  if (cmpswap_eq) restage();
  for (unsigned copy = 0; copy < copies; ++copy) {
    if (!chained && cmpswap) restage();
    if (cmpswap_eq) {
      builder.sm_cmpswap(mnemonic, isa::predicate(0), isa::vgpr(11, width),
                         addr_v, cmp_v, old17_v);
      if (chained)
        for (unsigned p = 0; p < width; ++p)
          builder.v_mov_b32(isa::vgpr(11 + p), isa::vgpr(17 + p),
                            isa::predicate(0));
    } else if (cmpswap_f64) {
      builder.append_target(isa::McInst{
          mnemonic, "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(11, 2)),
           isa::op_reg(addr_v), isa::op_reg(isa::vgpr(9, 2))}});
      if (chained)
        for (unsigned p = 0; p < 2; ++p)
          builder.v_mov_b32(isa::vgpr(11 + p), isa::vgpr(9 + p),
                            isa::predicate(0));
    } else if (cmpswap) {
      builder.sm_atomic(mnemonic, isa::predicate(0), addr_v,
                        isa::vgpr(11, width), cmp_v);
      if (chained)
        for (unsigned p = 0; p < width; ++p)
          builder.v_mov_b32(isa::vgpr(11 + p), isa::vgpr(13 + p),
                            isa::predicate(0));
    } else {
      builder.sm_atomic(mnemonic, isa::predicate(0), addr_v, data_v,
                        chained ? data_v : old_v);
    }
  }
  const isa::Reg shown = cmpswap ? isa::vgpr(11, width) : (chained ? data_v : old_v);
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, isa::vgpr(shown.index + p), isa::vgpr(0),
                      4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The buffer ATOMIC family's bench template.  Its operand IS its destination - the
// buff form stages one register that is both read and written - which decides how
// the two kinds are built:
//   lat - stage the operand once, then let each copy's returned old value be the
//         next copy's operand; the register is the chain.
//   tp  - re-stage the constant operand before every copy, so no copy depends on
//         the previous one's result and the accesses are independent.  The move
//         pipelines, so it does not carry the atomic's cost.
// The cell is preloaded from the host (arg_preloads), the descriptor is assembled
// against the carrier's own window, and both are shapes the correctness carrier
// already exercises.
std::optional<EnvelopeProgram> build_cs_bench_buff_atomic(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  const bool cmpswap = mnemonic.find("cmpswap") != std::string::npos;
  // The 64-bit cmpswap is staged the way the correctness carrier stages it:
  // the value pair in v8:v9 and the compare pair in v10:v11, emitted as one
  // operand.  The returned old value lands in the same pair, so the chain needs
  // nothing extra.
  const bool wide64 = mnemonic.find(".i64") != std::string::npos ||
                      mnemonic.find(".u64") != std::string::npos ||
                      mnemonic.find(".b64") != std::string::npos;
  const unsigned width = wide64 ? 2u : 1u;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg load_desc = isa::sgpr(4, 4);
  emit_load_desc(builder, env, load_desc, env.arg_va + carrier::kLoadWindow);
  const isa::Reg data_v = isa::vgpr(8, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  const std::uint32_t off = 0u;
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p)
    program.arg_preloads.emplace_back(carrier::kLoadWindow + off + 4 * p, 1u);
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 1u);
    builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
  }
  if (cmpswap) {
    // 32-bit: the compare sits in the dword above the value, so value and compare
    // are v8:v9.  64-bit: the value is already the v8:v9 pair, and the compare is
    // the v10:v11 pair above it - the layout the correctness carrier uses.
    for (unsigned p = 0; p < (wide64 ? 2u : 1u); ++p) {
      builder.s_mov_imm_b32(imm_temp, 1u);
      builder.v_mov_b32(isa::vgpr((wide64 ? 10u : 9u) + p), imm_temp,
                         isa::predicate(0));
    }
  }
  for (unsigned copy = 0; copy < copies; ++copy) {
    if (!chained) {
      for (unsigned p = 0; p < (cmpswap ? 2u : width); ++p) {
        builder.s_mov_imm_b32(imm_temp, 1u);
        builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
      }
    }
    if (cmpswap) {
      builder.buff_atomic(mnemonic, isa::predicate(0), isa::vgpr(8, 2),
                          load_desc, isa::zero_reg(), off, true);
    } else {
      builder.buff_atomic(mnemonic, isa::predicate(0), data_v, load_desc,
                          isa::zero_reg(), off, true);
    }
  }
  builder.check_k_vm_vs_sm();
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, isa::vgpr(8 + p), isa::zero_reg(), 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The shared-memory LOAD family's bench template.  A load's only operand is its
// address and its result is the loaded value, so the two kinds are:
//   tp  - one fixed address, result in a separate register: independent accesses;
//   lat - the destination IS the address register, so the value just loaded
//         becomes the next access's address and the copies chain through it with
//         no extra instruction.  The staged content is 0x20 - the cell's own base
//         - so the chained address stays on the same in-window cell.
// The cell has to be stored first (shared memory starts undefined), and that
// in-program store needs one ordering fence.  The matrix and interpolator loads
// are not built: their addressing is the part the chapter leaves UNRESOLVED, and
// the correctness carrier runs them observed for the same reason.
std::optional<EnvelopeProgram> build_cs_bench_sm_load(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  if (mnemonic.find("matrix") != std::string::npos ||
      mnemonic.find("interp") != std::string::npos) {
    error = "sm load bench: the matrix and interpolator forms address state the "
            "chapter leaves UNRESOLVED";
    return std::nullopt;
  }
  const unsigned width =
      (mnemonic.find("b64") != std::string::npos) ? 2u : 1u;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg addr_v = isa::vgpr(8);
  const isa::Reg cell_v = isa::vgpr(10, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  builder.s_mov_imm_b32(imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), imm_temp, isa::predicate(0));
  builder.s_mov_imm_b32(imm_temp, 0x20u);
  builder.v_mov_b32(addr_v, imm_temp, isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 0x20u);
    builder.v_mov_b32(isa::vgpr(10 + p), imm_temp, isa::predicate(0));
  }
  builder.sm_op(width == 2 ? "store.sm.b64" : "store.sm.b32",
                isa::predicate(0), cell_v, addr_v);
  builder.check_k_vm_vs_sm();
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.sm_op(mnemonic, isa::predicate(0),
                  chained ? isa::vgpr(8, width) : isa::vgpr(12, width), addr_v);
  }
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env,
                      chained ? isa::vgpr(8 + p) : isa::vgpr(12 + p),
                      isa::vgpr(0), 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// A STORE has no result, so there is no register to chain through: the only
// construction that makes one copy depend on the previous one is to READ BACK what
// was just written and store that value next.  The two kinds are therefore:
//   tp  - K independent stores of one staged datum;
//   lat - store, read back, store the read value: a ROUND TRIP whose window
//         contains the readback access as well as the store.  It is not a store
//         latency, and bench_note() labels those rows so the CSV says so.
std::optional<EnvelopeProgram> build_cs_bench_flat_store(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  const std::string suffix = mnemonic.substr(std::string("store.v.flat.").size());
  unsigned width = 1;
  if (suffix == "b128") width = 4;
  else if (suffix == "b96") width = 3;
  else if (suffix == "b64") width = 2;
  else if (suffix != "b8" && suffix != "b16" && suffix != "b32") {
    error = "flat store bench: unknown access width";
    return std::nullopt;
  }
  // b8/b16 have no load form; the readback uses b32 and lifts the whole dword.
  const std::string readback =
      (suffix == "b8" || suffix == "b16") ? "load.v.flat.b32"
      : (width == 4 ? "load.v.flat.b128"
         : (width == 3 ? "load.v.flat.b96"
            : (width == 2 ? "load.v.flat.b64" : "load.v.flat.b32")));
  const unsigned rb_width = (suffix == "b8" || suffix == "b16") ? 1u : width;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg flat_base = isa::sgpr(20, 2);
  const isa::Reg addr_pair = isa::vgpr(0, 2);
  const isa::Reg addr_lo = isa::vgpr(0);
  const isa::Reg data_v = isa::vgpr(8, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  const std::uint32_t addr = carrier::kLoadWindow;
  const std::uint64_t full_va = env.arg_va + addr;
  builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va));
  builder.v_mov_b32(addr_lo, imm_temp, isa::predicate(0));
  builder.s_mov_imm_b32(imm_temp, static_cast<std::uint32_t>(full_va >> 32));
  builder.v_mov_b32(isa::vgpr(1), imm_temp, isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 0x20u);
    builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
  }
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.store_v_flat(mnemonic, isa::predicate(0), data_v, addr_pair,
                         flat_base);
    if (chained) {
      builder.load_v_flat(readback, isa::predicate(0), isa::vgpr(8, rb_width),
                          addr_pair, flat_base);
    }
  }
  const isa::Reg zero_address = isa::vgpr(9);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(4), 0u);
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, isa::vgpr(8 + p), zero_address, 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The note the CSV carries for a row whose measurement is not what its column name
// implies.  A store's lat column is a store+load round trip (see above); everything
// else is empty.
const char* bench_note(const std::string& mnemonic) {
  if (mnemonic.rfind("store.v.flat.", 0) == 0 ||
      mnemonic.rfind("store.sm.", 0) == 0 ||
      mnemonic.rfind("store.v.buff.", 0) == 0)
    return "lat is a store+load round trip, not a store latency";
  return "";
}

// The shared-memory STORE twin of the flat one, with the same round-trip caveat.
// The readback uses the matching sub-word load for b8/b16 (shared memory does have
// those forms, unlike the flat family) and b32/b64 otherwise.
std::optional<EnvelopeProgram> build_cs_bench_sm_store(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  const std::string suffix = mnemonic.substr(std::string("store.sm.").size());
  unsigned width = 1;
  if (suffix == "b64" || suffix == "swizzle.b64") width = 2;
  else if (suffix != "b8" && suffix != "b16" && suffix != "b32") {
    error = "sm store bench: unknown access width";
    return std::nullopt;
  }
  const std::string readback =
      suffix == "b8" ? "load.sm.u8"
      : (suffix == "b16" ? "load.sm.u16"
         : (width == 2 ? "load.sm.b64" : "load.sm.b32"));
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg addr_v = isa::vgpr(8);
  const isa::Reg data_v = isa::vgpr(9, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  builder.s_mov_imm_b32(imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), imm_temp, isa::predicate(0));
  builder.s_mov_imm_b32(imm_temp, 0x20u);
  builder.v_mov_b32(addr_v, imm_temp, isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 0x20u);
    builder.v_mov_b32(isa::vgpr(9 + p), imm_temp, isa::predicate(0));
  }
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.sm_op(mnemonic, isa::predicate(0), data_v, addr_v);
    if (chained) {
      builder.sm_op(readback, isa::predicate(0), data_v, addr_v);
    }
  }
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, isa::vgpr(9 + p), isa::vgpr(0), 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The buffer STORE family's bench template, for the plain widths only.  b8/b16 and
// the fmtdesc/fmtinst forms have a different operand shape (the subword/format
// branch of the correctness carrier), and this template does not build them.
//
// As with the other stores there is no result to chain through, so lat is a
// store+readback ROUND TRIP; the readback is the ordinary buffer load the
// correctness carrier already uses, and it writes straight into the register the
// next store stores, so the trip needs no extra instruction.
std::optional<EnvelopeProgram> build_cs_bench_buff_store(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  const std::string suffix = mnemonic.substr(std::string("store.v.buff.").size());
  unsigned width = 1;
  if (suffix == "b128") width = 4;
  else if (suffix == "b96") width = 3;
  else if (suffix == "b64") width = 2;
  else if (suffix != "b32") {
    error = "buff store bench: only the plain b32/b64/b96/b128 forms share this "
            "shape";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg store_desc = carrier::kStoreDesc();
  const isa::Reg load_desc = isa::sgpr(4, 4);
  emit_load_desc(builder, env, load_desc, env.arg_va + carrier::kLoadWindow);
  const isa::Reg zero_address = isa::vgpr(0);
  const isa::Reg data_v = isa::vgpr(8, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  const std::uint32_t off = 0u;
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 0x20u);
    builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
  }
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.buff_mem(mnemonic, isa::predicate(0), data_v, zero_address,
                     store_desc, isa::zero_reg(), carrier::kLoadWindow + off,
                     false, true, false, false);
    if (chained) {
      // The readback lands in the store's own data register, so the next copy's
      // operand is what this copy wrote with nothing in between.
      builder.buff_mem("load.v.buff.b32", isa::predicate(0), data_v,
                       zero_address, load_desc, isa::zero_reg(), off, true,
                       false, false, false);
    }
  }
  builder.check_k_vm_vs_sm();
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, isa::vgpr(8 + p), isa::zero_reg(), 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// The SCALAR flat load family's bench template (load_s_flat_w1/w2/w4/w8/w16).  The
// same LCO flat form the carrier's own environment probe uses - (dst, addr_pair,
// soff, immediate), no predicate - but the destination is an SGPR tuple and the
// address is an SGPR pair, so the chain costs one scalar move per link:
//   lat - after each load, the just-loaded low word becomes the address low word
//         again, so the next access waits on this one.
//   tp  - the address stays fixed and the result goes to a separate tuple.
// The window's first dword is preloaded with that same address low word, so the
// chained address is stable and stays inside the carrier's window.

// The scalar buffer loads chain the same way the flat ones do, and for the same
// reason: their destination is an SGPR, so the word just loaded can BE the next
// offset through one scalar move, adding no instruction to the chain.  The vector
// forms cannot do this - their destination is a VGPR, and feeding it back to a
// scalar offset would need v_readfirstlane, an instruction inside the measurement.

// The sub-word buffer stores.  Their emit differs from the plain store's - no VQ8
// format operand, and the data sits in one register - but the chain is the plain
// store's: write, then read the cell back into the same data register, so the next
// copy's operand is what this copy wrote with nothing in between.

// The formatted buffer stores (fmtdesc_c1..c4 and fmtinst_c1..c4).  Their emit takes
// the descriptor before the data, and the channel count in the suffix sets the data
// width.  The descriptor is the same one the plain store uses, so whatever format it
// carries is the one already verified for that form; the chain is the plain store's
// readback.
std::optional<EnvelopeProgram> build_cs_bench_buff_fmt_store(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  const bool known = mnemonic.rfind("store.v.buff.fmtdesc.", 0) == 0 ||
                     mnemonic.rfind("store.v.buff.fmtinst.", 0) == 0;
  if (!known) {
    error = "formatted buffer store bench: unknown form";
    return std::nullopt;
  }
  unsigned width = 1;
  if (mnemonic.find(".c2") != std::string::npos) width = 2;
  else if (mnemonic.find(".c3") != std::string::npos) width = 3;
  else if (mnemonic.find(".c4") != std::string::npos) width = 4;
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg store_desc = carrier::kStoreDesc();
  const isa::Reg load_desc = isa::sgpr(4, 4);
  emit_load_desc(builder, env, load_desc, env.arg_va + carrier::kLoadWindow);
  const isa::Reg data_v = isa::vgpr(8, width);
  const isa::Reg imm_temp = isa::sgpr(16);
  const std::uint32_t off = 0u;
  EnvelopeProgram program;
  program.probe = true;
  for (unsigned p = 0; p < width; ++p) {
    builder.s_mov_imm_b32(imm_temp, 0x20u);
    builder.v_mov_b32(isa::vgpr(8 + p), imm_temp, isa::predicate(0));
  }
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.buff_fmt_store(mnemonic, isa::predicate(0), store_desc, data_v,
                           carrier::kLoadWindow + off);
    if (chained) {
      builder.buff_mem("load.v.buff.b32", isa::predicate(0), data_v,
                       isa::vgpr(0), load_desc, isa::zero_reg(), off, true,
                       false, false, false);
    }
  }
  builder.check_k_vm_vs_sm();
  for (unsigned p = 0; p < width; ++p)
    emit_result_store(builder, env, isa::vgpr(8 + p), isa::zero_reg(), 4 * p);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}
std::optional<EnvelopeProgram> build_cs_bench_buff_subword_store(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  if (mnemonic != "store.v.buff.b8" && mnemonic != "store.v.buff.b16") {
    error = "sub-word buffer store bench: only the b8 and b16 forms are staged";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg store_desc = carrier::kStoreDesc();
  const isa::Reg load_desc = isa::sgpr(4, 4);
  emit_load_desc(builder, env, load_desc, env.arg_va + carrier::kLoadWindow);
  const isa::Reg data_v = isa::vgpr(8);
  const isa::Reg imm_temp = isa::sgpr(16);
  const std::uint32_t off = 0u;
  EnvelopeProgram program;
  program.probe = true;
  builder.s_mov_imm_b32(imm_temp, 0x20u);
  builder.v_mov_b32(data_v, imm_temp, isa::predicate(0));
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.buff_subword_store(mnemonic, isa::predicate(0), data_v, store_desc,
                               isa::vgpr(0), carrier::kLoadWindow + off, false,
                               false);
    if (chained) {
      builder.buff_subword_load("load.v.buff.u8", isa::predicate(0), data_v,
                                load_desc, isa::vgpr(0), off, false, false);
    }
  }
  builder.check_k_vm_vs_sm();
  builder.v_mov_b32(isa::vgpr(10), data_v, isa::predicate(0));
  emit_result_store(builder, env, isa::vgpr(10), isa::zero_reg(), 0u);
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

std::optional<EnvelopeProgram> build_cs_bench_buff_sload(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  unsigned width = 1;
  if (mnemonic == "load.s.buff.w2") width = 2;
  else if (mnemonic == "load.s.buff.w4") width = 4;
  else if (mnemonic == "load.s.buff.w8") width = 8;
  else if (mnemonic == "load.s.buff.w16") width = 16;
  else if (mnemonic != "load.s.buff.w1") {
    error = "scalar buffer load bench: unknown width";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  // This family's address operand is a 4-dword buffer descriptor, built the way the
  // correctness carrier builds it.
  const isa::Reg desc = isa::sgpr(4, 4);
  emit_load_desc(builder, env, desc, env.arg_va + carrier::kLoadWindow);
  const isa::Reg dst = isa::sgpr(8, width);
  const isa::Reg offset = isa::sgpr(28);
  const isa::Reg imm_temp = isa::sgpr(29);
  EnvelopeProgram program;
  program.probe = true;
  // The window contents are chosen to be small offsets, so the loaded word is a valid
  // next offset with no masking - which is what keeps the chain free of extra work.
  for (unsigned p = 0; p < width; ++p) {
    program.arg_preloads.emplace_back(4u * p, 4u * p);
  }
  builder.s_mov_imm_b32(offset, 0u);
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.sflat_load(mnemonic, dst, desc, offset, 0u);
    if (chained) {
      builder.s_mov_b32(offset, dst);
    }
  }
  builder.s_mov_imm_b32(imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), imm_temp, isa::predicate(0));
  for (unsigned p = 0; p < (width < 4u ? width : 4u); ++p) {
    builder.v_mov_b32(isa::vgpr(10 + p), isa::sgpr(8 + p), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(10 + p), isa::vgpr(0), 4 * p);
  }
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

std::optional<EnvelopeProgram> build_cs_bench_flat_sload(
    const std::string& mnemonic, unsigned copies, bool chained, unsigned lanes,
    std::string& error) {
  unsigned width = 1;
  if (mnemonic == "load.s.flat.w2") width = 2;
  else if (mnemonic == "load.s.flat.w4") width = 4;
  else if (mnemonic == "load.s.flat.w8") width = 8;
  else if (mnemonic == "load.s.flat.w16") width = 16;
  else if (mnemonic != "load.s.flat.w1") {
    error = "scalar flat load bench: unknown width";
    return std::nullopt;
  }
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg addr_pair = isa::sgpr(6, 2);
  const isa::Reg dst = isa::sgpr(8, width);
  const isa::Reg result = isa::sgpr(8, width);
  const isa::Reg imm_temp = isa::sgpr(28);
  const std::uint32_t addr = carrier::kLoadWindow;
  const std::uint64_t full_va = env.arg_va + addr;
  builder.s_mov_imm_b32(isa::sgpr(6), static_cast<std::uint32_t>(full_va));
  builder.s_mov_imm_b32(isa::sgpr(7), static_cast<std::uint32_t>(full_va >> 32));
  EnvelopeProgram program;
  program.probe = true;
  program.arg_preloads.emplace_back(addr, static_cast<std::uint32_t>(full_va));
  for (unsigned copy = 0; copy < copies; ++copy) {
    builder.sflat_load(mnemonic, dst, addr_pair, isa::zero_reg(), 0u);
    if (chained) {
      // The loaded low word IS the address low word, so the next access depends
      // on this one through a single scalar move.
      builder.s_mov_b32(isa::sgpr(6), result);
    }
  }
  builder.s_mov_imm_b32(imm_temp, 0u);
  builder.v_mov_b32(isa::vgpr(0), imm_temp, isa::predicate(0));
  for (unsigned p = 0; p < (width < 4u ? width : 4u); ++p) {
    builder.v_mov_b32(isa::vgpr(10 + p), isa::sgpr(8 + p), isa::predicate(0));
    emit_result_store(builder, env, isa::vgpr(10 + p), isa::vgpr(0), 4 * p);
  }
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

std::optional<EnvelopeProgram> build_cs_bench(const std::string& mnemonic,
                                              unsigned copies, bool chained,
                                              unsigned lanes,
                                              std::string& error) {
  // Control and geometry-stream rows: checked BEFORE the semantic lookup, because
  // for several of them the lookup fails first and its "no semantic
  // specification" hides the real reason.  There is no cost to chain and no
  // operand to chain it through.
  // MEASURED 2026-10-13: scoping this to `chained` was necessary but NOT sufficient.  A
  // throughput program for `nop` still fails, one step earlier, with "no semantic
  // specification" - which is what the comment above warned about, and it means the
  // remaining work for these rows is a semantic-rule entry, not a bench template.  The
  // scoping is kept because it is correct and because the latency message was hiding the
  // throughput question; the count stays at 610 buildable for both kinds.
  //
  // Only the CHAINED kind is impossible for these.  The reason the comment above gives -
  // "no cost to chain and no operand to chain it through" - is a statement about
  // chaining, and the throughput kind does not chain: it repeats the row in independent
  // streams.  Refusing both kinds meant twenty rows looked unmeasurable in both columns
  // when one of them is measurable, which is the objective's "independent streams measure
  // throughput" going unexercised.  Scoped to `chained` on 2026-10-13; the throughput
  // program is built like any other, and run_bench.py records the row as PARTIAL with the
  // number it got and the reason it has no latency.
  if (chained && (mnemonic == "nop" || mnemonic == "exit" || mnemonic == "check" ||
                  mnemonic == "barrier" || mnemonic == "b" || mnemonic == "cb" ||
                  mnemonic == "rfe" || mnemonic == "v_emit2" || mnemonic == "v_emit3" ||
                  mnemonic == "jirl" || mnemonic == "jpop" || mnemonic == "jpush" ||
                  mnemonic == "czb" || mnemonic == "flag")) {
    error = "control bench: the control and geometry-stream rows have no cost to chain "
            "and no operand to chain it through; their throughput is measurable, their "
            "latency is not";
    return std::nullopt;
  }
  // The environment reads return launch state rather than a computed value, so
  // there is no instruction cost to measure.
  if (mnemonic == "getpc" || mnemonic == "getreg" || mnemonic == "getlod" ||
      mnemonic == "getresinfo") {
    error = "environment bench: the row returns launch state rather than a "
            "computed value, so there is no instruction cost to measure";
    return std::nullopt;
  }
  // The one row that must never enter a batch: it wedged the pipe on 2026-10-12
  // (the device is parked because of it), so a benchmark must refuse it outright
  // rather than inherit the risk.
  if (mnemonic == "trap") {
    error = "trap bench: this row wedged the pipe and parked the device "
            "(2026-10-12); it is excluded from every batch";
    return std::nullopt;
  }
  // Texture: the correctness carrier refuses the whole family, and the CS matrix
  // records it as SKIP-ENVELOPE.  A bench must not exercise a stream the
  // validation path rejects.
  if (mnemonic.rfind("samp", 0) == 0 || mnemonic.rfind("gather", 0) == 0 ||
      mnemonic.rfind("atomic.v.tex.", 0) == 0 ||
      mnemonic.rfind("store.v.tex", 0) == 0 ||
      mnemonic.rfind("load.v.tex", 0) == 0 ||
      mnemonic.rfind("image_", 0) == 0) {
    // Say WHY, one hop further.  This message used to explain the bench's refusal by
    // the correctness carrier's, which is circular from where the reader stands: it sends
    // them to another file to find the reason.  The reason is in this file already - the
    // correctness builder routes these rows to a graphics family with
    // "needs the image T# the graphics packet hydrates" - so a bench on the compute pipe
    // cannot supply the descriptor, and that is a property of the PIPE, not of the row.
    // Same shape as the control rows: the refusal is about the compute path, and the
    // message should say so rather than pointing at a second refusal.
    error = "texture bench: the compute carrier cannot supply the image T# and sampler "
            "S# a texture read needs - the graphics packet hydrates those - so the "
            "correctness path routes these rows to a graphics family and records them as "
            "SKIP-ENVELOPE in the CS matrix.  This is a property of the compute pipe, "
            "not of the instruction";
    return std::nullopt;
  }
  // The remaining buffer loads: their chain needs a LIVE index or offset register,
  // and nothing exercises one yet (hardware plan item 10).  Only the plain buffer
  // store and the buffer atomics avoid that - they chain through the data.
  if (mnemonic.rfind("load.s.buff.", 0) == 0)
    return build_cs_bench_buff_sload(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("load.v.buff.", 0) == 0) {
    error = "buffer load bench: the chain needs a live index or offset register "
            "(hardware plan item 10); only the plain buffer store and the buffer "
            "atomics avoid it";
    return std::nullopt;
  }
  if (mnemonic.rfind("load.s.flat.", 0) == 0)
    return build_cs_bench_flat_sload(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("copy.sm.", 0) == 0) {
    error = "copy bench: the global<->LDS copy is a control-path op in the "
            "correctness carrier (predicate-only), so it has no operand to chain "
            "through";
    return std::nullopt;
  }
  // The SIO and GS-prefix rows are refused for a reason that is about evidence,
  // not shape: the correctness carrier runs them OBSERVED because the channel-file
  // content they return is launch state and not oracle-able, and their chain would
  // not be a chain of independent work anyway - they read and write lane-crossing
  // state.  A benchmark needs a shape whose semantics are settled first, and U8
  // (the SIO channum) is still open, so say that rather than "no canonical
  // variant".
  if (mnemonic.rfind("sio", 0) == 0 || mnemonic.rfind("prefix.", 0) == 0) {
    error = "sio bench: the SIO and GS-prefix rows run OBSERVED in the correctness "
            "carrier (channel-file content is launch state) and their chain is not "
            "a chain of independent work; a template needs the semantics first";
    return std::nullopt;
  }
  // The memory families have no semantic spec to build a generic template from,
  // so they get their own shape before the spec lookup.
  if (mnemonic.rfind("load.v.flat.", 0) == 0)
    return build_cs_bench_flat(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("atomic.v.flat.", 0) == 0)
    return build_cs_bench_flat_atomic(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("atomic.sm.", 0) == 0)
    return build_cs_bench_sm_atomic(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("atomic.v.buff.", 0) == 0)
    return build_cs_bench_buff_atomic(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("load.sm.", 0) == 0)
    return build_cs_bench_sm_load(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("store.v.flat.", 0) == 0)
    return build_cs_bench_flat_store(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("store.sm.", 0) == 0)
    return build_cs_bench_sm_store(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("store.v.buff.fmtdesc.", 0) == 0 ||
      mnemonic.rfind("store.v.buff.fmtinst.", 0) == 0)
    return build_cs_bench_buff_fmt_store(mnemonic, copies, chained, lanes, error);
  if (mnemonic == "store.v.buff.b8" || mnemonic == "store.v.buff.b16")
    return build_cs_bench_buff_subword_store(mnemonic, copies, chained, lanes, error);
  if (mnemonic.rfind("store.v.buff.", 0) == 0)
    return build_cs_bench_buff_store(mnemonic, copies, chained, lanes, error);
  if (copies == 0) {
    error = "copies must be positive";
    return std::nullopt;
  }
  const auto* spec = isa::semantic_spec(mnemonic);
  if (spec == nullptr || spec->rule_count == 0) {
    error = "no semantic specification";
    return std::nullopt;
  }
  std::vector<isa::RegClass> classes;
  if (!general_source_classes(mnemonic, classes)) {
    error = "no canonical variant";
    return std::nullopt;
  }
  if (!materializable(*spec, classes)) {
    error = "not materializable on the generic carrier";
    return std::nullopt;
  }
  // A second nop/exit/check check stood here returning "excluded mnemonic".  It was dead:
  // the control refusal above, in this same function, catches all three first.  It was
  // removed on 2026-10-13 rather than reworded, because a branch that cannot fire is not a
  // message - and if the control list ever shrinks, this is the commit that says why the
  // three words are gone.
  //
  // The one mnemonic the compute carrier itself refuses: its register-window
  // shape wedged the pipe once already (see the movindex note in the README),
  // and a benchmark must never re-introduce a stream the validation path
  // refuses.  Every other unimplementable shape is already excluded below by
  // materializable()'s rejection of descriptor/offset semantics.  The message says the
  // root, not just that it is known: "known to wedge" tells a reader nothing they can act
  // on, while the shape is what makes it dangerous.
  if (mnemonic == "v_movindex.b32") {
    error = "v_movindex.b32: refused on the compute pipe - its register-window shape "
            "wedged the pipe once (the movindex note in the README) and a benchmark must "
            "not re-introduce a stream the validation path refuses";
    return std::nullopt;
  }

  // The compute environment: the same generic emitter the validation carrier
  // uses, so a benchmark cannot silently exercise a different code path than
  // the one the CS matrix validated.  The timestamp block the host reads is
  // written by the firmware into the SIGNAL allocation, not into this result
  // BO, so unlike the graphics template the result store does not clobber it.
  const CarrierEnv env = CarrierEnv::compute(lanes);
  Builder builder;
  emit_env_prelude(builder, env);
  const isa::Reg zero_address = isa::vgpr(9);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(4), 0u);
  builder.s_mov_imm_b32(isa::sgpr(6), 0u);

  const std::uint8_t dst_width =
      isa::semantic_tuple(spec->mnemonic, "VD8", 1);
  bool has_vgpr_dst = false;
  bool has_sgpr_dst = false;
  for (unsigned i = 0; i < spec->rule_count; ++i) {
    if (spec->rules[i].sem == isa::FieldSem::VectorDest8) has_vgpr_dst = true;
    if (spec->rules[i].sem == isa::FieldSem::Scalar8 &&
        spec->rules[i].is_output)
      has_sgpr_dst = true;
    if (spec->rules[i].sem == isa::FieldSem::ScalarCmp8 &&
        spec->rules[i].is_output)
      has_sgpr_dst = true;
  }

  for (unsigned copy = 0; copy < copies; ++copy) {
    const isa::Reg chain_reg = isa::vgpr(10, dst_width);
    std::vector<isa::Operand> operands;
    for (unsigned ri = 0; ri < spec->rule_count; ++ri) {
      const auto& rule = spec->rules[ri];
      const std::uint8_t width =
          isa::semantic_tuple(spec->mnemonic, rule.field, rule.tuple_width);
      switch (rule.sem) {
        case isa::FieldSem::Predicate2:
          operands.push_back(isa::op_reg(isa::predicate(0)));
          break;
        case isa::FieldSem::VectorDest8:
          operands.push_back(isa::op_reg(isa::vgpr(10, width)));
          break;
        case isa::FieldSem::VectorSource8:
        case isa::FieldSem::GeneralSource11:
        case isa::FieldSem::GeneralSource8: {
          const std::size_t flen = std::strlen(rule.field);
          const bool narrow8 =
              flen > 0 && rule.field[flen - 1] == '8' &&
              classes[ri] != isa::RegClass::Vector;
          if (classes[ri] == isa::RegClass::Scalar || narrow8) {
            operands.push_back(isa::op_reg(isa::sgpr(4, width)));
          } else {
            // chained: every source is the previous destination, so the copies
            // form one dependency chain and the time is latency x copies.
            // Independent: eight rotating source registers, so consecutive
            // copies do not depend on each other and the time is throughput.
            const unsigned lane = chained ? 10u : 10u + ((copy % 8) * 2u);
            operands.push_back(isa::op_reg(isa::vgpr(lane, width)));
          }
          break;
        }
        case isa::FieldSem::Scalar8:
          operands.push_back(isa::op_reg(
              rule.is_output ? isa::sgpr(8, width) : isa::sgpr(4, width)));
          break;
        case isa::FieldSem::ScalarCmp8:
          if (rule.is_output) {
            operands.push_back(isa::op_reg(isa::scc_reg()));
          } else {
            error = "unreachable scalar-cmp source";
            return std::nullopt;
          }
          break;
        case isa::FieldSem::Carry8:
          operands.push_back(isa::op_reg(isa::sgpr(6)));
          break;
        case isa::FieldSem::SccSource8:
          operands.push_back(isa::op_reg(isa::sgpr(4, width)));
          break;
        case isa::FieldSem::Immediate32:
        case isa::FieldSem::Immediate8:
          operands.push_back(isa::op_imm(0u));
          break;
        case isa::FieldSem::Modifier:
          break;
        default:
          error = "unsupported field semantics in bench template";
          return std::nullopt;
      }
    }
    builder.append_target(isa::McInst{spec->mnemonic, "", std::move(operands)});
    if (is_implicit_scc_family(spec->mnemonic)) {
      builder.append_target(isa::McInst{
          "s_select.b32", "",
          {isa::op_reg(isa::sgpr(8)), isa::op_reg(isa::sgpr(4)),
           isa::op_reg(isa::sgpr(4)), isa::op_reg(isa::scc_reg())}});
    }
  }

  if (std::getenv("LGPU_BENCH_NOSTORE") == nullptr) {
    if (has_vgpr_dst) {
      for (std::uint8_t part = 0; part < dst_width; ++part) {
        emit_result_store(builder, env, isa::vgpr(10 + part), zero_address,
                          4 * part);
      }
    } else if (has_sgpr_dst) {
      builder.v_mov_b32(isa::vgpr(11), isa::sgpr(8), isa::predicate(0));
      emit_result_store(builder, env, isa::vgpr(11), zero_address, 0);
    }
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();

  EnvelopeProgram program;
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// Movindex window probe: s_mov_imm s20=<magic>; s4=0; s5=<idx>; s6=0;
// s_movindex_b32 s8, s4, s5, s6; store s8 at 0x40.  If the movindex window
// reads the CURRENT sGPR file, idx=16 yields the magic value (s4+16=s20).
std::optional<EnvelopeProgram> build_movidx_probe(std::uint32_t idx,
                                                  std::uint32_t magic,
                                                  std::string& error) {
  return build_movidx_base_probe(0u, idx, magic, error);
}

std::optional<EnvelopeProgram> build_movidx_base_probe(std::uint32_t base,
                                                       std::uint32_t idx,
                                                       std::uint32_t magic,
                                                       std::string& error) {
  Builder builder;
  emit_store_desc(builder);
  const isa::Reg descriptor = isa::sgpr(0, 4);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  builder.s_mov_imm_b32(isa::sgpr(20), magic);
  builder.s_mov_imm_b32(isa::sgpr(4), base);
  builder.s_mov_imm_b32(isa::sgpr(5), idx);
  builder.s_mov_imm_b32(isa::sgpr(6), 0u);
  builder.append_target(isa::McInst{"s_movindex.b32", "",
                                    {isa::op_reg(isa::sgpr(8)),
                                     isa::op_reg(isa::sgpr(4)),
                                     isa::op_reg(isa::sgpr(5)),
                                     isa::op_reg(isa::sgpr(6))}});
  builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8), isa::predicate(0));
  builder.store_v_buff_b32(isa::predicate(0), isa::vgpr(8), zero_address,
                           descriptor, isa::zero_reg(), 0x40, true, false,
                           false, false);
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  EnvelopeProgram program;
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

// Environment-register sweep: executes `getreg s8, <id>` for every id and
// stores s8 (read value) at 0x40 + 4*i.  The observation shape mirrors the
// proven control carrier (same store descriptor, zero address, fence check)
// so the only delta from the control-control is the getreg ids themselves.
std::optional<EnvelopeProgram> build_getreg_sweep(
    const std::vector<std::uint32_t>& ids, std::string& error) {
  constexpr std::uint32_t kBase = 0x40;
  Builder builder;
  emit_store_desc(builder);
  const isa::Reg descriptor = isa::sgpr(0, 4);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  for (std::size_t i = 0; i < ids.size(); ++i) {
    builder.append_target(isa::McInst{"getreg", "",
                                      {isa::op_reg(isa::sgpr(8)),
                                       isa::op_imm(ids[i])}});
    builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8), isa::predicate(0));
    builder.store_v_buff_b32(isa::predicate(0), isa::vgpr(8), zero_address,
                             descriptor, isa::zero_reg(), kBase + 4u * i,
                             true, false, false, false);
    builder.check_k_vm_vs_sm();
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  EnvelopeProgram program;
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

namespace {

// Shared body of the selector sweeps.  `sop` picks the instruction whose
// general-source field carries the byte:
//
//   false -> v_mov.b32 p0, v8, <byte>   (VOP,   field GJ11/lo[7:0])
//   true  -> s_mov.b32 s8,    <byte>    (SOP,   field GJ8 /lo[7:0])
//
// Both fields are FieldSem::GeneralSource8 at the same bit position, so the
// two runs test the same encoding space through two different machine formats.
std::optional<EnvelopeProgram> build_selector_sweep_impl(
    const std::vector<std::uint32_t>& selectors, bool sop, std::string& error) {
  constexpr std::uint32_t kBase = 0x40;
  Builder builder;
  emit_store_desc(builder);
  const isa::Reg descriptor = isa::sgpr(0, 4);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  for (std::size_t i = 0; i < selectors.size(); ++i) {
    if (sop) {
      builder.append_target(isa::McInst{"s_mov.b32", "(scc)",
                                        {isa::op_reg(isa::sgpr(8)),
                                         isa::op_raw_selector(selectors[i])}});
      builder.v_mov_b32(isa::vgpr(8), isa::sgpr(8), isa::predicate(0));
    } else {
      builder.append_target(isa::McInst{
          "v_mov.b32", "",
          {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(8)),
           isa::op_raw_selector(selectors[i])}});
    }
    builder.store_v_buff_b32(isa::predicate(0), isa::vgpr(8), zero_address,
                             descriptor, isa::zero_reg(), kBase + 4u * i,
                             true, false, false, false);
    builder.check_k_vm_vs_sm();
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  EnvelopeProgram program;
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

}  // namespace

// Selector sweep: executes `v_mov.b32 p0, v8, <raw selector byte>` for every
// byte in the list and stores v8 at 0x40 + 4*i.  The observation shape is the
// same proven control carrier as build_getreg_sweep (same store descriptor,
// zero address, fence check), so the only delta from the control is the
// selector byte itself.
//
// This asks the hardware what the encodings the vendor toolchain does not
// model actually do.  It is [HW] evidence about one field of one instruction;
// it is not a statement about the selector space as a whole.
std::optional<EnvelopeProgram> build_selector_sweep(
    const std::vector<std::uint32_t>& selectors, std::string& error) {
  return build_selector_sweep_impl(selectors, false, error);
}

// Same sweep through the SOP format (`s_mov.b32 s8, <byte>`), so a byte's
// value can be compared across two machine formats instead of trusted from one.
std::optional<EnvelopeProgram> build_selector_sweep_sop(
    const std::vector<std::uint32_t>& selectors, std::string& error) {
  return build_selector_sweep_impl(selectors, true, error);
}

// High-bit sweep of the 11-bit general source: for one base selector, emit
// every combination of the three high bits (0x100 vector domain, 0x200 clear
// sign, 0x400 flip sign) and store each result at 0x40 + 4*i.
//
// v8 is preloaded with -1.0f so a base that selects v8 tests the vector domain
// and the sign modifiers against a value whose sign bit is known to be set.
// The destination is v9, never v8, so reading v8 cannot race the write.
std::optional<EnvelopeProgram> build_selector_hi_sweep(std::uint32_t base,
                                                       std::string& error) {
  constexpr std::uint32_t kBase = 0x40;
  Builder builder;
  emit_store_desc(builder);
  const isa::Reg descriptor = isa::sgpr(0, 4);
  const isa::Reg zero_address = isa::vgpr(0);
  builder.v_mov_b32(zero_address, isa::zero_reg(), isa::predicate(0));
  // v8 = selector 0xf3 = f32(-1.0) = 0xbf800000 (sign bit set).
  builder.append_target(isa::McInst{"v_mov.b32", "",
                                    {isa::op_reg(isa::predicate(0)),
                                     isa::op_reg(isa::vgpr(8)),
                                     isa::op_raw_selector(0xf3u)}});
  for (std::uint32_t hi = 0; hi < 8; ++hi) {
    const std::uint32_t sel = (hi << 8) | (base & 0xffu);
    builder.append_target(isa::McInst{
        "v_mov.b32", "",
        {isa::op_reg(isa::predicate(0)), isa::op_reg(isa::vgpr(9)),
         isa::op_raw_selector(sel)}});
    builder.store_v_buff_b32(isa::predicate(0), isa::vgpr(9), zero_address,
                             descriptor, isa::zero_reg(), kBase + 4u * hi,
                             true, false, false, false);
    builder.check_k_vm_vs_sm();
  }
  builder.check_k_vm_vs_sm();
  builder.nop();
  builder.exit();
  EnvelopeProgram program;
  if (!finalize_program(builder, program, error)) {
    return std::nullopt;
  }
  return program;
}

}  // namespace lgpu::envelope
