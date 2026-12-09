// v_bperm_sm_b32 -- Gathers one lane of a 32-bit vector word into every lane, with a per-lane byte-addressed index: `d[lane] = a[(sel[lane] >> 2) & 31]`.
//
// The operands are a wave, not a scalar tuple: the source and the selector are
// per-lane tables, so a case stages one word per lane.  Eight lanes separate
// every rule this row states - the five-bit index mask, the two dropped low
// bits of the byte address, and the out-of-wave read - and eight is what the
// destination array holds.
//
//   src[0]                 the execution mask, bit l = lane l active
//   src[1 + l]             the source word of lane l
//   src[1 + 8 + l]         the selector of lane l
//   src[1 + 16 + l]        lane l's previous destination word
//   dst[l]                 the word lane l ends with

const unsigned lanes = 8;
const u32 mask = src[0];
u32 a[lanes], sel[lanes], prev[lanes];
for (unsigned l = 0; l < lanes; ++l) {
  a[l] = src[1 + l];
  sel[l] = src[1 + lanes + l];
  prev[l] = src[1 + 2 * lanes + l];
}
for (unsigned l = 0; l < lanes; ++l) {
  const unsigned index = (sel[l] >> 2) & 31u;
  const u32 gathered = index < lanes ? a[index] : 0u;
  dst[l] = ((mask >> l) & 1u) != 0u ? gathered : prev[l];
}
