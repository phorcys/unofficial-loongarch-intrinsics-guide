// v_firstv2s_b32 -- Copies the 32-bit value of the first active lane to a scalar register: `s = a[lane]`.
//
//   src[0]              the execution mask, bit l = lane l active
//   src[1 + l]          the source word of lane l
//   src[9]              the scalar destination's previous word
//   dst[0]              the word the scalar ends with
//
// A mask of zero writes nothing, so the destination keeps its previous word; a
// mask bit that names a lane outside the wave reads as zero, and the lowest set
// bit decides, not the lowest lane that happens to carry data.

const unsigned lanes = 8;
const u32 mask = src[0];
u32 a[lanes];
for (unsigned l = 0; l < lanes; ++l) a[l] = src[1 + l];
u32 result = src[1 + lanes];
for (unsigned l = 0; l < 32; ++l) {
  if (((mask >> l) & 1u) != 0u) {
    result = l < lanes ? a[l] : 0u;
    break;
  }
}
dst[0] = result;
