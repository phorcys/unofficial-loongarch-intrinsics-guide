// v_v2s_b32 -- Copies the selected active lane's 32-bit value into the scalar destination.
//
//   src[0]              the execution mask, bit l = lane l active
//   src[1 + l]          the source word of lane l
//   src[1 + 8 + l]      the selector of lane l
//   src[17]             the scalar destination's previous word
//   dst[0]              the word the scalar ends with
//
// Several lanes name a lane each and only the lowest-numbered ACTIVE lane is
// consulted, so the selector is a per-lane table rather than one word.  The
// lane it names need not be active: the word is read from the vector register
// file, not from the mask.

const unsigned lanes = 8;
const u32 mask = src[0];
u32 a[lanes], sel[lanes];
for (unsigned l = 0; l < lanes; ++l) {
  a[l] = src[1 + l];
  sel[l] = src[1 + lanes + l];
}
u32 result = src[1 + 2 * lanes];
for (unsigned l = 0; l < lanes; ++l) {
  if (((mask >> l) & 1u) != 0u) {
    const unsigned lane = sel[l] & 31u;
    result = lane < lanes ? a[lane] : 0u;
    break;
  }
}
dst[0] = result;
