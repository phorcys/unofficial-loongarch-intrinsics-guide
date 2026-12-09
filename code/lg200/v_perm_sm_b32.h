// v_perm_sm_b32 -- Scatters one lane of a 32-bit vector word into the lane named by a per-lane byte-addressed index: `d[(sel[lane] >> 2) & 31] = a[lane]`.
//
// Same wave layout as v_bperm_sm_b32 (see its header): mask, the source table,
// the selector table, and the destination's previous words.
//
//   dst[l] starts as lane 0's word on every active lane, zero when lane 0 is
//   inactive; each active lane then writes its word into the lane its own
//   selector names, in lane order, so where several lanes name one target the
//   highest-numbered one wins.  A write lands only if the target lane is
//   active, and an index past the wave writes nothing.

const unsigned lanes = 8;
const u32 mask = src[0];
u32 a[lanes], sel[lanes], prev[lanes];
for (unsigned l = 0; l < lanes; ++l) {
  a[l] = src[1 + l];
  sel[l] = src[1 + lanes + l];
  prev[l] = src[1 + 2 * lanes + l];
}
const u32 base = ((mask >> 0) & 1u) != 0u ? a[0] : 0u;
for (unsigned l = 0; l < lanes; ++l) {
  dst[l] = ((mask >> l) & 1u) != 0u ? base : prev[l];
}
for (unsigned l = 0; l < lanes; ++l) {
  const unsigned target = (sel[l] >> 2) & 31u;
  if (((mask >> l) & 1u) != 0u && target < lanes &&
      ((mask >> target) & 1u) != 0u) {
    dst[target] = a[l];
  }
}
