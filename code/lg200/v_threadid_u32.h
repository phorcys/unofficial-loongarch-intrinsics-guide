// v_threadid_u32 -- Writes each lane's unsigned thread identifier, its position within the wave.
//
//   src[0]              the execution mask, bit l = lane l active
//   src[1 + l]          lane l's previous destination word
//   dst[l]              the word lane l ends with
//
// The identifier is the lane's position in the wave and carries no group or
// wave base; an excluded lane is not written.  Eight lanes keep the model
// inside the destination array; the measured range at 16 and 32 lanes is 0..15
// and 0..31, and a 64-lane group still restarts at zero.

const unsigned lanes = 8;
const u32 mask = src[0];
for (unsigned l = 0; l < lanes; ++l) {
  dst[l] = ((mask >> l) & 1u) != 0u ? l : src[1 + l];
}
