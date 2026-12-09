// s_and_b32 -- Computes the bitwise AND of two 32-bit scalars: `d = a & b`.
//
// [HW-observed] Lane-mask registers are legal sources and destination: with
// p0 = 0xf0f0f0f0 and p1 = 0x0ff00ff0, s_and_b32 p2, p0, p1 wrote 0x00f000f0
// into p2.
//

dst[0] = src[0] & src[1];
