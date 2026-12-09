// v_mov_b32 -- Copies a 32-bit pattern to the vector destination unchanged: `d = a`.
//
// [HW-observed] Under a partial mask the excluded lanes keep their previous
// value: LG200 CPIPE, 32 lanes, p1 = 0x0000ffff, destination preloaded to
// 0xdeadbeef left lanes 16..31 at 0xdeadbeef while v_mov_b32 v10, 0 wrote zero
// into lanes 0..15.  The zero a gated v_mov_b32 0 writes appears only in the
// selected lanes.
//

dst[0] = src[0];
