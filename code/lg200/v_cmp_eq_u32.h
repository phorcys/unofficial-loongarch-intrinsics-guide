// v_cmp_eq_u32 -- Compares two unsigned 32-bit integers lane by lane for equality and writes the lane mask to `RD8`.
//
// [HW-observed] LG200 CPIPE, 32 lanes: RD8 naming an ordinary scalar receives the
// per-lane bitmap (`0x00000001` for `s4 = 0`, `0x80000000` for `s4 = 31`), and
// the word is intersected with the mask in effect (`0` under `p0 = 0x0000ffff`).
// The sixteen-lane case vectors below hold `0x0000ffff` for the all-true rows
// because sixteen lanes are active in that carrier.
//

dst[0] = cmp_eq_u32(src[0], src[1]);
