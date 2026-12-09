// v_cmp_lt_u32 -- Compares two unsigned 32-bit integers for less-than and writes a lane mask: `d[i] = (a[i] < b[i])`.
//

dst[0] = cmp_lt_u32(src[0], src[1]);
