// v_cmp_lt_u16 -- Compares two unsigned 16-bit integers for less-than and writes a lane mask: `d[i] = (a[i] < b[i])`.
//

dst[0] = cmp_lt_u16(src[0], src[1]);
