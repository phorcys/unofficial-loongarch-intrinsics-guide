// v_add_i32 -- Adds two i32 values with wraparound: `d = a + b` (mod 2^32).
//

// The second result (the carry word) is not modelled: the existing
// case-vector interface requests only the vector result.
dst[0] = src[0] + src[1];
