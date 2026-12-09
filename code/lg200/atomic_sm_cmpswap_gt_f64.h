// atomic_sm_cmpswap_gt_f64 -- Compare the shared-memory binary64 value with the source for greater than. On tested LG200 hardware the cell retained its old value even when the comparison was true.
//

u64 updated = sm_cmpswap_gt_f64(((u64)src[0] | ((u64)src[0+1] << 32)), ((u64)src[2] | ((u64)src[2+1] << 32)));
dst[0] = src[0];
dst[1] = src[1];
dst[2] = (u32)(updated & 0xffffffffu);
dst[3] = (u32)(updated >> 32);
