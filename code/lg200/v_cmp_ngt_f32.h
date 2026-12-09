// v_cmp_ngt_f32 -- Compares two f32 values with the not-greater-than predicate, an unordered pair reporting true: `d[i] = ((a[i] <= b[i]) || unordered)`.
//

dst[0] = cmp_ngt_f32(src[0], src[1], policy);
