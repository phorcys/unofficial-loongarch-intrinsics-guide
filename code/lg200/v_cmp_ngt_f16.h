// v_cmp_ngt_f16 -- Compares two f16 values with the not-greater-than predicate, an unordered pair reporting true: `d[i] = ((a[i] <= b[i]) || unordered)`.
//

dst[0] = cmp_ngt_f16(src[0], src[1], policy);
