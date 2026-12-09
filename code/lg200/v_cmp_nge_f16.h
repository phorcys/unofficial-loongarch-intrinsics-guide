// v_cmp_nge_f16 -- Compares two f16 values with the not-greater-or-equal predicate, an unordered pair reporting true: `d[i] = ((a[i] < b[i]) || unordered)`.
//

dst[0] = cmp_nge_f16(src[0], src[1], policy);
