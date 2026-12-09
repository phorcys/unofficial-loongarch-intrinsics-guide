// v_cmp_imm_nge_f32 -- Compares each f32 lane with the literal under the not-greater-or-equal predicate, an unordered pair reporting true: `d[i] = ((a[i] < b[i]) || unordered)`.
//

dst[0] = cmp_nge_f32(src[0], src[1], policy);
