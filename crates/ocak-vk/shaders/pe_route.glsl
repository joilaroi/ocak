// Shared verbatim with the CPU control. Mode 2 owns two u32 words.
float pe_logit(float value) {
    if (isnan(value) || isinf(value)) {
        atomicOr(aux[0], 1u);
        return 0.0;
    }
    return value;
}

uint pe_fault(uint id, uint count, float weight, bool duplicate) {
    uint bits = (id >= count || isnan(weight) || isinf(weight) || weight < 0.0) ? 2u : 0u;
    return bits | (duplicate ? 4u : 0u);
}
