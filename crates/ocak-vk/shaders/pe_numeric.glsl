// Record only anomalies. A finite placeholder keeps all later addresses
// bounded until the host rejects the entire recording at its fence.
float pe_checked(float x, uint mask) {
    if ((floatBitsToUint(x) & 0x7fffffffu) >= 0x7f800000u) {
        atomicOr(faults[0], mask);
        return 0.0;
    }
    return x;
}
