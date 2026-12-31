# Paridade da descodificação dq8 (PE-I3-S3)
Shader sem operações de subgrupo: executável em llvmpipe. Não qualifica os kernels completos.
1. `g++ -O2 run.cpp -o <pasta>/run -lvulkan` e correr parity.py a partir de <pasta>.
2. Copiar dq8_vectors.rs para crates/ocak-gguf/examples/ e `cargo run --example dq8_vectors -- <vetores> 1`.
3. Copiar dq8_unit.comp para <vetores>; `python3 parity.py <shaders base> <shaders candidato> <vetores>`.
Falha se algum valor finito diferir entre base, candidato e referência CPU.
