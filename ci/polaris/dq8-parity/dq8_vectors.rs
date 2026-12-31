// uso: dq8_vectors <pasta> <semente>  — blocos aleatórios, referência CPU e tabela GPU
use ocak_gguf::{iq_tables, quant::dequantize_row, GgmlType};
use GgmlType::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (dir, mut s) = (&a[1], a[2].parse::<u64>().unwrap() * 0x9E3779B97F4A7C15 + 1);
    let n = 524_032usize; // 2047 superblocos de 256
    for (name, t) in [("Q8_0", Q8_0), ("IQ1_S", IQ1S), ("IQ1_M", IQ1M), ("IQ2_XXS", IQ2XXS), ("IQ2_XS", IQ2XS), ("IQ2_S", IQ2S), ("IQ3_XXS", IQ3XXS), ("IQ3_S", IQ3S)] {
        let len = t.row_bytes(n).unwrap();
        let src: Vec<u8> = (0..len).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 24) as u8 }).collect();
        let mut dst = vec![0f32; n];
        dequantize_row(t, &src, &mut dst, n);
        let mut padded = src.clone();
        padded.resize((len + 19) & !3, 0);
        std::fs::write(format!("{dir}/{name}.w"), padded).unwrap();
        std::fs::write(format!("{dir}/{name}.ref"), dst.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    }
    std::fs::write(format!("{dir}/tbl"), iq_tables::packed_gpu_table().iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}
