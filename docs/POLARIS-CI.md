# PE-CI-01 — piloto experimental
Base: ac7a163f4acbe51b16bc10f8b5854ede348be7c6 (A04 original).
Push deliberado para pe/ci dispara dois jobs Linux sequenciais, máximo 30 minutos cada. Não abrir PR, não criar tags, não alterar master. Não há workflow_dispatch porque o workflow não está no ramo default. Não há publicação de releases nem GPU física.
O A04 tem falha E0308 conhecida: o piloto deve preservá-la. Não corrigir o candidato para fazer passar CI. Uma falha anterior no compilador GLSL ou dependências pode impedir alcançar E0308. Rust 1.97.0 é controlo proposto, não ferramenta já qualificada; versões apt e imagem runner são registadas mas não fixadas integralmente. Shaderc/spirv-tools da distribuição podem ser antigos para extensões recentes. Não interpretar falha de ferramenta como falha do candidato.
Validação de todos os módulos compilados não equivale à verificação de elegibilidade FP32 dos módulos selecionados. Testes CPU de bibliotecas selecionadas não substituem auditoria, teste de servidor, pq.build-record/1 ou qualificação. Windows e integração Monitor/Q ficam para incremento seguinte. Nenhuma evidência privada ou caso cego incluído.
Antes do push confirmar Actions habilitado, orçamento e permissão workflows. Não executar workflows de release. O SDK será preparado separadamente após autorização da lista de documentos distribuíveis.

## PE-CI-01a
Replace distro shaderc with conda-forge shaderc 2026.5* and matching resolved SPIRV-Tools. Explicit package URLs and executable hashes logged; exact package builds not yet locked. Preflight real Q4_K ACT256 shader, optimized, validated. No candidate changes. First remote execution pending; package availability and runner conda not verified.
