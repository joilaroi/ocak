# Polaris — PE-U07a — Verificação independente do saldo de memória
29-12-2026. Sem alterações ao produto, sem testes físicos, sem publicação.

## Conclusão
**A hipótese do Astra confirma-se como erro de contabilização: `replan_gain` devolve a libertação bruta e `grow` usa-a como saldo.** O efeito é, porém, mais condicionado do que o exemplo sugere.

| Nível de evidência | Resultado |
|---|---|
| Inconsistência matemática | **Demonstrada** |
| Alcançável pelo planeador | **Demonstrada** com o `PlanInputs::plan` real e entradas sintéticas |
| Falha no produto | **Não demonstrada**: não executei `grow` num executor Qwen4 com modelo |
| Impacto físico (OOM, perda do dispositivo) | **Hipótese** não demonstrada |

## O que foi confirmado
- Caso base 140→130 MiB: L=120, A=109, líquido 11 MiB; livre real 71 MiB + 680 B, abaixo de 106; o pré-teste vê 180 e aceita. Os valores coincidem com o enunciado.
- A minha segunda via e o planeador real coincidem em **200 000/200 000** casos.
- Menor instância no domínio pesquisado (2 camadas, fatias múltiplas de 16 B, orçamento em passos de 16 B): camadas de 6144 B, host 6144, orçamento 7344→7328; L=6144, A=5568, líquido 576 B. Com 1 camada não pode divergir.
- Ocorre também com camadas uniformes (40×128 MiB: 2864→2800 MiB, L=2432, A=2260).
- **Saldo negativo sem caches em falta:** 135 em 400 000 pares heterogéneos. `max(0,L−A)` não basta.
- Caso monotónico (140→135): A=0, o pré-teste só difere pela tabela (40 B).
- Contagens próprias com 128+120: 615 de 30 876 pares com L>0 e A>0. O domínio dos «368 em 3132» não está especificado; não o reproduzi. Nenhuma contagem é frequência de falha.

## O que limita a hipótese
1. **Sem consumo externo de VRAM não há violação** (demonstração no modelo, e 0 violações em 100 000 transições com X=0 e em 100 000 com X<416 MiB). No caso base, o exemplo com 60 MiB livres exige cerca de 453 MiB consumidos por terceiros; a violação de margem ocorre para X entre 419 e 513 MiB e **nunca** há falta física. Com X livre, 3 em 78 338 transições foram aceites sem caber.
2. **`polaris-fp32` não chega a este código** (leitura): `grow_off` fixa `cap = max_ctx`, `shrink_on` é falso, `pb_lend = 0` e `slot_state_alloc` devolve `false`. Não executado com modelo.
3. Com teto de VRAM por variável de ambiente, o orçamento pode não mudar entre capacidades e não há replaneamento.
4. O pré-teste não é a única defesa: há erro de alocação e ciclo de repetição. A falha do pré-teste troca uma recusa limpa (`Admission`, sem mutação) por uma tentativa de mutação. No amdgpu o driver pode aceitar em excesso (comentário do código; não testado).

## Outras omissões encontradas
- **Staging criado na transição** (tudo residente → host, sem leitura direta): não é contado, mesmo sem reinvestimento (C07: previsto 149, real 21 MiB).
- **Cache opcional ausente.** `ExpertCache::new` devolve `None` sem erro (executado: pedido impossível, contexto saudável). Por leitura, `replan` grava `Place::Host(s)` na mesma e não volta a tentar enquanto a colocação não mudar. `held_vram` conta memória nunca alocada:
  - no `grow`, o ganho ou o custo previsto fica errado (C03: líquido real −8 MiB; C04: prevê +5 e consome 14);
  - em `shrink`/`unlend`, `held + livre` conta a mesma memória duas vezes (C16: 19 MiB), inflando o limite de segurança.
- **Pico intermédio.** Em `replan` a ordem (libertar, depois alocar) não cria pico acima do estado final. Já `regrow_in` aloca o novo KV antes de libertar o antigo: com livre = delta + 96, camadas de 128 MiB falham na segunda (C06), com saldo final suficiente. No modelo sem consumo externo, só ocorre se o KV antigo por camada exceder a folga.

## Controlos do mandato
| Controlo | Caso | Resultado |
|---|---|---|
| Sem reinvestimento | C02 | concorda |
| Cache ausente | C03, C04, C16 | diverge |
| Dois heaps, UUID diferente | C09, C10 | não se somam; o mutante é detetado |
| Objeto emprestado | C11 | não é capacidade |
| Libertação contada duas vezes | C12 | detetado |
| Limite aritmético | C14, C15 | fronteira exata a 1 B |
| Alocar antes de libertar | C05, C06 | pico impossível |
| Falha de upload | sonda Rust, C03 | o produto conta-a como capacidade (leitura de `held_vram`) |

**Adaptador e heap (leitura):** `amd_telemetry` só devolve dados se o endereço PCI coincidir com o do dispositivo selecionado; não encontrei mistura entre adaptadores. Não testado com duas GPUs.

**Libertação confirmada:** executado em lavapipe: após `upload` síncrono o `Drop` destrói logo (4 KiB e 96 MiB); após `upload_async` fica adiado até drenar. O `qwen4_vk` usa o síncrono, pelo que a destruição diferida do A06 não atrasa o `replan` neste caminho (leitura).

## Fora do âmbito, a rever
`ensure_slot_cap` retira o slot antes de chamar `grow`. Com **um único** slot alocado, `slot_mode()` fica falso e o `grow` entra no replaneamento completo com a capacidade do slot, sem contar o segundo conjunto de caches. Isso quebraria o pressuposto da secção anterior sem consumo externo. **Hipótese estática**: não demonstrei que o motor produza essa sequência. Só perfil normal.

## Limitações
Entradas sintéticas; nenhum GGUF real. A fórmula de `held_vram`/`replan_gain` foi reimplementada; só o planeador foi executado diretamente. Alocador, fragmentação e libertação tardia não modelados. Sem Windows, GPU AMD ou amdgpu. Normativos v1.28 não consultados. O enunciado cita ficheiros B/P/U2 que não comparei.

## Reprodução (uma linha cada, a partir de codigo/)
- `python3 -B caso_base.py`
- `python3 -B enumerar.py`
- `python3 -B controlos.py`
- `python3 -B condicao.py`
- `python3 -B saldo_negativo.py`
- Planeador real (a partir da raiz de uma árvore descartável do A06, com `$E` = pasta codigo): `cat $E/sonda_planeador.rs >> crates/ocak-engine/src/qwen4_vk.rs && U07A_OUT=/tmp/real.csv cargo test --locked -p ocak-engine --lib pe_u07a -- --nocapture && python3 -B $E/confronto.py /tmp/real.csv`
- Libertação (mesma árvore): `cp $E/sonda_libertacao.rs crates/ocak-vk/src/pe_u07a_vk.rs && printf '\n#[cfg(test)]\nmod pe_u07a_vk;\n' >> crates/ocak-vk/src/lib.rs && cargo test --locked -p ocak-vk --lib u07a -- --nocapture`

As sondas Rust precisam de um ICD Vulkan; em lavapipe usar `LP_NATIVE_VECTOR_WIDTH=1024`.
