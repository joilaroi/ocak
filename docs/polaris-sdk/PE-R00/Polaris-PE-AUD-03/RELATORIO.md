# Polaris — PE-AUD-03 — Auditoria especializada ao checkpoint PE-A06

28-12-2026. Auditor: Claude. Nada foi corrigido no candidato, publicado ou executado em hardware físico.

## 1. Parecer

**Não demonstrei defeitos de severidade alta ou crítica no delta A06 analisado.** Há três achados médios na cadeia de evidência INT1 (um no gate do Engine, dois no adaptador do Monitor) e achados menores de ciclo de vida.

- Os recibos INT1 **não devem ser usados como prova de identidade** de uma execução até PE3-01 estar resolvido.
- O `attach_accounted` do Monitor **não deve ser a fonte de `complete`** até PE3-02 a PE3-04 estarem resolvidos.
- Este parecer não qualifica, não promove e não certifica o candidato. A cobertura é parcial (secção 8).

## 2. Identidade, normativos e ambiente

- A06: commit `469572e9fec41c7ccc2be061231d78f22b03bacf`, árvore `85f482fa21e1ec77e378e301c9f675b44dda0f24`. A05: `51348296ae06958cf28696594a49c5d9c88b672f`. 14 commits, 30 ficheiros.
- `SHA256SUMS` do A06 e do Monitor conferem. `reproduzir.py` passou com o `PE-A05.bundle` original. A06 e A05 ficaram sem alterações (testes feitos numa terceira árvore).
- **Normativos:** o `LER-PRIMEIRO.md` recebido é o da v1.23; o mandato refere a v1.26. O `polaris-knowledge` e os quatro índices não foram consultados (repositório privado). Não se afirma conformidade normativa.
- Toolchain da CI (`pe/ci`): Rust 1.97.0 e shaderc 2026.5 do conda-forge. 660/660 módulos por perfil passam `spirv-val`. No perfil normal, uma recompilação sem cache deu 660/660 idênticos (mesma máquina e toolchain).
- Execução Vulkan em **lavapipe** (Mesa 25.2.8) com `LP_NATIVE_VECTOR_WIDTH=1024` (subgroup 32) e `2048` (subgroup 64, fp32). São configurações não oficiais, sem GPU. Não representam a Polaris nem o driver Windows.
- Os testes usaram uma cache do `glslc` real (`testes/glslc-cache.sh`). Nenhum módulo vazio ou substituído conta como evidência.
- Incidente do ambiente: um comando meu substituiu o `/dev/null` do sandbox; foi reposto e o teste afetado repetido.

## 3. Os quatro achados preliminares

| Preliminar | Conclusão | Origem | Natureza |
|---|---|---|---|
| F1 `shutdown()` sem limite | Confirmado em execução (não regressa em 8 s com transição presa) | **A06** (o A05 não esperava pelo `load_lock`) | Espera deliberada, com efeito lateral na terminação |
| F2 ASR sem `release_charge` | Confirmado no código; não executado | Linha herdada; **mitigação A06 incompleta** | `set_state` sobrepõe `Quarantined` |
| F3 encoder de visão retirado sem confirmar ID | Só leitura | **Herdado** (igual no A05) | Corrida possível |
| F4 retenção após upload falhado | Comportamento confirmado; **não é fuga** | A06 | Retenção deliberada e limitada |

**F4, distinção entre quarentena e fuga.** Em contexto saudável, o destino fica retido até à drenagem seguinte e é depois libertado. Em contexto retirado, ficam retidos no máximo 2 destinos (os 2 slots de upload) até o contexto ser destruído; o bloqueio global de admissão não é ativado. A retenção de recursos `UNCERTAIN` em `Drop` do contexto é intencional e bloqueia novas admissões; esse ramo não foi injetado em execução.

## 4. Achados

### PE3-01 — Média — O recibo de fecho não identifica a execução
`polaris/int1_gate.py::close` (ficheiro novo no A06). O recibo só tem contagens e estado. **Demonstrado:** o mesmo objeto fecha duas execuções com `run` diferente e o mesmo número de terminais (`evidencia/aud-int1-recibo.log`). `unconfirmed` e `failure` adulterados são recusados.
**Resolução:** o recibo transportar `plan_sha256`, chave de execução e resumo das linhas escritas, verificados pelo gate; uma troca de recibos ter de ser recusada.

### PE3-02 — Média — Monitor: `complete=true` com falha na finalização do writer
`monitor/interop/host_sink.rs::attach_accounted`. O resultado é enviado antes de o writer ser destruído. **Demonstrado:** com `panic` no `Drop`, o Monitor devolve `complete=true`; o do Engine devolve `disconnected`.
**Resolução:** destruir o writer antes de notificar.

### PE3-03 — Média — Monitor: `complete` ignora tentativas recusadas
`Closing` não inclui `rejected_keys`. **Demonstrado com o motor real em CPU:** após cancelamento, a chamada seguinte é recusada (`rejected_keys=1`, `attempted=3`) e `complete` continua `true`. O teste `cancel_retires_engine_and_new_engine_recovers` do Monitor falha no A06 e no A05 porque já não há terminal `reload`. Divergência de contrato anterior ao A06, não regressão.
**Resolução:** fechar sobre os contadores do produtor, incluindo `rejected_keys`; acordar por escrito o terminal esperado após retirada.

### PE3-04 — Baixa — Monitor: `complete=true` sem qualquer terminal
**Demonstrado.** O Engine exige `attempted > 0`. O gate também exige plano não vazio, o que limita o impacto.
**Resolução:** alinhar as duas definições.

### PE3-05 — Baixa — Encerramento sem limite
`crates/ocak-server/src/state.rs::shutdown`. Os bridges só param depois de obtido o lock. Pela leitura de `ocakd`, o sinal só é escutado uma vez, pelo que um segundo Ctrl-C não deverá terminar o processo (não testado). O runtime também esperaria por tarefas bloqueantes no A05.
**Resolução:** prazo explícito, paragem dos bridges antes da espera e segundo sinal a forçar saída. Não libertar recursos GPU ao expirar.

### PE3-06 — Baixa — Quarentena ASR anulada
`state.rs::ensure_asr_locked`. Usa `set_state(..., 0, WarmSleep)`. O `admit_load()` seguinte limita o impacto à contabilidade.
**Resolução:** usar `release_charge` e testar com admissão bloqueada.

### PE3-07 — Baixa — Encoder de visão (herdado)
`state.rs::prepare_images`: `take()` sem comparar o ID, fora do `load_lock`. Pode descartar um encoder saudável recém-carregado. Análise estática.
**Resolução:** retirar apenas se for a mesma instância (`Arc::ptr_eq`).

### Observações sem severidade
- **PE3-O1:** um único valor não finito no router retira o contexto inteiro, portanto todas as sessões. Deliberado; convém documentar como decisão de disponibilidade.
- **PE3-O2:** os executores DeltaMLA, Nemotron-H e Dory2/Zaya não redefinem `check_ready`; dependem de o erro manter o prefixo `vulkan context retired:`. Recomenda-se um teste de contrato. Não demonstrei falha.
- **PE3-O3:** o A06 remove a sobreposição CPU/GPU no FFN assistido por CPU. Deliberado; o desempenho desse caminho não é comparável com o do A05.

## 5. Resultados por área do mandato

**A. Vulkan e memória.** Destruição diferida, pins de upload e `split_for_host` analisados; não identifiquei use-after-free nem inversão de locks nos caminhos lidos. Todas as esperas usam `u64::MAX`, pelo que a limitação temporal depende do TDR do sistema. Fila de cópia: só leitura.
**B. Servidor.** Suite `ocak-server --lib`: 112 passam, 3 ignorados. O cancelamento do cliente não liberta uma transição admitida. Ver PE3-05 a 07. Isolamento entre sessões e reutilização de pesos após cancelamento: não auditados em profundidade.
**C. INT1.** PE3-01 a 04. O gate é tudo-ou-nada: uma execução inválida invalida o lote; o Monitor conserva os bytes apenas como diagnóstico, segundo a sua entrega (não testado). Os gates `int1_edges.py`, `a06_edges.py` e `module_edges.py` correram sem falhas.
**Independência:** o Monitor INT1 é identificado como trabalho Sonnet. Sou um modelo Claude Sonnet, sem memória dessa sessão; a independência face a essa implementação é limitada e não a certifico.
**D. Numérico.** `moe_topk_softmax`: NaN e ±Inf detetados, com e sem `split`; entradas finitas com `-0.0` não disparam; um sinal abandonado não contamina a gravação seguinte. `moe_topk` (sigmoide) e `idx_score`: sem contraprova própria. Empates: não testados. NemoChonk (`mutate`): só leitura; qualquer falha força substituição. Não estabeleci tolerâncias.
**SPIR-V.** Face ao A05 mudam 4 de 660 módulos: `idx_score`, `idx_score4`, `moe_topk`, `moe_topk_softmax`. Corresponde aos shaders alterados. A evidência de módulos do pacote A06 é um controlo sintético e não liga, por si, a estes binários.

**Comparação A05/A06 (ocak-vk, perfil normal, um processo por teste).** Nos 77 testes comuns os resultados são iguais; os 2 novos passam. Falham nos dois: `vk_moe_topk_softmax_matches_cpu`, `vk_qwen4_indexer_matches_cpu`, `vk_qmv_id_matches_classic` (SIGSEGV). A causa não foi determinada. A suite fp32 não teve comparação com o A05.

## 6. Primeira campanha exploratória na RX 580

Autorizar uma experiência é decisão da direção e **não equivale a qualificação** (P15 continua aberto). Não encontrei um impedimento demonstrado de código à experiência exploratória. Não posso excluir problemas específicos de Windows, driver AMD ou GFX803.

**Condições a cumprir antes de tirar conclusões:**
1. Compilar com shaderc recente (2026.5); o `glslc` 2023.8 do Ubuntu 24.04 não compila todos os módulos.
2. Confirmar no driver real os requisitos do perfil fp32: Wave64, operações de subgroup, 512 invocações e 32 KiB de memória partilhada (P08). Se faltar algum, o contexto é recusado.
3. Correr primeiro os testes `ocak-vk`, em especial os três que falham no lavapipe, e parar se divergirem.
4. Prever que um bloqueio de GPU acaba por TDR ou obriga a reiniciar; guardar o trabalho e não correr outras cargas importantes na máquina.
5. Tratar `Numerical`, `retired` ou `device lost` como fim da execução: registar e reiniciar o processo.
6. Registar commit, hash do binário e dos SPIR-V, versão do driver e do compilador. Não usar o recibo INT1 como identidade (PE3-01).
7. Não comparar desempenho do FFN assistido por CPU com o A05 (PE3-O3).

## 7. Recomendações para Astra
1. Ligar o recibo ao plano e à execução (PE3-01).
2. Corrigir ou retirar o `attach_accounted` do Monitor e manter uma única definição de `complete` (PE3-02 a 04).
3. Usar `release_charge` no ASR; comparar instância no encoder de visão; dar prazo ao `shutdown`.
4. Criar injeção de falhas de fence, submissão e device lost.
5. Acrescentar testes SPIR-V executáveis para `moe_topk` e `idx_score`.

**Revisão arquitetural adicional:** contrato de retirada, época e terminais entre Engine e Monitor; política de encerramento com GPU em estado incerto; âmbito da retirada por falha numérica (contexto ou sessão).

## 8. Limitações
Sem GPU física, Windows, modelo real ou casos cegos. Sem validation layers. Sem injeção de falhas de fence ou device lost. Sem testes de mutação nativa. Sem modelos de concorrência novos. Não corri as suites `ocak-engine` e `ocak-cli`, nem o perfil fp32 do servidor. O delta de `nemochonk_vk.rs`, `load.rs` e `qwen4` não foi auditado exaustivamente. A análise estática não é prova de ausência de defeitos.

## 9. Reprodução
1. Criar uma árvore em `469572e9` e aplicar `testes/contraprovas.patch`.
2. Copiar `monitor/interop/host_sink.rs` do Monitor para `polaris/aud_host_sink_monitor.rs`.
3. `cargo test --locked -p ocak-server --lib pe_aud -- --nocapture`
4. `cargo test --locked -p ocak-vk --lib pe_aud -- --nocapture --test-threads=1` (lavapipe: `VK_ICD_FILENAMES=.../lvp_icd.json LP_NATIVE_VECTOR_WIDTH=1024`; fp32: `--features polaris-fp32` e `2048`).
5. `cargo test --locked -p ocak-engine --test pe_aud_int1 -- --nocapture --test-threads=1`
6. Em `polaris/`: `PYTHONPATH=<monitor>:. python3 -B <caminho>/aud_gate.py`
7. PE3-03: em `monitor/interop/host-consumer`, apontar `ocak-engine` no `Cargo.toml` para o A06 e correr `cargo test --test faults`.

`runall.sh` e `env.sh` contêm caminhos do ambiente de auditoria.
