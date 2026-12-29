# Polaris · Consolidação científica R08
25 de dezembro de 2026 · Qwen RX580 · Dot · Revisão documental R08h

**Fechar a R08 documental. Manter a validação física e a escolha do Engine em aberto.** O trabalho permite preparar a Experiência Técnica v1.2 e organizar a Fase V. A próxima decisão prática depende de uma referência reproduzível. OC5c-R1 continua a referência operacional histórica. OC6e-R2 continua candidato a validar na máquina alvo. Quasar permanece intacto e OC7 continua suspensa.

## 1 · O que muda com a R08

A R08 conserva os 136 IDs da R07, incorpora oito controlos transversais e mantém as refutações. Foram confrontadas as 54 deliberações com os seus destinos, incluindo P053 nesta etapa. As 12 propostas comuns a D e G contam uma única vez. As outras 22 seguem para E e 19 para F. As 199 linhas de registos de auditores e 30 entradas narrativas são fontes de interpretação. Não representam 229 experiências independentes.

| Estado | R07 | R08h | Como utilizar |
|---|---:|---:|---|
| Válida no âmbito | 78 | 77 | Aplicar só à versão, método e condições declarados |
| Condicional | 43 | 52 | Exigir a condição antes de usar a conclusão |
| Inválida | 7 | 7 | Conservar a afirmação refutada para evitar a sua reintrodução |
| Histórica | 5 | 5 | Consultar apenas como histórico |
| Substituída | 3 | 3 | Usar a revisão posterior |
| Total | 136 | 144 | 129 entram no grafo ativo como resultados ou condições |

Sete enunciados passaram de válidos a condicionais na R08c. São o contrato de rotas, a equivalência do sampler, a soma híbrida, a concorrência do ring, o orçamento de RAM, o placement e o hidden do MTP. Os novos controlos acrescentaram seis resultados de âmbito limitado e duas condições. A R08h conserva estes estados. Não houve reclassificação automática por consenso, por número de citações ou por passagem do tempo.

**P053.** Manter condicionais C15-INDEPENDENCE, C16-PLAN e POST16-AUDIT. Este fecho documenta a revisão transversal e as suas reservas. A reprodução independente, a cobertura física e a escolha da base continuam incompletas. O plano definitivo de implementação aguarda V7. Os 15 registos de A28 foram tratados individualmente em Parecer-A28.csv.

## 2 · Conferência independente da estrutura

O grafo R07 tinha 355 relações. A R08c conservou 282, condicionou 45, limitou o alcance de 16, transferiu 12 para histórico e acrescentou 22. Das 377 relações registadas, 365 permanecem ativas. Não há ciclos nem nós inválidos, históricos ou substituídos nessas relações. O recálculo exaustivo encontra 2133 pares distintos ligados por um ou mais passos. Percursos.csv guarda um caminho mínimo por par. Não comparar este total diretamente com as 1409 linhas de impacto histórico R07 ou os 312 pares do recorte R08c, que tinham outras regras de seleção.

O nó POST16-AUDIT tem 123 antecedentes, dos quais 51 condicionais. Cinco alegações ativas ficam fora desse percurso. A revisão direta seguinte assegura a cobertura dos 129 IDs ativos sem inventar novas dependências.

| ID fora do percurso | Disposição R08h |
|---|---|
| C07-INT8-LANES | As 16 lanes úteis referem-se a dqi32 K512. Excluir a generalização FP32. |
| C08-MAXB1 | A redução estática de código e registos justifica comparar variantes. Falta tempo no driver real. |
| C12-PRUNING | O cenário aleatório otimista dá até 1,82% de payload nominal poupado. Não usar como previsão de latência ou autorização de poda. |
| C16-RESERVE | A proposta tem conflitos e não resolve todos os modos. Medir capacidade efetiva, fallback e pico antes de a reutilizar. |
| C16-UPSTREAM | Restringir a comparação às revisões 2ac1b986 e 4037a702 e aos ficheiros inspecionados. Não transferir a conclusão para A668. |

Há 19 resultados válidos com pelo menos uma condição a montante. Uma contagem estática pode manter-se correta mesmo quando o seu uso no motor ainda depende de um teste. Cada um recebeu uma ressalva em Registo-R08h.csv. As referências a componentes também foram revistas na R08g. Treze das 206 ligações citavam estados entretanto condicionados. O catálogo original mantém a sua redação para rastreabilidade.

## 3 · O que os dados físicos permitem afirmar

A prova histórica OC2d-R1.json foi localizada no pacote OC3b-R1 e ligada por SHA-256 ao inventário R08a. A cópia no pacote OC3b tem o mesmo conteúdo. São duas cópias de uma série. Foram planeados doze arranques, cinco produziram medições e o sexto foi impedido por margem insuficiente. Não atribuir um tempo ao perfil D.

| Caso | Camadas VRAM / GTT / CPU | TG em tokens/s | Pico RX em MiB | Folga para 7280 MiB |
|---|---|---:|---:|---:|
| 01-A | 10 / 30 / 0 | 16,349 | 6785,04 | +494,96 |
| 02-A | 10 / 30 / 0 | 16,425 | 6726,64 | +553,36 |
| 03-A | 10 / 30 / 0 | 16,575 | 6726,59 | +553,41 |
| 04-B | 12 / 28 / 0 | 16,736 | 7194,75 | +85,25 |
| 05-C | 11 / 29 / 0 | 17,724 | 7307,63 | −27,63 |

A geração agregada é 27 tokens divididos pela soma dos tempos de três pedidos com 3, 13 e 11 tokens. O verificador recompõe as cinco taxas e confere os tempos dos extremos nos JSON de comparação CPU. Em 05-C, 27 tokens demoraram 1,52335 s. A taxa mais alta ocorreu uma vez e ultrapassou a guarda. Essa janela curta não caracteriza desempenho sustentado.

**Compatibilidade e qualidade.** Os cinco ensaios repetem os mesmos três hashes de logits Vulkan. Nos extremos 01-A e 05-C o primeiro token coincidiu com o CPU nos três pedidos, mas a sequência completa de texto diferiu. Nenhum ensaio atingiu o critério histórico de cosseno mínimo 0,999. O valor mínimo foi 0,933002 no pedido de código. Não atribuir a diferença a Q8, strides ou KV sem isolar as variáveis. A coincidência do primeiro token não basta para aprovar qualidade. O cosseno, isoladamente, também não mede correção funcional.

Há dados físicos em anexos embora nenhum dos 136 registos formais R07 tenha a etiqueta H no campo de evidência. Na R08d, os 45 tempos PMON conferem com os ticks, incluindo 30 validações LDS e 15 controlos empty. A amplitude nas séries LDS vai de 19,61% a 50,64% da mediana. Conservar o Monitor para diagnóstico e identidade. Antes de classificar variantes, controlar regime de relógio, inicialização e sincronização. A ligação técnica entre a sonda PWD e o laboratório PMON-01 está documentada. A motivação inicial do projeto completo permanece em aberto.

## 4 · Síntese das investigações 01–16

| Investigação | Conclusão que sobrevive | Condição para aplicar |
|---|---|---|
| 01 · PR13 | O cap posterior ao placement pode deixar recursos sem redistribuição. | Distinguir o seletor e o pin históricos do stock. Testar limites incompatíveis. |
| 02 · Planeador | O host_set depende do orçamento e da política efetiva. | Recalcular a distribuição, contar picos e verificar o heap. |
| 03 · MTP | Hidden, reserva e replay afetam correção e custo. | Separar solo, lote, warm e pendente. Medir antes do primeiro draft. |
| 04 · FP32 e QREG | Off, Light e Full HD256 respeitam os dois limites estáticos examinados. | Verificar seleção real, sparse, PACK16 e registos. A auditoria QREG é parcial. |
| 05 · Qualidade | Comparar dimensões, finitude, prefixos, estado e decisão. | Reproduzir OC6e-R2 e localizar a primeira divergência por camada. |
| 06 · Modelo físico | O inventário declarado discrimina pesos, trabalho ativo e tráfego de estado. | Confirmar GGUF e distinguir bytes físicos de atividade lógica. |
| 07 · Aritmética | As identidades por escala têm validade matemática restrita. | Medir reassociação, desempate e quantização por formato. |
| 08 · Compiladores | 188 dos 190 registos têm sucesso comum AMD/ACO. | Igualar desenrolamento e conferir a ISA do driver. Não imputar 1645 → 641 apenas à emulação. |
| 09 · Despacho MoE | O limite de grupos ativos é útil para dimensionar. | Validar rotas, geração e capacidade. Distinguir grupo vazio de padding. |
| 10 · IQ2 | Signed, pair e factor têm provas locais em variantes concretas. | Manter controlos sem dicionário e testar redução wave64 física. |
| 11 · Verify | A equivalência depende do histórico, estado, RNG e reversão. | Rejeitar propostas em cada posição e comparar com target sequencial. |
| 12 · LM head | A versão centrada cumpre o critério local no conjunto estudado. | Testar vocabulário integral, penalidades e empates antes de reduzir a leitura. |
| 13 · Executor | Resultados locais de fusão e alias dependem do percurso. | Provar visibilidade e vida dos buffers. Uma barreira de grupo não sincroniza todo o despacho. |
| 14 · Contexto | O caminho chunkwise stock tem contraprovas numéricas e de dependência. | Manter OFF. Verificar a alternativa em contexto longo, caudas e rollback. |
| 15 · CPU e PLE | A ordem da soma e strides independentes importam. | Separar Q8, faltas de página, contenção, cancelamento e concorrência reais. |
| 16 · WDDM | A capacidade reservada pode exceder a usada. Os pedidos lógicos não medem residência. | Verificar cap, crescimento, margem, commits e picos por heap e por fase. |

## 5 · Resultados que impedem atalhos

**Precisão.** A fatorização simples falhou o limite local em 33/30 720 saídas Q4_K e 170/163 840 Q5_K, todas no modo esparso. As variantes diretas e centradas tiveram zero falhas nesses conjuntos. A R08e construiu duas codificações do mesmo peso 1/4 em que a forma centrada muda o vencedor por 1 ULP. Preservar testes distintos para produto, ativação, soma, logits, desempate e geração. O caso de 40/300 mudanças de argmax da auditoria A09 é construído e não estima incidência no Ora.

**Referência CPU.** No caso preservado R2_nan, uma entrada NaN deu zero saídas não finitas em 512 com Q8 no caminho gemm_serial, contra 512 com Q8 desligado. Validar finitude antes de quantizar. Confirmar gate, up e down em solo e lote. Na referência CPU controlada definir OCAK_CPU_Q8=0 antes do arranque. Esta condição não desliga automaticamente o KV Q8 do perfil Vulkan.

**Memória e especulação.** A reserva bem-sucedida de três pode sobreviver ao pedido de dois. A diferença entre 201 859 088 B e 135 002 124 B é 66 856 964 B lógicos. Não contabilizar como VRAM recuperada. O warm usa m.hrows como entrada e escreve em b.res. Verificar a extensão do residual antes do draft. O modelo MTP da R08f usa tokens confirmados por tempo total e inclui rejeição e reversão. Os 16 cenários são hipóteses de custo, sem previsão aprovada.

**Desempenho.** As projeções Delta, a cabeça de saída e os experts já integram os 1852,546 MiB de pesos ativos por linha target. A diferença entre os 6 643 417 088 FLOP de matmuls em I07 e os 6 645 448 704 no inventário da R08f é exatamente a soma das convoluções Delta e PLE. Não converter estes totais em tráfego PCIe. O valor de 0,975 GB/token e os tetos derivados permanecem retirados. O objetivo é melhorar desempenho sustentável, qualidade e contexto ocupado.

## 6 · Prioridades por carga de trabalho

| Pergunta | Observação histórica | Decisão proposta |
|---|---|---|
| Como reduzir espera em entradas longas? | OC5d3 com 2160 tokens de entrada e 128 de saída. PB1024 poupou 5,905 s face a PB256, dos quais 5,904 s no prefill. Os textos diferiram. | Comparar PB256/512/1024 mantendo o resto fixo. Exigir qualidade funcional e margem. |
| Quando usar lookup? | Na edição isolada o tempo total caiu 28,94%. No código novo aumentou 0,972 s. As saídas foram truncadas. | Separar tarefas e medir custo por tarefa correta, incluindo tentativas falhadas. Não transpor a aceitação para MTP neural. |
| Onde acelerar código novo? | O decode histórico rondou 60 ms por token. A distribuição entre recursos continua desconhecida. | Instrumentar primeiro Delta, atenção, PLE, MoE, cabeça, transferências e sampler. Intervir no caminho crítico observado. |
| Quando estudar a cache? | Com VRAM de experts 2560 MiB, GTT 6912 permite zero slots no cenário modelado. Com GTT 6940 e cache permitida obtêm-se 17 slots e mudam duas camadas. | Comparar os quatro controlos da R08f com overlap desligado. O equilíbrio de 6,513% em bytes não decide o tempo. |

Com 17 slots, B3 pede 24 IDs e contorna a cache. Em 512 linhas a cauda B2 explica os 640 pedidos ainda elegíveis. Não interpretar a taxa nesses pedidos como taxa global. Verificar bytes ponderados, bypass, faltas, distribuição de camadas e pico. Não somar ganhos de ensaios separados. Em duas mudanças, medir referência, cada uma isolada e ambas juntas.

**Catálogos.** As 25 fichas R08g organizam 67 componentes e 91 técnicas de Intelligence. A prioridade original de uma técnica não autoriza adoção. Usar ferramentas de leitura, validação e comparação como referências depois de rever licença e proveniência. Separar otimização do motor, mudança de modelo e alteração do processo de resposta. Poda, alteração do router e edição de pesos exigem nova avaliação funcional. Nenhum componente, arquitetura ou checkpoint novo foi adotado nesta etapa.

## 7 · Escolha da base e Fase V

A estratégia H de evolução incremental continua candidata. O parecer original e a revisão arquitetural não mediram de forma simétrica manutenção, rebase e custo de importação seletiva nos dois braços. As sete fronteiras acrescentam uma estimativa de esforço com sobreposição por determinar. Não usar a soma de 42–89 dias-pessoa como compromisso nem a frequência de vitória da matriz como probabilidade de sucesso.

**C-1.** Recomendo preparar a especificação de comparação já na revisão documental. A inclusão no programa físico continua por decidir. Reutilizar OC6e-R2 no braço Ocak só depois de validado. Admitir o braço llama.cpp com Ember se houver equivalência Ora, PLE, tokenizer, IDs, KV e contexto. Preservar Quasar. Se as semânticas diferirem, declarar incomparabilidade. As razões de 1,15× e 1,25× sugeridas em A27 não foram ratificadas. A decisão de base fica para V7.

| Etapa da Fase V | Contribuição R08 | O que falta demonstrar |
|---|---|---|
| V1 · Inventário | Índices e manifestos conferidos nos pacotes distribuídos | Confirmar artefactos reais do ensaio e dependências aplicáveis |
| V2 · Auditoria | Revisões e refutações ligadas aos IDs | Reprodução crítica independente dos pontos que sustentem a decisão, incluindo cobertura parcial de QREG |
| V3 · Validadores | Contraprovas e comparador de logits da R08e | Validar eventos, perdas, gerações e controlos negativos no executável |
| V4 · Reprodução | Reconciliações e ensaios escalares locais | Recriar as variantes pertinentes com os mesmos dados, pins e opções |
| V5 · Coerência | Grafo, limites, decisões e cruzamento de catálogos | Rever alterações posteriores e validar premissas concretas antes do uso |
| V6 · Máquina alvo | Roteiro W0–W17 anotado | Campanha incremental autorizada, sem provocar esgotamento |
| V7 · Seleção | Comparadores e critérios propostos | Benefício repetido, qualidade, estabilidade, custo e escolha explícita |

Esta tabela descreve contributos. Não certifica a conclusão das etapas formais da Fase V. O original I16 identifica W0 como dependência de si próprio. Em Roteiro-W.csv, W0 é a entrada sem predecessor W. O texto original foi preservado. Os qualificadores de dependências continuam nas colunas de origem e nas ressalvas. A Fase I não foi iniciada.

**Primeiro ensaio físico futuro.** Depois das verificações aplicáveis de V1–V5 e de autorização, W0 deve identificar executável, shaders, driver, GPU, GGUF, tokenizer, opções efetivas e os três prefixos históricos. Contexto 4096, KV Q8, PB256, oito threads, orçamentos de experts 2304/6912 MiB. Confirmar reserva, MTP, lookup, MMQ, QMV INT8 e overlap desligados, com as guardas do ensaio. Comparar OC6e-R2 com OC5c-R1 em 3 × 248 320 logits e sequência por prefixo imposto. Explicar qualquer diferença antes de otimizar. Hash igual é evidência útil de repetição. Exigir também forma, finitude, IDs, margens, TV e decisão do sampler. Não impor igualdade bit a bit entre revisões diferentes sem justificar a expectativa.

## 8 · Preservação e limites do fecho

O inventário R08a-R4 regista 54 originais e um derivado, 63 214 entradas e 37 490 hashes distintos. Foram recontadas as linhas do inventário e conferidos os manifestos dos sete pacotes entregues. A R08h não relê integralmente os 54 originais. O inventário não substitui os ficheiros brutos. Conservar estes em separado.

| Manifestos internos R08a-R4 | Referências |
|---|---:|
| Confirmadas no contexto direto | 13 159 |
| Localizadas por hash no acervo | 66 437 |
| Não resolvidas | 144 |
| Total interpretado | 79 740 |

As 144 referências não resolvidas correspondem a 64 hashes distintos, 59 do snapshot Ocak e cinco de ferramentas externas. Há ainda 26 linhas não interpretadas. Uma correspondência global identifica conteúdo no acervo, sem provar que esteja no caminho esperado. A ausência do arquivo integral d2471f46 é uma restrição de reprodução específica. Não somar automaticamente esta ressalva às 64 anteriores. A comparação ISA PMON-12n–v pode prosseguir em paralelo. Não foi usada como prova nesta revisão.

**Limite de confiança.** A R08h verifica documentos, contas, proveniência disponível e consistência estrutural. Não representa uma nova auditoria cega nem uma repetição de todas as campanhas. Não foram executados Ocak, inferência ou novos testes físicos. Mantêm-se intactos os MD do projeto, a Experiência Técnica v1.1 e os pacotes anteriores.

**Retoma.** Preparar a Experiência Técnica v1.2 a partir das decisões atuais, mantendo histórico, ressalvas e refutações. Depois confrontar os artefactos reais com V1–V5. O pacote inclui o registo das 144 alegações, o tratamento de P053, as provas históricas selecionadas e o roteiro de validação. A revisão termina aqui com as decisões de implementação ainda reservadas.
