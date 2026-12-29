# PE-A06 · Relatório técnico e passagem de trabalho

## Estado da prova

A coordenação confirmou em CPU no A04 corrigido a regressão Rebuild("retired session") após cancelamento normal com features equivalentes a R1 e a perda da variante Nan independentemente das features por omissão. O relatório anterior de 127 testes de biblioteca com 39 ignorados por perfil refere-se ao A04 com a linha Ok(()) indevida de rec_linear removida em cópia. Não cobre estas regressões. A origem comunicada é 522539a, A03/0005. O teste nan_output_is_an_error_cpu continua intacto. A retirada após cancelamento individual e saturação SSE é resultado de análise estática. Continua a faltar execução no servidor.

A05 é o antecessor imutável. Não se alterou complete_solo para acomodar o teste. A presença de descarte e conservação da causa no código do A05 não demonstra recuperação. O Monitor INT1 testou o seu adaptador numa cópia anterior corrigida do A03. Os resultados da entrega Q-INT1 são independentes e não incluem o A05. Este checkpoint não extrapola nenhum destes resultados para A06.

## Segurança de memória e execução

| Patches | Alteração escrita | Consequência e risco residual |
|---|---|---|
| 0001 | Lifetimes retém handles durante a gravação e por destino de cada metade de upload. Drop não toma exec. A recolha retira os objetos da lista antes de chamar o driver. | Um buffer local pode perder o último dono antes de um split terminar. A proteção alarga a vida útil e pode aumentar o pico. A drenagem em try_begin já existia. Não há demonstração de deadlock recursivo no A05. |
| 0002 | O proprietário Arc de SharedBuffer deixa de ser substituível por clientes externos. Usar buffer() ou into_buffer(). FFN híbrida espera a fence do produtor da entrada e dos leitores anteriores antes de consumir ou reescrever memória. Confere a sequência. | Remove a decisão baseada em sondagem que podia tratar erro como conclusão. Pode reduzir sobreposição. A API mapeada ainda exige coordenação de todos os acessos externos. |
| 0003 e 0008 | O contexto é proprietário antes de submeter a inicialização IQ. Há barreira de leitura. Uma anomalia numérica requer verificar também a fila de cópia antes de retirar o contexto. | Um erro ao aguardar tenta determinar inatividade. Em caso de dúvida retêm-se recursos, carregador e bloqueio de admissões. Uma tentativa final com resultado conhecido permite desmontar. Se continuar indeterminado a retenção pode durar até ao fim do processo. |
| 0009 | NemoChonk passa a try_begin, valida vocabulário e intervalos antes do lote, rejeita slots repetidos e protege mutações, restauro e reset. Interrupção conserva a causa e eventual erro de limpeza. | Não há declaração de reset integral neste backend. Um reset recorrente isolado não certifica KV, slots ou snapshots. O cancelamento sem suporte seguro pode exigir substituição. |
| 0011 e 0014 | Dependência transferência para transferência em uploads e gravações. Proteção de extensão, alias, dispositivo, alinhamento de update, limite de slices e aritmética de strides. | Uma operação de cópia inválida nas APIs sem retorno fica registada e bloqueia o próximo split ou finish. Um prefixo já submetido pode exigir descarte. Algumas guardas históricas de formas continuam a usar assert ou expect. Não se provou a totalidade dos dispatches. |

A operação normal não introduz device_wait_idle por decisão numérica válida. A fence adicional da FFN híbrida é deliberada. A retenção protege a libertação, sem conferir exclusividade automática de acesso host/GPU. O contador global de admissão é conservador entre dispositivos e não substitui uma reserva transacional entre processos ou uma medição de memória livre. A inicialização anterior à constituição do contexto, erros do driver antes de submit e falhas em destrutores ainda exigem injeção dirigida.

## Concorrência do servidor

0004 separa espera cancelável da posse após admissão. A tarefa Tokio passa a deter o guard durante a transição, incluindo a espera por trabalho bloqueante. Alguns métodos passam a exigir &Arc<Self>. As transições de carga, sono e mudança de seletor partilham a exclusão. A remoção administrativa transporta o guard até à operação bloqueante. O watchdog volta a verificar inatividade depois da serialização, tenta obter o motor e consulta o governador antes de retirar a publicação nativa. Uma estimativa sob incerteza fica Quarantined e deixa de constituir alvo de despejo. 0012 fecha a admissão no shutdown, espera a transição admitida antes de drenar as pontes e impede reciclagem silenciosa da porta por truncagem.

O âmbito cobre o cancelamento da espera HTTP por uma transição. O cancelamento do pedido durante geração, a vida dos consumidores SSE e a saída do runtime são fenómenos diferentes. A espera pelo trabalhador pode prolongar o encerramento. Um panic, uma tarefa bloqueante abandonada no fim do runtime, referências externas a encoders, remoção administrativa e trocas de dispositivo ainda exigem análise dinâmica. Não se alteraram drivers, firmware, configurações físicas ou o master.

## Integração e decisões numéricas

0005, 0006 e 0010 encontram-se em CONTRATOS.md. 0007 altera a ABI em ambos os perfis. Requer reconstrução conjunta do host e dos shaders. Uma palavra coerente de quatro bytes após o staging, com alinhamento verificado, recebe bits por OR atómico em anomalia. Uma barreira expõe a palavra ao host e a leitura após a espera antecede a publicação de resultados. O modo 2 conserva também aux e a contagem de linhas preexistentes. O valor substituto mantém o percurso limitado até à rejeição. Esta estratégia não demonstra que nenhuma operação interna leu valores provisórios. O contexto afetado deve ser retirado.

| Receita | Binding de falha | Cobertura |
|---|---|---|
| moe_topk e moe_topk_softmax | 4 | Logit não finito, comparação com bias quando aplicável e peso final. O modo 2 mantém a sinalização original de rotas. |
| idx_score e idx_score4 | 5 | Verificar antes de ReLU e antes da ordenação dos scores. Recusar negativos e não finitos, normalizar zero para +0. |
| idx_topk sem SCORE | Sem alteração de binding | Seleção, dependente dos produtores de scores. |

Os bits 1, 2, 4, 8 e 16 indicam respetivamente logit, valor de ordenação do router, peso, produto antes de ReLU e score. Não são contadores, margens nem códigos normativos do Monitor. Verificar no SPIR-V final os acessos, atomics, local size, capacidades e descritores, incluindo o caminho sem push descriptors. As declarações agregadas no manifesto de fontes podem incluir ramos de pré-processador inativos. Faltam binários, reflexão real, verificação de Wave64/LDS e ensaio dos controlos FP32. A sinalização não foi generalizada a HIP ou a todos os samplers CPU.

## PE-MAT-02

- T1 estabelece invariância numa caixa independente de erros por componente. Uma igualdade na fronteira requer desempate pelo identificador. T1b dá admissibilidade dentro da caixa. Sob erros correlacionados essa admissibilidade é só condição necessária. T2 depende das diferenças de linhas e requer tratar linhas idênticas à parte. T3 controla a softmax de suporte fixo. Pelo salto em T4, uma troca de expert pode alterar a saída finitamente. A equivalência da trajetória posterior não decorre de uma margem pequena.
- T5 pressupõe representação e ausência de overflow e underflow. T6 fundamenta a preocupação com zero e empates do QSA. A06 usa guardas de finitude e zero canónico, sem importar tolerâncias. T7 requer g ≤ 1 e normalização adequada. Não garante contração por passo. T8 acrescenta hipóteses sobre excitação e T9 continua um esboço condicionado. P4 não substitui testes de restauro.
- Resultados comunicados, em emulação CPU sintética da investigação, incluem 115/120 mudanças de conjunto num quase empate construído em E3, 37/300 rejeições na comparação livre de E8 e 0/300 com replay imposto na análise posterior E9. A coincidência da soma compensada em 150 casos de E10 não demonstra superioridade geral. A referência FP64 partilha autoria. Não se transferem limites, critérios ou prova para o Engine.
- Propostas ainda não normativas incluem margens k e k+1, incerteza por componente, classificação indeterminada, replay diagnóstico com decisões impostas, sinalização de zeros na fronteira e norma do estado. Continuam desligadas políticas adaptativas, troca de experts e ajuste de tolerâncias. Manter a decisão livre e o estado subsequente sujeitos à avaliação independente. Não alterar a semântica de sigmoide saturada sem decisão do modelo.
- Q0 descreve um risco histórico de custódia. A distribuição de pesquisa consultada foi tratada separadamente. Não se abriu nenhum caso cego nem se inclui material reservado. A direção mantém a decisão sobre exposição anterior.

## Contraprovas dirigidas executadas

| Registo | Resultado e âmbito |
|---|---|
| logs/edges.txt | C++20 compilou e executou as funções escalares extraídas da fonte de shader com substitutos host. Controlo válido e seis mutantes detetados individualmente. Não compila GLSL. |
| logs/edges.txt | Modelo de libertação sem violações em 60 ordens consideradas e cinco mutantes com violações. Modelo do servidor sem violações em 40 ordens viáveis e três mutantes detetados. Os mutantes podem mudar o número de ordens viáveis. São modelos Python, não execução de Rust ou Tokio. |
| logs/edges.txt | 2662 comparações entre o teste de invariância e os vértices de caixas pequenas. Ignorar desempate por ID errou 222 vezes. Não prova a distribuição de erros reais. |
| logs/int1.txt | 22 recusas dirigidas incluindo dois fluxos originais do INT1 com plano e recibo auxiliares sintéticos e três colisões de nomes. Controlos de época nova e entrega sem qualificação. Conjunto próprio distinto dos 22 vetores do Q. |
| logs/modules.txt | Cinco recusas, incluindo ausência, alteração dos bytes, ligação simbólica, colisão e nome inseguro. Controlo sintético com uma instrução. Sem validação SPIR-V. |
| logs/replay.txt | fsck, cadeia e árvores, ficheiros, ida e volta e presença integral dos testes A05. Evidência de reconstrução, sem prova funcional Rust. |

## Upstream e retoma

Vigilância consultada até à ronda 0905 do Dot. Inventário cumulativo de 141 SHA e 229 avaliações consultado, sem atualização em bloco. A adaptação de PEW-039 foi escrita localmente a partir do problema comunicado sobre Mechres/ocak f372540a67171bfa5af37865526de8576c68dacf. Não há cherry-pick ou transcrição de código upstream. PEW-044, PR91, fica fora devido à interação com modo 2, route_status e cache. PEW-045 fica adiada até prova de compatibilidade. Mantêm-se as restantes decisões anteriores e os limites das recomendações de outras arquiteturas.

### Trabalho dirigido ao Sonnet

1. Reconstituir o commit do bundle. Compilar os dois perfis e o servidor com as features exatas, incluindo o cenário R1 comunicado, e registar toolchain, árvore e erros. Não modificar o teste Nan. Comparar cancelamento limpo com executor novo, pesos, prefixos, sessão, KV e recorrência. Repetir com descarte indisponível e erro de limpeza.
2. Em servidor controlado e permitido, intercalar abort HTTP antes e após admissão, saturação SSE, segundo pedido, watchdog, shutdown e troca de modelo. Observar retiradas e recargas com contadores reais. Distinguir cancelamento de stream e cancelamento de carregamento.
3. Sem uso físico, injetar falhas de submit, espera, reset, split e destruição. Exigir ausência de libertação em voo, ausência de publicação parcial e quarentena quando faltar prova. Exercitar os novos testes Rust em buffer, recorder, governor, state e hostile_models. O código de testes está preparado e não executado.
4. Reconstruir e inspecionar os shaders e as receitas dos dois perfis. Isolar o modo 2, verificar QSA, variantes grouped e compatibilidade de rotas. A comparação real na RX 580 requer autorização específica.
5. O Sonnet do Monitor deve avaliar o adaptador consolidado com o escritor real e bytes produzidos pelo A06. O Sonnet do Q mantém a selagem e a janela concorrente. A revisão independente decide interoperabilidade. Não atribuir ao Q a recuperação de um lote rejeitado, nem à Ref o acesso a este pacote.

O passo convencional de compilação e ensaios dirigidos pode prosseguir em Medium. Manter High para falhas de concorrência, desmontagem Vulkan e decisões de integridade numérica. Não houve mudança autónoma de configuração.
