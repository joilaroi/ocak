# R1-IF-001 · Contrato normativo mínimo de intercâmbio
**pq.summary/1 · perfil de compatibilidade PolarisQ 0.2.0 · 26-12-2026**

Este documento fixa o comportamento a reproduzir para o intercâmbio em R1. Não constitui ABI, ratificação de novos requisitos, certificação de comparabilidade ou cobertura integral de A3/A6-R1. A matriz campos.csv é parte do contrato. O texto separa as regras de aceitação do leitor das convenções de produção cuja prova exige contexto externo.

## 1. Entrada e domínio

Um objeto JSON por ficheiro UTF-8. Produzir sem BOM. O leitor Python tolera BOM inicial e limita a leitura a 96 MiB. Um limite local de recursos mais baixo deve ser relatado separadamente de uma violação de esquema. Exigir nomes exatos, sem duplicados em qualquer nível, sem membros adicionais, sem NaN ou infinitos. Inteiros JSON sem fração nem expoente, sem coerção de booleanos, textos ou floats. M = 9 223 372 036 854 775 807. Preservar inteiros exatos antes de converter para apresentação. O zero numérico inclui a grafia -0 na leitura Python. Produzir 0.

Os 13 campos base, incluindo schema, têm de existir. Apenas elapsed_ns, first_publication_ns e ack_bytes admitem null. F14 é o único membro adicional aceite. O valor literal de schema é pq.summary/1. Não tratar um objeto inválido como resumo parcial. Uma ferramenta pode mostrar dados brutos para diagnóstico fora do modo conforme.

## 2. Fronteiras de uma sequência

Pedido inteiro após ingestão integral do prompt, na execução convencional, com uma sequência e no máximo uma posição pendente. Um cancelamento durante a ingestão que não satisfaça este recorte fica fora de /1. Não preencher contadores fictícios para o acomodar.

- prompt conta IDs de entrada. p mede o comprimento lógico processado e confirmado, incluindo a entrada. d mede o comprimento decidido, incluindo a entrada.
- g conta uma vez cada nova posição de geração confirmada pelo target. Inclui EOS decidido e o ID pendente confirmado, mesmo sem bytes. Uma proposta aceite conta pela decisão confirmada correspondente. Excluir prompt, prefixo recuperado, replay, tentativas rejeitadas, propostas ainda sem confirmação e reenvios.
- Exigir p ≥ prompt, d = prompt + g e d − p = 1 se pending, senão 0. Em Go verificar primeiro prompt ≤ p ≤ d, depois comparar d − prompt com g e d − p com o valor esperado. Evitar somas sem controlo de overflow.
- eos assinala EOS confirmado e implica g > 0. Não implica pendência, sucesso, publicação ou entrega. pending não autoriza somar uma unidade a g. Falha de transporte após compromisso não autoriza sortear de novo nem descontar IDs confirmados.

## 3. Tempo, fecho e indicadores

Origem comum na receção do pedido pelo servidor. Medir diferenças de tempo decorrido em ns num único relógio monotónico do servidor, incluindo espera após receção. A3 fixa a fronteira e A6-R1 fixa a janela de pedido. A monotonicidade é a regra de produção deste perfil. O objeto não transporta ID do relógio, calibração, instante absoluto ou prova dessa propriedade.

- elapsed_ns vai até ao término observado do pedido. Se desconhecido, usar null. Um valor presente com terminal unknown é permitido, mas não demonstra fecho. Não substituir por duração de decode, tempo GPU ou tempo até cancelamento solicitado se o término for posterior.
- first_publication_ns termina na primeira publicação local de um ID novo confirmado. Não usar primeira decisão, byte transmitido ou receção no cliente. Um valor presente exige g > 0 e 0 ≤ valor ≤ elapsed_ns quando este é conhecido. Com elapsed_ns nulo o limite superior é M. Sem publicação ou sem medição usar null. /1 não distingue os dois motivos. Zero é medição válida.
- terminal é exatamente success (conclusão com êxito), failed (falha), cancelled (cancelamento efetivado) ou unknown (termo indeterminado). A causa específica de uma desconexão não se deduz dos bytes. Usar o termo observado. aborted não é alias. Não converter automaticamente enumerações desconhecidas para unknown.

| Condição após validação | status | saída CLI | T2_ids_s |
|---|---|---:|---|
| success com duração | consistent | 0 | g × 10⁹ / elapsed_ns |
| failed ou cancelled com duração | consistent | 0 | null |
| unknown com ou sem duração | partial | 3 | null |
| outro termo permitido sem duração | partial | 3 | null |
| violação do contrato | rejected | 2 | indicador ausente |

T1_ns é sempre first_publication_ns para entradas aceites, inclusive parciais. O terminal não apaga uma publicação anterior. T1 em segundos divide o valor por 10⁹. T2 mede IDs/s do pedido com g inicial zero. Sucesso com g=0 e duração positiva dá 0. A ausência de publicação ou confirmação não suprime T2 se as condições estiverem satisfeitas. Um débito diagnóstico de aborto, permitido por AC-06, só pode surgir separadamente, explicitamente parcial, fora do T2 completo deste intercâmbio. consistent não é veredito de tarefa correta. Os códigos e indicadores são saídas do qualificador, nunca campos de entrada.

## 4. Bytes e publicação parcial

**Base aprovada.** A3 F22 e AC-06 separam decisão, publicação local, envio e receção confirmada. Manter totais por unidade e limites demonstráveis. Um ID pode gerar zero ou vários bytes, um fragmento pode conter vários IDs e uma sequência UTF-8 pode ficar incompleta.

**Convenção de produção para os testes R1.** A v0.2.0 verifica limites numéricos. O ponto exato de contagem não estava codificado. Para os novos vetores, usar o fluxo lógico de bytes do conteúdo de saída do pedido, após detokenização, retenção por stop e filtragem, antes de enquadramento de transporte. Contar octetos únicos em prefixo contíguo desde o início até ao corte comum do resumo. Esta precisão operacional é proposta à coordenação para produtores, sem reinterpretar dados históricos nem alterar a aceitação de /1.

- sent_bytes conta o prefixo efetivamente aceite pela fronteira local de envio para o transporte. Numa escrita curta contam apenas os octetos aceites. Excluir texto retido, dados apenas preparados, bytes de prompt, cabeçalhos, framing, escapes do protocolo, retransmissões e duplicações. Não representa tráfego físico nem prova receção. Se a fronteira não for contabilizável, não inventar zero. /1 exige este inteiro.
- ack_bytes conta o prefixo do mesmo fluxo cuja receção pelo cliente está explicitamente confirmada no corte. Não usar ACK TCP, conclusão local de escrita ou inferência a partir de success. Usar null quando a confirmação é desconhecida. Zero exige confirmação explícita de prefixo zero. Uma confirmação parcial válida permanece o limite confirmado mesmo que o resto seja desconhecido. Exigir 0 ≤ ack_bytes ≤ sent_bytes.
- Cancelamento ou falha conservam os totais observados, sem os repor nem os extrapolar. Se de três bytes de um carácter só dois foram aceites e um confirmado, usar 2 e 1. Sem confirmação usar 2 e null. Não arredondar a caracteres ou tokens, nem deduzir o último ID entregue. Não contar de novo um prefixo repetido. Se houver lacunas ou fronteiras ambíguas, manter evidência detalhada externa F22 e vedar interpretação como cobertura completa. Confirmações posteriores ao corte não alteram retroativamente o resumo.
- O leitor não cria restrições entre bytes, g, T1, EOS e terminal além das explícitas. A publicação local pode anteceder o envio. Um tempo de publicação desconhecido pode coexistir com bytes enviados.

## 5. Admissão e envelope

envelope_changed declara alteração do envelope relativamente ao plano de referência do produtor. true exige F14. false permite a sua ausência e também um objeto válido presente. Não deduzir a identidade do plano ou o motivo do indicador a partir da igualdade dos números.

F14 é irmão de terminal e contém exatamente reason, requested e admitted, todos obrigatórios e não nulos. reason é um identificador ASCII de 1 a 128 caracteres, primeiro alfanumérico, restantes alfanuméricos ou ponto, sublinhado, mais e hífen. requested e admitted são quantidades inteiras solicitada e concedida para a mesma decisão, recurso e unidade. Não representam por definição uso realizado, libertação, saldo nem pico. Não exigir admitted ≤ requested nem desigualdade. O formato não codifica a unidade. Em 08-f14.json a convenção externa do vetor é uma reserva de memória em B, 8192 pedidos e 4096 admitidos. Não generalizar para outros resumos. Uma concessão em slots deve ser identificada como tal externamente.

**Identidade e cobertura.** F01 resolve o plano e o envelope efetivo por valor ou referência, incluindo contexto, bloco, placement, classes de memória e reserva. F02 indica cobertura e F03 o resultado da admissão. AC-12 exige F14 N! em recusa, redução, alteração de concessão ou desvio, com pedido, resultado, classe, limite, motivo e momento. O booleano não cobre necessariamente todos estes eventos. Fora de /1, associar a tentativa e as transições à evidência F01–F03/F14 resolúvel. F04 e F13 quando aplicáveis. Não inserir estes campos em /1. Sem associação, identidade, unidade ou historial suficientes, indicar cobertura insuficiente e recusar igualdade de envelope, comparação de braços e classificação. T1/T2 continuam calculáveis num resumo válido. Não promover a T12 completa.

## 6. Compatibilidade

A correção imediata abrange documentação e leitor estrito. Nada muda no conjunto aceite pela v0.2.0. Omitir terminal, incluir campos novos, exigir F14 ausente com false, impor unidade B geral ou rejeitar concessões maiores seriam mudanças incompatíveis. Se for preciso transportar esses dados no próprio resumo, propor pq.summary/2 com versão explícita, identidade de tentativa, referência resolúvel F01, unidade e classe por concessão, momento, resultado, semântica de envio, cobertura e motivos de ausência. Manter leitores separados, rejeitar versão desconhecida e não promover /1 por preenchimento de valores presumidos. Nenhuma versão nova fica aprovada por este documento.
