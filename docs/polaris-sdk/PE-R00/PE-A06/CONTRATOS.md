# Engine, Monitor e Q · proposta de integração para revisão

A3, E9, pq.summary/1 e os esquemas publicados mantêm-se. Receipt é um objeto auxiliar do adaptador de desenvolvimento. Não se introduzem campos implícitos nos terminais nem se altera o avaliador do Q. Histórico, resultados do A04 e critérios de aceitação permanecem distintos.

## Origem do pedido e do terminal

O controlador externo fixa plano, identidade do modelo e construção, tentativa e recibo antes do lançamento. A chave observada inclui run, build, model_sha256, session, epoch e request. O produtor contabiliza as entradas admitidas. Uma chave recusada antes da admissão é contabilizada à parte e não gera terminal fictício. Uma tentativa externa que não chega ao Engine permanece no denominador do plano.

| Situação | Resultado ou causa | Ação e identidade |
|---|---|---|
| Recusa de admissão depois de aceitar a chave | rejected | Nenhuma mutação, mesma época. Outros erros genéricos sem retirada seguem como error. |
| Fim normal | stop ou length | Mesma sessão e época, pedido distinto |
| Cancelamento limpo | cancelled | Retirar a época. Reutilizar pesos só após descarte seguro da sequência e validação do estado. |
| Cancelamento sem reset suportado | cancelled | Um único terminal. Substituir a instância antes de outro pedido. |
| Falha no descarte | Causa Cancelled ou erro inicial mais cleanup | reload ou device_lost. Distinguir a ação da causa via EngineError::original(). |
| Nan em limite recuperável | Nan após descarte demonstrável | error sem retirar quando seguro. Se falhar, preservar Nan na cadeia e retirar. |
| Mutação parcial sem prova de integridade | Interrupted ou Rebuild | reload com substituição. Sem replay automático de tokens publicados. |
| Perda do dispositivo | ERROR_DEVICE_LOST | device_lost, sem reutilização. Um erro de espera isolado não prova perda. |
| Desenrolamento sem terminal | Falta contabilizada | Substituir instância e bloquear fecho. Sem inventar terminal. |

A época seguinte a cancelled, reload e device_lost é exatamente a anterior mais um, sem reciclar por overflow. A retirada observada refere-se à época. A substituição física é uma decisão adicional do Engine. A05 já distinguia o reset suportado. A06 fixa a obrigação de troca no observador mesmo em desenrolamento e verifica a identidade local da instância. Não se emite um segundo reload para o cancelamento anterior. Uma nova tentativa com época inválida é recusada. O âmbito deste verificador é um fluxo ordenado de uma sessão. A unicidade entre processos e a persistência de épocas continuam externas.

## As duas implementações de attach_accounted

| Aspeto | A05 | Monitor INT1 | A06 |
|---|---|---|---|
| Propriedade | Attached reúne emissor e escritor | Observador e Sink separados e reunidos em close | Attached com empréstimo do observador, fecho consome o par |
| Informação | Admissões, chaves recusadas, perdas, linhas completas e confirmações | Recebidos, escritos, recusados, descartados, flush, conclusão e erro | Receipt com producer e writer, mais finished, timeout ou disconnected como estado |
| Saída | Espera pelo escritor | Prazo e contadores atómicos | Prazo explícito fora da inferência, destruição do escritor antes da confirmação |
| Suficiência | Conserva o lado do produtor | complete sozinho pode aceitar silêncio sem perda conhecida | Recusa fluxo vazio, tentativa desaparecida, chave recusada, recibos incompatíveis e erro do escritor |

A implementação INT1 estudada está em evidencia/int1/attach/attach_accounted.diff do Monitor. A05 está no commit de partida. O adaptador consolidado em polaris/host_sink_accounted.rs é para inclusão pelo dono do fluxo. Não se ligou automaticamente a todos os handlers HTTP. Usar finish_within com prazo de operação. finish existe para compatibilidade A05 e escolhe cinco segundos, sem valor normativo. O canal de 1 a 4096 elementos usa try_send. Se write_all falha, contam-se a linha atingida e os descartes posteriores e continua-se a drenar. Flush não é fsync nem ACK de cliente. Timeout deixa o escritor potencialmente ativo. Isolar o destino, não o reutilizar nem selar e não deduzir o total final dos contadores parciais.

No fecho limpo, attempted = received + channel_drops e received = written + rejected + discarded. Exigir também plano não vazio integralmente coberto, zero perdas e recusas, e attempted = written = confirmed. Sem flush limpo e conclusão comprovada nenhuma linha é confirmada. Uma falha de ligação entre terminal e recibo invalida o conjunto mesmo com aritmética correta.

## Q-INT1

Os resultados de 9/15 defeitos aceites isoladamente e 15/15 recusados com reconstituição provêm do relatório recebido. Não foram reexecutados aqui. A recomendação é manter uma implementação de referência da projeção de entrega no Monitor, versionada e fixada pelo controlador. Q deve conferir identidade, cobertura e reconstituição antes de usar tempos. Não criar um segundo parser permissivo de pmon.delivery/1 no Q. A avaliação isolada não sustenta tempos.

O chamador deve usar int1_gate.close_wire com linhas originais terminadas em LF, plano, recibo e, quando aplicável, entregas em bytes. close aceita objetos já descodificados apenas em contexto confiável. A fronteira externa usa o leitor INT1, rejeita duplicados por casefold recursivamente, não reescreve nomes, recusa booleanos como contadores e herda o limite de 1 MiB por envelope. O plano é externo, a igualdade do identificador no fluxo não autentica o seu hash. O Monitor executa bind e project. A associação verifica tentativa e recibo. A correspondência conservadora é stop/length com success, cancelled com cancelled e os restantes com failed. Divergência de entrega pode ser legítima após geração. Bloquear a junção e preservar ambos os originais. Ausência de entrega só permite diagnóstico do fluxo host. Nenhum retorno desta interface qualifica ou declara ACK.

Um terminal recusado continua a bloquear o lote de pq.integration/1. Não repartir nem repetir após observar o resultado. Propõe-se para decisão futura uma saída exclusivamente diagnóstica por tentativa com identidade e artefactos numéricos independentes fixados antes do lançamento. Exigir comprovativos íntegros por tentativa, ligação ao candidato e à referência e ausência de ambiguidade. Não recuperar por esta via tempos, aceitação, estatísticas da campanha ou elegibilidade de tentativas sem prova. Não implementada no Q. A janela entre lançamento e selagem e os controlos de escrita concorrente permanecem com o Sonnet do Q.

O exportador do Engine exige --module-dir apontando para OUT_DIR estável, externo ao diretório de evidência. Verifica cada ficheiro local, nome, digest e inspeção estrutural, catálogo da receita, build.rs e reflexão se declarada. Mantém pq.build-record/1. O recibo sozinho não transporta os módulos e a falha no verificador Q original permanece. É preciso custodiar os bytes à parte, verificar incorporação no executável e repetir a validação independente no consumidor. Não há garantia contra troca concorrente de diretórios, ligações físicas ou falsificação de proveniência.
