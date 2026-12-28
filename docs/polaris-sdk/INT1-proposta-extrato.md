# INT1 — extrato de proposta para revisão, não ratificado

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

A época seguinte a cancelled, reload e device_lost é exatamente a anterior mais um, sem reciclar por overflow. A retirada observada refere-se à época. A substituição física é uma decisão adicional do Engine. Não se emite um segundo reload para o cancelamento anterior. Uma nova tentativa com época inválida é recusada. O âmbito deste verificador é um fluxo ordenado de uma sessão. A unicidade entre processos e a persistência de épocas continuam externas.

