## C01 · Ganho bruto de memória usado como se fosse saldo disponível

**D · Leitura comparada.** Em crates/ocak-engine/src/qwen4_vk.rs de B, P e U2, replan_gain soma diferenças positivas de held_vram por camada. grow adiciona esse valor a free_now antes do teste de capacidade. A coincidência desta fórmula foi verificada nos três ficheiros, apesar de os blobs completos diferirem. Em P ver PlanInputs 788–862, held_vram 1601, grow 1640–1647, replan_gain 2041–2046 e replan 2051–2121. Blobs B 0d5f35391269232bda47365eeb2144d67f715135 e U2 3b00928e1ff58ee21a3079a192111a4fac8a52a4. Uma sincronização total com U2 não encerra o problema.

Para encargos antigos xᵢ e novos yᵢ num mesmo heap, definir L=Σmax(xᵢ−yᵢ,0) e A=Σmax(yᵢ−xᵢ,0). **D.** O saldo de payload em regime permanente é L−A. L sozinho coincide com o saldo apenas quando nenhuma parcela aumenta. Pode ser a quantidade temporariamente cedida numa fase, mas não representa espaço livre garantido para um crescimento realizado após a recolocação. Calcular apenas max(0,L−A) também falha se o saldo for negativo.

**E · Contraprova nova ARQ05-M1.** residencia.py usa duas camadas sintéticas de 128 e 120 MiB, 128 experts, limite host de 128 MiB, mínimo de 12 slots e fanout compatível. Com 140 MiB de orçamento, a maior fica em host com 19 slots de 1 MiB e a outra é residente. A tabela custa 680 bytes. Com 130 MiB o plano cacheado não alcança 12 slots. O primeiro encaixe põe a maior residente e deixa a outra no host sem cache. Cálculo com as mesmas unidades de payload do método.

| Estado | Camada 0 | Camada 1 | Total |
|---|---:|---:|---:|
| Antes | 19 | 120 | 139 MiB |
| Depois | 128 | 0 | 128 MiB |
| Cedência positiva | 0 | 120 | 120 MiB |
| Reinvestimento | 109 | 0 | 109 MiB |

Com 60 MiB livres e necessidade local ilustrativa de 10 MiB mais a margem de 96 usada em grow, 180 passa onde 71 MiB mais 680 bytes não passam. Não se propõe uma nova margem. Em 3132 pares de orçamentos do domínio construído, 368 exigem reinvestimento. Isto é contagem combinatória, não frequência estimada de falha. **I.** Não se demonstrou que um GGUF admitido e uma sequência concreta de capacidades produzam todos esses parâmetros, nem OOM, corrupção ou perda física. O resultado refuta o uso da expressão como garantia geral. O pré-teste não é o único mecanismo de defesa.

**D e I · Segundo desvio.** ExpertCache::new em expert_cache.rs 179–198 devolve Option por várias causas, incluindo falha de criação ou upload. build_exp aceita cache ausente. O planeamento e held_vram usam Place::Host(s), enquanto rec_routed perto de 3378 consulta a presença efetiva. Uma reserva planeada e a memória recuperável podem diferir. Verificar no harness se um Host(19) sem cache persiste até ao cálculo. Na contraprova, sem os 19 MiB, o saldo seria negativo em 8 MiB. Não atribuir esse cenário ao driver sem injeção. Os cálculos no shrink e unlend também usam held, linhas 1448 e 1550.

