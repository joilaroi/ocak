# A3 — extrato conceptual, não normativo

## 1. Decisão proposta e alcance

**O Engine é a autoridade sobre as decisões e a vida dos recursos. O Monitor reconstrói o que consegue provar e identifica o que falta.** A separação entre estado interno e cópia observável permite desligar o Monitor, perder dados ou abandonar uma captura sem modificar o que o Engine pode confirmar, executar ou libertar.

Proponho três compromissos verificáveis.

1. Uma afirmação sobre uma execução deve indicar a identidade, o intervalo, as fontes, a cobertura e o grau de incerteza que a sustentam. O leitor deve conseguir refazer o cálculo.
2. Uma observação deve distinguir o que foi pedido, selecionado, gravado, submetido, concluído, confirmado e entregue. Alguns destes estados não se aplicam a todos os objetos.
3. Cada mecanismo de observação tem um custo próprio. Uma medição que altera sincronização, fusão, lote, colocação ou regime é uma condição experimental distinta.

O núcleo do contrato é semântico. Os nomes abaixo identificam factos e relações, sem fixar linguagem, disposição binária, transporte, interface gráfica ou implementação de coletores. **Obrigatório** refere-se ao que é preciso para sustentar uma afirmação ou declarar uma capacidade. Nunca obriga o Engine a aguardar o Monitor. **Opcional** significa que a capacidade pode faltar e que essa ausência é visível. Os casos A–G são demonstrações conceptuais, sem execução.

