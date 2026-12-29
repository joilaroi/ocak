# PE-A06 · Construção incremental de 28/12/2026

Checkpoint local do Astra para direção, Engine e validação autorizada. Não distribuir à Ref. Sem promoção, publicação ou autorização de ensaio físico. Consultar o LER-PRIMEIRO.md e os quatro índices vigentes antes de retomar. Os identificadores consultados estão em indices.txt. A numeração A06 é local.

| Objeto | Commit | Árvore |
|---|---|---|
| A05 original | 51348296ae06958cf28696594a49c5d9c88b672f | 8db48f55231c7fc38879c2a1257cbcd228a6f7f7 |
| pe/fundacao-a06 | 469572e9fec41c7ccc2be061231d78f22b03bacf | 85f482fa21e1ec77e378e301c9f675b44dda0f24 |

Pré-requisito único para reconstrução integral do código local de joilaroi/ocak é o PE-A05.bundle original guardado pela direção. O SHA-256 consta de identidades.txt e é verificado pelo programa. O ZIP original, o histórico de investigação, o Monitor, o Q e materiais reservados ficam fora deste pacote. A designação origin na primeira linha de identidades.txt corresponde ao bundle local do A05. O pin do upstream continua 74b0f707b0c11ca4192c79d581bd9b0bf84f2208. Mantêm-se autoria e licença MIT de Mechres em LICENSE.

## Recuperar sem alterar o original

Executar no diretório extraído com Python 3.11+ e Git. O verificador usa uma cópia temporária, compara as 14 árvores dos patches, a cadeia do bundle, os 30 ficheiros modificados, a aplicação inversa e direta e a preservação integral dos testes anteriores. Não executa binários do projeto.

```sh
sha256sum -c SHA256SUMS
python3 -B reproduzir.py /caminho/PE-A05.bundle
```

Para continuar no commit exato, depois da verificação, usar uma pasta nova. Guardar os dois bundles em conjunto na custódia da direção.

```sh
git clone -b pe/fundacao-a05 /caminho/PE-A05.bundle trabalho
git -C trabalho fetch "$PWD/PE-A06.bundle" refs/heads/pe/fundacao-a06:refs/heads/pe/fundacao-a06
git -C trabalho switch pe/fundacao-a06
git -C trabalho log -1 --format='%H %T'
git -C trabalho switch -c pe/retoma-a06
```

Alternativas exclusivas sobre o A05 limpo são aplicar os patches numerados por ordem com git am ou o patch agregado com git apply --index. Podem mudar os IDs dos commits. O bundle é a via que preserva a identidade. A pasta fontes contém só o delta legível. commits.txt fixa cada ponto de recuperação.

## Evidências e retoma

- RELATORIO.md delimita as alterações, os riscos e os ensaios pendentes. CONTRATOS.md fixa a proposta de interoperabilidade sem alterar os normativos.
- PE-A06-Matriz.csv mantém as 280 entradas do A05 e junta as três colunas da coordenação v1.25 e quatro do A06. problemas.csv mantém 15 assuntos abertos.
- especializacoes.json documenta as cinco receitas afetadas nos dois perfis. Os campos binários estão indisponíveis. Nenhum módulo real foi produzido aqui.
- logs contém execução técnica dirigida. Para repetir apenas as contraprovas, trabalhar na árvore reconstituída, com o Monitor INT1 original em pasta separada. Requer g++ C++20. Não usar Python otimizado.

```sh
python3 -B polaris/a06_edges.py
python3 -B polaris/module_edges.py
PYTHONPATH=/caminho/Polaris-Monitor-INT1/monitor python3 -B polaris/int1_edges.py
```

Não há validação convencional nesta entrega. Rust, Cargo, glslc e spirv-val não estavam disponíveis no ambiente. O trabalho de compilação e regressão continua atribuído ao Sonnet. Não há classificação de desempenho, intercâmbio cego ou qualificação física.
