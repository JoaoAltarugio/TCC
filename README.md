# TCC


# Códigos do TCC: previsão do BOVA11 com redes neurais

João Eduardo Batelochi Altarugio, UFSCar.

Trabalho: "Aprendizado profundo para previsão em séries temporais: um estudo comparativo entre modelos de redes neurais".

## Onde está cada resultado do texto

| Pasta | Arquivo | O que gera no texto |
| --- | --- | --- |
| 1_texto_principal | TCC_experimentos_unificados_v2.ipynb | Todos os números das Seções 3 e 4: preço, direção e volatilidade do BOVA11 (Experimentos 1 e 2), painel de 45 ações (Experimento 3), teste de Diebold-Mariano com 22 defasagens (seção 7 do notebook) e EWMA com o fator de correção dos modelos (seção 8). Gera também as Figuras 9, 10 e 11 |
| 1_texto_principal | fig_bova11_preco.py | Figura 1: preço de fechamento do BOVA11 de 2012 a 2026 |
| 1_texto_principal | fig_arquiteturas.py | Figuras 2 a 6: neurônio e funções de ativação, e arquitetura de cada rede (desenhos; os formatos e o número de parâmetros de cada camada foram conferidos no Keras com a função constroi do notebook principal) |
| 1_texto_principal | fig_walkforward.py | Figura 7: esquema da validação walk-forward (desenho, sem dados) |
| 1_texto_principal | fig_testes.py | Figura 8: testes estatísticos, com as estatísticas DM das Tabelas 7, 8 e 9 |
| 2_apendice_A_revisao_da_IC | Apendice_A_B1_reexecucao.ipynb | Números do Apêndice A (reexecução da LSTM do estudo anterior com e sem o vazamento na normalização, persistência, medianas de treino e teste, erro da referência usada no estudo anterior) e da Seção B.1 (correlação entre o sentimento do estudo anterior e o retorno do BOVA11) |
| 2_apendice_A_revisao_da_IC/codigo_original_da_IC | Gdelt.ipynb, CNNs_LSTM_..._5x5_final.ipynb, LSTM_FinBert_..._8x1_final.ipynb | Código original do estudo anterior, sem alterações, onde estão os três erros descritos no Apêndice A |
| 3_apendice_B_noticias | IC_noticias_volatilidade_v2.ipynb | Investigação com notícias (Apêndice B): coleta no GDELT, sentimento com o FinBERT-PT-BR e os quatro casos com e sem notícias |
| 3_apendice_B_noticias | teste_credencial_bigquery_gdelt.ipynb | Teste de acesso ao BigQuery |
| 4_apendice_C_ajuste_hiperparametros | TCC_experimentos_ajustados_v2.ipynb | Busca de hiperparâmetros em todos os experimentos e comparação entre a configuração fixa e a ajustada (Apêndice C) |
| raiz | rodar.py | Executa os três notebooks principais em ordem e salva as saídas em cada um |

## Como reproduzir

1. Instale os pacotes: `pip install -r requirements.txt`.
2. Coloque numa mesma pasta os três notebooks principais (`TCC_experimentos_unificados_v2`, `TCC_experimentos_ajustados_v2` e `IC_noticias_volatilidade_v2`) e o `rodar.py`. Eles compartilham os caches: `cache_painel` (preços), `cache_unificado` (resultados do texto principal, usados pelo Apêndice C), `cache_ajustado`, `cache_noticias` e `cache_noticias_modelos`.
3. Nessa pasta, rode `python rodar.py`. Ele executa, nesta ordem, o texto principal, o Apêndice C e o Apêndice B. Também é possível abrir cada notebook e executar tudo, na mesma ordem. Se a execução parar no meio, rode de novo: o que já foi calculado é reaproveitado.
4. O Apêndice B precisa de uma chave de conta de serviço do Google Cloud com acesso ao BigQuery (não incluída) apenas se as notícias ainda não estiverem em `cache_noticias`. Nesse caso, ajuste `CAMINHO_CREDENCIAL` na seção 2 do notebook. A coleta lê cerca de 377 GB, dentro da cota gratuita de 1 TB por mês; o notebook mede o volume antes de cada consulta e para se passar das travas.
5. O notebook do Apêndice A usa os arquivos `lagged_data_02.pkl` e `bova11_teste.pkl` do estudo anterior, que devem estar na mesma pasta.
6. Para a Figura 1, rode `python fig_bova11_preco.py` na pasta do notebook principal, depois de executá-lo (ele lê `cache_painel/BOVA11.SA.pkl`). Para as Figuras 2 a 6, rode `python fig_arquiteturas.py`; para a Figura 7, `python fig_walkforward.py`; para a Figura 8, `python fig_testes.py`. Esses três scripts não precisam dos dados.

Tempos aproximados na CPU, do zero: texto principal, de 2 a 4 horas; Apêndice B, de 9 a 14 horas (a maior parte no sentimento); Apêndice C, cerca de 10 horas.

## Observações

- Os preços vêm do Yahoo Finance, que pode alterar séries históricas; uma nova execução pode diferir ligeiramente nos últimos dígitos.
- O treinamento das redes no processador não é totalmente determinístico, então os resultados das redes variam um pouco entre execuções.
