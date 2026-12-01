"""Executa, em ordem, os três notebooks principais e salva as saídas dentro de cada um.
Uso (na pasta com os três notebooks):  python rodar.py
Se parar no meio, rode de novo: tudo o que já foi calculado está em cache e é reaproveitado."""
import time, nbformat
from nbclient import NotebookClient

ORDEM = ['TCC_experimentos_unificados_v2.ipynb',     # 1º: texto principal (o Apêndice C usa os resultados dele)
         'TCC_experimentos_ajustados_v2.ipynb',       # 2º: Apêndice C
         'IC_noticias_volatilidade_v2.ipynb']         # 3º: Apêndice B
for nome in ORDEM:
    t0 = time.time(); print(f'Executando {nome} ...', flush=True)
    nb = nbformat.read(nome, as_version=4)
    try:
        NotebookClient(nb, timeout=None, kernel_name='python3', resources={'metadata': {'path': '.'}}).execute()
    finally:
        nbformat.write(nb, nome)          # salva as saídas mesmo se der erro, para ver onde parou
    print(f'  {nome} terminou em {(time.time() - t0) / 3600:.1f} h', flush=True)
print('Pronto. Os três notebooks estão salvos com as saídas.')
