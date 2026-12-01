"""Desenha a Figura 1 do TCC: preço de fechamento diário do BOVA11, de janeiro de 2012 a setembro de 2026.
Usa os mesmos dados do notebook principal (TCC_experimentos_unificados_v2): o arquivo
cache_painel/BOVA11.SA.pkl, que o notebook cria ao baixar os preços do Yahoo Finance
(ajustados por proventos). Rode na pasta em que o notebook principal foi executado:

    python fig_bova11_preco.py

Ele salva figures/fig_bova11_preco.png. No Overleaf, basta enviar esse arquivo para a pasta
figures/: o texto passa a usá-lo automaticamente, com a legenda do período 2012 a 2026."""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARQ = os.path.join('cache_painel', 'BOVA11.SA.pkl')
if not os.path.exists(ARQ):
    raise SystemExit(f'Não encontrei {ARQ}. Rode este script na pasta do notebook principal, depois de executá-lo.')

df = pd.read_pickle(ARQ)
df = df[(df['High'] >= df['Low']) & (df['Low'] > 0)]          # mesmo filtro do notebook (função limpa)
fechamento = df['Close']
print(f'{len(fechamento)} pregões, de {fechamento.index.min().date()} a {fechamento.index.max().date()}')

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(fechamento.index, fechamento.values, color='#3f6f9f', linewidth=1.1)
ax.set_ylabel('preço de fechamento (R$)')
ax.set_xlabel('ano')
ax.grid(axis='y', color='#dddddd', linewidth=0.6)
for lado in ('right', 'top'):
    ax.spines[lado].set_visible(False)
ax.margins(x=0.01)
fig.tight_layout()
os.makedirs('figures', exist_ok=True)
fig.savefig(os.path.join('figures', 'fig_bova11_preco.png'), dpi=200)
print('figures/fig_bova11_preco.png salvo')
