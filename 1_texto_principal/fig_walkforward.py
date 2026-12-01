"""Desenha o esquema da validação walk-forward (Figura 2 do TCC).
É só um desenho do protocolo, sem dados: cada linha é um ano de teste (2019 a 2026);
o treino vai de 2012 até o fim do ano anterior, e os últimos 15% do treino formam a validação.
A purga de 5 pregões é muito estreita na escala de anos, por isso aparece ampliada.
Uso: python fig_walkforward.py  (salva figures/fig_walkforward.png)"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

AJUSTE, VALID, TESTE, PURGA = '#3f6f9f', '#a3b9d6', '#c27b30', '#bdbdbd'
INICIO = 2012.0
PURGA_DESENHO = 0.06      # largura desenhada da purga, em anos (a real, 5 pregões, seria cerca de 0,02)
FIM_2026 = 2026.75        # o último ano de teste vai até setembro de 2026

fig, ax = plt.subplots(figsize=(9, 4.1))
anos = list(range(2019, 2027))
for i, ano in enumerate(anos):
    y = len(anos) - 1 - i
    fim_treino = float(ano)
    inicio_val = fim_treino - 0.15 * (fim_treino - INICIO)
    fim_teste = FIM_2026 if ano == 2026 else ano + 1.0
    ax.barh(y, inicio_val - INICIO, left=INICIO, color=AJUSTE, height=0.62)
    ax.barh(y, PURGA_DESENHO, left=inicio_val, color=PURGA, height=0.62)
    ax.barh(y, fim_treino - inicio_val - 2 * PURGA_DESENHO, left=inicio_val + PURGA_DESENHO, color=VALID, height=0.62)
    ax.barh(y, PURGA_DESENHO, left=fim_treino - PURGA_DESENHO, color=PURGA, height=0.62)
    ax.barh(y, fim_teste - fim_treino, left=fim_treino, color=TESTE, height=0.62)
    ax.text(2027.15, y, f'teste {ano}', va='center', fontsize=10)

ax.set_xlim(INICIO - 0.1, 2028.4)
ax.set_ylim(-0.6, len(anos) + 0.9)
ax.set_xticks(range(2012, 2027, 2))
ax.set_xlabel('ano')
ax.set_yticks([])
for lado in ('left', 'right', 'top'):
    ax.spines[lado].set_visible(False)
ax.legend(handles=[Patch(color=AJUSTE, label='ajuste (treino)'),
                   Patch(color=VALID, label='validação (últimos 15% do treino)'),
                   Patch(color=TESTE, label='teste (um ano)'),
                   Patch(color=PURGA, label='purga de 5 pregões (ampliada no desenho)')],
          loc='upper center', ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.45, 1.02))
fig.tight_layout()
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/fig_walkforward.png', dpi=200)
print('figures/fig_walkforward.png salvo')
