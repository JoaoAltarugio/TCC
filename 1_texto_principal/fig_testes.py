"""Figura dos testes estatísticos (Seção 2.5).

(a) esquema da sobreposição dos alvos de cinco dias, que motiva a correção de Newey-West;
(b) do valor da estatística DM ao valor-p, com um caso real (CNN contra o controle linear
    no BOVA11, DM = -1,69, p = 0,091, Tabela 7);
(c) as estatísticas DM das comparações das Tabelas 7, 8 e 9, com os limites de 5% e de Bonferroni.
Todos os valores de DM da parte (c) são os das tabelas do texto, impressos pelo notebook principal.
Uso: python fig_testes.py [pasta_de_saida]
"""
import os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SAIDA = sys.argv[1] if len(sys.argv) > 1 else 'figures'
os.makedirs(SAIDA, exist_ok=True)
AZUL, LAR, CLARO, CINZA, VERM = '#3F6F9E', '#C27A2E', '#BAC7D6', '#8A8F96', '#B8433A'
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
z05 = stats.norm.ppf(1 - 0.05 / 2)       # 1,96
z_red = stats.norm.ppf(1 - 0.0125 / 2)   # 2,50: Bonferroni, quatro redes contra o controle linear
z_mod = stats.norm.ppf(1 - 0.01 / 2)     # 2,58: Bonferroni, cinco modelos contra a referência
br = lambda v, k=2: f'{v:.{k}f}'.replace('.', ',').replace('-', '−')

fig = plt.figure(figsize=(12.5, 9.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.42, wspace=0.22)

# (a) sobreposição dos alvos
ax = fig.add_subplot(gs[0, 0])
dias = np.arange(1, 13)
for k, t in enumerate(range(1, 5)):
    y = 3 - k
    ax.add_patch(Rectangle((t + 0.55, y - 0.3), 5, 0.6, fc=AZUL, alpha=0.35 + 0.15 * k, ec='white'))
    ax.text(t + 0.45, y, f'previsão feita no dia {t}', ha='right', va='center', fontsize=8.8)
ax.add_patch(Rectangle((5.55, -0.55), 1, 4.1, fc='none', ec=VERM, lw=2, ls='--'))
ax.text(6.05, -0.85, 'um choque neste dia\nafeta as quatro previsões', ha='center', va='top', fontsize=8.8, color=VERM)
ax.set_xlim(-3.2, 12.6); ax.set_ylim(-1.9, 3.8)
ax.set_xticks(dias); ax.set_xticklabels([str(d) for d in dias], fontsize=8.5)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.spines['bottom'].set_bounds(0.5, 12.5)
ax.set_xlabel('dia (cada faixa cobre os cinco pregões seguintes ao dia da previsão)', fontsize=9)
ax.set_title('(a) Alvos de previsões vizinhas se sobrepõem', fontsize=11, loc='left')

# (b) do DM ao valor-p
ax = fig.add_subplot(gs[0, 1])
x = np.linspace(-4, 4, 800); f = stats.norm.pdf(x)
TINTA = '#1F2328'
ax.plot(x, f, color=TINTA, lw=1.8)
dm = -1.69; p = 2 * (1 - stats.norm.cdf(abs(dm)))
for lado in (-1, 1):
    m = (x * lado) >= abs(dm)
    ax.fill_between(x[m], 0, f[m], color=LAR, alpha=0.55)
for lado in (-1, 1):
    ax.axvline(lado * z05, color=CINZA, ls='--', lw=1.2)
ax.annotate(f'DM observado\n= {br(dm)}', xy=(dm, 0.012), xytext=(-3.95, 0.24), fontsize=9,
            arrowprops=dict(arrowstyle='->', color=TINTA, lw=1))
ax.text(2.25, 0.16, f'área laranja\n= valor-p = {br(p, 3)}', fontsize=9, ha='left', color=LAR)
ax.text(z05 + 0.06, 0.37, 'limite de 5%\n(±1,96)', fontsize=8.2, color=CINZA, ha='left', va='top')
ax.set_xlabel('estatística DM'); ax.set_ylabel('densidade')
ax.set_ylim(0, 0.43); ax.set_xlim(-4, 4)
ax.set_title('(b) Do DM ao valor-p: CNN contra o controle linear, BOVA11', fontsize=11, loc='left')

# (c) as comparações das tabelas
ax = fig.add_subplot(gs[1, :])
linhas = [  # (rótulo, DM, grupo)  grupo: 'red' = redes contra o controle linear; 'mod' = modelos contra a EWMA
    ('BOVA11: MLP contra o Linear', -3.48, 'red'),
    ('BOVA11: CNN contra o Linear', -1.69, 'red'),
    ('BOVA11: LSTM contra o Linear', 0.35, 'red'),
    ('BOVA11: Transformer contra o Linear', -2.05, 'red'),
    ('Painel: MLP contra o Linear', -2.03, 'red'),
    ('Painel: CNN contra o Linear', -3.77, 'red'),
    ('Painel: LSTM contra o Linear', -2.84, 'red'),
    ('Painel: Transformer contra o Linear', -1.40, 'red'),
    ('Painel: Linear contra a EWMA', 3.38, 'mod'),
    ('Painel: MLP contra a EWMA', 1.22, 'mod'),
    ('Painel: CNN contra a EWMA', 1.73, 'mod'),
    ('Painel: LSTM contra a EWMA', 1.67, 'mod'),
    ('Painel: Transformer contra a EWMA', 1.22, 'mod'),
]
n = len(linhas); ys = np.arange(n)[::-1]
ax.axvspan(-z05, z05, color='#EEEEEE', zorder=0)
for (rot, v, g), y in zip(linhas, ys):
    lim = z_red if g == 'red' else z_mod
    sig5 = abs(v) >= z05; sigb = abs(v) >= lim
    cor = VERM if sigb else (LAR if sig5 else CINZA)
    ax.plot([0, v], [y, y], color=cor, lw=1.2, alpha=0.6)
    ax.plot(v, y, 'o', color=cor, ms=8, zorder=3)
    ax.text(v + (0.12 if v >= 0 else -0.12), y, br(v), va='center', ha='left' if v >= 0 else 'right', fontsize=8.6)
# limites de Bonferroni de cada grupo, só nas linhas do grupo
yr = [y for (_, _, g), y in zip(linhas, ys) if g == 'red']; ym = [y for (_, _, g), y in zip(linhas, ys) if g == 'mod']
for lado in (-1, 1):
    ax.plot([lado * z_red] * 2, [min(yr) - 0.45, max(yr) + 0.45], color=VERM, ls=':', lw=1.4)
    ax.plot([lado * z_mod] * 2, [min(ym) - 0.45, max(ym) + 0.45], color=VERM, ls=':', lw=1.4)
ax.axvline(0, color='k', lw=0.8)
ax.set_yticks(ys); ax.set_yticklabels([r for r, _, _ in linhas], fontsize=9)
ax.set_xlim(-4.8, 4.8); ax.set_ylim(-0.8, n + 0.3)
ax.set_xlabel('estatística DM (positiva: o primeiro modelo citado erra menos; negativa: erra mais)')
ax.axhline(ym[0] + 0.5, color=CINZA, lw=0.6)
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc='#EEEEEE', label='faixa |DM| < 1,96: compatível com o acaso'),
                   plt.Line2D([], [], marker='o', ls='', color=CINZA, ms=7, label='não significativa (p ≥ 0,05)'),
                   plt.Line2D([], [], marker='o', ls='', color=LAR, ms=7, label='significativa a 5%, não com Bonferroni'),
                   plt.Line2D([], [], marker='o', ls='', color=VERM, ms=7, label='significativa com Bonferroni'),
                   plt.Line2D([], [], ls=':', color=VERM, lw=1.4, label='limite de Bonferroni (±2,50 ou ±2,58)')],
          loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.6, frameon=False)
ax.set_title('(c) Estatísticas DM das comparações de volatilidade: redes contra o controle linear e modelos contra a EWMA', fontsize=11, loc='left')
fig.savefig(os.path.join(SAIDA, 'fig_testes.png'), dpi=200, bbox_inches='tight', facecolor='white')
print('ok', round(z05, 4), round(z_red, 4), round(z_mod, 4), 'p exemplo =', round(p, 4))
