"""Figuras de fundamentos e arquiteturas das redes (Seção 2.3 do texto).

Gera, na pasta indicada (padrão: figures/):
  fig_neuronio.png     neurônio artificial e funções de ativação
  fig_mlp.png          MLP: ideia e arquitetura usada
  fig_cnn.png          CNN 1D causal: ideia e arquitetura usada
  fig_lstm.png         LSTM: ideia e arquitetura usada
  fig_transformer.png  Transformer: ideia e arquitetura usada

As formas de entrada e saída e o número de parâmetros de cada camada foram conferidos
construindo as redes no Keras 3.15 com o mesmo código do notebook principal (função
constroi), na configuração da volatilidade do BOVA11: janela de 10 dias com 6 variáveis
e uma saída. Os desenhos da parte (a) são esquemáticos e não contêm dados.
Todas as coordenadas estão em polegadas, para que os desenhos não se deformem.
Uso: python fig_arquiteturas.py [pasta_de_saida]
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

SAIDA = sys.argv[1] if len(sys.argv) > 1 else 'figures'
os.makedirs(SAIDA, exist_ok=True)
AZUL, LAR, CLARO, CINZA, TINTA = '#3F6F9E', '#C27A2E', '#BAC7D6', '#8A8F96', '#1F2328'
FUNDO, GRADE = '#EEF2F7', '#DDE5EF'
plt.rcParams.update({'font.size': 9.5, 'font.family': 'DejaVu Sans'})
LARG = 7.2   # largura das figuras, em polegadas (próxima da largura do texto)


# ---------------------------------------------------------------- utilidades
def eixo(fig, y0, h, H):
    """Eixo que ocupa toda a largura, da altura y0 a y0 + h (em polegadas), com unidades em polegadas."""
    ax = fig.add_axes([0, y0 / H, 1, h / H]); ax.set_xlim(0, LARG); ax.set_ylim(0, h); ax.axis('off'); return ax


def seta(ax, x0, y0, x1, y1, cor=TINTA, lw=1.3, ms=10, estilo='-|>', **k):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=estilo, mutation_scale=ms, color=cor, lw=lw,
                                 shrinkA=0, shrinkB=0, **k))


def caixa_camada(ax, x, y, w, h, nome, desc, entrada, saida, params, destaque=False):
    """Caixa no estilo do diagrama do Keras: camada | entrada e saída | parâmetros."""
    ax.add_patch(Rectangle((x, y), w, h, fc=FUNDO if destaque else 'white', ec=TINTA, lw=1.0))
    c1, c2 = x + 0.47 * w, x + 0.85 * w
    for xc in (c1, c2): ax.plot([xc, xc], [y, y + h], color=TINTA, lw=0.7)
    ax.plot([c1, c2], [y + h / 2, y + h / 2], color=TINTA, lw=0.5)
    ax.text((x + c1) / 2, y + 0.68 * h, nome, ha='center', va='center', fontsize=9.5, fontweight='bold')
    ax.text((x + c1) / 2, y + 0.28 * h, desc, ha='center', va='center', fontsize=8.3, color='#333333')
    for frac, rot, val in ((0.75, 'entrada', entrada), (0.25, 'saída', saida)):
        ax.text(c1 + 0.06, y + frac * h, rot, ha='left', va='center', fontsize=7.8, color='#555555')
        ax.text(c2 - 0.06, y + frac * h, val, ha='right', va='center', fontsize=8.6, family='DejaVu Sans Mono')
    ax.text((c2 + x + w) / 2, y + 0.70 * h, 'parâmetros', ha='center', va='center', fontsize=7.4, color='#555555')
    ax.text((c2 + x + w) / 2, y + 0.30 * h, f'{params:,}'.replace(',', '.'), ha='center', va='center', fontsize=9)


def pilha(ax, camadas, x=0.45, w=6.55, h=0.40, gap=0.17, topo=None):
    """Camadas de cima para baixo, ligadas por setas. Devolve a base (y) de cada caixa."""
    ys = []; y = topo - h
    for i, c in enumerate(camadas):
        caixa_camada(ax, x, y, w, h, *c[:5], destaque=(len(c) > 5 and c[5])); ys.append(y)
        if i < len(camadas) - 1: seta(ax, x + 0.235 * w, y, x + 0.235 * w, y - gap)
        y -= h + gap
    total = sum(c[4] for c in camadas)
    ax.text(x + w, y + h - 0.02, f'total: {total:,} parâmetros'.replace(',', '.'), ha='right', va='top', fontsize=9.5, fontweight='bold')
    return ys


def altura_pilha(n, h=0.40, gap=0.17): return n * h + (n - 1) * gap + 0.62


def titulo(ax, txt, alt): ax.text(0.05, alt - 0.05, txt, ha='left', va='top', fontsize=10.5)


# ---------------------------------------------------------------- formas (conferidas no Keras)
ENT = '(None, 10, 6)'
MLP = [('Entrada', 'janela de 10 dias, 6 variáveis', ENT, ENT, 0),
       ('Flatten', 'achata a janela', ENT, '(None, 60)', 0),
       ('Dense', '64 neurônios, ReLU', '(None, 60)', '(None, 64)', 3904, True),
       ('Dense', '16 neurônios, ReLU', '(None, 64)', '(None, 16)', 1040),
       ('Dense (saída)', '1 neurônio', '(None, 16)', '(None, 1)', 17)]
CNN = [('Entrada', 'janela de 10 dias, 6 variáveis', ENT, ENT, 0),
       ('Conv1D', '32 filtros de tamanho 3, causal, ReLU', ENT, '(None, 10, 32)', 608, True),
       ('Conv1D', '32 filtros de tamanho 3, causal, ReLU', '(None, 10, 32)', '(None, 10, 32)', 3104, True),
       ('GlobalAveragePooling1D', 'média de cada filtro nos 10 dias', '(None, 10, 32)', '(None, 32)', 0),
       ('Dense', '16 neurônios, ReLU', '(None, 32)', '(None, 16)', 528),
       ('Dense (saída)', '1 neurônio', '(None, 16)', '(None, 1)', 17)]
LSTM = [('Entrada', 'janela de 10 dias, 6 variáveis', ENT, ENT, 0),
        ('LSTM', '32 unidades, devolve o último estado', ENT, '(None, 32)', 4992, True),
        ('Dense', '16 neurônios, ReLU', '(None, 32)', '(None, 16)', 528),
        ('Dense (saída)', '1 neurônio', '(None, 16)', '(None, 1)', 17)]
TRF = [('Entrada', 'janela de 10 dias, 6 variáveis', ENT, ENT, 0),
       ('Dense (projeção)', '16 dimensões por dia', ENT, '(None, 10, 16)', 112),
       ('+ Codificação posicional', 'vetor aprendido por posição', '(None, 10, 16)', '(None, 10, 16)', 160),
       ('MultiHeadAttention', '2 cabeças, d_k = 8, dropout 0,1', '(None, 10, 16)', '(None, 10, 16)', 1088, True),
       ('Soma residual + LayerNorm', 'entrada da atenção + saída', '(None, 10, 16)', '(None, 10, 16)', 32),
       ('Dense (posicional)', '32 neurônios, ReLU, em cada dia', '(None, 10, 16)', '(None, 10, 32)', 544),
       ('Dense (posicional)', '16 neurônios, em cada dia', '(None, 10, 32)', '(None, 10, 16)', 528),
       ('Soma residual + LayerNorm', 'entrada do bloco denso + saída', '(None, 10, 16)', '(None, 10, 16)', 32),
       ('GlobalAveragePooling1D', 'média dos 10 dias', '(None, 10, 16)', '(None, 16)', 0),
       ('Dense', '16 neurônios, ReLU', '(None, 16)', '(None, 16)', 272),
       ('Dense (saída)', '1 neurônio', '(None, 16)', '(None, 1)', 17)]
assert sum(c[4] for c in MLP) == 4961 and sum(c[4] for c in CNN) == 4257
assert sum(c[4] for c in LSTM) == 5537 and sum(c[4] for c in TRF) == 2785


def salva(fig, nome):
    fig.savefig(os.path.join(SAIDA, nome), dpi=250, facecolor='white'); plt.close(fig)


def janela(ax, x0, y0, cw, ch, n_dias=10, n_var=6, cor=GRADE):
    for d in range(n_dias):
        for v in range(n_var):
            ax.add_patch(Rectangle((x0 + d * cw, y0 + v * ch), cw, ch, fc=cor, ec='white', lw=0.8))
    ax.text(x0 + 0.5 * cw, y0 - 0.06, f't−{n_dias - 1}', ha='center', va='top', fontsize=8.3)
    ax.text(x0 + (n_dias - 0.5) * cw, y0 - 0.06, 't', ha='center', va='top', fontsize=8.3)
    ax.text(x0 + n_dias * cw / 2, y0 - 0.06, f'{n_dias} dias', ha='center', va='top', fontsize=8.3)


# ---------------------------------------------------------------- neurônio e ativações
def fig_neuronio():
    H = 2.7; fig = plt.figure(figsize=(LARG, H)); ax = eixo(fig, 0, H, H)
    titulo(ax, '(a) Um neurônio', H)
    ys = [2.05, 1.55, 1.05, 0.40]; cx, cy = 2.05, 1.22
    for yy, n, p in zip(ys, ['x₁', 'x₂', 'x₃', 'xₙ'], ['w₁', 'w₂', 'w₃', 'wₙ']):
        ax.add_patch(Circle((0.35, yy), 0.17, fc=CLARO, ec=TINTA, lw=0.9)); ax.text(0.35, yy, n, ha='center', va='center', fontsize=10)
        seta(ax, 0.53, yy, cx - 0.31, cy + (yy - cy) * 0.25, lw=1.0)
        ax.text(1.05, yy + (cy - yy) * 0.38 + 0.08, p, ha='center', va='bottom', fontsize=9.5, color=AZUL)
    ax.text(0.35, 0.74, '⋮', ha='center', va='center', fontsize=14)
    ax.add_patch(Circle((cx, cy), 0.28, fc='white', ec=TINTA, lw=1.3)); ax.text(cx, cy, 'Σ', ha='center', va='center', fontsize=17)
    ax.text(cx, cy - 0.45, '+ b (viés)', ha='center', va='center', fontsize=9, color=AZUL)
    seta(ax, cx + 0.28, cy, 2.75, cy)
    ax.add_patch(FancyBboxPatch((2.77, cy - 0.22), 0.44, 0.44, boxstyle='round,pad=0.02', fc=FUNDO, ec=TINTA))
    ax.text(2.99, cy, 'φ', ha='center', va='center', fontsize=14); ax.text(2.99, cy - 0.45, 'ativação', ha='center', va='center', fontsize=8.5)
    seta(ax, 3.23, cy, 3.6, cy); ax.text(3.7, cy, 'y', ha='center', va='center', fontsize=11)
    ax.text(1.9, 0.08, 'y = φ(w₁x₁ + w₂x₂ + … + wₙxₙ + b)', ha='center', va='bottom', fontsize=9.5)
    a2 = fig.add_axes([4.55 / LARG, 0.42 / H, 2.5 / LARG, 1.85 / H])
    z = np.linspace(-4, 4, 400)
    a2.plot(z, np.maximum(0, z), color=AZUL, lw=2, label='ReLU')
    a2.plot(z, 1 / (1 + np.exp(-z)), color=LAR, lw=2, label='sigmoide')
    a2.plot(z, np.tanh(z), color=CINZA, lw=2, label='tanh')
    a2.axhline(0, color='k', lw=0.5); a2.axvline(0, color='k', lw=0.5)
    a2.set_ylim(-1.3, 2.6); a2.set_xlabel('z', fontsize=9); a2.set_ylabel('φ(z)', fontsize=9); a2.tick_params(labelsize=8)
    for s in ('top', 'right'): a2.spines[s].set_visible(False)
    a2.legend(frameon=False, fontsize=8.3, loc='upper left')
    ax.text(4.2, H - 0.05, '(b) Funções de ativação', ha='left', va='top', fontsize=10.5)
    salva(fig, 'fig_neuronio.png')


# ---------------------------------------------------------------- MLP
def fig_mlp():
    Ha, Hb = 2.55, altura_pilha(len(MLP)); H = Ha + Hb + 0.15
    fig = plt.figure(figsize=(LARG, H)); ax = eixo(fig, Hb + 0.15, Ha, H)
    titulo(ax, '(a) Ideia: a janela vira uma lista de números', Ha)
    cw, ch = 0.15, 0.17; x0, y0 = 0.45, 0.75
    janela(ax, x0, y0, cw, ch)
    ax.text(x0 - 0.08, y0 + 3 * ch, '6 variáveis', ha='right', va='center', fontsize=8.3, rotation=90)
    seta(ax, x0 + 10 * cw + 0.1, y0 + 3 * ch, 2.55, y0 + 3 * ch); ax.text(2.27, y0 + 3 * ch + 0.08, 'achatar', ha='center', va='bottom', fontsize=8.5)
    vx = 2.62; cel = 0.12; tops = [2.05 - k * cel * 1.1 for k in range(12)]
    for t in tops: ax.add_patch(Rectangle((vx, t - cel), 0.14, cel, fc=GRADE, ec='white'))
    ax.text(vx + 0.07, tops[-1] - cel - 0.09, '⋮', ha='center', va='center', fontsize=12)
    ax.text(vx + 0.07, 0.16, '60 valores', ha='center', va='center', fontsize=8.3)
    anteriores = [(vx + 0.14, t - cel / 2) for t in tops[::2]]
    for xc, n, rot, corn in ((3.55, 7, '64 neurônios', AZUL), (4.55, 4, '16 neurônios', AZUL), (5.35, 1, 'saída', LAR)):
        yc = np.linspace(2.0, 0.75, n) if n > 1 else [1.38]
        for (xa, ya) in anteriores:
            for yy in yc: ax.plot([xa, xc - 0.09], [ya, yy], color=CINZA, lw=0.3, alpha=0.7)
        for yy in yc: ax.add_patch(Circle((xc, yy), 0.09, fc=corn, ec='white'))
        ax.text(xc, 0.42, rot, ha='center', va='center', fontsize=8.3)
        anteriores = [(xc + 0.09, yy) for yy in yc]
    ax.text(5.65, 1.4, 'Cada neurônio recebe\ntodos os valores da\ncamada anterior; a\nordem dos dias não\ntem papel especial.', ha='left', va='center', fontsize=8.3)
    bx = eixo(fig, 0, Hb, H); titulo(bx, '(b) Arquitetura usada', Hb); pilha(bx, MLP, topo=Hb - 0.30)
    salva(fig, 'fig_mlp.png')


# ---------------------------------------------------------------- CNN
def fig_cnn():
    Ha, Hb = 2.85, altura_pilha(len(CNN)); H = Ha + Hb + 0.15
    fig = plt.figure(figsize=(LARG, H)); ax = eixo(fig, Hb + 0.15, Ha, H)
    titulo(ax, '(a) Ideia: um filtro desliza pela janela', Ha)
    cw, ch, x0, y0 = 0.34, 0.18, 0.95, 1.25
    for d in range(2):
        for v in range(6): ax.add_patch(Rectangle((x0 - (2 - d) * cw, y0 + v * ch), cw, ch, fc='#F2F2F2', ec='white', lw=0.8))
        ax.text(x0 - (2 - d) * cw + cw / 2, y0 + 3 * ch, '0', ha='center', va='center', fontsize=8.5, color=CINZA)
    ax.text(x0 - cw, y0 + 6 * ch + 0.06, 'zeros', ha='center', va='bottom', fontsize=8.3, color=CINZA)
    janela(ax, x0, y0, cw, ch)
    ax.text(x0 - 2 * cw - 0.08, y0 + 3 * ch, '6 variáveis', ha='right', va='center', fontsize=8.3, rotation=90)
    d0 = 3
    ax.add_patch(Rectangle((x0 + (d0 - 2) * cw, y0 - 0.02), 3 * cw, 6 * ch + 0.04, fc='none', ec=LAR, lw=2.2))
    ax.text(x0 + (d0 - 0.5) * cw, y0 + 6 * ch + 0.06, 'filtro: 3 dias', ha='center', va='bottom', fontsize=8.5, color=LAR)
    ys = 0.42
    for d in range(10): ax.add_patch(Rectangle((x0 + d * cw, ys), cw, ch, fc='#F6E3CF' if d != d0 else LAR, ec='white', lw=0.8))
    seta(ax, x0 + (d0 - 0.5) * cw, y0 - 0.24, x0 + (d0 + 0.5) * cw, ys + ch + 0.03, cor=LAR, lw=1.4)
    ax.text(x0 + 5 * cw, ys - 0.06, 'saída do filtro: um valor por dia, que só usa o dia e os dois anteriores', ha='center', va='top', fontsize=8.3)
    xm = x0 + 10 * cw + 0.35
    seta(ax, x0 + 10 * cw + 0.05, ys + ch / 2, xm - 0.04, ys + ch / 2)
    ax.add_patch(Rectangle((xm, ys), cw, ch, fc=LAR, ec='white')); ax.text(xm + cw / 2, ys + ch + 0.06, 'média', ha='center', va='bottom', fontsize=8.3)
    ax.text(xm + cw + 0.15, 1.75, 'A primeira camada\ntem 32 filtros, cada\num com seus pesos.\nA segunda repete a\noperação sobre as\n32 saídas da primeira.', ha='left', va='center', fontsize=8.3)
    bx = eixo(fig, 0, Hb, H); titulo(bx, '(b) Arquitetura usada', Hb); pilha(bx, CNN, topo=Hb - 0.30)
    salva(fig, 'fig_cnn.png')


# ---------------------------------------------------------------- LSTM
def fig_lstm():
    Ha, Hb = 3.0, altura_pilha(len(LSTM)); H = Ha + Hb + 0.15
    fig = plt.figure(figsize=(LARG, H)); ax = eixo(fig, Hb + 0.15, Ha, H)
    titulo(ax, '(a) Ideia: leitura dia a dia, com memória', Ha)
    xs = [0.75, 2.05, 3.35, 5.35]; rot = ['t−9', 't−8', 't−7', 't']; yb, hb, wb = 1.05, 0.72, 0.86
    for i, (x, r) in enumerate(zip(xs, rot)):
        ax.add_patch(FancyBboxPatch((x - wb / 2, yb), wb, hb, boxstyle='round,pad=0.02', fc=FUNDO, ec=AZUL, lw=1.4))
        ax.text(x, yb + 0.47, 'célula\nLSTM', ha='center', va='center', fontsize=9)
        ax.text(x, yb + 0.12, 'portões f, i, o', ha='center', va='center', fontsize=7.6, color='#555555')
        ax.add_patch(Rectangle((x - 0.2, 0.42), 0.4, 0.26, fc=GRADE, ec='white')); ax.text(x, 0.55, 'x', ha='center', va='center', fontsize=10)
        ax.text(x, 0.30, f'dia {r}', ha='center', va='center', fontsize=8.3)
        seta(ax, x, 0.68, x, yb - 0.02)
        if i < len(xs) - 1:
            xn = xs[i + 1]
            pares = [(x + wb / 2 + 0.02, xn - wb / 2 - 0.02)] if i < 2 else [(x + wb / 2 + 0.02, (x + xn) / 2 - 0.25), ((x + xn) / 2 + 0.25, xn - wb / 2 - 0.02)]
            for a, b in pares:
                seta(ax, a, yb + hb - 0.16, b, yb + hb - 0.16, cor=LAR, lw=1.5)
                seta(ax, a, yb + 0.22, b, yb + 0.22, cor=AZUL, lw=1.5)
            if i == 2: ax.text((x + xn) / 2, yb + hb / 2, '…', ha='center', va='center', fontsize=16)
    seta(ax, xs[-1], yb + hb + 0.02, xs[-1], yb + hb + 0.42, cor=AZUL)
    ax.text(xs[-1] + 0.1, yb + hb + 0.30, 'estado do último dia\n(32 valores) segue para\na camada densa', ha='left', va='center', fontsize=8.3)
    ax.text(LARG / 2, 2.55, 'A mesma célula, com os mesmos pesos, é aplicada a cada dia da janela, em ordem.', ha='center', va='center', fontsize=8.5)
    seta(ax, 0.45, 0.08, 0.85, 0.08, cor=LAR, lw=1.5); ax.text(0.92, 0.08, 'memória da célula (c)', ha='left', va='center', fontsize=8.3, color=LAR)
    seta(ax, 2.75, 0.08, 3.15, 0.08, cor=AZUL, lw=1.5); ax.text(3.22, 0.08, 'estado oculto (h)', ha='left', va='center', fontsize=8.3, color=AZUL)
    bx = eixo(fig, 0, Hb, H); titulo(bx, '(b) Arquitetura usada', Hb); pilha(bx, LSTM, topo=Hb - 0.30)
    salva(fig, 'fig_lstm.png')


# ---------------------------------------------------------------- Transformer
def fig_transformer():
    hc, gp = 0.36, 0.14
    Ha, Hb = 2.55, altura_pilha(len(TRF), hc, gp); H = Ha + Hb + 0.15
    fig = plt.figure(figsize=(LARG, H)); ax = eixo(fig, Hb + 0.15, Ha, H)
    titulo(ax, '(a) Ideia: cada dia consulta todos os dias da janela', Ha)
    xs = np.linspace(0.75, 6.45, 10); yb, wt, ht = 0.55, 0.42, 0.26
    for k, x in enumerate(xs):
        ax.add_patch(Rectangle((x - wt / 2, yb), wt, ht, fc=GRADE if k < 9 else LAR, ec='white'))
        ax.text(x, yb - 0.06, 't' if k == 9 else f't−{9 - k}', ha='center', va='top', fontsize=8.3)
    larg = [0.6, 0.5, 0.8, 0.5, 1.0, 0.7, 1.6, 2.6, 1.4]   # espessuras ilustrativas
    for x, w in zip(xs[:-1], larg):
        ax.add_patch(FancyArrowPatch((xs[-1], yb + ht + 0.02), (x, yb + ht + 0.02), connectionstyle='arc3,rad=0.35',
                                     arrowstyle='-|>', mutation_scale=8, lw=w, color=LAR, alpha=0.85))
    ax.text(LARG / 2, 2.05, 'Para cada dia (aqui, o dia t), a atenção calcula um peso para cada dia da janela, inclusive ele mesmo,\n'
                           'e combina as informações com esses pesos (espessuras ilustrativas). O cálculo é feito para os 10 dias\n'
                           'e por duas cabeças; a codificação posicional informa a posição de cada dia.',
            ha='center', va='center', fontsize=8.3)
    bx = eixo(fig, 0, Hb, H); titulo(bx, '(b) Arquitetura usada', Hb)
    x, w = 0.85, 6.15
    ys = pilha(bx, TRF, x=x, w=w, h=hc, gap=gp, topo=Hb - 0.30)
    for de, ate in ((2, 4), (4, 7)):
        y_de = ys[de] - gp / 2; y_ate = ys[ate] + hc / 2; xr = x - 0.22
        bx.plot([x + 0.235 * w, xr, xr], [y_de, y_de, y_ate], color=AZUL, lw=1.3)
        seta(bx, xr, y_ate, x - 0.01, y_ate, cor=AZUL, lw=1.3)
        bx.text(xr - 0.08, (y_de + y_ate) / 2, 'conexão residual', ha='right', va='center', fontsize=7.8, color=AZUL, rotation=90)
    salva(fig, 'fig_transformer.png')


if __name__ == '__main__':
    fig_neuronio(); fig_mlp(); fig_cnn(); fig_lstm(); fig_transformer()
    print('figuras salvas em', SAIDA)
