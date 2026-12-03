# Trabalho_ResMat_2026.3
import numpy as np
import matplotlib.pyplot as plt
# -----Parte 1------
def viga(L, a, w, P, N):
    """A em x=0, B em x=L, balanço a. w: carga no vão (t/m), P: carga na ponta (t)."""
    # Reações: ΣM_A = 0 e ΣFy = 0
    VB = (w*L**2/2 + P*(L+a)) / L
    VA = w*L + P - VB

    # Malha com pontos duplicados em x=0, x=L e x=L+a (forças concentradas)
    Nb = max(1, round(N*a/L))
    x = np.concatenate([[0], np.linspace(0, L, N+1), np.linspace(L, L+a, Nb+1), [L+a]])
    n = len(x)

    q = np.zeros(n); q[:N+2] = w          # carga distribuída só no vão
    F = np.zeros(n)                       # saltos de cortante (+ para cima)
    F[1], F[N+2], F[-1] = VA, VB, -P

    Q = np.zeros(n); M = np.zeros(n)
    for i in range(n-1):
        dx = x[i+1] - x[i]
        Q[i+1] = Q[i] - (q[i] + q[i+1])/2*dx + F[i+1]
        M[i+1] = M[i] + (Q[i] + Q[i+1])/2*dx
    return x, q, Q, M, VA, VB

def exato(L, a, w, P):
    VB = (w*L**2/2 + P*(L+a)) / L; VA = w*L + P - VB
    xv = np.linspace(0, L, 300); xb = np.linspace(L, L+a, 100)
    return (xv, VA - w*xv, VA*xv - w*xv**2/2), (xb, 0*xb + P, -P*(L+a-xb))

def diagramas(x, Q, M, titulo=''):
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax[0].plot(x, Q, 'b'); ax[0].fill_between(x, Q, alpha=.2); ax[0].set_ylabel('Q (t)')
    ax[1].plot(x, M, 'r'); ax[1].fill_between(x, M, alpha=.2); ax[1].set_ylabel('M (t.m)')
    for k in ax: k.axhline(0, color='k'); k.grid()
    ax[1].invert_yaxis()                  # convenção: M positivo para baixo
    ax[1].set_xlabel('x (m)'); ax[0].set_title(titulo); plt.show()

# ---------- (a) ----------
L, a, w, P, N = 6.0, 3.0, 3.0, 6.0, 60
x, q, Q, M, VA, VB = viga(L, a, w, P, N)
print(f'VA = {VA:.3f} t, VB = {VB:.3f} t')
print(f'M max = {M.max():.3f} t.m em x = {x[M.argmax()]:.2f} m')
print(f'M min = {M.min():.3f} t.m em x = {x[M.argmin()]:.2f} m')

# Estrutura e carregamentos
plt.figure(figsize=(8, 3))
plt.plot([0, L+a], [0, 0], 'k', lw=4)
plt.scatter([0], [-0.15], marker='^', s=250); plt.scatter([L], [-0.15], marker='o', s=150)
for xi in np.linspace(0, L, 13):
    plt.annotate('', xy=(xi, 0.05), xytext=(xi, 0.7), arrowprops=dict(arrowstyle='->', color='g'))
plt.plot([0, L], [0.7, 0.7], 'g')
plt.annotate('', xy=(L+a, 0.05), xytext=(L+a, 1.0), arrowprops=dict(arrowstyle='->', color='b', lw=2))
plt.text(L/2, .8, f'q = {w} t/m', ha='center'); plt.text(L+a, 1.05, f'P = {P} t', ha='center')
plt.text(0, -.5, 'A'); plt.text(L, -.5, 'B'); plt.ylim(-.8, 1.3); plt.axis('off'); plt.show()
diagramas(x, Q, M, 'a = 3 m')

# ---------- (b) três discretizações ----------
for N_ in (4, 12, 60):
    x_, q_, Q_, M_, VA_, VB_ = viga(L, a, w, P, N_)
    (xv, Qv, Mv), (xb, Qb, Mb) = exato(L, a, w, P)
    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax[0].plot(x_, Q_, 'bo-', ms=3, label='numérico'); ax[0].plot(xv, Qv, 'k--', label='analítico'); ax[0].plot(xb, Qb, 'k--')
    ax[1].plot(x_, M_, 'ro-', ms=3, label='numérico'); ax[1].plot(xv, Mv, 'k--', label='analítico'); ax[1].plot(xb, Mb, 'k--')
    ax[0].set_ylabel('Q (t)'); ax[1].set_ylabel('M (t.m)'); ax[1].set_xlabel('x (m)')
    for k in ax: k.grid(); k.legend()
    ax[0].set_title(f'N = {N_}'); plt.show()
    Mex = np.where(x_ <= L, VA_*x_ - w*x_**2/2, -P*(L+a-x_))
    print(f'N={N_:3d} | erro máx. M nos nós = {np.max(abs(M_-Mex)):.2e} | '
          f'M+ num = {M_.max():.4f}, exato = {VA_**2/(2*w):.4f} | M- num = {M_.min():.4f}, exato = {-P*a:.4f}')

# ---------- (c) variação do balanço ----------
def varre(valores_a, N=600):
    Mpos, Mneg = [], []
    for ai in valores_a:
        x, q, Q, M, VA, VB = viga(L, ai, w, P, N)
        Mpos.append(M.max()); Mneg.append(M.min())
    return np.array(Mpos), np.array(Mneg)

avals = np.arange(0.5, 4.0 + 1e-9, 0.25)
Mpos, Mneg = varre(avals)
plt.plot(avals, Mpos, 'o-', label='M máx. positivo'); plt.plot(avals, Mneg, 's-', label='M máx. negativo')
plt.xlabel('a (m)'); plt.ylabel('M (t.m)'); plt.grid(); plt.legend(); plt.show()

# ---------- (d) busca refinada ----------
dif = abs(Mpos - abs(Mneg)); k = dif.argmin()
print(f'Passo 0,25: menor diferença em a = {avals[k]:.2f} (dif = {dif[k]:.3f})')
a_ref = np.arange(avals[k-1], avals[k+1] + 1e-9, 0.05)
Mp_r, Mn_r = varre(a_ref)
dif_r = abs(Mp_r - abs(Mn_r)); kr = dif_r.argmin(); a_opt = a_ref[kr]
print(f'Refinado (0,05): a = {a_opt:.2f} m | |M+| = {Mp_r[kr]:.3f}, |M-| = {abs(Mn_r[kr]):.3f}, dif = {dif_r[kr]:.3f}')
x, q, Q, M, VA, VB = viga(L, a_opt, w, P, 600)
diagramas(x, Q, M, f'a = {a_opt:.2f} m')
# ------Parte 2 -------
import numpy as np
import matplotlib.pyplot as plt

# ---------- Dados ----------
nos = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])           # A, B, C, D (m)
nomes_nos = ['A', 'B', 'C', 'D']
barras = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]                   # AB, BC, CD, DA, AC
nomes_barras = ['AB', 'BC', 'CD', 'DA', 'AC']
iA, iB, iC = 0, 1, 2                                                # A: fixo | B: móvel | C: carga
d, E = 15e-3, 200e9                                                 # diâmetro (m), módulo de elasticidade (Pa)
Area = np.pi*d**2/4
P0 = 8e3                                                            # N

def analisa(theta_graus, P=P0):
    th = np.radians(theta_graus)
    Fx, Fy = P*np.cos(th), -P*np.sin(th)       # sentido horário a partir da horizontal
    nn, nb = len(nos), len(barras)

    # Reações por equilíbrio global (ΣM_A = 0, ΣFx = 0, ΣFy = 0)
    xC, yC = nos[iC]; xB = nos[iB, 0]
    VB = -(xC*Fy - yC*Fx)/xB
    HA = -Fx
    VA = -Fy - VB

    # Sistema M u = -b   (u = [HA, VA, VB, N_1 ... N_nb])
    M = np.zeros((2*nn, 3+nb))
    M[2*iA, 0] = 1; M[2*iA+1, 1] = 1; M[2*iB+1, 2] = 1
    L = np.zeros(nb); e = np.zeros((nb, 2))
    for j, (i1, i2) in enumerate(barras):
        vec = nos[i2] - nos[i1]
        L[j] = np.linalg.norm(vec); e[j] = vec/L[j]
        M[2*i1:2*i1+2, 3+j] = e[j]             # barra tracionada puxa o nó 1 em direção ao 2
        M[2*i2:2*i2+2, 3+j] = -e[j]            # e o nó 2 em direção ao 1
    b = np.zeros(2*nn); b[2*iC], b[2*iC+1] = Fx, Fy
    u = np.linalg.solve(M, -b)

    N = u[3:]; N[abs(N) < 1e-6] = 0.0
    return dict(reac=u[:3], reac_eq=np.array([HA, VA, VB]), N=N,
                sigma=N/Area, dL=N*L/(E*Area), L=L, e=e)

def deslocamentos(dL, e):
    """Compatibilidade: dL_j = e_j · (u_i2 - u_i1). Restrições: uAx = uAy = uBy = 0."""
    nn, nb = len(nos), len(barras)
    G = np.zeros((nb, 2*nn))
    for j, (i1, i2) in enumerate(barras):
        G[j, 2*i1:2*i1+2] = -e[j]; G[j, 2*i2:2*i2+2] = e[j]
    fixos = [2*iA, 2*iA+1, 2*iB+1]
    livres = [k for k in range(2*nn) if k not in fixos]
    u = np.zeros(2*nn)
    u[livres] = np.linalg.solve(G[:, livres], dL)
    return u.reshape(nn, 2)

def desenha(un=None, fator=0, titulo=''):
    for (i1, i2) in barras:
        plt.plot(*zip(nos[i1], nos[i2]), 'k-o')
    if un is not None:
        nd = nos + fator*un
        for (i1, i2) in barras:
            plt.plot(*zip(nd[i1], nd[i2]), 'r--o')
    for nm, p in zip(nomes_nos, nos): plt.text(p[0]-.1, p[1]+.08, nm)
    plt.axis('equal'); plt.grid(); plt.xlabel('x (m)'); plt.ylabel('y (m)'); plt.title(titulo)

# ---------- (a) caso original (θ = 60°) ----------
r = analisa(60)
print('Reações (global)  [HA, VA, VB] kN:', r['reac_eq']/1e3)
print('Reações (sistema) [HA, VA, VB] kN:', r['reac']/1e3)
print(f"{'Barra':5s}{'N (kN)':>10s}{'σ (MPa)':>10s}{'ΔL (mm)':>10s}  Estado")
for j, nm in enumerate(nomes_barras):
    N, s, dl = r['N'][j], r['sigma'][j], r['dL'][j]
    tipo = 'nula' if N == 0 else ('tração (alonga)' if N > 0 else 'compressão (encurta)')
    print(f"{nm:5s}{N/1e3:10.3f}{s/1e6:10.2f}{dl*1e3:10.4f}  {tipo}")
desenha(titulo='Treliça'); plt.show()

# ---------- (c) variação de θ ----------
thetas = np.arange(0, 90 + 1e-9, 5)
dLs, uC = [], []
for th in thetas:
    r = analisa(th)
    dLs.append(r['dL'])
    uC.append(deslocamentos(r['dL'], r['e'])[iC])
dLs, uC = np.array(dLs), np.array(uC)

for j, nm in enumerate(nomes_barras):
    plt.plot(thetas, dLs[:, j]*1e3, 'o-', label=nm)
plt.xlabel('θ (°)'); plt.ylabel('ΔL (mm)'); plt.grid(); plt.legend(); plt.show()

# ---------- (d) deslocamentos do nó C ----------
ures = np.hypot(uC[:, 0], uC[:, 1])
plt.plot(thetas, uC[:, 0]*1e3, 'o-', label='uCx'); plt.plot(thetas, uC[:, 1]*1e3, 's-', label='uCy')
plt.plot(thetas, ures*1e3, 'k^-', label='uC (resultante)')
plt.xlabel('θ (°)'); plt.ylabel('deslocamento do nó C (mm)'); plt.grid(); plt.legend(); plt.show()

k = ures.argmax()
print(f'Maior deslocamento resultante: θ = {thetas[k]:.0f}°, uC = {ures[k]*1e3:.4f} mm')
r = analisa(thetas[k]); un = deslocamentos(r['dL'], r['e'])
fator = 0.15*2.0/ures[k]                       # deslocamento ampliado ≈ 15% do lado da treliça
desenha(un, fator, f'θ = {thetas[k]:.0f}°  (fator de ampliação = {fator:.0f})'); plt.show()
print('Deslocamentos dos nós (mm):'); print(np.round(un*1e3, 4))
