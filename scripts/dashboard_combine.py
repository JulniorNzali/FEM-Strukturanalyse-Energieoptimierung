# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Dashboard combiné FEM + Energie
#           Kombiniertes Dashboard FEM + Energie
# Semaine 7 / Woche 7
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from scipy.linalg import solve
from datetime import datetime

# ============================================
# PARTIE 1 — Recalcul FEM
# TEIL 1   — FEM-Neuberechnung
# ============================================

E = 210000; b = 100; h = 200
I = (b * h**3) / 12
L = 5000; n_elements = 20
n_noeuds = n_elements + 1
F_ponctuelle = 10000; q = 5
le = L / n_elements

def matrice_rigidite(E, I, le):
    return (E * I / le**3) * np.array([
        [ 12,      6*le,   -12,      6*le],
        [ 6*le,  4*le**2,  -6*le,  2*le**2],
        [-12,     -6*le,    12,     -6*le],
        [ 6*le,  2*le**2,  -6*le,  4*le**2]
    ])

def assembler_K(n_noeuds, n_elements, E, I, le):
    n_dof = 2 * n_noeuds
    K = np.zeros((n_dof, n_dof))
    for e in range(n_elements):
        k_e = matrice_rigidite(E, I, le)
        dof = [2*e, 2*e+1, 2*e+2, 2*e+3]
        for i in range(4):
            for j in range(4):
                K[dof[i], dof[j]] += k_e[i, j]
    return K

def assembler_F(n_noeuds, n_elements, le, q, F_p):
    n_dof = 2 * n_noeuds
    F = np.zeros(n_dof)
    for e in range(n_elements):
        dof = [2*e, 2*e+1, 2*e+2, 2*e+3]
        F[dof[0]] += -q * le / 2
        F[dof[1]] += -q * le**2 / 12
        F[dof[2]] += -q * le / 2
        F[dof[3]] +=  q * le**2 / 12
    F[2 * (n_noeuds // 2)] += -F_p
    return F

def appliquer_CL(K, F, n_noeuds):
    K_m = K.copy(); F_m = F.copy()
    for dof in [0, 2*(n_noeuds-1)]:
        K_m[dof, :] = 0; K_m[:, dof] = 0
        K_m[dof, dof] = 1; F_m[dof] = 0
    return K_m, F_m

K  = assembler_K(n_noeuds, n_elements, E, I, le)
Fv = assembler_F(n_noeuds, n_elements, le, q, F_ponctuelle)
Km, Fm = appliquer_CL(K, Fv, n_noeuds)
u  = solve(Km, Fm)

positions    = np.linspace(0, L, n_noeuds)
deplacements = u[0::2]
v_max        = abs(np.min(deplacements))

contraintes = []
for e in range(n_elements):
    x_e   = positions[e] + le/2
    M_e   = abs((q * x_e / 2) * (L - x_e))
    sigma = M_e * (h/2) / I
    contraintes.append(sigma)
contraintes = np.array(contraintes)
sigma_max   = np.max(contraintes)
coeff_sec   = 355 / sigma_max

print("✅ FEM recalcule !")

# ============================================
# PARTIE 2 — Chargement données énergie
# TEIL 2   — Energiedaten laden
# ============================================

chemin_csv = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\data\energie.csv"
)
df = pd.read_csv(chemin_csv)
df["date_heure"] = pd.to_datetime(df["date_heure"])
df["heure"]        = df["date_heure"].dt.hour
df["jour_semaine"] = df["date_heure"].dt.dayofweek
df["est_weekend"]  = df["jour_semaine"] >= 5
df["est_HP"]       = (
    ~df["est_weekend"] & df["heure"].between(8, 20)
)

MACHINES = [
    "Presse_hydraulique", "Tour_CNC",
    "Robot_soudure", "Compresseur_air",
    "Systeme_ventilation"
]
TARIF_HP = 0.18; TARIF_HC = 0.10; TARIF_WE = 0.08

df["cout"] = df.apply(
    lambda r: r["puissance_totale_kW"] * (
        TARIF_WE if r["est_weekend"]
        else TARIF_HP if r["est_HP"]
        else TARIF_HC
    ), axis=1
)

cout_total    = df["cout"].sum()
conso_totale  = df["puissance_totale_kW"].sum()
pic_puissance = df["puissance_totale_kW"].max()
conso_presse  = df["Presse_hydraulique"].sum()
eco_potentielle = cout_total * 0.167

print("✅ Donnees energie chargees !")

# ============================================
# PARTIE 3 — Dashboard professionnel
# TEIL 3   — Professionelles Dashboard
# ============================================

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor("#F0F4F8")

# Titre principal
fig.text(
    0.5, 0.97,
    "TABLEAU DE BORD INGENIEUR / INGENIEUR-DASHBOARD",
    ha="center", va="top",
    fontsize=18, fontweight="bold", color="#1E3A5F"
)
fig.text(
    0.5, 0.945,
    "Strukturanalyse & Energieoptimierung | "
    f"Julnior MBOUGUEN NZALI | "
    f"{datetime.now().strftime('%d/%m/%Y')}",
    ha="center", va="top",
    fontsize=11, color="#5A7A9F"
)

gs = gridspec.GridSpec(
    4, 4, figure=fig,
    hspace=0.55, wspace=0.4,
    top=0.92, bottom=0.06,
    left=0.06, right=0.97
)

# ============================================
# LIGNE 1 : KPI Cards
# ============================================

kpis = [
    {
        "titre"  : "Deflexion max",
        "untertitel": "Maximale Durchbiegung",
        "valeur" : f"{v_max:.2f} mm",
        "limite" : f"Limite: {L/300:.1f} mm",
        "ok"     : v_max < L/300,
        "couleur": "#2ECC71" if v_max < L/300 else "#E74C3C"
    },
    {
        "titre"  : "Contrainte max σ",
        "untertitel": "Maximale Spannung",
        "valeur" : f"{sigma_max:.1f} N/mm²",
        "limite" : "Limite: 355 N/mm²",
        "ok"     : sigma_max < 355,
        "couleur": "#2ECC71" if sigma_max < 355 else "#E74C3C"
    },
    {
        "titre"  : "Coeff. securite",
        "untertitel": "Sicherheitskoeffizient",
        "valeur" : f"{coeff_sec:.1f}",
        "limite" : "Limite: > 1.0",
        "ok"     : coeff_sec > 1.0,
        "couleur": "#2ECC71" if coeff_sec > 1.0 else "#E74C3C"
    },
    {
        "titre"  : "Cout energetique",
        "untertitel": "Energiekosten",
        "valeur" : f"{cout_total:.0f} EUR",
        "limite" : f"30 jours",
        "ok"     : True,
        "couleur": "#3498DB"
    },
    {
        "titre"  : "Consommation",
        "untertitel": "Gesamtverbrauch",
        "valeur" : f"{conso_totale:.0f} kWh",
        "limite" : "30 jours",
        "ok"     : True,
        "couleur": "#9B59B6"
    },
    {
        "titre"  : "Economie possible",
        "untertitel": "Einsparpotenzial",
        "valeur" : f"{eco_potentielle:.0f} EUR",
        "limite" : "-16.7% du cout",
        "ok"     : True,
        "couleur": "#F39C12"
    },
]

for i, kpi in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i % 4] if i < 4
                         else gs[1, i % 4])
    ax.set_facecolor(kpi["couleur"])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")

    statut = "OK" if kpi["ok"] else "NOK"
    ax.text(0.5, 0.82, kpi["titre"],
            ha="center", va="center",
            fontsize=9, fontweight="bold",
            color="white")
    ax.text(0.5, 0.62, kpi["untertitel"],
            ha="center", va="center",
            fontsize=7, color="white",
            alpha=0.85)
    ax.text(0.5, 0.38, kpi["valeur"],
            ha="center", va="center",
            fontsize=13, fontweight="bold",
            color="white")
    ax.text(0.5, 0.15, kpi["limite"],
            ha="center", va="center",
            fontsize=8, color="white",
            alpha=0.85)

    rect = FancyBboxPatch(
        (0, 0), 1, 1,
        boxstyle="round,pad=0.02",
        linewidth=2, edgecolor="white",
        facecolor=kpi["couleur"]
    )
    ax.add_patch(rect)

# ============================================
# LIGNE 2 : Graphiques FEM
# ============================================

# --- FEM : Déformée ---
ax_fem1 = fig.add_subplot(gs[2, :2])
ax_fem1.set_facecolor("#FAFAFA")
scale = 50
ax_fem1.fill_between(
    positions,
    np.zeros(n_noeuds) - h/2,
    np.zeros(n_noeuds) + h/2,
    color="steelblue", alpha=0.3,
    label="Poutre initiale"
)
ax_fem1.fill_between(
    positions,
    deplacements * scale - h/2,
    deplacements * scale + h/2,
    color="#E74C3C", alpha=0.5,
    label=f"Deformee x{scale}"
)
ax_fem1.set_title(
    "FEM - Deformee / Verformung",
    fontweight="bold", color="#1E3A5F"
)
ax_fem1.set_xlabel("Position x (mm)")
ax_fem1.set_ylabel("Deplacement (mm)")
ax_fem1.legend(fontsize=8)
ax_fem1.grid(True, alpha=0.3)

# --- FEM : Contraintes ---
ax_fem2 = fig.add_subplot(gs[2, 2:])
ax_fem2.set_facecolor("#FAFAFA")
x_centres = np.linspace(le/2, L-le/2, n_elements)
colors_c   = plt.cm.RdYlGn_r(contraintes / 355)
ax_fem2.bar(
    x_centres, contraintes,
    width=le*0.8, color=colors_c,
    edgecolor="black", linewidth=0.3
)
ax_fem2.axhline(
    y=355, color="red",
    linestyle="--", linewidth=2,
    label="Limite S355"
)
ax_fem2.axhline(
    y=sigma_max, color="orange",
    linestyle="--", linewidth=1.5,
    label=f"sigma max = {sigma_max:.1f}"
)
ax_fem2.set_title(
    "FEM - Contraintes / Spannungen",
    fontweight="bold", color="#1E3A5F"
)
ax_fem2.set_xlabel("Position x (mm)")
ax_fem2.set_ylabel("Contrainte (N/mm²)")
ax_fem2.legend(fontsize=8)
ax_fem2.grid(True, alpha=0.3)

# ============================================
# LIGNE 3 : Graphiques Energie
# ============================================

# --- Energie : Consommation 30 jours ---
ax_e1 = fig.add_subplot(gs[3, :2])
ax_e1.set_facecolor("#FAFAFA")
ax_e1.plot(
    range(len(df)),
    df["puissance_totale_kW"],
    color="steelblue", linewidth=0.5,
    alpha=0.7
)
ax_e1.axhline(
    y=df["puissance_totale_kW"].mean(),
    color="red", linestyle="--",
    linewidth=1.5,
    label=f"Moyenne: "
          f"{df['puissance_totale_kW'].mean():.1f} kW"
)
for j in range(30):
    if j % 7 >= 5:
        ax_e1.axvspan(
            j*24, (j+1)*24,
            alpha=0.1, color="gray"
        )
ax_e1.set_title(
    "Energie - Consommation 30 jours / "
    "Verbrauch 30 Tage",
    fontweight="bold", color="#1E3A5F"
)
ax_e1.set_xlabel("Heure / Stunde")
ax_e1.set_ylabel("Puissance (kW)")
ax_e1.legend(fontsize=8)
ax_e1.grid(True, alpha=0.3)

# --- Energie : Optimisation ---
ax_e2 = fig.add_subplot(gs[3, 2:])
ax_e2.set_facecolor("#FAFAFA")

categories = [
    "Cout\nactuel",
    "Decalage\nHC",
    "Opt.\nPresse",
    "Veille\nnuit",
    "Cout\noptimise"
]
valeurs = [
    cout_total,
    cout_total - cout_total*0.065,
    cout_total - cout_total*0.065 - cout_total*0.093,
    cout_total - cout_total*0.065
    - cout_total*0.093 - cout_total*0.006,
    cout_total - eco_potentielle
]
colors_opt = [
    "#E74C3C", "#F39C12", "#F39C12",
    "#F39C12", "#2ECC71"
]
bars = ax_e2.bar(
    categories, valeurs,
    color=colors_opt,
    edgecolor="black", linewidth=0.5
)
for bar, val in zip(bars, valeurs):
    ax_e2.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 30,
        f"{val:.0f}",
        ha="center", va="bottom",
        fontsize=8, fontweight="bold"
    )
ax_e2.set_title(
    "Energie - Chemin d'optimisation / "
    "Optimierungspfad",
    fontweight="bold", color="#1E3A5F"
)
ax_e2.set_ylabel("Cout (EUR)")
ax_e2.grid(True, alpha=0.3, axis="y")

# Sauvegarde
chemin = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\outputs\graphiques\dashboard_combine.png"
)
plt.savefig(chemin, dpi=150,
            bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.show()
print("✅ Dashboard combine sauvegarde !")
print(
    "\n🎉 Semaine 7 terminee ! / Woche 7 abgeschlossen!"
)