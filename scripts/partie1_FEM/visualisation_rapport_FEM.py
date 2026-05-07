# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Visualisation & Rapport FEM
#           Visualisierung & FEM-Bericht
# Semaine 4 / Woche 4
# ============================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from scipy.linalg import solve
from fpdf import FPDF
from datetime import datetime

# ============================================
# PARTIE 1 — Recalcul FEM complet
# TEIL 1   — Vollständige FEM-Neuberechnung
# ============================================

# Paramètres / Parameter
E = 210000
b = 100
h = 200
I = (b * h**3) / 12
L = 5000
n_elements = 20
n_noeuds = n_elements + 1
F_ponctuelle = 10000
q = 5
le = L / n_elements

def matrice_rigidite_element(E, I, le):
    k = (E * I / le**3) * np.array([
        [ 12,      6*le,   -12,      6*le],
        [ 6*le,  4*le**2,  -6*le,  2*le**2],
        [-12,     -6*le,    12,     -6*le],
        [ 6*le,  2*le**2,  -6*le,  4*le**2]
    ])
    return k

def assembler_matrice_globale(n_noeuds, n_elements, E, I, le):
    n_dof = 2 * n_noeuds
    K_global = np.zeros((n_dof, n_dof))
    for e in range(n_elements):
        k_e = matrice_rigidite_element(E, I, le)
        dof = [2*e, 2*e+1, 2*e+2, 2*e+3]
        for i in range(4):
            for j in range(4):
                K_global[dof[i], dof[j]] += k_e[i, j]
    return K_global

def vecteur_forces(n_noeuds, n_elements, le, q, F_ponctuelle):
    n_dof = 2 * n_noeuds
    F = np.zeros(n_dof)
    for e in range(n_elements):
        dof = [2*e, 2*e+1, 2*e+2, 2*e+3]
        F[dof[0]] += -q * le / 2
        F[dof[1]] += -q * le**2 / 12
        F[dof[2]] += -q * le / 2
        F[dof[3]] +=  q * le**2 / 12
    noeud_centre = n_noeuds // 2
    F[2 * noeud_centre] += -F_ponctuelle
    return F

def appliquer_conditions_limites(K, F, n_noeuds):
    K_mod = K.copy()
    F_mod = F.copy()
    dof_bloques = [0, 2*(n_noeuds-1)]
    for dof in dof_bloques:
        K_mod[dof, :] = 0
        K_mod[:, dof] = 0
        K_mod[dof, dof] = 1
        F_mod[dof] = 0
    return K_mod, F_mod

# Calcul FEM
K = assembler_matrice_globale(n_noeuds, n_elements, E, I, le)
F_vec = vecteur_forces(n_noeuds, n_elements, le, q, F_ponctuelle)
K_mod, F_mod = appliquer_conditions_limites(K, F_vec, n_noeuds)
u = solve(K_mod, F_mod)

positions    = np.linspace(0, L, n_noeuds)
deplacements = u[0::2]
rotations    = u[1::2]

# Contraintes par élément
contraintes = []
for e in range(n_elements):
    x_e = positions[e] + le/2
    M_e = abs((q * x_e / 2) * (L - x_e))
    sigma_e = M_e * (h/2) / I
    contraintes.append(sigma_e)

contraintes  = np.array(contraintes)
sigma_max    = np.max(contraintes)
v_max        = np.min(deplacements)

print("=" * 60)
print("📊 RÉSULTATS FEM / FEM-ERGEBNISSE")
print("=" * 60)
print(f"Déflexion maximale    : {abs(v_max):.4f} mm")
print(f"Contrainte maximale σ : {sigma_max:.2f} N/mm²")
print(f"Limite élastique acier: 355 N/mm² (S355)")
print(f"Coefficient sécurité  : {355/sigma_max:.2f}")

# ============================================
# PARTIE 2 — Dashboard visuel professionnel
# TEIL 2   — Professionelles visuelles Dashboard
# ============================================

fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "Rapport FEM — Analyse structurelle de la poutre\n"
    "FEM-Bericht — Strukturanalyse des Trägers",
    fontsize=14, fontweight="bold"
)

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

# --- Graphique 1 : Déformée ---
ax1 = fig.add_subplot(gs[0, :])
scale = 50
y_poutre   = np.zeros(n_noeuds)
y_deformee = deplacements * scale

ax1.fill_between(positions, y_poutre - h/2,
                 y_poutre + h/2,
                 color="steelblue", alpha=0.3,
                 label="Poutre initiale")
ax1.fill_between(positions,
                 y_deformee - h/2,
                 y_deformee + h/2,
                 color="red", alpha=0.4,
                 label=f"Déformée (×{scale})")
ax1.axhline(y=0, color="black", linewidth=0.5, linestyle="--")
ax1.set_title("Déformée de la poutre / Verformte Trägerform")
ax1.set_xlabel("Position x (mm)")
ax1.set_ylabel("Déplacement (mm)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Graphique 2 : Contraintes ---
ax2 = fig.add_subplot(gs[1, 0])
x_centres = np.linspace(le/2, L-le/2, n_elements)

cmap = LinearSegmentedColormap.from_list(
    "contraintes", ["green", "yellow", "red"]
)
colors = cmap(contraintes / sigma_max)

bars = ax2.bar(x_centres, contraintes,
               width=le*0.8, color=colors, edgecolor="black",
               linewidth=0.3)
ax2.axhline(y=355, color="red", linestyle="--",
            linewidth=2, label="Limite élastique S355")
ax2.axhline(y=sigma_max, color="orange", linestyle="--",
            linewidth=1.5, label=f"σmax = {sigma_max:.1f} N/mm²")
ax2.set_title("Contraintes normales / Normalspannungen σ(x)")
ax2.set_xlabel("Position x (mm)")
ax2.set_ylabel("Contrainte σ (N/mm²)")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap,
     norm=plt.Normalize(0, sigma_max))
plt.colorbar(sm, ax=ax2, label="σ (N/mm²)")

# --- Graphique 3 : Déflexion ---
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(positions, deplacements,
         "b-o", linewidth=2, markersize=5,
         label="FEM (20 éléments)")
ax3.axhline(y=0, color="black", linewidth=0.8)
ax3.axhline(y=-L/300, color="red", linestyle="--",
            linewidth=1.5,
            label=f"Limite Eurocode L/300 = {L/300:.1f} mm")
ax3.fill_between(positions, deplacements, 0,
                 color="blue", alpha=0.15)
ax3.set_title("Déflexion / Durchbiegung v(x)")
ax3.set_xlabel("Position x (mm)")
ax3.set_ylabel("Déflexion v (mm)")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# --- Graphique 4 : Heatmap contraintes ---
ax4 = fig.add_subplot(gs[2, 0])
hauteur_pts = np.linspace(-h/2, h/2, 20)
contrainte_2D = np.outer(
    np.abs(hauteur_pts) / (h/2), contraintes
)
im = ax4.imshow(contrainte_2D,
                aspect="auto", cmap="RdYlGn_r",
                extent=[0, L, -h/2, h/2])
ax4.set_title("Carte des contraintes / Spannungskarte")
ax4.set_xlabel("Position x (mm)")
ax4.set_ylabel("Hauteur (mm)")
plt.colorbar(im, ax=ax4, label="σ (N/mm²)")

# --- Graphique 5 : Résumé KPI ---
ax5 = fig.add_subplot(gs[2, 1])
ax5.axis("off")

kpis = [
    ["Paramètre / Parameter", "Valeur / Wert", "Statut"],
    ["Déflexion max", f"{abs(v_max):.2f} mm",
     "✅ OK" if abs(v_max) < L/300 else "❌ NOK"],
    ["Limite Eurocode", f"{L/300:.1f} mm", "L/300"],
    ["Contrainte max σ", f"{sigma_max:.1f} N/mm²",
     "✅ OK" if sigma_max < 355 else "❌ NOK"],
    ["Limite élastique", "355 N/mm²", "S355"],
    ["Coeff. sécurité", f"{355/sigma_max:.2f}", "✅ > 1.0"],
    ["Nb éléments FEM", f"{n_elements}", "20"],
]

table = ax5.table(
    cellText=kpis[1:],
    colLabels=kpis[0],
    cellLoc="center",
    loc="center",
    bbox=[0, 0, 1, 1]
)
table.auto_set_font_size(False)
table.set_fontsize(9)

# Couleurs du tableau
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor("#1E50A0")
        cell.set_text_props(color="white", fontweight="bold")
    elif row % 2 == 0:
        cell.set_facecolor("#E8F0FF")
    else:
        cell.set_facecolor("white")

ax5.set_title("Tableau de bord KPI / KPI-Dashboard",
              fontweight="bold")

# Sauvegarde dashboard
chemin_dashboard = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\outputs\graphiques\dashboard_FEM.png"
)
plt.savefig(chemin_dashboard, dpi=150, bbox_inches="tight")
plt.show()
print("✅ Dashboard FEM sauvegardé !")

# ============================================
# PARTIE 3 — Rapport PDF bilingue
# TEIL 3   — Zweisprachiger PDF-Bericht
# ============================================

class RapportFEM(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 13)
        self.set_fill_color(30, 80, 160)
        self.set_text_color(255, 255, 255)
        self.cell(0, 11,
          "RAPPORT FEM - ANALYSE STRUCTURELLE / "
          "FEM-BERICHT - STRUKTURANALYSE",
                  align="C", fill=True,
                  new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10,
              f"Page {self.page_no()} | "
              f"Julnior Mbouguen Nzali | "
              f"Ingenieur Maschinenbau",
              align="C")

pdf = RapportFEM()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()

# Titre
pdf.set_font("Helvetica", "B", 18)
pdf.set_text_color(30, 80, 160)
pdf.ln(5)
pdf.cell(0, 12,
         "Analyse FEM d'une Poutre en Acier",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 12)
pdf.set_text_color(100, 100, 100)
pdf.cell(0, 8,
         "FEM-Analyse eines Stahlträgers",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 10)
pdf.cell(0, 7,
         f"Rapport généré le : "
         f"{datetime.now().strftime('%d/%m/%Y à %H:%M')}",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.ln(8)

# Section 1 — Paramètres
pdf.set_font("Helvetica", "B", 13)
pdf.set_text_color(30, 80, 160)
pdf.set_fill_color(230, 240, 255)
pdf.cell(0, 9,
         "1. Paramètres / Parameter",
         fill=True, new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)

params = [
    ["Paramètre / Parameter", "Valeur / Wert", "Unité / Einheit"],
    ["Module de Young / Elastizitätsmodul E", "210 000", "N/mm²"],
    ["Largeur section / Breite b", "100", "mm"],
    ["Hauteur section / Höhe h", "200", "mm"],
    ["Longueur poutre / Trägerlänge L", "5 000", "mm"],
    ["Force ponctuelle / Einzellast F", "10 000", "N"],
    ["Charge répartie / Streckenlast q", "5", "N/mm"],
    ["Nombre éléments FEM / Anzahl Elemente", "20", "-"],
]

largeurs = [90, 50, 50]
pdf.set_font("Helvetica", "B", 10)
pdf.set_fill_color(30, 80, 160)
pdf.set_text_color(255, 255, 255)
for entete, larg in zip(params[0], largeurs):
    pdf.cell(larg, 8, entete, border=1, fill=True, align="C")
pdf.ln()

pdf.set_font("Helvetica", "", 9)
for i, ligne in enumerate(params[1:]):
    pdf.set_fill_color(245, 248, 255) if i%2==0 \
        else pdf.set_fill_color(255, 255, 255)
    pdf.set_text_color(0, 0, 0)
    for valeur, larg in zip(ligne, largeurs):
        pdf.cell(larg, 7, valeur, border=1,
                 fill=True, align="C")
    pdf.ln()

pdf.ln(8)

# Section 2 — Résultats
pdf.set_font("Helvetica", "B", 13)
pdf.set_text_color(30, 80, 160)
pdf.set_fill_color(230, 240, 255)
pdf.cell(0, 9,
         "2. Résultats / Ergebnisse",
         fill=True, new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)

resultats = [
    ["Resultat / Ergebnis",
     "Valeur / Wert",
     "Limite / Grenzwert",
     "Statut"],
    ["Deflexion max / Max. Durchbiegung",
     f"{abs(v_max):.2f} mm",
     f"{L/300:.1f} mm (L/300)",
     "OK" if abs(v_max) < L/300 else "NOK"],
    ["Contrainte max / Max. Spannung",
     f"{sigma_max:.1f} N/mm2",
     "355 N/mm2 (S355)",
     "OK" if sigma_max < 355 else "NOK"],
    ["Coeff. securite / Sicherheitskoeff.",
     f"{355/sigma_max:.2f}",
     "> 1.0",
     "OK" if 355/sigma_max > 1.0 else "NOK"],
]

largeurs2 = [70, 40, 45, 35]
pdf.set_font("Helvetica", "B", 9)
pdf.set_fill_color(30, 80, 160)
pdf.set_text_color(255, 255, 255)
for entete, larg in zip(resultats[0], largeurs2):
    pdf.cell(larg, 8, entete, border=1, fill=True, align="C")
pdf.ln()

pdf.set_font("Helvetica", "", 9)
for i, ligne in enumerate(resultats[1:]):
    pdf.set_fill_color(245, 248, 255) if i%2==0 \
        else pdf.set_fill_color(255, 255, 255)
    pdf.set_text_color(0, 0, 0)
    for valeur, larg in zip(ligne, largeurs2):
        pdf.cell(larg, 7, valeur, border=1,
                 fill=True, align="C")
    pdf.ln()

pdf.ln(8)

# Section 3 — Dashboard
pdf.set_font("Helvetica", "B", 13)
pdf.set_text_color(30, 80, 160)
pdf.set_fill_color(230, 240, 255)
pdf.cell(0, 9,
         "3. Visualisations / Visualisierungen",
         fill=True, new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)

try:
    pdf.image(chemin_dashboard, w=180)
except Exception:
    pdf.cell(0, 7, "[Dashboard non disponible]",
             new_x="LMARGIN", new_y="NEXT")

pdf.ln(5)

# Section 4 — Conclusion
pdf.add_page()
pdf.set_font("Helvetica", "B", 13)
pdf.set_text_color(30, 80, 160)
pdf.set_fill_color(230, 240, 255)
pdf.cell(0, 9,
         "4. Conclusion / Schlussfolgerung",
         fill=True, new_x="LMARGIN", new_y="NEXT")
pdf.ln(3)

pdf.set_font("Helvetica", "", 10)
pdf.set_text_color(0, 0, 0)
conclusion = (
    f"L'analyse par elements finis de la poutre en acier S355 "
    f"(L={L} mm, b x h={b} x {h} mm) soumise a une charge repartie "
    f"q={q} N/mm et une force ponctuelle F={F_ponctuelle} N au centre "
    f"a ete realisee avec {n_elements} elements.\n\n"
    f"Die Finite-Elemente-Analyse des S355-Stahltraegers "
    f"(L={L} mm, b x h={b} x {h} mm) unter einer Streckenlast "
    f"q={q} N/mm und einer Einzellast F={F_ponctuelle} N in der Mitte "
    f"wurde mit {n_elements} Elementen durchgefuehrt.\n\n"
    f"Resultats principaux / Hauptergebnisse :\n"
    f"  - Deflexion max : {abs(v_max):.2f} mm "
    f"< L/300 = {L/300:.1f} mm -> OK\n"
    f"  - Contrainte max : {sigma_max:.1f} N/mm2 "
    f"< 355 N/mm2 -> OK\n"
    f"  - Coefficient de securite : {355/sigma_max:.2f} > 1.0 -> OK\n\n"
    f"Conclusion : La poutre satisfait aux exigences de l'Eurocode.\n"
    f"Schlussfolgerung : Der Traeger erfuellt die Eurocode-Anforderungen."
)
pdf.multi_cell(0, 6, conclusion)

# Sauvegarde PDF
chemin_pdf = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\outputs\rapports\rapport_FEM.pdf"
)
pdf.output(chemin_pdf)
print(f"\n✅ Rapport PDF sauvegardé !")
print(f"📁 {chemin_pdf}")
print(f"\n🎉 Semaine 4 terminée ! / Woche 4 abgeschlossen!")