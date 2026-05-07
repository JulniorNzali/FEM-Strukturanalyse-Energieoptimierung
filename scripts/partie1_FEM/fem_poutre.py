# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Méthode des Éléments Finis (FEM)
#           Finite-Elemente-Methode (FEM)
# Semaine 3 / Woche 3
# ============================================

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve

# ============================================
# PARTIE 1 — Paramètres
# TEIL 1   — Parameter
# ============================================

# Propriétés matériaux / Materialeigenschaften
E = 210000      # Module de Young / Elastizitätsmodul (N/mm²)
b = 100         # Largeur / Breite (mm)
h = 200         # Hauteur / Höhe (mm)
I = (b * h**3) / 12   # Moment d'inertie (mm⁴)

# Géométrie / Geometrie
L = 5000        # Longueur / Länge (mm)
n_elements = 10 # Nombre d'éléments / Anzahl Elemente
n_noeuds = n_elements + 1  # Nombre de nœuds / Anzahl Knoten

# Chargement / Belastung
F_ponctuelle = 10000   # Force au centre / Einzellast Mitte (N)
q = 5                  # Charge répartie / Streckenlast (N/mm)

# Longueur d'un élément / Elementlänge
le = L / n_elements

print("=" * 60)
print("🔧 FEM — MÉTHODE DES ÉLÉMENTS FINIS")
print("   FINITE-ELEMENTE-METHODE")
print("=" * 60)
print(f"Nombre d'éléments : {n_elements}")
print(f"Nombre de nœuds   : {n_noeuds}")
print(f"Longueur élément  : {le} mm")

# ============================================
# PARTIE 2 — Matrice de rigidité élémentaire
# TEIL 2   — Elementsteifigkeitsmatrix
# ============================================

def matrice_rigidite_element(E, I, le):
    """
    Calcule la matrice de rigidité d'un élément poutre.
    Berechnet die Elementsteifigkeitsmatrix eines Trägerelements.
    
    DOF par nœud : déplacement v et rotation θ
    DOF pro Knoten : Verschiebung v und Verdrehung θ
    """
    k = (E * I / le**3) * np.array([
        [ 12,    6*le,  -12,    6*le],
        [ 6*le,  4*le**2, -6*le,  2*le**2],
        [-12,   -6*le,   12,   -6*le],
        [ 6*le,  2*le**2, -6*le,  4*le**2]
    ])
    return k

# ============================================
# PARTIE 3 — Assemblage matrice globale
# TEIL 3   — Assemblierung der Globalmatrix
# ============================================

def assembler_matrice_globale(n_noeuds, n_elements, E, I, le):
    """
    Assemble la matrice de rigidité globale.
    Assembliert die globale Steifigkeitsmatrix.
    """
    # 2 DOF par nœud (v, θ) / 2 DOF pro Knoten
    n_dof = 2 * n_noeuds
    K_global = np.zeros((n_dof, n_dof))

    for e in range(n_elements):
        k_e = matrice_rigidite_element(E, I, le)
        
        # DOF de l'élément / Elementfreiheitsgrade
        dof = [2*e, 2*e+1, 2*e+2, 2*e+3]
        
        # Assemblage / Assemblierung
        for i in range(4):
            for j in range(4):
                K_global[dof[i], dof[j]] += k_e[i, j]
    
    return K_global

# ============================================
# PARTIE 4 — Vecteur des forces
# TEIL 4   — Kraftvektor
# ============================================

def vecteur_forces(n_noeuds, n_elements, le, q, F_ponctuelle, L):
    """
    Construit le vecteur des forces nodales.
    Erstellt den nodalen Kraftvektor.
    """
    n_dof = 2 * n_noeuds
    F = np.zeros(n_dof)
    
    # Charge répartie → forces nodales équivalentes
    # Streckenlast → äquivalente Knotenkräfte
    for e in range(n_elements):
        dof = [2*e, 2*e+1, 2*e+2, 2*e+3]
        # Forces équivalentes charge répartie
        F[dof[0]] += -q * le / 2
        F[dof[1]] += -q * le**2 / 12
        F[dof[2]] += -q * le / 2
        F[dof[3]] +=  q * le**2 / 12
    
    # Force ponctuelle au centre / Einzellast Mitte
    noeud_centre = n_noeuds // 2
    F[2 * noeud_centre] += -F_ponctuelle
    
    return F

# ============================================
# PARTIE 5 — Conditions aux limites
# TEIL 5   — Randbedingungen
# ============================================

def appliquer_conditions_limites(K, F, n_noeuds):
    """
    Applique les conditions aux limites (appuis simples).
    Wendet die Randbedingungen an (einfache Lagerung).
    Nœud 0 : v=0, Nœud N : v=0
    """
    K_mod = K.copy()
    F_mod = F.copy()
    
    # Blocage déplacement vertical nœud 0 (DOF 0)
    dof_bloques = [0, 2*(n_noeuds-1)]
    
    for dof in dof_bloques:
        K_mod[dof, :] = 0
        K_mod[:, dof] = 0
        K_mod[dof, dof] = 1
        F_mod[dof] = 0
    
    return K_mod, F_mod

# ============================================
# PARTIE 6 — Résolution et résultats
# TEIL 6   — Lösung und Ergebnisse
# ============================================

# Assemblage
K = assembler_matrice_globale(n_noeuds, n_elements, E, I, le)
F = vecteur_forces(n_noeuds, n_elements, le, q, F_ponctuelle, L)
K_mod, F_mod = appliquer_conditions_limites(K, F, n_noeuds)

# Résolution K·u = F / Lösung K·u = F
u = solve(K_mod, F_mod)

# Extraction des déplacements verticaux
# Extraktion der vertikalen Verschiebungen
positions = np.linspace(0, L, n_noeuds)
deplacements = u[0::2]   # DOF pairs = déplacements verticaux

print(f"\n--- Déplacements nodaux / Knotenverschiebungen ---")
for i, (pos, dep) in enumerate(zip(positions, deplacements)):
    print(f"Nœud {i+1:2d} (x={pos:6.0f} mm) : v = {dep:.4f} mm")

v_max_FEM = np.min(deplacements)
print(f"\n🎯 Déflexion max FEM      : {abs(v_max_FEM):.4f} mm")

# Comparaison avec solution analytique
v_max_analytique = 4.7665
erreur = abs(abs(v_max_FEM) - v_max_analytique) / v_max_analytique * 100
print(f"🎯 Déflexion max Analytique: {v_max_analytique:.4f} mm")
print(f"📊 Erreur relative         : {erreur:.2f}%")

# ============================================
# PARTIE 7 — Visualisation
# TEIL 7   — Visualisierung
# ============================================

# --- Solution analytique pour comparaison ---
x_anal = np.linspace(0, L, 1000)
v_anal = np.zeros_like(x_anal)
RA = (q * L / 2) + (F_ponctuelle / 2)

for i, xi in enumerate(x_anal):
    v_q = (q * xi / (24 * E * I)) * (L**3 - 2*L*xi**2 + xi**3)
    if xi <= L/2:
        v_F = (F_ponctuelle * xi / (48*E*I)) * (3*L**2 - 4*xi**2)
    else:
        v_F = (F_ponctuelle*(L-xi)/(48*E*I)) * (3*L**2 - 4*(L-xi)**2)
    v_anal[i] = -(v_q + v_F)

fig, axes = plt.subplots(2, 1, figsize=(12, 10))
fig.suptitle("FEM vs Solution Analytique / FEM vs. Analytische Lösung",
             fontsize=14, fontweight="bold")

# --- Graphique 1 : Comparaison déflexions ---
axes[0].plot(x_anal, v_anal, 
             color="orange", linewidth=2, 
             label="Solution analytique")
axes[0].plot(positions, deplacements, 
             "bo-", linewidth=2, markersize=8,
             label=f"FEM ({n_elements} éléments)")
axes[0].axhline(y=0, color="black", linewidth=0.8, linestyle="--")
axes[0].set_title("Comparaison déflexion / Durchbiegungsvergleich")
axes[0].set_xlabel("Position x (mm)")
axes[0].set_ylabel("Déflexion v (mm)")
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].annotate(f"FEM: {abs(v_max_FEM):.4f} mm",
                 xy=(L/2, v_max_FEM),
                 xytext=(L/2 + 400, v_max_FEM * 0.7),
                 arrowprops=dict(arrowstyle="->", color="blue"),
                 fontsize=10, color="blue")

# --- Graphique 2 : Convergence FEM ---
n_elements_list = [2, 4, 6, 8, 10, 15, 20]
erreurs = []

for n_el in n_elements_list:
    n_nd = n_el + 1
    l_e = L / n_el
    K_c = assembler_matrice_globale(n_nd, n_el, E, I, l_e)
    F_c = vecteur_forces(n_nd, n_el, l_e, q, F_ponctuelle, L)
    K_c, F_c = appliquer_conditions_limites(K_c, F_c, n_nd)
    u_c = solve(K_c, F_c)
    dep_c = u_c[0::2]
    v_max_c = np.min(dep_c)
    err = abs(abs(v_max_c) - v_max_analytique) / v_max_analytique * 100
    erreurs.append(err)

axes[1].plot(n_elements_list, erreurs, 
             "rs-", linewidth=2, markersize=8)
axes[1].set_title("Convergence FEM / FEM-Konvergenz")
axes[1].set_xlabel("Nombre d'éléments / Anzahl Elemente")
axes[1].set_ylabel("Erreur relative (%)")
axes[1].grid(True, alpha=0.3)
for n_el, err in zip(n_elements_list, erreurs):
    axes[1].annotate(f"{err:.2f}%",
                     xy=(n_el, err),
                     xytext=(n_el + 0.3, err + 0.1),
                     fontsize=8, color="red")

plt.tight_layout()
chemin = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\graphiques\fem_comparaison.png"
plt.savefig(chemin, dpi=150)
plt.show()
print(f"\n✅ Graphique FEM sauvegardé !")
print(f"🎉 Semaine 3 terminée ! / Woche 3 abgeschlossen!")