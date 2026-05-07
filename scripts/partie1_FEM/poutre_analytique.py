# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Modélisation analytique de la poutre
#           Analytische Trägermodellierung
# Semaine 2 / Woche 2
# ============================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ============================================
# PARTIE 1 — Paramètres de la poutre
# TEIL 1   — Trägerparameter
# ============================================

# Propriétés matériaux / Materialeigenschaften
E = 210000      # Module de Young acier / Elastizitätsmodul Stahl (N/mm²)
b = 100         # Largeur section / Breite (mm)
h = 200         # Hauteur section / Höhe (mm)
I = (b * h**3) / 12   # Moment d'inertie / Flächenträgheitsmoment (mm⁴)

# Géométrie / Geometrie
L = 5000        # Longueur poutre / Trägerlänge (mm)

# Chargement / Belastung
F = 10000       # Force ponctuelle au centre / Einzellast Mitte (N)
q = 5           # Charge répartie / Streckenlast (N/mm)

print("=" * 60)
print("📐 PARAMÈTRES DE LA POUTRE / TRÄGERPARAMETER")
print("=" * 60)
print(f"Module de Young E    : {E} N/mm²")
print(f"Section (b × h)      : {b} × {h} mm")
print(f"Moment d'inertie I   : {I:.2f} mm⁴")
print(f"Longueur L           : {L} mm")
print(f"Force ponctuelle F   : {F} N")
print(f"Charge répartie q    : {q} N/mm")

# ============================================
# PARTIE 2 — Calcul analytique
# TEIL 2   — Analytische Berechnung
# ============================================

# Discrétisation / Diskretisierung
n = 1000
x = np.linspace(0, L, n)   # Points le long de la poutre

# --- Réactions d'appui / Auflagerreaktionen ---
# Poutre simplement appuyée / Einfach gelagerter Träger
# Charge répartie + Force ponctuelle au centre

RA = (q * L / 2) + (F / 2)   # Réaction appui gauche
RB = (q * L / 2) + (F / 2)   # Réaction appui droit

print(f"\n--- Réactions d'appui / Auflagerreaktionen ---")
print(f"RA = {RA:.2f} N")
print(f"RB = {RB:.2f} N")

# --- Effort tranchant / Querkraft ---
def effort_tranchant(x, L, q, F, RA):
    """
    Calcule l'effort tranchant en tout point x.
    Berechnet die Querkraft an jedem Punkt x.
    """
    T = np.zeros_like(x)
    for i, xi in enumerate(x):
        T[i] = RA - q * xi
        if xi >= L / 2:
            T[i] -= F
    return T

# --- Moment fléchissant / Biegemoment ---
def moment_flechissant(x, L, q, F, RA):
    """
    Calcule le moment fléchissant en tout point x.
    Berechnet das Biegemoment an jedem Punkt x.
    """
    M = np.zeros_like(x)
    for i, xi in enumerate(x):
        M[i] = RA * xi - (q * xi**2) / 2
        if xi >= L / 2:
            M[i] -= F * (xi - L / 2)
    return M

# --- Déflexion / Durchbiegung ---
def deflexion(x, L, E, I, q, F, RA):
    """
    Calcule la déflexion en tout point x (formule analytique).
    Poutre simplement appuyée / Einfach gelagerter Träger
    """
    v = np.zeros_like(x)
    for i, xi in enumerate(x):
        
        # Contribution charge répartie / Streckenlast
        v_q = (q * xi / (24 * E * I)) * (L**3 - 2 * L * xi**2 + xi**3)
        
        # Contribution force ponctuelle / Einzellast au centre
        if xi <= L / 2:
            v_F = (F * xi / (48 * E * I)) * (3 * L**2 - 4 * xi**2)
        else:
            v_F = (F * (L - xi) / (48 * E * I)) * (3 * L**2 - 4 * (L - xi)**2)
        
        v[i] = -(v_q + v_F)  # négatif car déflexion vers le bas
    
    return v

# Calcul des résultats
T = effort_tranchant(x, L, q, F, RA)
M = moment_flechissant(x, L, q, F, RA)
v = deflexion(x, L, E, I, q, F, RA)

# Valeurs maximales
T_max = np.max(np.abs(T))
M_max = np.max(np.abs(M))
v_max = np.max(np.abs(v))

# Contrainte maximale / Maximale Spannung
sigma_max = (M_max * h / 2) / I

print(f"\n--- Résultats / Ergebnisse ---")
print(f"Effort tranchant max  : {T_max:.2f} N")
print(f"Moment fléchissant max: {M_max:.2f} N·mm")
print(f"Déflexion maximale    : {v_max:.4f} mm")
print(f"Contrainte maximale σ : {sigma_max:.2f} N/mm²")

# ============================================
# PARTIE 3 — Visualisation
# TEIL 3   — Visualisierung
# ============================================

fig = plt.figure(figsize=(14, 10))
fig.suptitle("Analyse analytique de la poutre / Analytische Trägeranalyse",
             fontsize=14, fontweight="bold")

gs = gridspec.GridSpec(2, 2, figure=fig)

# --- Graphique 1 : Schéma de la poutre ---
ax1 = fig.add_subplot(gs[0, :])
ax1.set_xlim(-200, L + 200)
ax1.set_ylim(-300, 300)
ax1.set_title("Schéma de la poutre / Trägerschema")

# Poutre
ax1.fill_between([0, L], [-h/2, -h/2], [h/2, h/2],
                  color="steelblue", alpha=0.6, label="Poutre acier")
# Appuis
ax1.annotate("", xy=(0, -h/2), xytext=(0, -h/2 - 150),
             arrowprops=dict(arrowstyle="->", color="red", lw=2))
ax1.annotate("", xy=(L, -h/2), xytext=(L, -h/2 - 150),
             arrowprops=dict(arrowstyle="->", color="red", lw=2))
# Force
ax1.annotate("", xy=(L/2, h/2), xytext=(L/2, h/2 + 200),
             arrowprops=dict(arrowstyle="->", color="orange", lw=2))
ax1.text(L/2 + 50, h/2 + 150, f"F = {F} N", color="orange", fontsize=9)
ax1.text(0, -h/2 - 200, f"RA = {RA:.0f} N", color="red",
         fontsize=9, ha="center")
ax1.text(L, -h/2 - 200, f"RB = {RB:.0f} N", color="red",
         fontsize=9, ha="center")
ax1.set_xlabel("Position x (mm)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Graphique 2 : Effort tranchant ---
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(x, T / 1000, color="blue", linewidth=2)
ax2.axhline(y=0, color="black", linewidth=0.8)
ax2.fill_between(x, T / 1000, 0,
                  where=(T >= 0), color="blue", alpha=0.2)
ax2.fill_between(x, T / 1000, 0,
                  where=(T < 0), color="red", alpha=0.2)
ax2.set_title("Effort tranchant / Querkraft T(x)")
ax2.set_xlabel("Position x (mm)")
ax2.set_ylabel("T (kN)")
ax2.grid(True, alpha=0.3)

# --- Graphique 3 : Moment fléchissant ---
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(x, M / 1e6, color="green", linewidth=2)
ax3.axhline(y=0, color="black", linewidth=0.8)
ax3.fill_between(x, M / 1e6, 0, color="green", alpha=0.2)
ax3.set_title("Moment fléchissant / Biegemoment M(x)")
ax3.set_xlabel("Position x (mm)")
ax3.set_ylabel("M (kN·m)")
ax3.grid(True, alpha=0.3)
ax3.annotate(f"Mmax = {M_max/1e6:.2f} kN·m",
             xy=(L/2, M_max/1e6),
             xytext=(L/2 + 500, M_max/1e6 * 0.8),
             arrowprops=dict(arrowstyle="->", color="green"),
             fontsize=9, color="green")

plt.tight_layout()
chemin = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\graphiques\poutre_analytique.png"
plt.savefig(chemin, dpi=150)
plt.show()
print(f"\n✅ Graphique sauvegardé !")

# --- Graphique 4 : Déflexion ---
plt.figure(figsize=(12, 4))
plt.plot(x, v, color="orange", linewidth=2)
plt.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
plt.fill_between(x, v, 0, color="orange", alpha=0.2)
plt.title("Déflexion de la poutre / Durchbiegung des Trägers")
plt.xlabel("Position x (mm)")
plt.ylabel("Déflexion v (mm)")
plt.annotate(f"vmax = {v_max:.4f} mm",
             xy=(L/2, min(v)),
             xytext=(L/2 + 500, min(v) * 0.8),
             arrowprops=dict(arrowstyle="->", color="orange"),
             fontsize=10, color="orange")
plt.grid(True, alpha=0.3)
plt.tight_layout()
chemin2 = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\graphiques\deflexion.png"
plt.savefig(chemin2, dpi=150)
plt.show()
print(f"✅ Graphique déflexion sauvegardé !")
print(f"\n🎉 Semaine 2 terminée ! / Woche 2 abgeschlossen!")