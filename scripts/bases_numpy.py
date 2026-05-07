# ============================================
# Rappel NumPy — Applications Maschinenbau
# NumPy-Wiederholung — Maschinenbau-Anwendungen
# ============================================

import numpy as np

# --- Vecteurs de forces ---
F1 = np.array([100, 0, 0])    # Force en x (N)
F2 = np.array([0, 200, 0])    # Force en y (N)
F3 = np.array([0, 0, 150])    # Force en z (N)

F_total = F1 + F2 + F3
print(f"Force totale : {F_total} N")
print(f"Norme        : {np.linalg.norm(F_total):.2f} N")

# --- Matrice de rigidité simple 2x2 ---
K = np.array([[200, -200],
              [-200, 200]])   # N/mm

F = np.array([0, -500])       # Forces appliquées (N)

print("\n--- Matrice de rigidité / Steifigkeitsmatrix ---")
print(K)

# --- Calcul des déplacements : K * u = F ---
# On fixe le noeud 1 (u1 = 0), on cherche u2
K_reduit = np.array([[200]])
F_reduit = np.array([-500])
u2 = np.linalg.solve(K_reduit, F_reduit)
print(f"\nDéplacement u2 : {u2[0]:.4f} mm")
print(f"Verschiebung u2: {u2[0]:.4f} mm")

# --- Contrainte dans l'élément ---
E = 210000   # Module de Young acier (N/mm²)
L = 1000     # Longueur (mm)
A = 50       # Section (mm²)

sigma = E * u2[0] / L
print(f"\nContrainte σ   : {sigma:.2f} N/mm²")
print(f"Spannung σ     : {sigma:.2f} N/mm²")
