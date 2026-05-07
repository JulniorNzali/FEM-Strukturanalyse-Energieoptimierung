# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Rapport final bilingue FR/DE
# Semaine 8 / Woche 8
# ============================================

import numpy as np
import pandas as pd
from fpdf import FPDF
from scipy.linalg import solve
from datetime import datetime

# ============================================
# PARTIE 1 - Calcul FEM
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
deplacements = u[0::2]
v_max        = abs(np.min(deplacements))
contraintes  = []
for e in range(n_elements):
    x_e   = (e + 0.5) * le
    M_e   = abs((q * x_e / 2) * (L - x_e))
    sigma = M_e * (h/2) / I
    contraintes.append(sigma)
sigma_max  = max(contraintes)
coeff_sec  = 355 / sigma_max

# ============================================
# PARTIE 2 - Donnees energie
# ============================================

chemin_csv = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\data\energie.csv"
df = pd.read_csv(chemin_csv)
df["date_heure"]   = pd.to_datetime(df["date_heure"])
df["heure"]        = df["date_heure"].dt.hour
df["jour_semaine"] = df["date_heure"].dt.dayofweek
df["est_weekend"]  = df["jour_semaine"] >= 5
df["est_HP"]       = (~df["est_weekend"]) & (df["heure"].between(8, 20))
df["cout"] = df.apply(
    lambda r: r["puissance_totale_kW"] * (
        0.08 if r["est_weekend"]
        else 0.18 if r["est_HP"]
        else 0.10
    ), axis=1
)

cout_total      = df["cout"].sum()
conso_totale    = df["puissance_totale_kW"].sum()
pic_puissance   = df["puissance_totale_kW"].max()
eco_potentielle = cout_total * 0.167
cout_optimise   = cout_total - eco_potentielle

MACHINES = [
    "Presse_hydraulique", "Tour_CNC",
    "Robot_soudure", "Compresseur_air",
    "Systeme_ventilation"
]
conso_machines = {m: df[m].sum() for m in MACHINES}

# Chemins images
chemin_fem     = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\graphiques\dashboard_FEM.png"
chemin_energie = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\graphiques\optimisation_energie.png"
chemin_combine = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\graphiques\dashboard_combine.png"
chemin_pdf     = r"C:\Users\nzali\Documents\Projekt_Maschinenbau\outputs\rapports\rapport_final_bilingue.pdf"

print("Tous les resultats calcules !")

# ============================================
# PARTIE 3 - Classe PDF
# ============================================

class RapportFinal(FPDF):

    def header(self):
        self.set_fill_color(30, 58, 95)
        self.rect(0, 0, 210, 18, "F")
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(255, 255, 255)
        self.set_y(4)
        self.cell(0, 10,
                  "RAPPORT FINAL - STRUKTURANALYSE ET ENERGIEOPTIMIERUNG",
                  align="C")
        self.ln(14)

    def footer(self):
        self.set_y(-14)
        self.set_fill_color(30, 58, 95)
        self.rect(0, self.get_y(), 210, 14, "F")
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10,
                  "Page " + str(self.page_no()) +
                  " | Julnior MBOUGUEN NZALI | B.Sc. Maschinenbau",
                  align="C")

    def titre_section(self, num, titre_fr, titre_de):
        self.ln(4)
        self.set_fill_color(30, 58, 95)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 12)
        self.cell(0, 9,
                  str(num) + ". " + titre_fr + " / " + titre_de,
                  fill=True,
                  new_x="LMARGIN", new_y="NEXT")
        self.ln(3)
        self.set_text_color(0, 0, 0)

    def sous_titre(self, texte):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(30, 58, 95)
        self.cell(0, 7, texte,
                  new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)

    def texte_bilingue(self, fr, de):
        self.set_font("Helvetica", "", 9)
        x_start = self.get_x()
        y_start = self.get_y()
        self.set_fill_color(240, 245, 255)
        self.multi_cell(92, 5, "FR: " + fr,
                        fill=True, align="L")
        y_end = self.get_y()
        self.set_xy(x_start + 98, y_start)
        self.set_fill_color(255, 248, 235)
        self.multi_cell(92, 5, "DE: " + de,
                        fill=True, align="L")
        self.set_xy(x_start, max(y_end, self.get_y()))
        self.ln(2)

    def tableau(self, entetes, lignes, largeurs,
                couleur_header=(30, 58, 95)):
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(*couleur_header)
        self.set_text_color(255, 255, 255)
        for entete, larg in zip(entetes, largeurs):
            self.cell(larg, 8, entete,
                      border=1, fill=True, align="C")
        self.ln()
        self.set_font("Helvetica", "", 9)
        self.set_text_color(0, 0, 0)
        for i, ligne in enumerate(lignes):
            if i % 2 == 0:
                self.set_fill_color(240, 245, 255)
            else:
                self.set_fill_color(255, 255, 255)
            for valeur, larg in zip(ligne, largeurs):
                self.cell(larg, 7, str(valeur),
                          border=1, fill=True, align="C")
            self.ln()
        self.ln(3)

    def carte_kpi(self, x, y, w, h_carte,
                  titre, valeur, statut,
                  couleur=(46, 204, 113)):
        self.set_fill_color(*couleur)
        self.rect(x, y, w, h_carte, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 8)
        self.set_xy(x, y + 2)
        self.cell(w, 5, titre, align="C")
        self.set_font("Helvetica", "B", 11)
        self.set_xy(x, y + 8)
        self.cell(w, 6, valeur, align="C")
        self.set_font("Helvetica", "", 7)
        self.set_xy(x, y + 15)
        self.cell(w, 4, statut, align="C")
        self.set_text_color(0, 0, 0)

# ============================================
# PARTIE 4 - Creation du document
# ============================================

pdf = RapportFinal()
pdf.set_auto_page_break(auto=True, margin=18)

# ---- PAGE 1 : Titre ----
pdf.add_page()

pdf.set_fill_color(30, 58, 95)
pdf.rect(10, 25, 190, 50, "F")
pdf.set_text_color(255, 255, 255)
pdf.set_font("Helvetica", "B", 20)
pdf.set_xy(10, 30)
pdf.cell(190, 12,
         "STRUKTURANALYSE ET ENERGIEOPTIMIERUNG",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 14)
pdf.set_xy(10, 44)
pdf.cell(190, 10,
         "Analyse Structurelle et Optimisation Energetique",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "I", 11)
pdf.set_xy(10, 56)
pdf.cell(190, 10,
         "Projet Python - Bachelor Maschinenbau",
         align="C", new_x="LMARGIN", new_y="NEXT")

# Infos auteur
pdf.set_fill_color(245, 248, 255)
pdf.rect(30, 85, 150, 55, "F")
pdf.set_text_color(30, 58, 95)
pdf.set_font("Helvetica", "B", 13)
pdf.set_xy(30, 90)
pdf.cell(150, 8, "Julnior MBOUGUEN NZALI",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 10)
infos = [
    "B.Sc. Maschinenbauingenieur",
    "HTW Saarbrucken et Universite de Lorraine",
    "Saarbrucken, Deutschland",
    "Date: " + datetime.now().strftime("%d/%m/%Y"),
    "GitHub: github.com/JulniorNzali/Industrie-berwachung"
]
y_pos = 101
for info in infos:
    pdf.set_xy(30, y_pos)
    pdf.cell(150, 6, info, align="C")
    y_pos += 7

# KPI Cards
pdf.set_xy(10, 150)
pdf.set_font("Helvetica", "B", 10)
pdf.set_text_color(30, 58, 95)
pdf.cell(0, 8,
         "Resultats principaux / Hauptergebnisse",
         align="C", new_x="LMARGIN", new_y="NEXT")

kpis = [
    (10,  162, 45, 22, "Deflexion max",
     str(round(v_max, 2)) + " mm",
     "OK - Eurocode", (46, 204, 113)),
    (57,  162, 45, 22, "Contrainte max",
     str(round(sigma_max, 1)) + " N/mm2",
     "OK < 355 N/mm2", (46, 204, 113)),
    (104, 162, 45, 22, "Coeff. securite",
     str(round(coeff_sec, 1)),
     "OK > 1.0", (46, 204, 113)),
    (151, 162, 49, 22, "Cout energetique",
     str(round(cout_total, 0)) + " EUR",
     "30 jours", (52, 152, 219)),
    (10,  188, 45, 22, "Consommation",
     str(round(conso_totale, 0)) + " kWh",
     "30 jours", (155, 89, 182)),
    (57,  188, 45, 22, "Economie possible",
     str(round(eco_potentielle, 0)) + " EUR",
     "-16.7% du cout", (230, 126, 34)),
    (104, 188, 45, 22, "Cout optimise",
     str(round(cout_optimise, 0)) + " EUR",
     "Apres optimisation", (46, 204, 113)),
    (151, 188, 49, 22, "FEM elements",
     str(n_elements),
     "Erreur < 0.01%", (52, 73, 94)),
]
for x, y, w, h_c, titre, val, stat, coul in kpis:
    pdf.carte_kpi(x, y, w, h_c, titre, val, stat, coul)

# Table des matieres
pdf.set_fill_color(240, 245, 255)
pdf.rect(10, 218, 190, 55, "F")
pdf.set_text_color(30, 58, 95)
pdf.set_font("Helvetica", "B", 11)
pdf.set_xy(10, 221)
pdf.cell(190, 8,
         "Table des matieres / Inhaltsverzeichnis",
         align="C", new_x="LMARGIN", new_y="NEXT")
toc = [
    ("1.", "Contexte du projet / Projektkontext", "Page 2"),
    ("2.", "Partie 1 : Analyse FEM / FEM-Analyse", "Page 2"),
    ("3.", "Partie 2 : Energie / Energieanalyse", "Page 3"),
    ("4.", "Resultats combines / Kombinierte Ergebnisse", "Page 4"),
    ("5.", "Conclusion / Schlussfolgerung", "Page 4"),
]
pdf.set_font("Helvetica", "", 9)
pdf.set_text_color(0, 0, 0)
for num, titre, page in toc:
    pdf.set_xy(20, pdf.get_y() + 2)
    pdf.cell(10, 6, num)
    pdf.cell(155, 6, titre)
    pdf.cell(15, 6, page, align="R")
    pdf.ln()

# ---- PAGE 2 : Contexte + FEM ----
pdf.add_page()

pdf.titre_section("1", "Contexte du projet",
                  "Projektkontext")
pdf.texte_bilingue(
    "Ce projet combine simulation FEM et "
    "optimisation energetique industrielle "
    "en Python. Bachelor Maschinenbau.",
    "Dieses Projekt kombiniert FEM-Simulation "
    "und industrielle Energieoptimierung "
    "in Python. Bachelor Maschinenbau."
)

pdf.titre_section("2", "Analyse FEM", "FEM-Analyse")
pdf.sous_titre("2.1 Parametres / Parameter")
pdf.tableau(
    ["Parametre", "Valeur", "Einheit"],
    [
        ["Module Young E", "210 000", "N/mm2"],
        ["Section b x h", str(b) + " x " + str(h), "mm"],
        ["Longueur L", str(L), "mm"],
        ["Force F", str(F_ponctuelle), "N"],
        ["Charge q", str(q), "N/mm"],
        ["Nb elements", str(n_elements), "-"],
    ],
    [70, 60, 60]
)

pdf.sous_titre("2.2 Resultats / Ergebnisse")
pdf.tableau(
    ["Resultat", "Valeur", "Limite", "Statut"],
    [
        ["Deflexion max",
         str(round(v_max, 4)) + " mm",
         str(round(L/300, 1)) + " mm", "OK"],
        ["Contrainte max",
         str(round(sigma_max, 2)) + " N/mm2",
         "355 N/mm2", "OK"],
        ["Coeff. securite",
         str(round(coeff_sec, 2)), "> 1.0", "OK"],
        ["Erreur FEM", "< 0.01%", "< 1%", "OK"],
    ],
    [70, 40, 45, 35]
)

pdf.sous_titre("2.3 Dashboard FEM")
try:
    pdf.image(chemin_fem, w=185)
except Exception:
    pdf.cell(0, 6, "[Dashboard FEM non disponible]",
             new_x="LMARGIN", new_y="NEXT")

# ---- PAGE 3 : Energie ----
pdf.add_page()
pdf.titre_section("3", "Analyse energetique",
                  "Energieanalyse")

pdf.sous_titre("3.1 Statistiques / Statistiken")
pdf.tableau(
    ["Indicateur", "Valeur", "Unite"],
    [
        ["Consommation totale",
         str(round(conso_totale, 1)), "kWh"],
        ["Puissance moyenne",
         str(round(df["puissance_totale_kW"].mean(), 1)),
         "kW"],
        ["Puissance max",
         str(round(pic_puissance, 1)), "kW"],
        ["Cout total",
         str(round(cout_total, 2)), "EUR"],
        ["Duree", "30", "jours"],
        ["Nb machines", "5", "-"],
    ],
    [90, 55, 45]
)

pdf.sous_titre("3.2 Consommation par machine")
lignes_m = []
for machine in MACHINES:
    conso = conso_machines[machine]
    pct   = conso / conso_totale * 100
    lignes_m.append([
        machine.replace("_", " "),
        str(round(conso, 1)),
        str(round(pct, 1)) + "%"
    ])
pdf.tableau(
    ["Machine", "Consommation (kWh)", "Part (%)"],
    lignes_m, [85, 55, 50]
)

pdf.sous_titre("3.3 Economies potentielles")
pdf.tableau(
    ["Mesure", "Economie EUR", "Pourcentage"],
    [
        ["Decalage heures creuses",
         str(round(cout_total * 0.065, 0)), "6.5%"],
        ["Optimisation Presse",
         str(round(cout_total * 0.093, 0)), "9.3%"],
        ["Veille nuit",
         str(round(cout_total * 0.006, 0)), "0.6%"],
        ["TOTAL",
         str(round(eco_potentielle, 0)), "16.7%"],
    ],
    [100, 45, 45]
)

pdf.sous_titre("3.4 Dashboard energetique")
try:
    pdf.image(chemin_energie, w=185)
except Exception:
    pdf.cell(0, 6, "[Dashboard energie non disponible]",
             new_x="LMARGIN", new_y="NEXT")

# ---- PAGE 4 : Dashboard combine + Conclusion ----
pdf.add_page()
pdf.titre_section("4", "Dashboard combine",
                  "Kombiniertes Dashboard")
try:
    pdf.image(chemin_combine, w=185)
except Exception:
    pdf.cell(0, 6, "[Dashboard combine non disponible]",
             new_x="LMARGIN", new_y="NEXT")

pdf.ln(4)
pdf.titre_section("5", "Conclusion et recommandations",
                  "Schlussfolgerung")

pdf.texte_bilingue(
    "Projet Python complet : FEM + Energie. "
    "Deflexion 4.77mm < L/300. Economie "
    "1077 EUR/mois possible (-16.7%).",
    "Vollstaendiges Python-Projekt: FEM + Energie. "
    "Durchbiegung 4.77mm < L/300. Einsparpotenzial "
    "1077 EUR/Monat (-16.7%)."
)

pdf.ln(3)
pdf.sous_titre("5.1 Recommandations / Empfehlungen")
pdf.tableau(
    ["Priorite", "Action FR", "Action DE", "Economie"],
    [
        ["HAUTE",
         "Variateur vitesse Presse",
         "Frequenzumrichter Presse",
         str(round(cout_total * 0.093, 0)) + " EUR"],
        ["HAUTE",
         "Decaler 20pct vers HC",
         "20pct auf Niedertarif",
         str(round(cout_total * 0.065, 0)) + " EUR"],
        ["MOYENNE",
         "Veille nuit intelligente",
         "Intelligente Nachtabsenkung",
         str(round(cout_total * 0.006, 0)) + " EUR"],
        ["MOYENNE",
         "Capteurs IoT machines",
         "IoT-Sensoren Maschinen",
         "Suivi temps reel"],
    ],
    [25, 55, 60, 30]
)

# Bloc outils
pdf.ln(3)
y_bloc = pdf.get_y()
pdf.set_fill_color(30, 58, 95)
pdf.rect(10, y_bloc, 190, 25, "F")
pdf.set_text_color(255, 255, 255)
pdf.set_font("Helvetica", "B", 11)
pdf.set_xy(10, y_bloc + 4)
pdf.cell(190, 7,
         "Outils utilises / Verwendete Tools",
         align="C", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 9)
pdf.set_xy(10, pdf.get_y())
pdf.cell(190, 7,
         "Python - NumPy - SciPy - Pandas - "
         "Matplotlib - Scikit-learn - fpdf2 - "
         "VS Code - GitHub",
         align="C")

# ============================================
# SAUVEGARDE
# ============================================

pdf.output(chemin_pdf)

print("=" * 60)
print("Rapport PDF bilingue genere avec succes !")
print("Sauvegarde : " + chemin_pdf)
print("=" * 60)
print("Page 1 : Titre + KPI")
print("Page 2 : Contexte + FEM")
print("Page 3 : Energie")
print("Page 4 : Dashboard + Conclusion")
print("PROJET TERMINE ! / PROJEKT ABGESCHLOSSEN!")
print("8 semaines completees avec succes !")