# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Optimisation énergétique
#           Energieoptimierung
# Semaine 6 / Woche 6
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime

# ============================================
# PARTIE 1 — Chargement des données
# TEIL 1   — Datenladen
# ============================================

chemin_csv = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\data\energie.csv"
)
df = pd.read_csv(chemin_csv)
df["date_heure"] = pd.to_datetime(df["date_heure"])

MACHINES = [
    "Presse_hydraulique",
    "Tour_CNC",
    "Robot_soudure",
    "Compresseur_air",
    "Systeme_ventilation"
]

TARIF_HP = 0.18   # Heures pleines
TARIF_HC = 0.10   # Heures creuses
TARIF_WE = 0.08   # Weekend

print("=" * 60)
print("⚡ OPTIMISATION ENERGETIQUE / ENERGIEOPTIMIERUNG")
print("=" * 60)

# ============================================
# PARTIE 2 — Détection des anomalies
# TEIL 2   — Anomalieerkennung
# ============================================

print("\n--- Détection des pics / Spitzenerkennung ---")

anomalies_par_machine = {}

for machine in MACHINES:
    moyenne = df[machine].mean()
    ecart   = df[machine].std()
    seuil   = moyenne + 2.5 * ecart

    anomalies = df[df[machine] > seuil]
    anomalies_par_machine[machine] = {
        "nb"     : len(anomalies),
        "seuil"  : seuil,
        "moyenne": moyenne,
        "max"    : df[machine].max()
    }
    print(f"  {machine:25s}: "
          f"{len(anomalies):3d} pics "
          f"(seuil: {seuil:.1f} kW, "
          f"moy: {moyenne:.1f} kW)")

# ============================================
# PARTIE 3 — Analyse heures creuses/pleines
# TEIL 3   — Analyse Hoch-/Niedertarif
# ============================================

print("\n--- Analyse tarifaire / Tarifanalyse ---")

df["heure"]        = df["date_heure"].dt.hour
df["jour_semaine"] = df["date_heure"].dt.dayofweek
df["est_weekend"]  = df["jour_semaine"] >= 5
df["est_HP"]       = (
    ~df["est_weekend"] & df["heure"].between(8, 20)
)

# Coût actuel
df["cout_actuel"] = df.apply(
    lambda r: r["puissance_totale_kW"] * (
        TARIF_WE if r["est_weekend"]
        else TARIF_HP if r["est_HP"]
        else TARIF_HC
    ), axis=1
)

cout_total_actuel = df["cout_actuel"].sum()
conso_HP = df[df["est_HP"]]["puissance_totale_kW"].sum()
conso_HC = df[~df["est_HP"] & ~df["est_weekend"]][
    "puissance_totale_kW"
].sum()
conso_WE = df[df["est_weekend"]][
    "puissance_totale_kW"
].sum()

print(f"  Cout total actuel    : {cout_total_actuel:.2f} EUR")
print(f"  Conso heures pleines : {conso_HP:.1f} kWh")
print(f"  Conso heures creuses : {conso_HC:.1f} kWh")
print(f"  Conso weekend        : {conso_WE:.1f} kWh")

# ============================================
# PARTIE 4 — Calcul des économies potentielles
# TEIL 4   — Berechnung der Einsparpotenziale
# ============================================

print("\n--- Economies potentielles / Einsparpotenziale ---")

economies = {}

# --- Economie 1 : Décalage vers heures creuses ---
# Déplacer 20% de la conso HP vers HC
pct_decalage    = 0.20
conso_decalee   = conso_HP * pct_decalage
eco_decalage    = conso_decalee * (TARIF_HP - TARIF_HC)
economies["Decalage_HC"] = {
    "description_fr": "Decalage 20% conso HP vers HC",
    "description_de": "Verlagerung 20% HP-Verbrauch auf HC",
    "economie_eur"  : eco_decalage,
    "economie_pct"  : eco_decalage / cout_total_actuel * 100
}

# --- Economie 2 : Réduction des pics ---
# Ecrêtage des pics à 90% du maximum
pct_reduction = 0.10
for machine in MACHINES:
    pic_max     = df[machine].max()
    conso_pic   = df[df[machine] > pic_max * 0.9][
        machine
    ].sum()
    eco_pic     = conso_pic * pct_reduction * TARIF_HP
    economies[f"Reduction_pics_{machine}"] = {
        "description_fr": f"Reduction pics {machine}",
        "description_de": f"Spitzenreduktion {machine}",
        "economie_eur"  : eco_pic,
        "economie_pct"  : eco_pic / cout_total_actuel * 100
    }

# --- Economie 3 : Veille intelligente nuit ---
# Réduire la consommation de nuit de 50%
df_nuit        = df[
    ~df["est_weekend"] & ~df["heure"].between(6, 22)
]
conso_nuit     = df_nuit["puissance_totale_kW"].sum()
eco_nuit       = conso_nuit * 0.50 * TARIF_HC
economies["Veille_nuit"] = {
    "description_fr": "Veille intelligente la nuit (-50%)",
    "description_de": "Intelligenter Nachtbetrieb (-50%)",
    "economie_eur"  : eco_nuit,
    "economie_pct"  : eco_nuit / cout_total_actuel * 100
}

# --- Economie 4 : Optimisation Presse hydraulique ---
# La presse = 48.6% → réduire de 15%
conso_presse   = df["Presse_hydraulique"].sum()
eco_presse     = conso_presse * 0.15 * TARIF_HP
economies["Optimisation_Presse"] = {
    "description_fr": "Optimisation Presse hydraulique (-15%)",
    "description_de": "Optimierung Hydraulikpresse (-15%)",
    "economie_eur"  : eco_presse,
    "economie_pct"  : eco_presse / cout_total_actuel * 100
}

# Affichage des économies
eco_totale = sum(
    e["economie_eur"] for e in economies.values()
)
print(f"\n  {'Mesure':<40} {'Economie EUR':>12} {'%':>6}")
print(f"  {'-'*60}")
for key, eco in economies.items():
    print(f"  {eco['description_fr']:<40} "
          f"{eco['economie_eur']:>10.2f} EUR "
          f"{eco['economie_pct']:>5.1f}%")
print(f"  {'-'*60}")
print(f"  {'TOTAL ECONOMIES POTENTIELLES':<40} "
      f"{eco_totale:>10.2f} EUR")
print(f"  {'Cout actuel':<40} "
      f"{cout_total_actuel:>10.2f} EUR")
print(f"  {'Economie totale':<40} "
      f"{eco_totale/cout_total_actuel*100:>9.1f}%")

# ============================================
# PARTIE 5 — Recommandations automatiques
# TEIL 5   — Automatische Empfehlungen
# ============================================

print("\n" + "=" * 60)
print("📋 RECOMMANDATIONS / EMPFEHLUNGEN")
print("=" * 60)

recommandations = [
    {
        "priorite": "HAUTE / HOCH",
        "fr": (
            "Optimiser la Presse hydraulique (48.6% de la conso) "
            "par maintenance preventive et variateur de vitesse"
        ),
        "de": (
            "Optimierung der Hydraulikpresse (48,6% des Verbrauchs) "
            "durch vorbeugende Wartung und Frequenzumrichter"
        ),
        "economie": eco_presse
    },
    {
        "priorite": "HAUTE / HOCH",
        "fr": (
            "Decaler 20% de la production vers les heures creuses "
            "(20h-08h) pour reduire le cout tarifaire"
        ),
        "de": (
            "20% der Produktion in Niedertarifzeiten (20h-08h) "
            "verlagern zur Kostensenkung"
        ),
        "economie": eco_decalage
    },
    {
        "priorite": "MOYENNE / MITTEL",
        "fr": (
            "Installer un systeme de veille intelligente la nuit "
            "pour reduire la consommation de 50%"
        ),
        "de": (
            "Intelligentes Nachtabsenkungssystem installieren "
            "zur Verbrauchsreduzierung um 50%"
        ),
        "economie": eco_nuit
    },
    {
        "priorite": "MOYENNE / MITTEL",
        "fr": (
            "Installer des capteurs IoT sur toutes les machines "
            "pour surveillance en temps reel"
        ),
        "de": (
            "IoT-Sensoren an allen Maschinen installieren "
            "fuer Echtzeit-Uberwachung"
        ),
        "economie": 0
    },
]

for i, rec in enumerate(recommandations, 1):
    print(f"\n  {i}. [{rec['priorite']}]")
    print(f"     FR: {rec['fr']}")
    print(f"     DE: {rec['de']}")
    if rec["economie"] > 0:
        print(f"     Economie: {rec['economie']:.2f} EUR/mois")

# ============================================
# PARTIE 6 — Visualisation
# TEIL 6   — Visualisierung
# ============================================

fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "Optimisation energetique / Energieoptimierung\n"
    "Analyse des economies potentielles",
    fontsize=14, fontweight="bold"
)

gs = gridspec.GridSpec(3, 2, figure=fig,
                       hspace=0.45, wspace=0.35)

# --- Graphique 1 : Economies par mesure ---
ax1 = fig.add_subplot(gs[0, :])
noms_courts = [
    "Decalage HC",
    "Pics Presse",
    "Pics Tour",
    "Pics Robot",
    "Pics Comp.",
    "Pics Vent.",
    "Veille nuit",
    "Opt. Presse"
]
valeurs_eco = [e["economie_eur"] for e in economies.values()]
colors = [
    "#e74c3c" if v > 100
    else "#f39c12" if v > 50
    else "#2ecc71"
    for v in valeurs_eco
]
bars = ax1.bar(noms_courts, valeurs_eco,
               color=colors, edgecolor="black",
               linewidth=0.5)
ax1.set_title(
    "Economies potentielles par mesure / "
    "Einsparpotenziale pro Massnahme"
)
ax1.set_ylabel("Economie (EUR)")
ax1.grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars, valeurs_eco):
    ax1.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 1,
        f"{val:.0f}",
        ha="center", va="bottom", fontsize=9
    )

# --- Graphique 2 : Comparaison avant/après ---
ax2 = fig.add_subplot(gs[1, 0])
categories  = ["Cout actuel", "Cout optimise"]
valeurs_cout = [
    cout_total_actuel,
    cout_total_actuel - eco_totale
]
colors_cout = ["#e74c3c", "#2ecc71"]
bars2 = ax2.bar(categories, valeurs_cout,
                color=colors_cout,
                edgecolor="black", linewidth=0.5,
                width=0.5)
ax2.set_title(
    "Avant / Apres optimisation\n"
    "Vor / Nach Optimierung"
)
ax2.set_ylabel("Cout total (EUR)")
ax2.grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars2, valeurs_cout):
    ax2.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 5,
        f"{val:.0f} EUR",
        ha="center", va="bottom",
        fontsize=11, fontweight="bold"
    )
ax2.annotate(
    f"Economie:\n{eco_totale:.0f} EUR\n"
    f"({eco_totale/cout_total_actuel*100:.1f}%)",
    xy=(1, valeurs_cout[1]),
    xytext=(0.5, valeurs_cout[1] + 200),
    arrowprops=dict(arrowstyle="->", color="green"),
    fontsize=10, color="green",
    ha="center"
)

# --- Graphique 3 : Profil optimisé vs actuel ---
ax3 = fig.add_subplot(gs[1, 1])
profil_actuel = df.groupby("heure")[
    "puissance_totale_kW"
].mean()
profil_optimise = profil_actuel.copy()
# Simulation : réduction 15% presse + veille nuit
for h in range(24):
    if 6 <= h <= 22:
        profil_optimise[h] *= 0.92
    else:
        profil_optimise[h] *= 0.50

ax3.plot(profil_actuel.index, profil_actuel.values,
         "r-o", linewidth=2, markersize=5,
         label="Profil actuel")
ax3.plot(profil_optimise.index, profil_optimise.values,
         "g-o", linewidth=2, markersize=5,
         label="Profil optimise")
ax3.fill_between(
    profil_actuel.index,
    profil_actuel.values,
    profil_optimise.values,
    alpha=0.3, color="green",
    label="Zone d'economie"
)
ax3.set_title(
    "Profil journalier optimise / "
    "Optimiertes Tagesprofil"
)
ax3.set_xlabel("Heure / Stunde")
ax3.set_ylabel("Puissance moyenne (kW)")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# --- Graphique 4 : Anomalies par machine ---
ax4 = fig.add_subplot(gs[2, 0])
noms_m = [m.replace("_", "\n") for m in MACHINES]
nb_anomalies = [
    anomalies_par_machine[m]["nb"] for m in MACHINES
]
colors_a = [
    "#e74c3c" if n > 10
    else "#f39c12" if n > 5
    else "#2ecc71"
    for n in nb_anomalies
]
ax4.bar(noms_m, nb_anomalies,
        color=colors_a,
        edgecolor="black", linewidth=0.5)
ax4.set_title(
    "Nombre d'anomalies par machine / "
    "Anomalien pro Maschine"
)
ax4.set_ylabel("Nombre d'anomalies")
ax4.grid(True, alpha=0.3, axis="y")

# --- Graphique 5 : Tableau des économies ---
ax5 = fig.add_subplot(gs[2, 1])
ax5.axis("off")

tableau_data = [
    ["Mesure", "Economie (EUR)", "% du cout"],
    ["Decalage HC",
     f"{eco_decalage:.0f}",
     f"{eco_decalage/cout_total_actuel*100:.1f}%"],
    ["Veille nuit",
     f"{eco_nuit:.0f}",
     f"{eco_nuit/cout_total_actuel*100:.1f}%"],
    ["Opt. Presse",
     f"{eco_presse:.0f}",
     f"{eco_presse/cout_total_actuel*100:.1f}%"],
    ["TOTAL",
     f"{eco_totale:.0f}",
     f"{eco_totale/cout_total_actuel*100:.1f}%"],
]

table = ax5.table(
    cellText=tableau_data[1:],
    colLabels=tableau_data[0],
    cellLoc="center",
    loc="center",
    bbox=[0, 0.1, 1, 0.85]
)
table.auto_set_font_size(False)
table.set_fontsize(10)

for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor("#1E50A0")
        cell.set_text_props(
            color="white", fontweight="bold"
        )
    elif row == len(tableau_data) - 1:
        cell.set_facecolor("#2ecc71")
        cell.set_text_props(fontweight="bold")
    elif row % 2 == 0:
        cell.set_facecolor("#E8F0FF")
    else:
        cell.set_facecolor("white")

ax5.set_title(
    "Resume des economies / Zusammenfassung",
    fontweight="bold", pad=20
)

# Sauvegarde
chemin_graph = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\outputs\graphiques\optimisation_energie.png"
)
plt.savefig(chemin_graph, dpi=150,
            bbox_inches="tight")
plt.show()
print("\n✅ Dashboard optimisation sauvegarde !")

# ============================================
# PARTIE 7 — Sauvegarde rapport texte
# TEIL 7   — Textspeicherung
# ============================================

chemin_txt = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\outputs\rapports\rapport_optimisation.txt"
)
with open(chemin_txt, "w", encoding="utf-8") as f:
    f.write("=" * 60 + "\n")
    f.write("RAPPORT D'OPTIMISATION ENERGETIQUE\n")
    f.write("ENERGIEOPTIMIERUNGSBERICHT\n")
    f.write(
        f"Date: {datetime.now().strftime('%d/%m/%Y')}\n"
    )
    f.write("=" * 60 + "\n\n")
    f.write(
        f"Cout total actuel    : {cout_total_actuel:.2f} EUR\n"
    )
    f.write(
        f"Economies potentielles: {eco_totale:.2f} EUR\n"
    )
    f.write(
        f"Cout apres optimisation: "
        f"{cout_total_actuel - eco_totale:.2f} EUR\n"
    )
    f.write(
        f"Reduction totale      : "
        f"{eco_totale/cout_total_actuel*100:.1f}%\n\n"
    )
    f.write("RECOMMANDATIONS:\n")
    for i, rec in enumerate(recommandations, 1):
        f.write(
            f"\n{i}. [{rec['priorite']}]\n"
            f"   FR: {rec['fr']}\n"
            f"   DE: {rec['de']}\n"
        )

print(f"✅ Rapport texte sauvegarde : {chemin_txt}")
print(
    f"\n🎉 Semaine 6 terminee ! / Woche 6 abgeschlossen!"
)