# ============================================
# PROJEKT : Strukturanalyse & Energieoptimierung
# Script  : Données énergétiques
#           Energiedaten
# Semaine 5 / Woche 5
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from datetime import datetime, timedelta

# ============================================
# PARTIE 1 — Paramètres de simulation
# TEIL 1   — Simulationsparameter
# ============================================

np.random.seed(42)  # Pour résultats reproductibles

# Machines de l'usine / Fabrikmaschinen
MACHINES = {
    "Presse_hydraulique"  : {"puissance_base": 45.0,  "pic": 80.0},
    "Tour_CNC"            : {"puissance_base": 12.0,  "pic": 25.0},
    "Robot_soudure"       : {"puissance_base": 8.0,   "pic": 15.0},
    "Compresseur_air"     : {"puissance_base": 22.0,  "pic": 35.0},
    "Systeme_ventilation" : {"puissance_base": 5.0,   "pic": 8.0},
}

# Paramètres temporels / Zeitparameter
NB_JOURS    = 30
HEURES_PAR_JOUR = 24
NB_MESURES  = NB_JOURS * HEURES_PAR_JOUR

# Tarifs électricité / Stromtarife (€/kWh)
TARIF_HEURE_PLEINE  = 0.18   # 08h-20h
TARIF_HEURE_CREUSE  = 0.10   # 20h-08h
TARIF_WEEKEND       = 0.08   # Samedi-Dimanche

print("=" * 60)
print("⚡ SIMULATION ENERGETIQUE / ENERGIESIMULATION")
print("=" * 60)
print(f"Periode          : {NB_JOURS} jours")
print(f"Nombre mesures   : {NB_MESURES} heures")
print(f"Nombre machines  : {len(MACHINES)}")

# ============================================
# PARTIE 2 — Génération des données
# TEIL 2   — Datengenerierung
# ============================================

def generer_profil_machine(nom, params, nb_mesures):
    """
    Génère le profil de consommation d'une machine.
    Generiert das Verbrauchsprofil einer Maschine.
    """
    puissance = np.zeros(nb_mesures)

    for h in range(nb_mesures):
        heure    = h % 24
        jour     = h // 24
        jour_sem = jour % 7  # 0=Lundi, 6=Dimanche

        # Weekend : machine arrêtée
        if jour_sem >= 5:
            puissance[h] = params["puissance_base"] * 0.1
            continue

        # Heures de production : 06h-22h
        if 6 <= heure <= 22:
            base = params["puissance_base"]

            # Pic matin (07h-09h)
            if 7 <= heure <= 9:
                base *= 1.6

            # Pic midi (11h-13h)
            elif 11 <= heure <= 13:
                base *= 1.3

            # Pic soir (17h-19h)
            elif 17 <= heure <= 19:
                base *= 1.4

            # Variation aléatoire ±15%
            variation = np.random.uniform(0.85, 1.15)
            puissance[h] = base * variation

            # Anomalie rare (2% de chances)
            if np.random.random() < 0.02:
                puissance[h] = params["pic"] * np.random.uniform(1.1, 1.5)

        else:
            # Nuit : veille
            puissance[h] = params["puissance_base"] * 0.05

    return puissance

# Génération des dates
date_debut = datetime(2026, 5, 3, 0, 0, 0)
dates = [date_debut + timedelta(hours=i)
         for i in range(NB_MESURES)]

# Création du DataFrame
data = {"date_heure": dates}
puissance_totale = np.zeros(NB_MESURES)

for nom, params in MACHINES.items():
    profil = generer_profil_machine(nom, params, NB_MESURES)
    data[nom] = profil
    puissance_totale += profil

data["puissance_totale_kW"] = puissance_totale
df = pd.DataFrame(data)

# Colonnes utiles
df["heure"]       = df["date_heure"].dt.hour
df["jour_semaine"] = df["date_heure"].dt.dayofweek
df["semaine"]     = df["date_heure"].dt.isocalendar().week
df["est_weekend"] = df["jour_semaine"] >= 5

# Calcul coût horaire
def calculer_cout(row):
    if row["est_weekend"]:
        return row["puissance_totale_kW"] * TARIF_WEEKEND
    elif 8 <= row["heure"] <= 20:
        return row["puissance_totale_kW"] * TARIF_HEURE_PLEINE
    else:
        return row["puissance_totale_kW"] * TARIF_HEURE_CREUSE

df["cout_horaire_eur"] = df.apply(calculer_cout, axis=1)

# ============================================
# PARTIE 3 — Statistiques
# TEIL 3   — Statistiken
# ============================================

print("\n--- Statistiques globales / Gesamtstatistiken ---")
print(f"Consommation totale  : "
      f"{df['puissance_totale_kW'].sum():.1f} kWh")
print(f"Puissance moyenne    : "
      f"{df['puissance_totale_kW'].mean():.1f} kW")
print(f"Puissance maximale   : "
      f"{df['puissance_totale_kW'].max():.1f} kW")
print(f"Cout total estime    : "
      f"{df['cout_horaire_eur'].sum():.2f} EUR")

print("\n--- Consommation par machine / Verbrauch pro Maschine ---")
for nom in MACHINES.keys():
    conso = df[nom].sum()
    pct   = conso / df["puissance_totale_kW"].sum() * 100
    print(f"  {nom:25s}: "
          f"{conso:8.1f} kWh ({pct:.1f}%)")

print("\n--- Analyse heures / Stundenanalyse ---")
conso_hp = df[~df["est_weekend"] & df["heure"].between(8, 20)]
conso_hc = df[~df["est_weekend"] & ~df["heure"].between(8, 20)]
conso_we = df[df["est_weekend"]]

print(f"  Heures pleines : "
      f"{conso_hp['puissance_totale_kW'].sum():.1f} kWh "
      f"({conso_hp['cout_horaire_eur'].sum():.2f} EUR)")
print(f"  Heures creuses : "
      f"{conso_hc['puissance_totale_kW'].sum():.1f} kWh "
      f"({conso_hc['cout_horaire_eur'].sum():.2f} EUR)")
print(f"  Weekend        : "
      f"{conso_we['puissance_totale_kW'].sum():.1f} kWh "
      f"({conso_we['cout_horaire_eur'].sum():.2f} EUR)")

# ============================================
# PARTIE 4 — Visualisation
# TEIL 4   — Visualisierung
# ============================================

fig = plt.figure(figsize=(16, 12))
fig.suptitle(
    "Analyse de la consommation energetique\n"
    "Analyse des Energieverbrauchs",
    fontsize=14, fontweight="bold"
)

gs = gridspec.GridSpec(3, 2, figure=fig,
                       hspace=0.45, wspace=0.3)

# --- Graphique 1 : Consommation totale sur 30 jours ---
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(range(NB_MESURES),
         df["puissance_totale_kW"],
         color="steelblue", linewidth=0.6, alpha=0.8)
ax1.axhline(y=df["puissance_totale_kW"].mean(),
            color="red", linestyle="--", linewidth=1.5,
            label=f"Moyenne : "
                  f"{df['puissance_totale_kW'].mean():.1f} kW")

# Zones weekend en gris
for j in range(NB_JOURS):
    if j % 7 >= 5:
        ax1.axvspan(j*24, (j+1)*24,
                    alpha=0.15, color="gray")

ax1.set_title("Consommation totale sur 30 jours / "
              "Gesamtverbrauch uber 30 Tage")
ax1.set_xlabel("Heure / Stunde")
ax1.set_ylabel("Puissance (kW)")
ax1.legend()
ax1.grid(True, alpha=0.3)

# --- Graphique 2 : Profil journalier moyen ---
ax2 = fig.add_subplot(gs[1, 0])
profil_jour = df.groupby("heure")["puissance_totale_kW"].mean()
ax2.bar(profil_jour.index, profil_jour.values,
        color=["orange" if 8 <= h <= 20 else "steelblue"
               for h in profil_jour.index],
        edgecolor="black", linewidth=0.3)
ax2.set_title("Profil journalier moyen / "
              "Mittleres Tagesprofil")
ax2.set_xlabel("Heure / Stunde")
ax2.set_ylabel("Puissance moyenne (kW)")
ax2.grid(True, alpha=0.3, axis="y")

# Légende couleurs
from matplotlib.patches import Patch
legend = [Patch(color="orange", label="Heures pleines"),
          Patch(color="steelblue", label="Heures creuses")]
ax2.legend(handles=legend, fontsize=8)

# --- Graphique 3 : Répartition par machine ---
ax3 = fig.add_subplot(gs[1, 1])
conso_machines = [df[nom].sum() for nom in MACHINES.keys()]
noms_courts = ["Presse", "Tour CNC", "Robot",
               "Compresseur", "Ventilation"]
colors_pie = ["#e74c3c", "#3498db", "#2ecc71",
              "#f39c12", "#9b59b6"]
wedges, texts, autotexts = ax3.pie(
    conso_machines,
    labels=noms_courts,
    autopct="%1.1f%%",
    colors=colors_pie,
    startangle=90
)
ax3.set_title("Repartition par machine / "
              "Verteilung pro Maschine")

# --- Graphique 4 : Coût journalier ---
ax4 = fig.add_subplot(gs[2, 0])
cout_journalier = df.groupby(
    df["date_heure"].dt.date
)["cout_horaire_eur"].sum()
colors_bar = ["lightcoral"
              if i % 7 >= 5 else "steelblue"
              for i in range(len(cout_journalier))]
ax4.bar(range(len(cout_journalier)),
        cout_journalier.values,
        color=colors_bar, edgecolor="black",
        linewidth=0.3)
ax4.set_title("Cout journalier / Tagliche Kosten")
ax4.set_xlabel("Jour / Tag")
ax4.set_ylabel("Cout (EUR)")
ax4.grid(True, alpha=0.3, axis="y")

# --- Graphique 5 : Heatmap consommation ---
ax5 = fig.add_subplot(gs[2, 1])
pivot = df.pivot_table(
    values="puissance_totale_kW",
    index="heure",
    columns=df["date_heure"].dt.dayofweek,
    aggfunc="mean"
)
im = ax5.imshow(pivot, aspect="auto",
                cmap="YlOrRd")
ax5.set_title("Heatmap consommation / "
              "Verbrauchsheatmap")
ax5.set_xlabel("Jour semaine / Wochentag\n"
               "(0=Lun, 6=Dim)")
ax5.set_ylabel("Heure / Stunde")
ax5.set_yticks(range(0, 24, 4))
plt.colorbar(im, ax=ax5, label="kW")

# Sauvegarde
chemin = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\outputs\graphiques\energie_dashboard.png"
)
plt.savefig(chemin, dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Dashboard energetique sauvegarde !")

# ============================================
# PARTIE 5 — Sauvegarde CSV
# TEIL 5   — CSV-Speicherung
# ============================================

chemin_csv = (
    r"C:\Users\nzali\Documents\Projekt_Maschinenbau"
    r"\data\energie.csv"
)
df.to_csv(chemin_csv, index=False, encoding="utf-8")
print(f"✅ Fichier CSV sauvegarde : {chemin_csv}")
print(f"\n🎉 Semaine 5 terminee ! / Woche 5 abgeschlossen!")