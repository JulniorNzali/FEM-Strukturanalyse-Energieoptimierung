# FEM-Strukturanalyse & Energieoptimierung

Projet Python de simulation FEM et optimisation
energetique industrielle.

## Objectifs / Ziele

- Analyse FEM d'une poutre en acier S355
- Optimisation energetique de 5 machines / 30 jours
- Dashboard professionnel bilingue FR/DE
- Rapport PDF automatise

## Resultats / Ergebnisse

- Deflexion max : 4.77 mm (OK Eurocode)
- Contrainte max : 23.4 N/mm2 (OK S355)
- Coefficient securite : 15.2
- Economies potentielles : 1 077 EUR/mois (-16.7%)

## Structure du projet
Projekt_Maschinenbau/
├── scripts/
│   ├── partie1_FEM/
│   │   ├── poutre_analytique.py
│   │   ├── fem_poutre.py
│   │   └── visualisation_rapport_FEM.py
│   ├── partie2_energie/
│   │   ├── donnees_energie.py
│   │   └── optimisation_energie.py
│   ├── dashboard_combine.py
│   └── rapport_final_bilingue.py
└── outputs/
## Outils / Tools

Python · NumPy · SciPy · Pandas ·
Matplotlib · fpdf2 · VS Code

## Auteur / Autor

Julnior MBOUGUEN NZALI
B.Sc. Maschinenbauingenieur
HTW Saarbrucken