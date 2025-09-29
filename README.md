# 🌍 Portefeuille CAC40 aligné sur les accords de Paris

## 📌 Description
Ce projet propose un cadre pour la **construction de portefeuilles répliquant le CAC40** tout en respectant les **objectifs de neutralité carbone** définis par les **accords de Paris**.  

Il combine :
- Des données financières (prix, capitalisation, dette, chiffre d'affaires) 
- Des données d’émissions de CO₂ (scope 1, 2, 3) 
- Des méthodes statistiques et économétriques pour l’estimation des valeurs manquantes
- Une interface interactive via **Streamlit** pour l’optimisation des portefeuilles et la visualisation des résultats  (émissions, pondérations, ...) et des métriques de risques (Tracking Error, VaR, Beta, stress tests, ...)

---

## 📂 Structure du projet

```
code/
│── data/                           # Données financières et environnementales
│   ├── processed/                   # Données traitées
│   │   ├── mc_copule_returns.csv     # Simulation de 10000 trajectoires de rendements (copules vines)
│   │   ├── mc_gaussienne_returns.csv     # Simulation de 10000 trajectoires de rendements (gaussienne multivariée)
│   │   ├── bootstrap_returns.csv     # Simulation de 10000 trajectoires de rendements (bootstrap)
│   │   ├── debt.xlsx                # Dette des entreprises (01/01/2025)
│   │   ├── marketcap.xlsx           # Capitalisations boursières (01/01/2025)
│   │   ├── mean_imputation_emissions.xlsx   # Estimations via intensité carbone moyenne
│   │   ├── mensual_prices.xlsx      # Prix mensuels (2015–2025)
│   │   ├── panel_regression_emissions.xlsx # Estimations via régression en panel
│   ├── raw/
│   │   └── emissions.xlsx           # Données d’émissions brutes (scope 1, 2, 3)
│   ├── descriptive_statistics.ipynb # Analyse descriptive des émissions
│   └── import.ipynb                 # Import Yahoo Finance (prix, dette, market cap)
│
│── docs/                            # Documentation et références
│   ├── Bolton et al. (2022) - Net-zero carbon portfolio alignment
│   ├── Le Guenedal & Roncalli (2022) - Portfolio construction with climate risk
│   ├── GIEC (2021) - 6ème rapport d’évaluation
│   ├── Kitching (2015) - Sectoral Decarbonization Approach
│   └── Rapport interne (MOREAU Evan)
│
│── missing_value_estimation/        # Estimation des valeurs manquantes
│   ├── mean_imputation.ipynb        # Méthode par intensité carbone moyenne
│   ├── panel_regression.ipynb       # Méthode par régression en panel
│   └── performance_comparison.ipynb # Comparaison des méthodes (MAE, SMAPE, R²)
│
│── app.py                           # Interface Streamlit
│── fonctions.py                     # Fonctions principales :
│       - Chargement & prétraitement
│       - Trajectoires de décarbonisation
│       - Projection des émissions
│       - Simulation des rendements
│       - Allocation & optimisation de portefeuille
│       - Analyse de portefeuille (émissions, pondérations, métriques risques)
│── main.py                          # Point d’entrée (lancement de l’interface)
│── requirements.txt                  # Dépendances Python
```

---

## 🚀 Installation

**Créer un environnement virtuel et installer les dépendances**
```bash
python -m venv venv
source venv/bin/activate         # Linux/Mac
       venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

---

## ▶️ Utilisation

Lancer l’interface Streamlit : avec le fichier main.py ou entrer dans le terminal la commande
```bash
streamlit run main.py
```


Cela ouvre une interface web interactive permettant de :

- Ajuster les paramètres et sélectionner différentes hypothèses
- Définir et visualiser ses propres trajectoires de décarbonisation
- Évaluer la qualité de réplication et les émissions des portefeuilles selon plusieurs approches : exclusion, contrainte globale ou contrainte sectorielle
- Comparer les métriques de risque (VaR, CVaR, bêta, volatilité, etc.)
- Réaliser des stress tests
- Explorer en détail l’évolution des portefeuilles, notamment la variation des pondérations dans le temps, selon la méthode d’optimisation et le secteur d’activité

---

## 📖 Références
Le projet s’appuie sur la littérature scientifique et les rapports suivants :  
- **Bolton, Kacperczyk & Samama (2022)** – *Net-zero carbon portfolio alignment*  
- **Le Guenedal & Roncalli (2022)** – *Portfolio construction with climate risk measures*  
- **GIEC (2021)** – *Sixième rapport d’évaluation*  
- **Kitching (2015)** – *Sectoral Decarbonization Approach*  
- **Rapport interne (MOREAU Evan)**  
