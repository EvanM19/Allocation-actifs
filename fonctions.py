from scipy.optimize import bisect
import plotly.graph_objects as go
import plotly.express as px
import scipy.stats as stats
import pyvinecopulib as pv
import pandas as pd
import cvxpy as cp
import numpy as np

###########################
# Chargement et prétraitement
###########################

def load_data():
    """
    Charge et nettoie les données nécessaires à l’application.
    Returns:
        emissions (pd.DataFrame): Données d’émissions nettoyées.
        prices (pd.DataFrame): Prix mensuels nettoyés.
        marketcap (pd.DataFrame): Capitalisations mensuelles nettoyées.
        debt (pd.DataFrame): Données de dette nettoyées.
    """
    emissions = pd.read_excel("data/processed/panel_regression_emissions.xlsx")
    prices = pd.read_excel("data/processed/mensual_prices.xlsx")
    marketcap = pd.read_excel("data/processed/marketcap.xlsx")
    debt = pd.read_excel("data/processed/debt.xlsx")
    ticker_to_name = dict(zip(emissions["Ticker"], emissions["Entreprise"]))
    prices.rename(columns=ticker_to_name, inplace=True)
    marketcap.rename(columns=ticker_to_name, inplace=True)
    debt.rename(columns=ticker_to_name, inplace=True)
    industry_translation = {
        "Consumer Discretionary": "Consommation discrétionnaire",
        "Basic Materials": "Matériaux de base",
        "Industrials": "Industrie",
        "Financials": "Finances",
        "Technology": "Technologie",
        "Consumer Staples": "Consommation de base",
        "Utilities": "Services publics",
        "Health Care": "Santé",
        "Telecommunications": "Télécommunications",
        "Energy": "Énergie",
        "Real Estate": "Immobilier"}
    emissions["Industrie"] = emissions["Industrie"].replace(industry_translation)
    # Suppression entreprises 'Unibail-Rodamco-Westfield' et 'Stellantis' car pas de données de rendements
    entreprises_to_drop = ["Unibail-Rodamco-Westfield", "Stellantis"]
    emissions = emissions[~emissions["Entreprise"].isin(entreprises_to_drop)]
    emissions.reset_index(drop=True, inplace=True)
    prices = prices.drop(columns=entreprises_to_drop, errors='ignore')
    marketcap = marketcap.drop(columns=entreprises_to_drop, errors='ignore')
    debt = debt.drop(columns=entreprises_to_drop, errors='ignore')
    prices.set_index("Date", inplace=True)
    marketcap = marketcap.iloc[0].to_dict()
    debt = debt.iloc[0].to_dict()

    return emissions, prices, marketcap, debt

def somme_emissions_scope_2024_cac40(df : pd.DataFrame, scope: str) -> int:
    """
    Calcule la somme des émissions pour un scope donné pour l'année 2024.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Les émissions des entreprises du CAC40
    scope : str
        Nom de la colonne scope
    Returns
    -------
    int
        Somme des émissions pour le scope et l'année 2024
    """
    if scope is None:
        raise TypeError("Veuillez choisir un scope valide")
    df_filtre = df[df['Année'] == 2024]
    somme_scope_2024 = int(df_filtre[scope].sum())
    return somme_scope_2024

def somme_emissions_scope_2024_cac40_by_sector(df: pd.DataFrame, scope: str) -> dict:
    """
    Calcule la somme des émissions pour un scope donné pour l'année 2024, par secteur.

    Parameters
    ----------
    df : pandas.DataFrame
        Les émissions des entreprises du CAC40
    scope : str
        Nom de la colonne scope

    Returns
    -------
    dict
        Dictionnaire avec les secteurs comme clés et la somme des émissions comme valeurs
    """
    # Verification des types
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df doit être un pandas DataFrame")
    if not isinstance(scope, str):
        raise TypeError("scope doit être une chaîne de caractères")
    
    df_filtre = df[df['Année'] == 2024]
    somme_scope_2024 = df_filtre.groupby('Industrie')[scope].sum().to_dict()
    
    return {k: int(v) for k, v in somme_scope_2024.items()}
 
def get_entreprises_secteurs(df: pd.DataFrame) -> dict:
    """
    Retourne un dictionnaire avec les secteurs comme clés et les entreprises comme valeurs.
    
    Parameters
    ----------
    df : pandas.DataFrame
        Les émissions des entreprises du CAC40
    
    Returns
    -------
    dict
        Dictionnaire avec les secteurs comme clés et les entreprises comme valeurs
        Format : {secteur: [entreprise1, entreprise2, ...]}
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df doit être un pandas DataFrame")
    
    entreprises_secteurs = {}
    for secteur in df['Industrie'].unique():
        entreprises_secteurs[secteur] = df[df['Industrie'] == secteur]['Entreprise'].unique().tolist()
    
    return entreprises_secteurs

###########################
# Trajectoires de décarbonisation
###########################

def find_trajectory(carbon_budget: int, initial_emissions: int, rate_1: int, years_rate_1: int) -> tuple[int, list[int]]:
    """
    Calcule le taux de décroissance optimal (rate_2) et retourne la liste des émissions annuelles.

    Args:
        carbon_budget (int): Le budget carbone total alloué de 2024 à 2050 (inclus) (en tonnes de CO2).
        initial_emissions (int): Les émissions initiales en 2024 (en tonnes de CO2).
        rate_1 (int): Le premier taux de décroissance annuel appliqué (ex: 10 pour -10%/an).
        years_rate_1 (int): Nombre d'années pour lesquelles rate_1 est appliqué (>=1).

    Returns:
        tuple: (rate_2 optimal, liste des émissions annuelles de 2024 à 2050)
    """
    year_start = 2024
    year_end = 2050
    total_years = year_end - year_start + 1
    years_rate_2 = total_years - years_rate_1

    if rate_1 == 0:
        sum_1 = initial_emissions * years_rate_1
    else:
        sum_1 = initial_emissions * (1 - (1-rate_1/100) ** years_rate_1) / (rate_1/100)

    emissions_transition = initial_emissions * ((1-rate_1/100) ** years_rate_1)

    def equation(rate_2):
        if rate_2 == 0:
            sum_2 = emissions_transition * years_rate_2
        else:
            sum_2 = emissions_transition * (1 - (1-rate_2/100) ** years_rate_2) / (rate_2/100)
        return sum_1 + sum_2 - carbon_budget

    min_val = equation(100)
    max_val = equation(0)
    if min_val * max_val > 0:
        return None, None

    try:
        rate_2 = bisect(equation, 0, 100, xtol=1e-9)
    except Exception:
        return None, None

    # Génération des émissions annuelles
    trajectory = []
    for t in range(years_rate_1):
        trajectory.append(int(initial_emissions * ((1-rate_1/100) ** t)))
    for t in range(years_rate_2):
        trajectory.append(int(emissions_transition * ((1-rate_2/100) ** t)))

    return rate_2, trajectory

###########################
# Projection des émissions
###########################

def stochastic_emissions_sectorial_projection(emissions: pd.DataFrame, scope: str, trajectory_sectorial: dict, teta: float, seed: int) -> pd.DataFrame:
    """
    Projette les émissions de chaque entreprise de 2025 à 2050 en tenant compte de la trajectoire sectorielle et d'un bruit stochastique.
    Args:
        emissions (pd.DataFrame): DataFrame contenant les émissions des entreprises.
        scope (str): Le scope des émissions à projeter (ex: 'Scope 1', 'Scope 2', 'Scope 3').
        trajectory_sectorial (dict): Dictionnaire contenant les trajectoires sectorielles pour chaque secteur.
        teta (float): Coefficient de pondération pour la trajectoire sectorielle.
        seed (int): Graine pour la reproductibilité des résultats.
    Returns:
        emissions_dict (dict): Dictionnaire contenant les projections d'émissions pour chaque année de 2025 à 2050.
    """
    np.random.seed(seed)
    emissions_dict = {year: {} for year in range(2024, 2051)}

    for entreprise in emissions['Entreprise'].unique():
        # Ecart-type des émissions pour l'entreprise et le scope donné
        emissions_entreprise = emissions[emissions['Entreprise'] == entreprise][scope]
        emissions_entreprise = emissions_entreprise.replace(0, 1e-3)
        log_emissions = np.log(emissions_entreprise)
        sigma = log_emissions.std()

        # Secteur de l'entreprise
        secteur = emissions[emissions['Entreprise'] == entreprise]['Industrie'].values[0]

        # Trajectoire sectorielle pour l'entreprise
        trajectory_sectorial_entreprise = trajectory_sectorial[secteur]
        normalized_trajectory_sectorial_entreprise = {k: float(v / trajectory_sectorial_entreprise[2024]) for k, v in trajectory_sectorial_entreprise.items()}

        # Initialisation de la projection pour 2024
        X_t = float(log_emissions.iloc[-1])

        # Log trajectoire idéale de l'entreprise tenant compte de son secteur
        S_t = {k: float(np.log(max(v, 1e-8)*np.exp(X_t))) for k, v in normalized_trajectory_sectorial_entreprise.items()}  
        
        emissions_dict[2024][entreprise] = int(np.exp(X_t))  # Convertir en émissions
        for year in range(2025, 2051):
            X_t_plus_1 = X_t + teta * (S_t[year] - X_t) + sigma * np.random.normal(0, 1)
            emissions_dict[year][entreprise] = int(np.exp(X_t_plus_1))  # Convertir en émissions
            X_t = X_t_plus_1
     
    return emissions_dict

##################
# Simulation des rendements
##################

def mc_copule(rendements, N):
    """Simule des rendements en utilisant une copule."""
    n_months = 12
    means = rendements.mean()
    stds = rendements.std()

    # Transformation en pseudo-uniformes avec marges normales
    u_data = pd.DataFrame()
    for col in rendements.columns:
        u_data[col] = stats.norm.cdf(rendements[col], loc=means[col], scale=stds[col])
    
    # 1. Crée une instance vide avec la bonne dimension
    d = u_data.shape[1]
    copula = pv.Vinecop(d)

    # 2. Contrôles de fit
    controls = pv.FitControlsVinecop(
        family_set=[pv.BicopFamily.gaussian, pv.BicopFamily.clayton,
                    pv.BicopFamily.frank, pv.BicopFamily.gumbel]
    )

    # 3. Ajuste la copule aux données
    copula.select(u_data.values, controls=controls)

    rows = []
    for traj in range(N):
        # Simuler 12 mois de dépendances copulaires
        u_sim = copula.simulate(n_months)

        # Transformation inverse par entreprise
        for j, entreprise in enumerate(rendements.columns):
            sims = stats.norm.ppf(u_sim[:, j], loc=means[entreprise], scale=stds[entreprise])
            sims = np.round(sims, 4)
            for mois, val in enumerate(sims, start=1):
                rows.append((traj, mois, entreprise, float(val)))

    # Résultat final en DataFrame
    rendements_df = pd.DataFrame(rows, columns=["Trajectoire", "Mois", "Entreprise", "Rendement"])

    return rendements_df

def mc_gaussienne(rendements, N, volatility_dict):
    n_months = 12
    
    # Estimation des paramètres gaussiens multivariés
    mu = rendements.mean().values                  # vecteur des moyennes
    Sigma = np.array([[volatility_dict[2025][i][j] for j in rendements.columns] for i in rendements.columns]) # matrice de covariance
    Sigma = Sigma / 12  # Convertir Sigma de annuelle à mensuelle
    entreprises = rendements.columns.tolist()
    n_entreprises = len(entreprises)

    # Tirage Monte Carlo : N trajectoires, 12 mois, corrélé
    # shape = (N, n_months, n_entreprises)
    sims = np.random.multivariate_normal(mu, Sigma, size=N*n_months)
    sims = sims.reshape(N, n_months, n_entreprises)
    sims = np.round(sims, 4)
    rows = []
    for traj in range(N):
        for mois in range(n_months):
            for i, entreprise in enumerate(entreprises):
                rows.append((traj, mois+1, entreprise, float(sims[traj, mois, i])))
    rendements_df = pd.DataFrame(rows, columns=["Trajectoire", "Mois", "Entreprise", "Rendement"])
    
    return rendements_df

def bootstrap(rendements, N): 
    n_months = 12
    entreprises = rendements.columns.tolist()
    n_entreprises = len(entreprises)
    T = len(rendements)
    rows = []

    for traj in range(N):
        # Tirage 12 mois avec remise : on prend un vecteur entier de rendements
        # shape = (n_months, n_entreprises)
        indices = np.random.randint(0, T, size=n_months)
        sims = rendements.iloc[indices].values
        sims = np.round(sims, 4)

        # Transformer en lignes
        for mois in range(n_months):
            for i, entreprise in enumerate(entreprises):
                rows.append((traj, mois+1, entreprise, float(sims[mois, i])))
    rendements_df = pd.DataFrame(rows, columns=["Trajectoire", "Mois", "Entreprise", "Rendement"])

    return rendements_df

###########################
# Méthodes d'optimisation
###########################

def portfolio_emissions(weights : np.array, emissions : dict, marketcap : dict, debt : dict, montant_investi : int) -> float:
    """ Calcule les émissions du portefeuille en fonction des poids, des émissions unitaires, des capitalisations boursières et de la dette.
    Args:
        weights (np.array): Poids des actifs dans le portefeuille.
            Format attendu : {entreprise: poids}.
        emissions (dict): Emissions unitaires des actifs (t CO2eq).
            Format attendu : {entreprise: émissions}.
        marketcap (dict): Capitalisations boursières des actifs.
            Format attendu : {entreprise: capitalisation}.
        debt (dict): Dette des entreprises.
            Format attendu : {entreprise: dette}.
        montant_investi (int): Montant total investi dans le portefeuille.
    Returns:
        float: Emissions du portefeuille (en tonnes de CO2eq).
    """
    return float(np.sum(weights * montant_investi / (np.array(list(marketcap.values())) + np.array(list(debt.values()))) * np.array(list(emissions.values()))))

def portfolio_emissions_cvxpy(weights, emissions: dict, marketcap: dict, debt: dict, montant_investi: int):
    """
    Calcule une expression cvxpy des émissions du portefeuille.

    Args:
        weights: variable cvxpy (vecteur poids du portefeuille).
        emissions (dict): émissions unitaires par entreprise.
        marketcap (dict): capitalisations boursières par entreprise.
        debt (dict): dettes par entreprise.
        montant_investi (int): montant total investi.

    Returns:
        cvxpy.Expression: expression linéaire des émissions totales du portefeuille.
    """
    marketcap_arr = np.array(list(marketcap.values()))
    debt_arr = np.array(list(debt.values()))
    emissions_arr = np.array(list(emissions.values()))

    # Calcul du facteur d'émission ajusté par capitalisation + dette
    facteur = montant_investi / (marketcap_arr + debt_arr)

    # Expression linéaire des émissions
    return weights @ (facteur * emissions_arr)

def exclude_top_k_and_optimize(emissions : dict, volatilite : dict, benchmark_weights : dict, marketcap : dict, debt :  dict, K : int, montant_investi : int, entreprises_secteurs : dict, deviation_sectorielle : int, previous_best_weights : dict) -> tuple[dict, dict, dict]:
    """
    Exclut les K entreprises les plus polluantes et optimise le portefeuille pour minimiser la tracking error
    ex-ante, sous contraintes :
        - Somme des poids = 1
        - Poids dans [0, 1]
        - Exclusion des K entreprises les plus polluantes
    Args:
        emissions (dict): Emissions unitaires des actifs (t CO2eq).
            Format attendu : {année: {entreprise: émissions}}.
        volatilite (dict): Matrice de variance-covariance (n x n).
            Format attendu : {année: {entreprise1: {entreprise2: covariance}}}.
        benchmark_weights (dict): Poids du benchmark.
            Format attendu : {entreprise: poids}.
        marketcap (dict): Capitalisations boursières des actifs.
            Format attendu : {entreprise: capitalisation}.
        debt (dict): Dette des entreprises.
            Format attendu : {entreprise: dette}.
        K (int): Nombre d'entreprises à exclure.
        montant_investi (int): Montant total investi dans le portefeuille.
        entreprises_secteurs (dict): Dictionnaire des entreprises par secteur.
            Format attendu : {secteur: [entreprise1, entreprise2, ...]}.
    deviation_sectorielle (int): Deviation sectorielle.
    previous_best_weights (dict): Poids optimaux précédents.
    Returns:
        tuple: (best_weights, tracking_error, emissions_portfolio).
            - best_weights (dict): Poids optimaux après optimisation.
                Format attendu : {année : {entreprise: poids}}.
            - tracking_error (dict) : Tracking error ex-ante obtenue.
                Format attendu : {année: erreur}.
            - emissions_portfolio (dict): Emissions du portefeuille optimisé.
                Format attendu : {année: émissions}.
    """
    best_weights = {}
    tracking_error = {}
    emissions_portfolio = {}

    for year in emissions.keys():
        if year == 2024:
            continue

        emissions_year = emissions[year]
        entreprises = list(emissions_year.keys())
        n = len(entreprises)

        # Calcul des émissions financées unitaires
        emissions_financees = {}
        for entreprise_one in entreprises:
            weight = np.zeros(n)
            weight[entreprises.index(entreprise_one)] = 1
            emissions_financees[entreprise_one] = portfolio_emissions(weight, emissions_year, marketcap, debt, montant_investi)

        # Exclusion des K entreprises les plus émettrices
        indices_to_exclude = sorted(emissions_financees, key=emissions_financees.get, reverse=True)[:K]
        exclusion_mask = np.array([1.0 if e not in indices_to_exclude else 0.0 for e in entreprises])
        benchmark_vec = np.array([benchmark_weights[e] for e in entreprises])

        # Variable d'optimisation
        w = cp.Variable(n)

        # Fonction objectif
        cov_matrix = np.array([
            [volatilite[year][e1][e2] for e2 in entreprises]
            for e1 in entreprises
        ])
        diff = w - benchmark_vec

        def sectorial_deviation_constraint(w : cp.Variable):
            """Calcule l'écart des pondérations sectorielles entre le portefeuille et le benchmark.
            Args:
                w (cp.Variable): Variable d'optimisation des poids du portefeuille.
            Returns:
                dict: Dictionnaire des poids sectoriels du portefeuille.
            Format : {secteur: poids}.
            """
            portfolio_sector_weights = {}
            previous_portfolio_sector_weights = {}
            all_entreprises = list(emissions_year.keys())
            for secteur, entreprises in entreprises_secteurs.items():
                portfolio_sector_weights[secteur] = cp.sum(cp.multiply(w, [1 if e in entreprises else 0 for e in all_entreprises]))
                previous_portfolio_sector_weights[secteur] = sum(previous_best_weights.get(e, 0) for e in entreprises)
            return {
                secteur: 100 * cp.abs(portfolio_sector_weights[secteur] - previous_portfolio_sector_weights[secteur])
                            / previous_portfolio_sector_weights[secteur]
                for secteur in entreprises_secteurs.keys()
            }
        
        # Contraintes
        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            w <= exclusion_mask
            ]
        
        # Calcul des écarts sectoriels absolus
        sectorial_deviation = sectorial_deviation_constraint(w)

        # Ajout contrainte
        for secteur, deviation in sectorial_deviation.items():
            constraints.append(deviation <= deviation_sectorielle)

        objective = cp.Minimize(cp.quad_form(diff, cov_matrix))

        # Résolution
        problem = cp.Problem(objective, constraints)
        try:
            problem.solve(solver=cp.ECOS)
        except cp.SolverError:
            problem.solve(solver=cp.SCS)

        # Traitement des résultats
        if w.value is not None:
            w_opt = w.value.clip(0, 1)
            best_weights[int(year)] = {
                entreprise: float(np.round(w_opt[i], 4))
                for i, entreprise in enumerate(entreprises)
            }
            # previous_best_weights = best_weights[int(year)] # Si on considère la déviation sectorielle d'une année a l'autre

            te = np.sqrt((w_opt - benchmark_vec) @ cov_matrix @ (w_opt - benchmark_vec))

            tracking_error[int(year)] = float(np.round(te, 4))
            emissions_portfolio[int(year)] = float(np.round(
                portfolio_emissions(w_opt, emissions_year, marketcap, debt, montant_investi), 4))
        else:
            best_weights[int(year)] = {entreprise: np.nan for entreprise in entreprises}
            tracking_error[int(year)] = np.nan
            emissions_portfolio[int(year)] = np.nan

    return best_weights, tracking_error, emissions_portfolio

def optimize_with_global_emission_constraint(emissions : dict, volatilite : dict, trajectory : dict, benchmark_weights : dict, marketcap : dict, debt :dict, montant_investi : int, entreprises_secteurs : dict, deviation_sectorielle : int, previous_best_weights : dict) -> tuple[dict, dict, dict]:
    """
    Optimise le portefeuille pour minimiser la tracking error ex-ante, sous contraintes :
        - Somme des poids = 1
        - Poids dans 0-1
        - Emissions du portefeuille inférieures à celles de la trajectoire
    Args:
        emissions (dict): Emissions unitaires des actifs (t CO2eq).
            Format attendu : {année: {entreprise: émissions}}.
        volatilite (dict): Matrice de variance-covariance (n x n).
            Format attendu : {année: {entreprise1: {entreprise2: covariance}}}.
        trajectory (dict): Trajectoire d'émissions à respecter.
            Format attendu : {année: émissions}.
        benchmark_weights (dict): Poids du benchmark.
            Format attendu : {entreprise: poids}.
        marketcap (dict): Capitalisations boursières des actifs.
            Format attendu : {entreprise: capitalisation}.
        debt (dict): Dette des entreprises.
            Format attendu : {entreprise: dette}.
        montant_investi (int): Montant total investi dans le portefeuille.
        entreprises_secteurs (dict): Dictionnaire des entreprises par secteur.
            Format attendu : {secteur: [entreprise1, entreprise2, ...]}.
    deviation_sectorielle (int): Deviation sectorielle.
    previous_best_weights (dict): Poids optimaux précédents.
    Returns:
        tuple: (best_weights, tracking_error, emissions_portfolio)
            - best_weights (dict): Poids optimaux après optimisation.
                Format attendu : {année : {entreprise: poids}}.
            - tracking_error (dict): Tracking error ex-ante obtenue.
                Format attendu : {année: erreur}.
            - emissions_portfolio (dict): Emissions du portefeuille optimisé.
                Format attendu : {année: émissions}.
    """
    best_weights = {}
    tracking_error = {}
    emissions_portfolio = {}
    n_entreprises = len(emissions[list(emissions.keys())[0]])

    normalize_trajectory = {year: float(trajectory[year] / trajectory[2024]) for year in trajectory.keys()}
    emissions_reference = portfolio_emissions(
        np.array(list(benchmark_weights.values())),
        emissions[2024],
        marketcap,
        debt,
        montant_investi
    )
    reference_trajectory = {year: float(round(emissions_reference * normalize_trajectory[year], 4)) for year in normalize_trajectory.keys()}

    for year in emissions.keys():
        if year == 2024:
            continue

        emissions_year = emissions[year]
        reference_emissions_year = reference_trajectory[year]
        entreprises = list(emissions_year.keys())
        n = len(entreprises)

        # Variable de décision
        w = cp.Variable(n_entreprises)

        # Contraintes
        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            w <= 1,
            # Emissions du portefeuille <= trajectoire cible
            portfolio_emissions_cvxpy(w, emissions_year, marketcap, debt, montant_investi) <= reference_emissions_year
        ]

        def sectorial_deviation_constraint(w : cp.Variable):
            """Calcule l'écart des pondérations sectorielles entre le portefeuille et le benchmark.
            Args:
                w (cp.Variable): Variable d'optimisation des poids du portefeuille.
            Returns:
                dict: Dictionnaire des poids sectoriels du portefeuille.
            Format : {secteur: poids}.
            """
            portfolio_sector_weights = {}
            previous_portfolio_sector_weights = {}
            all_entreprises = list(emissions_year.keys())
            for secteur, entreprises in entreprises_secteurs.items():
                portfolio_sector_weights[secteur] = cp.sum(cp.multiply(w, [1 if e in entreprises else 0 for e in all_entreprises]))
                previous_portfolio_sector_weights[secteur] = sum(previous_best_weights.get(e, 0) for e in entreprises)
            return {
                secteur: 100 * cp.abs(portfolio_sector_weights[secteur] - previous_portfolio_sector_weights[secteur])
                            / max(previous_portfolio_sector_weights[secteur], 1e-6)  # éviter division par zéro
                for secteur in entreprises_secteurs.keys()
            }
                
        benchmark_vec = np.array(list(benchmark_weights.values()))

        # Objectif
        cov_matrix = np.array([
            [volatilite[year][e1][e2] for e2 in entreprises]
            for e1 in entreprises
        ])
        diff = w - benchmark_vec
        objective = cp.Minimize(cp.quad_form(diff, cov_matrix))

        # Calcul des écarts sectoriels absolus
        sectorial_deviation = sectorial_deviation_constraint(w)

        # Ajout contrainte
        for secteur, deviation in sectorial_deviation.items():
            constraints.append(deviation <= deviation_sectorielle)

        # Problème d'optimisation
        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.ECOS)
        except:
            prob.solve(solver=cp.SCS)

        # Traitement des résultats
        if w.value is not None:
            w_opt = w.value.clip(0, 1)
            best_weights[int(year)] = {
                entreprise: float(np.round(w_opt[i], 4))
                for i, entreprise in enumerate(entreprises)
            }
            # previous_best_weights = best_weights[int(year)] # Si on considère la déviation sectorielle d'une année a l'autre
            te = np.sqrt((w_opt - benchmark_vec) @ cov_matrix @ (w_opt - benchmark_vec))

            tracking_error[int(year)] = float(np.round(te, 4))
            emissions_portfolio[int(year)] = float(np.round(
                portfolio_emissions(w_opt, emissions_year, marketcap, debt, montant_investi), 4))
        else:
            best_weights[int(year)] = {entreprise: np.nan for entreprise in entreprises}
            tracking_error[int(year)] = np.nan
            emissions_portfolio[int(year)] = np.nan

    return best_weights, tracking_error, emissions_portfolio

def optimize_with_sectorial_emission_constraint(emissions : dict, volatilite : dict, trajectory : dict, benchmark_weights : dict, marketcap : dict, debt :dict, entreprises_secteurs :dict, montant_investi : int, deviation_sectorielle : int, previous_best_weights : dict) -> tuple[dict, dict, dict]:
    """
    Optimise le portefeuille pour minimiser la tracking error ex-ante, sous contraintes :
        - Somme des poids = 1
        - Poids dans 0-1
        - Emissions du portefeuille inférieures à celles de la trajectoire sectorielle
    Args:
        emissions (dict): Emissions unitaires des actifs (t CO2eq).
            Format attendu : {année: {entreprise: émissions}}.
        volatilite (dict): Matrice de variance-covariance (n x n).
            Format attendu : {année: {entreprise1: {entreprise2: covariance}}}.
        trajectory (dict): Trajectoire d'émissions à respecter.
            Format attendu : {secteur : {année: émissions}}.
        benchmark_weights (dict): Poids du benchmark.
            Format attendu : {entreprise: poids}.
        marketcap (dict): Capitalisations boursières des actifs.
            Format attendu : {entreprise: capitalisation}.
        debt (dict): Dette des entreprises.
            Format attendu : {entreprise: dette}.
        entreprises_secteurs (dict): Dictionnaire des entreprises par secteur.
            Format attendu : {secteur: [entreprise1, entreprise2, ...]}.
        montant_investi (int): Montant total investi dans le portefeuille.
        deviation_sectorielle (int): Deviation sectorielle.
        previous_best_weights (dict): Poids optimaux précédents.
    Returns:
        tuple: (best_weights, tracking_error, emissions_portfolio)
            - best_weights (dict): Poids optimaux après optimisation.
                Format attendu : {année : {entreprise: poids}}.
            - tracking_error (dict): Tracking error ex-ante obtenue.
                Format attendu : {année: erreur}.
            - emissions_portfolio (dict): Emissions du portefeuille optimisé.
                Format attendu : {année: émissions}.
    """
    best_weights = {}
    tracking_error = {}
    emissions_portfolio = {}
    n_entreprises = len(emissions[list(emissions.keys())[0]])
    entreprises_list = list(emissions[list(emissions.keys())[0]].keys())

    # Normalisation de la trajectoire sectorielle
    normalize_trajectory = {
        secteur: {year: float(trajectory[secteur][year] / trajectory[secteur][2024]) for year in trajectory[secteur].keys()}
        for secteur in trajectory.keys()
    }

    # Poids du benchmark sous forme vectorielle
    benchmark_vector = np.array([benchmark_weights[ent] for ent in entreprises_list])

    # Calcul des émissions de référence par secteur
    sectorial_benchmark_weights = {}
    for secteur in normalize_trajectory.keys():
        weights_sector = np.array([
            benchmark_weights[ent] if ent in entreprises_secteurs[secteur] else 0
            for ent in entreprises_list
        ])
        sectorial_benchmark_weights[secteur] = weights_sector

    emissions_reference = {
        secteur: portfolio_emissions(
            sectorial_benchmark_weights[secteur], 
            emissions[2024], 
            marketcap, 
            debt, 
            montant_investi
        )
        for secteur in normalize_trajectory.keys()
    }

    reference_trajectory = {
        secteur: {
            year: float(round(emissions_reference[secteur] * normalize_trajectory[secteur][year], 4))
            for year in normalize_trajectory[secteur].keys()
        }
        for secteur in normalize_trajectory.keys()
    }

    for year in emissions.keys():
        if year == 2024:
            continue

        emissions_year = emissions[year]
        entreprises = list(emissions_year.keys())
        n = len(entreprises)

        # Variables cvxpy
        w = cp.Variable(n_entreprises)

        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            w <= 1
        ]

        def sectorial_deviation_constraint(w : cp.Variable):
            """Calcule l'écart des pondérations sectorielles entre le portefeuille et le benchmark.
            Args:
                w (cp.Variable): Variable d'optimisation des poids du portefeuille.
            Returns:
                dict: Dictionnaire des poids sectoriels du portefeuille.
            Format : {secteur: poids}.
            """
            portfolio_sector_weights = {}
            previous_portfolio_sector_weights = {}
            all_entreprises = list(emissions_year.keys())
            for secteur, entreprises in entreprises_secteurs.items():
                portfolio_sector_weights[secteur] = cp.sum(cp.multiply(w, [1 if e in entreprises else 0 for e in all_entreprises]))
                previous_portfolio_sector_weights[secteur] = sum(previous_best_weights.get(e, 0) for e in entreprises)
            return {
                secteur: 100 * cp.abs(portfolio_sector_weights[secteur] - previous_portfolio_sector_weights[secteur])
                            / max(previous_portfolio_sector_weights[secteur], 1e-6)  # éviter division par zéro
                for secteur in entreprises_secteurs.keys()
            }
        
        # Contrainte d'émissions sectorielles
        facteur = montant_investi / (
            np.array([marketcap[ent] for ent in entreprises_list]) +
            np.array([debt[ent] for ent in entreprises_list])
        )
        emissions_arr = np.array([emissions_year[ent] for ent in entreprises_list])

        for secteur in normalize_trajectory.keys():
            # Masque secteur : 1 si entreprise dans secteur, 0 sinon
            mask = np.array([1 if ent in entreprises_secteurs[secteur] else 0 for ent in entreprises_list])
            # Poids sectoriels * facteur * émissions
            emissions_portefeuille_secteur = cp.sum(cp.multiply(cp.multiply(w, mask), facteur * emissions_arr))
            constraints.append(emissions_portefeuille_secteur <= reference_trajectory[secteur][year])

         # Objectif
        cov_matrix = np.array([
            [volatilite[year][e1][e2] for e2 in entreprises]
            for e1 in entreprises
        ])
        diff = w - benchmark_vector
        objective = cp.Minimize(cp.quad_form(diff, cov_matrix))

        # Calcul des écarts sectoriels absolus
        sectorial_deviation = sectorial_deviation_constraint(w)

        # Ajout contrainte
        for secteur, deviation in sectorial_deviation.items():
            constraints.append(deviation <= deviation_sectorielle)

        # Problème d'optimisation
        prob = cp.Problem(objective, constraints)
        try:
            prob.solve(solver=cp.ECOS)
        except:
            prob.solve(solver=cp.SCS)

        # Traitement des résultats
        if w.value is not None:
            w_opt = w.value.clip(0, 1)
            best_weights[int(year)] = {
                entreprise: float(np.round(w_opt[i], 4))
                for i, entreprise in enumerate(entreprises)
            }
            # previous_best_weights = best_weights[int(year)] # Si on considère la déviation sectorielle d'une année a l'autre
            te = np.sqrt((w_opt - benchmark_vector) @ cov_matrix @ (w_opt - benchmark_vector))

            tracking_error[int(year)] = float(np.round(te, 4))
            emissions_portfolio[int(year)] = float(np.round(
                portfolio_emissions(w_opt, emissions_year, marketcap, debt, montant_investi), 4))
        else:
            best_weights[int(year)] = {entreprise: np.nan for entreprise in entreprises}
            tracking_error[int(year)] = np.nan
            emissions_portfolio[int(year)] = np.nan

    return best_weights, tracking_error, emissions_portfolio

###############
# Graphiques
###############

def risk_metrics(best_weights_methods, rendements_df, benchmark_weights, alpha=0.05, rf=0.03):
    """
    Calcule les métriques de risque (VaR, ES, Volatilité, Sharpe, Beta, Alpha)

    Retourne un dictionnaire de métriques par méthode et par année. 

    Paramètres
    ----------
    best_weights_methods : dict
        {method : {annee : {entreprise : poids}}}
    rendements_df : pd.DataFrame
        Colonnes = ["Trajectoire", "Mois", "Entreprise", "Rendement"]
    benchmark_weights : dict
        Pondération du benchmark {entreprise : poids}.
    alpha : float, optional
        Niveau de confiance pour la VaR (par défaut 0.05 -> 5%).
    rf : float, optional
        Taux sans risque pour le Sharpe ratio (par défaut 0.03).
    """
    # --- Fonction rendement annuel ---
    def rendement_annuel(rendements_mensuels: np.ndarray):
        return np.prod(1 + rendements_mensuels) - 1

    # --- Calcul rendements annuels par méthode ---
    rendements_annuels = {}
    rendements_mensuels = {}
    rng = np.random.default_rng(42)  # générateur aléatoire (seed pour reproductibilité)
    poids_benchmark = pd.Series(benchmark_weights)

    for method, dico in best_weights_methods.items():
        rendements_annuels[method] = {}
        rendements_mensuels[method] = {}

        for annee, dico_annee in dico.items():
            rendements_mensuels[method][annee] = {}
            poids_portefeuille = pd.Series(dico_annee)

            if poids_portefeuille.isna().all():
                continue

            # --- Tirage aléatoire des trajectoires directement dans rendements_df ---
            toutes_traj = rendements_df["Trajectoire"].unique()
            if len(toutes_traj) >= 1000:
                traj_choisies = rng.choice(toutes_traj, size=1000, replace=False)
            else:
                traj_choisies = toutes_traj  # si <1000 dispo
            
            df = rendements_df[rendements_df["Trajectoire"].isin(traj_choisies)].copy()
            df = df.merge(poids_portefeuille.rename("Poids Portefeuille"), left_on="Entreprise", right_index=True, how="left")
            df = df.merge(poids_benchmark.rename("Poids Benchmark"), left_on="Entreprise", right_index=True, how="left")
            df["Rendement_portefeuille"] = df["Rendement"] * df["Poids Portefeuille"]
            df["Rendement_benchmark"] = df["Rendement"] * df["Poids Benchmark"]

            mensuels_portefeuille = df.groupby(["Trajectoire", "Mois"])["Rendement_portefeuille"].sum().reset_index()
            mensuels_benchmark = df.groupby(["Trajectoire", "Mois"])["Rendement_benchmark"].sum().reset_index()

            annuels_portefeuille = mensuels_portefeuille.groupby("Trajectoire")["Rendement_portefeuille"].apply(
                lambda x: rendement_annuel(x.to_numpy())
            )

            rendements_annuels[method][annee] = annuels_portefeuille.to_numpy()
            rendements_mensuels[method][annee]["Portefeuille"] = mensuels_portefeuille["Rendement_portefeuille"].to_numpy()
            rendements_mensuels[method][annee]["Benchmark"] = mensuels_benchmark["Rendement_benchmark"].to_numpy()

    # VaR, ES, Volatilité, Sharpe, Beta, Alpha, prime de risque par année et méthode
    var_annuels = {}
    es_annuels = {}
    vol_annuels = {}
    sharpe_annuels = {}
    beta_annuels = {}
    alpha_annuels = {}
    prime_annuels = {}

    for method, dico in rendements_annuels.items():
        var_annuels[method] = {}
        es_annuels[method] = {}
        vol_annuels[method] = {}
        sharpe_annuels[method] = {}
        beta_annuels[method] = {}
        alpha_annuels[method] = {}
        prime_annuels[method] = {}

        for annee, r_array_annee in dico.items():
            if len(r_array_annee) == 0:
                continue

            # ---- Calcul VaR, ES, Vol, Sharpe ----
            var = np.quantile(r_array_annee, alpha)
            es = r_array_annee[r_array_annee <= var].mean()
            vol = np.std(r_array_annee)
            sharpe = (np.mean(r_array_annee) - rf) / vol if vol != 0 else 0

            var_annuels[method][annee] = var * 100  # en %
            es_annuels[method][annee] = es * 100  # en %
            vol_annuels[method][annee] = vol * 100  # en %
            sharpe_annuels[method][annee] = sharpe

            # ---- Calcul Coefficients FAMA FRENCH ----
            poids_portefeuille = pd.Series(best_weights_methods[method][annee])
            if poids_portefeuille.isna().all():
                continue

            R_p = rendements_mensuels[method][annee]["Portefeuille"].reshape((12, 1000), order='F') # Colonnes = trajectoires, lignes = mois
            R_b = rendements_mensuels[method][annee]["Benchmark"].reshape((12, 1000), order='F')

            beta_list = []
            alpha_list = []
            prime_list = []
            for i in range(R_p.shape[1]):
                R_p_i = R_p[:, i]
                R_b_i = R_b[:, i]

                cov = np.cov(R_p_i, R_b_i)[0, 1]
                var_bench = np.var(R_b_i)
                beta = cov / var_bench if var_bench != 0 else np.nan
                # Conversion du taux sans risque annuel en mensuel
                rf_monthly = (1 + rf)**(1/12) - 1
                alpha_val = np.mean(R_p_i) - (rf_monthly + beta * (np.mean(R_b_i) - rf_monthly)) if not np.isnan(beta) else np.nan
                # Prime de risque annuelle
                prime_val = (rendement_annuel(R_p_i) - rendement_annuel(R_b_i))*100

                beta_list.append(beta)
                alpha_list.append(alpha_val)
                prime_list.append(prime_val)

            beta_annuels[method][annee] = np.mean(beta_list)
            alpha_annuels[method][annee] = np.mean(alpha_list)
            prime_annuels[method][annee] = np.mean(prime_list)

            # Test statistique 
            alpha_array = np.array(alpha_list)
            beta_array = np.array(beta_list)
            prime_array = np.array(prime_list)
            N = len(alpha_array)

            t_stat_alpha, p_value_alpha = stats.ttest_1samp(alpha_array, popmean=0)
            t_stat_beta, p_value_beta = stats.ttest_1samp(beta_array, popmean=0)
            t_stat_prime, p_value_prime = stats.ttest_1samp(prime_array, popmean=0)

            if p_value_alpha > 0.05:
                print(f"Méthode: {method}, Année: {annee}, Alpha moyen: {alpha_annuels[method][annee]:.4f}, p-value: {p_value_alpha:.4f}")
            elif p_value_beta > 0.05:
                print(f"Méthode: {method}, Année: {annee}, Beta moyen: {beta_annuels[method][annee]:.4f}, p-value: {p_value_beta:.4f}")
            elif p_value_prime > 0.05:
                print(f"Méthode: {method}, Année: {annee}, Prime moyen: {prime_annuels[method][annee]:.4f}, p-value: {p_value_prime:.4f}")

    return var_annuels, es_annuels, vol_annuels, sharpe_annuels, beta_annuels, alpha_annuels, prime_annuels

def plot_sector_gap_matrix_by_year(entreprises_secteurs, best_weights_methods, cac40_weights, method):
    """Génère une matrice des écarts de pondération sectorielle par année."""
    secteurs = sorted(entreprises_secteurs.keys())
    annees = sorted(best_weights_methods[method].keys())

    # Initialisation de la matrice (annees x secteurs)
    matrix = []
    for annee in annees:
        portfolio = best_weights_methods[method][annee]
        optimal_sector_weights = {
            secteur: sum(portfolio.get(e, 0) for e in entreprises)
            for secteur, entreprises in entreprises_secteurs.items()
        }
        benchmark_sector_weights = {
            secteur: sum(cac40_weights.get(e, 0) for e in entreprises)
            for secteur, entreprises in entreprises_secteurs.items()
        }
        row = [(optimal_sector_weights[secteur] - benchmark_sector_weights[secteur]) / benchmark_sector_weights[secteur] * 100
            if benchmark_sector_weights[secteur] != 0 else 0  # éviter division par 0
            for secteur in secteurs
        ]
        matrix.append(row)

    # Trouver min et max absolus pour symétrie autour de 0
    abs_max = max(abs(row_val) for row in matrix for row_val in row)

    # Définir une colorscale centrée sur 0 avec blanc au centre
    colorscale = [
        [0.0, "#000000"],  # négatif fort → noir
        [0.5, "#ffffff"],  # 0 = blanc
        [1.0, "#8c6a2e"]   # positif fort → marron foncé
    ]

    # Création de la heatmap
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=secteurs,
            y=annees,
            colorscale=colorscale,
            zmin=-abs_max,
            zmax=abs_max,
            zmid=0,
            text=[[f"{val:.2f}%" for val in row] for row in matrix],
            texttemplate="%{text}",
            hovertemplate="Année : %{y}<br>Secteur : %{x}<br>Écart : %{z:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Évolution temporelle de la déviation sectorielle - méthode : {method}",
        xaxis_title="Secteurs",
        yaxis_title="Années",
        template="plotly_white",
        legend=dict(
            orientation="v",
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)"
        )
    )
    return fig

def plot_sector_gap_evolution(entreprises_secteurs, best_weights_methods, cac40_weights, secteur):
    """
    Génère un graphique en courbes montrant l’évolution des écarts
    de pondération d’un secteur donné entre différents portefeuilles optimisés et le benchmark (CAC40)
    et pour les 3 méthodes implémentées.
    """
    annees = sorted(next(iter(best_weights_methods.values())).keys())
    methods = best_weights_methods.keys()

    # Définition des couleurs par méthode
    colors = {
        "Exclusion": "#c4c4c4",             # Gris moyen
        "Globale": "#404140",    # Gris anthracite
        "Sectorielle": "#bd8e43" # Doré
    }

    # Pondération benchmark fixe
    entreprises_du_secteur = entreprises_secteurs[secteur]
    benchmark_weight = sum(cac40_weights.get(e, 0) for e in entreprises_du_secteur)

    fig = go.Figure()

    for method in methods:
        ecarts = []
        for annee in annees:
            portfolio = best_weights_methods[method][annee]
            poids_secteur = sum(portfolio.get(e, 0) for e in entreprises_du_secteur)
            # Écart relatif en %
            if benchmark_weight != 0:
                ecart = (poids_secteur - benchmark_weight) / benchmark_weight * 100
            else:
                ecart = 0  # ou np.nan si tu préfères ignorer
            ecarts.append(ecart)

        fig.add_trace(go.Scatter(
            x=annees,
            y=ecarts,
            mode='lines+markers',
            name=method,
            line=dict(color=colors.get(method, "#000000"))  # couleur selon le dictionnaire, noir par défaut
        ))

    fig.update_layout(
        title=f"Évolution temporelle de la déviation sectorielle par méthode d'optimisation - secteur : {secteur}",
        xaxis_title="Années",
        yaxis_title="Déviation sectorielle (%)",
        template="plotly_white",
        legend_title="Méthodes",
        legend=dict(
            orientation="v",
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)"
        )
    )

    return fig

def plot_sector_weights_comparison(entreprises_secteurs, best_weights_methods, cac40_weights, annee):
    """
    Compare les pondérations sectorielles d’un portefeuille optimisé avec le benchmark (CAC40) 
    pour une année donnée, et génère un graphique à barres groupées.
    """
    secteurs = sorted(entreprises_secteurs.keys())
    data = []

    # Définition des couleurs par méthode
    colors = {
        "Benchmark": "#f0f0f0",             # Gris clair pour le benchmark
        "Exclusion": "#c4c4c4",             # Gris moyen
        "Globale": "#404140",    # Gris anthracite
        "Sectorielle": "#bd8e43" # Doré
    }

    # Pondérations benchmark (fixes)
    benchmark_weights = {
        secteur: sum(cac40_weights.get(e, 0) for e in entreprises_secteurs[secteur])
        for secteur in secteurs
    }

    for secteur in secteurs:
        data.append({
            'Secteur': secteur,
            'Méthode': 'Benchmark',
            'Pondération (%)': benchmark_weights[secteur] * 100
        })

    # Pondérations par méthode
    for method in ['Exclusion', 'Globale', 'Sectorielle']:
        portfolio = best_weights_methods[method][annee]
        for secteur in secteurs:
            poids = sum(portfolio.get(e, 0) for e in entreprises_secteurs[secteur])
            data.append({
                'Secteur': secteur,
                'Méthode': method,
                'Pondération (%)': poids * 100
            })

    df = pd.DataFrame(data)

    # Graphique avec barres groupées
    fig = px.bar(
        df,
        x="Secteur",
        y="Pondération (%)",
        color="Méthode",
        barmode="group",
        title=f"Pondérations sectorielles par méthode d'optimisation - année : {annee}",
        height=500, 
        color_discrete_map=colors
    )

    fig.update_layout(
        xaxis_title="Secteurs",
        yaxis_title="Pondération (%)",
        template="plotly_white",
        legend_title="Méthodes",
        legend=dict(
            orientation="v",
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)"
        )
    )

    return fig
