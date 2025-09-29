from pypfopt import expected_returns, risk_models
import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import numpy as np
import fonctions
import base64


###################################
# Chargement et assignement des données
###################################

emissions, prices, marketcap, debt = fonctions.load_data()
investment_amount = 1000000
cac40_weights = {entreprise: float(round(capitalisation / sum(marketcap.values()),4)) for entreprise, capitalisation in marketcap.items()}
entreprises_secteurs = fonctions.get_entreprises_secteurs(emissions)
data_sectorial_trajectory = pd.DataFrame({
        "Secteurs": emissions['Industrie'].unique(),
        "Taux": [5, 6, 5, 8, 10, 7, 4, 12, 12, 3],
        "Durée": [9, 8, 9, 5, 5, 6, 11, 4, 5, 10]})
N = 10000 # Nombre de simulations Monte Carlo des rendements


###################################
# Configuration de la page Streamlit
###################################
st.set_page_config(layout="wide") # Mode large
st.title("Optimisation d’un portefeuille répliquant un indice et aligné sur les objectifs de neutralité carbone de l’Accord de Paris")

tab1, tab2= st.tabs(["Simulation", "Rapport"])

with tab1:
        ##################################################################################################################
        #  --------------------------------------- Définition des Paramètres ---------------------------------------------
        ##################################################################################################################

        st.sidebar.header("Paramètres")
        
        ##################
        # Scope
        ##################
        scope_param = st.sidebar.selectbox("Scope", 
            options=['Scope 1+2+3 (market-based)', 'Scope 1+2+3 (location-based)', 'Scope 1+2 (market-based)', 'Scope 1+2 (location-based)'], 
            index=0, key='scope_param')

        ##################
        # Scénario
        ##################
        scenario_param = st.sidebar.selectbox("Scénario de référence", 
            options=['1.5°C', '1.7°C', '2°C'], 
            index=1, key='scenario_param')
        
        ##################
        # Budget carbone
        ##################
        somme_scope_2024 = fonctions.somme_emissions_scope_2024_cac40(emissions, scope_param)
        def carbon_budget(number):
            return int(somme_scope_2024 * (number - 182.6) / 37.6)
        if scenario_param == '1.5°C':
            budget_carbone = carbon_budget(300)
        elif scenario_param == '1.7°C':
            budget_carbone = carbon_budget(550)
        elif scenario_param == '2°C':
            budget_carbone = carbon_budget(900)

        ##################
        # Trajectoires coefficients
        ##################
        st.sidebar.markdown("Trajectoires de décarbonisation")
        trajectory_param = st.sidebar.data_editor(
            data_sectorial_trajectory,
            use_container_width=True,
            num_rows="static",
            key="table_editor",
            hide_index=True)
        
        ##################
        # Trajectoire sectorielle
        ##################
        annees = list(range(2024, 2051))
        sectorial_somme_scope_2024 = fonctions.somme_emissions_scope_2024_cac40_by_sector(emissions, scope_param)
        budget_sectoriel = {}
        for secteur, somme in sectorial_somme_scope_2024.items():
            budget_sectoriel[secteur] = int(somme * (budget_carbone/sum(sectorial_somme_scope_2024.values())) + somme)
        trajectoire_sectorielle = {}
        for i, row in trajectory_param.iterrows():
            secteur = row['Secteurs']
            sectorial_decay_rate = int(row['Taux'])
            sectorial_decay_years = int(row['Durée'])
            rate_2, sectorial_trajectory = fonctions.find_trajectory(budget_sectoriel[secteur], sectorial_somme_scope_2024[secteur], sectorial_decay_rate, sectorial_decay_years)
            trajectoire_sectorielle[secteur] = sectorial_trajectory
        trajectory_valid = all(value is not None for value in trajectoire_sectorielle.values())

        ##################
        # Trajectoire globale
        ##################
        if trajectory_valid:
            sectorial_trajectory_dict = {secteur: {annee: trajectoire_sectorielle[secteur][i] for i, annee in enumerate(annees)} for secteur in trajectoire_sectorielle.keys()} 
            global_trajectory = []
            for i in range(len(annees)):
                global_emissions = sum(trajectoire_sectorielle[secteur][i] for secteur in trajectoire_sectorielle)
                global_trajectory.append(global_emissions)
            global_trajectory_dict = dict(zip(annees, global_trajectory))

        ##################
        # Risques
        ##################
        risques_param = st.sidebar.selectbox("Méthode de projection des risques",
            options=['Covariance historique', 'Ledoit-Wolf'], 
            index=1, key='risques_param')
        
        if risques_param == 'Covariance historique':
            years = range(2025, 2051)
            cov_matrix = risk_models.sample_cov(prices, frequency=12).to_dict()
            volatility_dict = {year: {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in cov_matrix.items()} for year in years}

        elif risques_param == 'Ledoit-Wolf':
            years = range(2025, 2051)
            cov_matrix = risk_models.CovarianceShrinkage(prices, frequency=12).ledoit_wolf().to_dict()
            volatility_dict = {year: {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in cov_matrix.items()} for year in years}            
        
        ##################
        # Émissions
        ##################
        
        if trajectory_valid:
            emissions_param = st.sidebar.selectbox("Scénario de projection des émissions",
                options=['Stable', 'Pessimiste', 'Optimiste'], 
                index=2, key='emissions_param')
            teta_param = 0.5
        else:
            emissions_param = st.sidebar.selectbox("Scénario de projection des émissions",
                options=['Stable', 'Pessimiste'], 
                index=1, key='emissions_param')
        
        emissions_index = emissions.set_index('Entreprise')
        annees = list(range(2025, 2051))
        observed_2024 = emissions[emissions['Année'] == 2024].set_index('Entreprise')[scope_param].astype(int).to_dict()

        # Stable
        emissions_dict_stable = {}
        emissions_dict_stable[2024] = observed_2024
        emissions_serie = emissions_index[emissions_index['Année'] == 2024][scope_param].astype(int)
        for annee in annees:
            emissions_dict_stable[annee] = {entreprise: int(emission) for entreprise, emission in emissions_serie.items()}

        # Pessimiste
        emissions_dict_pessimiste = {}
        emissions_dict_pessimiste[2024] = observed_2024
        entreprises = emissions_index.index.unique()
        for annee in annees:
            emissions_serie = pd.Series(index=entreprises, dtype=int)
            for entreprise in entreprises:
                df_ent = emissions[emissions['Entreprise'] == entreprise]
                x = df_ent['Année'].values
                y = df_ent[scope_param].values
                coef = np.polyfit(x, y, 1)  # coef[0]=pente, coef[1]=intercept
                y_pred = coef[0] * annee + coef[1]
                emissions_serie[entreprise] = int(y_pred)
            emissions_dict_pessimiste[annee] = {entreprise: int(emission) for entreprise, emission in emissions_serie.items()}

        # Optimiste
        emissions_dict_optimiste = {}
        try: 
            emissions_dict_optimiste = fonctions.stochastic_emissions_sectorial_projection(emissions, scope_param, sectorial_trajectory_dict, teta_param, seed=1)
        except: 
            pass

        if emissions_param == 'Stable':
            emissions_dict = emissions_dict_stable
        elif emissions_param == 'Pessimiste':
            emissions_dict = emissions_dict_pessimiste
        elif emissions_param == 'Optimiste':
            emissions_dict = emissions_dict_optimiste

        ##################
        # Rendements
        ##################
        rendements_param = st.sidebar.selectbox("Simulation des rendements",
            options=['Monte Carlo Gaussienne', 'Monte Carlo Copule', 'Bootstrap'], 
            index=1, key='rendements_param') 
        rendements = expected_returns.returns_from_prices(prices)
        
        if rendements_param == 'Monte Carlo Gaussienne':
            rendements_df = pd.read_csv("data/processed/mc_copule_returns.csv") # fonctions.mc_gaussienne
            
        elif rendements_param == 'Monte Carlo Copule':
            rendements_df = pd.read_csv("data/processed/mc_gaussienne_returns.csv") # fonctions.mc_copule

        elif rendements_param == 'Bootstrap':
            rendements_df = pd.read_csv("data/processed/bootstrap_returns.csv") # fonctions.bootstrap
            
        ##################
        # Exclusion
        ##################
        exclusion_count_param = st.sidebar.number_input("Nombre d'exclusions", min_value=0, max_value=20, value=2, step=1, key='exclusion_count_input')

        ##################
        # Déviation
        ##################
        exclusion_deviation_param = st.sidebar.number_input(
            "Seuil de déviation sectorielle – optimisation par exclusion (%)",
            min_value=0,
            value=100,
            step=1
        )
        globale_deviation_param = st.sidebar.number_input(
            "Seuil de déviation sectorielle – optimisation globale (%)",
            min_value=0,
            value=0,
            step=1
        )
        sectorielle_deviation_param = st.sidebar.number_input(
            "Seuil de déviation sectorielle – optimisation sectorielle (%)",
            min_value=0,
            value=65,
            step=1
        )
        ###############
        # Année
        ###############
        options = sorted(range(2025, 2051))
        annee_selectionnee = st.sidebar.selectbox(
            "Année",
            options=options,
            index=options.index(2050)
        )
        
        ###############
        # Méthode
        ###############
        method_param = st.sidebar.selectbox("Méthode d'optimisation",
            options=['Exclusion', 'Globale', 'Sectorielle'],
            index=1, key='method_param')
        
        ##############
        # Secteur
        ##############
        options_secteurs = sorted(entreprises_secteurs.keys())
        secteur_selectionne = st.sidebar.selectbox(
            "Secteur",
            options=options_secteurs,
            index=options_secteurs.index("Énergie")
        )

        ##################################################################################################################
        #  --------------------------------------- Affichage des graphiques ----------------------------------------------
        ##################################################################################################################
        if trajectory_valid:
            
            ######################
            # Trajectoires de décarbonisations
            ######################

            st.markdown("## Trajectoires de décarbonisation")
            #####################
            # Trajectoire Globale
            #####################
            df_global = pd.DataFrame({
                'Année': [str(annee) for annee in global_trajectory_dict.keys()],
                'Émissions': [emission / 1000000 for emission in global_trajectory_dict.values()]  # Convertir en millions de tonnes
            })
            fig_global = go.Figure()
            fig_global.add_trace(
                go.Scatter(
                    x=df_global['Année'],
                    y=df_global['Émissions'],
                    mode='lines+markers',
                    name='Global',
                    line=dict(color='#bd8e43')
                )
            )
            fig_global.update_layout(
                title="Trajectoire de décarbonisation globale de l'univers d'investissement",
                xaxis_title="Années",
                yaxis_title="Émissions (M tonnes)",
            )
            st.plotly_chart(fig_global)

            #####################
            # Trajectoire Sectorielle
            #####################
            colors = [
                "#000000",  # Noir
                "#404140",  # Gris anthracite
                "#7a7a7a",  # Gris moyen
                "#c4c4c4",  # Gris clair
                "#614a22",  # Dore foncé +
                "#8c6a2e",  # Doré foncé
                "#bd8e43",  # Doré
                "#d8b16a",  # Doré clair
                "#e5cfa0",  # Beige
                "#f5e9d7"   # Ivoire
            ]
            
            fig_sector = go.Figure()
            for secteur, trajectoire in sectorial_trajectory_dict.items():
                annees = [str(annee) for annee in trajectoire.keys()]
                emissions = [emission / 1000000 for emission in trajectoire.values()]  # Convertir en millions de tonnes
                fig_sector.add_trace(
                    go.Scatter(
                        x=annees,
                        y=emissions,
                        mode='lines+markers',
                        name=secteur
                    )
                )
            fig_sector.update_layout(
                title="Trajectoires de décarbonisation sectorielles de l'univers d'investissement",
                xaxis_title="Années",
                yaxis_title="Émissions (M tonnes)",
                colorway=colors,
                legend_title="Secteurs",
                legend=dict(
                    orientation="v",
                    x=0.98,
                    y=0.98,
                    xanchor="right",
                    yanchor="top",
                )
            )
            st.plotly_chart(fig_sector)
            
            ##############
            # Choix du seuil
            ##############
            st.markdown("---")
            st.markdown("## Tracking error")

            # Bornes
            col1, col2 = st.columns(2)

            with col1:
                borne_inf = st.number_input("Borne inférieure", value=0, min_value=0)

            with col2:
                borne_sup = st.number_input("Borne supérieure", value=30, min_value=0)

            # Vérifier que borne_sup > borne_inf
            if borne_sup <= borne_inf:
                st.error("La borne supérieure doit être strictement supérieure à la borne inférieure")

            def run_optimization_by_method(borne_inf, borne_sup, method_param):
                """
                Fonction qui divise l'intervalle [borne_inf, borne_sup] en 10 seuils,
                applique la méthode d'optimisation choisie et affiche la tracking error.
                """
                
                # Diviser en 10 seuils
                seuils = np.linspace(borne_inf, borne_sup, 10).round(1)
                
                # Dictionnaire pour stocker les tracking errors
                tracking_error_methods = {}
                
                # Couleurs
                colors_list = [
                    "#000000", "#404140", "#7a7a7a", "#c4c4c4", 
                    "#614a22", "#8c6a2e", "#bd8e43", "#d8b16a", 
                    "#e5cfa0", "#f5e9d7"
                ]
                
                # Boucle sur les seuils
                for i, seuil in enumerate(seuils):
                    if method_param == "Exclusion":
                        _, te, _ = fonctions.exclude_top_k_and_optimize(emissions_dict, volatility_dict, cac40_weights, marketcap, debt, exclusion_count_param, investment_amount, entreprises_secteurs, seuil, cac40_weights)
                    elif method_param == "Globale":
                        _, te, _ = fonctions.optimize_with_global_emission_constraint(emissions_dict, volatility_dict, global_trajectory_dict, cac40_weights, marketcap, debt, investment_amount, entreprises_secteurs, seuil, cac40_weights)
                    elif method_param == "Sectorielle":
                        _, te, _ = fonctions.optimize_with_sectorial_emission_constraint(emissions_dict, volatility_dict, sectorial_trajectory_dict, cac40_weights, marketcap, debt, entreprises_secteurs, investment_amount, seuil, cac40_weights)
                    
                    # Stocker TE (on peut indexer par seuil)
                    tracking_error_methods[seuil] = te

                fig_te = go.Figure()
                for idx, (method, data) in enumerate(tracking_error_methods.items()):
                    years = list(data.keys())
                    values = [v * 100 for v in data.values()]  # Valeurs multipliées par 100
                    fig_te.add_trace(
                        go.Scatter(
                            x=years,
                            y=values,
                            mode='lines+markers',
                            name=method,
                            line=dict(color=colors_list[idx % len(colors_list)])
                        )
                    )

                fig_te.update_layout(
                    title=f"Évolution de la tracking error selon les seuils de déviation sectorielle – méthode : {method_param}",
                    xaxis_title="Années",
                    yaxis_title="Tracking error (%)",
                    legend_title="Seuils",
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
                st.plotly_chart(fig_te)
            
            # Lancer la fonction
            run_optimization_by_method(borne_inf, borne_sup, method_param)

            ##############
            # Optimisation
            ##############

            # Exclusion K entreprises
            exclusion_best_weights, exclusion_tracking_error, exclusion_emissions_portfolio = fonctions.exclude_top_k_and_optimize(emissions_dict, volatility_dict, cac40_weights, marketcap, debt, exclusion_count_param, investment_amount, entreprises_secteurs, exclusion_deviation_param, cac40_weights)
            # Contrainte carbone globale
            global_best_weights, global_tracking_error, global_emissions_portfolio = fonctions.optimize_with_global_emission_constraint(emissions_dict, volatility_dict, global_trajectory_dict, cac40_weights, marketcap, debt, investment_amount, entreprises_secteurs, globale_deviation_param, cac40_weights)
            # Contrainte carbone sectorielle
            sectorial_best_weights, sectorial_tracking_error, sectorial_emissions_portfolio = fonctions.optimize_with_sectorial_emission_constraint(emissions_dict, volatility_dict, sectorial_trajectory_dict, cac40_weights, marketcap, debt, entreprises_secteurs, investment_amount, sectorielle_deviation_param, cac40_weights)

            tracking_error_methods = {
                'Exclusion': exclusion_tracking_error,
                'Globale': global_tracking_error,
                'Sectorielle': sectorial_tracking_error
            }
            emissions_portfolio_methods = {
                'Exclusion': exclusion_emissions_portfolio,
                'Globale': global_emissions_portfolio,
                'Sectorielle': sectorial_emissions_portfolio
            }
            best_weights_methods = {
                'Exclusion': exclusion_best_weights,
                'Globale': global_best_weights,
                'Sectorielle': sectorial_best_weights
            }

            #########################
            # Graphique Tracking error
            #########################
            colors = {
                "Exclusion": "#c4c4c4",             # Gris moyen
                "Globale": "#404140",    # Gris anthracite
                "Sectorielle": "#bd8e43" # Doré
            }

            fig_te = go.Figure()
            for method, data in tracking_error_methods.items():
                years = list(data.keys())
                values = [v * 100 for v in data.values()]  # Valeurs multipliées par 100
                fig_te.add_trace(
                    go.Scatter(
                        x=years,
                        y=values,
                        mode='lines+markers',
                        name=method,
                        line=dict(color=colors.get(method, "#000000"))  # couleur par méthode (noir par défaut)
                    )
                )

            fig_te.update_layout(
                title="Évolution temporelle de la tracking error par méthode d'optimisation",
                xaxis_title="Années",
                yaxis_title="Tracking error (%)",
                legend_title="Méthodes",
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
            st.plotly_chart(fig_te)

            #########################
            # Graphique émissions
            #########################
            st.markdown("---")
            st.markdown("## Émissions")

            ##############
            # Projection des émissions par scénario
            ##############

            colors = {
                "Stable": "#c4c4c4",             # Gris moyen
                "Pessimiste": "#404140",    # Gris anthracite
                "Optimiste": "#bd8e43" # Doré
            }

            fig_emissions_univers = go.Figure()
            for scenario, data in {'Stable': emissions_dict_stable, 'Pessimiste': emissions_dict_pessimiste, 'Optimiste': emissions_dict_optimiste}.items():
                years = list(data.keys())
                total_data = {year: sum(emissions.values()) / 1000000 for year, emissions in data.items()}  # Convertir en millions de tonnes
                fig_emissions_univers.add_trace(
                    go.Scatter(
                        x=years,
                        y=list(total_data.values()),
                        mode='lines+markers',
                        name=scenario,
                        line=dict(color=colors.get(scenario, "#000000"))  # couleur par scénario (noir par défaut)
                    )
                )
            fig_emissions_univers.update_layout(
                title="Projection des émissions de l'univers d'investissement selon le scénario",
                xaxis_title="Années",
                yaxis_title="Émissions (M tonnes)", 
                legend_title="Scénarios",
                legend=dict(
                    orientation="v",
                    x=0.98,
                    y=0.98,
                    xanchor="right",
                    yanchor="top",
                )
            )
            st.plotly_chart(fig_emissions_univers)

            ##############
            # Émissions des portefeuilles
            ##############
            colors = {
                "Exclusion": "#c4c4c4",             # Gris moyen
                "Globale": "#404140",    # Gris anthracite
                "Sectorielle": "#bd8e43" # Doré
            }

            fig_emissions = go.Figure()
            for method, data in emissions_portfolio_methods.items():
                years = list(data.keys())
                values = [v for v in data.values()]  # Valeurs multipliées par 100
                fig_emissions.add_trace(
                    go.Scatter(
                        x=years,
                        y=values,
                        mode='lines+markers',
                        name=method,
                        line=dict(color=colors.get(method, "#000000"))  # couleur par méthode
                    )
                )

            fig_emissions.update_layout(
                title="Évolution temporelle des émissions du portefeuille par méthode d'optimisation",
                xaxis_title="Années",
                yaxis_title="Émissions (tonnes)",
                legend_title="Méthodes",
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
            st.plotly_chart(fig_emissions)

            ###########################################
            # Pondérations des portefeuilles
            ###########################################
            st.markdown("---")
            st.markdown("## Pondérations")

            ###########################################
            # Graphique des écarts de pondérations sectoriels dans le temps, methode fixée
            ###########################################
            fig = fonctions.plot_sector_gap_matrix_by_year(
                entreprises_secteurs=entreprises_secteurs,
                best_weights_methods=best_weights_methods,
                cac40_weights=cac40_weights,
                method=method_param
            )
            st.plotly_chart(fig)

            ###########################################
            # Graphique de l'évolution des écarts des poids par methode, secteur fixé
            ###########################################
            fig_evolution = fonctions.plot_sector_gap_evolution(
                entreprises_secteurs=entreprises_secteurs,
                best_weights_methods=best_weights_methods,
                cac40_weights=cac40_weights,
                secteur=secteur_selectionne
            )
            st.plotly_chart(fig_evolution)

            ###########################################
            # Graphique des pondérations sectorielles par méthode pour une année fixée
            ###########################################
            fig_barres = fonctions.plot_sector_weights_comparison(
                entreprises_secteurs=entreprises_secteurs,
                best_weights_methods=best_weights_methods,
                cac40_weights=cac40_weights,
                annee=annee_selectionnee
            )
            st.plotly_chart(fig_barres)

            #############################
            # Métriques de risques (VaR, CVaR, Volatilité, Bêta, Alpha, Sharpe)
            #############################
            st.markdown("---")
            st.markdown("## Métriques de risque")
            
            var_annuels, es_annuels, vol_annuels, sharpe_annuels, beta_annuels, alpha_annuels, prime_annuels = fonctions.risk_metrics(best_weights_methods, rendements_df, cac40_weights, alpha=0.05, rf=0.03) 

            # Mapping titre complet et label Y court
            metrics = {
                "de la VaR du portefeuille": ("VaR (%)", var_annuels),
                "de la CVaR du portefeuille": ("CVaR (%)", es_annuels),
                "de la volatilité du portefeuille": ("Volatilité (%)", vol_annuels),
                "du Sharpe ratio du portefeuille": ("Sharpe", sharpe_annuels),
                "du beta du portefeuille": ("Beta", beta_annuels),
                "de l'alpha du portefeuille": ("Alpha", alpha_annuels),
                "de la prime de risque du portefeuille": ("Prime de risque (%)", prime_annuels)
            }

            for metric_full_title, (y_label, metric_data) in metrics.items():
                fig = go.Figure()

                # Récupérer toutes les années disponibles (toutes méthodes confondues)
                all_years = sorted(set().union(*[data.keys() for data in metric_data.values()]))

                for method, data in metric_data.items():
                    # Aligner les valeurs avec la grille commune
                    values = [data.get(year, None) for year in all_years]

                    fig.add_trace(
                        go.Scatter(
                            x=all_years,
                            y=values,
                            mode="lines+markers",
                            name=method,
                            line=dict(color=colors.get(method, "#000000")),
                            connectgaps=False  # important pour ne pas relier les trous
                        )
                    )

                fig.update_layout(
                    title=f"Évolution temporelle {metric_full_title} par méthode d'optimisation",
                    xaxis_title="Années",
                    yaxis_title=y_label,
                    legend_title="Méthodes",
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
                st.plotly_chart(fig)

            st.markdown("###### Tableau récapitulitif des métriques de risque moyennes par méthode d'optimisation")

            metrics = {
                "VaR (%)": var_annuels,
                "CVaR (%)": es_annuels,
                "Volatilité (%)": vol_annuels,
                "Sharpe": sharpe_annuels,
                "Beta": beta_annuels,
                "Alpha": alpha_annuels, 
                "Prime de risque (%)": prime_annuels, 
            }

            # Extraire les méthodes depuis n'importe quelle métrique
            methods = list(next(iter(metrics.values())).keys())

            # Créer un DataFrame vide
            df_summary = pd.DataFrame(index=metrics.keys(), columns=methods)

            # Remplir le DataFrame avec les moyennes
            for metric_name, metric_data in metrics.items():
                for method in methods:
                    # moyenne sur toutes les années pour cette méthode et cette métrique
                    values = list(metric_data[method].values())
                    if len(values) > 0:
                        df_summary.loc[metric_name, method] = sum(values) / len(values)
                    else:
                        df_summary.loc[metric_name, method] = np.nan 

            # Optionnel : convertir les valeurs en float
            df_summary = df_summary.astype(float)

            # Afficher dans Streamlit
            st.dataframe(df_summary)

        else:
            secteurs_invalides = [secteur for secteur, valeur in trajectoire_sectorielle.items() if valeur is None]
            if len(secteurs_invalides)==1:
                message = f"Le paramètre choisi ne permet pas de générer une trajectoire sectorielle valide pour le secteur suivant : {secteurs_invalides[0]}. Veuillez le modifier."
            if len(secteurs_invalides)>1:
                message = f"Les paramètres choisis ne permettent pas de générer une trajectoire sectorielle valide pour les secteurs suivants : {', '.join(secteurs_invalides)}. Veuillez les modifier."
            st.error(message)
        
with tab2:
    pdf_file = "docs/Rapport interne (MOREAU Evan).pdf"

    with open(pdf_file, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')

    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="1000" type="application/pdf"></iframe>'

    st.markdown(pdf_display, unsafe_allow_html=True)