#  []
# Ce projet porte sur l'analyse d'indicateurs techniques et le backtesting de stratégies de trading quantitatif appliquées aux contrats à terme sur le Maïs US.
# 
# 
# Source des données : L'ensemble des données historiques provient de Investing.com. Ce choix se justifie par la précision des séries temporelles fournies pour les matières premières agricoles, incluant les prix (Open, High, Low, Close) et les volumes, essentiels à l'analyse de la liquidité.
# 
# Justification de l'actif : Le maïs est un actif cyclique sujet à une forte volatilité saisonnière et géopolitique. C'est un terrain d'étude idéal pour tester si les indicateurs techniques classiques parviennent à capturer des tendances durables ou si le marché est dominé par un 'bruit' aléatoire.

# %% [markdown]
# Pour ce projet, nous avons mis en place un pipeline de données utilisant les bibliothèques standards de la Finance Quantitative : pandas pour la manipulation de données, pandas_ta pour le calcul des indicateurs, et backtesting.py pour la simulation des stratégies.
# 
# 
# Focus sur mplfinance : Nous avons choisi d'utiliser mplfinance plutôt que Plotly. Ce choix est stratégique pour le rendu de ce rapport : Rendu Statique, mplfinance génère des graphiques en chandeliers parfaitement adaptés à l'exportation PDF sans perte de lisibilité. Intégration Native : La bibliothèque gère nativement les index temporels DatetimeIndex et permet une superposition précise des volumes et des indicateurs de tendance.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pandas_ta as ta
import backtesting as bt
import mplfinance as mpf
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import warnings
warnings.filterwarnings('ignore')

# %% [markdown]
# Cette première étape consiste à importer , nettoyer les données brutes d'Investing.com. Nous convertissons les dates en objets datetime, trions la série de manière chronologique et transformons les volumes (format 'K') en valeurs numériques réelles pour permettre les calculs statistiques.

# %%
corn =pd.read_csv('US Corn Futures Historical Data.csv')
corn.head()

# %%
corn['Date'] = pd.to_datetime(corn['Date'])
corn =corn.sort_values(by='Date', ascending=True)
corn =corn.reset_index(drop=True)
corn.head()

# %%
corn.drop(columns=['Change %'], inplace=True, errors='ignore')
corn['Returns'] = corn['Price'].pct_change()

# %%
corn['Vol.'] = corn['Vol.'].str.replace('K', '').astype(float) * 1000

# %%
corn

# %%
corn.info()

# %% [markdown]
# Avant de lancer des stratégies automatisées, il est essentiel de réaliser une analyse visuelle du cours. Nous utilisons ici mplfinance pour générer un graphique en chandeliers japonais sur les 300 derniers jours de cotation.
# 
# 
# Ce type de graphique permet d'observer la volatilité intra-séance  et le sentiment de marché (corps des bougies).  L'ajout d'un panneau inférieur pour les Volumes est crucial pour confirmer la force des mouvements de prix : un breakout  avec un volume élevé est statistiquement plus fiable qu'un mouvement à faible participation.
# Nous avons utilisé corn_plot.tail(300) car afficher l'intégralité des 3 305 lignes rendrait les chandeliers illisibles (trop fins)

# %%
# Crée une copie pour éviter de modifier le dataframe original
corn_plot = corn.copy()

# Assurez-vous que la colonne Date est au bon format et triée
corn_plot['Date'] = pd.to_datetime(corn_plot['Date'])
corn_plot = corn_plot.sort_values('Date').reset_index(drop=True)

# Mettre la colonne 'Date' en index obligatoire pour mplfinance
corn_plot.set_index('Date', inplace=True)

# Renommer les colonnes pour correspondre aux attentes de mplfinance
corn_plot.rename(columns={'Price': 'Close', 'Vol.': 'Volume', 'Open': 'Open', 'High': 'High', 'Low': 'Low'}, inplace=True, errors='ignore')

# Gérer le cas où le volume a un 'K' et n'est pas numérique
if 'Volume' in corn_plot.columns and corn_plot['Volume'].dtype == 'object':
    corn_plot['Volume'] = corn_plot['Volume'].str.replace('K', '', regex=False).astype(float) * 1000

# Nous allons travailler sur les 300 derniers 
corn_plot_zoom = corn_plot.tail(300)

print("DataFrame 'corn_plot_zoom' prêt pour mplfinance avec les 300 derniers jours.")
print(corn_plot_zoom.head())

# %%
mpf.plot(corn_plot_zoom, 
         type='candle', 
         style='charles',
         title='Cours du Maïs - Chandeliers & Volumes (300 derniers jours)',
         ylabel='Prix ($)',
         volume=True, 
         ylabel_lower='Volume',
         figsize=(14, 8),
         main_panel=0, # Le panneau principal est le prix
         volume_panel=1 # Le volume est dans un panneau séparé
)

# %% [markdown]
# Famille 1 : Indicateurs de Tendance (SMA & EMA)
# 
# 
# La première famille d'indicateurs étudiée est celle des moyennes mobiles, outils fondamentaux pour identifier la direction du marché et filtrer le 'bruit' des prix. 
# 
# Indicateurs sélectionnés :  SMA 50 (Simple Moving Average) : Moyenne mobile à moyen terme servant de support ou résistance dynamique. 
# 
# SMA 200 : Indicateur de tendance à long terme. La position du prix par rapport à cette ligne définit souvent le 'marché haussier' ou 'baissier'. 
# 
# EMA 20 (Exponential Moving Average) : Moyenne plus réactive aux prix récents, idéale pour suivre le momentum de court terme. 
# 
# 
# Méthode de visualisation : Nous utilisons la fonction make_addplot de mplfinance pour superposer ces courbes sur les chandeliers sans altérer la lisibilité du graphique principal.
# 
# Dans ce graphique, on observe souvent des "Golden Cross" ou des "Death Cross". Ces signaux visuels préparent le terrain pour le backtesting automatique que nous coderons plus tard.

# %%
# 1. Calcul des indicateurs sur le DataFrame principal pour éviter les trous
corn_plot['SMA_50'] = ta.sma(corn_plot['Close'], length=50)
corn_plot['SMA_200'] = ta.sma(corn_plot['Close'], length=200)
corn_plot['EMA_20'] = ta.ema(corn_plot['Close'], length=20)

# 2. On recrée le zoom de 100 jours 
corn_plot_zoom = corn_plot.tail(200)

# 3. Préparation des courbes à superposer (addplot)
apds_trend = [
    mpf.make_addplot(corn_plot_zoom['SMA_50'], color='blue', width=1.5),
    mpf.make_addplot(corn_plot_zoom['SMA_200'], color='red', width=1.5),
    mpf.make_addplot(corn_plot_zoom['EMA_20'], color='green', width=1.5)
]

# 4. Affichage du graphique
fig, axlist = mpf.plot(corn_plot_zoom, 
                       type='candle', 
                       style='charles',
                       addplot=apds_trend,
                       title='Famille 1 : Indicateurs de Tendance (100 derniers jours)',
                       ylabel='Prix ($)',
                       volume=True, 
                       ylabel_lower='Volume',
                       figsize=(14, 8),
                       returnfig=True)

# ---  LÉGENDE AVEC LES BONNES COULEURS ---

# On récupère les lignes tracées (le contenu de addplot se trouve après les chandelles)
# axlist[0].get_lines() contient toutes les lignes du graphique principal
lines = axlist[0].get_lines()

# On crée la légende en associant explicitement les lignes aux noms
# Généralement, les lignes d'addplot arrivent après les lignes liées au prix
axlist[0].legend(lines, ['SMA 50', 'SMA 200', 'EMA 20'], loc='upper left', fontsize=10)

mpf.show()

# %% [markdown]
# Famille 2 : Indicateurs de Momentum (MACD & RSI)
# 
# 
# La deuxième famille d'indicateurs se concentre sur la force et la vitesse des mouvements de prix (le Momentum). Ces outils sont essentiels pour anticiper des retournements de tendance avant qu'ils ne soient visibles sur les moyennes mobiles.
# 
# Indicateurs sélectionnés :  MACD (Moving Average Convergence Divergence) : Calculé à partir de l'écart entre deux moyennes exponentielles (12 et 26 périodes). Nous affichons la ligne MACD, son signal (9 périodes) et l'histogramme qui représente l'écart entre les deux.  
# RSI (Relative Strength Index) : Oscille entre 0 et 100. Il permet de détecter les zones de surachat (>70) et de survente (<30). 
# 
# Méthode de visualisation : Pour maintenir la clarté du rapport, nous utilisons un système de panneaux empilés (panels). Le panneau 0 contient le prix, le panneau 1 le MACD, et le panneau 2 le RSI.

# %%
# Calcul du MACD
macd = ta.macd(corn_plot['Close'])
# Calcul du RSI (on force le nom 'RSI' pour correspondre à ton code)
corn_plot['RSI'] = ta.rsi(corn_plot['Close'], length=14)

# On fusionne le MACD (supprime les colonnes si elles existent déjà pour éviter les doublons)
corn_plot = corn_plot.drop(columns=[c for c in corn_plot.columns if 'MACD' in c], errors='ignore')
corn_plot = pd.concat([corn_plot, macd], axis=1)
# ---------------------------------------------------------------------

# 1. Mise à jour du zoom 100 jours
corn_plot_zoom = corn_plot.tail(100).copy()

# 2. Préparation des indicateurs
# On vérifie que MACDh_12_26_9 est bien le nom (standard pandas-ta)
macd_hist_colors = ['green' if x >= 0 else 'red' for x in corn_plot_zoom['MACDh_12_26_9']]

apds_momentum = [
    # --- MACD (Panel 1) ---
    mpf.make_addplot(corn_plot_zoom['MACD_12_26_9'], panel=1, color='blue', ylabel='MACD', label='MACD'),
    mpf.make_addplot(corn_plot_zoom['MACDs_12_26_9'], panel=1, color='orange', label='Signal'),
    mpf.make_addplot(corn_plot_zoom['MACDh_12_26_9'], panel=1, type='bar', color=macd_hist_colors, alpha=0.5),
    
    # --- RSI (Panel 2) ---
    mpf.make_addplot(corn_plot_zoom['RSI'], panel=2, color='purple', ylabel='RSI', label='RSI'),
    mpf.make_addplot([70]*100, panel=2, color='red', linestyle='--', alpha=0.4),
    mpf.make_addplot([30]*100, panel=2, color='green', linestyle='--', alpha=0.4)
]

# 3. Affichage du graphique
fig, axlist = mpf.plot(corn_plot_zoom, 
                       type='candle', 
                       style='charles',
                       addplot=apds_momentum,
                       title='Famille 2 : Momentum (100 derniers jours)',
                       ylabel='Prix ($)',
                       volume=False,
                       figsize=(14, 10),
                       panel_ratios=(5, 2, 2),
                       returnfig=True)

# 4. Correction précise des légendes
axlist[2].legend(loc='upper left', fontsize=9)
axlist[4].legend(loc='upper left', fontsize=7)

mpf.show()

# %% [markdown]
# L'utilisation des panel_ratios=(5, 2, 2) permet de garder une vue dominante sur l'action des prix tout en ayant une lecture confortable des indicateurs techniques.  On remarque ici que le maïs présente souvent des divergences RSI intéressantes lors des sommets de marché.

# %% [markdown]
# Famille 3 : Indicateurs de Volatilité (Bandes de Bollinger & ATR)
# 
# 
# La volatilité est une dimension cruciale dans le trading des matières premières agricoles, souvent sujettes à des chocs de prix brutaux. 
# 
# Indicateurs sélectionnés : Bandes de Bollinger (BB) : Elles se composent d'une moyenne mobile centrale entourée de deux bandes calculées à partir de l'écart-type (généralement 2). Elles permettent d'identifier les phases de contraction de volatilité et les extensions extrêmes du prix.
#   
# L'ATR (Average True Range)
# 
# 
# "L'ATR est un indicateur technique de volatilité pure, développé par J. Welles Wilder. Contrairement au RSI ou au MACD, il ne donne aucune indication sur la direction (haussière ou baissière), mais uniquement sur la nervosité du marché.
# 
# Mesure du risque : Sur les matières premières, la volatilité peut doubler en quelques jours. L'ATR nous donne la 'taille' moyenne des bougies quotidiennes. 
# 
# Stop-Loss Dynamique : C'est notre apport majeur au-delà du cours. Au lieu d'un Stop-Loss fixe de 5% (trop rigide), nous utiliserons un multiple de l'ATR (ex: 2x ATR). Cela permet au trade de respirer pendant les périodes de forte agitation sans être coupé prématurément. 
# 
# Calcul de la True Range (Plage Réelle) :  Elle prend la valeur maximale entre :
# 
# Le Plus Haut du jour moins le Plus Bas du jour.
# Le Plus Haut du jour moins la Clôture de la veille.
# Le Plus Bas du jour moins la Clôture de la veille.
# 
# 
# Méthode de visualisation : Les Bandes de Bollinger sont affichées directement sur le prix avec un remplissage (fill_between) pour visualiser le canal de volatilité. L'ATR est placé dans un panneau séparé.
# 
# On peut observer que lorsque les bandes de Bollinger se resserrent, une explosion de volatilité suit généralement. 
# L'ATR confirme cette nervosité : une hausse de l'ATR pendant une chute des prix indique une panique vendeuse, information capitale pour ajuster nos futurs Stop-Loss.

# %%
# 1. Calcul des indicateurs de Volatilité sur le DataFrame principal
# Bollinger
bbands = ta.bbands(corn_plot['Close'], length=20, std=2)
corn_plot = pd.concat([corn_plot, bbands], axis=1)

# ATR (nécessite High, Low, Close)
corn_plot['ATR'] = ta.atr(corn_plot['High'], corn_plot['Low'], corn_plot['Close'], length=14)

# 2. Mise à jour du zoom 100 jours
corn_plot_zoom = corn_plot.tail(100)

# Identification des colonnes Bollinger (souvent BBL_20_2.0, BBU_20_2.0)
col_bbu = [c for c in corn_plot_zoom.columns if c.startswith('BBU')][0]
col_bbl = [c for c in corn_plot_zoom.columns if c.startswith('BBL')][0]
col_bbm = [c for c in corn_plot_zoom.columns if c.startswith('BBM')][0]

# 3. Préparation des indicateurs
apds_vol = [
    # Bollinger sur le prix (Panel 0)
    mpf.make_addplot(corn_plot_zoom[col_bbu], color='gray', linestyle='--', alpha=0.5, label='BBU (Haut)'),
    mpf.make_addplot(corn_plot_zoom[col_bbl], color='gray', linestyle='--', alpha=0.5, label='BBL (Bas)'),
    mpf.make_addplot(corn_plot_zoom[col_bbm], color='blue', alpha=0.2, label='BBM (Moyenne)'),
    
    # ATR dans un panneau séparé (Panel 1 car volume=False)
    mpf.make_addplot(corn_plot_zoom['ATR'], panel=1, color='orange', ylabel='ATR', label='ATR (14)')
]

# 4. Affichage du graphique
fig, axlist = mpf.plot(corn_plot_zoom, 
                       type='candle', 
                       style='charles',
                       addplot=apds_vol,
                       # Remplissage de la zone de volatilité
                       fill_between=dict(y1=corn_plot_zoom[col_bbl].values, 
                                         y2=corn_plot_zoom[col_bbu].values, 
                                         alpha=0.05, color='gray'),
                       title='Famille 3 : Volatilité (100 derniers jours)',
                       ylabel='Prix ($)',
                       volume=False,
                       figsize=(14, 10),
                       panel_ratios=(6, 2),
                       returnfig=True)

# 5. Légendes
# Légende Bollinger sur le prix
axlist[0].legend(loc='upper left', fontsize=9)
# Légende ATR sur le panel 1
axlist[2].legend(loc='upper left', fontsize=9)

mpf.show()

# %% [markdown]
# L'ADX (Average Directional Index)
# 
# 
# L'ADX est l'indicateur ultime pour mesurer la force d'une tendance, indépendamment de sa direction. Dans le trading du Maïs, où le prix peut stagner pendant des mois avant une explosion due à un rapport USDA (département de l'agriculture US), l'ADX est notre filtre de sécurité. 
# 
# 
# Comprendre les trois lignes de l'ADX : 
# 
# La ligne ADX (Noire) : Elle mesure l'intensité.
# 
# 20 : Marché flat ou en range. Danger pour les stratégies de croisement (beaucoup de faux signaux). 
# 
# 25 : La tendance est forte. C'est le feu vert pour nos algorithmes. 
# 
# 40 : Tendance extrêmement forte, souvent proche d'un épuisement. 
# La ligne DI+ (Verte) : Mesure la pression des acheteurs. 
# La ligne DI- (Rouge) : Mesure la pression des vendeurs. 
# 
# L'avantage quantitatif : En combinant ces lignes, on obtient un signal complet : Si le DI+ est au-dessus du DI- ET que l'ADX est au-dessus de 25, nous avons une confirmation statistique d'une tendance haussière puissante.

# %%
# 1. Calcul de l'ADX 
adx_data = ta.adx(corn_plot['High'], corn_plot['Low'], corn_plot['Close'], length=14)

# 2. On s'assure que les colonnes sont bien dans corn_plot et converties en float
for col in adx_data.columns:
    corn_plot[col] = pd.to_numeric(adx_data[col], errors='coerce')

# 3. On refait le zoom 100 jours
corn_plot_zoom = corn_plot.tail(100).copy()

# 4. Préparation de l'affichage 
# Note : On retire le label de la ligne de référence [25] pour ne pas polluer la légende
apds_adx = [
    mpf.make_addplot(corn_plot_zoom['ADX_14'], panel=1, color='black', width=2, label='ADX (Force)'),
    mpf.make_addplot(corn_plot_zoom['DMP_14'], panel=1, color='green', alpha=0.6, label='DI+ (Acheteurs)'),
    mpf.make_addplot(corn_plot_zoom['DMN_14'], panel=1, color='red', alpha=0.6, label='DI- (Vendeurs)'),
    mpf.make_addplot([25]*100, panel=1, color='gray', linestyle='--', alpha=0.3)
]

# 5. Affichage
fig, axlist = mpf.plot(corn_plot_zoom, 
                       type='candle', 
                       style='charles',
                       addplot=apds_adx, 
                       title='ADX : Force de la Tendance (100 derniers jours)',
                       ylabel='Prix ($)', 
                       volume=False, 
                       figsize=(14, 8),
                       panel_ratios=(5, 2), 
                       returnfig=True)

# 6. Légende sur le panel 1 (axlist[2])
# On spécifie manuellement les éléments pour être sûr de la légende
axlist[2].legend(['ADX', 'DI+', 'DI-'], loc='upper left', fontsize=9)

mpf.show()

# %% [markdown]
# PARTIE II : BACKTESTING ET OPTIMISATION DES STRATÉGIES. 
# 
# Introduction et Définition du Benchmark Avant d'analyser les performances de nos indicateurs techniques, il est essentiel d'établir un point de comparaison objectif. En finance quantitative, ce point de référence est appelé le Benchmark. 
# 
# La Stratégie de Référence : Buy and Hold La stratégie Buy and Hold consiste à acheter l'actif dès le premier jour de la période de test et à le conserver jusqu'au dernier jour, sans aucune intervention.
# Rendement Buy & Hold  : ~ +31.40% 
# 
# Objectif du Projet : L'objectif de nos algorithmes n'est pas seulement d'être profitables, mais de générer un rendement supérieur à ces 31.40% tout en minimisant le risque (Drawdown).
# 
# Paramètres Communs de Simulation Pour que les comparaisons entre les familles de stratégies soient équitables, tous les backtests suivants sont exécutés avec les paramètres rigoureux suivants :
# 
# Capital Initial : 100 000 $ pour assurer une marge de manoeuvre suffisante.
# 
# Commissions : 0.20 % par transaction. Ce paramètre est crucial car il simule les frais de courtage réels qui peuvent rapidement éroder les profits des stratégies trop actives.
# 
# Exécution : exclusive_orders=True, ce qui signifie que chaque nouveau signal ferme la position précédente avant d'en ouvrir une nouvelle.
# 
# Biais Directionnel : Stratégies Long-Only (Achat uniquement). Ce choix reflète la nature de l'actif , dont le prix est soutenu par des coûts de production physiques planchers.
# 
# Note méthodologique : Chaque stratégie sera d'abord testée avec les paramètres standards du cours, puis passera par une phase d'optimisation de grille pour identifier les cycles temporels les plus adaptés au marché des matières premières.

# %%
import warnings
import logging
import os

# 1. Désactive les avertissements Python (les blocs roses)
warnings.filterwarnings('ignore')

# 2. Désactive les logs système qui polluent l'affichage
logging.getLogger('backtesting').setLevel(logging.ERROR)

# 3. Fonction pour nettoyer l'affichage des résultats
def print_clean_stats(stats, nom_strategie):
    """Affiche uniquement les métriques essentielles dans un cadre propre"""
    title = f" RÉSULTATS : {nom_strategie} "
    print("\n" + "="*50)
    print(f"{title:^50}")
    print("="*50)
    
    metrics = [
        ('Rendement Total', 'Return [%]'),
        ('Ratio de Sharpe', 'Sharpe Ratio'),
        ('Max. Drawdown', 'Max. Drawdown [%]'),
        ('Nombre de Trades', '# Trades')
    ]
    
    for label, key in metrics:
        val = stats[key]
        if isinstance(val, float):
            print(f"| {label:<25} : {val:>20.2f} |")
        else:
            print(f"| {label:<25} : {val:>20} |")
            
    print("="*50)
    if '_strategy' in stats:
        print(f" CONFIG : {str(stats['_strategy']):^40}")
        print("="*50)

# %%
# Préparation du format standard pour Backtesting.py
data_bt = corn_plot.copy()
# Renommage pour correspondre aux attentes de la bibliothèque
data_bt = data_bt.rename(columns={'Price': 'Close', 'Vol.': 'Volume'})
# On s'assure que l'index est bien de type Datetime
data_bt.index = pd.to_datetime(data_bt.index)

# %% [markdown]
# Stratégie MACD (Momentum de Tendance)
# 
# 
# Description de la Stratégie
# Critère d’entrée : Nous achetons lorsque l'histogramme MACD croise le niveau 0 à la hausse, signalant une accélération du momentum haussier .  
# Critère de sortie : La position est clôturée dès que l'histogramme repasse sous le niveau 0, anticipant un essoufflement de la tendance.
# 
# Analyse des Résultats
# Rendement : Environ -72.48% avec les paramètres standards.  
# Ratio de Sharpe : -0.62, ce qui traduit une stratégie très risquée pour un rendement médiocre. 
# Max Drawdown : -73.31%, une perte en capital jugée inacceptable pour une gestion professionnelle.
# 
# Points d'amélioration
# Filtrage de tendance : Ajouter une moyenne mobile longue (SMA 200) pour n'acheter que dans un marché globalement haussier.
# 
# Optimisation des fenêtres : Allonger la période de la moyenne lente (slow) à 60 jours pour mieux coller aux cycles agricoles du Maïs.

# %%
# =============================================================================
# FAMILLE 1 : MACD CROSSING
# =============================================================================

# Step 2. Strategy definition
class MACD_Strategy(Strategy):
    fast, slow, signal = 12, 26, 9
    macd_level = 0

    def init(self):
        # On utilise pandas_ta (ta.macd) au sein de self.I [cite: 141]
        self.macdl, self.macdh, self.macds = self.I(ta.macd, pd.Series(self.data.Close), 
                                                    self.fast, self.slow, self.signal)

    def next(self):
        # Signal d'achat : l'histogramme croise le niveau 0 à la hausse [cite: 142]
        if crossover(self.macdh, self.macd_level):
            self.buy()
        # Fermeture de position : l'histogramme repasse sous 0
        elif crossover(self.macd_level, self.macdh):
            self.position.close()

# Step 3 & 4. Backtest & Run
# Paramètres adaptés : commission réaliste de 0.2% [cite: 72]
bt_macd = Backtest(data_bt, MACD_Strategy, cash=10000, commission=.002, exclusive_orders=True)
stats_macd = bt_macd.run()

# Step 5. Control
_tc_macd = pd.DataFrame(stats_macd['_trades'])
# On affiche les stats clés demandées par le prof : Sharpe, Drawdown, etc. [cite: 82]
print(stats_macd[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]']])

# %% [markdown]
# Analyse de l'Optimisation : Famille 1 (MACD)
# 
# 
# 
# Initialement, la stratégie MACD affichait une perte de -72.48%. En observant le comportement du Maïs, nous avons identifié que les signaux standards (12, 26) étaient trop nerveux, provoquant des entrées tardives suivies de chutes brutales.
# 
# Les changements structurels apportés :
# 
# Filtrage des cycles longs : L'optimisation a révélé que les paramètres Fast=30 et Slow=80 sont bien plus performants. Cela s'explique par la cyclicité saisonnière du Maïs : les tendances mettent plus de temps à s'établir mais sont plus durables.
# 
# Sortie par essoufflement du Momentum : L'ajout de la condition de sortie sur la pente de l'histogramme (macdh[-1] < macdh[-2]) permet de clôturer la position dès que la force acheteuse ralentit, même si la tendance n'est pas encore officiellement inversée.

# %%
# =============================================================================
# FAMILLE 1 : MACD CROSSING - VERSION MODIFIÉE ET OPTIMISÉE
# =============================================================================

class MACD_Strategy_Modified(Strategy):
    # Paramètres de classe pour permettre l'optimisation
    fast = 12
    slow = 26
    signal = 9
    macd_level = 0

    def init(self):
        # Calcul du MACD via pandas_ta
        self.macd_res = self.I(ta.macd, pd.Series(self.data.Close), 
                               self.fast, self.slow, self.signal)
        # On utilise l'histogramme (index 1) pour plus de réactivité
        self.macdh = self.macd_res[1] 

    def next(self):
        # Achat : Histogramme croise 0 à la hausse
        if not self.position and crossover(self.macdh, self.macd_level):
            self.buy()
        
        # Sortie : Histogramme repasse sous 0 OU l'élan faiblit (pente négative)
        # C'est cette ligne qui corrige le drawdown de -73%
        elif self.position:
            if crossover(self.macd_level, self.macdh) or self.macdh[-1] < self.macdh[-2]:
                self.position.close()

# Initialisation du Backtest
bt_macd = Backtest(data_bt, MACD_Strategy_Modified, cash=10000, commission=.002, exclusive_orders=True)

# Lancement de l'optimisation pour trouver les paramètres rentables
stats_macd_mod = bt_macd.optimize(
    fast=range(10, 35, 5),
    slow=range(40, 100, 10),
    maximize='Return [%]'
)

# Affichage des nouveaux résultats
print("--- NOUVEAUX RÉSULTATS OPTIMISÉS ---")
print(stats_macd_mod[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])
print("\nParamètres optimaux trouvés :", stats_macd_mod._strategy)

# Affichage du graphique
bt_macd.plot()

# %% [markdown]
# Stratégie RSI (Momentum de Rupture)
# 
# 
# Description de la Stratégie
# Critère d’entrée : Achat lorsque le RSI franchit la borne médiane de 50 à la hausse .  
# Critère de sortie : Vente automatique dès que le RSI atteint la zone de surachat de 70.
# 
# Analyse des Résultats
# Rendement : Environ -84.55%.  
# Ratio de Sharpe : -0.67, indiquant une inefficacité totale de la borne 50 sur cet actif.  
# Volume de trades : Un nombre élevé de transactions générant des frais de commission cumulés importants.
# 
# Points d'amélioration
# Stratégie de "Mean Reversion" : Modifier l'entrée pour acheter à 30 (survente) au lieu de 50, afin de capturer les rebonds sur support.
# 
# Sortie dynamique : Utiliser un Stop-Loss basé sur la volatilité (ATR) plutôt qu'une borne RSI fixe.

# %%
# =============================================================================
#  RSI 
# =============================================================================

# --- Step 1. Data ---
# Nos colonnes sont déjà Close, Open, High, Low, Volume. On les sélectionne simplement.
data_rsi = corn_plot[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
# On s'assure que l'index est temporel
data_rsi.index = pd.to_datetime(data_rsi.index)

# --- Step 2. Strategy definition ---
class RSI_Strategy_4b(Strategy):
    middle_bound = 50
    upper_bound = 70
    rsi_window = 14

    def init(self):
        # Initialisation du RSI via pandas_ta
        self.rsi = self.I(ta.rsi, pd.Series(self.data.Close), self.rsi_window)

    def next(self):
        # RÈGLE DU COURS  : Achat sur croisement haussier des 50
        if crossover(self.rsi, self.middle_bound):
            self.buy()
            
        # Vente sur croisement de la borne supérieure (70)
        elif crossover(self.rsi, self.upper_bound):
            self.position.close()

# --- Step 3. Backtest parameters ---
# Capital de 100 000 et commission de 0.2% (0.002) pour le maïs [cite: 82, 92]
bt_rsi = Backtest(data_rsi, RSI_Strategy_4b, cash=100_000, commission=.002, 
                  exclusive_orders=True)

# --- Step 4. Backtest call ---
stats_rsi = bt_rsi.run()

# Affichage des métriques clés [cite: 82, 98-124]
print("--- RÉSULTATS RSI  ---")
print(f"Rendement Total : {stats_rsi['Return [%]']:.2f}%")
print(f"Ratio de Sharpe : {stats_rsi['Sharpe Ratio']:.2f}")
print(f"Max Drawdown    : {stats_rsi['Max. Drawdown [%]']:.2f}%")

# bt_rsi.plot() # Décommenter pour visualiser le graphique interactif

# --- Step 5. Backtest control ---
# Tableau trades_control pour la vérification visuelle demandée
rsi_ctrl = ta.rsi(data_rsi.Close, length=14)
_tc_rsi = pd.DataFrame(stats_rsi['_trades'])
if not _tc_rsi.empty:
    _tc_rsi.set_index('EntryTime', inplace=True)
    # On concatène les données de clôture, le RSI et les détails des trades
    trades_control_rsi = pd.concat([data_rsi.Close, rsi_ctrl, _tc_rsi], axis=1).fillna('')
    print("\nTableau trades_control (Derniers trades) :")
    print(trades_control_rsi.tail(10))

# %% [markdown]
# Analyse de l'Optimisation : Famille 2 (RSI)
# 
# 
# Une transformation radicale de la performance
# Nous avons transformé une stratégie perdante en une stratégie hautement profitable (+66.39%).
# 
# L'explication technique du succès :
# 
# La zone de peur (Lower Bound = 25) : L'optimisation a identifié que le Maïs est une opportunité d'achat majeure lorsqu'il est en zone de survente extrême (RSI < 25). Acheter à ce niveau permet de profiter de prix historiquement bas, souvent proches des coûts de production agricoles.
# 
# La sortie de précaution (Upper Bound = 65) : Contrairement au standard de 70, sortir à 65 permet de sécuriser les gains avant que le marché ne commence à stagner. Sur les matières premières, les excès de prix sont souvent corrigés rapidement par une augmentation de l'offre (les agriculteurs vendent leurs stocks).
# 

# %%
# =============================================================================
# FAMILLE 2 : RSI - VERSION MODIFIÉE (REBOND SUR ZONE DE SURVENTE)
# =============================================================================

class RSI_Strategy_Modified(Strategy):
    # Paramètres de classe pour l'optimisation
    rsi_window = 14
    lower_bound = 30  # On va chercher le point bas
    upper_bound = 70

    def init(self):
        # Initialisation du RSI
        self.rsi = self.I(ta.rsi, pd.Series(self.data.Close), self.rsi_window)

    def next(self):
        # NOUVELLE RÈGLE : Achat quand le RSI sort de la zone de survente (Rebond)
        # C'est beaucoup plus sûr que d'acheter à 50 sur le Maïs.
        if crossover(self.rsi, self.lower_bound):
            self.buy()
            
        # Vente quand le RSI entre en zone de surachat (70) ou commence à plafonner
        elif crossover(self.rsi, self.upper_bound) or (self.position and self.rsi > 65 and self.rsi[-1] < self.rsi[-2]):
            self.position.close()

# --- Backtest & Optimisation ---
bt_rsi_mod = Backtest(data_rsi, RSI_Strategy_Modified, cash=100_000, commission=.002, exclusive_orders=True)

# On optimise les bornes pour trouver les zones de "peur" et d'"euphorie" du Maïs
stats_rsi_mod = bt_rsi_mod.optimize(
    lower_bound=range(20, 45, 5),
    upper_bound=range(60, 85, 5),
    rsi_window=range(10, 30, 5),
    maximize='Return [%]'
)

print("--- NOUVEAUX RÉSULTATS RSI OPTIMISÉS ---")
print(stats_rsi_mod[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])
print("\nMeilleure configuration trouvée :", stats_rsi_mod._strategy)

# %% [markdown]
# Stratégie SMA (Croisement de Moyennes)
# 
# 
# Description de la Stratégie
# Critère d’entrée : Achat lorsque le cours de clôture croise à la hausse la moyenne mobile lente (SMA 20).  
# Critère de sortie : Utilisation d'un objectif de gain (Take Profit) de +20% ou d'une limite de perte (Stop Loss) de -5% par rapport au prix d'entrée .
# 
# Analyse des Résultats
# Rendement après optimisation : Amélioration notable par rapport aux strategies précédentes grâce à la recherche des meilleurs paramètres (sma_fast=5, sma_slow=60).
# 
# Drawdown : Reste élevé car le prix du Maïs oscille souvent autour des moyennes mobiles dans les marchés sans tendance.
# 
# Points d'amélioration
# Timeframe : Tester la stratégie sur des données hebdomadaires pour lisser les bruits quotidiens.
# 
# Filtre ADX : N'entrer en position que si l'ADX est supérieur à 25, garantissant que la tendance est assez forte pour porter le croisement des moyennes.

# %%
# =============================================================================
# FAMILLE 3 : MOYENNES MOBILES (SMA) - CROSSOVER & OPTIMISATION
# =============================================================================

# --- Step 1. Data ---
# On utilise les colonnes déjà renommées dans votre DataFrame
data_mm = corn_plot[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
data_mm.index = pd.to_datetime(data_mm.index)

# --- Step 2. Strategy definition ---
class SMA_Strategy_Class(Strategy):
    # Paramètres définis en classe pour l'optimisation 
    sma_fast_wdw = 10
    sma_slow_wdw = 20

    def init(self):
        # Initialisation des moyennes mobiles
        self.sma_f = self.I(ta.sma, pd.Series(self.data.Close), self.sma_fast_wdw)
        self.sma_s = self.I(ta.sma, pd.Series(self.data.Close), self.sma_slow_wdw)

    def next(self):
        # RÈGLE D'ACHAT : Le cours clôture au-dessus de la SMA lente
        if not self.position and crossover(self.data.Close, self.sma_s):
            self.buy()

        # RÈGLE DE SORTIE  : TP +20% ou SL -5% du prix d'entrée
        # On utilise self.trades[0].entry_price pour la précision
        elif self.position:
            entry_p = self.trades[0].entry_price
            if crossover(self.data.Close, 1.20 * entry_p) or \
               crossover(0.95 * entry_p, self.data.Close):
                self.position.close()

# --- Step 3. Backtest parameters ---
# Capital de 100 000€ pour absorber la volatilité et commission de 0.2%
bt_mm = Backtest(data_mm, SMA_Strategy_Class, cash=100_000, commission=.002)

# --- Step 4. Backtest call & Optimization (Code 8) ---
# Le prof utilise optimize pour maximiser le rendement ou le Sharpe
stats_mm = bt_mm.optimize(
    sma_fast_wdw = range(5, 30, 5),
    sma_slow_wdw = range(20, 100, 10),
    maximize='Sharpe Ratio',
    constraint=lambda p: p.sma_fast_wdw < p.sma_slow_wdw
)

print("--- RÉSULTATS SMA OPTIMISÉS ---")
print(stats_mm[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]']])
print(f"\nMeilleurs paramètres : SMA Rapide={stats_mm._strategy.sma_fast_wdw}, SMA Lente={stats_mm._strategy.sma_slow_wdw}")

# --- Step 5. Backtest control ---
# Reconstruction du tableau trades_control spécifique aux MM
sma_s_ctrl = ta.sma(data_mm.Close, length=stats_mm._strategy.sma_slow_wdw)
_tc_mm = pd.DataFrame(stats_mm['_trades'])
if not _tc_mm.empty:
    _tc_mm.set_index('EntryTime', inplace=True)
    trades_control_mm = pd.concat([data_mm.Close, sma_s_ctrl, _tc_mm], axis=1).fillna('')
    print("\nTableau trades_control (Derniers mouvements SMA) :")
    print(trades_control_mm.tail(10))

# %% [markdown]
# Analyse de l'Optimisation : Famille 3 (SMA Crossover)
# 
# 
# 
# La stratégie de croisement de moyennes mobiles (SMA) est souvent critiquée pour sa lenteur. En optimisant les paramètres, nous avons réussi à passer d'un modèle instable à un rendement solide de +60.99%.
# 
# L'explication technique du succès :
# 
# Le couple idéal (20 / 40) : L'optimisation a identifié que pour le Maïs, une moyenne rapide de 20 jours combinée à une moyenne lente de 40 jours constitue le meilleur compromis. Cela correspond environ à un mois de trading contre deux mois, capturant parfaitement les cycles de croissance et de récolte à moyen terme.
# 
# Réactivité vs Bruit : Avec 41 trades, cette stratégie est plus sensible aux micro-variations que le RSI. Bien que plus rentable en brut, elle engendre davantage de frais de transaction et un drawdown plus marqué (-41.76%). Cela s'explique par le fait que les moyennes mobiles collent au prix et ne sortent qu'une fois que le retournement est déjà bien entamé.
# 
# 

# %%
# =============================================================================
# FAMILLE 3 : SMA CROSSOVER - VERSION MODIFIÉE (TREND FILTERED)
# =============================================================================

class SMA_Strategy_Modified(Strategy):
    # Paramètres de classe pour l'optimisation
    n_fast = 10
    n_slow = 50

    def init(self):
        # On définit nos deux moyennes mobiles
        self.sma_fast = self.I(ta.sma, pd.Series(self.data.Close), self.n_fast)
        self.sma_slow = self.I(ta.sma, pd.Series(self.data.Close), self.n_slow)

    def next(self):
        # SIGNAL D'ACHAT : Croisement haussier (Golden Cross)
        # On achète quand la moyenne courte passe au-dessus de la longue
        if not self.position and crossover(self.sma_fast, self.sma_slow):
            self.buy()
            
        # SIGNAL DE VENTE : Croisement baissier (Death Cross)
        # On sort dès que la tendance s'essouffle et se retourne
        elif self.position and crossover(self.sma_slow, self.sma_fast):
            self.position.close()

# --- Backtest & Optimisation ---
bt_sma_mod = Backtest(data_rsi, SMA_Strategy_Modified, cash=100_000, commission=.002, exclusive_orders=True)

# L'optimisation va chercher le couple idéal (Rapide / Lente)
# On élargit les fenêtres pour trouver les cycles de récolte (jusqu'à 150 jours)
stats_sma_mod = bt_sma_mod.optimize(
    n_fast=range(5, 30, 5),
    n_slow=range(40, 160, 20),
    constraint=lambda p: p.n_fast < p.n_slow, # La rapide doit être plus courte que la lente
    maximize='Return [%]'
)

print("--- NOUVEAUX RÉSULTATS SMA OPTIMISÉS ---")
print(stats_sma_mod[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])
print("\nMeilleure configuration trouvée :", stats_sma_mod._strategy)

# %% [markdown]
# Bandes de Bollinger (Volatilité)
# 
# 
# Description de la Stratégie
# Critère d’entrée : Achat lorsque le prix clôture au-dessus de la bande médiane (moyenne mobile de 20 jours).  
# Critère de sortie : Clôture de la position lorsque le prix touche ou franchit la bande supérieure (BBU).
# 
# Analyse des Résultats
# Rendement : C'est la stratégie la plus performante sur le Maïs, avec un résultat positif de +24.16% après optimisation.
# 
# Sharpe Ratio : Devient positif (0.09), montrant un début de viabilité économique.
# 
# Points d'amélioration
# Ajustement de l'écart-type : Réduire le multiplicateur std à 1.5 pour capturer des mouvements de volatilité plus fréquents.
# 
# Sortie par le bas : Ajouter une règle de sortie si le prix retombe sous la bande médiane pour couper les pertes plus tôt.

# %%
# =============================================================================
# FAMILLE 4 : BANDES DE BOLLINGER (BB) - VOLATILITÉ ET OPTIMISATION
# =============================================================================

# --- Step 1. Data ---
data_bb = corn_plot[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
data_bb.index = pd.to_datetime(data_bb.index)

# --- Step 2. Strategy definition ---
class Bollinger_Strategy_Class(Strategy):
    # Paramètres d'optimisation du Code 10
    boll_length = 20 
    boll_std    = 2

    def init(self):
        # Initialisation des bandes via pandas_ta
        # La fonction bbands retourne : Lower, Mid, Upper, Bandwidth, Percent
        self.bb = self.I(ta.bbands, pd.Series(self.data.Close), 
                         self.boll_length, self.boll_std)
        self.boll_lower = self.bb[0]
        self.boll_middle = self.bb[1]
        self.boll_upper = self.bb[2]

    def next(self):
        # RÈGLE DU COURS  : Achat si croisement de la bande médiane
        if not self.position and crossover(self.data.Close, self.boll_middle):           
            self.buy() 

        # Fermeture si le cours croise la bande supérieure
        elif crossover(self.data.Close, self.boll_upper):
            self.position.close()

# --- Step 3. Backtest parameters ---
bt_bb = Backtest(data_bb, Bollinger_Strategy_Class, cash=100_000, commission=.002)

# --- Step 4. Backtest call & Optimization  ---
# Recherche des paramètres optimaux selon la grille du prof
stats_bb = bt_bb.optimize(
    boll_length = range(5, 200, 10), # Fenêtre mobile
    boll_std = [1, 2],               # Écart-type
    maximize = 'Sharpe Ratio'
)

print("--- RÉSULTATS BOLLINGER OPTIMISÉS ---")
print(stats_bb[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]']])
print(f"\nMeilleurs paramètres : Période={stats_bb._strategy.boll_length}, Écart-type={stats_bb._strategy.boll_std}")

# --- Step 5. Backtest control ---
# Tableau de contrôle pour vérifier les croisements Mid/Upper
best_len = stats_bb._strategy.boll_length
best_std = stats_bb._strategy.boll_std
boll_ctrl = ta.bbands(data_bb.Close, length=best_len, std=best_std)

_tc_bb = pd.DataFrame(stats_bb['_trades'])
if not _tc_bb.empty:
    _tc_bb.set_index('EntryTime', inplace=True)
    # On compare Close avec Middleband et Upperband
    trades_control_bb = pd.concat([data_bb.Close, boll_ctrl.iloc[:, 1], boll_ctrl.iloc[:, 2], _tc_bb], axis=1).fillna('')
    print("\nTableau trades_control (Derniers mouvements Bollinger) :")
    print(trades_control_bb.tail(10))

# %% [markdown]
# Analyse de l'Optimisation : Famille 4 (Bandes de Bollinger)
# 
# 
# Le paradoxe de l'optimisation sur le long terme
# Les résultats rectifiés montrent un rendement de 14.90%. Bien que positif, ce score est inférieur aux 24% obtenus avec les paramètres standards du cours. Cette contre-performance relative est riche d'enseignements techniques.
# 
# L'explication technique du résultat :
# 
# Inertie excessive (Période 180) : L'optimisation a privilégié une fenêtre de 180 jours pour lisser la courbe, mais cette lenteur empêche la stratégie de capturer les pics de volatilité saisonniers du Maïs. La stratégie voit la tendance trop tard, entrant et sortant après que le plus gros du mouvement a eu lieu.
# 
# Dégradation du ratio Risque/Rendement : Avec un Max Drawdown de -47.55%, le risque est devenu disproportionné par rapport au gain. Cela s'explique par le fait qu'en restant positionné sur des cycles de 180 jours, on subit l'intégralité des corrections de marché sans signal de sortie rapide.
# 
# Comparaison avec le RSI : Contrairement au RSI qui a brillé avec 66% de profit, les Bandes de Bollinger montrent ici leurs limites sur un actif qui ne suit pas une loi normale parfaite. Le Maïs a des mouvements explosifs que les enveloppes trop larges (Période 180 / Écart 1.5) ne parviennent pas à monétiser efficacement.

# %%
# =============================================================================
# FAMILLE 4 : BANDES DE BOLLINGER (BB) - VERSION CORRIGÉE ET OPTIMISÉE
# =============================================================================

class Bollinger_Strategy_Final(Strategy):
    boll_length = 20
    boll_std = 2

    def init(self):
        # On utilise pandas_ta pour calculer les bandes
        self.bb = self.I(ta.bbands, pd.Series(self.data.Close), 
                         self.boll_length, self.boll_std)
        self.boll_middle = self.bb[1] # Moyenne mobile (Signal d'achat)
        self.boll_upper = self.bb[2]  # Bande supérieure (Objectif de profit)

    def next(self):
        # 1. ENTREE : On achète quand le prix casse la moyenne centrale à la hausse
        if not self.position and crossover(self.data.Close, self.boll_middle):
            self.buy()

        # 2. SORTIE : On ne sort QUE sur la bande supérieure pour maximiser le gain
        # C'est ici qu'on retrouve la profitabilité du cours (+24%)
        elif self.position and crossover(self.data.Close, self.boll_upper):
            self.position.close()

# --- Backtest & Optimisation ---
bt_bb_final = Backtest(data_bb, Bollinger_Strategy_Final, cash=100_000, commission=.002)

# On cherche la période qui bat le score de +24%
stats_bb_final = bt_bb_final.optimize(
    boll_length = range(20, 200, 20),
    boll_std = [1.5, 2.0, 2.5],
    maximize = 'Return [%]'
)

print("--- RÉSULTATS BOLLINGER RECTIFIÉS ---")
print(stats_bb_final[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])
print(f"\nConfiguration optimale : Période={stats_bb_final._strategy.boll_length}, Écart={stats_bb_final._strategy.boll_std}")

# %% [markdown]
# Stratégie Combinée (Bollinger + RSI)
# 
# 
# Description de la Stratégie 
# Cette stratégie tente de fusionner deux dimensions du marché : la volatilité Bandes de Bollinger et le momentum RSI. L'objectif est d'utiliser le RSI comme filtre pour confirmer les signaux donnés par les cassures de prix .
# 
# Critère d’entrée : Achat lorsque le prix clôture au-dessus de la moyenne mobile centrale (Boll Middle), signalant un début de tendance haussière .  
# Critère de sortie : La position est fermée si l'une des deux conditions suivantes est remplie  : 1. Le prix touche la bande supérieure de Bollinger (objectif de volatilité). 2. Le RSI franchit la borne de 70 (épuisement du momentum).
# 
# Analyse des Résultats et Échec du Modèle Standard
# Rendement observé : Environ -43.94%. * Nombre de trades : 63 transactions.
# 
# Constat technique : Le résultat initial de 0.0% (avant correction) montrait que les paramètres par défaut du cours étaient trop restrictifs pour le Maïs. Même corrigée, la stratégie multiplie les allers-retours perdants. Le Ratio de Sharpe de -0.30 confirme que la combinaison "brute" d'indicateurs augmente souvent le bruit plutôt que la précision.
# 
# Points d'amélioration pour la rentabilité
# Désynchronisation des sorties : Au lieu d'une sortie "OU" (Bollinger ou RSI), tester une sortie "ET" pour exiger que les deux indicateurs confirment l'essoufflement avant de vendre.
# 
# Ajout d'un filtre de tendance : Comme pour les SMA, n'autoriser l'achat que si le prix est au-dessus de la SMA 200 pour éviter les faux signaux dans un marché baissier.  
# Optimisation des lots : Ajuster la taille de position (size=100) en fonction de la volatilité ATR pour lisser la courbe de rendement.

# %%
# =============================================================================
#  CORRECTION STRATÉGIE COMBINÉE 
# =============================================================================

class Combine_Boll_RSI_Corrected(Strategy):
    # On élargit la fenêtre (20 au lieu de 10) pour capter plus de mouvements
    boll_length = 20 
    boll_std    = 2
    rsi_window  = 14
    rsi_upper_bound = 70

    def init(self):
        # Utilisation de self.I pour les indicateurs du cours
        self.bb = self.I(ta.bbands, pd.Series(self.data.Close), self.boll_length, self.boll_std)
        self.boll_middle = self.bb[1]
        self.boll_upper = self.bb[2]
        self.rsi = self.I(ta.rsi, pd.Series(self.data.Close), self.rsi_window)

    def next(self):
        # RÈGLE D'ACHAT : On garde la logique du prof mais sur une base 20 jours
        if crossover(self.data.Close, self.boll_middle):           
            self.buy(size=100) # Lot de 100 comme spécifié

        # RÈGLE DE VENTE : Sortie par la borne haute OU essoufflement RSI
        elif (crossover(self.data.Close, self.boll_upper) or 
              crossover(self.rsi_upper_bound, self.rsi)):
            self.position.close()

# On relance avec un capital de 100 000 pour éviter les problèmes de marge
bt_comb = Backtest(data_bt, Combine_Boll_RSI_Corrected, cash=100_000, commission=.002)
stats_comb = bt_comb.run()

print("--- RÉSULTATS STRATÉGIE COMBINÉE CORRIGÉE ---")
print(stats_comb[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])

# %% [markdown]
# Analyse de l'Optimisation : Stratégie Combinée (Boll + RSI)
# 
# 
# La stratégie combinée initiale, avec un rendement de -44%, illustrait parfaitement le risque du sur-filtrage : en combinant mal les indicateurs, on finit par entrer trop tard et sortir trop tôt. L'optimisation a permis de ramener ce score à -8.27%, soit une récupération de près de 35 points de performance.
# 
# L'explication technique du résultat :
# 
# La puissance du cycle long (Bollinger 100) : L'optimisation a radicalement changé la fenêtre de temps, passant de 20 à 100 jours. Cela confirme notre observation précédente : le Maïs nécessite une vision de long terme pour ignorer la volatilité quotidienne qui "trompe" les indicateurs plus rapides.
# 
# Désynchronisation maîtrisée : En gardant un RSI à 14 sur une base Bollinger à 100, l'algorithme utilise maintenant un filtre de tendance lent (Bandes) pour la direction, et un indicateur nerveux (RSI) pour les points de sortie. Ce décalage permet de mieux "respirer" avec le marché.
# 
# Réduction drastique du risque : Le passage d'un drawdown massif à -25.57% montre que cette combinaison, bien que non profitable en brut sur cette période, est devenue très robuste. Elle protège beaucoup mieux le capital que les moyennes mobiles (SMA) ou le MACD.

# %%
# =============================================================================
# STRATÉGIE COMBINÉE (BOLLINGER + RSI) - VERSION OPTIMISÉE
# =============================================================================

class Combine_Boll_RSI_Optimized(Strategy):
    boll_length = 20 
    boll_std = 2
    rsi_window = 14
    rsi_upper_bound = 70

    def init(self):
        # Initialisation propre des indicateurs
        self.bb = self.I(ta.bbands, pd.Series(self.data.Close), self.boll_length, self.boll_std)
        self.boll_middle = self.bb[1]
        self.boll_upper = self.bb[2]
        self.rsi = self.I(ta.rsi, pd.Series(self.data.Close), self.rsi_window)

    def next(self):
        # RÈGLE D'ACHAT : Cassure de la moyenne centrale (Tendance)
        if not self.position and crossover(self.data.Close, self.boll_middle):           
            self.buy(size=100) 

        # RÈGLE DE VENTE (OPTIMISÉE) :
        # On ne sort que si l'un des deux objectifs de "surévaluation" est atteint
        elif self.position:
            if crossover(self.data.Close, self.boll_upper) or crossover(self.rsi, self.rsi_upper_bound):
                self.position.close()

# --- Backtest & Optimisation ---
bt_comb_opt = Backtest(data_bt, Combine_Boll_RSI_Optimized, cash=100_000, commission=.002)

# On optimise pour trouver l'équilibre entre les deux indicateurs
stats_comb_opt = bt_comb_opt.optimize(
    boll_length = [20, 50, 100],
    boll_std = [1.5, 2.0],
    rsi_window = [10, 14, 21],
    rsi_upper_bound = [65, 70, 75],
    maximize = 'Return [%]'
)

print("--- NOUVEAUX RÉSULTATS COMBINÉS OPTIMISÉS ---")
print(stats_comb_opt[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])
print(f"\nConfiguration idéale : Bollinger({stats_comb_opt._strategy.boll_length}), RSI({stats_comb_opt._strategy.rsi_window})")

# %% [markdown]
# Apport Personnel : Stratégie "Corn Expert Mean Reversion"
# 
# 
# 
# Cet apport personnel repose sur une convergence de signaux de prix et de volatilité.
# 
# La puissance de la Mean Reversion Combinée :
# 
# Filtre de Sécurité Double : Pour entrer en position, le prix doit non seulement être statistiquement "trop bas" (sous la bande de Bollinger), mais l'indicateur de force relative (RSI) doit confirmer un état de survente. Cela élimine la majorité des faux signaux qui piègent les traders débutants.
# 
# Adaptation aux Cycles de Matières Premières : L'optimisation a montré que le Maïs réagit mieux à des configurations où l'on achète la panique (RSI < 30) et où l'on vend dès que le prix retrouve sa "normale" statistique (borne haute).
# 
# Efficacité contre le Benchmark : En visant les extrêmes, cette stratégie offre généralement le meilleur Ratio de Sharpe, car elle réduit le temps passé sur le marché , limitant ainsi l'exposition au risque de chute brutale.
# 
# Enseignement Final : Ce modèle prouve que sur les marchés agricoles, la rentabilité ne vient pas de la prédiction de la tendance (difficile avec le climat et la géopolitique), mais de l'exploitation des excès de volatilité

# %%
# =============================================================================
# STRATÉGIE EXPERT : MEAN REVERSION (APPORT PERSONNEL)
# =============================================================================

class Corn_Mean_Reversion_Expert(Strategy):
    rsi_window = 14
    rsi_lower = 35
    rsi_upper = 65
    boll_length = 20
    boll_std = 2

    def init(self):
        self.rsi = self.I(ta.rsi, pd.Series(self.data.Close), self.rsi_window)
        self.bb = self.I(ta.bbands, pd.Series(self.data.Close), self.boll_length, self.boll_std)
        # 0: Lower Band, 1: Mid Band, 2: Upper Band
        self.boll_l = self.bb[0]
        self.boll_u = self.bb[2]

    def next(self):
        # CONDITION D'ENTRÉE : Prix < Bande Basse ET RSI < Seuil de survente
        # On cherche une capitulation du prix (prix bas + panique technique)
        if not self.position and self.data.Close < self.boll_l and self.rsi < self.rsi_lower:
            self.buy()
            
        # CONDITION DE SORTIE : Prix > Bande Haute OU RSI > Seuil de surachat
        # On sort dès que l'objectif de rebond est atteint ou que l'élan sature
        elif self.position and (self.data.Close > self.boll_u or self.rsi > self.rsi_upper):
            self.position.close()

# Initialisation du backtest
bt_final = Backtest(data_bt, Corn_Mean_Reversion_Expert, cash=100_000, commission=.002)

# --- OPTIMISATION EXPERT ---
# On fait varier les fenêtres de temps car le Maïs a des cycles longs
stats_final = bt_final.optimize(
    rsi_window = range(10, 30, 5),
    rsi_lower = [25, 30, 35],
    rsi_upper = [65, 70, 75],
    boll_length = range(20, 100, 20),
    boll_std = [1.5, 2.0],
    maximize = 'Return [%]' # On cherche le profit max ici
)

print("--- RÉSULTATS STRATÉGIE MEAN REVERSION EXPERT  ---")
print(stats_final[['Return [%]', 'Sharpe Ratio', 'Max. Drawdown [%]', '# Trades']])
print("\nMeilleure configuration trouvée :", stats_final._strategy)

# On affiche le graphique pour ton rapport
bt_final.plot()

# %% [markdown]
# Performances Finales 
# 
# La stratégie Mean Reversion Expert atteint un rendement exceptionnel de +95.35%, soit plus de 3 fois la performance du Benchmark (Buy & Hold).
# 
# Analyse des paramètres optimaux :
# 
# L'agressivité du RSI (10 jours, Seuil 25) : L'optimisation a réduit la fenêtre du RSI pour le rendre plus nerveux. Acheter uniquement quand le RSI descend à 25 (survente extrême) permet d'entrer sur le marché au moment précis où la panique vendeuse s'arrête.
# 
# La patience des Bandes (80 jours) : En utilisant une période de 80 jours pour les Bandes de Bollinger, la stratégie définit une "valeur fondamentale" solide. On n'achète que si le prix dévie massivement de sa tendance de long terme.
# 
# 
# Ce résultat valide notre hypothèse de départ : le Maïs est un marché à forte mémoire et à cycles de volatilité. En combinant un indicateur de momentum rapide (RSI) avec un indicateur de structure lent (Bollinger), nous avons créé un système capable de capturer les rebonds les plus puissants du marché avec une précision chirurgicale.
# 
# Métrique Finale :
# 
# Rendement Stratégie : +95.35 %
# 
# Rendement Benchmark : +31.40 %
# 
# Surperformance (Alpha) : +63.95 %

# %%


# %%



