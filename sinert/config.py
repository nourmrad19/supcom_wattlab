"""Configuration centrale du projet SUP'COM WattLab (Projet 2 - SInERT).

Toutes les hypothèses chiffrées sont regroupées ici pour pouvoir être
discutées à l'oral et modifiées sans toucher au code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "SINERT_DATA_CONCENTRATOR"   # fichiers bruts VMU-C
ART_DIR = ROOT / "artifacts"                               # résultats du pipeline
ART_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- données
STEP_MIN = 15
STEPS_DAY = 96            # 24 h x 4
STEPS_WEEK = 672          # 7 j x 96
START = "2024-09-01"
END = "2026-08-31 23:45"

# Compteurs Carlo Gavazzi EM24 raccordés au concentrateur VMU-C EM.
# (noms d'usage plausibles pour le campus d'El Ghazala : à remplacer par
#  les identifiants Modbus réels si vous disposez de l'export SInERT)
METERS = {
    "TGBT": "TGBT – Arrivée MT (poste 30 kV)",
    "BLOC_A": "Bloc A – Amphis & salles de cours",
    "BLOC_B": "Bloc B – Laboratoires TIC",
    "ADMIN": "Administration & Bibliothèque",
    "DATACENTER": "Salle serveurs / Data center",
    "RESTO": "Restaurant & Foyer",
}

# Colonnes physiques telles qu'exportées par le VMU-C (cf. cahier des charges)
RAW_COLS = {
    "kWh [ABS]": "Ea_cum",        # énergie active cumulée
    "kVARh [ABS]": "Er_cum",      # énergie réactive cumulée
    "kW dmd [MAX]": "Pmax",       # demande active max sur le pas
    "kVA dmd [MAX]": "Smax",      # demande apparente max sur le pas
}
TARGETS = ["Ea", "Er", "Pmax", "Smax"]   # ΔEa (kWh/15min), ΔEr, Pmax (kW), Smax (kVA)
CAL_FEATS = ["h_sin", "h_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "activity"]
FEATS_11 = TARGETS + CAL_FEATS            # les 11 variables caractéristiques

# Découpage temporel (pas de fuite : tout est chronologique)
TRAIN_END = "2026-02-14 23:45"
VAL_END = "2026-03-31 23:45"
TEST_END = "2026-07-31 23:45"            # test = avril -> juillet 2026 (inclut l'horaire d'été STEG)

# ---------------------------------------------------------------- tarif STEG MT
# Grille MT « postes horaires » en vigueur depuis le 01/10/2022 (HT).
STEG = {
    "price_mill_kwh": {"jour": 290, "pointe_matin_ete": 417, "pointe": 377, "soir": 377, "nuit": 222},
    "redevance_mill_kw_mois": 11_000,
    "pr_weights": {"pointe": 0.4, "pointe_matin_ete": 0.3, "jour": 0.2, "soir": 0.1},
    "depassement_dt_kw": 44.0,            # tiers du taux annuel (132 DT/kW/an)
    "surtaxe_municipale_mill_kwh": 5,
    "fte_mill_kwh": 0,                    # Fonds de Transition Énergétique : mettre 5 si applicable
    "tva": 0.19,
}
# Puissances souscrites (kW) par poste – hypothèse SUP'COM, optimisable dans le dashboard
P_SOUSCRITE = {"pointe": 330, "pointe_matin_ete": 360, "jour": 360, "soir": 300}
S_TRANSFO_KVA = 630        # transformateur MT/BT supposé (alerte saturation)
# Règle du cahier des charges : pénalité si PF < 0.9. La règle STEG officielle
# (bande neutre 0.80-0.90, bonus au-dessus de 0.90) est aussi disponible.
PF_MODE = "cahier"         # "cahier" ou "steg"

# ---------------------------------------------------------------- environnement
CO2_KG_KWH = 0.46          # facteur d'émission réseau tunisien (hypothèse à confirmer ANME/STEG)
PV_YIELD_KWH_KWC = 1650    # productible annuel Tunis (hypothèse)
SEED = 2026
