"""Serveur MCP (FastMCP) générique pour les fiches de score du jeu 7 Wonders.

Lancement autonome : python mcp_7wonders_server.py  (transport stdio)
"""
import os

import pandas as pd
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("SevenWondersServer")

_HERE = os.path.dirname(os.path.abspath(__file__))
_NOM_CSV = "board_game_7wonders_scorecards.csv"

CSV_PATH = next(
    (p for p in (
        os.path.join(_HERE, "data", _NOM_CSV),
        os.path.join(_HERE, "..", "data", _NOM_CSV),
    ) if os.path.exists(p)),
    os.path.join(_HERE, "data", _NOM_CSV),
)

CATEGORIES = [
    "Wonder", "Treasury", "Military", "Civilian", "Commercial",
    "Guilds", "Scientific", "Cities", "Leaders",
]
LABELS = {0: "perdant", 1: "intermédiaire", 2: "gagnant"}


def load_clean() -> pd.DataFrame:
    """Charge le CSV et applique le même nettoyage que le notebook."""
    df = pd.read_csv(CSV_PATH, sep=";", encoding="utf-8-sig")
    df = df.dropna(subset=["Number of players", "Mode", "Winner_looser", "Score"])
    df = df.drop_duplicates()
    df["Winner_looser"] = df["Winner_looser"].astype(int).map(LABELS)
    return df


def _apply_filter(df: pd.DataFrame, filter_col: str, filter_val: str) -> tuple[pd.DataFrame, str | None]:
    """Filtre optionnel sur une colonne (gère les types numériques et texte)."""
    if not filter_col:
        return df, None
    if filter_col not in df.columns:
        return df, f"Colonne de filtre '{filter_col}' introuvable. Colonnes : {', '.join(df.columns)}"

    serie = df[filter_col]
    if pd.api.types.is_numeric_dtype(serie):
        try:
            val = float(filter_val)
            filtered = df[serie == val]
        except ValueError:
            return df, f"La valeur '{filter_val}' n'est pas numérique pour '{filter_col}'."
    else:
        filtered = df[serie.astype(str).str.lower() == str(filter_val).strip().lower()]

    if filtered.empty:
        return filtered, f"Aucune donnée trouvée pour {filter_col} = '{filter_val}'."
    return filtered, None


@mcp.tool()
def describe_dataset() -> str:
    """Donne un aperçu du jeu de données 7 Wonders : nombre de fiches de score,
    nombre de parties, colonnes, modes de jeu et nombres de joueurs possibles.
    À appeler EN PREMIER pour connaître les noms exacts des colonnes."""
    try:
        df = load_clean()
        modes = ", ".join(sorted(df["Mode"].unique()))
        nb_joueurs = ", ".join(str(n) for n in sorted(df["Number of players"].unique()))
        return (
            f"{len(df)} fiches de score (une par joueur), "
            f"{df['id_Game'].nunique()} parties, {df.shape[1]} colonnes.\n"
            f"Colonnes : {', '.join(df.columns)}\n"
            f"Modes : {modes}\n"
            f"Nombres de joueurs : {nb_joueurs}\n"
            f"Types de points : {', '.join(CATEGORIES)}"
        )
    except Exception as e:
        return f"Erreur dans describe_dataset : {e}"


@mcp.tool()
def group_stats(
    target_col: str,
    group_by: str = "",
    filter_col: str = "",
    filter_val: str = "",
) -> str:
    """Calcule les statistiques descriptives d'une colonne, globalement ou par groupe,
    avec filtre optionnel.
    - Variable numérique : n, moyenne, médiane, écart-type, min, max.
    - Variable textuelle : compte et pourcentage de chaque valeur.
    Exemples :
      - Stats globales d'une colonne : target_col='Score'
      - Scores par mode : target_col='Score', group_by='Mode'
      - Scores par nombre de joueurs en mode Night : target_col='Score', group_by='Number of players', filter_col='Mode', filter_val='Night'
    Args:
        target_col: Colonne à analyser.
        group_by: Colonne de regroupement (optionnel).
        filter_col: Colonne sur laquelle filtrer avant calcul (optionnel).
        filter_val: Valeur du filtre (optionnel, requis si filter_col est renseigné).
    """
    try:
        df = load_clean()
        df, err = _apply_filter(df, filter_col, filter_val)
        if err:
            return err

        if target_col not in df.columns:
            return f"Colonne '{target_col}' introuvable. Colonnes : {', '.join(df.columns)}"
        if group_by and group_by not in df.columns:
            return f"Colonne de regroupement '{group_by}' introuvable. Colonnes : {', '.join(df.columns)}"

        filtre_txt = f" (filtre : {filter_col}={filter_val})" if filter_col else ""
        is_num = pd.api.types.is_numeric_dtype(df[target_col])

        if not group_by:
            serie = df[target_col].dropna()
            if is_num:
                return (
                    f"Statistiques pour '{target_col}'{filtre_txt} (numérique, n={len(serie)}) :\n"
                    f"  moyenne={serie.mean():.2f}, médiane={serie.median():.2f}, "
                    f"écart-type={serie.std():.2f}, min={serie.min()}, max={serie.max()}"
                )
            counts = serie.value_counts()
            lignes = [f"  {val} : {cnt} ({cnt / len(serie) * 100:.1f} %)" for val, cnt in counts.items()]
            return f"Compte des valeurs pour '{target_col}'{filtre_txt} (n={len(serie)}) :\n" + "\n".join(lignes)

        lignes = [f"Statistiques de '{target_col}' par '{group_by}'{filtre_txt} :"]
        for grp, g in df.groupby(group_by)[target_col]:
            g = g.dropna()
            if is_num:
                lignes.append(
                    f"  {grp} : n={len(g)}, moyenne={g.mean():.1f}, médiane={g.median():.1f}, "
                    f"écart-type={g.std():.1f}, min={g.min()}, max={g.max()}"
                )
            else:
                top = ", ".join(f"{k}={v}" for k, v in g.value_counts().items())
                lignes.append(f"  {grp} (n={len(g)}) : {top}")
        return "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans group_stats : {e}"


@mcp.tool()
def compare_categories_by_group(
    group_by: str = "Winner_looser",
    categories: str = "",
    stat: str = "mean",
    filter_col: str = "",
    filter_val: str = "",
) -> str:
    """Compare plusieurs colonnes de points (Wonder, Military, Guilds, etc.) selon
    une colonne de regroupement, avec choix de la statistique et filtre optionnel.
    Exemple par défaut : points moyens par type selon le résultat (gagnant/intermédiaire/perdant).
    Args:
        group_by: Colonne de regroupement (défaut : 'Winner_looser').
        categories: Liste de colonnes séparées par des virgules (vide = tous les types de points).
        stat: Statistique à calculer : 'mean', 'median', 'min' ou 'max' (défaut : 'mean').
        filter_col: Colonne de filtre optionnelle.
        filter_val: Valeur du filtre optionnelle.
    """
    try:
        df = load_clean()
        df, err = _apply_filter(df, filter_col, filter_val)
        if err:
            return err

        if group_by not in df.columns:
            return f"Colonne '{group_by}' introuvable. Colonnes : {', '.join(df.columns)}"

        if stat not in {"mean", "median", "min", "max"}:
            return "Paramètre 'stat' invalide. Valeurs acceptées : mean, median, min, max."

        if categories.strip():
            cols = [c.strip() for c in categories.split(",") if c.strip()]
            inconnues = [c for c in cols if c not in df.columns]
            if inconnues:
                return f"Colonnes introuvables : {', '.join(inconnues)}"
        else:
            cols = CATEGORIES

        agg_cols = cols + (["Score"] if "Score" not in cols else [])
        res = df.groupby(group_by)[agg_cols].agg(stat).round(1)

        filtre_txt = f" (filtre : {filter_col}={filter_val})" if filter_col else ""
        lignes = [f"Points ({stat}) par type selon '{group_by}'{filtre_txt} :"]

        ordre = ["gagnant", "intermédiaire", "perdant"] if group_by == "Winner_looser" else list(res.index)
        for grp in ordre:
            if grp in res.index:
                detail = ", ".join(f"{c}={res.loc[grp, c]}" for c in cols)
                lignes.append(f"  {grp} (Score={res.loc[grp, 'Score']}) : {detail}")
        return "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans compare_categories_by_group : {e}"


@mcp.tool()
def game_extremes_stats(
    metric_col: str = "Score",
    group_by: str = "Number of players",
    analysis: str = "ties",
    filter_col: str = "",
    filter_val: str = "",
) -> str:
    """Analyse les résultats au niveau de chaque partie (id_Game) selon une métrique.
    - analysis='ties' : part de parties où plusieurs joueurs sont ex-aequo en tête sur metric_col.
    - analysis='margin' : écart moyen et médian entre le 1er et le 2e joueur de chaque partie.
    - analysis='winner_score' : moyenne, médiane, min et max du meilleur score de chaque partie.
    Args:
        metric_col: Colonne numérique évaluée par partie (défaut : 'Score').
        group_by: Colonne de regroupement des parties (défaut : 'Number of players').
        analysis: Type d'analyse : 'ties', 'margin' ou 'winner_score' (défaut : 'ties').
        filter_col: Colonne de filtre optionnelle.
        filter_val: Valeur du filtre optionnelle.
    """
    try:
        df = load_clean()
        df, err = _apply_filter(df, filter_col, filter_val)
        if err:
            return err

        if metric_col not in df.columns or not pd.api.types.is_numeric_dtype(df[metric_col]):
            return f"Colonne numérique '{metric_col}' introuvable."
        if group_by not in df.columns:
            return f"Colonne '{group_by}' introuvable."
        if analysis not in {"ties", "margin", "winner_score"}:
            return "Paramètre 'analysis' invalide. Valeurs acceptées : ties, margin, winner_score."

        filtre_txt = f" (filtre : {filter_col}={filter_val})" if filter_col else ""
        games = df.drop_duplicates("id_Game").set_index("id_Game")[[group_by]].copy()

        if analysis == "ties":
            best = df.groupby("id_Game")[metric_col].transform("max")
            nb_top = df[df[metric_col] == best].groupby("id_Game").size().rename("nb_top")
            games = games.join(nb_top)
            games["ex_aequo"] = games["nb_top"] > 1

            lignes = [f"Parties avec ex-aequo en tête sur '{metric_col}' par '{group_by}'{filtre_txt} :"]
            for grp, g in games.groupby(group_by):
                lignes.append(
                    f"  {grp} : {int(g['ex_aequo'].sum())} parties ex-aequo "
                    f"sur {len(g)} ({g['ex_aequo'].mean() * 100:.1f} %)"
                )
            lignes.append(
                f"Total : {int(games['ex_aequo'].sum())} parties ex-aequo "
                f"sur {len(games)} ({games['ex_aequo'].mean() * 100:.1f} %)"
            )
            return "\n".join(lignes)

        if analysis == "margin":
            def _gap(s):
                vals = s.sort_values(ascending=False).values
                return float(vals[0] - vals[1]) if len(vals) >= 2 else 0.0

            games["margin"] = df.groupby("id_Game")[metric_col].apply(_gap)
            lignes = [f"Écart 1er–2e sur '{metric_col}' par '{group_by}'{filtre_txt} :"]
            for grp, g in games.groupby(group_by)["margin"]:
                lignes.append(f"  {grp} (n={len(g)}) : écart moyen={g.mean():.1f}, médiane={g.median():.1f}, max={g.max():.1f}")
            return "\n".join(lignes)

        games["max_val"] = df.groupby("id_Game")[metric_col].max()
        lignes = [f"Meilleur '{metric_col}' par partie selon '{group_by}'{filtre_txt} :"]
        for grp, g in games.groupby(group_by)["max_val"]:
            lignes.append(f"  {grp} (n={len(g)}) : moyenne={g.mean():.1f}, médiane={g.median():.1f}, min={g.min()}, max={g.max()}")
        return "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans game_extremes_stats : {e}"


@mcp.tool()
def standardize_variable(
    column: str,
    group_by: str = "",
    z_threshold: float = 2.0,
    filter_col: str = "",
    filter_val: str = "",
) -> str:
    """Standardise une variable numérique (z-score : (x - moyenne) / écart-type),
    compte les valeurs extrêmes au-delà de z_threshold et peut afficher le z-score moyen par groupe.
    Args:
        column: Colonne numérique à standardiser.
        group_by: Colonne de regroupement pour comparer les z-scores moyens (optionnel).
        z_threshold: Seuil |z| pour compter les valeurs extrêmes (défaut : 2.0).
        filter_col: Colonne de filtre optionnelle.
        filter_val: Valeur du filtre optionnelle.
    """
    try:
        df = load_clean()
        df, err = _apply_filter(df, filter_col, filter_val)
        if err:
            return err

        if column not in df.columns:
            return f"Colonne '{column}' introuvable. Colonnes : {', '.join(df.columns)}"
        if group_by and group_by not in df.columns:
            return f"Colonne de regroupement '{group_by}' introuvable."

        serie = df[column].dropna()
        if not pd.api.types.is_numeric_dtype(serie):
            return f"La colonne '{column}' n'est pas numérique et ne peut pas être standardisée."

        std = serie.std()
        if std == 0 or pd.isna(std):
            return f"Impossible de standardiser '{column}' : l'écart-type est nul."

        mean = serie.mean()
        z = (serie - mean) / std
        outliers = int((z.abs() > z_threshold).sum())
        filtre_txt = f" (filtre : {filter_col}={filter_val})" if filter_col else ""

        lignes = [
            f"Standardisation (z-score) de '{column}'{filtre_txt} (n={len(z)}) :",
            f"  Origine : moyenne={mean:.2f}, écart-type={std:.2f}",
            f"  Z-score : médiane={z.median():.2f}, min={z.min():.2f}, max={z.max():.2f}",
            f"  Valeurs extrêmes (|z| > {z_threshold}) : {outliers} ({outliers / len(z) * 100:.1f} %)",
        ]

        if group_by:
            df_z = df.loc[z.index, [group_by]].copy()
            df_z["z"] = z
            lignes.append(f"  Z-score moyen par '{group_by}' :")
            for grp, val in df_z.groupby(group_by)["z"].mean().items():
                lignes.append(f"    {grp} : {val:+.2f}")

        return "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans standardize_variable : {e}"


if __name__ == "__main__":
    mcp.run()