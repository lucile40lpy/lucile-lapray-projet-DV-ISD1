"""Serveur MCP (FastMCP) pour les fiches de score du jeu 7 Wonders.

Lancement autonome : python mcp_7wonders_server.py  (transport stdio)
"""
import os

import pandas as pd
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("SevenWondersServer")

# Chemin relatif au fichier, jamais au dossier courant
_HERE = os.path.dirname(os.path.abspath(__file__))
_NOM_CSV = "board_game_7wonders_scorecards.csv"

# Cherche data/ à côté du serveur, puis dans le dossier parent
CSV_PATH = next(
    (p for p in (
        os.path.join(_HERE, "data", _NOM_CSV),
        os.path.join(_HERE, "..", "data", _NOM_CSV),
    ) if os.path.exists(p)),
    os.path.join(_HERE, "data", _NOM_CSV),
)

CATEGORIES = ["Wonder", "Treasury", "Military", "Civilian", "Commercial",
              "Guilds", "Scientific", "Cities", "Leaders"]
LABELS = {0: "perdant", 1: "intermédiaire", 2: "gagnant"}


def load_clean() -> pd.DataFrame:
    """Charge le CSV et applique le même nettoyage que le notebook."""
    df = pd.read_csv(CSV_PATH, sep=";", encoding="utf-8-sig")
    df = df.dropna(subset=["Number of players", "Mode", "Winner_looser", "Score"])
    df = df.drop_duplicates()
    df["Winner_looser"] = df["Winner_looser"].astype(int).map(LABELS)
    return df


@mcp.tool()
def describe_dataset() -> str:
    """Donne un aperçu du jeu de données 7 Wonders : nombre de fiches de score,
    nombre de parties, colonnes, modes de jeu et nombres de joueurs possibles.
    À appeler EN PREMIER pour connaître les données disponibles."""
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
def tie_stats() -> str:
    """Calcule la part de parties où plusieurs joueurs sont ex-aequo avec le
    meilleur score, détaillée pour chaque nombre de joueurs (3, 4, 5, 6, 7) et au total."""
    try:
        df = load_clean()
        best = df.groupby("id_Game")["Score"].transform("max")
        winners = df[df["Score"] == best].groupby("id_Game").size().rename("nb_gagnants")
        games = df.drop_duplicates("id_Game").set_index("id_Game")[["Number of players"]]
        games = games.join(winners)
        games["ex_aequo"] = games["nb_gagnants"] > 1

        lignes = []
        for n, g in games.groupby("Number of players"):
            lignes.append(
                f"  {n} joueurs : {int(g['ex_aequo'].sum())} parties ex-aequo "
                f"sur {len(g)} ({g['ex_aequo'].mean() * 100:.1f} %)"
            )
        total = (
            f"Total : {int(games['ex_aequo'].sum())} parties ex-aequo "
            f"sur {len(games)} ({games['ex_aequo'].mean() * 100:.1f} %)"
        )
        return "Parties avec ex-aequo en tête :\n" + "\n".join(lignes) + "\n" + total
    except Exception as e:
        return f"Erreur dans tie_stats : {e}"


@mcp.tool()
def score_by_mode() -> str:
    """Compare la distribution des scores entre les modes de jeu (Day / Night) :
    nombre de fiches, moyenne, médiane, écart-type, min et max."""
    try:
        df = load_clean()
        lignes = ["Scores par mode :"]
        for mode, g in df.groupby("Mode")["Score"]:
            lignes.append(
                f"  {mode} : n={len(g)}, moyenne={g.mean():.1f}, médiane={g.median():.1f}, "
                f"écart-type={g.std():.1f}, min={g.min()}, max={g.max()}"
            )
        return "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans score_by_mode : {e}"


@mcp.tool()
def points_by_result() -> str:
    """Retourne le nombre moyen de points par type (Wonder, Military, Guilds,
    Commercial, Scientific, Civilian, Treasury, Cities, Leaders) selon le
    résultat du joueur (gagnant / intermédiaire / perdant). Sert à savoir quels
    types de points mènent à la victoire."""
    try:
        df = load_clean()
        moyennes = df.groupby("Winner_looser")[CATEGORIES + ["Score"]].mean().round(1)
        lignes = ["Points moyens par type selon le résultat :"]
        for resultat in ["gagnant", "intermédiaire", "perdant"]:
            if resultat in moyennes.index:
                detail = ", ".join(f"{c}={moyennes.loc[resultat, c]}" for c in CATEGORIES)
                lignes.append(
                    f"  {resultat} (score moyen {moyennes.loc[resultat, 'Score']}) : {detail}"
                )
        return "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans points_by_result : {e}"

@mcp.tool()
def variable_stats(column: str) -> str:
    """Calcule les statistiques descriptives d'une colonne du jeu de données 7 Wonders.
    - Pour une variable numérique (int/float) : renvoie moyenne, médiane, min et max.
    - Pour une variable catégorielle (str) : renvoie le compte de chaque valeur.
    Args:
        column: Nom exact de la colonne à analyser.
    """
    try:
        df = load_clean()
        if column not in df.columns:
            return f"Colonne '{column}' introuvable. Colonnes disponibles : {', '.join(df.columns)}"

        serie = df[column].dropna()
        if pd.api.types.is_numeric_dtype(serie):
            return (
                f"Statistiques pour '{column}' (numérique, n={len(serie)}) :\n"
                f"  moyenne = {serie.mean():.2f}\n"
                f"  médiane = {serie.median():.2f}\n"
                f"  min     = {serie.min()}\n"
                f"  max     = {serie.max()}"
            )
        else:
            counts = serie.value_counts()
            lignes = [f"  {val} : {cnt} ({cnt / len(serie) * 100:.1f} %)" for val, cnt in counts.items()]
            return f"Compte des valeurs pour '{column}' (catégorielle, n={len(serie)}) :\n" + "\n".join(lignes)
    except Exception as e:
        return f"Erreur dans variable_stats : {e}"


@mcp.tool()
def standardize_variable(column: str) -> str:
    """Standardise une variable numérique (z-score : (x - moyenne) / écart-type)
    et retourne un résumé de la distribution standardisée.
    Args:
        column: Nom exact de la colonne numérique à standardiser.
    """
    try:
        df = load_clean()
        if column not in df.columns:
            return f"Colonne '{column}' introuvable. Colonnes disponibles : {', '.join(df.columns)}"

        serie = df[column].dropna()
        if not pd.api.types.is_numeric_dtype(serie):
            return f"La colonne '{column}' n'est pas numérique et ne peut pas être standardisée."

        std = serie.std()
        if std == 0 or pd.isna(std):
            return f"Impossible de standardiser '{column}' : l'écart-type est nul."

        mean = serie.mean()
        z = (serie - mean) / std
        outliers = int((z.abs() > 2).sum())

        return (
            f"Standardisation (z-score) de '{column}' (n={len(z)}) :\n"
            f"  Paramètres d'origine : moyenne={mean:.2f}, écart-type={std:.2f}\n"
            f"  Distribution standardisée : moyenne={z.mean():.2f}, écart-type={z.std():.2f}, "
            f"médiane={z.median():.2f}, min={z.min():.2f}, max={z.max():.2f}\n"
            f"  Valeurs extrêmes (|z| > 2) : {outliers} ({outliers / len(z) * 100:.1f} %)\n"
            f"  Aperçu des 5 premières valeurs standardisées : {[round(v, 2) for v in z.head(5).tolist()]}"
        )
    except Exception as e:
        return f"Erreur dans standardize_variable : {e}"


if __name__ == "__main__":
    mcp.run()
