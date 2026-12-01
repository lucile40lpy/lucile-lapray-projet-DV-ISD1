"""Tool local LangChain : dashboard Plotly (4 graphiques) pour les parties de 7 Wonders."""
import os

import plotly.graph_objects as go
from langchain_core.tools import tool
from plotly.subplots import make_subplots
import plotly.express as px

# Réutilise le chargement + nettoyage du serveur MCP (même CSV, même nettoyage)
from mcp_7wonders_server import CATEGORIES, CSV_PATH, load_clean

# assets/ est placé à la racine du projet (le dossier qui contient data/)
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(CSV_PATH))), "assets")


@tool
def make_dashboard(title: str = "Dashboard 7 Wonders") -> str:
    """Génère un dashboard HTML de 4 graphiques sur les parties de 7 Wonders :
    (1) part de parties avec ex-aequo en tête selon le nombre de joueurs,
    (2) distribution des scores selon le nombre de joueurs,
    (3) distribution des scores selon le mode Day / Night,
    (4) points moyens par type pour les gagnants et les perdants.
    Enregistre le fichier dans assets/dashboard.html.
    Args:
        title: Titre du dashboard.
    """
    try:
        df = load_clean()

        # --- (1) ex-aequo en tête par nombre de joueurs
        best = df.groupby("id_Game")["Score"].transform("max")
        nb_gagnants = df[df["Score"] == best].groupby("id_Game").size().rename("nb_gagnants")
        games = df.drop_duplicates("id_Game").set_index("id_Game")[["Number of players"]].join(nb_gagnants)
        games["ex_aequo"] = games["nb_gagnants"] > 1
        part = games.groupby("Number of players")["ex_aequo"].agg(["mean", "size"])
        part["mean"] *= 100

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                "Parties avec ex-aequo en tête (%)",
                "Scores selon le nombre de joueurs",
                "Scores selon le mode (Day / Night)",
                "Points moyens par type : gagnants vs perdants",
            ),
            vertical_spacing=0.18, horizontal_spacing=0.1,
        )

        fig.add_trace(go.Bar(
            x=[f"{n} joueurs<br>(n={int(r['size'])})" for n, r in part.iterrows()],
            y=part["mean"].round(1), text=part["mean"].round(1).astype(str) + " %",
            textposition="outside", marker_color="#636efa", showlegend=False,
        ), row=1, col=1)

        # --- (2) scores par nombre de joueurs
        for n in sorted(df["Number of players"].unique()):
            fig.add_trace(go.Box(
                y=df.loc[df["Number of players"] == n, "Score"],
                name=f"{n} joueurs", marker_color="#00cc96", showlegend=False,
            ), row=1, col=2)

        # --- (3) scores par mode
        couleurs = {"Day": "#FFA15A", "Night": "#19d3f3"}
        for mode in sorted(df["Mode"].unique()):
            fig.add_trace(go.Box(
                y=df.loc[df["Mode"] == mode, "Score"],
                name=f"{mode} (n={(df['Mode'] == mode).sum()})",
                marker_color=couleurs.get(mode, "#888"), showlegend=False,
            ), row=2, col=1)

        # --- (4) points moyens par type, gagnants vs perdants
        moy = df.groupby("Winner_looser")[CATEGORIES].mean().round(1)
        for resultat, couleur in [("gagnant", "#EF553B"), ("perdant", "#ab63fa")]:
            if resultat in moy.index:
                fig.add_trace(go.Bar(
                    x=CATEGORIES, y=moy.loc[resultat], name=resultat.capitalize(),
                    marker_color=couleur,
                ), row=2, col=2)

        fig.update_yaxes(title_text="% de parties", row=1, col=1)
        fig.update_yaxes(title_text="Score", row=1, col=2)
        fig.update_yaxes(title_text="Score", row=2, col=1)
        fig.update_yaxes(title_text="Points moyens", row=2, col=2)
        fig.update_layout(title_text=title, height=800, barmode="group", template="plotly_white")

        os.makedirs(ASSETS_DIR, exist_ok=True)
        out = os.path.join(ASSETS_DIR, "dashboard.html")
        fig.write_html(out, include_plotlyjs="cdn")

        score_win = df.loc[df["Winner_looser"] == "gagnant", "Score"].mean()
        return (
            f"Dashboard sauvegardé : assets/dashboard.html (4 graphiques, {games.shape[0]} parties, "
            f"{len(df)} fiches). Part globale d'ex-aequo en tête : {games['ex_aequo'].mean() * 100:.1f} %. "
            f"Score moyen des gagnants : {score_win:.1f}."
        )
    except Exception as e:
        return f"Erreur dans make_dashboard : {e}"

# Palette harmonieuse (saturation et luminosité équilibrées)
POINT_TYPE_PALETTE = {
    "Civilian": "#4A90D9",    # bleu
    "Guilds": "#8E6BBF",      # violet
    "Scientific": "#4CAF7D",  # vert
    "Military": "#D9534F",    # rouge
    "Commercial": "#E6C229",  # jaune
    "Treasury": "#F28C38",    # orange
    "Wonder": "#E87EA1",      # rose
    "Cities": "#6C7A89",      # gris-bleu (extension)
    "Leaders": "#A89F91",     # taupe (extension)
}


@tool
def assign_point_type_colors() -> str:
    """Retourne la palette harmonieuse de couleurs assignées à chaque type de points
    du jeu 7 Wonders pour les graphiques Plotly."""
    lignes = ["Palette de couleurs par type de points :"]
    for point_type, hex_code in POINT_TYPE_PALETTE.items():
        lignes.append(f"  {point_type} : {hex_code}")
    return "\n".join(lignes)


@tool
def make_boxplot(y_col: str, x_col: str = "", title: str = "") -> str:
    """Construit un boxplot Plotly pour une variable numérique, optionnellement
    groupé par une variable catégorielle, et l'enregistre en HTML dans assets/.
    Args:
        y_col: Colonne numérique sur l'axe Y (ex: 'Score', 'Military').
        x_col: Colonne de regroupement sur l'axe X (optionnel, ex: 'Mode', 'Number of players').
        title: Titre du graphique (optionnel).
    """
    try:
        df = load_clean()
        if y_col not in df.columns:
            return f"Colonne '{y_col}' introuvable."
        if x_col and x_col not in df.columns:
            return f"Colonne '{x_col}' introuvable."

        titre = title or (f"Boxplot de {y_col} selon {x_col}" if x_col else f"Boxplot de {y_col}")
        color_hex = POINT_TYPE_PALETTE.get(y_col)

        if x_col:
            fig = px.box(df, x=x_col, y=y_col, color=x_col, title=titre, template="plotly_white")
            fig.update_xaxes(type="category")
        else:
            fig = px.box(df, y=y_col, title=titre, template="plotly_white")
            if color_hex:
                fig.update_traces(marker_color=color_hex)

        os.makedirs(ASSETS_DIR, exist_ok=True)
        filename = f"boxplot_{y_col.lower().replace(' ', '_')}.html"
        fig.write_html(os.path.join(ASSETS_DIR, filename), include_plotlyjs="cdn")
        return f"Boxplot sauvegardé : assets/{filename} ({titre})."
    except Exception as e:
        return f"Erreur dans make_boxplot : {e}"


@tool
def make_histogram(
    col: str,
    color_col: str = "",
    nbins: int = 30,
    normalized: bool = False,
    opacity: float = 0.6,
    title: str = "",
) -> str:
    """Construit un histogramme Plotly pour une variable numérique et l'enregistre
    en HTML dans assets/.
    Args:
        col: Colonne numérique à représenter (ex: 'Score', 'Civilian').
        color_col: Colonne catégorielle pour superposer les distributions avec transparence (optionnel, ex: 'Mode').
        nbins: Nombre de classes (défaut : 30).
        normalized: Si True, trace la densité de probabilité normalisée (histnorm='probability density')
                    pour comparer des groupes de tailles différentes.
        opacity: Transparence des barres entre 0 et 1 (défaut : 0.6).
        title: Titre du graphique (optionnel).
    """
    try:
        df = load_clean()
        if col not in df.columns:
            return f"Colonne '{col}' introuvable."
        if color_col and color_col not in df.columns:
            return f"Colonne '{color_col}' introuvable."

        histnorm = "probability density" if normalized else None
        suffixe = " (densité normalisée)" if normalized else ""
        titre = title or (
            f"Distribution de {col} selon {color_col}{suffixe}"
            if color_col
            else f"Distribution de {col}{suffixe}"
        )
        color_hex = POINT_TYPE_PALETTE.get(col)

        if color_col:
            fig = px.histogram(
                df,
                x=col,
                color=color_col,
                nbins=nbins,
                barmode="overlay",
                opacity=opacity,
                histnorm=histnorm,
                title=titre,
                template="plotly_white",
            )
        else:
            fig = px.histogram(
                df,
                x=col,
                nbins=nbins,
                opacity=opacity,
                histnorm=histnorm,
                title=titre,
                template="plotly_white",
                color_discrete_sequence=[color_hex] if color_hex else None,
            )

        fig.update_yaxes(title="Densité" if normalized else "Effectif")

        os.makedirs(ASSETS_DIR, exist_ok=True)
        norm_tag = "_norm" if normalized else ""
        filename = f"histogram_{col.lower().replace(' ', '_')}{norm_tag}.html"
        fig.write_html(os.path.join(ASSETS_DIR, filename), include_plotlyjs="cdn")
        return f"Histogramme sauvegardé : assets/{filename} ({titre})."
    except Exception as e:
        return f"Erreur dans make_histogram : {e}"


@tool
def make_barplot(x_col: str, y_col: str = "", title: str = "") -> str:
    """Construit un barplot Plotly et l'enregistre en HTML dans assets/.
    - Si x_col vaut 'point_types', trace la moyenne de chaque type de points avec la palette harmonieuse.
    - Si y_col est vide, trace le compte des valeurs de x_col.
    - Sinon, trace la moyenne de y_col groupée par x_col.
    Args:
        x_col: Colonne catégorielle sur l'axe X, ou 'point_types'.
        y_col: Colonne numérique agrégée par moyenne sur l'axe Y (optionnel).
        title: Titre du graphique (optionnel).
    """
    try:
        df = load_clean()
        if x_col == "point_types":
            moy = df[CATEGORIES].mean().round(2).reset_index()
            moy.columns = ["Type de points", "Moyenne"]
            titre = title or "Points moyens par type"
            fig = px.bar(
                moy, x="Type de points", y="Moyenne", color="Type de points",
                color_discrete_map=POINT_TYPE_PALETTE, text="Moyenne",
                title=titre, template="plotly_white",
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False)
        else:
            if x_col not in df.columns:
                return f"Colonne '{x_col}' introuvable."
            if y_col:
                if y_col not in df.columns:
                    return f"Colonne '{y_col}' introuvable."
                agg = df.groupby(x_col, as_index=False)[y_col].mean().round(2)
                titre = title or f"Moyenne de {y_col} par {x_col}"
                color_hex = POINT_TYPE_PALETTE.get(y_col)
                fig = px.bar(
                    agg, x=x_col, y=y_col, text=y_col, title=titre, template="plotly_white",
                    color_discrete_sequence=[color_hex] if color_hex else None,
                )
            else:
                counts = df[x_col].value_counts().reset_index()
                counts.columns = [x_col, "Effectif"]
                titre = title or f"Répartition de {x_col}"
                fig = px.bar(
                    counts, x=x_col, y="Effectif", text="Effectif",
                    title=titre, template="plotly_white",
                )
            fig.update_traces(textposition="outside")
            fig.update_xaxes(type="category")

        os.makedirs(ASSETS_DIR, exist_ok=True)
        filename = f"barplot_{x_col.lower().replace(' ', '_')}.html"
        fig.write_html(os.path.join(ASSETS_DIR, filename), include_plotlyjs="cdn")
        return f"Barplot sauvegardé : assets/{filename} ({titre})."
    except Exception as e:
        return f"Erreur dans make_barplot : {e}"