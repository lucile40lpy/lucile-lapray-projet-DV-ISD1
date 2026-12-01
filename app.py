"""Interface Streamlit pour l'assistant d'analyse des fiches de score 7 Wonders.

Lancement : python -m streamlit run app.py
"""
import asyncio
import os
import urllib.error
import urllib.request
import uuid

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import re

from agent import run_agent
from mcp_7wonders_server import CATEGORIES, load_clean
from viz import ASSETS_DIR, make_dashboard

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_PATH = os.path.join(BASE_DIR, "mcp_7wonders_server.py")
OLLAMA_URL = "http://localhost:11434/api/tags"

POINT_TYPE_PALETTE = {
    "Civilian": "#4A90D9",    # bleu
    "Guilds": "#8E6BBF",      # violet
    "Scientific": "#4CAF7D",  # vert
    "Military": "#D9534F",    # rouge
    "Commercial": "#E6C229",  # jaune
    "Treasury": "#F28C38",    # orange
    "Wonder": "#E87EA1",      # rose
    "Cities": "#6C7A89",      # gris-bleu
    "Leaders": "#A89F91",     # taupe
}

st.set_page_config(
    page_title="Assistant 7 Wonders",
    page_icon="🏛️",
    layout="wide",
)


def extract_html_paths(etapes: list[str], reponse: str) -> list[str]:
    """Récupère les chemins assets/*.html générés par les tools pendant le tour."""
    texte = "\n".join(etapes) + "\n" + reponse
    chemins = re.findall(r"assets/[a-zA-Z0-9_.-]+\.html", texte)
    # Déduplique en conservant l'ordre et vérifie l'existence sur disque
    vus = []
    for rel_path in chemins:
        abs_path = os.path.join(BASE_DIR, rel_path)
        if os.path.exists(abs_path) and abs_path not in vus:
            vus.append(abs_path)
    return vus


def check_ollama() -> tuple[bool, str]:
    """Vérifie si le serveur local Ollama répond."""
    try:
        with urllib.request.urlopen(OLLAMA_URL, timeout=2) as resp:
            if resp.status == 200:
                return True, "Ollama disponible (http://localhost:11434)"
            return False, f"Ollama a répondu avec le statut HTTP {resp.status}."
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, (
            "Ollama est indisponible sur http://localhost:11434. "
            f"Lancez `ollama serve` dans un terminal ({exc})."
        )


def check_mcp_server() -> tuple[bool, str]:
    """Vérifie que le script du serveur MCP est présent."""
    if os.path.exists(SERVER_PATH):
        return True, "Serveur MCP détecté (mcp_7wonders_server.py)"
    return False, f"Serveur MCP introuvable : {SERVER_PATH}"


@st.cache_data
def get_data():
    """Charge les données nettoyées avec mise en cache Streamlit."""
    return load_clean()


def run_async(coro):
    """Exécute une coroutine dans Streamlit en toute sécurité."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def build_figures(df):
    """Construit les graphiques Plotly pour l'onglet Visualisations."""
    # Graphique 1 : Histogramme normalisé des scores selon le résultat (perdant / intermédiaire / gagnant)
    fig_hist = px.histogram(
        df,
        x="Score",
        color="Winner_looser",
        nbins=30,
        barmode="overlay",
        opacity=0.6,
        histnorm="probability density",
        category_orders={"Winner_looser": ["perdant", "intermédiaire", "gagnant"]},
        color_discrete_map={
            "perdant": "#D9534F",
            "intermédiaire": "#F28C38",
            "gagnant": "#4CAF7D",
        },
        title="Distribution des scores selon le résultat",
        template="plotly_white",
    )
    fig_hist.update_yaxes(title="Densité")

    # Graphique 2 : Barplot des points moyens par catégorie (perdant / intermédiaire / gagnant)
    moy = df.groupby("Winner_looser")[CATEGORIES].mean().round(1)
    fig_points = go.Figure()
    for resultat, couleur in [
        ("perdant", "#D9534F"),
        ("intermédiaire", "#F28C38"),
        ("gagnant", "#4CAF7D"),
    ]:
        if resultat in moy.index:
            fig_points.add_trace(
                go.Bar(
                    x=CATEGORIES,
                    y=moy.loc[resultat],
                    name=resultat.capitalize(),
                    marker_color=couleur,
                )
            )
    fig_points.update_layout(
        title="Points moyens par catégorie : perdants, intermédiaires et gagnants",
        xaxis_title="Catégorie de points",
        yaxis_title="Points moyens",
        barmode="group",
        template="plotly_white",
    )

    return fig_hist, fig_points


# --- Initialisation de la session ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Barre latérale : état des services et contrôles ---
ollama_ok, ollama_msg = check_ollama()
mcp_ok, mcp_msg = check_mcp_server()

with st.sidebar:
    st.header("État des services")
    if ollama_ok:
        st.success(ollama_msg)
    else:
        st.error(ollama_msg)

    if mcp_ok:
        st.success(mcp_msg)
    else:
        st.error(mcp_msg)

    st.divider()
    st.subheader("Conversation")
    st.caption(f"Thread actif : `{st.session_state.thread_id}`")
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Exemples de questions")
    exemples = [
        "Quelle part des parties se termine par une égalité en tête, selon le nombre de joueurs ?",
        "Compare les scores entre le mode Day et le mode Night, puis dis-moi quels types de points rapportent le plus aux gagnants.",
        "Reprends ta première réponse sur les égalités : que donne-t-elle pour les parties à 4 joueurs seulement ?",
    ]
    for ex in exemples:
        st.markdown(f"- *{ex}*")

# --- En-tête ---
st.title("Assistant d'analyse — 7 Wonders")
st.caption("Posez vos questions en langage naturel sur les fiches de score 7 Wonders et explorez les visualisations.")

if not ollama_ok:
    st.error(
        "Le chat est momentanément bloqué : **Ollama n'est pas joignable**. "
        "Démarrez `ollama serve` (avec le modèle `llama3.2` installé via `ollama pull llama3.2`) puis rechargez la page."
    )
if not mcp_ok:
    st.error(
        "Le serveur MCP est introuvable. Vérifiez que `mcp_7wonders_server.py` "
        "se trouve bien à la racine du projet à côté de `app.py`."
    )

# --- Onglets principaux : Chat et Visualisations ---
tab_chat, tab_viz, tab_dash = st.tabs(["💬 Assistant (Chat)", "📊 Visualisations", "🗂️ Dashboard HTML"])

with tab_chat:
    # Affichage de l'historique (texte + graphiques générés)
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for chart_path in msg.get("charts", []):
                if os.path.exists(chart_path):
                    with open(chart_path, "r", encoding="utf-8") as f:
                        components.html(f.read(), height=500, scrolling=True)
            if msg.get("etapes"):
                with st.expander("Étapes et tools appelés"):
                    for etape in msg["etapes"]:
                        st.text(etape)

    prompt = st.chat_input(
        "Posez une question sur les parties de 7 Wonders...",
        disabled=not (ollama_ok and mcp_ok),
    )

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyse en cours via le serveur MCP et llama3.2..."):
                try:
                    reponse, etapes = run_async(
                        run_agent(prompt, thread_id=st.session_state.thread_id)
                    )
                    charts = extract_html_paths(etapes, reponse)

                    st.markdown(reponse)
                    for chart_path in charts:
                        with open(chart_path, "r", encoding="utf-8") as f:
                            components.html(f.read(), height=500, scrolling=True)

                    if etapes:
                        with st.expander("Étapes et tools appelés"):
                            for etape in etapes:
                                st.text(etape)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": reponse,
                            "etapes": etapes,
                            "charts": charts,
                        }
                    )
                except Exception as exc:
                    err_msg = (
                        "Impossible d'obtenir une réponse de l'agent. "
                        "Vérifiez qu'Ollama (`ollama serve`) et le serveur MCP fonctionnent correctement.\n\n"
                        f"Détail technique : `{exc}`"
                    )
                    st.error(err_msg)

with tab_viz:
    try:
        df = get_data()
        fig_hist, fig_points = build_figures(df)

        st.plotly_chart(fig_hist, use_container_width=True)
        st.plotly_chart(fig_points, use_container_width=True)
    except Exception as exc:
        st.error(f"Erreur lors du chargement des données ou de la génération des graphiques : {exc}")


with tab_dash:
    try:
        df_base = get_data().copy()

        # Calcul du statut ex-aequo au niveau de chaque partie (id_Game)
        best_per_game = df_base.groupby("id_Game")["Score"].transform("max")
        nb_winners_per_game = (
            df_base[df_base["Score"] == best_per_game]
            .groupby("id_Game")
            .size()
            .rename("nb_gagnants")
        )
        df_base = df_base.merge(nb_winners_per_game, on="id_Game", how="left")
        df_base["Ex_aequo"] = df_base["nb_gagnants"].apply(
            lambda n: "Ex-aequo" if n > 1 else "Gagnant unique"
        )

        # --- Contrôles interactifs ---
        st.subheader("Filtres interactifs")
        f1, f2, f3 = st.columns(3)

        with f1:
            score_min, score_max = int(df_base["Score"].min()), int(df_base["Score"].max())
            score_range = st.slider(
                "Plage de score",
                min_value=score_min,
                max_value=score_max,
                value=(score_min, score_max),
            )
            tie_filter = st.radio(
                "Parties avec ex-aequo en tête",
                options=["Toutes", "Ex-aequo", "Gagnant unique"],
                horizontal=True,
            )

        with f2:
            resultats_dispo = ["perdant", "intermédiaire", "gagnant"]
            selected_results = st.multiselect(
                "Catégories Winner_looser",
                options=resultats_dispo,
                default=resultats_dispo,
            )
            modes_dispo = sorted(df_base["Mode"].unique().tolist())
            selected_modes = st.multiselect(
                "Mode de jeu",
                options=modes_dispo,
                default=modes_dispo,
            )

        with f3:
            players_dispo = sorted(df_base["Number of players"].unique().tolist())
            selected_players = st.multiselect(
                "Nombre de joueurs",
                options=players_dispo,
                default=players_dispo,
            )
            selected_categories = st.multiselect(
                "Catégories de points",
                options=CATEGORIES,
                default=["Civilian", "Guilds", "Scientific", "Military", "Commercial", "Treasury", "Wonder"],
            )

        # --- Filtrage du DataFrame ---
        mask = (
            df_base["Score"].between(score_range[0], score_range[1])
            & df_base["Winner_looser"].isin(selected_results)
            & df_base["Number of players"].isin(selected_players)
            & df_base["Mode"].isin(selected_modes)
        )
        if tie_filter != "Toutes":
            mask &= df_base["Ex_aequo"] == tie_filter

        df_f = df_base[mask]

        if df_f.empty:
            st.warning("Aucune donnée ne correspond à cette combinaison de filtres.")
        else:
            # --- KPIs dynamiques ---
            games_f = df_f.drop_duplicates("id_Game")
            pct_ties = (games_f["Ex_aequo"] == "Ex-aequo").mean() * 100

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Fiches sélectionnées", len(df_f))
            k2.metric("Parties concernées", len(games_f))
            k3.metric("Score moyen", f"{df_f['Score'].mean():.1f}")
            k4.metric("Part d'ex-aequo", f"{pct_ties:.1f} %")

            result_colors = {
                "perdant": "#D9534F",
                "intermédiaire": "#F28C38",
                "gagnant": "#4CAF7D",
            }

            # --- Ligne 1 : Score × Nombre de joueurs × Winner_looser | Ex-aequo × Nombre de joueurs ---
            c1, c2 = st.columns(2)

            with c1:
                fig_d1 = px.box(
                    df_f.sort_values("Number of players"),
                    x="Number of players",
                    y="Score",
                    color="Winner_looser",
                    category_orders={"Winner_looser": ["perdant", "intermédiaire", "gagnant"]},
                    color_discrete_map=result_colors,
                    title="Scores par nombre de joueurs et résultat",
                    template="plotly_white",
                )
                fig_d1.update_xaxes(type="category")
                st.plotly_chart(fig_d1, use_container_width=True)

            with c2:
                tie_by_players = (
                    games_f.groupby(["Number of players", "Ex_aequo"])
                    .size()
                    .reset_index(name="Parties")
                )
                fig_d2 = px.bar(
                    tie_by_players.sort_values("Number of players"),
                    x="Number of players",
                    y="Parties",
                    color="Ex_aequo",
                    barmode="stack",
                    text="Parties",
                    color_discrete_map={"Gagnant unique": "#4A90D9", "Ex-aequo": "#E87EA1"},
                    title="Répartition gagnant unique vs ex-aequo selon le nombre de joueurs",
                    template="plotly_white",
                )
                fig_d2.update_xaxes(type="category")
                st.plotly_chart(fig_d2, use_container_width=True)

            # --- Ligne 2 : Catégories de points × Winner_looser | Corrélation Score × Catégorie × Ex-aequo ---
            c3, c4 = st.columns(2)

            with c3:
                if selected_categories:
                    moy_f = df_f.groupby("Winner_looser")[selected_categories].mean().round(1)
                    fig_d3 = go.Figure()
                    for res in ["perdant", "intermédiaire", "gagnant"]:
                        if res in moy_f.index:
                            fig_d3.add_trace(
                                go.Bar(
                                    x=selected_categories,
                                    y=moy_f.loc[res],
                                    name=res.capitalize(),
                                    marker_color=result_colors[res],
                                )
                            )
                    fig_d3.update_layout(
                        title="Points moyens par catégorie selon le résultat",
                        xaxis_title="Catégorie de points",
                        yaxis_title="Points moyens",
                        barmode="group",
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_d3, use_container_width=True)
                else:
                    st.info("Sélectionnez au moins une catégorie de points pour afficher ce graphique.")

            with c4:
                if selected_categories:
                    cat_x = st.selectbox(
                        "Catégorie de points à croiser avec le Score total",
                        options=selected_categories,
                        index=0,
                    )
                    fig_d4 = px.scatter(
                        df_f,
                        x=cat_x,
                        y="Score",
                        color="Winner_looser",
                        symbol="Ex_aequo",
                        hover_data=["Number of players", "Mode"],
                        category_orders={"Winner_looser": ["perdant", "intermédiaire", "gagnant"]},
                        color_discrete_map=result_colors,
                        title=f"Score total en fonction des points {cat_x} (résultat & ex-aequo)",
                        template="plotly_white",
                    )
                    st.plotly_chart(fig_d4, use_container_width=True)

        # --- Export statique HTML (conformité README : make_dashboard) ---
        with st.expander("Exporter / afficher le dashboard HTML statique (make_dashboard)"):
            dashboard_path = os.path.join(ASSETS_DIR, "dashboard.html")
            if st.button("Générer / actualiser assets/dashboard.html"):
                with st.spinner("Génération du dashboard HTML..."):
                    res = make_dashboard.invoke(
                        {"title": "7 Wonders : égalités, modes de jeu et types de points"}
                    )
                    st.success(res)
            if os.path.exists(dashboard_path):
                with open(dashboard_path, "r", encoding="utf-8") as f:
                    components.html(f.read(), height=820, scrolling=True)
    except Exception as exc:
        st.error(f"Erreur dans le dashboard interactif : {exc}")


@st.cache_resource
def get_event_loop():
    """Conserve une seule boucle asyncio ouverte pour réutiliser l'agent et le serveur MCP."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop


def run_async(coro):
    """Exécute une coroutine sur la boucle persistante."""
    loop = get_event_loop()
    return loop.run_until_complete(coro)
