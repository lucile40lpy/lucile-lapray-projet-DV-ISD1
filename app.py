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
    """Construit 3 graphiques Plotly pour répondre aux questions métier."""
    # Graphique 1 : Part d'ex-aequo en tête selon le nombre de joueurs
    best = df.groupby("id_Game")["Score"].transform("max")
    nb_gagnants = df[df["Score"] == best].groupby("id_Game").size().rename("nb_gagnants")
    games = (
        df.drop_duplicates("id_Game")
        .set_index("id_Game")[["Number of players"]]
        .join(nb_gagnants)
    )
    games["ex_aequo"] = games["nb_gagnants"] > 1
    part = games.groupby("Number of players")["ex_aequo"].agg(["mean", "size"]).reset_index()
    part["pct"] = (part["mean"] * 100).round(1)
    part["label"] = part.apply(
        lambda r: f"{int(r['Number of players'])} joueurs (n={int(r['size'])})", axis=1
    )

    fig_ties = px.bar(
        part,
        x="label",
        y="pct",
        text=part["pct"].astype(str) + " %",
        title="Part de parties avec ex-aequo en tête selon le nombre de joueurs",
        labels={"label": "Nombre de joueurs", "pct": "Parties ex-aequo (%)"},
        template="plotly_white",
        color_discrete_sequence=["#4A90D9"],
    )
    fig_ties.update_traces(textposition="outside")

    # Graphique 2 : Distribution des scores selon le mode (Day / Night)
    fig_mode = px.box(
        df,
        x="Mode",
        y="Score",
        color="Mode",
        points="outliers",
        title="Distribution des scores selon le mode (Day / Night)",
        template="plotly_white",
        color_discrete_map={"Day": "#F28C38", "Night": "#8E6BBF"},
    )

    # Graphique 3 : Points moyens par type (gagnants vs perdants)
    moy = df.groupby("Winner_looser")[CATEGORIES].mean().round(1)
    fig_points = go.Figure()
    for resultat, couleur in [("gagnant", "#4CAF7D"), ("perdant", "#D9534F")]:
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
        title="Points moyens par type : gagnants vs perdants",
        xaxis_title="Type de points",
        yaxis_title="Points moyens",
        barmode="group",
        template="plotly_white",
    )

    return fig_ties, fig_mode, fig_points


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
        fig_ties, fig_mode, fig_points = build_figures(df)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig_ties, use_container_width=True)
        with col2:
            st.plotly_chart(fig_mode, use_container_width=True)

        st.plotly_chart(fig_points, use_container_width=True)
    except Exception as exc:
        st.error(f"Erreur lors du chargement des données ou de la génération des graphiques : {exc}")

with tab_dash:
    dashboard_path = os.path.join(ASSETS_DIR, "dashboard.html")
    if st.button("Générer / actualiser le dashboard complet (make_dashboard)"):
        with st.spinner("Génération du dashboard HTML..."):
            res = make_dashboard.invoke(
                {"title": "7 Wonders : égalités, modes de jeu et types de points"}
            )
            st.success(res)

    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        components.html(html_content, height=850, scrolling=True)
    else:
        st.info("Aucun fichier `assets/dashboard.html` trouvé. Cliquez sur le bouton ci-dessus pour le générer.")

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
