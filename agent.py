"""Agent ReAct (LangGraph) connecté au serveur MCP 7 Wonders via MultiServerMCPClient."""
import os
import sys

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
import langchain_mcp_adapters.sessions as _sessions
from mcp.client.stdio import stdio_client as _orig_stdio_client

from viz import (
    assign_point_type_colors,
    make_barplot,
    make_boxplot,
    make_dashboard,
    make_histogram,
)

LOCAL_TOOLS = [
    assign_point_type_colors,
    make_boxplot,
    make_histogram,
    make_barplot,
    make_dashboard,
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_PATH = os.path.join(BASE_DIR, "mcp_7wonders_server.py")

# Dans Jupyter (Windows), sys.stderr n'a pas de fileno : on redirige
# les messages d'erreur du serveur MCP vers un vrai fichier log.
_ERRLOG = open(os.path.join(BASE_DIR, "mcp_server.log"), "a", encoding="utf-8")


def _stdio_client_with_errlog(server, errlog=None):
    return _orig_stdio_client(server, errlog=_ERRLOG)


_sessions.stdio_client = _stdio_client_with_errlog

SYSTEM_PROMPT = """Tu es un assistant d'analyse des fiches de score du jeu de société 7 Wonders.

Ordre obligatoire d'appel des tools :
1. Si tu ne connais pas encore les colonnes ou la structure du jeu de données, appelle d'abord `describe_dataset`. Si l'utilisateur te parle de "catégories de points" il s'agit des variables "Wonder", "Treasury", "Military", "Civilian", "Commercial", Guilds", "Scientific", "Cities", "Leaders".
2. Appelle ensuite le ou les tools d'analyse MCP adaptés à la question :
   - `group_stats` : statistiques d'une colonne (`target_col`), globalement ou groupées par `group_by`, avec filtre optionnel (`filter_col`, `filter_val`). Renvoie moyenne, médiane, écart-type, min, max pour une variable numérique, ou le compte des valeurs pour une variable textuelle.
   - `compare_categories_by_group` : compare les types de points (Wonder, Military, Guilds, etc.) selon `group_by` (par défaut `Winner_looser`), avec choix de `stat` (`mean`, `median`, `min`, `max`) et filtre optionnel.
   - `game_extremes_stats` : analyses par partie (`id_Game`) sur `metric_col` (défaut `Score`) groupées par `group_by` (défaut `Number of players`) : `analysis='ties'` (part d'ex-aequo en tête), `analysis='margin'` (écart 1er–2e) ou `analysis='winner_score'` (meilleur score par partie).
   - `standardize_variable` : standardisation (z-score) d'une variable numérique, valeurs extrêmes au-delà de `z_threshold` et z-score moyen optionnel par `group_by`.
3. Si l'utilisateur demande un graphique, une palette ou un tableau de bord, appelle ensuite le tool de visualisation adapté :
   - `assign_point_type_colors` : affiche la palette harmonieuse des couleurs par type de points.
   - `make_boxplot` : génère un boxplot HTML d'une variable numérique (optionnellement groupé par une catégorie).
   - `make_histogram` : génère un histogramme HTML (passe `normalized=True` pour une densité normalisée avec transparence afin de comparer des distributions).
   - `make_barplot` : génère un barplot HTML (ou les moyennes par type de points avec `x_col='point_types'`).
   - `make_dashboard` : génère le dashboard complet à 4 graphiques dans `assets/dashboard.html`.

Règles absolues :
- Réponds toujours en français, de façon claire et concise.
- N'invente JAMAIS un chiffre : appuie-toi uniquement sur les valeurs retournées par les tools.
- Si la question sort du périmètre du jeu de données 7 Wonders, indique clairement que tu ne peux pas y répondre.
- Pour une question de suivi, réutilise d'abord le contexte de la conversation avant de rappeler un tool si nécessaire.
- Quand un tool de visualisation a été exécuté, l'interface affiche déjà le graphique automatiquement : résume-le en 1 ou 2 phrases sans JAMAIS écrire de code Python, HTML, CSS, SVG ou JavaScript."""

llm = ChatOpenAI(
    model="llama3.2",
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # clé fictive exigée par le client, pas une vraie clé
    temperature=0,
)

memory = MemorySaver()
_agent = None


async def _get_agent():
    """Crée l'agent une seule fois (serveur lancé avec sys.executable)."""
    global _agent
    if _agent is None:
        client = MultiServerMCPClient({
            "sevenwonders": {
                "command": sys.executable,
                "args": [SERVER_PATH],
                "transport": "stdio",
            }
        })
        mcp_tools = await client.get_tools()
        tools = mcp_tools + LOCAL_TOOLS
        _agent = create_agent(llm, tools, checkpointer=memory, system_prompt=SYSTEM_PROMPT)

    return _agent


async def run_agent(question: str, thread_id: str = "default") -> tuple[str, list[str]]:
    """Pose une question à l'agent. Retourne (réponse, étapes).

    Un même thread_id = même conversation (mémoire MemorySaver).
    """
    agent = await _get_agent()
    config = {"configurable": {"thread_id": thread_id}}
    etapes: list[str] = []
    reponse = ""
    dernier_resultat_tool = ""

    async for chunk in agent.astream({"messages": [("human", question)]}, config):
        if "model" in chunk:
            msg = chunk["model"]["messages"][0]
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    etapes.append(f"Appel tool : {tc['name']}({tc['args']})")
            elif msg.content:
                reponse = msg.content
        elif "tools" in chunk:
            dernier_resultat_tool = str(chunk["tools"]["messages"][0].content)
            etapes.append(f"Résultat : {dernier_resultat_tool[:120]}")

    # llama3.2 renvoie parfois une réponse vide après un tool : on retombe sur la sortie du tool
    if not reponse.strip():
        reponse = dernier_resultat_tool or "Aucune réponse de l'agent."
    return reponse, etapes
