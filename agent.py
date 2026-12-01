"""Agent ReAct (LangGraph) : tools MCP (serveur 7 Wonders) + tools locaux (graphiques Plotly).

Points de robustesse pour les questions qui se suivent :
- un tour raté (JSON de tool écrit en texte, exception) est EFFACÉ de la mémoire du fil,
  pour ne pas empoisonner les questions suivantes ;
- en cas de faux appel de tool, l'agent réessaie avec un rappel des tools existants.
"""
import os
import re
import sys

from langchain.agents import create_agent
from langchain_core.messages import RemoveMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

from viz import make_barplot, make_boxplot, make_dashboard, make_histogram

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_PATH = os.path.join(BASE_DIR, "mcp_7wonders_server.py")


# --- Jupyter sous Windows : sys.stderr n'a pas de fileno(), le lancement du serveur
# MCP échoue. On redirige alors les erreurs du serveur vers un fichier log.
def _patch_stderr_for_jupyter() -> None:
    try:
        sys.stderr.fileno()
        return  # terminal / Streamlit : rien à faire
    except Exception:
        pass
    import langchain_mcp_adapters.sessions as _sessions
    from mcp.client.stdio import stdio_client as _orig

    log = open(os.path.join(BASE_DIR, "mcp_server.log"), "a", encoding="utf-8")
    _sessions.stdio_client = lambda server, errlog=None: _orig(server, errlog=log)


_patch_stderr_for_jupyter()

SYSTEM_PROMPT = """Tu es un assistant d'analyse des fiches de score du jeu de société 7 Wonders.
Règles absolues :
- Réponds toujours en français, de façon concise.
- Pour toute question sur les données, appelle un tool. Utilise UNIQUEMENT les tools fournis, jamais un nom inventé.
- Pour appeler un tool, utilise le mécanisme d'appel de tools. N'écris JAMAIS de JSON ni de code dans ta réponse.
- N'invente JAMAIS un chiffre : utilise uniquement les valeurs retournées par les tools.
- Si un tool retourne un message commençant par « Erreur », recopie cette erreur et n'écris aucun chiffre.
- Si la question est hors du jeu de données 7 Wonders, dis que tu ne peux pas y répondre.

Choix du tool :
- describe_dataset : aperçu des données et des colonnes (à appeler si tu hésites sur un nom de colonne).
- tie_stats : parties à égalité en tête, par nombre de joueurs.
- score_by_mode : scores Day contre Night.
- points_by_result : points moyens par type selon gagnant / intermédiaire / perdant.
- column_stats : moyenne, médiane, min, max d'une colonne numérique, ou compte des valeurs d'une colonne texte.
- standardize_variable : z-score ou min-max d'une variable numérique.
- get_color_palette : couleurs des types de points.
- make_boxplot, make_histogram, make_barplot : graphiques (colonnes : Score, Number of players, Mode, Winner_looser, ou un type de points).
- make_dashboard : dashboard de 4 graphiques.
Après un graphique, indique simplement le fichier créé.

Questions de suivi : « et pour 4 joueurs ? », « pareil pour Night » reprennent le sujet de la question précédente. Reformule-les en une question complète, puis appelle le tool adapté avec les bons arguments."""

MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")  # ex. OLLAMA_MODEL=qwen2.5:7b
MAX_RETRIES = 2

llm = ChatOpenAI(
    model=MODEL,
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # clé fictive exigée par le client, pas une vraie clé
    temperature=0,
    timeout=180,
)

memory = MemorySaver()
_agent = None
_tool_names: list = []


async def _get_agent():
    """Crée l'agent une seule fois (serveur lancé avec sys.executable)."""
    global _agent, _tool_names
    if _agent is None:
        client = MultiServerMCPClient({
            "sevenwonders": {
                "command": sys.executable,
                "args": [SERVER_PATH],
                "transport": "stdio",
            }
        })
        mcp_tools = await client.get_tools()
        tools = list(mcp_tools) + [make_boxplot, make_histogram, make_barplot, make_dashboard]
        _tool_names = [t.name for t in tools]
        _agent = create_agent(llm, tools, checkpointer=memory, system_prompt=SYSTEM_PROMPT)
    return _agent


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def _text(content) -> str:
    """Texte d'un message (les tools MCP renvoient une liste de blocs {'type','text'})."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


_TOOLCALL_RE = re.compile(r'"name"\s*:\s*"[^"]+"[\s\S]*"(?:parameters|arguments)')


def _looks_like_tool_call(text: str) -> bool:
    """Détecte un appel de tool écrit en texte (JSON, même mal formé) au lieu d'un vrai appel."""
    t = re.sub(r"^json\s*", "", text.strip().strip("`").strip())
    return t.startswith(("{", "[")) and bool(_TOOLCALL_RE.search(t))


async def _count_messages(agent, config) -> int:
    state = await agent.aget_state(config)
    return len((state.values or {}).get("messages", []))


async def _rollback(agent, config, n_before: int) -> None:
    """Efface de la mémoire du fil tous les messages ajoutés depuis n_before."""
    try:
        state = await agent.aget_state(config)
        msgs = (state.values or {}).get("messages", [])
        retirer = [RemoveMessage(id=m.id) for m in msgs[n_before:] if getattr(m, "id", None)]
        if retirer:
            await agent.aupdate_state(config, {"messages": retirer})
    except Exception:
        pass  # au pire, le fil garde le tour raté : « Nouvelle conversation » règle le problème


async def _run_once(agent, config, prompt: str):
    etapes, reponse, dernier = [], "", ""
    async for chunk in agent.astream({"messages": [("human", prompt)]}, config):
        if "model" in chunk:
            for msg in chunk["model"]["messages"]:
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        etapes.append(f"Appel tool : {tc['name']}({tc['args']})")
                elif _text(msg.content).strip():
                    reponse = _text(msg.content)
        elif "tools" in chunk:
            for msg in chunk["tools"]["messages"]:
                dernier = _text(msg.content)
                etapes.append(f"Résultat : {dernier[:300]}")
    # llama3.2 renvoie parfois une réponse vide après un tool : on retombe sur la sortie du tool
    if not reponse.strip():
        reponse = dernier or "Aucune réponse de l'agent."
    return reponse, etapes


async def run_agent(question: str, thread_id: str = "default") -> tuple[str, list[str]]:
    """Pose une question à l'agent. Retourne (réponse, étapes).

    Un même thread_id = même conversation (mémoire MemorySaver). Un tour raté n'est
    jamais conservé dans la mémoire du fil.
    """
    agent = await _get_agent()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    n_before = await _count_messages(agent, config)
    prompt, etapes = question, []

    for _ in range(MAX_RETRIES + 1):
        try:
            reponse, etapes = await _run_once(agent, config, prompt)
        except Exception:
            await _rollback(agent, config, n_before)
            raise
        if not _looks_like_tool_call(reponse):
            return reponse, etapes
        # Faux appel de tool écrit en texte : on l'efface de la mémoire et on réessaie
        await _rollback(agent, config, n_before)
        prompt = (f"{question}\n\n(Rappel : n'écris pas de JSON. Appelle un des tools existants "
                  f"parmi : {', '.join(_tool_names)} ; ou réponds directement en français.)")

    return (
        "Je n'ai pas réussi à choisir un tool valide pour cette question. "
        "Reformule-la plus précisément (colonne, mode, nombre de joueurs...).",
        etapes + ["Échec : le modèle a écrit un appel de tool en texte à chaque tentative."],
    )
