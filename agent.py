"""Agent ReAct (LangGraph) : tools MCP (serveur 7 Wonders) + tools locaux (graphiques Plotly).

Points de robustesse pour les questions qui se suivent :
- un tour raté (JSON de tool écrit en texte, code HTML/JS, erreur inventée, exception)
  est EFFACÉ de la mémoire du fil, pour ne pas empoisonner les questions suivantes ;
- en cas de sortie défectueuse, une repair loop relance l'agent avec une consigne ciblée.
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

Ordre obligatoire d'appel des tools :
1. Si tu ne connais pas encore les colonnes ou la structure du jeu de données, appelle d'abord `describe_dataset`.
2. Appelle ensuite le ou les tools d'analyse MCP adaptés à la question :
   - `group_stats` : statistiques d'une colonne (`target_col`), globalement ou groupées par `group_by`, avec filtre optionnel (`filter_col`, `filter_val`). Renvoie moyenne, médiane, écart-type, min, max pour une variable numérique, ou le compte des valeurs pour une variable textuelle.
   - `compare_categories_by_group` : compare les colonnes numériques de points (Wonder, Military, Guilds, etc.) selon `group_by` (défaut `Winner_looser`), avec `stat` (`mean`, `median`, `min`, `max`) et filtre optionnel.
   - `game_extremes_stats` : analyses par partie (`id_Game`) sur `metric_col` (défaut `Score`) groupées par `group_by` (défaut `Number of players`) : `analysis='ties'` (ex-aequo en tête), `analysis='margin'` (écart 1er–2e) ou `analysis='winner_score'`.
   - `standardize_variable` : standardisation (z-score) d'une variable numérique, valeurs extrêmes au-delà de `z_threshold` et z-score moyen optionnel par `group_by`.
3. Si l'utilisateur demande un graphique ou un tableau de bord, appelle le tool de visualisation adapté :
   - `make_boxplot` : boxplot HTML (`y_col`, `x_col` optionnel).
   - `make_histogram` : histogramme HTML (`col`, `color_col` optionnel, `normalized=True` pour une densité normalisée avec transparence).
   - `make_barplot` : barplot HTML (`x_col`, `y_col` optionnel ; utilise `x_col='point_types'` sans `y_col` pour les moyennes par catégorie de points).
   - `make_dashboard` : dashboard complet de 4 graphiques dans `assets/dashboard.html`.

Règles absolues :
- Réponds toujours en français, de façon claire et concise.
- Utilise UNIQUEMENT les tools fournis et le mécanisme d'appel de tools. N'écris JAMAIS de JSON, ni de code Python, HTML, CSS, SVG ou JavaScript dans ta réponse.
- Les tools lisent automatiquement le fichier CSV : ne passe JAMAIS de paramètre `data`.
- Pour comparer `Score` entre `Day` et `Night`, utilise `group_stats(target_col='Score', group_by='Mode')` (et `make_barplot(x_col='Mode', y_col='Score')` pour le graphique).
- N'invente JAMAIS un chiffre : appuie-toi uniquement sur les valeurs retournées par les tools.
- Si un tool retourne un message commençant par « Erreur », recopie cette erreur et n'écris aucun chiffre.
- Si la question est hors du jeu de données 7 Wonders, dis que tu ne peux pas y répondre.
- Quand un tool de visualisation a été exécuté, l'interface affiche déjà le graphique automatiquement : résume-le en 1 ou 2 phrases en indiquant le fichier créé.
- Questions de suivi (« et pour 4 joueurs ? », « pareil pour Night ») : reprends le sujet de la question précédente, reformule-la mentalement puis appelle le tool adapté avec les bons arguments."""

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
_tool_names: list[str] = []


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
# Utilitaires & détection pour la repair loop
# --------------------------------------------------------------------------
def _text(content) -> str:
    """Texte d'un message (les tools MCP renvoient une liste de blocs {'type','text'})."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


_BAD_OUTPUT_RE = re.compile(
    r'(\{"name"\s*:|"parameters"\s*:|"arguments"\s*:|<!DOCTYPE|<html|<svg|const\s+data\s*=)',
    re.IGNORECASE,
)


def _needs_repair(reponse: str, etapes: list[str]) -> str | None:
    """Détecte une réponse défectueuse de llama3.2 et retourne la consigne de réparation."""
    if not reponse.strip():
        return "Ta réponse est vide. Résume clairement les résultats obtenus en français."

    if _BAD_OUTPUT_RE.search(reponse):
        return (
            "Tu as écrit du JSON ou du code HTML/JS dans ta réponse au lieu d'exécuter les tools. "
            "N'écris JAMAIS de JSON ni de code, et ne passe jamais de paramètre `data`. "
            f"Appelle directement un des tools existants parmi : {', '.join(_tool_names)} "
            "(ex: group_stats(target_col='Score', group_by='Mode'), "
            "compare_categories_by_group(group_by='Winner_looser'), "
            "make_barplot(x_col='point_types') ou make_barplot(x_col='Mode', y_col='Score')), "
            "puis réponds uniquement en français avec les vrais chiffres retournés."
        )

    if "erreur :" in reponse.lower() and not etapes:
        return (
            "Tu as écrit un message d'erreur sans appeler aucun tool. "
            f"Appelle d'abord le tool adapté parmi : {', '.join(_tool_names)} "
            "avec les noms exacts de colonnes du jeu de données 7 Wonders."
        )

    return None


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


async def _run_once(agent, config, prompt: str) -> tuple[str, list[str], str]:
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
    if not reponse.strip():
        reponse = dernier or "Aucune réponse de l'agent."
    return reponse, etapes, dernier


async def run_agent(question: str, thread_id: str = "default") -> tuple[str, list[str]]:
    """Pose une question à l'agent avec repair loop et rollback sur échec.

    Retourne (réponse, étapes). Un même thread_id = même conversation (MemorySaver).
    """
    agent = await _get_agent()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    n_before = await _count_messages(agent, config)
    prompt = question
    etapes_all: list[str] = []
    dernier_tool = ""

    for tentative in range(MAX_RETRIES + 1):
        try:
            reponse, etapes, dernier_tool = await _run_once(agent, config, prompt)
        except Exception:
            await _rollback(agent, config, n_before)
            raise

        etapes_all.extend(etapes)
        consigne = _needs_repair(reponse, etapes)
        if not consigne:
            return reponse, etapes_all

        # Sortie défectueuse : on efface le tour raté de la mémoire avant de réessayer
        await _rollback(agent, config, n_before)
        if tentative < MAX_RETRIES:
            etapes_all.append(f"[Repair loop #{tentative + 1}] Correction demandée au modèle")
            prompt = f"{question}\n\n(Consigne de correction : {consigne})"

    # Repli propre si toutes les tentatives échouent
    if dernier_tool and not _BAD_OUTPUT_RE.search(dernier_tool):
        return dernier_tool, etapes_all

    return (
        "Je n'ai pas réussi à exécuter un tool valide pour cette question. "
        "Reformule-la plus précisément (colonne, mode, nombre de joueurs...).",
        etapes_all + ["Échec : le modèle n'a pas produit de réponse valide après réparation."],
    )
```[cite: 13]