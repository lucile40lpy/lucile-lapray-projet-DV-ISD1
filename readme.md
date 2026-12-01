# Assistant d'analyse — résulats de parties de 7 Wonders

## 1. Résumé

Assistant conversationnel permettant d'analyser en langage naturel les fiches de score du jeu de société *7 Wonders* et de générer des visualisations Plotly interactives via une interface Streamlit.

---

## 2. Jeu de données

* **Source :** [7Wonders Board Game Scorecards (Kaggle)](https://www.kaggle.com/datasets/lucilelpy/7wonders-board-game-scorecards) — téléchargé le 24 novembre 2026
* **Licence :** Unknown (non renseignée sur Kaggle)
* **Taille :** 885 lignes et 17 colonnes brutes ; **877 fiches de score** (224 parties) après nettoyage (suppression de 8 lignes incomplètes sans score ni statut gagnant/perdant)
* **Colonnes principales :**
  * `id_Game` : identifiant de la partie
  * `Mode` : mode de jeu (`Day` / `Night`)
  * `Number of players` : nombre de joueurs (3 à 7)
  * `Winner_looser` : résultat du joueur (`perdant`, `intermédiaire`, `gagnant`)
  * `Score` : score total du joueur
  * Types de points : `Wonder`, `Treasury`, `Military`, `Civilian`, `Commercial`, `Guilds`, `Scientific`, `Cities`, `Leaders`

---

## 3. Questions auxquelles le projet répond

1. **Nombre de joueurs, scores et égalités :** Selon le nombre de joueurs par partie, les scores varient-ils ? Y a-t-il plus ou moins de parties où le gagnant est ex-aequo en points avec un autre joueur ?
2. **Mode de jeu :** La distribution des scores d'une partie est-elle différente selon le mode (`Day` / `Night`) ?
3. **Facteurs de victoire :** Quels types de points (militaire, guildes, civil, scientifique, etc.) amènent la victoire ?

---

## 4. Architecture

![Architecture du projet](assets/architecture.png)

* **`mcp_7wonders_server.py`** : serveur MCP (FastMCP, transport `stdio`) exposant les tools d'analyse (`describe_dataset`, `tie_stats`, `score_by_mode`, `points_by_result`, `variable_stats`, `standardize_variable`). Chaque tool retourne une `str`.
* **`viz.py`** : tools locaux LangChain (`@tool`) générant les graphiques Plotly en HTML dans `assets/` (`make_dashboard`, `make_boxplot`, `make_histogram`, `make_barplot`, `assign_point_type_colors`).
* **`agent.py`** : agent ReAct connecté au serveur MCP via `MultiServerMCPClient`, propulsé par `llama3.2` via Ollama (`http://localhost:11434/v1`), avec mémoire conversationnelle (`MemorySaver`).
* **`app.py`** : interface conversationnelle Streamlit affichant l'historique du chat et les visualisations.
* **`notebooks/01_exploration.ipynb`** : exploration, nettoyage documenté, graphiques exploratoires et tests des tools et de l'agent.

---

## 5-6. Installation & lancement

```bash
pip install -r requirements.txt
ollama pull llama3.2
python -m streamlit run app.py
```

---

## 7. Exemple de question testée

Question : Quelle part des parties se termine par une égalité en tête, selon le nombre de joueurs ?
Étapes   : ["Appel tool : tie_stats({'number_of_players': 3})", "Résultat : [{'type': 'text', 'text': 'Parties avec ex-aequo en tête :\\n  3 joueurs : 4 parties ex-aequo sur 93 (4.3 %)\\n  4 joueurs"]
Réponse  : Voici les résultats de parties avec ex-aequo en tête selon le nombre de joueurs :

- 3 joueurs : 4 parties ex-aequo sur 93 (4.3 %)
- 4 joueurs : 9 parties ex-aequo sur 88 (10.2 %)
- 5 joueurs : 1 parties ex-aequo sur 22 (4.5 %)
- 6 joueurs : 3 parties ex-aequo sur 12 (25.0 %)
- 7 joueurs : 0 parties ex-aequo sur 9 (0.0 %)

Il y a un total de 17 parties ex-aequo sur 224 (7.6 %).

---

## 8. Limites connues

Nombre fini de tools, délai, cadre très restreint.