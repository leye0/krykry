# KryKry — trading virtuel prospectif

[Dashboard](https://leye0.github.io/krykry/) | [Protocole paper trading](docs/paper-protocol.md) | [Référence hybride](docs/reference-hybrid.md) | [Archives de recherche](docs/research-readme.md)

Deux portefeuilles indépendants de 1 000 CAD : hybride de référence et agent LLM. Signaux Binance, exécution simulée sur carnets publics NDAX CAD (0,2 % par côté). Aucun ordre réel, aucune clé de trading. Le workflow paper.yml réalise la session de référence quotidienne et les demandes virtuelles de l'agent. Les anciennes expériences restent archivées. Les résultats persistants sont dans results-store.

`python -m unittest discover -s tests -v`
