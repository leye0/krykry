# KryKry — crypto research lab

Backtest spot, sans levier ni ordres réels. Capital initial 1000 unités USDT (approximation du CAD à change constant), 100 positions cibles, période 2025-12-03 → 2026-12-03 UTC (ouverture à ouverture). Ce n'est pas un conseil financier.

## Exécution
Python 3.12, bibliothèque standard uniquement.
```sh
python -m unittest discover -s tests -v
python -m krykry.market
python -m krykry.news
python -m krykry.backtest
```
GitHub Actions lance les tests, télécharge les archives publiques, puis publie le tableau de bord Pages et les résultats JSON. Workflow manuel pour relancer. Les appels OpenRouter sont **optionnels**, uniquement lors d'un lancement manuel avec un identifiant de modèle explicite; maximum 12 requêtes, 512 tokens de sortie chacune. Aucun secret dans les fichiers ou Pages.

## Protocole V0.1
- Archives spot USDT Binance, catalogue historique S3, pas le catalogue de cotation actuel. On exclut les stablecoins connus et tokens à levier nommés UP/DOWN/BULL/BEAR. Univers dynamique par volume médian quotidien des 30 jours précédents, maximum 500. Liquidité ≠ capitalisation. Marché international de recherche, **pas une validation d'accessibilité au Québec**.
- Signaux uniquement sur clôtures antérieures, exécution à l'ouverture suivante. Portefeuille initial équipondéré; remplacements maximum 3/jour; aucune vente à un prix futur. Pas de rééquilibrage forcé des positions conservées. Frais 40 pb et glissement 10 pb par côté, ordre minimum 1 USDT. Liquidité minimale 100k USDT/jour. Pas de conversion CAD/USDT, taxes ou fiscalité.
- Positions sans cotation: pas d'exécution, dernière valeur connue pendant 3 jours puis provision intégrale; récupération possible si cotation reprend. Hypothèse conservatrice, pas une preuve de delisting. Les erreurs réseau non-404 arrêtent la collecte. Couverture publiée; jours insuffisants bloquent le benchmark.
- News: archive cryptocurrency.cv, date de publication et première collecte quand disponible, ticker explicite, sentiment du fournisseur; pas de données enrichies de prix. Les scores ne sont utilisables que le lendemain UTC; couverture et biais de révision non garantis. Pas de score = neutre, jamais inventé. Stratégies news omises si aucune donnée exploitable. Module OpenRouter expérimental indépendant, pas inclus dans les résultats de la stratégie news.
- Stratégies: hold liquide, BTC, momentum 7/30, mix volume, news, hybride, filtre BTC. Sensibilité frais 20/40/80 pb; aucune optimisation sur la période test. Comparer les résultats, pas sélectionner a posteriori une stratégie comme preuve.
- À venir: données de capitalisation point-in-time, Kraken/Canada, simulation des carnets et minimums par paire, CAD, corpus news avec date de première disponibilité, modèle LLM antérieur à la période, périodes train/validation/test, stress tests et rapprochement des delistings.

Sources: https://github.com/binance/binance-public-data ; https://data.binance.vision/ ; https://cryptocurrency.cv/api/archive ; https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data .

## V0.2 — contrôles préenregistrés
- Catalogue mensuel ET quotidien, inventaire S3 avant téléchargement, secours quotidien pour tout mois incomplet (y compris novembre). Garde-fous de couverture BTC, couverture transversale et retard maximum de trois jours.
- Contrôles supplémentaires : faible volatilité, inversion du momentum, sélection pseudo-aléatoire déterministe conservée, rotation par liquidité, zone tampon de 25 % du nombre de positions, rotation hebdomadaire.
- Matrice de sensibilité fixée avant résultats : 25/50/100 positions × 1/3/10 rotations par jour × ordre minimum 1/5 USDT, sur A06 seulement. Tous les résultats sont publiés, pas seulement le meilleur.
- Le contrôle pseudo-aléatoire utilise un unique seed fixe, et n'est pas un test de significativité. Aucune conclusion de prédiction hors échantillon possible sur une seule année.

### Audit de robustesse
`python -m krykry.audit` ajoute 100 portefeuilles passifs pseudo-aléatoires (seeds 0–99), un retard supplémentaire d'un jour sur les signaux, deux sous-périodes avec capital réinitialisé et un bootstrap circulaire par blocs de 14 jours (500 réplications) des rendements log relatifs au témoin liquide. Les intervalles excluent le coût d'entrée initial et ne corrigent pas les tests multiples. Les deux moitiés sont descriptives, pas une preuve hors échantillon. Les portefeuilles aléatoires ne sont pas appariés sur la rotation. Le rapport complet `site/audit.json` est publié avec les résultats.

## V0.3 — après observation du premier benchmark
La période 2025–2026 est désormais un échantillon de développement, jamais une validation hors échantillon. `python -m krykry.risk` conserve V0.2 inchangée et ajoute un moteur séparé: appariement des rotations (prévalidation du minimum de vente et du rachat), suivi des poussières, sortie complète des positions négociables sans plafond en régime défavorable, retour progressif à 10 achats/jour. Liquidités USDT sans rendement, sans modéliser leur risque de décrochage. Signaux BTC moyenne 30 jours, largeur du marché, momentum absolu, repli dans une tendance positive, faible volatilité, news conditionnelles; comparaison à un témoin cash et à deux classements sans filtre de marché. 12 modes × 3 tarifs + trois stress tests/mode (retard, minimum et concentration); résultats et diagnostic V0.2 publiés dans risk.json. Les simulations ne garantissent ni 100 positions effectives ni la possibilité de négocier au Québec. Le cache restaure la collecte figée si elle couvre au moins le 2 décembre; ne pas utiliser ce cache pour du paper trading.

## Règle impérative — acquisition unique
Les exécutions de recherche ordinaires n'accèdent **jamais** aux API historiques : `python -m krykry.market` vérifie le snapshot figé et `python -m krykry.news` recalcule localement les scores depuis `data/news-days/YYYY-MM-DD.json`. Acquisition explicite seulement (`--acquire` ou input workflow `acquire_missing`); chaque réponse valide est sauvegardée atomiquement, y compris une journée vide, les erreurs ne sont pas considérées acquises. Les ZIP de marché acquis lors d'une reprise sont checkpointés individuellement. Les réponses OpenRouter sont indexées par hash du modèle et de la requête complète; un score validé est réutilisé. Les données sources ne sont pas ajoutées à Pages. Les caches GitHub sont évictables; un artefact de secours (90 jours selon politique du dépôt) permet une restauration. Si les deux copies disparaissent, le workflow échoue au lieu de retélécharger silencieusement. Exporter les artefacts vers un stockage durable externe pour une conservation illimitée. La première migration News nécessite une dernière collecte car les workflows antérieurs n'ont pas conservé le corpus journalier.

## Acquisition historique seule (2023–2025)
Workflow `Historical acquisition 2023-2025 (cache only)` : trois shards de prix en parallèle, trois shards News en série afin de respecter la cadence du fournisseur. Prix du 1er janvier 2023 au jour précédant WARMUP (23 octobre 2025); news jusqu'au 2 décembre 2025 inclus. Aucun recouvrement avec le snapshot existant; octobre 2025 partiel est acquis via fichiers quotidiens. Aucune simulation, publication Pages, ou dépense OpenRouter. Les ZIP, checkpoints par paire, jours News, agrégats et manifestes de couverture sont conservés dans le cache et dans des artefacts séparés par type et année, même après un échec. Les reprises n'acquièrent que les éléments absents. Les dates sans articles et les réponses plafonnées à 100 sont déclarées; une couverture de transport complète ne prouve pas que les archives du fournisseur sont complètes. Les caches sont évictables et les artefacts expirent; exporter pour conservation permanente. Le benchmark actuel reste inchangé; la fusion des shards et le protocole de validation multi-années feront l'objet d'une étape distincte.

### Reprise automatique des News
La collecte inventorie d'abord les journées présentes, puis effectue jusqu'à quatre passes sur les seules dates manquantes. Les erreurs HTTP et dates sont journalisées; `Retry-After` est respecté dans le budget d'exécution, un coupe-circuit suspend les rafales d'échecs, et un manifeste est écrit au fur et à mesure. Si le fournisseur ne permet pas de compléter la couverture après les reprises bornées, la tâche signale explicitement les dates restantes et sauvegarde tous les acquis; aucune donnée n'est inventée. Un lancement ultérieur reprend uniquement les trous. Les réparations `[repair-news]` ne relancent pas le marché.
