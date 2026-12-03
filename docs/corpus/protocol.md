# Contrat expérimental commun

## Séparer quatre objets
1. Association statistique observable avant décision.
2. Rendement relatif à un marché/contrôle.
3. Profit absolu après coûts et contraintes d'exécution.
4. Confirmation prospective. Aucun des trois premiers n'implique automatiquement le suivant.

## Données
- Réutiliser les snapshots historiques validés de KryKry; aucune acquisition redondante. Identifier tout nouveau dataset par fournisseur, intervalle, instrument, granularité, version et SHA-256; cache et manifeste, pas de téléchargement si identité présente.
- Horodatages UTC pour marché, annonce et disponibilité; conserver heure de publication, collecte et révision. Prix d'ouverture suivant le signal; interdire les features calculées au-delà de la décision.
- Universe point-in-time: inclure actifs retirés, mapping token/paire et événements. Prix manquant != perte prouvée. Rapporter zéro conservateur et dernière quote non exécutable séparément; utiliser récupération réelle seulement documentée.
- Spot long-only, long-short, dérivés, market making et oracle ont des moteurs/contraintes distincts. Ne pas comparer leurs rendements comme équivalents.

## Design
- 2023–2026 = historique déjà exploré, pas de holdout authentique. Pour pilotes, dates d'entraînement/validation strictes et purgées selon horizon; rapporter chaque année, les phases ne sont pas indépendantes.
- Avant prospective: geler hypothèse, seuils, univers, horizon, benchmark, coûts, dates et code commit. Journaliser TOUTES les variantes, même échecs. Ne pas optimiser sur la période prospective, ni modifier les règles sans ouvrir une nouvelle expérience.
- Contrôles: cash, BTC, marché égal-pondéré du même univers, hasard apparié par date/poids/exposition/liquidité, version simple du modèle, permutation par blocs lorsque pertinente. Calculer les deux jambes séparément pour long-short; aucune jambe short supposée accessible.
- Rapporter rendement brut/net, turnover, exposition, DD, capacité, fréquence, coût minimal de rentabilité, IC par date et nombre d'observations; intervalles avec bootstrap par blocs en temps (longueur préfixée et sensibilité). Correction de multiplicité (Holm ou méthode appropriée préfixée) sur toute famille testée. Aucun p-value sur phases comme si indépendantes.
- Audit P&L indépendant, stress frais, contribution transactions extrêmes; spreads, impact, capital et capacité pour intraday. Le seuil d'un avantage économique doit être fixé avant chaque test.

## Gates et arrêt
G0 données / causalité; G1 association stable; G2 résultat net à risque comparable; G3 robustesse aux coûts et hypothèses; G4 prospective indépendante. Échec documenté à chaque gate, ne pas promouvoir le meilleur d'une recherche par défaut. Si G1/G2 échouent de façon répétée, archiver la famille et réévaluer l'information disponible plutôt que gonfler le nombre d'essais. Aucun ordre réel.

## Journal minimal
experiment_id, hypothesis_id, source_ids, git_sha, data_manifest, decision_time, universe, target, training_end, parameters, baselines, all_trials, costs, metrics, uncertainty, gate, failure_reason, artifact, prospective_status.
