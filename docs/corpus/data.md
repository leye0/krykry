# Inventaire des données et acquisition conditionnelle

| Objet | État | Utilisation / condition d'acquisition |
|---|---|---|
| Daily Binance spot 2023–2026 | Archivé | H01–H05, H13–H14. Réutiliser le manifeste existant |
| News historiques | Archivées, couverture à auditer | H06/H09. Inspecter les annonces et timestamps avant requêtes supplémentaires |
| Capitalisation et offre historiques | Manquant | H01/H12; ne pas remplacer par volume |
| Rendements Factor Zoo | Catalogue CC0 vérifié, non téléchargé | https://doi.org/10.18150/IIVQQE ; 75 variables, 327 observations; inspecter unités et fréquences après acquisition unique |
| Registre complet listings/delistings | Partiel (4 exclusions vérifiées dans v1.3 selon code) | H06/H10; annonces, effective_time, venue, récupération et changement symbole |
| Minutes spot synchronisées | Manquant dans corpus KryKry | H03/H06; seulement après justification et définition instrument/période |
| Perp/futures/funding/mark/index/OI/liquidations | Manquant | H07/H13; contrat, timestamps, funding annoncé/réalisé, marge |
| Trades signés et L2 | Manquant | H08; collecte réaliste, granularité, séquence, qualité du carnet |
| Quotes multivenues | Manquant | H11/H06; même actif, quote, profondeur et simultanéité |
| On-chain, offre, unlocks, catégories | Manquant | H12; mapping et point-in-time; métriques révisables |
| Attention et LLM prospectifs | À définir | H09; capturer avant labels, archives de sources et prompts |

Aucun téléchargement effectué dans ce chantier documentaire. Les conditions d'accès, prix, licence et couverture des datasets non encore obtenus restent à vérifier.
