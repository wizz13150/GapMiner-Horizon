param(
    [string]$SourcePlan = 'C:\Gapcoin\GapMiner-Unified\docs\HORIZON-0163-MAX-PERFORMANCE-RELEASE-PLAN.md',
    [string]$OutputPlan = 'C:\Gapcoin\GapMiner-Unified\docs\HORIZON-0163-MASTER-PLAN-V2-20260823.md'
)

$ErrorActionPreference = 'Stop'

function Split-Ids([string]$Text) {
    return @($Text -split '\s+' | Where-Object { $_ })
}

$rows = [System.Collections.Generic.List[object]]::new()
foreach ($line in Get-Content -LiteralPath $SourcePlan) {
    if ($line -match '^\|\s*([A-Z][A-Z0-9]*[a-z]?)\s*\|\s*(.*?)\s*\|\s*(.*?)\s*\|$' -and $Matches[1] -ne 'ID') {
        $rows.Add([pscustomobject]@{
            Id = $Matches[1]
            Name = $Matches[2]
            Description = $Matches[3]
            Status = 'OUVERT'
            Priority = 'P2'
            Dependencies = 'P00-P07'
            Sources = 'S01,S10'
            Analysis = 'Conserver après validation des dépendances et du paquet de preuve.'
        })
    }
}

$index = @{}
foreach ($row in $rows) { $index[$row.Id] = $row }

function Set-Info {
    param(
        [string]$Ids,
        [string]$Status,
        [string]$Priority,
        [string]$Dependencies,
        [string]$Sources,
        [string]$Analysis
    )
    foreach ($id in Split-Ids $Ids) {
        if (-not $index.ContainsKey($id)) { throw "Unknown plan ID: $id" }
        $row = $index[$id]
        $row.Status = $Status
        $row.Priority = $Priority
        $row.Dependencies = $Dependencies
        $row.Sources = $Sources
        $row.Analysis = $Analysis
    }
}

Set-Info 'A01' 'PARTIEL' 'P0' 'P00' 'S01,S06,S10' 'Doctrine active, mais les hashes inscrits dans V1 sont périmés. Remplacer par doctrine v3.5 + bootstrap compact vérifiés.'
Set-Info 'A02' 'RETIRÉ DU CHEMIN CRITIQUE' 'P3' 'demande explicite' 'S06,S10' 'Watchdog optionnel et read-only seulement. Aucun lancement automatique; son absence ne bloque ni le plan ni les tests.'
Set-Info 'A03 A04' 'ROUVERT' 'P0' 'P04-P07' 'S01,S02,S04,S08,S10' 'L''autorité causale est arrêtée au 14 août et échoue sur les artefacts sales; le plan et le delta-ledger sont incomplets. Réparer sans effacer le worktree.'
Set-Info 'A05' 'PARTIEL' 'P0' 'P05' 'S03,S04,S06,S08' 'Les menaces R5 sont scellées; ajouter les empreintes PACER, CSR, dense-tail, ABI et shift256 pour empêcher leur renommage.'

Set-Info 'B01' 'ROUVERT' 'P0' 'P04' 'S01,S02,S08,S09,S12' 'Tuple runtime stable connu, mais CUDA/source→binaire et UI ont dérivé. Produire un manifeste actuel unique avant tout AB.'
Set-Info 'B02 B03 B04' 'ACQUIS' 'P1' 'B01 si replay' 'S02,S03,S12' 'Corpus et oracle finis sont valides dans leur périmètre; ne les rejouer que si la sémantique du domaine change.'
Set-Info 'B05' 'PARTIEL' 'P0' 'P00-P03' 'S01,S02,S03,S04,S10' 'Le schéma physique existe. L''étendre à opportunités-cibles/J, gaps exacts/J, identité shift/actual_bits/CRT/cible et coût de repair/fallback.'
Set-Info 'B06' 'PARTIEL' 'P0' 'B01-B05' 'S02,S08,S09' 'CPU S512 et GPU live S512 existent; matrice 3060/3090 × shifts/tiers absente. Ne jamais substituer un shift à un autre.'
Set-Info 'B07 B08' 'ACQUIS' 'P1' 'B05' 'S02,S06' 'Contrats d''autorité CPU et durée de mesure valides; les rendre automatiques dans le runner.'
Set-Info 'B09' 'BOUCLE OPÉRATIONNELLE' 'P1' 'promotion offline' 'S02,S08,S09' 'Canari constant uniquement après une promotion offline exacte; jamais une étape déclarable finie une fois pour toutes.'
Set-Info 'B10' 'PARTIEL' 'P1' 'B05,B09' 'S02,S05,S09' 'Contrat statistique présent; chaque candidat doit encore accumuler une exposition comparable et thermiquement verrouillée.'

Set-Info 'C01 C02' 'ACQUIS' 'P1' 'B01' 'S02,S08,S12' 'Instrumentation déjà présente. Vérifier son identité dans le binaire courant au lieu de la réécrire.'
Set-Info 'C03 C04' 'PARTIEL / CONFONDU' 'P1' 'C01-C02' 'S02,S08,S09' 'Profils S512 attachés valides comme signaux, mais thermiquement confondus et sans phase CUDA complète.'
Set-Info 'C05 C06' 'OUVERT' 'P1' 'B06,C01-C04' 'S01,S02,S08,S09' 'Construire la matrice UUID × shift/tier; c''est la condition de tout tuning physique et du diagnostic throttle.'
Set-Info 'C07' 'ROUVERT' 'P2' 'C01,C05,C06' 'S02,S08' 'La précédente attribution CPU/NUMA a été corrigée. ETW/WPA borné requis avant toute action NUMA.'
Set-Info 'C08' 'ROUVERT' 'P0' 'C03-C07,P05' 'S02,S08,S09' 'Le graphe S512 ancien ne couvre ni les variantes récentes ni les métriques utiles. Reconstruire un DAG vivant relié aux reçus.'

Set-Info 'D01 D02' 'EMPREINTE FERMÉE' 'P3' 'réouverture mesurée' 'S02,S08' 'Overlap/suppression de sync testés sous la représentation actuelle; plafond faible. Rouvrir seulement après réduction majeure du travail ou nouveau mapping.'
Set-Info 'D03' 'ACQUIS PARTIEL' 'P2' 'D08' 'S02,S12' 'Streams/backpressure stationnaires existent; la conservation complète sur reset/cancel/template reste à prouver.'
Set-Info 'D04' 'DORMANT' 'P3' 'profil launch/copy >25 %' 'S02,S12' 'CUDA Graph n''est pertinent qu''après changement du coût dominant ou à bas shift; conserver le trigger, ne pas tuner maintenant.'
Set-Info 'D05' 'EMPREINTE FERMÉE' 'P3' 'nouveau coût dominant' 'S02,S08' 'Copies/compteurs sont sous le plafond idle-only actuel; pas un gamechanger dans cette topologie.'
Set-Info 'D06' 'ROUVERT' 'P1' 'P07' 'S02,S03,S12' 'Admission stationnaire lossless, mais reset/shrink/stop et tie-break d''adresse invalident la clôture lifecycle.'
Set-Info 'D07' 'OUVERT' 'P2' 'C01-C08' 'S02,S08,S12' 'Atomic/div/mod et skips n''ont pas été mesurés par classe terminale; profiler avant de modifier.'
Set-Info 'D08' 'ROUVERT' 'P1' 'D06' 'S02,S06,S12' 'Ajouter identités sémantiques et catégories terminales pour reset/cancel/template; zéro travail silencieusement supprimé.'
Set-Info 'D08b' 'DORMANT' 'P3' 'D08 et coût queue prouvé' 'S03,S04' 'Top-K est interdit; seule une priorité avec spill exhaustif peut être testée après preuve que la queue domine.'
Set-Info 'D09' 'BLOQUÉ CAUSALEMENT' 'P3' 'C07' 'S02,S08' 'Aucune action NUMA avant attribution ETW; ne pas rejouer par intuition.'
Set-Info 'D10' 'PARTIEL' 'P1' 'B01,B05,C05-C06' 'S02,S08,S12' 'Controller UUID-bound construit mais jamais exécuté proprement. Exécuter seulement après baseline et identité thermique verrouillées.'
Set-Info 'D11 D12' 'PARTIEL' 'P1' 'D10' 'S02,S03,S08' 'De nombreux réglages isolés existent, pas une matrice comparable. Réutiliser les reçus et tester uniquement les cellules manquantes.'
Set-Info 'D13' 'OUVERT' 'P2' 'D10-D12' 'S01,S12' 'Sauvegarder un profil seulement après un vainqueur ABBA; toujours conserver le fallback générique.'
Set-Info 'D14' 'PARTIEL' 'P1' 'D10-D13' 'S08,S09' 'Le minage simultané fonctionne, mais aucune validation de candidat n''a prouvé absence de starvation croisée.'
Set-Info 'D14a' 'PARTIEL PROMETTEUR' 'P0' 'P00-P03' 'S08,S10,S12' 'Contrat typé et tests locaux PASS. Manquent intégration complète, UI par ressource et same-work M22/M30 E2E.'
Set-Info 'D15' 'PARTIEL / SIGNAL NÉGATIF' 'P1' 'B06,C05-C06' 'S08,S09' 'Le candidat 512-bit à shift256 donne 38 349 pairs/s contre 40 344,5 same-shift: −4,95 %. Conserver l''idée de précision exacte, changer le mapping.'
Set-Info 'D16 D17' 'PARTIEL' 'P1' 'D15' 'S04,S08,S12' 'Plusieurs kernels/builds existent, mais aucune matrice de frontières ni fallback complet ne ferme ces étapes.'
Set-Info 'D18' 'OUVERT' 'P1' 'D15-D17,B06' 'S01,S08,S09' 'Mesurer chaque shift avec le même protocole et publier les crossovers, pas un chiffre isolé.'
Set-Info 'D18a' 'OBJECTIF OUVERT' 'P0' 'P00-P05,B06' 'S01,S08,S10' 'Remplacer le proxy 400–800 M PPS réseau par pairs/s physiques + rendement utile. Cible opérateur 3090 ≥100k pairs/s conservée comme stretch, jamais comme fait.'
Set-Info 'D18b' 'DÉFINITION ACQUISE' 'P0' 'P00-P03' 'S04,S07,S10' 'La définition du vrai multiscale est correcte. Troisi actuel est explicitement un interleaving per-scale, donc faux multiscale.'
Set-Info 'D18c' 'OUVERT' 'P1' 'D18b,K01-K06' 'S04,S07,S11,S12' 'Construire d''abord une représentation partagée exacte et son oracle, sans confondre partage avec time-slicing.'
Set-Info 'D18d' 'OUVERT' 'P1' 'D18c,D06-D08' 'S04,S07,S11,S12' 'Implémenter ensuite le one-pass avec files et drains indépendants par shift.'
Set-Info 'D18e' 'OUVERT' 'P1' 'D18d,B02-B04' 'S04,S07,S11,S12' 'Comparer chaque sortie au contrôle mono-shift exact avant toute mesure de rendement.'
Set-Info 'D18f' 'OUVERT' 'P1' 'D18e,B05-B06' 'S04,S07,S11,S12' 'Mesurer enfin gain conjoint, énergie et starvation; un simple multiplexage échoue le gate.'
Set-Info 'D19' 'PARTIEL HISTORIQUE' 'P2' 'profil host dominant' 'S03,S12' 'Primitive R5 réutilisable, pas un gain du moteur courant. Porter seulement si le profil prouve export/zero-fill dominant.'
Set-Info 'D20' 'ACQUIS CORRECTNESS / PERF OUVERTE' 'P2' 'B04' 'S03,S12' 'Delta-walk a un différentiel exact historique. Vérifier son wiring actuel avant tout benchmark.'
Set-Info 'D21 D22' 'PARTIEL' 'P2' 'D08' 'S03,S04,S12' 'Packed sieve et état cursor existent par fragments; l''intégration lifecycle et les drains restent incomplets.'
Set-Info 'D23' 'DORMANT' 'P3' 'provenance R4-D retrouvée' 'S03,S04' 'Le +7 % R4-D n''est pas transférable sans lineage/corpus. Conserver comme question forensique, pas chemin critique.'
Set-Info 'D23a D23b D23c D23d' 'OUVERT / SOURCES QUARANTAINÉES' 'P2' 'P00-P05' 'S02,S03,S04,S12' 'Les prototypes gen_crt sont incompatibles ou non déterministes. Réimplémenter leur capacité utile derrière format/oracle production.'
Set-Info 'D23e D23f' 'OUVERT' 'P2' 'D23a-D23d,B05' 'S02,S03,S11' 'Autotuning uniquement sur rendement E2E/J; probability/max-run restent shadow et ne choisissent jamais la production.'
Set-Info 'D23g D23h D23i D23j D23k' 'OUVERT' 'P2' 'D23a-D23f' 'S02,S03,S11,S12' 'Construire l''exhaustif canonique faible dimension puis comparer à l''heuristique; aucun remplacement sans roundtrip et gain prospectif.'
Set-Info 'D24' 'RÈGLE NON ENFORCÉE' 'P0' 'B01-B06' 'S01,S02,S08' 'ABBA existe dans le texte mais a souvent été violé. Le runner doit refuser les identités non comparables.'
Set-Info 'D25' 'ROUVERT' 'P0' 'P04-P07' 'S02,S08' 'Ledger arrêté à D10 et incomplet depuis le 20 août. Le régénérer depuis les reçus, jamais depuis les claims de conversation.'
Set-Info 'D26' 'PARTIEL' 'P0' 'P05-P07' 'S04,S06,S08' 'Préflight anti-rejeu testé, mais standalone. Le rendre obligatoire avant build/canari et le nourrir de toutes les empreintes récentes.'
Set-Info 'D27' 'OUVERT' 'P2' 'D10-D26,E03,F01-F22' 'S01,S08,S12' 'Ne geler qu''un runtime exact, visible, reproductible et Pareto-positif; aucun micro-gain ne ferme cette étape.'

Set-Info 'E01' 'CAPITAL LOCAL' 'P1' 'P00-P05' 'S03,S04,S05' 'Boundary-first réduit 28,66× les appels GMP sur un corpus historique; préserver l''opérateur, mais refaire le pont E2E prospectif.'
Set-Info 'E02' 'OUVERT' 'P2' 'E01' 'S03,S04' 'Le transport endpoint-first n''est pas un moteur prouvé; exiger reconstruction exhaustive et coût complet.'
Set-Info 'E03' 'PARTIEL MAJEUR' 'P0' 'P00-P07' 'S04,S05,S07,S08' 'Golden 281-bit exact et 88,0945 % de tests évités, mais replay connu. Le produit prospectif et le gain E2E restent ouverts.'
Set-Info 'E03a' 'ACQUIS' 'P0' 'P00-P03' 'S08,S12' 'Prédicat Q48 dirigé et différentiel canonique PASS; ne pas le réinventer.'
Set-Info 'E03b' 'ROUVERT, AXE À CHANGER' 'P0' 'E03a,E03c,P05-P07' 'S08,S09' 'PACER synchrone, ABI, CSR et dense-tail n''améliorent pas la 3090. L''objectif reste ouvert; interdire le même mapping sous un autre nom.'
Set-Info 'E03c' 'CAPITAL PROMETTEUR LOCAL' 'P0' 'E03a' 'S08,S12' 'Range-cover exact: 93,7069 % d''oracle évité, ratio 15,8907×, FN=FP=0 en host. Il manque le pont vers coordonnées de production avant matérialisation.'
Set-Info 'E03d' 'PARTIEL À DÉCOMPOSER' 'P0' 'E03a-E03c' 'S08,S12' 'Macro-sieve exact acquis dans la baseline (+12,16 % executor local; micro-gain E2E déjà consommé). Covering, lazy mesh, factor-only et full-row product sont fermés; RNS/tensor reste exact local sans perf.'
Set-Info 'E03e E03f' 'OUVERT' 'P0' 'E03a-E03d,B05-B06' 'S05,S07,S08,S09' 'Exécuter un corpus frais préengagé, comparer ON/OFF exhaustif et mesurer wall/J/distribution sans replay ni métrique composant.'
Set-Info 'E03g' 'OBJECTIF OUVERT' 'P0' 'E03e-E03f' 'S01,S08,S10' 'Le stretch x33 est une cible, pas une prédiction. Succès uniquement sur gain utile E2E exact au même domaine.'
Set-Info 'E03h' 'RÈGLE NON ENFORCÉE' 'P0' 'D26' 'S04,S06,S08' 'Après échec, reconstruire le premier coût compensatoire; ne pas abandonner le parent ni retuner la même empreinte.'
Set-Info 'E03i' 'PARTIEL' 'P0' 'E03c-E03f' 'S08' 'Signal structurel fort, mais aucun x33 E2E. Mesurer le travail physiquement supprimé avant GPU, pas seulement l''oracle host.'
Set-Info 'E03j' 'OUVERT' 'P0' 'D14a,D23*' 'S04,S07,S08,S11' 'Générateur enrichi possible avec vérificateur exact; J07 peut l''augmenter sans devenir une dépendance circulaire. Mesurer opportunités-cibles/J et conserver toutes les fenêtres éligibles.'
Set-Info 'E03k' 'OUVERT' 'P1' 'E03i,E03j' 'S08' 'Composer accélération et enrichissement seulement après preuves indépendantes; ablation obligatoire.'
Set-Info 'E04' 'OUVERT CRITIQUE' 'P0' 'B05,E03e-E03f' 'S04,S05,S07,S08' 'Métrique scientifique primaire encore absente: gaps exacts/J et opportunités M30+/J sur domaine frais.'
Set-Info 'E05' 'PARTIEL HISTORIQUE' 'P2' 'E04' 'S03,S04' 'R4/R5 montrent que changer la géométrie change le support. Refaire à énergie égale sans vocabulaire lossless.'
Set-Info 'E06' 'OUVERT' 'P1' 'E03-E05' 'S04,S05,S08' 'Promotion seulement après preuve prospective, conservation et absence de régression downstream.'

Set-Info 'F01 F02' 'PARTIEL' 'P0' 'P00-P07' 'S06,S08,S09,S10,S12' 'Deux GPU tournent, mais config et télémétrie ne sont pas encore une autorité stable par ressource; UI actuelle a régressé.'
Set-Info 'F03' 'RÉGRESSION ACTIVE' 'P0' 'P08' 'S08,S09,S10' 'Le gate fail-closed masque 3891/3892 historiques sans target authentifié. Backfill requis; ne pas relâcher l''admission réseau.'
Set-Info 'F04' 'PARTIEL' 'P1' 'F01-F03,F15,F20' 'S08,S09,S10' '2 GPU fonctionnent; CPU/mix/pool, mot de passe wallet et routage indépendant complet restent ouverts.'
Set-Info 'F05' 'ROUVERT' 'P0' 'F01-F04,F21' 'S06,S08,S10' 'Crashs, UI blanche, mineurs invisibles et processus fantômes ont été observés; ownership et reprise doivent être prouvés.'
Set-Info 'F06' 'PARTIEL' 'P1' 'B05-B06,F01-F05' 'S02,S08,S09' 'Comparateur existe par fragments; imposer mêmes unités, shift, bits, CRT, cible, UUID et thermiques.'
Set-Info 'F07' 'PARTIEL' 'P1' 'F01-F06' 'S06,S08,S12' 'Moteur console existe mais n''est pas une livraison Horizon acceptable. Certifier service autoritatif puis UI attachée.'
Set-Info 'F08' 'DÉPRIORISÉ' 'P3' 'F07' 'S01,S10' 'CLI/TUI peut rester outil de secours; l''opérateur exige Horizon visible comme surface principale.'
Set-Info 'F09 F10 F11' 'OUVERT' 'P1' 'F07' 'S06,S10,S12' 'Séparer moteur, télémétrie, persistance et rendu; aucun polling process/log complet sur le thread UI.'
Set-Info 'F12' 'OUVERT' 'P2' 'F09-F11' 'S01,S10,S12' 'Décimation et suspension visuelle sont des primitives amont, pas une conséquence du test long-run.'
Set-Info 'F13' 'OUVERT' 'P2' 'F09-F12,F17-F19' 'S01,S10,S12' 'Prouver après intégration du LOD, de l''historique et du lancement asynchrone que les ressources restent bornées.'
Set-Info 'F14' 'OUVERT' 'P2' 'F07,F12,F13' 'S01,S10,S12' 'ABBA final après bornage du frontend; GUI <=1 % de perte E2E avec intervalle de confiance.'

Set-Info 'G01 G02' 'OUVERT RELEASE' 'P2' 'D27,E06,F01-F22' 'S01,S05,S06,S10,S12' 'Comparaison et builds reproductibles ne démarrent qu''après moteur, filtre et UI exacts; ils peuvent avancer en parallèle.'
Set-Info 'G03' 'OUVERT RELEASE' 'P2' 'G02' 'S01,S05,S06,S10,S12' 'Assembler sources, CRT, licences, notices et changelog depuis le manifeste du build reproduit.'
Set-Info 'G04' 'OUVERT RELEASE' 'P2' 'G03,F20' 'S01,S05,S06,S10,S12' 'Scanner le paquet assemblé; aucun secret, historique privé ou chemin local ne survit.'
Set-Info 'G05' 'OUVERT RELEASE' 'P2' 'G01-G04' 'S01,S05,S06,S10,S12' 'Le RC WIZZ propre valide le produit comparé, reproduit, assemblé et nettoyé.'
Set-Info 'G06' 'OUVERT RELEASE' 'P2' 'G05' 'S01,S05,S06,S10,S12' 'Présenter seulement le RC clean-machine vérifié.'
Set-Info 'G07' 'OUVERT RELEASE' 'P2' 'G06' 'S01,S05,S06,S10,S12' 'Corriger le feedback puis rejouer les gates touchés sans reconstruire les preuves indépendantes valides.'
Set-Info 'G08' 'OUVERT RELEASE' 'P2' 'G05-G07' 'S01,S05,S06,S10,S12' 'Sceller uniquement après feedback et non-régression du RC.'
Set-Info 'H01 H02 H03 H04 H05 H06 H07 H08 H09 H10' 'PARKING OPTIONNEL' 'P4' 'G08 + Go distinct' 'S01,S10' 'Vanity Lab est hors release minière; conserver les IDs sans charger leur contexte ni consommer le chemin critique.'
Set-Info 'I01 I02 I03 I04 I05 I06 I07 I08' 'PARKING OPTIONNEL' 'P4' 'G08 + Go distinct' 'S01,S10' 'Expérience Lafferty séparée; aucune dépendance sur les objectifs GapMiner.'

$newRows = @(
    [pscustomobject]@{Id='P00';Name='Figer les objectifs utiles concurrents';Description='Record strict, M30+/J, blocs/revenu, débit physique et UX sont séparés et pondérés explicitement.';Status='VALIDÉ PAR DÉLÉGATION';Priority='P0';Dependencies='aucune';Sources='S03-S11';Analysis='Réseau actuel immédiatement; rendement M30+/J et blocs valides comme conséquences; record >41,938 comme campagne; pairs/s comme diagnostic.'},
    [pscustomobject]@{Id='P01';Name='Figer exactitude, approximation, repair et fallback';Description='Définir ce qui peut être spéculatif et l''exact verifier/fallback qui ferme le contrat.';Status='VALIDÉ PAR DÉLÉGATION';Priority='P0';Dependencies='P00';Sources='S03,S04,S06,S11';Analysis='Front-end imparfait autorisé si verifier/repair/fallback exact conserve chaque résultat valide et un gain net E2E.'},
    [pscustomobject]@{Id='P02';Name='Séparer réseau actuel, recherche scientifique et hard-fork';Description='Trois lanes avec PoW/domaines/gates distincts; aucune hypothèse consensus implicite.';Status='VALIDÉ PAR DÉLÉGATION';Priority='P0';Dependencies='P00';Sources='S05,S07,S10,S11';Analysis='Réseau actuel prioritaire; hard-fork isolé et réactivé plus tard par preuve comparative, jamais mélangé aux baselines actuelles.'},
    [pscustomobject]@{Id='P03';Name='Figer unité de travail et métriques par lane';Description='pairs/s, PRP/s, gaps/J, opportunités-cibles/J et résultat réseau ne se convertissent jamais implicitement.';Status='VALIDÉ PAR DÉLÉGATION';Priority='P0';Dependencies='P00-P02';Sources='S02-S05,S08-S10';Analysis='Identité complète shift/bits/CRT/cible/UUID; gains finaux en rendement utile et résultats réseau, pairs/s par GPU séparément.'},
    [pscustomobject]@{Id='P04';Name='Réconcilier provenance source→build→stage→runtime';Description='Manifeste content-addressed du stable et de chaque candidat, sans effacer les worktrees sales.';Status='PRÊT / LIVE CHECK AU GO';Priority='P0';Dependencies='P00-P03';Sources='S01,S02,S06,S08,S09,S12';Analysis='Execution head, plan, governing files et rollback sont content-addressed. Revalider le runtime WIZZ en lecture seule juste après Go avant toute mutation.'},
    [pscustomobject]@{Id='P05';Name='Indexer toutes les empreintes causales récentes';Description='PACER, macro, RNS, CSR, dense-tail, ABI, shift256 et UI graph reliés à leurs reçus.';Status='PARTIEL GLOBAL / PASS E03c2';Priority='P0';Dependencies='P04';Sources='S02,S04,S08,S09';Analysis='Le registre global reste incomplet, mais le préflight cursor-local prouve six axes distincts de PACER/ABI et exclut le cross-shift. Étendre seulement si une empreinte intersecte E03c2.'},
    [pscustomobject]@{Id='P06';Name='Construire un paquet de contexte borné par étape';Description='Rétrospectives, sources, code, reçus et contraintes pertinents seulement, avec hashes.';Status='PASS E03c2';Priority='P0';Dependencies='P05';Sources='S01-S12';Analysis='Proposition, signature source-neutre, host capital, exact verifier, fallback, nonclaims et petit test fermé sont scellés dans le paquet E03c2.'},
    [pscustomobject]@{Id='P07';Name='Rendre le préflight obligatoire';Description='Bloquer duplicate structurel, mauvaise baseline, preuve insuffisante ou dépendance non satisfaite avant build/canari.';Status='PASS E03c2 / RUNNER OUVERT';Priority='P0';Dependencies='P03-P06';Sources='S06,S08,S12';Analysis='Préflight et tests PASS pour E03c2; l''execution head impose sa revalidation avant mutation. L''intégration générique au runner reste ouverte sans bloquer ce curseur.'},
    [pscustomobject]@{Id='P08';Name='Réparer l''observabilité sans toucher au moteur';Description='Restaurer l''historique exact et l''UI visible comme lane indépendante des performances.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='P04-P07';Sources='S08-S10,S12';Analysis='Empêche une correction UI de contaminer une baseline ou un test moteur.'},
    [pscustomobject]@{Id='P09';Name='Sélectionner le premier curseur technique';Description='Choisir le nœud avec plus fort impact utile, axe réellement changé et test fermé le plus court.';Status='SÉLECTIONNÉ: E03c2';Priority='P0';Dependencies='P00-P08';Sources='S02,S04,S08,S10';Analysis='Premier curseur: frontier batché device-resident exact, jamais implémenté; E03c3 puis canari E03c4. Le grand DAG reste autorité.'},
    [pscustomobject]@{Id='F15';Name='Configuration par CPU/GPU';Description='Choix indépendant du shift, mérite visé, CRT et mode pour chaque ressource.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='D14a,F01';Sources='S08,S10,S12';Analysis='Backend acknowledge la configuration exacte; aucune confusion avec difficulté réseau.'},
    [pscustomobject]@{Id='F16';Name='Contrôle vrai multiscale';Description='Groupes de shifts ou tous shifts, seulement si D18b-f est réellement supporté.';Status='NOUVEAU / OUVERT';Priority='P2';Dependencies='D18b-D18f,F15';Sources='S07,S10,S12';Analysis='L''UI ne doit jamais présenter du time-slicing comme multiscale.'},
    [pscustomobject]@{Id='F17';Name='Graphes 1 minute à 6 mois et All';Description='Stockage durable complet, agrégation LOD et rendu limité à la résolution écran.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='F02,F10-F12';Sources='S10,S12';Analysis='Tester explicitement un million de points sans ralentir lancement ou interaction.'},
    [pscustomobject]@{Id='F18';Name='Réparer la sémantique du graphe de gaps';Description='Admission = difficulté réseau historique authentifiée; rejetés/stales rouges; aucun point valide perdu.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='P08,F02';Sources='S08-S10,S12';Analysis='Backfiller target_q48 pour 3891 historiques; ne pas vider le graphe ni relâcher le gate.'},
    [pscustomobject]@{Id='F19';Name='Lancement asynchrone et splash';Description='Aucune fenêtre blanche; chargement des données hors thread UI avec progression réelle.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='F10-F12';Sources='S10,S12';Analysis='Mesurer time-to-first-paint, time-to-interactive et coût du chargement historique.'},
    [pscustomobject]@{Id='F20';Name='Persistance sécurisée du secret wallet';Description='Récupération/stockage via mécanisme OS sécurisé, jamais logs, arguments ou fichiers de reçus.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='F01';Sources='S06,S10,S12';Analysis='Ferme les relances Horizon sans mot de passe tout en préservant la sécurité.'},
    [pscustomobject]@{Id='F21';Name='Ownership et nettoyage des processus';Description='Un arbre de processus par run, reprise idempotente, détection et arrêt des seuls fantômes possédés.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='F01,P04';Sources='S06,S10,S12';Analysis='Aucun kill global; PID, start time, executable hash et run ID obligatoires.'},
    [pscustomobject]@{Id='F22';Name='Budget frontend et test million de points';Description='Budgets CPU/RAM/GPU/latence/startup avec dégradation visuelle indépendante.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='F10-F19';Sources='S10,S12';Analysis='Le minage, le verifier et les journaux ne doivent jamais attendre le renderer.'},
    [pscustomobject]@{Id='E03c1';Name='Sceller le frontier hiérarchique sur coordonnées production';Description='Préserver le contrat host 86 632 candidats, 97,8426 % d''oracle évité, zéro mismatch et fallback exact.';Status='NOUVEAU / ACQUIS LOCAL';Priority='P0';Dependencies='E03a,E03c';Sources='S08,S12';Analysis='Ce reçu est le capital déterminant que PACER ne devait pas remplacer par un service per-row.'},
    [pscustomobject]@{Id='E03c2';Name='Construire le frontier batché device-resident';Description='État multi-range GPU persistant, ordonné, large-batch et fail-open vers l''oracle exact.';Status='NOUVEAU / JAMAIS FAIT';Priority='P0';Dependencies='E03c1,P05-P07';Sources='S08,S11,S12';Analysis='C''est le prochain falsificateur explicitement demandé par le reçu, distinct des mappings PACER/ABI/CSR.'},
    [pscustomobject]@{Id='E03c3';Name='Brancher les anchors exacts avant création des PRP';Description='Aucune matérialisation, transfert ou test PRP pour les ranges certifiés; conservation terminale complète.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='E03c2,E03b';Sources='S08,S12';Analysis='Mesurer le coût du frontier, ses batches et le travail réellement supprimé; fallback exhaustif à toute anomalie.'},
    [pscustomobject]@{Id='E03c4';Name='Canari Horizon du frontier hiérarchique';Description='OFF/ON même work, GPU, shift, CRT et cible; pairs/s, J, gaps, submissions, erreurs et FN/FP visibles.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='E03c3,E03e-E03f,F01-F06,F15,F18,F21';Sources='S08-S10';Analysis='Seule cette frontière peut convertir le 15,89× local en claim E2E; résultat inférieur reste un coût causal, pas un abandon.'},
    [pscustomobject]@{Id='D18g';Name='Préserver la lane arithmétique fixed-base RNS/Tensor';Description='C0/C1/C2 exacts, opérations Montgomery multi-moduli et artefacts SM86 content-addressed.';Status='NOUVEAU / CAPITAL LOCAL';Priority='P1';Dependencies='P04-P07,D15-D18';Sources='S08,S12';Analysis='Ne pas confondre cette primitive avec le filtre. Elle reste sans vrai Fermat, débit ou intégration produit.'},
    [pscustomobject]@{Id='D18h';Name='Fermer ou promouvoir RNS/Tensor sur vraie conséquence';Description='Exponent (p−1)/2 hostile, corrections naturelles, parité GMP, throughput/J puis intégration E2E.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='D18g';Sources='S08,S11,S12';Analysis='Réparer seulement la première divergence C3 documentée; ne pas rejouer les builds/erreurs déjà scellés.'},
    [pscustomobject]@{Id='J01';Name='Définir les rôles possibles du modèle';Description='Remplacer/éviter génération, filtre, allocation, prédiction de coût ou synthèse de branches; pas seulement ajouter une couche.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='P00-P03';Sources='S04,S07,S10,S11';Analysis='Chaque rôle a un baseline, un coût et un verifier exact.'},
    [pscustomobject]@{Id='J02';Name='Corpus prospectif sans fuite';Description='Entrées fraîches préengagées, labels oracle exacts et partitions par work/domain/temps.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='J01,B02-B04';Sources='S03-S05,S11';Analysis='Interdit qu''un replay connu fasse croire à une IA utile.'},
    [pscustomobject]@{Id='J03';Name='Verifier, repair et fallback du modèle';Description='FN interdits à la frontière déclarée; exactification sélective et fallback exhaustif mesurés.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='P01,J01-J02';Sources='S04,S06,S11';Analysis='Permet modèle agressif si le système complet reste exact et Pareto-positif.'},
    [pscustomobject]@{Id='J04';Name='Baselines non apprenantes et ablations';Description='Comparer aux heuristiques, certificats et générateurs existants sur coût utile identique.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='J02-J03';Sources='S03,S04,S08,S11';Analysis='Évite d''attribuer au modèle un gain venant du pipeline ou du corpus.'},
    [pscustomobject]@{Id='J05';Name='Entraîner des modèles concurrents';Description='Modèles petits à gros selon VRAM disponible, formulations indépendantes et anti-convergence.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='J02-J04';Sources='S10,S11';Analysis='La taille est une variable causale, pas une finalité; préserver non-interférence avec le minage.'},
    [pscustomobject]@{Id='J06';Name='Modèle comme suppression d''étapes';Description='Tester directement les architectures qui retirent sieve/PRP/génération/allocation plutôt qu''un post-filtre coûteux.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='J03-J05';Sources='S04,S08,S11';Analysis='Cible explicitement le changement de topologie demandé par l''opérateur.'},
    [pscustomobject]@{Id='J07';Name='Modèle générateur/CRT/domain allocation';Description='Proposer des supports enrichis, certifiés ensuite par oracle/fallback exact.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='D23*,E03j,J03-J05';Sources='S03,S04,S11';Analysis='Mesure opportunités-cibles/J, jamais un score interne.'},
    [pscustomobject]@{Id='J08';Name='Modèle de synthèse cross-domain';Description='Relier des opérateurs sémantiquement distants et produire des expériences exécutables falsifiables.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='K01-K06,J01';Sources='S04,S10,S11';Analysis='Séparer génération d''hypothèses et autorité de preuve.'},
    [pscustomobject]@{Id='J09';Name='Shadow E2E visible Horizon';Description='Comparer modèle OFF/ON par GPU avec erreurs, submissions, exactitude, wall/J et rendement utile.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='J03-J08,F01-F06,F15,F18,F21';Sources='S08-S10';Analysis='Aucun gain local ou accuracy seule ne devient claim produit.'},
    [pscustomobject]@{Id='J10';Name='Promotion ou succession du modèle';Description='Promouvoir seulement un effet E2E net; conserver opérateurs positifs et générer un successeur différent sinon.';Status='NOUVEAU / OUVERT';Priority='P2';Dependencies='J09';Sources='S04,S08,S11';Analysis='Un échec ferme l''empreinte du modèle, pas la lane IA.'},
    [pscustomobject]@{Id='K01';Name='Signature source-neutre du limiteur';Description='Objectif, relation préservée, bottleneck, représentation, invariant, verifier, loi de coût et failure mode.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='P00-P05';Sources='S04,S06';Analysis='Préalable à toute recherche externe pour éviter les voisins thématiques déjà épuisés.'},
    [pscustomobject]@{Id='K02';Name='Benchmark des meilleurs rivaux';Description='GAP/GIMPS/Troisi et autres outils sur opération réellement comparable, avec sources primaires.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='K01,B05';Sources='S11';Analysis='Inspirations et cible de comparaison, jamais autorité par prestige.'},
    [pscustomobject]@{Id='K03';Name='Transfert NVIDIA actuel';Description='Chercher primitives matérielles/logicielles par signature structurelle, pas par nom GapMiner.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='K01,C08';Sources='S11';Analysis='Chaque technologie doit produire un bridge exécutable, ses prérequis et son coût de traduction.'},
    [pscustomobject]@{Id='K04';Name='Transfert mathématique et scientifique';Description='Scholar/arXiv/forums/papiers primaires, y compris domaines sémantiquement éloignés.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='K01';Sources='S11';Analysis='Chercher isomorphismes de coût/invariant; pas une liste d''idées.'},
    [pscustomobject]@{Id='K05';Name='Arène de bridges adversariaux';Description='Formulations indépendantes, strongest mismatch, petit test fermé, repair/fallback.';Status='NOUVEAU / OUVERT';Priority='P1';Dependencies='K02-K04';Sources='S04,S11';Analysis='L''élégance, la familiarité et le consensus ne classent pas les candidats.'},
    [pscustomobject]@{Id='K06';Name='Lane de construction originale';Description='Inventer une primitive, représentation, microcode, langage ou preuve à partir des relations nécessaires.';Status='NOUVEAU / OUVERT';Priority='P0';Dependencies='K01; parallèle K02-K05';Sources='S04,S06,S11';Analysis='Produit d''abord un artefact fermé, puis cherche le prior art; la redécouverte reste utile.'},
    [pscustomobject]@{Id='HF01';Name='Geler le contrat hard-fork candidat';Description='Nouveau work/PoW/domain cryptographiquement lié à l''objectif scientifique.';Status='NOUVEAU / DIFFÉRÉ';Priority='P2';Dependencies='P02,P00-P03';Sources='S07,S10,S11';Analysis='Lane séparée: ne pas contaminer la compatibilité réseau actuelle.'},
    [pscustomobject]@{Id='HF02';Name='Réévaluer power-centered fold et domaines alternatifs';Description='Repartir des composants host exacts, pas des claims historiques.';Status='NOUVEAU / PARTIEL';Priority='P2';Dependencies='HF01';Sources='S04,S07,S11';Analysis='Capital mathématique présent; CUDA, Fermat complet, intérieur et rendement E2E manquent.'},
    [pscustomobject]@{Id='HF03';Name='Prototype consensus isolé';Description='Oracle, engagement de work, sécurité, mineur et verifier indépendants.';Status='NOUVEAU / OUVERT';Priority='P3';Dependencies='HF01-HF02';Sources='S07,S11,S12';Analysis='Aucun déploiement réseau avant comparaison scientifique.'},
    [pscustomobject]@{Id='HF04';Name='Tournoi réseau actuel vs hard-fork';Description='Même GPU/J/budget, comparer gaps strict-record certifiés et robustesse.';Status='NOUVEAU / OUVERT';Priority='P3';Dependencies='HF03,E04';Sources='S05,S07,S11';Analysis='Décision par conséquence mesurée, pas par préférence de compatibilité ou nouveauté.'}
)

foreach ($row in $newRows) { $rows.Add($row) }

if (($rows | Group-Object Id | Where-Object Count -ne 1).Count -ne 0) {
    throw 'Duplicate master-plan ID detected.'
}
if ($rows.Count -ne 170) {
    throw "Unexpected master-plan row count: $($rows.Count)"
}
foreach ($row in $rows) {
    foreach ($field in 'Id','Name','Description','Status','Priority','Dependencies','Sources','Analysis') {
        if ([string]::IsNullOrWhiteSpace([string]$row.$field)) {
            throw "Empty $field on $($row.Id)"
        }
    }
}

$sourceRegistry = @'
| Code | Autorité / paquet |
|---|---|
| S01 | Plan V1 `HORIZON-0163-MAX-PERFORMANCE-RELEASE-PLAN.md` |
| S02 | Outcome delta ledger Horizon (valide seulement jusqu''à D10, avec corrections append-only) |
| S03 | `R5-MASTER-RETROSPECTIVE.md` et contrats R5 |
| S04 | `FRONTIER-CAUSAL-FORENSIC-RETROSPECTIVE-20260814-v2.md` |
| S05 | `FRONTIER-FULL-PROJECT-RETROSPECTIVE-20260814.md` |
| S06 | `PROJECT-FAILURE-RETROSPECTIVE-AND-GOLDEN-PATH-20260813.md` |
| S07 | `FRONTIER-CANONICAL-STATE.json` rev.11, traité comme snapshot historique à revalider |
| S08 | Reçus `research/horizon-0163` du 20–23 août, dont filtre, macro, RNS, PACER et index de stages |
| S09 | Runtime WIZZ stable content-addressed et télémétrie E2E shift512 |
| S10 | Ledger des demandes opérateur et contraintes UI/scientifiques acceptées |
| S11 | `HORIZON-0163-PRIMARY-SOURCE-PACK-V2.md`, à compléter paresseusement par signature source-neutre avant l''étape concernée |
| S12 | Source/tests actuels des deux worktrees; aucun statut Git propre supposé |
'@

$critical = @'
```text
P00 objectifs
 ├─ P01 exact/repair/fallback
 ├─ P02 réseau actuel / scientifique / hard-fork
 └─ P03 unités et métriques
      └─ P04 provenance → P05 empreintes → P06 contexte borné → P07 preflight obligatoire
           ├─ P08/F18/F19/F20/F21 : observabilité Horizon saine
           ├─ B/C → D10…D18 : vitesse physique et vrai multiscale
           ├─ E03a/c/d → E03b/e/f/i/j/k → E04/E06 : filtre et rendement utile
           ├─ J01…J10 : modèle remplaçant des étapes, vérifié exactement
           ├─ K01…K06 : transfert distant + invention originale
           └─ HF01…HF04 : lane hard-fork isolée
                └─ D27 + E06 + F01…F22 → G01…G08 release
```
'@

$ordered = @($rows | Sort-Object @{Expression={
    $id=$_.Id
    if($id -match '^P'){0}elseif($id -match '^A'){1}elseif($id -match '^B'){2}elseif($id -match '^C'){3}elseif($id -match '^K'){4}elseif($id -match '^D'){5}elseif($id -match '^E'){6}elseif($id -match '^J'){7}elseif($id -match '^HF'){8}elseif($id -match '^F'){9}elseif($id -match '^G'){10}elseif($id -match '^H'){11}else{12}
}}, @{Expression={$_.Id}})

$lines = [System.Collections.Generic.List[string]]::new()
$lines.Add('# GapMiner Horizon — Master Plan V2 causal et receipt-backed')
$lines.Add('')
$lines.Add('État reconstruit le 2026-08-23. Ce document conserve les 126 identifiants V1, ajoute les lanes manquantes et ne transforme jamais une preuve locale en gain E2E.')
$lines.Add('')
$lines.Add('## Verdict sur le plan V1')
$lines.Add('')
$lines.Add('- V1 reste un inventaire utile, mais son ordre linéaire `vitesse puis efficacité` est invalide: métriques, filtre, observabilité et choix de réseau sont des dépendances amont ou des lanes parallèles.')
$lines.Add('- Les statuts ne peuvent pas provenir de cases cochées: seuls les reçus content-addressed font autorité.')
$lines.Add('- Le petit curseur d''exécution n''est jamais le plan complet. Le DAG ci-dessous reste l''autorité globale.')
$lines.Add('- Les timeboxes forcent un pivot d''empreinte; elles n''abandonnent jamais l''objectif parent.')
$lines.Add('')
$lines.Add('## Discipline anti-administrative')
$lines.Add('')
$lines.Add('- P00–P07 produisent un seul paquet compact et machine-readable; ils ne deviennent pas une campagne documentaire.')
$lines.Add('- Une étape déjà liée à un reçu valide n''est pas relue ni rejouée. Seuls les champs manquants sont complétés.')
$lines.Add('- Le paquet source d''une étape est construit à la demande par recherche indexée et bornée, jamais par ingestion de tous les logs.')
$lines.Add('- Après la première reconstruction, le préflight doit prendre quelques secondes; le temps humain reste consacré à code→build→test.')
$lines.Add('')
$lines.Add('## Sources et autorités')
$lines.Add('')
foreach($line in $sourceRegistry -split "`r?`n"){ $lines.Add($line) }
$lines.Add('')
$lines.Add('## DAG et chemin critique reconstruit')
$lines.Add('')
foreach($line in $critical -split "`r?`n"){ $lines.Add($line) }
$lines.Add('')
$lines.Add('## Tableau complet')
$lines.Add('')
$lines.Add('| Step | Nom | Description / gate | Était / est terminée ? | Priorité | Dépendances | Sources | Analyse et modification |')
$lines.Add('|---|---|---|---|---|---|---|---|')
foreach($row in $ordered){
    $vals=@($row.Id,$row.Name,$row.Description,$row.Status,$row.Priority,$row.Dependencies,$row.Sources,$row.Analysis) | ForEach-Object {([string]$_).Replace('|','\|').Replace("`r",' ').Replace("`n",' ')}
    $lines.Add('| ' + ($vals -join ' | ') + ' |')
}
$lines.Add('')
$lines.Add('## Gate de reprise technique')
$lines.Add('')
$lines.Add('Le Go est autorisable lorsque P00–P07 sont verts pour le curseur sélectionné et P09 est scellé. Juste après Go et avant la première mutation, revalider en lecture seule B01/B05/B06 et le rollback. P08/F18 reste une lane isolée obligatoire avant le canari/promotion E03c4, mais ne bloque pas la construction fermée E03c2. Le reste du DAG demeure ouvert et consulté après chaque résultat.')

[System.IO.File]::WriteAllLines($OutputPlan, $lines, [System.Text.UTF8Encoding]::new($false))
$hash=(Get-FileHash -Algorithm SHA256 -LiteralPath $OutputPlan).Hash
$priorityCounts=@{}
foreach($group in $rows | Group-Object Priority){$priorityCounts[$group.Name]=$group.Count}
[pscustomobject]@{source_rows=126;new_rows=$newRows.Count;total_rows=$rows.Count;priority_counts=$priorityCounts;output=$OutputPlan;sha256=$hash;bytes=(Get-Item $OutputPlan).Length} | ConvertTo-Json -Compress
