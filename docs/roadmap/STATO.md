# Stato del progetto

> Si aggiorna alla fine di **ogni** sessione, prima della fusione. Una pagina: il dettaglio sta in
> [`PERCORSO.md`](PERCORSO.md) (fasi, decisioni, errori), [`MILESTONE-M1.md`](MILESTONE-M1.md)
> (milestone in corso), [`../COME_SI_LAVORA.md`](../COME_SI_LAVORA.md) (regole), negli ADR e
> nelle issue.

**Ultimo aggiornamento:** 1 gennaio 2027

**1/1, N2–N6 applicate nel motore e nell'app** (solo motore generico; golden master invariato, L1 cambia solo nel testo della
differenza attesa sulle medie del Pettitt). Nella demo reale il verdetto della dose passa da «nessuna finestra» a «solo il test
parziale» (finestra di 24 mesi); gli altri numeri delle demo sono identici.

**31/12, decisioni di metodo del motore generico per delega del proprietario** (ADR-0025, sezione «Decisioni per delega del
proprietario»). Il metodologo, contestato da un secondo metodologo indipendente, ha confermato le sette scelte del 24/12 e quelle del
26–29/12, tranne due lasciate al proprietario (emendamento di ADR-0017; colonne dei controlli nel passo 2, che riaprono la decisione
del 29/11). Corretti due testi che non dicevano ciò che fa il codice (quota del pH: basta il calo; dose: errori AR(1), non HAC); nullo
del test parziale della dose rimisurato con il 45% di mesi mancanti (7.8–8.3%; 11–12% con serie molto persistenti, entro l'errore della misura con il 20%). Nuove, da
applicare in una PR del solo motore e dell'app: verdetto della dose con i casi «solo il test parziale», «segni discordi» e «direzioni
miste»; medie del Pettitt dichiarate nell'uscita; riga del tasso nullo del passo 3 che dice quando il tasso non è misurato; mappa che
si apre sul mondo; attribuzione Copernicus Marine con il DOI di ogni prodotto. Decisa ma sospesa: l'imputazione non riempie oltre la
prima e l'ultima misura (la pipeline di Livorno riempie 2003-01, prima della prima misura, e cambierebbe ciò che L1 afferma).

**30–31/12, Livorno nel motore: i primi due passi, senza decisioni e senza numeri cambiati.** Fuse dopo una rilettura indipendente, sabotaggi visti fallire e CI verde; golden master invariato. Difetti minori dell'app di sviluppo (#115: etichetta «Test response (synthetic)» nella demo reale, CO₂ «surface (no depth axis)», «—» nelle celle vuote, data prima/dopo per regola in entrambe le demo, colonna «passes» al passo 3, numeri non finiti rifiutati nello studio, `ccsu-dashboard` corretto, chiude #61; minimo di Streamlit 1.52), verificata sull'app pubblicata dopo il riavvio del proprietario. L0 (#116): `examples/livorno_paracentrotus/study_engine.yaml`, lo studio di Livorno nel formato del motore accanto a quello della pipeline, che resta; `scripts/prepare_livorno_engine_inputs.py` prepara gli ingressi da `data/`; sulla fixture girano 14 analisi, spente speciazione (acqua delle prove non dichiarata), forecast (non chiesto) e DLNM (senza R), e le parti che chiedono una risposta continua (la serie misurata più lunga è di 10 mesi). L1 (#117): test di equivalenza fra pipeline e motore, marcato `golden`, solo dove il confronto del 30/12 (fuori da git) li ha trovati uguali (punto di svolta, controllo negativo, Pettitt, prima/dopo e scomposizione della risposta e delle variabili, stazionarietà di O₂, pH e salinità), contro la pipeline della stessa sessione e contro i file congelati del golden master; le altre differenze sono elencate con la causa, senza fissarne i numeri. Il resto del percorso (aggiornamento unico del golden master, M1.9) aspetta le decisioni del proprietario elencate sotto.

**26–29/12, copertura mondiale, due demo senza credenziali, revisione dell'esperienza d'uso.** Fuse, ognuna dopo una rilettura
indipendente, sabotaggi visti fallire, CI verde e golden master invariato (nessun numero di Livorno cambiato); le decisioni di metodo,
delegate dal proprietario («decidi tramite subagenti»), sono del metodologo e tutte **PROVVISORIE**, solo per il motore generico.
Copertura mondiale con i prodotti globali Copernicus fuori dal Mediterraneo e riquadro di almeno mezza cella (#103, ADR-0026); demo
con dati sintetici (#104); «Advanced options» del passo 2, colonne di controllo comprese (#105); echi della CCF segnati con il
parziale di Spearman e α che guida il riquadro del passo 3 e il verdetto della serie di prova (#107); anno delle ondate che parte a
luglio se il mese più caldo della climatologia cade fra novembre e aprile (#106); punto di svolta annuale significativo solo dopo
Bonferroni sulle due metriche (#111); demo con l'ambiente reale di Livorno, copia confezionata con provenienza e problemi noti legati
all'impronta dei file (#108); risultato prima di tutto, riquadri di sintesi che coincidono per costruzione con i pannelli (#109);
grafici e tabelle con colori, unità e p coerenti (#110); demo e CSV (#113): la serie di prova con i buchi di un monitoraggio reale o
con ogni mese misurato e senza imputazione, data prima/dopo «per illustrazione» nella demo reale, formati del CSV proposti solo
quando non ambigui (emendamento **provvisorio** di ADR-0017, che il proprietario aveva confermato: va riconfermato), riga dei limiti
del passo 3 con il tasso nullo misurato più vicino all'autocorrelazione della corsa (6–8% su una serie come Livorno, 12–14% sulla
temperatura della demo); primo ingresso e tutorial (#112): un solo pulsante principale «Try it now» che porta alla demo reale senza account, suggerimento della guida sopra il pulsante d'azione di ogni passo, illustrazione di un risultato marcata come tale, schema leggibile a 400 px, definizioni del glossario al passaggio del mouse, mappa che si apre sul Mar Ionio a scala regionale con l'avviso di controllare che il punto sia in mare. «About 1 minute» non è ancora misurato su Streamlit Cloud (MA.5). Dopo: Livorno nel motore (sopra, 30–31/12).

**24–26/12, le sedici analisi sono nel motore generico.** Fuse, ognuna dopo una rilettura indipendente, sabotaggi visti fallire
e golden master invariato: mappa del passo 1 (#93), contratto del motore e pagina a sezioni (#94), F2 descrittive (#95), F4 eventi e
anni (#97), F5 dose e chimica (#98), F3 rotture (#99), F6 DLNM e forecast (#100), pagina iniziale, glossario e esempio guidato
(#101), F1 ritardi mensili (#96). Le riletture hanno trovato e fatto correggere nulli mal calibrati, ora misurati con simulazioni
(SEA 72%→0%, dose 24%→5.8%, DLNM 52–70%→6–8%; Pettitt solo descrittivo). Il forecast è spento di norma. Le scelte di metodo
restano **PROVVISORIE** in ADR-0025. App di sviluppo riavviata dal proprietario il 25/12: serve il codice nuovo (Streamlit Cloud
non l'aveva ridistribuito da solo, perché i moduli dell'app restano in memoria fino al riavvio del processo). **26/12, decisione del
proprietario:** l'app generica deve coprire tutto il mondo, non solo il Mediterraneo (rivede D1): prodotti globali Copernicus fuori
dal Mediterraneo, quelli di oggi dentro.

**24/12, nuovo obiettivo (decisioni del proprietario, ADR-0025).** L'app generica diventa completa come quella del caso dei ricci:
tutte le sedici analisi nel motore, comprese dose termica, controllo negativo, forecast e DLNM (rivede ADR-0023), con le scelte del
caso dichiarate nello studio o ricavate dai dati; fuori i test esplorativi della sola dashboard del caso; Livorno nel motore **dopo
tutto il resto**; mappa per scegliere il sito (`folium`, `streamlit-folium` approvate); app attraente e facile per un biologo, con
presentazione e tutorial. Le scelte di metodo sono del metodologo (`M1-9-METODO.md`) e **PROVVISORIE**, sette da confermare
(ADR-0025). Prima PR: il contratto del motore, le regole comuni, la stazionarietà e la pagina dei risultati a sezioni. Poi una PR per
famiglia (F1 ritardi mensili, F2 descrittive, F3 rotture, F4 eventi e anni, F5 dose e chimica, F6 DLNM e forecast) e una per
l'esperienza d'uso. Il job del 5/12 ha aggiornato i dati senza intoppi (SST dal 2003 a ottobre 2026).

**28/11, sera.** Corretto il workflow di verifica prima del lancio (pubblica i file solo dopo il controllo sulle credenziali) e
aggiunto al suo rapporto ciò che manca alle due issue sui dati: [#84](https://github.com/scatenag/climate_change_on_sea_urchins/issues/84)
(due medie diverse da 2026-02) e [#85](https://github.com/scatenag/climate_change_on_sea_urchins/issues/85) (valori diversi dal
prodotto di oggi da 2023-06). Dopo l'esecuzione del proprietario le issue si completano con quei numeri, e con la nota che 2026-09 di
O₂, pH e CO₂ viene dal prodotto analysis-forecast. Il dataset analysis-forecast `202511` usato come ripiego dal job risulta, nei log
del 5/11, in ritiro il 12/1/2027. La correzione è in `main` (#86): il proprietario può lanciare la verifica. Anche `verify_slice.yml` e `download_sst_product.yml`
pubblicano ora solo dopo lo stesso controllo (`scripts/publish_check.py`). `download_sst_product.yml` parte solo a mano (nessuno
schedule; una esecuzione, 23/10, artefatto scaduto). Nelle sei esecuzioni passate dei due script di verifica il controllo di allora
(credenziali così come sono; quello della fetta solo sui file .txt, .md, .json, .yaml, .csv) risulta superato; i loro artefatti sono ancora scaricabili fino a gennaio 2027.
**Decisioni del proprietario del 28 e 29/11, registrate.** Fuori dal motore generico: dose termica, controllo negativo, forecast e
DLNM (che resta nella pipeline di Livorno); entrano le altre dodici. La speciazione del rame si esegue solo alle condizioni di
MILESTONE-M1 §6, e per Livorno il campo «prove in acqua naturale del sito» resta non dichiarato finché i coautori non rispondono. La
domanda sui controlli negativi esce dal piano dell'app. «App di Livorno» è l'app del lavoro (ADR-0023). I due difetti sui dati (#84,
#85) si correggono in M1.9, nell'aggiornamento unico del golden master (ADR-0019). **Baseline delle ondate fissa** (ADR-0024): gli
anni di Livorno li decide il proprietario in M1.9, con un criterio fissato prima di guardare i risultati e senza scegliere la
configurazione con più test significativi; si riportano sempre entrambe le baseline, 2003–2012 e 1991–2020 (confermate il 29/11).
Il criterio è scritto in ADR-0024 (formulazione **provvisoria**) con argomenti indipendenti dai risultati, che erano già noti: almeno
30 anni e, fra i trentenni, le normali standard dell'OMM, quindi 1991–2020. Gli anni restano da decidere in M1.9. Il confronto del 28/11 è fuori da git in
`drafts/baseline-fissa-mobile-2026-11-28/DOSSIER.md`.
**Scadenza 12/1/2027 (#88):** Copernicus ritira l'analysis-forecast `202511`; dopo, l'aggiornamento mensile deve usare la versione
successiva (proprietario). Per salinità, O₂, pH e CO₂ il successore ha lo stesso identificativo (che il toolbox lo scelga da sé è
letto dal codice, non provato); per la temperatura ne ha uno nuovo, che script di aggiornamento e catalogo non usano. Se una variabile
non arriva e un'altra sì, il mese è scritto con la cella vuota e non viene più richiesto (per la temperatura `load_data` la riempie
con la media mensile della SST). Il primo job dopo il ritiro è quello del 5/2/2027.

## Dove siamo

**V2 · Il caso diventa configurazione**, con la **milestone M1 · Lo strumento generico da capo a
fondo**: un'app generica, un percorso per i propri dati, una demo registrata. Il lavoro sulle
finestre di V2.2 è parcheggiato (sotto).
Definizione fissata dal proprietario; decisioni D1–D9 approvate il 2/10; piano riordinato come
fetta verticale (riga di comando prima, interfaccia dopo), approvato con la fusione di
`MILESTONE-M1.md`. Nessuna scadenza. M1.1 (formato 2 e catalogo con la sola SST) approvata dal proprietario; M1.2 (download della SST) verificata sul servizio vero e in fusione.

## Stato attuale

- **`main`**: CI verde; golden master su 65 file di `results/livorno-paracentrotus/`.
- **Due app pubbliche.** Sviluppo, da `main`: <https://climate-response-explorer.streamlit.app>.
  Lavoro, da `paper/mpb-2026`: <https://climate-change-on-sea-urchins.streamlit.app>.
- **`paper/mpb-2026`**: testa `9c51732` (aggiornamento automatico dei dati del 5/12, codice del branch invariato a `96823f7`); prima `88af03a` (8/10): `d090d1d` porta la correzione della data di fine della
  SST della #44 con il suo test (richiesta esplicita del proprietario, ADR-0009; suite del branch 132
  test verdi), e il job con `force_rebuild` e Copernicus attivo (run 37773760510, verde) ha scaricato
  la SST di luglio e agosto 2026 (62 giorni) e ricalcolato `results/` e figure. Sopra: v1.5.0 più µg/L,
  testi dai valori, titoli delle figure, `renv.lock`, versioni bloccate, correzioni #33/#34/#35.
  **Verifiche dell'8/10.** I file di `results/` committati dal job coincidono con una misura
  indipendente in locale (stessi dati) entro il rumore già noto: parti ARIMA (Ljung-Box fino a 6e-6) e
  forecast (3.4e-7 µg/L); i dati `sst_daily` e `mhw_*` sono identici byte per byte. L'app pubblicata
  ricalcola dal vivo correlazioni (scarto 0.0), CCF sulle differenze prime (0.0) e forecast (al più
  8.8e-7 µg/L, copia del forecast nel dashboard, #39) identici ai file del job.
  **Effetto della SST nuova sui risultati mostrati.** Entra un evento MHW (7/7–31/8, severo, 56
  giorni); il 2026 annuale passa da 1 evento/34 giorni a 2/93 (resta contato come anno intero).
  Nessuna correlazione e nessun p<0.05 della CCF grezza cambia significatività; nella CCF sulle
  differenze prime O2 e salinità al lag 0 passano da p 0.050 a 0.040 (3→5 test sotto 0.05 su 78).
  Dose termica: la finestra a 36 mesi supera Bonferroni nel test sui ranghi (0.059→0.037, non nel
  parziale), quella a 24 mesi si rafforza (0.0081→0.0032). Forecast finale dello scenario peggiore
  12.7→11.8 µg/L; pre/post delle MHW +167%→+180% per l'intensità. DLNM (R): i profili cumulativi
  cambiano di meno di 0.25 e i ritardi con IC95% che esclude 0 restano 4 (il riempimento a 0 delle
  metriche MHW è ancora nello script, #38). Il confronto A/B è in `drafts/`, fuori da git.
- **Job.** `update_ec50.yml` (EC50 ogni giorno, Copernicus il 5 del mese) spinge su `main`;
  `update_paper_branch.yml` spinge su `paper/mpb-2026` e ha l'input `force_rebuild`; `tests.yml`
  gira anche dopo ogni aggiornamento e apre una issue se fallisce; `validate_data.yml` ogni giorno.
  **5/11:** il job `update` di `update_paper_branch.yml` è fallito (#72, chiusa) perché `ubuntu-latest` è
  passato a Ubuntu 26.04 (gcc 15) e i pacchetti R congelati non compilavano; ora è fissato a
  `ubuntu-24.04` (#73, richiesta esplicita del proprietario, ADR-0009). Rilancio manuale con
  `force_rebuild` (run 42112070763) verde, `paper/mpb-2026` ricalcolato (`f8dc91e`, codice del branch
  invariato a `96823f7`), app del lavoro controllata dal proprietario. `update_ec50.yml` è ancora su
  `ubuntu-latest` (#74).
- **Protezione.** `main`: due ruleset attivi. Il primo (24362986, anche per
  `sartori-2023-supplement`): niente cancellazione né force push. Il secondo (24719143, attivato l'8/10):
  PR obbligatoria con 0 approvazioni e controllo `test` obbligatorio (non «aggiornato a main»); unica
  eccezione le deploy key (`DeployKey`, sempre), nessuna per persone o amministratori. Il segreto
  `UPDATE_EC50_DEPLOY_KEY` sta solo nell'environment `auto-update-main` (limitato a `main`,
  dichiarato solo da `update_ec50.yml`); il token di quel job è in sola lettura. Il ruleset è stato
  attivato dopo il primo push reale con la chiave: l'aggiornamento Copernicus del 5/10 ha spinto
  `43f35dd..170ce7a` via SSH. Con il ruleset attivo il job ha poi spinto su `main` il 5/11 (`b83052c`) e il 5/12
  (`32ccaa2`): la deploy key passa il ruleset. `paper/mpb-2026`: protezione classica, niente cancellazione
  né force push. I branch delle PR fuse si cancellano da soli.
- **Branch**: `main`, `paper/mpb-2026`, `sartori-2023-supplement` (riferimento del lavoro del
  2023, tag `v0.1.0-sartori-2023`).

## Lavoro parcheggiato

| Elemento | Stato in cui resta | Per riprenderlo |
|---|---|---|
| Finestre temporali nei moduli non migrati (5b-2, 5b-3, 5b-4) | Infrastruttura e quattro moduli fatti (#25). Gli altri non dichiarano `SUPPORTS_WINDOW` e per una finestra non girano: `window.json` li registra come non eseguiti, mai con la finestra ignorata | 5b-2 `timeseries`, `correlations` (partire da `compute_matrices`, #35), `cu_speciation`, `negative_control`; 5b-3 `mhw_analysis`, `mhw_robustness`, `mhw_lag_extra`; 5b-4 `mhw_lag_annual` (regola degli anni completi: per Livorno 2004–2025) e `regime_shift`. Proporre di marcare l'anno parziale in `mhw_detection`. Regola (a)/(b)/(c) in `tests/test_windows.py` |
| Prewhitening ARIMA | Confrontato solo nella struttura; braccio ARIMA di `mhw_severe_intensity` non applicabile; diagnosi nella #9 | V3.1: procedura deterministica, con un ADR |
| Valori di §3.6 e tag `v1.5.1` | In attesa dei valori di §3.6 del manoscritto finale | Spostare in `test_paper_values.py` il confronto pre/post alla data pubblicata di `negative_control`; tag `v1.5.1`; se §3.6 usa il dato corretto della prova 224, rilascio con dati corretti e DOI nuovo nelle bozze |
| `paper/mpb-2026` | Riceve solo dati nuovi e correzioni di affermazioni false | Su richiesta esplicita: prima su `main`, poi sul branch in un commit a sé, `force_rebuild`, verifica dell'app (ADR-0009). La data di fine della SST (#45) è già sul branch (8/10). Altri candidati: copia del forecast (#39), riempimento a 0 nel DLNM (#38), `update_ec50.yml` di v1.5.0 rimasto sul branch |
| Logo dell'app di sviluppo (#32) | In attesa del parere del proprietario | — |

## Da fare

- Confrontare la formula dell'attribuzione Copernicus Marine con il testo della licenza, quando lo si può aprire (ADR-0025, N6).
- Misurare il nullo di una regressione con errori CAR(1) per la dose con serie molto persistenti (φ 0.8), candidata a sostituire il
  GLSAR (ADR-0025, voce 7).
- Dopo la prossima rielaborazione dei dati, riverificare che l'app del lavoro coincida con i file del
  job con lo stesso controllo (CSV di correlazioni, CCF e forecast calcolati dal vivo).

## In attesa del proprietario

- Scelte di metodo del motore decise il 31/12 per delega (ADR-0025). Restano al proprietario: l'emendamento di ADR-0017 (formati del CSV proposti quando non
  ambigui, #113; ADR-0017 era confermata dal proprietario il 21/10) e le colonne dei controlli negativi nelle opzioni avanzate del
  passo 2 (#105; riapre la decisione del 29/11; raccomandazione: confermarle). Sospesa per il proprietario l'applicazione di N1
  (l'imputazione non riempie oltre la prima e l'ultima misura), perché cambia l'equivalenza di Livorno nel motore (L1). Domande aperte
  dalla rilettura: riempimento con i valori di un solo lato dentro un buco lungo; periodo d'analisi quando la baseline precede la
  risposta.
- `verify_download.yml` con i casi fuori dal Mediterraneo (#103): lo lancia il proprietario, come gli altri.
- Il DLNM richiede R con `dlnm` (R ≥ 4.4): sull'app pubblicata, se R manca, l'analisi risulta spenta con il motivo (`analyses.py`); se
  installarlo su Streamlit Cloud è una scelta del proprietario.
- Lancio della verifica sul servizio vero (`verify_download.yml`, da `main`); poi completamento delle issue #84 e #85.
- Domanda ai coautori sull'acqua delle prove di Livorno (la fa il proprietario).
- M1.9: gli anni di riferimento di Livorno, e conferma della formulazione del criterio (ADR-0024: indica 1991–2020).
- #88, prima del 12/1/2027: la correzione dell'identificativo della temperatura, che cosa portare sul branch del lavoro, e se lo
  script debba fallire invece di scrivere una cella vuota.
- M1.15: se «Livorno ricostruito» valga per le sole analisi generiche.
- Livorno nel motore, dopo L0 e L1: l'ambito dell'unico aggiornamento del golden master (solo Hobday, coppie reali e #84/#85, oppure anche i metodi provvisori del motore, e che cosa resta nella pipeline). Difetti trovati dal confronto del 30/12: decisi il 31/12 per delega (ADR-0025, N1–N3); il verdetto della dose e le medie del Pettitt si correggono nel motore; il riempimento oltre la prima misura aspetta il proprietario (sopra). La pipeline di Livorno tiene la sua convenzione del Pettitt (`[:k]`, esclude il valore della rottura dalla media «prima»), che può cambiare solo con l'aggiornamento del golden master, se il proprietario lo vuole.
- I sei artefatti delle verifiche passate: li controlla lui; si cancellano dopo il suo esito.
- MA.5, prova a mano sull'app di sviluppo.
- Parte sulla seconda scheda del foglio in `note-dati-sorgente.md`: fuori finché non è chiarito
  se si può descrivere.

## Issue aperte

#9 prewhitening (V3.1) · #38 riempimento a 0 nel DLNM · #39 copia del forecast nel dashboard · #40
unità del CO₂ in `fetch_copernicus.py` · #84 media dello script di aggiornamento · #85 valori da 2023-06 diversi dal
prodotto di oggi (entrambe da correggere in M1.9) · #88 ritiro dell'analysis-forecast il 12/1/2027 · #41 interpolazione dei buchi della SST · #42 rimandi a
documenti non versionati · #43 percorsi risolti all'import negli script · #74 `update_ec50.yml` su `ubuntu-latest` (tutte, tranne la #9, difetti
noti che non bloccano M1). Chiuse l'8/10: #23 (esercitazione) e #45 (data di fine della SST, corretta
su `main` con la #44 e sul branch del lavoro). Difetti noti non ancora in una issue (31/12, dalla rilettura delle decisioni): nessun controllo lega il numero di estrazioni di bootstrap e surrogati ad α (con 199 spostamenti del DLNM nessun p scende sotto 0.005); la quota del pH esplode quando il calo è vicino a 0. Difetti noti non ancora in una issue (28/11): i riquadri «Environment shifts» e «Years between breaks» della dashboard mostrano anno e distanza anche quando il verdetto li dice non significativi. L'identificativo di ripiego di `fetch_copernicus_daily.py` (`…phy-temp_anfc…`), segnalato in passato come inesistente, è quello
del prodotto `202611` pubblicato il 24/11 (#88).

## Prossimo passo

**App minima (MA.1–MA.5), MA.1–MA.4 fuse (16–20/10).** MA.1 (#60), MA.2 (#62, passo 1 con download; verificato in produzione con il toolbox vero), MA.3 (#63, passo 2: CSV guidato o serie di prova), MA.4 (#64, passo 3: `ccsu-run-study` in un processo separato che riceve solo file, avanzamento, risultato, verdetto; ADR-0018), ciascuna dopo una rilettura indipendente. **Resta MA.5, del proprietario**: prova a mano sull'app di sviluppo pubblicata con le sue credenziali su coordinate mai usate, serie di prova, tempi sul servizio (download, analisi, memoria), e il widget vero di caricamento del CSV (`streamlit.testing` non lo esercita). Confermati dal proprietario il 21/10: ADR-0016 (baseline minima di 10 anni, campo «primo anno delle misure») e ADR-0017 (solo risoluzione mensile, nessuna imputazione nel passo 2). Resta provvisoria l'ADR-0018 (al più 2 analisi contemporanee, timeout di 10 minuti, aggiornamento ogni 2 s) fino alle misure di MA.5.
**Soglia delle ondate di calore (21/10).** Passo 2: avviso (non rifiuto) per valori che sembrano codici di «mancante», zeri e ripetizioni (#66, ADR-0017). Il motore generico (costruttore, app, `ccsu-run-study`) usa una climatologia fedele a Hobday et al. (2016): percentile e media sui valori entro ±5 giorni, lisciatura a 31 giorni, eventi da 5 giorni uniti entro 2 (#67, ADR-0019), verificata contro `marineHeatWaves.py` su soglia ed eventi. **La pipeline di Livorno non è cambiata** (`mhw_detection.py`, golden master). Misura sulla stessa SST e baseline 2003–2012, fuori da git in `drafts/misura-soglia-hobday-2026-10-21/DOSSIER.md`: soglia del codice più bassa di 0.217 °C in media; giorni della baseline sopra soglia 13.0% contro 9.7%; eventi 109 contro 78; giorni di ondata 2835 contro 1837; Severe+Extreme 17 contro 1; con il catalogo di riferimento la Tabella S3 ha 79–85 test e nessuno supera BH o Bonferroni in nessuna delle 360 combinazioni di ordini. Il manoscritto dichiara «11-day window» (la finestra di raccolta di Hobday), che il codice di Livorno non usa. Il prodotto SST comincia nel 1987-01-01, non nel 2003. **Deciso il 23/10 (ADR-0019, MILESTONE-M1 §M1.9):** Livorno passa a Hobday in M1.9 insieme alle coppie reali della CCF, con un solo aggiornamento del golden master approvato sui numeri; branch del lavoro e manoscritto cambiano insieme, con la revisione; nessun avviso a runtime per il residuo stagionale.
**Dossier della revisione (23/10).** Workflow manuale `download_sst_product.yml` (#70; solo `workflow_dispatch`, segreti del repository in un solo passo, artefatto senza commit) che scarica la SST giornaliera di Livorno dal primo giorno del prodotto (1987-01-01 → 2026-09-30, 14518 giorni, nessun buco; la serie non è nel repository). Con quella serie, sulla fixture congelata della risposta: tre configurazioni (pipeline attuale con baseline 2003–2012; Hobday 2003–2012; Hobday 1991–2020), Tabella S3 con le correzioni sull'insieme e l'intervallo sugli ordini ARIMA, e l'inventario di ogni frase, cifra, figura e tabella del manoscritto sottomesso che dipende dal catalogo delle ondate, con il valore nelle tre configurazioni. Esito in breve: con Hobday e baseline 2003–2012 nessun test supera la correzione in nessuna delle 360 combinazioni di ordini; con 1991–2020 la riga delle ondate severe (2 eventi severi in 2 mesi) ha test sopra BH, con segno opposto a C1, e senza quel braccio nessuno; il cambiamento d'anno delle ondate passa dal 2014 al 2022; i 10 test sulla dose a 24 °C sono identici byte per byte nelle tre configurazioni. Dossier in `drafts/revisione-hobday-2026-10-23/DOSSIER.md` (fuori da git); nessun codice, risultato o file di Livorno è stato toccato. **M1.7 (20/11, #76, ADR-0020):** registro `analyses.py` di ciò che serve a ognuna delle 15 analisi della pipeline, alla CCF generica e al DLNM; `ccsu-run-study` scrive `analyses.json` (`runs` / `pending` / `not_applicable` con i motivi) e la pagina dei risultati mostra la tabella delle altre analisi; un'analisi spenta non scrive nessun file. Requisiti trovati con 150 prove (un elemento alla volta tolto dalla fixture) e legati ai sorgenti e ai 65 file del golden master da test; **provvisoria** nei contenuti (ADR-0020: i requisiti sono quelli delle implementazioni di oggi, M1.9 li rivede per analisi). Scarto dalla riga di M1.7: i mesi minimi solo dove un modulo si ferma (`timeseries`, 221 mesi). **M1.8, il pH (20/11, #77, ADR-0021):** voce `ph_monthly` uguale a ciò che scarica `scripts/fetch_copernicus.py`, download mensile (`fetch_monthly`, `ccsu-download-sst --variable`), il dataset e `ccsu-run-study` portano la variabile, il passo 1 dell'app la sceglie e la scarica con la SST, la pagina dei risultati la dice. **In attesa: la prova sul servizio vero** (`verify_download.yml`, lanciata dal proprietario); **provvisoria** la scelta di non scaricare la coda analysis-forecast. **Salinità (20/11, #78):** stessa forma del pH (dominio fisico), un caso in più nella verifica. **O₂ (20/11, #79):** stessa forma, dominio biogeochimico. **CO₂ (20/11, #80):** conversione Pa → µatm nominata nel catalogo e uguale a `config.CO2_PA_TO_UATM`; il prodotto non ha l'asse della profondità (ADR-0021 dice con quale toolbox la richiesta è già passata). Con essa le variabili mensili di Livorno sono tutte nel catalogo. **Verifica in due intervalli (28/11, decisione del proprietario):** ogni variabile mensile si confronta con `data/env_copernicus.csv` fino a 2023-05 con soglia 1e-3 e da 2023-06 con soglia larga **provvisoria** (la variazione mese-mese più grande del file), perché da giugno 2023 il file e il prodotto di oggi differiscono (misura del proprietario del 27/11, ADR-0021; indagine sulla causa riferita al proprietario, dati non toccati). **Temperatura (28/11, decisione del proprietario, ADR-0022):** `temperature_monthly` (0–10 m) in catalogo accanto alla SST, che resta per Hobday; nel motore generico sta nel dataset e nessuna analisi la legge (**provvisorio**, detto dall'app); `study.yaml` di Livorno dichiara `temperature_covariate` (la serie mensile 0–10 m, come oggi; il formato accetta solo ciò che il codice fa). La scelta non cambia: prima va mostrata la tabella delle analisi i cui numeri cambierebbero. Prossimo: M1.9. **Deciso il 27/11 (ADR-0023):** nel motore generico entrano solo le analisi che non dipendono da Livorno, le altre restano nell'app di Livorno; il passaggio a Hobday resta in M1.9. **Completata il 28 e 29/11:** fuori dose termica, controllo negativo, forecast e DLNM, dodici dentro; «app di Livorno» è l'app del lavoro. Baseline: ADR-0014; fissa per le metriche delle ondate: ADR-0024.
**M1.14, sito su mappa (24/12):** al passo 1 dei propri dati un clic sulla mappa (`folium`, `streamlit-folium`, dipendenze approvate dal proprietario) riempie latitudine e longitudine, che restano correggibili; la mappa mostra il dominio del prodotto, il punto e il riquadro mediato. Resta, di M1.14, la parte degli eventi in dettaglio.
