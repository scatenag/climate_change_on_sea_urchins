# 0025 — L'app generica completa come quella del caso, e il contratto del motore

**Decisioni del proprietario del 24/12/2026.** Rivede ADR-0023 per le quattro analisi che restavano fuori dal motore. Il contratto
tecnico del motore (sotto, «Come») è una scelta di realizzazione, **PROVVISORIA** come ogni scelta di metodo che le singole PR
faranno per generalizzare le analisi: si segnano nelle PR e in questo ADR, e il proprietario le conferma dopo.

## Contesto

Il proprietario ha provato l'app generica con dati sintetici: funziona, ma mostra solo la correlazione ritardata. L'obiettivo
diventa un'app generica completa come quella del caso dei ricci, con tutti i grafici e le analisi disponibili, facile da usare per
un biologo (presentazione, tutorial, grafica curata), e la scelta del sito con un clic sulla mappa.

## Decisioni del 24/12

- **Tutte le analisi nel motore generico.** Entrano le dodici di ADR-0023 e anche le quattro che ne restavano fuori: dose termica,
  controllo negativo, forecast e DLNM. Ciascuna con le scelte che oggi il codice fissa per Livorno rese **dichiarate nello studio**
  (con un valore predefinito documentato), **ricavate dai dati**, o con l'analisi **spenta con il motivo** quando i dati non la
  reggono. Le scelte le propone un sottoagente metodologo e sono PROVVISORIE fino alla conferma del proprietario. Il DLNM richiede R
  sul server dell'app: si fa per ultimo.
- **Fuori i test esplorativi della sola dashboard del caso** (ritardo fisso di 2 mesi, terzili dose-risposta, correlazioni
  stagionali, estate→autunno: `compute_mhw_deep`). Restano nell'app del lavoro; la decisione A del 2/10 (MILESTONE-M1 §7) vale.
- **Livorno in coda.** Il passaggio di Livorno nel motore (Hobday, coppie reali, #84 e #85, l'aggiornamento unico del golden
  master approvato sui numeri, ADR-0019 e ADR-0024) si fa dopo tutto il resto. Fino ad allora la pipeline di Livorno resta com'è,
  e ogni PR del motore ha deriva zero sul golden master: le funzioni comuni non cambiano i numeri di Livorno.
- **Mappa.** Dipendenze nuove approvate: `folium` e `streamlit-folium` (M1.14).
- **L'app deve essere attraente e facile per un biologo**: grafica curata e coerente, spiegazioni in linguaggio semplice,
  presentazione e tutorial. Un passo dedicato all'esperienza d'uso chiude il lavoro; ogni pannello nasce già con lo stile comune.

## Come (contratto del motore, PROVVISORIO)

- **Che cosa riceve un'analisi.** `study_frames.frames_from_dataset` dà le stesse colonne di `common.load_data` dal dataset dello
  studio: la tabella mensile (temperatura, variabili del catalogo, risposta, marca dei mesi riempiti, metriche mensili delle ondate),
  i soli mesi misurati, il catalogo delle ondate, le tabelle mensile e annuale, la SST giornaliera. Due differenze volute dal
  caricatore di Livorno: la risposta si riempie solo come lo studio dichiara, e le metriche di un mese senza temperatura restano
  mancanti, mai 0. La temperatura 0–10 m resta nel dataset e fuori dalle variabili analizzate (ADR-0022).
- **Un'analisi del motore** è una funzione `run_in_study(run)` del suo modulo, elencata in `run_study.RUNNERS`: scrive i propri file
  (solo quelli che il registro le attribuisce) e restituisce i file, i test eseguiti e le note. Se i dati dello studio non la
  reggono solleva `AnalysisNotApplicable` con il motivo. La funzione di Livorno (`run`) resta e i numeri di Livorno non cambiano.
- **Stati.** Oltre a `runs`, `pending` e `not_applicable` (ADR-0020), il comando scrive `failed` con l'errore quando un'analisi
  fallisce: le altre continuano, i file di quella fallita si tolgono, la pagina lo mostra accanto all'analisi. Ogni analisi ha il suo
  passo nel file di avanzamento. I file di un'esecuzione precedente di ogni analisi si tolgono a ogni avvio.
- **Pannelli.** Un modulo per analisi in `panels/`, con la sezione e una funzione che disegna dai file; le sezioni seguono le schede
  della dashboard del caso (Dati, Serie temporali, Ondate di calore, Ondate e risposta, Prima/dopo, Correlazioni, Stazionarietà,
  Cambio di regime, Previsione). Le frasi nascono dai valori; uno stile Plotly comune (`panels/theme.py`).
- **Guardia.** Il controllo statico che nulla sul percorso del comando legga lo stato di Livorno segue anche le funzioni elencate in
  una tabella di modulo (`RUNNERS`, anche annotata o con nomi importati), un test verifica a runtime che ogni esecutore sia sul
  percorso esaminato, e le colonne fisse di Livorno (`ENV_COLS`, `ALL_COLS`, `MHW_COLS`) sono vietate. Il confronto fra due processi
  con studi caricati diversi copre i file di ogni analisi eseguita.
- **Avanzamento.** I passi delle analisi si conoscono solo dopo il dataset: la barra di avanzamento può arretrare di un passo quando
  si aggiungono (accettato). Il passo di un'analisi spenta o fallita è «done»: il suo stato sta in `analyses.json`.
- **Dataset.** Il dataset scrive anche `daily.csv` (SST giornaliera, climatologia e soglia lisciate, giorni di ondata) per il grafico
  giornaliero delle ondate.

## Le scelte di metodo (PROVVISORIE, 24/12)

Le proposte del metodologo, analisi per analisi, sono in [`../roadmap/M1-9-METODO.md`](../roadmap/M1-9-METODO.md): che cosa è del
caso oggi (con i rimandi al codice), la versione generica (campo dichiarato con il suo valore predefinito, regola dai dati, o
analisi spenta), i minimi, i test con la loro correzione, il pannello, i rischi. Le regole comuni (§0.2 di quel documento) valgono
per tutte le famiglie: il verso avverso dichiarato (nessuna analisi assume che più basso sia peggio); niente riempimenti non
dichiarati, con la corsa contigua più lunga di mesi reali dove un metodo vuole una serie continua; test raggruppati in famiglie con
la correzione BH; test descrittivi distinti da quelli inferenziali; stagione calda ricavata dalla climatologia; anni completi, con
0 per un anno completo senza ondate; un solo seme (`analysis.seed`); l'effetto minimo rilevabile accanto a ogni correlazione. Le
regole messe a disposizione da questa PR (`study_frames.py`): verso avverso, corsa contigua (la usa la stazionarietà), anni completi
(li usa il pannello delle ondate; un anno tranquillo fra due con eventi non ha intensità, anche se `to_annual` della pipeline vi scrive
0), effetto minimo rilevabile e seme (`analysis.seed`), che usano le famiglie.

**Stazionarietà nel motore (PROVVISORIA, M1-9-METODO §4).** Ogni serie (variabili, risposta sui soli mesi misurati, le tre metriche
mensili delle ondate) si prova sulla sua corsa più lunga di mesi consecutivi con un valore, con almeno 48 mesi; il periodo usato è
nel file e nella tabella. Una serie costante non si prova; un KPSS che non si calcola dà «incerta» e un test solo; più di metà degli
zeri è detta. Soglia 0.05 come nella pipeline (nessun campo nuovo). Il motore di Livorno (`stationarity.run`) non cambia.

Il proprietario ha detto il 24/12 che le domande tecniche le decidono i sottoagenti; queste sette, che il metodologo indicava come
domande al proprietario, sono adottate come proposte e **da confermare**:

1. **Soglia della dose termica:** se lo studio non ne dichiara una, il massimo della climatologia mensile della baseline (MMM, come
   per i Degree Heating Weeks), detta soglia del sito e non della specie; una soglia dichiarata la sostituisce.
2. **Forecast spento** se lo studio non lo chiede; quando è chiesto, scenari dichiarati dall'utente più persistenza e continuazione
   del trend, con una verifica di abilità. Non riproduce il metodo di Livorno: è un'eccezione dichiarata alla regola «stesse funzioni
   con i parametri di Livorno».
3. **Quota del pH nella speciazione** riportata solo con un calo della risposta (nel verso avverso) e Mann-Whitney p < 0.05.
   *(31/12, per delega del proprietario: il testo qui sopra è quello del 24/12 e resta come storia; non è ciò che fa il codice né ciò
   che dice F5 sotto. Confermata la versione del codice, `cu_speciation.py`: la quota si riporta con un calo nominale > 0, senza
   soglia sul p del Mann-Whitney, che è descrittivo. Vedi «Decisioni per delega del proprietario del 31/12».)*
4. **Prewhitening ARIMA non eseguito** nel motore generico fino a V3.1 (ADR-0000 voce 10, issue #9).
5. **Anni tranquilli a 0** nella tabella annuale, solo nel motore generico (Livorno invariato fino al suo passaggio).
6. **DLNM nel motore** (già deciso il 24/12): gradi di libertà 3×3, ritardo massimo dello studio, spento senza R o senza i
   pacchetti `dlnm` e `mgcv`.
7. Altre scelte nuove, ciascuna nella PR della sua famiglia: nullo stagionale della SEA (dalla revisione della PR #97: uno
   spostamento per anno di picco, entro ±5 anni, bilanciato; misura della dimensione nella sezione F4), abbinamento per mese di calendario, segnali
   precoci con surrogati, errori HAC nella regressione della dose, Sen e Mann-Kendall modificato in `timeseries`, gradi di libertà
   efficaci in `correlations`.
   *(31/12, per delega del proprietario: «errori HAC» è il testo del 24/12, superato dalla PR di F5; il codice usa una regressione
   con errori AR(1), come dice F5 sotto: HAC rifiutava nel 14% dei casi sotto il nullo. Vedi «Decisioni per delega del
   proprietario del 31/12».)*

### Famiglia F3 (changepoint, regime_shift, mhw_annual_changepoint, negative_control)

Scelte **PROVVISORIE** (M1-9-METODO §8, §9, §11, §14), da confermare:

- **Bootstrap del QLR:** `analysis.breaks.bootstrap`, predefinito **999** (Livorno 3000, invariato). Misura: 3000 estrazioni
  costano ~22 s per una serie di 240 valori su questa macchina; 999 riduce a un terzo e la risoluzione del p resta 0.001.
- **Soglia di significatività:** `analysis.alpha` (il campo di F2, predefinito 0.05) in tutte e quattro le analisi, nei file e nei testi.
- **Ordine a parità di data:** `responses[].source.tie_order` (`file_order` predefinito: data, poi riga del file; `none`: la sequenza
  delle singole prove e il QLR dei controlli non si eseguono se ci sono date ripetute, il trend dei controlli usa i ranghi della data).
- **changepoint:** la parte mensile (mesi con una misura reale, accostati come nella pipeline; i mesi senza misura in mezzo sono
  contati e detti nel testo) gira sempre, anche con risposta aggregata; la sequenza delle prove solo per prova. Minimo 30 valori per
  serie, trim 0.15. Il registro non chiede più le singole prove.
- **mhw_annual_changepoint:** un solo intervallo, gli anni completi (`study_frames.complete_years`, anno tranquillo 0); nel composito
  un anno senza eventi non ha intensità massima e la media è sulle altre tre. Minimo 15 anni; Bonferroni su 2 riportato; gli anni
  lasciati fuori (non coperti per intero dalla SST) sono detti nella didascalia. Con `analysis.annual.years` (il campo di F4)
  dichiarato, solo gli anni completi dentro quell'intervallo, detto nel file e nella didascalia. `regime_shift` non lo legge ancora
  (le sue serie annuali restano sugli anni completi).
  **PROVVISORIO** (metodologo, 27/12): il flag `significant` usa il p di Bonferroni sulle due metriche (`p_bonferroni < α`,
  `correction` nel file); il p grezzo resta nel file e nel testo. Il motore dichiara 2 test; le due metriche restano affiancate,
  nessuna principale. La distanza fra le rotture di `regime_shift` legge lo stesso flag.
- **regime_shift:** Pettitt **descrittivo** (R5): non tiene conto dell'autocorrelazione, e la misura della revisione su serie AR(1)
  senza rottura dà falsi positivi al 21% con φ = 0.3, al 39% con φ = 0.5, al 75% con φ = 0.7. Si scrive «la divisione dei ranghi più
  marcata è dopo …, p = … (descrittivo)»; nessun numero grande, nessuna linea di rottura, nessun «significativo»; BH sull'insieme resta
  nel file. Medie prima/dopo con la convenzione della rottura (l'ultimo valore prima del cambiamento sta nella media «prima»: la
  pipeline di Livorno lo esclude, difetto da mettere in una issue). Serie annuali delle ondate sugli anni completi (intensità massima
  solo negli anni con un evento); medie annuali delle variabili solo con 12 mesi. Indice: PC1 delle anomalie destagionalizzate delle
  variabili presenti (≥ 2, ≥ 36 mesi completi), segno fissato dalla correlazione con il tempo, nessun segno «di stress». Segnali
  precoci (Dakos et al. 2012): corsa contigua più lunga di mesi reali (≥ 60), detrend gaussiano, finestra 50%, p da 1000 surrogati
  AR(1) (unilaterale: la salita), seme `analysis.seed`. **Banda del detrend:** quella di `ksmooth(kernel = "normal")` di R usata dal
  pacchetto `earlywarnings` degli autori, 10% della corsa; i quartili del nucleo stanno a ±0.25 × banda, quindi la deviazione standard
  è 0.3706506 × banda, e nessun peso oltre 4 deviazioni standard (`ksmooth.c`). La prima versione della PR usava il 10% come
  deviazione standard, un detrend circa 2.7 volte più liscio. Minimi: 30 mesi reali, 10 anni completi; ogni parte spenta è detta con
  il suo conteggio.
- **Distanza fra le rotture:** non più da Pettitt. La calcola il pannello dai due test che tengono conto dell'autocorrelazione (QLR
  della serie mensile della risposta in `changepoint_response.json`, QLR dei giorni di ondata all'anno in
  `mhw_annual_changepoint.json`), solo se entrambi hanno girato e sono significativi, fra i primi anni del nuovo livello, dicendo
  quale viene prima. Altrimenti la frase dice quale dei due non è significativo.
- **negative_control:** qualsiasi numero di colonne (`control_columns`), valore della prova = media delle colonne presenti; etichetta e
  unità da `control_label`, `control_unit`; contrasto (Mann-Whitney e Levene con la mediana; le altre due varianti accanto) solo alla
  `split_date` dichiarata e con ≥ 8 prove per lato, con `split_date_basis` (R11) nel file e nel testo: se la data è stata stimata dalla
  risposta, il p è detto ottimistico. QLR per ogni trim di `analysis.breaks.negative_control_qlr_trims` (predefinito [0.15]);
  replicati anomali (3 DS) solo con ≥ 3 colonne, sulle prove che le hanno tutte, indicati con la riga del file. Un p che non si può
  calcolare (valori che non variano) è `null` nel file e «non calcolabile» nel testo, mai contato come p < α; un controllo con lo
  stesso valore in ogni prova non ha QLR e non ha verdetto. «Nessun cambiamento» solo con tutti i test calcolati e tutti i p ≥ α,
  accanto all'effetto minimo rilevabile. Minimi: 20 prove, QLR 30.
- **Pannelli:** un numero grande o una linea di rottura solo per una rottura significativa di un test che tiene conto
  dell'autocorrelazione (il difetto noto dei riquadri di Livorno non si ripete); la linea sta all'inizio del primo anno o del primo
  mese del nuovo livello, nella risposta come nelle ondate; nelle tabelle dei valori il posto di una rottura non significativa resta
  vuoto, come nelle frasi; le frasi nascono dai valori.

### Famiglia F5 (thermal_legacy, cu_speciation)

**PROVVISORIE**, da M1-9-METODO §12 e §13, con le condizioni di MILESTONE-M1 §6.

- **Dose termica.** Campo `analysis.thermal_dose`: soglia `climatology_mmm` (MMM: il massimo della climatologia dei mesi della
  baseline dello studio, media delle medie mensili per mese di calendario, il valore di riferimento di NOAA Coral Reef Watch, Liu et
  al. 2003; qui è la soglia stessa, la dose non è la loro Degree Heating Weeks; più `offset_degC`, predefinito 0) oppure `declared`
  (`value_degC` e `source`, testo mostrato su una riga e con ogni carattere di Markdown protetto, mai interpretato, escluso da
  `analyses.json`); finestre [12, 24, 36], **solo anni interi** (multipli di 12, da 12 a 120: una finestra con una parte d'anno porta
  nella dose la stagione della prova); `min_window_coverage` 1.0 (la dose di un mese è mancante se la SST giornaliera non copre la
  quota dei giorni della finestra; con copertura parziale ammessa la somma è riportata alla finestra nominale); scarti di sensibilità
  [−2, −1, 0, 1, 2] °C (lo 0 obbligatorio) a ogni finestra provata, descrittivi (Bonferroni sugli scarti di ogni finestra, non contati
  nei test). **I due test tengono conto dell'autocorrelazione**: Spearman sui residui detrendizzati con il p dal numero effettivo di
  coppie (Pyper & Peterman 1998, `correlations.spearman_effective`), e coefficiente parziale della dose dato il tempo in una
  regressione con errori AR(1) (GLS fattibile, `GLSAR` di statsmodels iterato), entrambi sui mesi misurati in ordine di data
  (approssimati con i mesi mancanti fra le prove). Il ΔR², la collinearità, il VIF e la pendenza OLS del grafico restano descrittivi.
  Misura sul nullo della revisione (risposta AR(1) con φ 0.6 e trend, indipendente dalla SST, 20% dei mesi mancanti, finestra 24
  mesi, soglia al 5%): Spearman ordinario 24%, HAC 14%; numero effettivo 5.8% e GLSAR 7.3% su 1000 studi; con φ 0.8 e finestra 36
  mesi 5.4% e 11.4% su 500 (una AR(1) sulla griglia mensile con i mesi mancanti, SARIMAX, darebbe 8.0% su 300 a un costo dieci volte
  maggiore). Minimi (costanti del codice): 30 mesi misurati in tutto e per finestra con la finestra coperta (sotto: finestra non
  provata, detta); soglia superata in almeno 2 anni del periodo coperto dalle finestre. Test: 2 per finestra provata, Bonferroni e BH
  sulle finestre; «robusta» se entrambi superano Bonferroni con più dose verso il peggio (verso avverso); «significativa nel verso
  opposto» se uno dei due supera Bonferroni con più dose verso il meglio, detto nel riepilogo, nelle note e nel pannello. Verdetto
  con nomi neutri: `robust_in_every_window`, `robust_in_some_windows`, `rank_test_only`, `significant_in_the_opposite_direction`,
  `no_window_significant`. La funzione di Livorno (`run`) usa le stesse funzioni di calcolo della dose e dei suoi test ordinari, con
  24 °C, cinque finestre, normalizzazione nominale, segno −1: i suoi numeri non cambiano.
- **Speciazione del rame.** Campo `responses[].assay_water` (`site_natural_seawater`, `other_natural_seawater`,
  `artificial_seawater`; assente = non dichiarato). Si esegue solo con il rame (registro), `adverse_direction: decrease`, un'unità di
  `CONCENTRATION_UNITS` dopo la normalizzazione (spazi e punti a mezza altezza tolti, µ/μ → u, l → L, «L-1»/«L⁻¹»/«kg-1» → «/L»,
  «/kg»; anche nmol/kg e umol/kg; ppb, ppm, ppt rifiutate come ambigue, con il motivo: non dicono se massa su massa o su volume),
  `assay_water: site_natural_seawater`, almeno 12 mesi misurati con pH, temperatura e salinità per lato della `split_date`, e
  temperatura e salinità di ogni mese dentro l'intervallo delle costanti di Lueker et al. (2000), S 19–43 e T 2–35 °C (fuori:
  `not_applicable` con quanti mesi e gli estremi). **Senza calo non si riporta solo la quota** (MILESTONE-M1 §6, decisione del
  proprietario del 29/11; ADR-0025 decisione 3): la chimica (ΔpH, ione carbonato, fattore del rame libero) e la serie corretta si
  riportano sempre; la quota e il calo che resta dopo la correzione, con i loro p, solo se la media dopo la `split_date` è più bassa
  (calo nominale > 0), senza soglia sul p del Mann-Whitney, che è descrittivo e non decide niente. Test: 3 con il calo (quello del
  calo misurato e i due sulle serie corrette, Bonferroni su 2), 1 senza. Temperatura = media mensile della SST (non lo 0–10 m di
  Livorno); la complessazione organica del rame (DOC) non è modellata, detto nel pannello. Restano costanti del codice: alcalinità
  2600 µmol/kg a S = 38 scalata con la salinità, fattore di letteratura 2.3 per −0.4 pH. I verdetti della dose usano `analysis.alpha`
  (F2); la base della cesura (`split_date_basis`, F2) è scritta nel riepilogo e detta nel pannello.
- **Per Livorno** `assay_water` resta non dichiarato (decisione del proprietario): il motore la darebbe non applicabile; i suoi file
  restano della pipeline.

### Famiglia F2 (timeseries, correlations, period_split)

Scelte PROVVISORIE della PR di famiglia (metodo: M1-9-METODO.md §1–3):

- **Decomposizione** (`analysis.decomposition`, predefinito `additive`): periodo 12, due lati, trend estrapolato ai bordi; ogni serie
  sulla propria corsa contigua più lunga (minimo 24 mesi); la moltiplicativa rifiuta, serie per serie e con il motivo, valori ≤ 0. La
  risposta usa i mesi riempiti solo se lo studio dichiara l'imputazione (detto: quanti). Livorno → `multiplicative` sulle righe complete.
- **Trend:** pendenza di Sen della serie destagionalizzata e Mann-Kendall modificato (Hamed & Rao 1998; ritardi dell'autocorrelazione
  dei ranghi significativi al 5%, costante del metodo), solo sui mesi misurati; per la risposta con buchi la pendenza è per mese reale e
  l'autocorrelazione è quella della sequenza (approssimazione, detto). BH sulle serie. Una serie = un test.
- **PCA:** mesi completi (ogni variabile e la risposta misurata, mai un mese riempito), in ordine di tempo; blocchi di 12 mesi
  completi (non consecutivi quando mancano mesi), ciascuno ricostruito da una PCA addestrata su tutti i mesi completi che lo precedono
  (almeno 60); almeno 5 blocchi: minimo 120 mesi completi e 2 variabili oltre la risposta; 70% della varianza. Livorno → 20 blocchi
  da 11.
- **Approssimazioni dette:** con l'imputazione dichiarata la componente stagionale della risposta è stimata anche sui mesi riempiti
  (il test del trend resta sui mesi misurati); la media mobile a 13 mesi dei grafici si mostra solo sui mesi con un valore.
- **Correlazioni:** trend di ogni serie nel periodo sulla sua corsa contigua (≥ 36 mesi), stesso trend a due lati della scheda delle
  serie (Livorno: a un lato, con interpolazione); metriche delle ondate (picco, giorni) come valori mensili; coppie con ≥ 36 mesi in
  comune; p da gradi di libertà efficaci (Pyper & Peterman 1998, autocorrelazioni di Chelton sui ranghi, somma fino a N/5); sotto 3
  coppie efficaci nessun p. Descrittive: nessuna correzione e nessun segno di significatività nella mappa; la cella
  mostra r, il p corretto sta solo nel passaggio del mouse e nella tabella. Le metriche delle ondate entrano sulla loro corsa contigua
  più lunga, come i trend. Pre-lisciatura della risposta
  (`analysis.correlations.response_presmoothing_months`) assente di norma; Livorno → 12.
- **Prima/dopo:** solo con `split_date`; Mann-Whitney bilaterale (Kruskal non ripetuto), ogni serie sui propri mesi, la risposta sui
  mesi misurati, ≥ 12 per lato; per prova (solo `per_trial`) ≥ 10 per lato, nessun ordine, e detto che il test tratta come
  indipendenti anche le prove dello stesso mese (pseudoreplicazione); BH sulle serie mensili riportato senza
  verdetto; variazione verso il peggioramento con il verso avverso; avviso se un lato non copre i 12 mesi dell'anno;
  `split_date_basis` (stimata dai dati: p ottimistici / esterna / non dichiarato) detto nel testo. Medie delle due metriche delle ondate,
  senza test.
- `analysis.alpha` (predefinito 0.05) entra con questa famiglia (testi e verdetti).

## Conseguenze

MILESTONE-M1 §6: la classificazione di ADR-0023 resta come storia; M1.9 copre ora sedici analisi, per famiglie. Le stime della
milestone non sono rifatte qui. Ogni PR di famiglia aggiunge a questo ADR, o a uno suo, le scelte che fa, marcate PROVVISORIE.

### Famiglia F1 (mhw_analysis, mhw_robustness)

Scelte **PROVVISORIE** (M1-9-METODO §5 e §7); la pipeline di Livorno chiama le stesse funzioni con i suoi valori e non cambia.

- **Metrica e minimi.** Il driver è il picco mensile dell'intensità sopra la soglia (`mhw_peak_intensity`, fisso nel codice e detto
  nella nota). Entrambe le analisi sono spente sotto 5 ondate o con un valore sopra 0 in meno del 10% dei mesi.
- **Ritardi** 0..`analysis.max_lag_months` in tutte le parti (non più 12 fisso).
- **Variabili.** Tutte quelle del dataset tranne la temperatura mensile, esclusa con il motivo (è la media della stessa SST
  giornaliera da cui si rilevano le ondate: la correlazione sarebbe circolare). Nei file le variabili hanno il loro
  identificativo e la risposta è `response`; il nome che si legge lo mette il pannello.
- **Correlazione ritardata.** Livelli: descrittiva, senza correzione. Differenze prime: per la risposta solo fra due mesi
  consecutivi entrambi misurati (come `ccf.csv`); BH dentro ogni variabile e, accanto, BH su tutti i test della tabella
  insieme: la frase in testa al pannello li dice entrambi. Un ritardo sotto 10 coppie, o con una serie costante sulle sue
  coppie, non è provato ed è detto con il motivo; accanto a ogni ritardo l'effetto minimo rilevabile e, per la risposta, r nel
  verso avverso.
- **Conteggio dei test.** Entrambi i riepiloghi scrivono `tests = {declared, performed, not_performed[], families[]}`:
  dichiarati (mhw_analysis: (L+1) + L per serie; batteria: (L+1) + (L+1) + 1), eseguiti, ogni test non eseguito con il motivo, e
  ogni famiglia con correzione, numero e significativi, comprese quelle descrittive (livelli, apprendimento automatico, CCM)
  con 0 test. `analysis.alpha` decide i significativi e i testi.
- **Granger** sulla corsa più lunga di mesi consecutivi con driver e variabile (niente `ffill`), almeno max(3L, 2L+31) mesi; BH
  dentro ogni variabile. **ARDL** sulla corsa più lunga di mesi misurati, almeno 5(L+5) mesi; ritardi della risposta da
  `analysis.mhw_lags.ardl_response_lags` (3); effetto cumulato con intervallo al 95% dalla covarianza HC1; descrittivo.
- **Prewhitening ARIMA non eseguito** (decisione 4), scritto con il motivo nel riepilogo e nelle note.
- **Batteria.** (1) Ondate Severe ed Extreme (categorie di Hobday et al. 2018), almeno 3 eventi in 3 mesi; braccio sulle differenze
  con BH sui ritardi, livelli descrittivi, braccio ARIMA non eseguito. Quasi tutti i mesi non hanno un'ondata severa: un ritardo
  è provato solo con almeno 10 coppie in cui il valore severo cambia (`n_diff_nonzero`, scritto per ritardo; **PROVVISORIO**),
  e l'effetto minimo rilevabile si calcola su quelle coppie; sotto, il ritardo non è provato ed è detto; se nessun ritardo
  arriva al minimo il braccio è spento con il motivo. (2) Stagione calda: `analysis.mhw_lags.warm_season_months`
  o i tre mesi consecutivi più caldi della climatologia della baseline; riferimento il 15 del mese centrale; una stagione con un mese
  senza temperatura è esclusa; BH sui ritardi; n conta anni. (3) Apprendimento automatico: almeno 100 mesi misurati con tutti i
  ritardi; descrittivo, con i blocchi migliorati; ripetizioni della permutation importance `analysis.mhw_lags.ml_permutation_repeats`
  (20, contro 100 di Livorno: era la parte lenta, circa 1 s ciascuna su 20 anni). (4) CCM e (5) wavelet sulla corsa più lunga di mesi
  misurati, almeno 96; E e τ, banda (default 2–8 mesi) e surrogati (default 999) dichiarabili; p della wavelet = (k+1)/(n+1). Sono
  provati solo (1), (2) e (5). L'analisi è spenta solo se nessun braccio può girare. Il JSON dell'apprendimento automatico del
  motore non porta il verdetto `mhw_helps_out_of_sample` (dato dalle sole medie): il pannello lo dice dai blocchi.
- **Limiti noti, detti.** (a) Nella stagione calda il ritardo 0 confronta la risposta del mese centrale con una stagione che
  comprende anche il mese successivo: quella coppia non è tutta precedente alla risposta (detto nel pannello). (b) La
  stagione più calda si sceglie sulle medie mensili della baseline; a parità vince la finestra che comincia prima, e un mese
  senza alcun valore nella baseline non entra nella media della sua finestra. (c) La SST non può avere buchi interni (il
  dataset li rifiuta, #41), quindi una stagione incompleta capita solo ai bordi della serie; è esclusa.
- **Imputazione dichiarata.** Nessuna parte delle due analisi legge i mesi riempiti: con o senza imputazione i file sono
  identici byte per byte (verificato da un test).
- **File del solo motore.** `mhw_analysis_summary.json` e `mhw_robustness_summary.json` dicono che cosa è girato, su quale periodo e
  perché una parte no; non sono fra i file di Livorno, e il registro li dichiara come uscite di un'analisi che il comando esegue.
- **Segno di lettura «probabile eco» sulle differenze prime** (decisione del metodologo del 26/12, **PROVVISORIA**, solo motore
  generico). La differenza prima sparge un ritardo vero sui vicini con segno opposto (le variazioni mese-mese del driver sono
  autocorrelate negativamente: −0,37 per l'anomalia della demo sintetica, scritto in `run.json` come `driver_diff_acf1`). Regola
  (`mhw_analysis.echo_marks`): i ritardi con p corretto < α, per |r| decrescente (a parità il ritardo minore); il primo è tenuto;
  ogni ritardo successivo j è tenuto se la correlazione parziale di Spearman di Δrisposta(t) con Δdriver(t−j), dati i Δdriver(t−s)
  dei ritardi già tenuti (righe con tutti i valori; ranghi, residui OLS su ranghi dei tenuti e intercetta, r di Pearson dei residui;
  p da t con n−2−|tenuti| gradi di libertà), ha p < α non corretto; altrimenti è segnato «probabile eco» del ritardo tenuto più
  vicino (a parità il più forte). Se la parziale non si può calcolare (nessuna riga con tutti i ritardi, gradi di libertà < 1, residuo
  costante) il ritardo è «non verificato» (`echo_check` = «not checked», decisione del revisore del 27/12, **PROVVISORIA**): né
  tenuto né eco, non entra fra i ritardi su cui si condizionano i successivi, e la pagina lo dice invece di mostrarlo come un ✓
  ordinario. I testi dicono «non più significativo una volta tenuto conto del ritardo k», nominano solo i ritardi tenuti più forti
  (quelli su cui la parziale è stata calcolata), e che un ritardo senza segno può essere comunque un'eco o un caso. Non è un test: non cambia p, p corretti, conteggi, né il criterio `recovered` del verdetto. Colonne
  `echo_of`, `echo_check`, `partial_r`, `partial_p`, `partial_n` in `ccf.csv` e in `ccf_results_diff.csv` del motore (per variabile, sulla BH
  dentro la variabile); `alpha`, `echo_rule`, `driver_diff_acf1` nei parametri di `run.json`. Livorno non lo calcola. Misura del
  metodologo, 300 simulazioni per scenario, quota di analisi con un ritardo significativo in più lasciato senza segno: regola
  parziale (adottata) 23% demo-simile, 11% Livorno-simile; regola sull'ACF (scartata) 20% e 16%. Un secondo ritardo vero segnato
  per errore come eco: 0–1% delle analisi con la regola parziale, fino all'8% con quella sull'ACF.
- **α dello studio nel passo 3** (**PROVVISORIO**): `analysis.alpha` decide il primo riquadro dei risultati, il grafico e il verdetto
  della serie di prova (`known_truth.verify` usa quello di `run.json`, 0,05 se manca, e lo scrive nel verdetto). La stazionarietà
  resta a 0,05 convenzionale, indipendente da α, perché il p del KPSS è tabulato solo fra 0,01 e 0,10: lo dice il pannello.

### Famiglia F6 (forecast, dlnm)

Scelte PROVVISORIE, da confermare:

- **Forecast spento** se manca `analysis.forecast`; quando c'è, lo studio dichiara variabili esogene (fra quelle di `environment`,
  non la temperatura 0–10 m di ADR-0022), orizzonte (10 anni di default, al più metà del periodo di addestramento) e scenari come
  variazione per decennio dalla climatologia mensile recente (ultimi anni interi, al più 10), con la loro fonte. La climatologia è il
  livello del **centro** del suo periodo, e gli anni si contano da lì (contarli dalla fine dell'addestramento metteva ogni scenario
  circa 5 anni indietro rispetto al trend; revisione della PR #100). Persistenza e continuazione del trend si aggiungono sempre.
  Nessun valore di Livorno nel codice.
- **Modello del forecast diverso da METODO §15:** costante, due armoniche annuali ed errori AR(1), variabili standardizzate sul periodo
  di addestramento, solo i mesi misurati (i riempiti restano mancanti; il filtro di Kalman li salta). Motivo misurato: con
  SARIMA(1,0,1)(1,0,1,12) un rumore di 1e-12 sulla risposta sposta il coefficiente del pH da 48 a 53 (ottimo instabile); con AR(1) e
  armoniche si sposta di meno dello 0,3% (lo stesso limite nel test) e l'adattamento è migliore. Da confermare dal proprietario.
- **Intervalli del forecast:** l'errore di previsione del modello più l'incertezza dei parametri, da 2000 estrazioni dalla loro
  normale stimata (seme `analysis.seed`; si scartano quelle con |AR| ≥ 1), sommate in varianza; senza tetto, senza l'incertezza
  degli scenari. Prima mancava l'incertezza dei parametri, e gli scenari avevano tutti la stessa ampiezza. Verificati contro il metodo
  delta sulla previsione di statsmodels (entro il 10%).
- **Minimi del forecast:** 72 mesi consecutivi con tutte le esogene fra la prima e l'ultima misura, 48 mesi misurati. Inizio
  dell'addestramento: `training_start`, altrimenti la data di separazione della risposta, altrimenti il primo mese.
- **Abilità:** tre origini annuali, orizzonte di 12 mesi, errore assoluto medio contro le medie mensili della risposta prima
  dell'origine; se non batte le medie, il pannello lo dice come avviso. Usa le variabili osservate, che una proiezione non conosce:
  è un limite superiore dell'abilità della proiezione, e il pannello lo dice. Nessun test d'ipotesi.
- **Non riprodotte** le curve meccanicistiche («Approach B») della scheda di Livorno: la loro forma è fatta di costanti del caso.
- **DLNM:** script R `r/dlnm_study.R` nel pacchetto, che legge solo i file dello studio; base incrociata 3×3 di default
  (`analysis.dlnm.var_df`, `lag_df`), ritardi 0..`max_lag_months`; esposizione a scelta fra intensità di picco (default), giorni e
  intensità cumulata delle ondate (l'anomalia media resta fuori); nessun riempimento a 0 (a differenza di Livorno, #38): un mese senza
  temperatura resta mancante e toglie le righe che lo usano; solo mesi misurati; spline ciclica del mese (k = 6) e anno lineare come
  nello script di Livorno; effetto cumulato all'esposizione media dei mesi con ondata, centrato su 0.
- **Base del DLNM (revisione della PR #100):** sui ritardi una B-spline con intercetta di grado 3, o di grado 2 quando `lag_df` è 3
  (una cubica con intercetta chiede almeno 4 gradi di libertà: prima `dlnm` la allargava a 4 da sé, e il «3×3» era un 3×4 con 12
  coefficienti; lo script di Livorno usa 4×4, senza questo problema). Il 3×3 deciso il 24/12 è ora davvero di 9 colonne, contate da R e controllate; con 3
  gradi di libertà su 13 ritardi la curva dei ritardi è una parabola, che non mette un effetto in un solo ritardo: chi vuole la
  cubica dichiara `lag_df: 4`. Nodi interni dell'esposizione ai quantili dei **valori positivi** (o equispaziati se coincidono),
  estremi 0 e il massimo: con il 70–80% di mesi senza ondata i quantili di tutti i mesi cadevano su 0 e R falliva.
- **Test del DLNM (revisione della PR #100):** il rapporto di verosimiglianza (ML) con e senza la base sulle stesse righe, con p
  **dagli spostamenti circolari nel tempo dell'esposizione** (`analysis.dlnm.surrogates`, 199; seme `analysis.seed`; ogni
  spostamento di più di `max_lag_months` mesi), p = (1 + spostamenti con un rapporto almeno uguale) / (1 + spostamenti). Il chi
  quadro ignora l'autocorrelazione dei residui: nella simulazione del revisore (240 mesi, 15% mancanti, nessun effetto) rifiutava a
  0,05 nel 33–65% dei casi con residui AR(0,3–0,6). Misura con lo spostamento (240 mesi, 15% mancanti, esposizione AR(0,6)
  stagionale, nessun effetto): residui AR(0,5) e 75% di mesi a 0, 60 studi, 99 spostamenti: 8,3% (chi quadro 52%); AR(0,6) e 50% a
  0: 6,7% (chi quadro 70%); il test della suite (AR(0,5), 70% a 0, 30 studi, 49 spostamenti): 2 su 30 (chi quadro 15 su 30).
  Scartata l'alternativa `gamm` con `corCAR1`, che suppone un'autocorrelazione di forma data.
- **Minimi del DLNM:** 120 mesi utilizzabili; 24 mesi con esposizione sopra 0 e 10 eventi (per il picco) **fra i mesi che il modello
  vede** (i mesi usati e i loro `max_lag_months` precedenti). `r_available` controlla anche che i pacchetti `dlnm` e `mgcv` si
  carichino; il processo dell'analisi nell'app riceve le librerie di R del processo dell'app (`R_LIBS*`, o `.libPaths()` se nessuna
  è nominata), perché con la sua HOME vuota non troverebbe quelle dell'utente. Il tempo massimo di R è 300 s, sotto i 10 minuti
  dell'app.

### La demo «Try it — no account needed» (esperienza d'uso)

Scelte **PROVVISORIE**, da confermare:

- **Ambiente sintetico generato all'avvio, nessun file nel repository** (`demo.py`): SST giornaliera 1991-01-01 → 2025-12-31 e le
  quattro variabili mensili che le analisi leggono (pH, salinità, O₂, CO₂; non la temperatura 0–10 m, ADR-0022), da un solo
  generatore con seme `demo.DEMO_SEED` (7), estratto in ordine fisso. Modello: ciclo stagionale (media 19,5 °C, ampiezza 5,5 °C,
  picco al giorno 228), riscaldamento di 0,3 °C per decennio, due anomalie AR(1) (giornaliera 0,92 con DS 0,7 °C; lenta 0,998 con DS
  0,35 °C); le variabili mensili seguono l'anomalia mensile della temperatura con un trend e un rumore AR(1) propri. Valori tondi
  dell'ordine giusto per il mare aperto del Mediterraneo, scelti per rendere la demo leggibile, **non stimati da alcun dato**.
- **Sito fittizio** «Demo site (synthetic data, placeholder coordinates)», 40,0 N 5,0 E: è un punto **vero** di mare aperto (Mar
  delle Baleari, circa 60 km a est di Minorca), usato **solo come segnaposto** sulla mappa; i valori **non sono di quel punto**, anche
  se la climatologia sintetica, fatta di valori tondi da Mediterraneo aperto, gli somiglia: per questo nome, avvisi e `study.yaml`
  dicono «placeholder coordinates … not data of that point or of any other place». Baseline 1991–2020 (`baseline.DEFAULT_BASELINE`).
- **Data di separazione della demo** 2009-01-01 (circa la metà del periodo), con `split_date_basis: external`: fissata nel codice
  prima di qualunque dato, così le analisi prima/dopo girano. Il previsionale resta spento (lo studio non lo chiede).
- **Passo 2 della demo**: solo la serie di prova a ritardo noto (le misure di un utente su un ambiente sintetico non vorrebbero dire
  niente); lo `study.yaml` aggiunge alla descrizione che l'ambiente è sintetico, con il seme.
- **Detto ovunque**: un avviso in ogni passo e sopra i risultati (questo dalla provenienza del run, `run.json`), uno nella tabella
  della provenienza; i manifest delle serie hanno `synthetic` (generatore, seme), un nome di dataset che dice «SYNTHETIC … not a
  Copernicus Marine product», un `product` con `id` e `kind` «synthetic» (la stessa chiave che registra un download, ADR-0026), la
  variabile «synthetic», nessuna profondità e nessun `downloaded_at`. Le frasi sulle celle della griglia (circa 4 km) non si dicono
  per dati sintetici. Si esce dalla demo con «Change choice», che toglie anche il nome dello studio; il pulsante della demo nel passo
  1 non compare sopra un download già fatto, che sostituirebbe.
- **Limite noto:** i file che si scaricano dalla pagina (la tabella mensile in CSV, i grafici) non dicono di essere sintetici; lo
  dicono `study.yaml` (la descrizione), i manifest e `run.json`, e la pagina che li offre.
- **Altri ritardi nell'elenco di quelli che superano la correzione:** con la serie di prova (seme 1, ritardo 3, quota 0,5) il ritardo
  noto è trovato (r = −0,62), ma superano la correzione anche il 2, il 4 e il 5, tutti con segno opposto (r da +0,18 a +0,29): è l'eco
  delle differenze prime attorno al ritardo vero, non un ritardo messo nella serie. Il generatore non è
  stato cambiato per nasconderla; il suggerimento finale dice che la risposta ha un solo ritardo e che ogni altro che supera la
  correzione non è nella serie. Come intervenire l'ha deciso il metodologo il 26/12 (F1, «probabile eco», **PROVVISORIO**): il
  passo 3 segna il 2, il 4 e il 5 come probabili echi del 3, senza cambiare né p né conteggi.
- **Tempo misurato** del passo 3 della demo su questa macchina (26/12, R presente, con F1 fusa: girano tutte le analisi tranne
  speciazione del rame, controllo negativo e previsione): circa 41 s, dal pulsante al risultato nel browser (40,7 s il solo comando).
- **Le due demo e la serie di prova (29/12, decisioni del metodologo B5a, B5b, B5c, PROVVISORIE, da confermare).**
  (1) *Testo d'ingresso e passo 1:* non più «every section of the results» (falso: controllo negativo, speciazione del rame e
  previsione chiedono dichiarazioni che la serie di prova non può avere, e i buchi spengono le parti che vogliono una corsa lunga),
  ma «every section that your data allow; for each section that is off, the results page says why» (`step_site.SECTIONS_PROMISE`).
  (2) *Buchi e imputazione della serie di prova:* scelta dei buchi nel passo 2 e nessuna imputazione dichiarata (ADR-0013, «Buchi e
  imputazione della serie di prova»). (3) *Data di separazione della demo sui dati reali:* solo quando la risposta è la serie di
  prova, mai per un file caricato: il 1° gennaio dell'anno più vicino al centro del periodo che la serie di prova dichiara (dal primo
  giorno del primo mese all'ultimo giorno dell'ultimo; a parità il precedente), calcolato e mai scritto a mano
  (`demo_real.split_date_for`), con `split_date_basis: external`. Non la data di separazione di Livorno, scelta sulla sua risposta:
  copiarla vorrebbe dire importare una scelta stimata dai dati. Per la copia con ritardo 3: 2015-01-01; la stessa regola dà
  2009-01-01 per la demo sintetica, la data che `demo.SPLIT_DATE` fissa a mano. La descrizione dello studio, il messaggio del passo 2 e il
  riquadro dei risultati dicono «for illustration … it is not an event»; il riquadro lo dice solo se la data del run è quella della
  regola (`run.json` scrive ora `parameters.split_date` e `split_date_basis`). Una data dichiarata dall'utente nelle opzioni avanzate
  la sostituisce, e le parole vanno via. Il testo della base `external` dice ora «fixed without looking at them, such as an event
  known beforehand» (prima solo «an event known beforehand», che una data per illustrazione contraddiceva), nelle quattro uscite che
  lo scrivono. (4) *Previsione spenta perché lo studio non la chiede:* la scheda dei risultati e la sezione dicono «Off: declare it in
  Advanced options › Forecast (variables, horizon, scenarios)» (`panels.off_hint`), in entrambe le demo e in ogni studio, perché il
  motivo è lo stesso; con un altro motivo resta il testo di prima.
- **Una sola regola per la data delle due demo (30/12, PROVVISORIO, richiesta del proprietario sui difetti minori).** La demo
  sintetica non fissa più a mano la data (`demo.SPLIT_DATE` tolto): entrambe le demo danno alla serie di prova la data della regola
  del punto (3) (`demo.split_date_for`, ora in `demo`), con le stesse parole «for illustration», e solo se l'utente non l'ha cambiata
  o svuotata nelle opzioni avanzate. La data resta 2009-01-01 per la demo sintetica e 2015-01-01 per la copia, per ogni ritardo da
  1 a 11. Le opzioni avanzate la mostrano prima che la serie sia generata (`demo.planned_split_date`, dagli stessi mesi di
  `known_truth.make_study`), indicata come fissata dall'app per illustrazione. La via per la previsione del punto (4) si dice ora
  con le parole di `panels.TURN_ON`, «Step 2 → Advanced options → Forecast» (`panels.FORECAST_WAY`).
- **Tasso nullo nei limiti del passo 3 (29/12, PROVVISORIO).** La riga citava «6-8%», misurato su una serie come quella di Livorno
  (ADR-0012, autocorrelazione a ritardo 1 delle variazioni mese-mese dell'anomalia −0,17); sulla temperatura della demo la stessa
  simulazione nulla dà 12–14% (metodologo, 29/12, 300 simulazioni con e senza buchi; autocorrelazione −0,37). La riga dà ora la
  banda misurata la cui autocorrelazione è più vicina a quella del run (`driver_diff_acf1`, in `run.json` dalla #107; a parità la
  più alta), dicendo su che cosa è stata misurata e il valore del run; un run che non la scrive ha entrambe con le loro condizioni.
  Le cifre stanno in un solo posto (`step_run.NULL_RATES`).

### Famiglia F4 (mhw_lag_extra, mhw_lag_annual)

Scelte PROVVISORIE, da M1-9-METODO §6 e §10; la pipeline di Livorno (`run`) chiama le stesse funzioni con i propri valori e i suoi
numeri non cambiano (golden master).

- **Epoche sovrapposte.** Ritardi da −`analysis.sea.lags_before_months` (6) a `analysis.max_lag_months`; una misura è abbinata al
  mese di calendario del picco + k (il «ritardo 0» non è mai il mese dopo). **Nullo stagionale (PROVVISORIO, dalla revisione della
  PR #97):** gli stessi mesi di calendario spostati di un numero intero di anni, **uno spostamento per anno di picco** (gli eventi di
  una stessa estate, che condividono le misure, si spostano insieme), **entro ±5 anni**, 0 escluso, e **bilanciato** attorno all'anno
  (s e −s entrambi dentro il periodo misurato) dove il periodo lo consente; un anno vicino al bordo senza spostamenti bilanciati
  usa quelli di un solo lato, e quegli anni sono scritti (`null_edge_years`). Si scrive anche la quota di estrazioni che cade in
  anni con ondate proprie (`null_draws_onto_event_years`). `analysis.sea.bootstrap` (999) estrazioni con `analysis.seed`; p
  bilaterale (k+1)/(B+1), mai 0 (solo nel motore generico). Misura (simulazioni senza effetto simili a Livorno, 2003–2026, metà dei
  mesi misurati, ondate estive da 1 a 5 l'anno, tendenza della risposta −0,1 sd/anno; 40 ripetizioni, 299 estrazioni): con il nullo
  di prima (uno spostamento per evento, da qualunque anno del periodo) 15% di ripetizioni con almeno un ritardo significativo dopo BH
  e 22% di p grezzi < 0,05; con questo 0% e 2,4%. Senza tendenza e con 3 eventi per estate, p grezzi < 0,05: 18,9% prima, 5,0% dopo.
  La finestra ±3 era troppo liberale senza tendenza (7,2% grezzo); includere lo spostamento 0 rende il test conservativo (≈0,8%) e
  meno potente. Un test della suite lo verifica (≤ 10% di ripetizioni, ≤ 8% di p grezzi). Entrano solo gli eventi con almeno una
  misura nella finestra (composito e nullo). Un ritardo con meno di 5 eventi non si prova; BH sui ritardi provati. Minimi: 10
  eventi, 30 mesi misurati. Le misure condivise da più eventi sono contate e dette.
- **Modello misto.** Stessa formula di Livorno (intercetta casuale per evento), mesi 1..`max_lag_months` dopo il mese di fine, stagione
  e tempo del mese misurato. Nel motore generico l'intensità è **centrata sulla mediana degli eventi** e i mesi sul **primo mese
  dopo** (Livorno no): i termini provati sono così le grandezze mostrate, cioè la pendenza mensile per un evento d'intensità mediana
  e l'effetto dell'intensità nel primo mese dopo. Tre termini provati (mesi dopo, intensità, interazione) con Bonferroni su 3; gli
  altri sono di aggiustamento, senza verdetto. Curve previste al 10°, 50° e 90° percentile dell'intensità degli eventi, durata
  mediana, stagioni mediate con il peso delle misure. Non stimato, con il motivo, sotto 10 eventi, 60 misure o 5 misure in una
  stagione, o quando non converge. **Caso degenere (PROVVISORIO):** si decide sulla stima, varianza fra eventi / varianza residua
  < 1e-4, oppure p non finiti dei termini provati, oppure matrice singolare (`LinAlgError`): sempre lo stesso motivo fisso, mai il
  testo dell'eccezione, così l'esito non dipende da dove si ferma l'ottimizzatore sulla macchina. Le misure che seguono più di un
  evento entrano una volta per evento: sono contate (`shared_measurements`) e dette in una nota e nel pannello. Stagioni
  meteorologiche dell'emisfero nord, fisse nel codice (nota nel registro).
- **Anni.** Anni completi di `study_frames.complete_years` (0 eventi in un anno tranquillo, nessun picco); la risposta di un anno è la
  media dei mesi misurati con almeno `analysis.annual.min_response_months` (6) mesi, dentro `analysis.annual.years` se dichiarato; ogni
  anno escluso è scritto con il motivo. Ritardi 0..`analysis.annual.max_lag_years` (3; il formato accetta fino a 5, Livorno resta a
  0–3), spostati per anno e non per riga (un anno mancante non è mai riempito da quello dopo: per Livorno, anni consecutivi, è lo
  stesso). Minimo 12 anni; una cella con meno di 8 anni o con una serie costante non si prova. Il migliore si cerca solo nel verso
  avverso dello studio; se nessuna cella va in quel verso lo si dice («no_association_in_the_adverse_direction»), senza errore.
  Pearson, jackknife e verso inverso sono descrittivi (dopo la selezione). L'effetto minimo rilevabile accompagna ogni cella.
- **Soglia α** da `analysis.alpha` (default 0.05, il campo di F2), scritta nelle uscite.

### Opzioni avanzate del passo 2 (PROVVISORIE)

Scelte della PR dell'esperienza d'uso (M1.9), da confermare:

- **Dove e come.** Un riquadro chiuso nel passo 2 («Advanced options — defaults are fine for most studies»), sotto le domande e
  sopra il pulsante che costruisce lo studio, in entrambe le vie (file e serie di prova); dentro, una scheda per le opzioni che valgono
  per tutte le sezioni e una per ogni sezione della pagina dei risultati (`panels.SECTIONS`) che ne ha, con le opzioni raggruppate per
  analisi (l'etichetta del registro). Ogni opzione dice nell'aiuto che cosa cambia nei risultati, il predefinito, l'intervallo
  ammesso e la parola del glossario; il predefinito breve sta anche nell'etichetta.
- **Una sola fonte.** Predefiniti e intervalli si leggono dai modelli di `study_spec` (nessun numero ripetuto); un test confronta ogni
  scelta a menu con i valori `Literal` del campo. Si scrivono in `study.yaml` solo i valori diversi dal predefinito: uno studio
  costruito senza toccarle è identico a quello di prima (verificato da un test), quindi i numeri del motore non cambiano.
- **Errori.** Le opzioni si validano con `StudySpec` sullo studio che il passo sta per scrivere (con una risposta provvisoria finché
  le domande non hanno risposta); ogni errore va sotto l'opzione a cui si riferisce (dalla posizione dell'errore), come testo di
  codice, e lo studio non si costruisce finché ce n'è uno. L'app aggiunge solo i controlli sui nomi digitati (contaminante, etichetta
  e unità dei controlli, nome dello scenario: gli stessi caratteri del nome e dell'unità della risposta) e sul numero CAS.
- **Analisi spenta: opzioni disabilitate, non nascoste.** Un'opzione di un'analisi che il registro (`analyses.evaluate`, su ciò che lo
  studio dichiara) dà spenta resta visibile ma disabilitata, con il motivo una volta sopra il gruppo, e non si scrive: la pagina non
  cambia forma e dice che cosa servirebbe. Le opzioni che accendono un'analisi (data di cesura, colonne dei controlli, contaminante,
  forecast) non sono mai disabilitate per questo. **R nel passo 2:** si guarda solo se `Rscript` c'è (`shutil.which`, senza lanciarlo:
  lanciarlo a ogni esecuzione della pagina costerebbe fino a 120 s). Se non c'è, le opzioni del DLNM sono disabilitate con il motivo
  (decisione del metodologo del 26/12, sotto); se c'è, restano attive e il passo 3 dice se il DLNM è girato (i pacchetti si
  verificano lì).
- **Ritorno dei valori.** I valori restano nella sessione (`ctx.data`), quindi tornano quando il passo si ridisegna (un altro file,
  l'altra via); senza valori nella sessione si rileggono dallo `study.yaml` della cartella della sessione.
- **Campi in più rispetto all'elenco del compito**, perché le analisi li leggono: `analysis.max_lag_months`, `responses[].split_date`
  (senza, la base della cesura non ha senso), `responses[].contaminant` (nome e CAS), `source.control_columns`. La domanda sui
  controlli negativi, tolta dal piano il 29/11 perché nessuna analisi generica li leggeva, torna qui perché `negative_control` è ora
  nel motore (24/12); solo con una riga per prova, e fra le colonne del file che non sono data, valore o intervallo. **PROVVISORIO in attesa della conferma esplicita del proprietario** (riapre la decisione del 29/11: nota datata in MILESTONE-M1 M1.15 e in ADR-0017). Le colonne scelte restano, disabilitate, quando l'opzione è spenta (per esempio passando alla serie di prova) e tornano quando si riaccende.
- **Esclusi:** `imputation` (ADR-0017: nessuna imputazione nel passo 2, confermato dal proprietario il 21/10), `windows` (solo la
  pipeline di Livorno), la baseline (passo 1).
- **Limiti dell'interfaccia, non del formato:** al più 3 scenari; la stagione calda come tre mesi consecutivi da un menu; la
  pre-lisciatura come menu dei valori ammessi; le liste (finestre, scarti, trim) come numeri separati da virgole; gli anni delle analisi
  annuali come due campi, entrambi o nessuno. Con la serie di prova le opzioni si applicano allo studio che il generatore scrive.
- **Dopo la rilettura indipendente (26/12).** L'aiuto della soglia α dice quali parti restano a 0,05 in questa versione (primo
  risultato del passo 3, verdetto della serie di prova, stazionarietà): il comportamento non cambia, la domanda è al proprietario. I
  numeri digitati si leggono solo se scritti in chiaro e finiti (niente `nan`, `inf`, `1e400`, `1_0`); un numero solo vuole il punto
  decimale, le liste restano separate da virgole; i valori si riscrivono con 15 cifre significative. Un errore apre il riquadro alla
  esecuzione successiva e in cima si dice «Sezione › opzione» per ciascuno. Il gruppo della speciazione elenca tutte le condizioni di
  MILESTONE-M1 §6 e, nella via del file, quelle che le risposte non soddisfano (`cu_speciation.conditions`). Con la serie di prova un
  ritardo massimo sotto il ritardo noto è segnalato (avviso, non errore).
- **Decisioni del metodologo per la PR #105 (PROVVISORIO, deciso dal metodologo il 26/12).**
  (1) *Colonne dei controlli negativi:* restano nella forma della PR (scelta multipla nelle opzioni avanzate, attiva solo con una riga
  per prova). Aiuto: «Only if each row of your file is one assay and some columns hold the result of the negative control of that
  same assay (organisms in clean water, without the contaminant), e.g. % malformed larvae in the control dishes. Do not choose
  replicates of the response, covariates or concentrations. The analysis checks whether the controls drift or jump over the years:
  a change suggests the method, the organisms or the laboratory changed, and that part of a trend of the response may come from it.
  It is a quality check of the assay, not a result about the environment. It needs at least N assays with a control», con N letto da
  `negative_control.MIN_TRIALS`. Con colonne scelte si dice «The control value of each assay is the mean of the chosen columns it
  has; an assay with none is left out.». Una colonna scelta che non è numerica è rifiutata sotto l'opzione (con la riga e la cella,
  come le dice il lettore del CSV, `response_csv.column_problem`), appena è scelto il separatore decimale; il lettore la rifiutava
  già, ma solo alla costruzione dello studio e in cima alla pagina.
  (2) *Soglia α:* guida le correzioni per test multipli delle analisi; il primo riquadro del passo 3 e il verdetto della serie di
  prova restano a 0,05 in questa versione (una PR a parte, dopo la #104, li legherà ad α); la stazionarietà resta a 0,05 per
  decisione, perché il p del KPSS è tabulato solo fra 0,01 e 0,10. L'aiuto lo dice. *Aggiornato con la PR dell'eco (F1,
  «α dello studio nel passo 3»):* ora anche il primo riquadro del passo 3 e il verdetto della serie di prova seguono α, e l'aiuto
  nomina come fissa a 0,05 la sola stazionarietà.
  (3) *DLNM senza R:* se `shutil.which("Rscript")` non trova nulla, le opzioni del DLNM sono disabilitate con il motivo «it needs R
  (≥ 4.4) with the packages dlnm and mgcv, which this server does not have; it runs when the app is installed on a computer that has
  them»; con `Rscript` presente il comportamento è quello di prima.

## Decisioni per delega del proprietario (31/12/2026)

Il 31/12 il proprietario ha delegato a sottoagenti le decisioni di metodo del **motore generico**. Le ha prese il metodologo del
progetto; un secondo metodologo indipendente le ha contestate una per una sul codice, e ogni sua obiezione è accolta o spiegata qui
sotto. Le scelte segnate sopra come PROVVISORIE restano scritte come erano: questa sezione dice, per ciascuna delle scelte elencate sotto (le 21 voci
del riepilogo delle decisioni in attesa del 31/12 e le minori di F2–F6), se è **confermata** o **cambiata per delega del proprietario,
31/12**, e come. Restano PROVVISORIE, non riesaminate qui: il contratto del motore («Come»), la stazionarietà nel motore, le opzioni
avanzate del passo 2 diverse dalla voce 20, le scelte della PR dell'esperienza d'uso, le parti (1) e (4) di B5c della demo, e in
ADR-0026 ciò che il passo 1 dice delle assunzioni delle analisi. Nessun numero di Livorno cambia per queste decisioni (golden master
invariato); i numeri di Livorno diventano quelli del motore solo con l'aggiornamento unico del golden master, il cui ambito resta del
proprietario.

**Restano del proprietario, non decise qui:** l'emendamento di ADR-0017 (formati del CSV preselezionati, voce 19: il proprietario
aveva confermato ADR-0017 il 21/10); le colonne dei controlli negativi nelle opzioni avanzate del passo 2 (voce 20: riapre una
decisione del proprietario del 29/11 e una parte di ADR-0017 che il proprietario aveva confermato; raccomandazione del metodologo:
confermarle, perché dal 24/12 `negative_control` è nel motore per decisione del proprietario e senza la domanda non girerebbe mai su
un file caricato); gli anni di riferimento delle ondate di Livorno (ADR-0024); l'ambito dell'aggiornamento unico del golden master;
il lavoro pubblicato e il suo branch; il lancio di `verify_download.yml`; R su Streamlit Cloud.

### Le sette scelte del 24/12

| # | Scelta | Esito (31/12) | Motivo |
|---|---|---|---|
| 1 | Soglia della dose: MMM della baseline se lo studio non ne dichiara una | **confermata** | Non usa la risposta (nessuna circolarità) e una soglia di specie per un sito qualunque di solito non esiste. A scarto 0 la SST supera l'MMM quasi ogni estate per costruzione: la dose misura il caldo estivo sopra il mese più caldo medio, non un'anomalia rara; gli scarti di sensibilità +1 e +2 °C coprono il «MMM + 1» di Coral Reef Watch. Il pannello lo dice già «soglia del sito, non della specie» |
| 2 | Forecast spento se non chiesto; AR(1) con due armoniche, scenari dichiarati, persistenza, trend, abilità | **confermata** | Il SARIMA era instabile al rumore di 1e-12; una proiezione è la parte più facile da fraintendere |
| 3 | Quota del pH solo con un calo | **confermata nella versione del codice** (calo nominale > 0, nessuna soglia sul p del Mann-Whitney); **corretto il testo** della decisione 3 sopra (nota del 31/12) e di M1-9-METODO | Senza calo non c'è niente da ripartire (decisione del proprietario del 29/11); un cancello sul p di un test descrittivo su mesi autocorrelati non aggiungerebbe niente di inferenziale. Obiezione del revisore, accolta come limite noto e non cambiata qui: con un calo vicino a 0 la quota (un rapporto) esplode; proposta per una PR futura: riportare accanto il contributo della chimica in punti percentuali, che non divide per il calo |
| 4 | Prewhitening ARIMA non eseguito fino a V3.1 | **confermata** | Dipende dagli ordini ARIMA e quindi dalla macchina (ADR-0000 voce 10, #9) |
| 5 | Anni tranquilli a 0 negli anni completi | **confermata** | Un anno completo senza ondate è un'osservazione, non un dato mancante |
| 6 | DLNM 3×3, ritardo dello studio, niente riempimento a 0, p dagli spostamenti circolari, spento senza R | **confermata** | Nullo misurato 6.7–8.3% contro 52–70% del chi quadro. Con 3 gradi di libertà sui ritardi la curva è una parabola (B-spline di grado 2 senza nodi interni): chi vuole la cubica dichiara `lag_df: 4`, come dice F6 |
| 7 | Nullo stagionale della SEA, abbinamento per mese di calendario, segnali precoci con surrogati AR(1), test della dose, Sen e Mann-Kendall modificato, gradi di libertà efficaci nelle correlazioni | **confermate**; **corretto il testo** della decisione 7 sopra («errori HAC» → regressione con errori AR(1), GLSAR, come dicono F5 e il codice) | Ciascuna ha un nullo misurato vicino al nominale con autocorrelazione moderata (SEA 0% di ripetizioni dopo BH; dose 5.8% e 7.3% con φ 0.6; Pettitt lasciato descrittivo); con serie molto persistenti (φ 0.8) il test parziale della dose rifiuta nell'11–12%. Obiezione del revisore, accolta come misura: con N2 un verdetto può poggiare sul solo test parziale, e il suo nullo era misurato con il 20% di mesi mancanti, mentre Livorno ne ha circa il 43%. **Misura del 31/12** (`drafts/decisioni-proprietario-2026-12-31/misure-31-12/`, fuori da git, seme 11; stesso disegno del test della suite: risposta con trend e rumore AR(1) indipendente dalla SST, dose sopra l'MMM, 400 studi per caso, soglia 0.05): con il 45% di mesi mancanti, a caso o a tratti come in un monitoraggio, φ 0.6 e finestra 24 mesi il parziale rifiuta nel 7.8% e nell'8.3% dei casi (ranghi 5.3% e 5.0%); con φ 0.8 e finestra 36 mesi nell'11.0% e nel 12.3% (ranghi 6.8% e 7.3%): livelli entro l'errore di 400 studi (circa 1.5 punti) da quelli misurati con il 20% (7.3%, 11.4%): i buchi non lo peggiorano in modo misurabile. Il GLSAR resta: una regressione con errori CAR(1) sulle date vere (ρ^|Δt|) è la candidata per ridurre l'11–12% delle serie molto persistenti, ma misurata solo in parte: con φ 0.6, finestra 24 mesi e mesi mancanti a caso rifiuta nel 6.8% di 400 studi (GLSAR 7.8% sugli stessi dati); il caso φ 0.8 non è finito nel tempo della sessione, e su questa macchina costa circa dieci volte il GLSAR. Da riprendere con quella misura |

### Le scelte del 26–29/12

| # | Scelta (dove) | Esito (31/12) | Motivo |
|---|---|---|---|
| 8 | Mar Nero con Marmara e Golfo di Biscaglia fuori dal riquadro mediterraneo (ADR-0026) | **confermata** | Il prodotto mediterraneo non li modella; nessun tratto di costa mediterranea cade nei due riquadri, salvo il fondo del Golfo di Saros (a est di 26.7° E), che prende il prodotto globale come dice ADR-0026 (si perde la risoluzione, non il dato). La verifica sul servizio vero resta da lanciare (proprietario): se la smentisce, la scelta si riapre |
| 9 | Un punto su terra si rifiuta, non si sposta (ADR-0026) | **confermata** | Spostarlo cambierebbe il sito senza dirlo |
| 10 | Semi-ampiezza della scatola max(0.1°, metà passo + 1e-6) (ADR-0026) | **confermata** | Con h ≥ metà passo la scatola contiene sempre il centro di cella più vicino; il Mediterraneo resta identico byte per byte |
| 11 | Anno delle ondate da luglio se il mese più caldo cade fra novembre e aprile (ADR-0026) | **confermata** | Tiene l'estate del sito dentro un solo anno: con il mese più caldo fra novembre e aprile l'anno da luglio a giugno non la taglia; con due soli inizi il mese più caldo resta ad almeno due mesi interi dal confine (ottobre, aprile); nullo della SEA ricontrollato |
| 12 | Speciazione ovunque con il rapporto mediterraneo dell'alcalinità (ADR-0026) | **confermata** | Un errore costante sull'alcalinità quasi si annulla nel rapporto del rame libero (meno di 0.5 punti per ±30%); le altre condizioni di MILESTONE-M1 §6 restano |
| 13 | Intervalli plausibili larghi nei casi del mondo di `verify_download.py` (ADR-0026) | **confermata** | Devono fermare solo un errore grossolano (kelvin, pascal), senza tarare il controllo sui valori attesi |
| 14 | Segno «probabile eco» con la parziale di Spearman; «non verificato» se non si calcola (F1) | **confermata** | La differenza prima di un segnale con un ritardo sparge sui vicini un'eco di segno opposto; il segno non tocca p né conteggi, e la regola sull'autocorrelazione segnava per errore come eco un secondo ritardo vero fino nell'8% delle analisi (0–1% con la parziale) |
| 15 | α dello studio per il primo riquadro del passo 3 e il verdetto della serie di prova; stazionarietà a 0.05 (F1) | **confermata** | Il p del KPSS è tabulato solo fra 0.01 e 0.10: un α diverso lì leggerebbe i bordi della tabella |
| 16 | Rottura annuale delle ondate significativa solo dopo Bonferroni sulle due metriche (F3) | **confermata** | Due metriche provate sono due test |
| 17 | Le due demo: seme 7, sito segnaposto 40 N 5 E, data prima/dopo dalla regola del centro, «for illustration» | **confermata** | La demo non deve suggerire dati veri né un evento; la data non è stimata da nessuna risposta |
| 18 | Serie di prova con i buchi di un monitoraggio di norma, nessuna imputazione (ADR-0013) | **confermata** | Con i buchi il tasso nullo è il più basso dei due (12.0% contro 14.0%) e la serie somiglia a un file caricato |
| 19 | Emendamento di ADR-0017 | **non decisa: resta del proprietario** | Sopra |
| 20 | Colonne dei controlli nelle opzioni avanzate del passo 2 | **non decisa: resta del proprietario** | Sopra |
| 21 | Riga dei limiti del passo 3 con il tasso nullo misurato più vicino (6–8% o 12–14%) | **confermata, con un cambiamento delle parole** | La riga dice il vero con la misura; non si adotta ora una calibrazione dei p con surrogati (costo non misurato). Obiezione del revisore, accolta: oggi la riga dà la banda più vicina anche per un'autocorrelazione lontana da entrambe le misure (per esempio −0.6 o +0.1) e la dice «più vicina». **Cambiata:** fuori da [−0.42, −0.12] (le due misure, −0.37 e −0.17, allargate di 0.05) la riga dice che per quell'autocorrelazione il tasso non è misurato e dà entrambe le misure con le loro condizioni |
| — | Scelte minori di F2–F6 (bootstrap del QLR 999, Pettitt descrittivo, `tie_order`, decomposizione additiva di norma, minimi delle analisi, intervalli del forecast, minimi del DLNM) | **confermate in blocco** | Nessun problema trovato; il Pettitt resta descrittivo e le sue medie sono ora dichiarate (sotto, N3) |

### Decisioni nuove (31/12), dai difetti del confronto del 30/12 e dalla rilettura

N2–N6 sono applicate nel solo motore generico e nell'app, in una PR successiva a questa, con test visti fallire su un sabotaggio e
golden master invariato; N1 è decisa ma la sua applicazione aspetta il proprietario (sotto).

- **N1. L'imputazione dichiarata riempie solo dentro il tratto misurato: decisa, applicazione sospesa per il proprietario.** La
  regola: un mese prima della prima misura o dopo l'ultima resta mancante, anche quando la media mobile centrata lo raggiungerebbe
  (COME_SI_LAVORA §2: nessun riempimento oltre il primo o l'ultimo valore osservato); con una baseline che comincia prima della
  risposta (1991–2020 per Livorno) la griglia mensile parte dal 1987 e la media mobile riempie 5 mesi prima della prima misura.
  Obiezione del revisore (tagliare dopo ogni passaggio, non solo alla fine): verificata, con la media mobile centrata i due tagli
  danno lo stesso risultato (un mese esterno riempito al primo passaggio ha almeno `min_periods` misure nella sua finestra, che stanno
  tutte nella finestra di ogni mese interno che lo raggiunge, e quel mese sarebbe stato riempito già al primo passaggio; 2000 serie a
  caso, nessuna differenza, `drafts/decisioni-proprietario-2026-12-31/misure-31-12/`, fuori da git); il taglio dopo ogni passaggio resta comunque la forma scritta. **Perché l'applicazione è sospesa:** la
  pipeline di Livorno stessa riempie un mese prima della prima misura, 2003-01 (prima misura 2003-02), e il motore oggi lo riproduce:
  con la regola il primo mese del dataset di Livorno nel motore diventa mancante: i due test che legano l'imputazione del motore a
  `data_ec50_ci.csv` e a `common.load_data` (`tests/test_dataset_builder.py`) falliscono, e con essi i quattro confronti della
  scomposizione della risposta del test di equivalenza L1 (`tests/test_livorno_engine_equivalence.py`). Cambiare che cosa L1 afferma di Livorno è
  del proprietario: la modifica (poche righe in `dataset_builder.build_dataset`, con il suo test) è pronta e non è fusa (`drafts/decisioni-proprietario-2026-12-31/misure-31-12/`, fuori da git). Il golden
  master non cambierebbe (la pipeline non cambia). **Non deciso qui** (obiezione del revisore): dentro un buco lungo la media mobile con
  `min_periods` 3 riempie anche con i valori di un solo lato; cambiarlo cambierebbe il metodo di riempimento che lo studio di Livorno
  dichiara per riprodurre la pipeline (`common.impute_series`, condivisa): resta una domanda per il proprietario, insieme al periodo
  d'analisi quando la baseline precede la risposta (ambiente e ondate dal 1987: confronto del 30/12, §6.2).
- **N2. Il verdetto della dose termica dice ogni caso.** Accanto a «entrambi i test» e «solo il test sui ranghi», le finestre in cui
  supera Bonferroni nel verso avverso **solo il test parziale** (`windows_partial_only`; stessa simmetria: i due segni nel verso
  avverso) e quelle in cui un test supera Bonferroni nel verso avverso mentre la stima dell'altro ha il segno opposto
  (`windows_sign_disagreement`, prima contate in silenzio fra «nessuna»). Verdetti, in quest'ordine: `mixed_directions` se una finestra
  regge nel verso avverso (con entrambi i test o con uno solo) e un'altra è significativa nel verso opposto (le finestre sono annidate:
  è un segnale d'allarme, non un dettaglio della nota; obiezione del revisore, accolta); `robust_in_every_window`,
  `robust_in_some_windows`; `rank_test_only`, `partial_test_only`, `one_test_only` (finestre «solo ranghi» e finestre «solo parziale»);
  `significant_in_the_opposite_direction`; `tests_disagree_in_sign`; `no_window_significant`. Con due famiglie corrette a parte,
  «regge un solo test» ha un errore complessivo vicino alla somma dei due: il testo non lo chiama «significativo». La funzione di
  Livorno (`classify`) non cambia.
- **N3. Le medie del Pettitt sono dichiarate.** Pettitt (1979) divide la serie in x₁…x_t e x_{t+1}…x_T al t del massimo di |U_t|;
  `pettitt` restituisce l'indice di x_t, l'ultimo valore prima del cambiamento. La media «prima» è quindi su x₁…x_t, compreso il
  valore della rottura, e la media «dopo» su x_{t+1}…x_T: è ciò che il motore già fa (`regime_shift._pettitt_row`), e sarà scritto
  nel riepilogo (`pettitt_means`) con la PR di N2–N6. La pipeline di Livorno esclude x_t dalla media «prima» (difetto della pipeline, non toccato: cambia
  con l'aggiornamento del golden master, se il proprietario lo vuole). Una serie costante non ha una divisione: come già per le serie delle ondate, anche la risposta e le medie annuali delle variabili
  costanti non si provano (controllo nuovo).
- **N4. La riga del tasso nullo** fuori dall'intervallo misurato: voce 21.
- **N5. La mappa del passo 1 si apre sul mondo** (zoom 2), come dice ADR-0026, e non più sul Mar Ionio a zoom 4 (#112, revisione
  dell'esperienza d'uso del 27/12): aprirla su un mare del Mediterraneo dice che lo strumento è del Mediterraneo, contro la decisione
  del proprietario del 25/12. Il problema che #112 voleva evitare (un clic a scala mondiale cade lontano, anche su terra) resta
  coperto: con un punto la mappa si centra a zoom 9 sul punto, le coordinate restano correggibili, l'avviso di controllare che il
  punto sia in mare resta visibile e un punto su terra è rifiutato, quando la sua scatola non ha celle di mare, con la cella di mare più vicina.
- **N6. Attribuzione dei dati Copernicus Marine nella demo reale** (#108). La formula «Generated using E.U. Copernicus Marine Service
  Information» è quella che la licenza (paragrafo 2.4, per i prodotti derivati, secondo le citazioni del centro di assistenza di Copernicus
  Marine; da controllare sul testo) chiede per un prodotto o servizio fatto con i suoi dati: **confermata**. **Cambiato** ciò che la segue: il centro di assistenza chiede
  di aggiungere il DOI di ogni prodotto usato. La riga dà ora, per ogni prodotto, il suo identificativo e il link del suo DOI, al posto
  della pagina del prodotto; e, poiché la copia può contenere mesi presi dalla continuazione analysis-forecast (dichiarati dalla
  provenienza), anche i due prodotti analysis-forecast mediterranei. DOI letti dal catalogo pubblico di Copernicus Marine il 31/12
  (`copernicusmarine.describe`, senza credenziali): MEDSEA_MULTIYEAR_PHY_006_004 10.48670/mds-00375, MEDSEA_MULTIYEAR_BGC_006_008
  10.48670/mds-00374, MEDSEA_ANALYSISFORECAST_PHY_006_013 10.48670/mds-00359, MEDSEA_ANALYSISFORECAST_BGC_006_014
  10.48670/mds-00358. Il testo della licenza non si è potuto leggere direttamente (le pagine di Copernicus Marine e del centro di
  assistenza richiedono JavaScript): la formula viene dalle loro citazioni riportate dai risultati di ricerca e dalle guide d'uso;
  resta da controllare sul testo della licenza quando lo si può aprire.

### Rilievi del revisore che non diventano decisioni qui

- **Risoluzione dei p di bootstrap e surrogati rispetto ad α.** Il p più piccolo è 1/(B+1): con 199 spostamenti del DLNM nessun p
  scende sotto 0.005, con 19 mai sotto 0.05; con α basso un «non significativo» può nascere dalla risoluzione. Nessun controllo lega
  oggi il numero di estrazioni ad α (e al fattore di Bonferroni). Difetto da mettere in una issue (la apre l'assistente su richiesta).
- **Quota del pH con un calo vicino a 0** (voce 3).
- **Imputazione con un solo lato dentro un buco lungo** e **periodo d'analisi con una baseline che precede la risposta** (N1).
