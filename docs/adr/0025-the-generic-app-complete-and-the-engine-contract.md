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
4. **Prewhitening ARIMA non eseguito** nel motore generico fino a V3.1 (ADR-0000 voce 10, issue #9).
5. **Anni tranquilli a 0** nella tabella annuale, solo nel motore generico (Livorno invariato fino al suo passaggio).
6. **DLNM nel motore** (già deciso il 24/12): gradi di libertà 3×3, ritardo massimo dello studio, spento senza R o senza i
   pacchetti `dlnm` e `mgcv`.
7. Altre scelte nuove, ciascuna nella PR della sua famiglia: nullo stagionale della SEA, abbinamento per mese di calendario, segnali
   precoci con surrogati, errori HAC nella regressione della dose, Sen e Mann-Kendall modificato in `timeseries`, gradi di libertà
   efficaci in `correlations`.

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
  lasciati fuori (non coperti per intero dalla SST) sono detti nella didascalia. Il campo `analysis.annual.years` del metodo non è
  aggiunto qui: è della PR di F4 (#97), non ancora fusa; quando entra, questa analisi deve rispettarlo.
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
