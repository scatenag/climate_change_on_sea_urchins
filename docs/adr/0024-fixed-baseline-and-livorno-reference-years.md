# 0024 — Baseline fissa per le ondate di calore; gli anni di Livorno si decidono in M1.9

**Decisione del proprietario (29/11).** Chiude la voce 21 di ADR-0000.

## Contesto

Le metriche delle ondate di calore (giorni, intensità, frequenza) entrano nel motore generico con M1.9. Con una baseline fissa e un
mare che si scalda, i giorni di ondata recenti crescono anche per il solo effetto della temperatura; una baseline mobile toglie quella
tendenza ma cambia che cosa significa «ondata» da un anno all'altro. La voce rimandata chiedeva di confrontare le due su Livorno prima
di decidere. Il confronto (28/11, fuori da git, `drafts/baseline-fissa-mobile-2026-11-28/DOSSIER.md`; stessa SST e stesso metodo,
baseline 2003–2012 e 1991–2020 fisse, 10 e 16 anni precedenti mobili) ha trovato:

- nella CCF principale sulle differenze prime nessun ritardo della risposta con p<0.05, in nessuna; nel braccio sulle differenze delle
  ondate severe ce ne sono in tutte, nessuno oltre la correzione sull'insieme della Tabella S3;
- **oltre quella correzione** c'è, con 1991–2020, il braccio ARIMA delle ondate severe: 6 test sopra Benjamini-Hochberg e 4 sopra
  Bonferroni, che poggiano su 2 eventi severi in 2 mesi;
- con le mobili molta meno tendenza nei giorni di ondata, nella CCF grezza e negli scenari del forecast;
- differenze grandi anche **fra le due fisse** (nella CCF sulle differenze prime, ritardi con p<0.05 sui 65 test delle variabili
  ambientali: 8 e 32; il verdetto della regressione annuale cambia).

## Alternative

- **Fissa**, sugli anni dichiarati dallo studio. Scelta.
- **Mobile** (per ogni anno, i precedenti): scelte nuove (lunghezza, salto di soglia a gennaio); con 30 anni esisterebbe per Livorno
  solo dal 2017.

## Decisione

- Nel motore generico la baseline è **fissa**, quella dichiarata dallo studio. Nessuna baseline mobile.
- **Gli anni di riferimento di Livorno li decide il proprietario in M1.9, con un criterio fissato prima di guardare i risultati. Non
  si sceglie la configurazione che dà più test significativi.** (Il «prima» non si può più rispettare alla lettera: vedi sotto.)
- **Si riportano sempre entrambe le baseline: 2003–2012 e 1991–2020** (confermato dal proprietario il 29/11).

## Il criterio per gli anni di Livorno

Scritto il 29/11 su richiesta del proprietario di usare argomenti indipendenti dai risultati, fra cui la raccomandazione di Hobday
con il prodotto dal 1987. **PROVVISORIA la formulazione** (compreso l'argomento sull'OMM), da confermare in M1.9.

**I risultati con entrambe le baseline erano già noti** (confronto del 28/11, nel Contesto; confronto del 23/10, riassunto in
`roadmap/STATO.md`): un criterio fissato prima di guardarli non è più possibile. Ne prendono il posto argomenti che non dipendono da
quei risultati, la scrittura prima del ricalcolo di M1.9 e questa dichiarazione.

**Criterio:** la baseline principale di Livorno ha almeno 30 anni, tutti nel prodotto, e fra i trentenni possibili è quello delle
normali climatologiche standard dell'OMM in vigore alla data di questo ADR: **1991–2020, anni fissi** (non si spostano quando l'OMM
passerà al trentennio successivo).

- **Lunghezza.** Hobday et al. (2016, *Progress in Oceanography* 141, 227–238) raccomandano 30 anni di riferimento dove possibile
  (§2; §4, punto 3: «at least 30 years for deriving climatological baselines»); dove i dati non bastano, la baseline può essere più
  corta e va dichiarata. Controllato il 29/11 sul manoscritto accettato (plymsea.ac.uk, eprint 7115), non sulla versione impaginata.
- **Disponibilità.** Il prodotto da cui viene la SST di Livorno comincia il 1987-01-01 (download del 23/10): 1991–2020 è dentro.
- **Quali 30 anni.** Hobday non lo dice. Le normali standard dell'OMM sono l'ultimo trentennio che finisce in un anno terminante per
  0 (definizione del 2015), oggi 1991–2020 ([NOAA NCEI](https://ncei.noaa.gov/products/wmo-climate-normals), letto il 29/11; la
  pagina nomina anche un periodo di riferimento 1961–1990, che il prodotto non copre). È una convenzione sulle normali
  climatologiche, non una raccomandazione sulle ondate di calore marine: serve a non scegliere gli anni a piacere.
- **Già scelto per gli studi nuovi.** ADR-0014 (16/10), precedente a ogni confronto con 1991–2020, lo propone a uno studio nuovo e
  scarta i primi 30 anni del prodotto.

**Per 2003–2012**, con argomenti ugualmente indipendenti dai risultati: è la baseline della pipeline di oggi e dell'app del lavoro, e
non richiede dati nuovi. Sono 10 anni, il minimo di ADR-0016, che sotto i 15 avvisa. **Il costo di 1991–2020:** la serie SST di
Livorno va estesa all'indietro (`scripts/fetch_copernicus_daily.py` parte dal 2003; la serie dal 1987 non è nel repository), e ci si
allontana dall'app del lavoro finché non cambia anche quella.

**La significatività non è un argomento, e va detto che cosa si sapeva**, perché tocca la regola sopra. Nel confronto del 28/11, a
parità di metodo (Hobday), 1991–2020 ha test oltre la correzione, tutti nel braccio ARIMA delle ondate severe (2 eventi in 2 mesi),
che 2003–2012 non ha, e più ritardi con p<0.05 sulle variabili ambientali; 2003–2012 ha invece più p<0.05 nella regressione annuale
con ritardi ed è l'unica delle due con il verdetto di segnale esplorativo. Il criterio non usa né le une né le altre cose.

**Applicato a Livorno, il criterio indica 1991–2020.** 2003–2012 si riporta comunque.

## Conseguenze

- Ogni risultato di Livorno che dipende dalle ondate si riporta con tutte e due le baseline, a cominciare da ciò che l'aggiornamento
  unico del golden master di M1.9 (ADR-0019) sottopone al proprietario.
- ADR-0014 diceva che Livorno resta su 2003–2012: per M1.9 la scelta degli anni è riaperta. Fino ad allora nulla cambia.

## Resta da decidere (M1.9)

- Gli anni di riferimento di Livorno, e quindi quale delle due baseline sia la principale, con la conferma o la correzione del
  criterio: non sostituisce la decisione del proprietario.
