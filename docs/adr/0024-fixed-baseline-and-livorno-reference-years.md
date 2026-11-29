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
  si sceglie la configurazione che dà più test significativi.**
- **Si riportano sempre entrambe le baseline: 2003–2012 e 1991–2020** (confermato dal proprietario il 29/11).

## Il criterio per gli anni di Livorno

Scritto il 29/11 su richiesta del proprietario. **I risultati con entrambe le baseline erano già noti** (confronti del 23/10 e del
28/11, riassunti nel Contesto): il criterio non è fissato alla cieca. Per questo usa soltanto argomenti che non dipendono da quei
risultati, ed è scritto prima del ricalcolo di M1.9.

**Criterio: una baseline di almeno 30 anni, quando il prodotto la rende disponibile.**

- **Lunghezza.** Hobday et al. (2016, *Progress in Oceanography* 141, 227–238) raccomandano 30 anni di riferimento dove possibile
  (§2; §4, punto 3: «at least 30 years for deriving climatological baselines»); dove i dati non bastano, la baseline può essere più
  corta e va dichiarata. Letto il 29/11 sul manoscritto accettato (plymsea.ac.uk, eprint 7115), non sulla versione impaginata.
- **Disponibilità.** Il prodotto da cui viene la SST di Livorno comincia il 1987-01-01 (download del 23/10): 1991–2020 è dentro.
- **Quali 30 anni.** Hobday non lo dice. 1991–2020 è il periodo in vigore delle normali climatologiche standard dell'OMM (l'ultimo
  trentennio che finisce in un anno terminante per 0; definizione del 2015, richiamata da
  [NOAA NCEI](https://ncei.noaa.gov/products/wmo-climate-normals), letto il 29/11). È una convenzione sulle normali climatologiche, non una
  raccomandazione sulle ondate di calore marine: serve a non scegliere gli anni a piacere.

**Applicato a Livorno, il criterio indica 1991–2020.** Per 2003–2012 (10 anni, il minimo di ADR-0016) l'argomento indipendente dai
risultati è la continuità: è la baseline della pipeline di oggi e dell'app del lavoro. Si riporta comunque.

## Conseguenze

- Ogni risultato di Livorno che dipende dalle ondate si riporta con tutte e due le baseline, a cominciare da ciò che l'aggiornamento
  unico del golden master di M1.9 (ADR-0019) sottopone al proprietario.
- ADR-0014 diceva che Livorno resta su 2003–2012: per M1.9 la scelta degli anni è riaperta. Fino ad allora nulla cambia.

## Resta da decidere (M1.9)

- Gli anni di riferimento di Livorno, e quindi quale delle due baseline sia la principale: il criterio sopra non sostituisce la
  decisione del proprietario.
