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
- **Si riportano sempre entrambe le baseline.** *Interpretato come* 2003–2012 e 1991–2020, le due fisse in esame: da confermare.

## Conseguenze

- Ogni risultato di Livorno che dipende dalle ondate si riporta con tutte e due le baseline, a cominciare da ciò che l'aggiornamento
  unico del golden master di M1.9 (ADR-0019) sottopone al proprietario.
- ADR-0014 diceva che Livorno resta su 2003–2012: per M1.9 la scelta degli anni è riaperta. Fino ad allora nulla cambia.

## Da notare (non deciso)

- La decisione chiede un criterio fissato **prima di guardare i risultati**, ma risultati con 2003–2012 e con 1991–2020 sono già stati
  visti (dossier del 23/10 e del 28/11). *Proposta:* scrivere il criterio prima di ogni nuovo ricalcolo, motivarlo con argomenti che
  non dipendono dai risultati (per esempio la lunghezza della baseline o la confrontabilità con quanto già pubblicato) e dichiarare
  che quei risultati erano noti. Decide il proprietario.
