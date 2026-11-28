# 0023 — Nel motore generico solo le analisi che non dipendono da Livorno

**Decisione del proprietario (27/11), completata il 28 e il 29/11** (classificazione, significato di «app di Livorno», condizioni
della speciazione, DLNM, domanda sui controlli negativi). Rivede ADR-0020 per ciò che M1.9 farà passare a `runs`.

## Contesto

La milestone M1 prevedeva Livorno completo dal comando unico (criterio 1 e M1.9). Alcune analisi della pipeline non dipendono da
requisiti che ogni studio può avere, ma dal caso (misura e proposta del 16/10, `roadmap/MILESTONE-M1.md` §6). La decisione era
rimandata a dopo MA.5.

## Alternative

- **Tutte le analisi nel motore** (piano precedente): un solo percorso, ma soglie, scenari e colonne di Livorno da generalizzare, ciascuna
  con una scelta di metodo.
- **Solo le analisi che non dipendono dal caso**: meno lavoro, due percorsi da mantenere.

## Decisione

Nel motore generico entrano solo le analisi che non dipendono da Livorno; le altre restano nell'app di Livorno. Il passaggio di
Livorno al metodo di Hobday, con l'aggiornamento del golden master, resta in M1.9 (ADR-0019).

## Completata il 28/11

- Restano fuori tre analisi: dose termica, controllo negativo, forecast. Entrano le altre dodici, compresa la speciazione del rame per
  gli studi che dichiarano il rame come contaminante, come in D7 (approvata il 2/10). La proposta di lasciarla fuori è scartata.
- «App di Livorno» è l'app del lavoro (`paper/mpb-2026`).
- Condizioni della speciazione oltre al rame dichiarato: decise il 29/11 (sotto).

## Completata il 29/11

- La speciazione del rame si esegue solo se: un valore più basso della risposta è peggiore (`adverse_direction: decrease`), l'unità è
  una concentrazione, e lo studio dichiara, in un campo nuovo, prove in acqua naturale del sito; senza un calo della risposta la quota
  attribuita al pH non si riporta. Serve anche nello studio di Livorno, e l'app deve chiedere il contaminante.
- **Il campo dell'acqua di Livorno resta non dichiarato** finché i coautori non rispondono alla domanda del proprietario.
- Il DLNM resta nella pipeline di Livorno.
- La domanda sui controlli negativi esce dal piano dell'app (M1.15).

## Conseguenze

Criterio 1 e riga M1.9 riscritti; classificazione ed effetti in `roadmap/MILESTONE-M1.md` §6. La baseline delle ondate è decisa in
ADR-0024. Finché il campo dell'acqua non è dichiarato, la speciazione di Livorno non può passare dal motore generico e i suoi file
restano prodotti dalla pipeline di Livorno, e il criterio 1 e M1.9 per la speciazione dipendono da quella risposta (deduzione dalle
due decisioni). Nessun codice cambia con questa decisione.
