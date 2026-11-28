# 0023 — Nel motore generico solo le analisi che non dipendono da Livorno

**Decisione del proprietario (27/11), completata il 28/11** (classificazione e significato di «app di Livorno»). Restano da
decidere le condizioni della speciazione del rame, la domanda sui controlli negativi (M1.15) e dove si produce il DLNM. Rivede
ADR-0020 per ciò che M1.9 farà passare a `runs`.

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
- Condizioni della speciazione oltre al rame dichiarato: proposte in `roadmap/MILESTONE-M1.md` §6, **non decise**.

## Conseguenze

Criterio 1 e riga M1.9 riscritti; classificazione, effetti e punti aperti in `roadmap/MILESTONE-M1.md` §6. Prima di M1.9 resta
aperta la voce 21 di ADR-0000 (baseline fissa o mobile). Nessun codice cambia con questa decisione.
