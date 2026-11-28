# 0023 — Nel motore generico solo le analisi che non dipendono da Livorno

**Decisione del proprietario (27/11).** L'elenco delle analisi escluse e il significato di «app di Livorno» sono **da confermare**.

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

## Conseguenze

Criterio 1 e riga M1.9 riscritti; elenco, effetti e punti da confermare in `roadmap/MILESTONE-M1.md` §6. Nessun codice cambia con
questa decisione.
