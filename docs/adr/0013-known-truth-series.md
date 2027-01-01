# 0013 — Serie a verità nota: il generatore dichiara ciò che ha fatto, il verdetto sta in un solo posto

## Contesto

L'uscita della fetta verticale (M1.6) è ritrovare un ritardo noto, su coordinate mai usate, senza interfaccia. Serve
una risposta di cui si conosca la dipendenza dalla SST e che abbia i caratteri della serie reale, altrimenti il
criterio verifica una serie facile. Il driver della CCF è l'anomalia mensile della SST (ADR-0012): su di essa si genera.

## Decisione

- **Generatore** (`known_truth.py`, `python -m climate_change_on_sea_urchins.known_truth make`): da una SST giornaliera
  scrive una cartella di studio (formato 2, CSV per prova, SST, `response.manifest.json`).
  `risposta(t) = livello + scala · (√q · z(−anomalia(t−k)) + √(1−q) · z(rumore AR(1) 0.3))`, con `q` la quota di varianza
  del valore mensile (50% di partenza), `k` il ritardo (3: né 0 né multiplo di 12; ammessi da 1 a 12 senza i multipli di
  12) e `z` la standardizzazione sui mesi dove il driver è noto. L'anomalia è quella che calcola il costruttore
  (`anomaly_mean`), non una ricostruzione. Segno negativo: la risposta scende quando la temperatura sale (`adverse_direction:
  decrease`). Una sola fonte di casualità, con il seme come parametro, estratta in ordine fisso: stesso seme, stessi byte.
- **Caratteri della serie reale, misurati sul foglio dei ricci il 16/10** (`ec50_sheets.csv`, 280 mesi): 42% dei mesi senza
  misura, in sequenze di lunghezza media 2.49 (le sequenze di mesi reali 3.4), da 1 a 6 prove per mese (1: 66, 2: 77, 3: 12,
  4: 2, 5: 5, 6: 1). La dispersione fra le prove di un mese (30% della scala) si somma alla quota di segnale, che riguarda il
  valore mensile. L'imputazione è dichiarata come quella di Livorno (finestra 12, 3 punti minimi, 2 passaggi): la CCF non la usa.
  *(29/12: non più dichiarata, e i buchi sono una scelta: vedi «Buchi e imputazione della serie di prova».)*
- **La dichiarazione accanto alla risposta** (`response.manifest.json`: seme, ritardo, quota di segnale, driver e linea di base,
  rumore, caratteri, intervallo dei mesi) è copiata in `run.json` (`response_manifest`) da `ccsu-run-study`, che non sa nulla di
  serie sintetiche: copia la dichiarazione di qualunque risposta che ne abbia una. Il risultato porta con sé ciò che si
  doveva trovare.
- **Verdetto** (`known_truth.verify`, `…known_truth verify RUN_DIR`, uscita 0 se ritrovato): il massimo di |r| sui ritardi
  eseguiti cade sul ritardo noto, con il segno atteso (`r_toward_adverse` > 0) e p corretto BH < 0.05 a quel ritardo. Gli altri
  ritardi che superano BH sono riportati. Scrive `verification.json`.
- **A mano, con credenziali** (`scripts/verify_slice.py`, workflow `verify_slice.yml`, etichetta `verifica-fetta` o avvio manuale,
  stesse precauzioni di `verify_download.yml`): su due punti mai usati dal progetto (Adriatico centrale 42.5N 15.0E, Ionio
  38.5N 18.5E) scarica la SST vera, genera con tre semi, esegue `ccsu-run-study` e verifica. Provato senza rete con un
  sostituto del download (`tests/test_verify_slice_script.py`).

## Misura (16/10, fixture di Livorno, generatore → `ccsu-run-study` → verdetto, 100 semi per caso)

| Quota di segnale | Ritardo | Ritrovato | Massimo di \|r\| sul ritardo | Altri ritardi BH<0.05 (media) |
|---|---|---|---|---|
| 0 (indipendente) | 3 | 0 | 5 | 0.09 (6 casi su 100 con almeno un ritardo) |
| 20% | 3 | 68 | 94 | 0.18 |
| 50% | 3 | 100 | 100 | 0.20 |
| 80% | 3 | 100 | 100 | 0.45 |
| 50% | 7 | 99 | 99 | 0.30 |
| 50% | 11 | 99 | 100 | 0.19 |

Con una risposta indipendente i 6 casi su 100 con un ritardo significativo sono il limite già registrato (ADR-0000 voce 20).

## Buchi e imputazione della serie di prova (29/12, PROVVISORIO)

Decisioni del metodologo (B5a, B5b), **PROVVISORIE** in attesa della conferma del proprietario; solo motore e app generici
(`known_truth` e le demo non sono sul percorso della pipeline di Livorno).

- **I buchi sono una scelta** (B5a): `make_study(..., gaps="like_monitoring" | "none")`. Il predefinito resta con i buchi misurati
  sul foglio (sopra), su cui sono misurati i controlli di questo ADR, di ADR-0012 e la riga dei limiti del passo 3; `"none"` misura
  ogni mese in cui il driver è noto, con le **stesse prove** (le estrazioni sono le stesse e nello stesso ordine: un mese ha le stesse
  prove in entrambi i casi). La scelta è nella dichiarazione (`missing.gaps`; con `"none"` una nota al posto dei caratteri del
  foglio). Nel passo 2 della serie di prova un pulsante a scelta, con i buchi come predefinito; l'aiuto elenca le parti che vogliono
  una lunga corsa di mesi misurati della risposta, con i minimi letti dalle costanti dei moduli (mappatura convergente e wavelet 96
  mesi, ARDL 5(L+5) = 85 con i ritardi predefiniti, segnali precoci 60, stazionarietà della risposta 48, correlazioni della risposta
  36, decomposizione 24). **Misura del metodologo** (temperatura della demo sintetica, 300 simulazioni per caso): ritardo noto trovato
  100% in entrambi i casi; serie senza effetto con almeno un ritardo oltre BH 12,0% con i buchi e 14,0% con ogni mese misurato;
  serie con un solo ritardo e un ritardo in più lasciato senza segno dalla regola dell'eco 22% e 34%. Per questo i buchi restano il
  predefinito. `verify` non cambia.
- **Nessuna imputazione dichiarata** (B5b): la serie di prova si comporta come un file caricato, perché il passo 2 non offre
  imputazione (ADR-0017, confermato dal proprietario il 21/10); una demo che mostra mesi «riempiti» che l'utente non può avere
  sarebbe fuorviante. Il verdetto non può cambiare (la CCF usa le coppie di mesi reali consecutivi comunque): `ccf.csv` della demo è
  identico byte per byte con e senza la dichiarazione di prima (verificato da un test). Con i buchi la risposta non è più
  decomposta e non ha il test del trend (la sua corsa più lunga di mesi misurati è di 13 mesi, sotto 24) ed è esclusa dalle
  correlazioni (sotto 36); le due parti spente lo dicono con il motivo che il motore già scrive. Con ogni mese misurato tornano.
- *31/12: B5a e B5b **confermate per delega del proprietario** (ADR-0025, voce 18).*

## Conseguenze

- Il criterio non dipende dalla fortuna di un seme: i test usano otto semi fissi per caso e la misura sopra dice la quota attesa.
- Il generatore chiede una SST con la linea di base per intero; scaricare dalla data d'inizio della linea di base (nota di M1.14).
- Sul segnale al 20% il ritardo si ritrova in due casi su tre: è il limite di potenza con circa 100 coppie, non un difetto.
