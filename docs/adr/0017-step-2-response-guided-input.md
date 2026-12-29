# 0017 — Passo 2 dell'app: la risposta si chiede, non si indovina

## Contesto

Il passo 2 dei propri dati (MA.3) porta nell'app la serie di risposta: un CSV che l'utente carica, oppure una serie di
prova a ritardo noto. Il lettore (M1.3, ADR-0011) rifiuta ciò che non coincide con la dichiarazione e `suggest_format`
dice che cosa il file sembra; l'app deve chiedere all'utente, non decidere per lui: `01/02/2020` è il primo febbraio o il
2 gennaio, e un decimale con la virgola letto come punto sposta i valori senza segno.

## Decisione

- **Ogni domanda sul formato parte senza risposta** (separatore, colonna della data, colonna del valore, separatore decimale,
  formato della data) e il pulsante di costruzione le richiede tutte. L'app mostra che cosa il file *sembra* (separatore dalla
  prima riga, decimale dalle cifre, i formati di data che leggono tutto il file) e, se la data è ambigua, lo dice («solo tu sai
  quale»). Un separatore sbagliato si nota subito: l'intestazione risulta di una colonna sola. *(29/12: rivisto in via
  **PROVVISORIA**, in attesa della conferma del proprietario, che aveva confermato questo ADR il 21/10: le risposte che il file
  decide senza dubbio partono scelte; vedi «Emendamento del 29/12».)*
- **Le domande della specifica**, tutte senza risposta preimpostata: che cosa contiene una riga (una misura, da mediare nel
  mese, oppure un valore già mensile), nome, unità, natura della grandezza, verso in cui il valore si muove quando gli
  organismi stanno peggio, estremi dell'intervallo (facoltativi). Nome e unità sono limitati a caratteri semplici (finiscono in
  messaggi resi come Markdown).
- **Il risultato è una cartella di studio** nella sessione: `study.yaml` formato 2 scritto con `yaml.safe_dump` e riletto con il
  caricatore dello studio (ogni validatore), `response.csv` (i byte caricati, con nome fisso: il nome del file caricato non
  decide niente), la SST e il suo manifest. `ccsu-run-study` la esegue (passo 3, MA.4). Il file `study.yaml` è scaricabile.
- **Il testo che viene dal file** (le celle citate nei problemi del lettore) si mostra come codice, mai come Markdown.
  Il limite di dimensione è doppio: il widget di caricamento rifiuta oltre 10 MB (`server.maxUploadSize` in
  `.streamlit/config.toml`; il valore predefinito di Streamlit è 200 MB) e l'app lo ricontrolla; le righe sono limitate dal lettore
  alla costruzione. L'intestazione è limitata a 200 colonne di al più 100 caratteri.
- **La serie di prova** usa `known_truth` (ADR-0013) sulla SST appena scaricata: seme, ritardo e quota di segnale sono
  mostrati e modificabili; è dichiarata «un controllo dello strumento, non una misura».
- `response_csv.decode_text` è la decodifica e il controllo del lettore, estratti perché l'app legge il file prima di chiedere
  (stesso comportamento, stessi messaggi).

## Che cosa il passo 2 non offre ancora (confermato dal proprietario il 21/10)

Risoluzione solo **mensile** (le date di un file per misura possono avere il giorno, ma la serie di studio è mensile),
**nessuna imputazione** (assente salvo dichiarata, D8; la CCF non la usa), colonne dei controlli e risoluzione giornaliera
assenti. **Alternative:** offrirle ora (rifiutata: ogni scelta è metodo e va nella specifica con il suo motivo, e il
piano le assegna a M1.15). Reversibile, nessun effetto su Livorno. *(29/11: la domanda sui controlli è tolta dal piano, ADR-0023.)* *(26/12: riaperta in via PROVVISORIA, in attesa della conferma esplicita del proprietario: le colonne dei controlli si scelgono nelle opzioni avanzate del passo 2, PR #105, perché `negative_control` è entrato nel motore il 24/12, ADR-0025. Resta esclusa l'imputazione.)* *(26/12: le colonne dei controlli restano nelle opzioni avanzate, attive solo con una riga per prova, con l'aiuto che dice che cosa sono e che cosa no; PROVVISORIO, deciso dal metodologo il 26/12, ADR-0025.)*

## Valori che sembrano codici di «mancante» (21/10)

Un mancante scritto come numero (-999, -9999, 99, 0, o un riempitivo ripetuto) sarebbe letto come misura vera, e il lettore non può
saperlo. Nel passo 2, **dopo** che l'utente ha scelto il separatore decimale (non si presume niente) e la colonna del valore,
`response_csv.missing_code_suspects` cerca tre cose e l'app le mostra come **avviso, mai come rifiuto**, con i conteggi e le prime
righe: un valore fra i codici abituali (±99999, ±9999, -999, -99, 99, 999) fuori dall'intervallo degli altri valori e più lontano
di tre scarti (l'intervallo interquartile, almeno il 5% della mediana), oppure un codice negativo in una colonna dove gli altri
valori sono tutti non negativi, oppure un codice negativo che compare almeno due volte (un 99 ripetuto, in percentuali e conteggi,
è un dato normale); zeri esatti in almeno il 5% dei valori (e almeno 3); un valore che riempie almeno il 20% di una colonna
continua (almeno 5 righe, più di 5 valori distinti, non tutti interi: i conteggi e le percentuali si ripetono legittimamente).
Servono almeno 4 numeri. Un codice positivo dentro una grande dispersione di valori grandi non si trova: è un indizio, non una
prova. Il testo dell'avviso contiene solo numeri e numeri di riga, mai testo del
file. Le soglie sono scelte non misurate su dati veri e si possono correggere. (Dopo la rilettura indipendente: tolti i falsi allarmi
su 99 ripetuto e su colonne quasi costanti, aggiunto il codice negativo certo, soglie coperte da test su entrambi i lati.)

## Dopo la rilettura indipendente

- Un file con una virgoletta mai chiusa non fa più cadere l'app (`csv.Error` è un problema del file con la riga); una data fuori
  dagli anni 1678–2261 che pandas può tenere è un problema con la sua riga (prima era un errore non catturato o un messaggio
  senza riga).
- Lo studio non è detto «pronto» se la serie non ha mesi nel periodo della temperatura o ha meno coppie di mesi consecutivi
  (10) di quelle che il comando richiede: si dice quante ne ha e che nessun ritardo si potrà provare. I conteggi sono dei soli
  mesi con un valore.
- Lo studio costruito resta legato alle risposte e al file che lo hanno prodotto: se cambiano, lo si dice («costruiscilo di
  nuovo»); un nuovo download del passo 1 lo toglie. La serie di prova si fa sotto il lock globale (rilevamento delle ondate) e
  rifiuta un seme negativo; una serie con un buco nel passo 1 ferma il passo 2 con il motivo.
- Test aggiunti per ogni domanda obbligatoria (decimale, riga, formato della data, natura, verso), per le opzioni (intervallo,
  «aumenta», «già mensile», tabulazione), per il secondo file e per la ricostruzione fallita.

## Emendamento del 29/12: le risposte che il file decide (PROVVISORIO, in attesa della conferma del proprietario)

Deciso dal metodologo (E7) e scritto qui, non fatto attorno a questo ADR: rivede «ogni domanda sul formato parte senza risposta»,
che il proprietario aveva confermato il 21/10; **resta PROVVISORIO finché il proprietario non lo conferma**. Lo spirito resta: i due
pericoli nominati nel contesto (`01/02/2020`, una virgola decimale letta come punto) restano domande.

- **Si preselezionano solo le risposte che non possono essere ambigue** (`response_csv.suggest_format`, chiave `preselect`):
  il **separatore** solo se nella prima riga compare uno solo dei candidati (`,` `;` tabulazione `|`; gli altri zero volte); il
  **separatore decimale** solo se ogni valore della colonna con un segno decimale usa lo stesso, e non quando tutti hanno esattamente
  tre cifre dopo il segno (`1,234` può essere un separatore delle migliaia), né con valori senza segno, con entrambi i segni o con
  forme come `1.234,5`, né quando è il carattere scelto come separatore delle colonne; il **formato della data** solo se esattamente
  uno dei formati candidati legge tutte le date (con più di uno resta «solo tu sai quale»; un anno di due cifre non ne soddisfa
  nessuno, perché ogni formato chiede l'anno di quattro cifre). Le colonne si leggono con il separatore che la pagina ha (scelto o
  preselezionato), non con quello indovinato dall'intestazione.
- **Ogni valore preselezionato** è mostrato nel suo widget con la didascalia «detected from the file — check it» (finché resta
  quello) e si può cambiare; il valore preselezionato è parte della chiave del widget, quindi se cambia (un'altra colonna) la
  domanda riparte da ciò che il file decide, mai dalle risposte date per un altro file.
- **Anteprima**: con separatore, colonne, decimale e formato della data, le prime 5 righe come saranno lette (`response_csv.preview_rows`,
  le stesse funzioni del lettore): data e valore come nel file e come letti, e il motivo di una cella o di una riga (numero di campi
  diverso dall'intestazione) che il lettore rifiuta. È una
  tabella, mai Markdown.
- **Restano senza risposta** le colonne della data e del valore e tutte le domande della specifica (che cosa contiene una riga,
  nome, unità, natura, verso), come prima.
- **Motivo:** un separatore sbagliato si vede subito (lo dice già questo ADR: l'intestazione diventa una colonna sola); il danno
  vero viene solo da date e decimali ambigui, che restano senza risposta.
- **Test:** ogni caso non ambiguo è preselezionato; ogni caso ambiguo no (date giorno/mese, valori come `1,234`, anni di due cifre,
  un'intestazione con `;` e `,`), sia nella funzione sia nella pagina; ciascuno visto fallire su un sabotaggio, tranne gli anni di
  due cifre, che nessun formato candidato legge (il test lo fissa, non c'è un controllo a parte da sabotare).

## Conseguenze

- Una persona che carica un CSV risponde a circa dieci domande: è il prezzo di non leggere niente in silenzio.
- Il test dell'app verifica che le domande non abbiano risposta preimpostata e che ogni risposta sbagliata sia rifiutata con il
  motivo e prima di scrivere lo studio; `streamlit.testing` non può caricare un file vero, quindi i test sostituiscono
  `st.file_uploader`.
