# 0027 — Il ritiro dell'analysis-forecast `202511`: successore della temperatura, soglia della verifica, mesi incompleti

**Decisioni del 31/12/2026, prese dal metodologo per delega del proprietario** («vai avanti in autonomia con agenti per
decisioni»), tutte **PROVVISORIE** finché il proprietario non le conferma. Issue #88, PR #92. Reversibili; **nessun numero di
Livorno cambia** (golden master invariato; `data/`, `results/` e le fixture non sono toccati).

## Contesto

Il 12/1/2027, 13:00 UTC, Copernicus ritira la versione `202511` dei prodotti analysis-forecast del Mediterraneo, che
l'aggiornamento mensile (`scripts/fetch_copernicus_update.py`, job `update_ec50.yml` il 5 del mese) usa come ripiego quando il
multiyear non ha ancora il mese. Salinità, O₂, pH e CO₂ hanno un successore (`202611`) con lo stesso identificativo, e nei log
del 5/12 il toolbox lo ha scelto da sé; la temperatura ha un identificativo nuovo (`…phy-temp_anfc…` invece di `…phy-tem_anfc…`,
mensile e giornaliero). Il primo job dopo il ritiro è quello del 5/2/2027.

Misura del 29/11 (servizio pubblico WMTS senza credenziali, riquadro di Livorno, 9 celle di mare; metodo controllato sul
multiyear contro `data/env_copernicus.csv` entro 1e-6): fra successore e versione in ritiro la media del riquadro differisce fino
a 0.62 °C (mensile, 2024-11 → 2026-10; media −0.06) e 0.40 °C (giornaliero, il 15 di ogni mese); un singolo valore fino a 1.17 e
1.88 °C. Grandezza, unità, profondità, griglia e celle di mare coincidono. Il multiyear sta sopra entrambe, in media di 0.25 °C
sulla `202511` e 0.31 sulla `202611`.

Prima di questa decisione, se una variabile non arrivava e un'altra sì, lo script scriveva il mese con la cella vuota e non lo
chiedeva più; per la temperatura `common.load_data` riempie poi la cella con la media mensile della SST, senza dirlo.

## Decisioni

- **D1a. Il successore, malgrado il salto (PROVVISORIA).** Script mensili e catalogo usano gli identificativi della `202611`.
  *Perché:* dal 12/1 la `202511` non esiste più, quindi non c'è un'alternativa con i valori di oggi; il salto tocca solo i mesi che
  il multiyear non ha ancora (per la temperatura, nessuno dei mesi di cui restano i log: 2026-07 → 2026-10), e in media quei mesi
  differiscono già dal multiyear (0.25 e 0.31 °C) più di quanto le due versioni differiscano fra loro (−0.06 °C; il massimo, 0.62,
  non è confrontato con un massimo fra multiyear e analysis-forecast). Il file cresce solo in coda: un mese preso dal ripiego non
  è poi sostituito dal multiyear, quindi un salto dovuto al cambio di versione resterebbe (difetto che c'era già, da proporre come
  issue). *Alternative scartate:* tenere
  l'identificativo in ritiro (dal 12/1 il ripiego della temperatura fallisce sempre); nessun ripiego per la temperatura (stesso
  effetto, ma per scelta).
- **D1b. Soglia della verifica del successore (PROVVISORIA).** `scripts/verify_download.py` fallisce se la media del riquadro
  differisce dalla versione in ritiro di 5.6 °C (mensile) o 3.6 °C (giornaliero) o più, e riporta sempre le differenze (anche del
  singolo valore). Le soglie seguono la regola di ADR-0021 per l'intervallo da 2023-06: la variazione più grande fra tempi
  consecutivi del file che lo script scrive (`data/env_copernicus.csv` 5.58 °C, `data/sst_daily.csv` 3.55 °C, arrotondate per
  eccesso; la mensile è la stessa di ADR-0021 per la temperatura). Fermano solo un errore grossolano; unità, grandezza, griglia,
  tempi e celle di mare restano controllati a parte, senza tolleranza. **Limite detto:** è controllato solo lo scarto più grande
  della media del riquadro; uno scarto sistematico (la media di `mean_box`, riportata) sotto 5.6 o 3.6 °C passa, e la soglia è
  circa nove volte il salto misurato: coglie poco più di ciò che colgono già unità e grandezza. Una soglia sullo scarto medio,
  fissata senza guardare i dati, è una possibile aggiunta che resta al proprietario. *Perché:* la differenza fra le versioni è nota e non è un
  errore; una soglia presa da una regola già decisa non è tarata sui valori appena visti. *Alternativa scartata:* una soglia stretta
  sulla media del riquadro, per esempio 1 °C: coglie più errori, ma è scelta guardando 0.62 e 0.40.
- **D1d. Un mese senza tutte le variabili non si scrive (PROVVISORIA).** Lo script mensile scrive un mese solo se tutte e cinque
  le variabili hanno un valore, e solo dopo i mesi che lo precedono; altrimenti non lo scrive, né scrive i mesi dopo, così il giro
  successivo lo richiede, ed esce con stato 3 dopo aver scritto i mesi completi prima (anche un mese che arriva senza alcun valore
  è riportato). Se nessuna variabile dà niente (il mese non è ancora pubblicato) non scrive niente ed esce con 0, come prima. In
  `update_ec50.yml` solo lo stato 3 lascia proseguire il job, così l'EC50 e i mesi scritti vengono comunque committati, e un
  ultimo passo lo fa fallire; ogni altro errore dello script ferma il job come prima. Un job programmato fallito è notificato da
  GitHub a chi ha modificato per ultimo la pianificazione (il proprietario, se le sue impostazioni lo consentono); dal giorno dopo
  i giri quotidiani tornano verdi, quindi è l'unico segnale (`tests.yml` usa invece una issue con menzione). *Perché:* «un errore non si filtra in silenzio» e «un dato mancante resta mancante»
  (COME_SI_LAVORA §2); la cella vuota spariva nei risultati. *Costo, voluto:* se un prodotto smette di esistere, il file smette di
  avanzare per tutte le variabili, e lo si vede; e un prodotto pubblicato in ritardo rispetto agli altri fa fallire il job senza
  un vero guasto (il messaggio non distingue i due casi). *Alternativa scartata:* scrivere la cella vuota e solo avvisare (l'avviso nel log
  di un job verde non lo legge nessuno).

## Conseguenze

- Fino al 12/1 `verify_download.yml` può confrontare le due versioni; dopo, controlla il successore da solo (unità, grandezza,
  valori, numero di tempi). Il lancio è del proprietario.
- D1c, che cosa portare sul branch del lavoro, resta del proprietario (ADR-0009): il job di quel branch esegue la propria copia
  dello script mensile, con l'identificativo in ritiro.
- Il caso «nessuna variabile dà niente» resta indistinguibile da «il mese non è ancora pubblicato»: se tutti i prodotti
  sparissero insieme, il file smetterebbe di avanzare senza errore. Non è stato cambiato.
- **Il riempimento silenzioso della temperatura non è tolto del tutto.** Un mese non scritto entra comunque in
  `data/data_extended.csv` se l'EC50 va oltre la fine del file ambientale (`scripts/build_dataset.py` costruisce l'indice fino
  all'ultimo mese dei due), con salinità, O₂, pH e CO₂ vuoti e la temperatura riempita dalla media mensile della SST
  (`build_dataset.py` e `common.load_data`), come già oggi per i mesi dopo la fine del file. Correggerlo cambia numeri: resta fuori
  da questa decisione, candidato a una issue.
- La copia confezionata della demo reale (`example_data/livorno_environment/provenance.json`, presa il 27/12) registra
  l'identificativo in ritiro, quello del job che ha scritto il suo file; una copia di un file scritto prima del ritiro può
  registrare l'uno o l'altro, una successiva solo quello nuovo.
