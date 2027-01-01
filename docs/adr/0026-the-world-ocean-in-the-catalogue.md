# 0026 — L'oceano di tutto il mondo nel catalogo: il prodotto mediterraneo prima, uno globale per il resto

**Richiesta del proprietario (25/12/2026), che rivede la decisione D1 di M1** («Solo Mediterraneo … coordinate fuori copertura
rifiutate al passo 1»): «sarebbe bello supportasse tutto il mondo». Le scelte tecniche marcate **PROVVISORIA** sono dell'assistente e
attendono il proprietario. Reversibile; **nessun numero di Livorno cambia**: per ogni punto del Mediterraneo dataset, variabili,
profondità, unità e valori sono quelli di prima (golden master senza deriva; i test delle voci mediterranee restano).

## Contesto

Il catalogo (`catalog.py`) aveva per ogni variabile un solo prodotto, quello mediterraneo di Livorno (MEDSEA, 1/24°); un punto fuori
dal suo riquadro era rifiutato al passo 1, nel download e nel file di studio. Copernicus Marine pubblica per le stesse grandezze
prodotti globali, con la stessa licenza del servizio e lo stesso toolbox; servono solo i loro identificativi, le unità e i domini.

## Decisione

- **Ogni voce del catalogo ha una lista ordinata di prodotti.** I campi della voce restano quelli del prodotto mediterraneo, invariati;
  `other_sources` aggiunge il prodotto globale. La voce porta anche `product` (l'identificativo del prodotto Copernicus) e
  `resolution` (il passo della griglia, come lo legge l'utente). Valori letti dal catalogo pubblico Copernicus il **25/12/2026** con
  `copernicusmarine.describe` 2.3.0, **senza credenziali** (copertura temporale letta lo stesso giorno, non scritta nel codice: la si
  legge sempre dal catalogo quando serve):

  | Voce | Mediterraneo (invariato) | Globale | Passo | Primo giorno (25/12) | Unità nativa | Profondità |
  |---|---|---|---|---|---|---|
  | `sst_daily` | `cmems_mod_med_phy-temp_my_4.2km_P1D-m` (MEDSEA_MULTIYEAR_PHY_006_004) | `METOFFICE-GLO-SST-L4-REP-OBS-SST` (SST_GLO_SST_L4_REP_OBSERVATIONS_010_011, OSTIA), poi `METOFFICE-GLO-SST-L4-NRT-OBS-SST-V2` | 0.05° | 1981-10-01 (fino al 2026-06-30) | K | nessun asse (temperatura di fondazione) |
  | `temperature_monthly` | `cmems_mod_med_phy-temp_my_4.2km_P1M-m` | `cmems_mod_glo_phy_my_0.083deg_P1M-m` (GLOBAL_MULTIYEAR_PHY_001_030), poi `cmems_mod_glo_phy-thetao_anfc_0.083deg_P1M-m` | 1/12° | 1993-01 | °C | 0–10 m (8 livelli, 0.49–9.57 m) |
  | `salinity_monthly` | `cmems_mod_med_phy-sal_my_4.2km_P1M-m` | stesso dataset, `so`; poi `cmems_mod_glo_phy-so_anfc_0.083deg_P1M-m` | 1/12° | 1993-01 | 1e-3 | 0–10 m |
  | `ph_monthly` | `cmems_mod_med_bgc-car_my_4.2km_P1M-m` (MEDSEA_MULTIYEAR_BGC_006_008) | `cmems_mod_glo_bgc_my_0.25deg_P1M-m` (GLOBAL_MULTIYEAR_BGC_001_029), poi `cmems_mod_glo_bgc-car_anfc_0.25deg_P1M-m` | 0.25° | 1993-01 | 1 | 0–10 m (8 livelli, 0.51–9.82 m) |
  | `o2_monthly` | `cmems_mod_med_bgc-bio_my_4.2km_P1M-m` | stesso dataset, `o2`; poi `cmems_mod_glo_bgc-bio_anfc_0.25deg_P1M-m` | 0.25° | 1993-01 | mmol m-3 | 0–10 m |
  | `co2_monthly` | `cmems_mod_med_bgc-co2_my_4.2km_P1M-m` | stesso dataset, `spco2`; poi `cmems_mod_glo_bgc-co2_anfc_0.25deg_P1M-m` | 0.25° | 1993-01 | Pa | nessun asse |

  Il prodotto mediterraneo comincia nel 1987 (fisica) e nel 1999 (biogeochimica). Il dataset multiyear della fisica globale arriva oggi
  a 2026-10, quello della biogeochimica a 2026-10, OSTIA a 2026-06-30.
- **Conversioni nominate in un punto solo.** `Conversion` ha ora anche `offset` (valore × fattore + offset): `KELVIN_TO_CELSIUS`
  (fattore 1, offset −273.15) per OSTIA; `PA_TO_UATM` è la stessa costante del CO₂ mediterraneo, ora condivisa dalle due voci. Il
  download le applica in `download._converted`, dopo la media, e una sola volta; senza conversione i valori non sono toccati (nessuna
  moltiplicazione per 1 né somma di 0 nel percorso mediterraneo della SST). Il manifest registra la conversione (l'offset solo se c'è).
- **Una sola funzione sceglie il prodotto**: `catalog.source_for(voce, lat, lon)` dà il primo prodotto il cui riquadro contiene il punto
  e i cui `excludes` non lo contengono, o `None`. La longitudine è riportata a −180…180 (`wrap_longitude`, come fa la mappa): un clic su
  un'altra copia del mondo è lo stesso punto. I domini globali sono scritti −180…180 in longitudine (le griglie si chiudono su sé
  stesse), −80…90 in latitudine per i modelli, ±89.975 per OSTIA. `covers()` resta com'era: dice solo il riquadro del prodotto della voce.
- **PROVVISORIA: due mari esclusi dal riquadro mediterraneo** (`MED_EXCLUDES`), perché quel riquadro contiene mari che il prodotto non
  modella e che Copernicus serve con altri prodotti regionali: Mar di Marmara e Mar Nero (lat 40.0–46.0, lon 26.7–36.3) e Golfo di
  Biscaglia (lat 42.0–46.0, lon −6.0 – 0.0, fino all'estuario della Gironda, 0.8° W; il Golfo del Leone, a est di 3° E, resta
  mediterraneo). Un punto lì prende il prodotto globale. I riquadri sono larghi dalla parte del globale
  (il fondo del Golfo di Saros, a est di 26.7° E, cade nel primo e prende il globale: si perde la risoluzione, non il dato). Non si
  legge una maschera terra/mare: per leggerla servono le credenziali. Fuori da questi due, dentro il riquadro, resta la regola di prima
  (un lago o un punto interno: il download lo rifiuta con il messaggio che non sceglie fra «interno» e «mare non coperto»). *(31/12: **confermata per delega del proprietario**, ADR-0025, voce 8.)*
- **PROVVISORIA: un punto su terra non si sposta.** Il download, come prima, lo rifiuta e nomina la cella di mare più vicina e la sua
  distanza (anche con il prodotto globale); il passo 1 lo dice sotto la mappa. Spostarlo da sé cambierebbe il sito senza dirlo. *(31/12: **confermata per delega del proprietario**, ADR-0025, voce 9.)*
- **PROVVISORIA (metodologo, 26/12): la scatola si allarga sulle griglie grossolane.** Semi-ampiezza effettiva
  h = max(semi-ampiezza dichiarata, metà del passo di griglia della fonte + 1e-6); ogni fonte del catalogo ha il passo in gradi
  (`grid_step_deg`: 1/24 per il Mediterraneo, 0.05 per OSTIA, 1/12 per la fisica globale, 0.25 per la biogeochimica globale). Il
  download costruisce la scatola con h e con h conta le celle dentro e fuori; il manifest registra `box_half_width_deg` e il motivo
  (`box_reason`), il messaggio del passo 1 li dice. Perché: una scatola di 0.1° non contiene nessun centro di cella di una griglia di
  0.25° per circa il 36% dei siti, e il toolbox prende allora la cella più vicina all'angolo sud-ovest della scatola, fino a circa
  0.15° dal sito e fuori dalla scatola. Con h = 0.125001° la scatola contiene sempre la cella più vicina. Tutti i prodotti
  mediterranei, OSTIA e la fisica globale tengono h = 0.1°: le richieste del Mediterraneo sono identiche byte per byte (un test lo
  verifica per ogni voce). Il manifest registra anche in `cells` quante celle il prodotto ha restituito (`returned`, che
  sostituisce `in_box`), quante sono mare con dati, latitudine, longitudine e distanza dal sito di ognuna (`used`, `km`) e quante
  stanno fuori dalla scatola (`outside_box`); i testi dei risultati (limiti del passo 3, provenienza) prendono il passo della griglia
  e la scatola dai manifest, non da una misura scritta a mano. *(31/12: **confermata per delega del proprietario**, ADR-0025, voce 10.)*
- **Download e provenienza.** `download._open_product` usa il prodotto di `source_for`; il manifest della serie dice in `dataset` il
  dataset usato e in `product` identificativo, passo della griglia, unità nativa, primo giorno del prodotto, **che cosa è**
  (`kind`: `model` o `satellite`) e che cosa è il suo valore (`description`: per OSTIA un'analisi satellitare della temperatura di
  fondazione, senza il riscaldamento diurno della superficie e senza profondità; per i modelli la media dei livelli 0–5 m o 0–10 m, o il
  valore di superficie del CO₂, che non ha profondità né nel prodotto mediterraneo né nel globale); `ccsu-download-sst` lo
  stampa; `run.json` porta i manifest come prima, e con essi questi campi; la pagina dei risultati (provenienza) ha le colonne
  prodotto, passo, tipo e che cosa è il valore. Il file di
  studio (formato 2) ha il campo facoltativo `environment[].dataset`: l'app lo scrive con il dataset da cui viene la serie, e il
  caricamento rifiuta un dataset diverso da quello che il catalogo prende per il sito (schema rigenerato).
- **Come prima, solo il prodotto multiyear** (scelta provvisoria di ADR-0021, ora anche per i globali): l'analysis-forecast è nel
  catalogo ma non si scarica. Per un sito globale la SST finisce quindi oggi al 2026-06-30, cinque mesi prima di quella mediterranea.
- **Passo 1.** La mappa mostra il mondo (zoom 2; dal 29/12, #112, si apre invece sul Mar Ionio a scala regionale, zoom 4; *31/12, per
  delega del proprietario, ADR-0025 N5: di nuovo sul mondo, zoom 2, come diceva questo ADR*) e, quando c'è un punto, si centra su di esso (zoom 9, per vedere la scatola): il
  riquadro mediterraneo evidenziato, i due mari esclusi tratteggiati, il limite di 80° S dei modelli. Per il punto scelto, una tabella
  con una riga per variabile: la fonte in parole (per esempio «Mediterranean model 1/24°», «global satellite 0.05°»), il periodo dal
  primo all'ultimo giorno e la nota del primo anno; sotto, che si usa solo la serie rielaborata (multiyear) e non la continuazione in
  tempo quasi reale. Identificativi, dataset e che cosa è ogni valore stanno in un riquadro da aprire. Le coperture si leggono dal
  catalogo una volta per sessione, e il client vero descrive ogni dataset una volta sola per tutte le sue variabili (la descrizione,
  pubblica, è della sessione). La baseline proposta viene dalla SST del punto (1991–2020 con OSTIA) e segue il punto finché l'utente
  non la cambia. **La baseline si controlla sul primo giorno della SST di quel punto** (ADR-0016: almeno 10 anni; ADR-0024): con OSTIA 1991–2020 si può (primo anno intero 1982); una variabile mensile il cui
  prodotto comincia dopo il primo anno della baseline (il globale nel 1993) lo dice nella sua frase: i mesi prima resteranno senza
  valore, come già diceva la nota del download; nulla si accorcia in silenzio.
- **PROVVISORIA: cosa le analisi assumono e un sito del mondo può non rispettare** si dice al passo 1, dalle note del registro
  (`analyses.py`, ADR-0020): fuori dal Mediterraneo la nota della speciazione del rame (sotto); nell'emisfero sud, le analisi annuali,
  il cui anno può cominciare a luglio (sotto). La frase si costruisce dalle note del registro, e segue i loro cambiamenti. La batteria
  di robustezza, dopo F1, prende i tre mesi più caldi della climatologia della baseline: non dipende dall'emisfero.
- **PROVVISORIA (decisa dal metodologo il 26/12): l'anno delle ondate e i nomi delle stagioni**, solo nel motore generico; sostituisce
  il punto che restava aperto (le analisi per anno solare e le stagioni dell'emisfero nord, dette a un sito del sud).
  - Le analisi annuali del motore (`mhw_lag_annual`, `mhw_annual_changepoint`, le serie annuali delle ondate e le medie annuali delle
    variabili di `regime_shift`, i grafici per anno del pannello delle ondate, la dose termica) usano un **anno delle ondate**: comincia
    a luglio se il singolo mese più caldo della climatologia mensile della baseline (la stessa di `mhw_robustness.warmest_months`)
    cade fra novembre e aprile, a gennaio altrimenti; a parità, il primo mese. Una stagione calda dichiarata
    (`analysis.mhw_lags.warm_season_months`) non sposta l'inizio: lo spostano solo la climatologia o il campo facoltativo
    `analysis.annual.year_start_month` (1–12), che sostituisce la regola (nell'app, l'opzione avanzata «First month of the year of
    the yearly analyses»). In un sito tropicale poco stagionale il mese più caldo, e con esso l'inizio, può cambiare fra mesi vicini,
    ma lì nessuna estate viene divisa. (Regola rivista dal metodologo il 26/12, dopo la rilettura della PR: la prima formulazione
    guardava i tre mesi più caldi o la stagione dichiarata.)
  - Un evento appartiene all'anno del suo primo giorno, come fa `mhw_detection.to_annual` per anno solare; un anno è completo quando la
    SST giornaliera ne copre i dodici mesi; la media annuale della risposta è sullo stesso anno. Un anno si chiama con l'anno in cui
    comincia, scritto «2004–05» quando non comincia a gennaio; `analysis.annual.years` indica anni delle ondate.
  - Le uscite scrivono `year_start_month` e `year_start_basis` («declared» o «derived from the warmest month»), anche in `run.json`
    (`parameters.heatwave_year`); le note dell'analisi lo dicono quando l'anno non comincia a gennaio, con il mese più caldo e la
    baseline. Un pannello di un'esecuzione senza questi campi ripiega sull'anno solare.
  - **Nullo dell'analisi SEA** (`mhw_lag_extra`, solo nel motore): gli spostamenti del nullo stagionale si raggruppano per anno delle
    ondate (gli eventi di un'estate australe si spostano insieme), e così `null_draws_onto_event_years` e `null_edge_years`;
    `sea` scrive `year_start_month`. Con l'inizio a gennaio il risultato è identico byte per byte. È una **ricontrollata** su
    simulazione, non una ricalibrazione (`NULL_WINDOW_YEARS` resta 5): quota di p grezzi < 0.05 senza effetto,

    | Caso | Raggruppamento per anno solare | Per anno delle ondate |
    |---|---|---|
    | Sud, con trend | 1.6% | 1.2% |
    | Sud, senza trend | 1.4% | 1.1% |
    | Nord (controllo) | 1.2–1.7% | 1.2–1.7% |

    In nessuna replica un ritardo supera BH (misura del metodologo, 26/12). *(31/12: **confermata per delega del proprietario**, ADR-0025, voce 11.)*
  - **Dose termica** (`thermal_legacy`, solo `run_in_study`): gli anni sopra la soglia (`MIN_YEARS_ABOVE` = 2) sono anni delle ondate
    distinti, quindi un'estate sopra soglia a cavallo del capodanno conta una volta; `years_above_threshold` ne porta le etichette.
  - Restano come sono: la media annuale dell'indice PC1 nel pannello di `regime_shift` (per anno solare, solo un'immagine), il
    `mhw_annual.csv` del dataset per anno solare, le etichette fitte sull'asse degli anni.
  - Le stagioni del modello a effetti misti del motore si chiamano con i loro mesi (Dec–Feb, Mar–May, Jun–Aug, Sep–Nov), non
    Winter/Spring/Summer/Autumn; il modello si stima sugli stessi codici di prima e cambiano solo i nomi scritti.
  - Non cambiano `mhw_detection.to_annual`, il `mhw_annual.csv` del dataset, `_season_of` e `FORMULA` di Livorno. Uno studio del nord o
    del Mediterraneo ha gli stessi numeri di prima (verificato su quattro studi sintetici: ogni CSV identico byte per byte, ogni JSON
    identico tolti i campi aggiunti e i nomi delle stagioni). Nessun numero di Livorno cambia (golden master).
- **PROVVISORIA (metodologo, 26/12): la speciazione del rame è ammessa ovunque**, alle condizioni di MILESTONE-M1 §6, che non
  cambiano (costanti di Lueker per salinità 19–43 e temperatura 2–35 °C, prove in acqua naturale del sito, …); l'alcalinità non la
  blocca. La nota del registro, l'avviso del passo 1 e i limiti del pannello dicono: alcalinità stimata dalla salinità con il
  rapporto mediterraneo (2600 µmol/kg a 38); la correzione ne dipende appena (±30% di alcalinità sposta il fattore del rame libero
  di meno di 0.2 punti per −0.05 di pH a pH 8.1, 20 °C e salinità 38, e di meno di 0.5 punti in tutto l'intervallo delle costanti:
  misura dell'assistente, il metodologo aveva scritto 0.2 per tutto l'intervallo, ma il caso peggiore è circa 0.34); il rame legato
  alla materia organica, maggiore vicino alle coste e agli estuari, non è modellato. Un test lo misura, e fallirebbe se l'alcalinità
  entrasse come valore assoluto e non nel rapporto. *(31/12: **confermata per delega del proprietario**, ADR-0025, voce 12.)*
- **Verifica sul servizio vero** (`scripts/verify_download.py`, lanciata dal proprietario): il caso del Mar Nero diventa un caso del
  prodotto globale; al suo posto, per il messaggio che non sceglie, un punto interno dentro il riquadro (Anatolia, 39.0° N 33.0° E);
  in più l'Atlantico al largo di Lisbona (38.5, −9.6) e il Pacifico al largo di Monterey (36.6, −122.2), SST dal 2020, e con il terzo
  argomento le cinque variabili mensili nel punto atlantico. Ognuno deve venire dal dataset globale che `source_for` indica e avere
  valori in un intervallo plausibile nell'unità delle analisi (**PROVVISORIO**: largo, ferma solo un errore grossolano come un'unità
  rimasta in kelvin o in pascal). *(31/12: **confermata per delega del proprietario**, ADR-0025, voce 13.)*

## Alternative

- **Mostrare sulla mappa solo il Mediterraneo** (l'alternativa «peggiore» del proprietario): non serve, i prodotti globali esistono.
- **Un prodotto globale per tutti, anche nel Mediterraneo**: cambierebbe i dati e i numeri di Livorno e peggiorerebbe la risoluzione.
- **Leggere la maschera terra/mare** per scegliere il prodotto: servono le credenziali, e il passo 1 sceglie prima di averle.
- **Ripiegare sul globale quando il download mediterraneo rifiuta il punto**: la scelta si vedrebbe solo dopo il download, e la frase
  del passo 1 direbbe un prodotto e se ne userebbe un altro.
- **Spostare il punto di terra sulla cella di mare più vicina**: cambia il sito senza che l'utente lo scelga.

## Conseguenze

- Un sito in qualunque mare fra 80° S e 90° N ha tutte le variabili; a sud di 80° S solo la SST. Il dato globale è più grossolano
  (fino a 0.25°, circa 28 km) e la sua SST è un prodotto satellitare (temperatura di fondazione), non il modello 0–5 m del
  Mediterraneo: un sito può avere variabili da prodotti diversi (per esempio a ovest di −5.54° la fisica mediterranea e la
  biogeochimica globale), e la pagina lo dice variabile per variabile.
- Le scelte del codice fatte per il Mediterraneo restano finché il proprietario non decide (rapporto mediterraneo dell'alcalinità
  della speciazione): sono dette all'utente. Stagioni e anni dell'emisfero nord sono sostituiti dall'anno delle ondate e dai nomi
  per mesi (sopra, PROVVISORIA).
- Per i prodotti globali **non c'è ancora una verifica sul servizio vero**: la danno i casi nuovi di `verify_download.yml`.
- Il dataset analysis-forecast OSTIA e quelli globali non sono usati (come per il Mediterraneo); il ritiro di versioni (#88) li
  riguarderà allo stesso modo.
