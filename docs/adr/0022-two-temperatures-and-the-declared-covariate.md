# 0022 — Due temperature: la serie 0–10 m accanto alla SST, e la covariata di Livorno dichiarata

**Decisione del proprietario (27/11)**, con due scelte **PROVVISORIE** marcate sotto; reversibile, nessun numero di Livorno cambia.

## Contesto

Livorno usa due temperature: la **SST giornaliera** (`thetao`, 0–5 m) per il catalogo delle ondate di calore e per la dose
termica, e la **serie mensile 0–10 m** (`thetao`, media sulle celle di mare della scatola) come covariata delle altre analisi
(`Temperature` in `data/`, da `scripts/fetch_copernicus.py`; `common.load_data` dà a un mese senza valore la media mensile della
SST). Il catalogo aveva solo la prima, e nel motore generico la temperatura mensile è la media mensile della SST (ADR-0020). La
scelta fra le due non si leggeva nel file di studio.

## Decisione

- **Voce di catalogo `temperature_monthly`**, con ciò che lo script di Livorno scarica (prodotto
  `cmems_mod_med_phy-temp_my_4.2km_P1M-m` e il seguente `cmems_mod_med_phy-tem_anfc_4.2km_P1M-m`, variabile `thetao`, profondità
  0–10 m; dei test vogliono l'uguaglianza con `scripts/fetch_copernicus.py` e con `scripts/fetch_copernicus_update.py`, lo script che
  il job esegue: di quest'ultimo si confronta che cosa chiede, non come riduce il cubo a un valore), con il dominio del prodotto
  fisico (letto dal catalogo Copernicus il 28/11). *(29/11, #88: il seguente è ora `cmems_mod_med_phy-temp_anfc_4.2km_P1M-m`,
  versione `202611`; l'identificativo scritto sopra è della versione `202511`, ritirata il 12/1/2027. Le due versioni danno valori
  diversi: sul riquadro di Livorno, 2024-11 → 2026-10, media del riquadro fino a 0.62 °C in valore assoluto, singolo valore fino a
  1.17 °C. Usare comunque il successore, e con quale soglia verificarlo, è deciso in ADR-0027, provvisoria.)* Come le altre voci mensili, l'app scarica **solo il prodotto multiyear** (scelta
  provvisoria di ADR-0021). È **una variabile a sé**, con la propria colonna (`Temperature_0_10m`): **la SST resta com'è**, per
  Hobday, e la nuova serie non la sostituisce mai.
- **PROVVISORIA: nel motore generico nessuna analisi la legge.** Si scarica e sta nel dataset; la temperatura delle analisi resta
  la media mensile della SST. Il registro lo dice (`analyses.IN_DATASET_ONLY`: uno studio che la elenca senza la SST non ha la
  temperatura) e l'app lo scrive al passo 1, quando la si sceglie, e nel risultato. Il formato 2 non ha un campo per scegliere
  la covariata: avrebbe senso solo con un'analisi che la legge (M1.9).
- **Livorno dichiara la covariata** in `study.yaml` (formato 1):

  ```yaml
  temperature_covariate:
    environment_id: medsea-temperature
    missing_months: daily_sst_monthly_mean
  ```

  È una **dichiarazione**: il codice non la legge, fa quello che faceva. Perché non possa dire altro, il formato accetta solo una
  voce di `environment` (una sola con quell'id) il cui fornitore, dataset, variabile e unità sono quelli di `temperature_monthly`, e
  solo quel riempimento; dei test la tengono uguale al codice (`load_data` prende il valore del file e, se manca, la media della
  SST). Non è controllato che il file in `data/` venga da lì: lo dicono gli script, confrontati come sopra. Il formato 2 la rifiuta.
  **PROVVISORIA: il campo è facoltativo** (un altro file di formato 1 senza di esso si carica come prima).
- Oggi il riempimento con la SST non è usato: nessuno dei 285 mesi di `data/data_extended.csv` è senza valore (misura del 28/11).
- **Verifica sul servizio vero:** `scripts/verify_download.py` ha il caso della nuova voce, confrontato con la colonna `Temperature`
  di `data/env_copernicus.csv` nei due intervalli di ADR-0021 (soglia larga 5.6, la variazione mese-mese più grande: 5.58). Sui
  file grezzi del download dell'11/3/2026 (locali, non versionati) la riduzione della pipeline riproduce quella colonna fino a
  2023-05 con massimo 2.4e-6.

## La scelta attuale non cambia

Il proprietario vuole vedere, prima di qualunque cambio, la tabella delle analisi i cui numeri cambierebbero. **Misura del 28/11**
(pipeline Python completa eseguita due volte su copie della fixture congelata, la seconda con `Temperature` di `data_extended.csv`
sostituita dalla media mensile della SST in tutti i 282 mesi che la SST copre, su 283): cambiano i file di **nove analisi**: serie
temporali, contrasto prima/dopo, correlazioni, stazionarietà, ondate di calore contro le variabili (CCF e Granger), batteria di
robustezza, speciazione del rame, indice di stress e cambio di regime, forecast. Restano identici, byte per byte, quelli delle altre
analisi Python (il catalogo delle ondate non si rifà: la SST è la stessa). Stazionarietà e ondate contro le variabili il registro
(ADR-0020) le dichiara solo con le ondate, perché si applicano alle variabili che ci sono: dal solo registro non si vedono. Lo
script R non è stato eseguito (legge le metriche delle ondate, non la temperatura), né i pannelli della dashboard, che ridisegnano o
ricalcolano quella colonna. La tabella con i numeri è nel dossier consegnato al proprietario, non nel repository.

Le due serie non sono la stessa: media mensile della SST meno `thetao` 0–10 m, sui 285 mesi di `data/`, media 0.155 °C e massimo in
valore assoluto 1.27 °C (misura del 28/11).

## Alternative

- **Sostituire la SST con la serie 0–10 m**: Hobday è definito sulla temperatura di superficie giornaliera.
- **Far leggere subito la nuova voce alle analisi generiche** quando lo studio la elenca: cambierebbe in silenzio che cosa significa
  «temperatura» a seconda di una spunta; la scelta va dichiarata nello studio, con un'analisi che la usa.
- **Solo un commento in `study.yaml`**: non si controlla; un campo validato si controlla.

## Conseguenze

Chi sceglie la voce nell'app ha una colonna in più e nessun risultato diverso. Cambiare la covariata di Livorno richiede codice,
non solo il file di studio: il file lo rifiuta finché il codice non lo fa.
