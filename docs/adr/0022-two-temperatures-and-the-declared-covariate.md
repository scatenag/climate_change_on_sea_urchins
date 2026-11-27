# 0022 — Due temperature: la serie 0–10 m accanto alla SST, e la covariata di Livorno dichiarata

**Decisione del proprietario (27/11)**, con due scelte **PROVVISORIE** marcate sotto; reversibile, nessun numero di Livorno cambia.

## Contesto

Livorno usa due temperature: la **SST giornaliera** (`thetao`, 0–5 m) per il catalogo delle ondate di calore e per la dose
termica, e la **serie mensile 0–10 m** (`thetao`, media sulle celle di mare della scatola) come covariata delle altre analisi
(`Temperature` in `data/`, da `scripts/fetch_copernicus.py`; `common.load_data` dà a un mese senza valore la media mensile della
SST). Il catalogo aveva solo la prima, e nel motore generico la temperatura mensile è la media mensile della SST (ADR-0020). La
scelta fra le due non si leggeva nel file di studio.

## Decisione

- **Voce di catalogo `temperature_monthly`**, uguale a ciò che lo script di Livorno scarica (prodotto
  `cmems_mod_med_phy-temp_my_4.2km_P1M-m` e `cmems_mod_med_phy-tem_anfc_4.2km_P1M-m`, profondità 0–10 m; un test vuole
  l'uguaglianza), con il dominio del prodotto fisico (letto dal catalogo Copernicus il 28/11). È **una variabile a sé**, con la
  propria colonna (`Temperature_0_10m`): **la SST resta com'è**, per Hobday, e la nuova serie non la sostituisce mai.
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

  È una **dichiarazione**: il codice non la legge, fa quello che faceva. Perché non possa dire altro, il formato accetta solo ciò
  che è realizzato (una voce di `environment` che sia `thetao` mensile; quel solo riempimento), e dei test la tengono uguale al
  codice (la voce è il prodotto 0–10 m; `load_data` prende il valore del file e, se manca, la media della SST). Il formato 2 la
  rifiuta. **PROVVISORIA: il campo è facoltativo** (un altro file di formato 1 senza di esso si carica come prima).
- Oggi il riempimento con la SST non è usato: nessuno dei 285 mesi di `data/data_extended.csv` è senza valore (misura del 28/11).
- **Verifica sul servizio vero:** `scripts/verify_download.py` ha il caso della nuova voce, confrontato con la colonna `Temperature`
  di `data/env_copernicus.csv` nei due intervalli di ADR-0021 (soglia larga 5.6, la variazione mese-mese più grande: 5.58). Sui
  file grezzi del download dell'11/3/2026 (locali, non versionati) la riduzione della pipeline riproduce quella colonna fino a
  2023-05 con massimo 2.4e-6.

## La scelta attuale non cambia

Il proprietario vuole vedere, prima di qualunque cambio, la tabella delle analisi i cui numeri cambierebbero. Le analisi che
leggono la covariata mensile (dal registro, ADR-0020): serie temporali, contrasto prima/dopo, correlazioni, batteria di robustezza,
speciazione del rame, indice di stress e cambio di regime, forecast (più i pannelli della dashboard che ridisegnano o ricalcolano
quella colonna). La SST giornaliera entra nel catalogo delle ondate (e da lì in tutte le analisi che lo leggono) e nella dose
termica. Le due serie non sono la stessa: media mensile della SST meno `thetao` 0–10 m, sui 285 mesi, media 0.155 °C e massimo in
valore assoluto 1.27 °C (misura del 28/11 sui file di `data/`). **La tabella con i numeri non è stata prodotta**: si produce se la
scelta viene messa in discussione.

## Alternative

- **Sostituire la SST con la serie 0–10 m**: Hobday è definito sulla temperatura di superficie giornaliera.
- **Far leggere subito la nuova voce alle analisi generiche** quando lo studio la elenca: cambierebbe in silenzio che cosa significa
  «temperatura» a seconda di una spunta; la scelta va dichiarata nello studio, con un'analisi che la usa.
- **Solo un commento in `study.yaml`**: non si controlla; un campo validato si controlla.

## Conseguenze

Chi sceglie la voce nell'app ha una colonna in più e nessun risultato diverso. Cambiare la covariata di Livorno richiede codice,
non solo il file di studio: il file lo rifiuta finché il codice non lo fa.
