# Le sedici analisi nel motore generico: proposte di metodo (PROVVISORIE)

> Documento di lavoro del metodologo (sottoagente), 24/12/2026, adottato come PROVVISORIO con ADR-0025. Tutte le scelte qui sono **proposte** da
> registrare come PROVVISORIE in un ADR e da far confermare al proprietario. Nessun file del repository è stato
> modificato. I rimandi `file:riga` sono a `main` del 24/12 (`32ccaa2`); i moduli sono in
> `src/climate_change_on_sea_urchins/`.
>
> Legenda delle proposte: **(a)** campo dichiarato nello studio (formato 2) con un default documentato;
> **(b)** regola ricavata dai dati; **(c)** analisi (o sua parte) non applicabile, con il motivo.
> «Livorno →» indica il valore che la pipeline di Livorno passa alla stessa funzione per riprodurre i propri numeri.

---

## 0. Premesse comuni (valgono per tutte le analisi)

### 0.1 Gli ingressi del motore generico non hanno la forma di quelli di Livorno

Le funzioni di Livorno leggono `common.load_data()`; il motore generico legge il `Dataset` di `dataset_builder.py`.
Le differenze che cambiano il comportamento dei moduli:

| # | Ingresso | Livorno (`common.load_data`) | Generico (`dataset_builder.build_dataset`) | Moduli colpiti |
|---|---|---|---|---|
| D1 | Catalogo delle ondate | `mhw_detection` (soglia su 10 valori, lisciatura 11 g): 109 eventi, 13 Severe + 4 Extreme | `mhw_hobday` (±5 g, lisciatura 31 g, ADR-0019): 78 eventi, 1 Severe, 0 Extreme sulla stessa SST e baseline 2003–2012 | tutte le analisi delle ondate; il braccio «ondate severe» di `mhw_robustness` diventa quasi sempre inapplicabile |
| D2 | Intensità dell'evento | `intensity` = T − soglia, troncata a 0 (`mhw_hobday.py:121`, `mhw_detection._build_event`) | identica (ADR-0019: «le metriche restano quelle della pipeline») | **non** è l'intensità di Hobday (T − clima): i valori sono più bassi di circa (soglia − clima). Le etichette dei pannelli devono dire «sopra la soglia del 90° percentile» |
| D3 | `mhw_peak_intensity` mensile | massimo giornaliero di (T − soglia)+ nel mese, **anche fuori dagli eventi** (`mhw_detection.py:176-184`) | identico | il «picco» mensile non è il picco di un evento: va detto |
| D4 | Tabella annuale | `to_annual` (`mhw_detection.py:190-209`): anni dal primo all'ultimo anno **con un evento**, zeri dentro | stessa più `sst_days`, `days_in_year` (`dataset_builder.py:165-170`) | un anno tranquillo all'inizio o alla fine **manca** invece di valere 0; anni parziali presenti. Tocca `regime_shift`, `mhw_lag_annual`, `mhw_annual_changepoint`, `forecast` |
| D5 | Temperatura mensile | 0–10 m del modello, mesi mancanti dalla SST (`common.py:249-260`) | media mensile della SST giornaliera, NaN se manca un giorno (`dataset_builder.py:62-79`) | `timeseries`, `correlations`, `period_split`, `regime_shift`, `cu_speciation`, `forecast`, `mhw_robustness` (estate) |
| D6 | Risposta | imputata due volte (media mobile 12, `common.py:247`): `df_full` **continua** | imputata solo se dichiarato (D8): di norma `response` ha **buchi** | ogni modulo che presuppone continuità: decomposizione (`timeseries`, `correlations`), Granger (`ffill`), ARDL, CCM, wavelet, EWS, forecast (interpolazione), DLNM (righe filtrate) |
| D7 | Variabili mensili | file locali fino all'ultimo mese | solo prodotti *multiyear* (ADR-0021): finiscono prima della SST e della risposta | `dropna(subset=ALL_COLS)` accorcia la serie: il conteggio dei mesi va calcolato sulle variabili dello studio |
| D8 | Elenco delle variabili | sempre le cinque (`common.py:268`) | quelle che lo studio elenca | `timeseries`, `period_split`, `correlations`, `regime_shift` devono girare sulle variabili presenti |
| D9 | Determinazioni singole | `ec50_raw.csv` con colonna `ID` | `response_csv.ResponseData.observations` con `line` (riga del file) | `changepoint` (sequenza ordinale), `negative_control`, `period_split` (contrasto per prova) |
| D10 | Controlli | `ctrl_neg_rep1..3` fissi | `control_columns`: qualsiasi numero di colonne con nomi dello studio | `negative_control` |

**Conseguenza.** La prima PR di M1.9 (famiglia F0, §Ordine) costruisce un *contesto generico* unico
(`StudyFrame`: tabella mensile con le metriche delle ondate unite, maschera dei mesi reali, osservazioni per
prova, tabella annuale su griglia di anni completi, `adverse_sign`, parametri dichiarati) e i moduli ricevono
quello. Le funzioni di calcolo restano le stesse; Livorno le chiama con i propri parametri (colonna «Livorno →»).

### 0.2 Regole trasversali proposte

| Regola | Proposta | Tipo |
|---|---|---|
| **R1 Verso avverso** | `adverse_sign = -1` se `adverse_direction: decrease`, `+1` se `increase`. Ogni «segno atteso», «peggiore», «calo», «scenario cattivo» passa da lì. Nessun modulo assume che più basso sia peggio | (b) |
| **R2 Mancanti** | Nessun riempimento non dichiarato: niente `ffill`, `interpolate`, `fillna(0)` sulla risposta o sulle variabili. Dove un metodo vuole una serie continua si usa la **corsa contigua più lunga** di mesi reali (`longest_contiguous_run`), dichiarandone inizio, fine e lunghezza; se è sotto il minimo dell'analisi, (c) | (b)/(c) |
| **R3 Imputazione dichiarata** | Se lo studio dichiara `imputation`, i metodi che richiedono continuità *possono* usare la serie imputata, ma l'uscita lo dice («N di M mesi imputati con media mobile centrata di W mesi») e ogni test d'ipotesi resta sui mesi reali (come oggi) | (b) |
| **R4 Famiglie di test** | Ogni analisi scrive `tests: {declared, performed, not_performed[], families[]}` (come `run.json`). Correzione BH dentro ogni famiglia (variabile × ritardi, o finestre, o griglia); Bonferroni dove già c'è. Il pannello mostra anche il totale dei test di tutte le analisi eseguite e quanti superano BH sull'insieme (la logica della Tabella S3) | (b) |
| **R5 Descrittivo vs inferenziale** | Ogni famiglia porta `inferential: true/false`. Sono **descrittive** (p mostrati senza stelle né verdetti): Spearman sulle componenti di trend, Kruskal/Mann-Whitney su mesi autocorrelati con cesura scelta dagli stessi dati, Pettitt senza correzione per l'autocorrelazione, Kendall su finestre mobili, la CCF sui livelli. Il motivo è scritto accanto | (b) |
| **R6 Stagioni** | Catalogo solo Mediterraneo (D1 di M1, rivista il 25/12 da ADR-0026: ora tutto il mondo, e le analisi per stagione o per anno solare lo dicono a un sito dell'emisfero sud; adattarle resta aperto): stagioni meteorologiche dell'emisfero nord (DJF, MAM, JJA, SON) dichiarate nell'uscita. La **stagione calda** non è JJA per definizione: si ricava dalla climatologia della baseline (i tre mesi consecutivi con la media più alta; nel Mediterraneo spesso luglio–settembre) salvo campo dichiarato | (a)+(b) |
| **R7 Anni completi** | Un anno entra nelle analisi annuali se la SST lo copre per intero (`sst_days == days_in_year`) e la risposta ha almeno `annual.min_response_months` mesi reali (default 6). La griglia annuale va dal primo all'ultimo anno completo con **zero** dove non ci sono eventi (corregge D4 solo nel percorso generico) | (a)+(b) |
| **R8 Semi** | Un solo campo `analysis.seed` (default 0) per bootstrap, surrogati, ML. Livorno → i semi di oggi per modulo (0, 42, 0) | (a) |
| **R9 Testi** | Nessuna frase fissa: ogni verdetto si genera dai valori (come `regime_shift.verdict`). Un valore non significativo non si mostra come «metrica» grande (difetto noto dei riquadri di `regime_shift` nella dashboard) | (b) |
| **R10 Effetto minimo rilevabile** | Accanto a ogni correlazione con n coppie: «con n coppie il più piccolo \|r\| rilevabile all'80% con α=0.05 è ≈ r_min» (r_min da Fisher z: `tanh((1.96+0.84)/sqrt(n−3))`). Un «nessun ritardo significativo» con n piccolo non diventa «nessun effetto» | (b) |
| **R11 Cesura** | La `split_date` di uno studio può essere stimata dagli stessi dati o esterna (un evento noto). Campo nuovo `split_date_basis`; se stimata dai dati, ogni p pre/post è detto ottimistico (selezione sui dati) | (a) |

### 0.3 Che cosa non si propone

- Il prewhitening ARIMA resta **non eseguito** nel motore generico finché V3.1 non decide la procedura (ADR-0000 voce 10, #9:
  non si anticipa). Motivo nell'uscita: «l'ordine ARIMA e i ranghi dei residui non sono riproducibili fra macchine».
- Le analisi esplorative della sola dashboard (ritardo fisso di 2 mesi, terzili, correlazioni stagionali, estate→autunno,
  «Annual trends» di `compute_mhw_deep`) restano fuori (decisione del 2/10 e di oggi).
- Le figure PNG di `figures/` (`dashboard.py:2606-2760`) sono di Livorno: i pannelli generici si disegnano dai file.

---

## 1. `timeseries` — decomposizione, trend, anomalia PCA

**1. Del caso oggi.** Decomposizione **moltiplicativa**, periodo 12 (`timeseries.py:16`): fallisce o è priva di senso con
valori ≤ 0 (una risposta in % di malformati con zeri, un'anomalia). `dropna(subset=ALL_COLS)` sulle cinque variabili fisse
(`:26`, `common.py:268-269`). `decompose_series` fa `.dropna()` e poi `seasonal_decompose` (`:15-16`): su una serie con buchi il
periodo 12 è contato in righe, non in mesi (stagionalità sfasata). Pre/post a `SPLIT_DATE` (`:44-45`). PCA con
`TimeSeriesSplit(n_splits=20, test_size=11)` (`:60`) → 221 mesi minimi (ADR-0020); `n_components=0.7` (`:69`). La dashboard
mostra invece una decomposizione **additiva** calcolata dal vivo con una regressione lineare sul trend e il suo p
(`dashboard.py:1296-1333`, `_regression_caption`): due implementazioni della stessa grandezza (regola «una sola
implementazione»).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Modello di decomposizione | (a) `analysis.decomposition` | `additive` (vale per ogni segno; moltiplicativa solo se dichiarata e tutti i valori > 0, altrimenti errore con il motivo) | `multiplicative` |
| Variabili | (b) | risposta + variabili mensili elencate (temperatura dalla SST) | le cinque |
| Continuità | (b) R2/R3 | variabili ambientali: intere (sono continue); risposta: serie imputata se dichiarata, altrimenti corsa contigua più lunga | serie imputata |
| Pre/post | (b) | solo con `split_date`, ciascun lato ≥ 24 mesi contigui | `SPLIT_DATE` |
| PCA, validazione | (b) | `test_size=12`, addestramento minimo 60 mesi, `n_splits = floor((n−60)/12)` (≥ 5) | `20, 11` |
| PCA, componenti | (b) | 70% della varianza, come oggi, documentato | 0.7 |
| Pendenza del trend | (a/b) proposta nuova, facoltativa | pendenza di Sen (Sen 1968) dell'anomalia destagionalizzata, p dal Mann-Kendall modificato per l'autocorrelazione (Hamed & Rao 1998). Sostituisce nella vista generica la regressione sul trend, il cui p è privo di senso (il trend è una media mobile, n effettivo minimo) | — (file di Livorno invariati) |

**3. Minimi.** Decomposizione: 24 mesi contigui (due cicli completi: requisito di `seasonal_decompose`). PCA: ≥ 2 variabili
oltre alla risposta con righe complete e ≥ 120 mesi completi (60 di addestramento + 5 blocchi da 12). Sotto: (c) per la parte.

**4. Test.** Nessuno nelle uscite di oggi (descrittiva). Con la pendenza di Sen: 1 test per variabile, BH sulle variabili.

**5. Pannello.** Serie con trend sovrapposto per variabile (selettore), componenti stagionale e residua; errore di
ricostruzione PCA nel tempo con i mesi sopra il 95° percentile evidenziati. Frase: «Il trend di {label} cambia di {sen}
{unit}/decennio (Mann-Kendall modificato p={p}; {k} di {V} variabili con p_BH<0.05)».

**6. Rischi.** L'anomalia PCA dipende dalle variabili scelte e non è un test: va detto. Con D7 la PCA si ferma all'ultimo mese
delle variabili mensili. Testo: «Il trend è una media mobile a 12 mesi: descrive, non prova un cambiamento».

---

## 2. `period_split` — contrasto prima/dopo

**1. Del caso oggi.** Docstring «Pre/Post 2016» (`period_split.py:2`). Cinque variabili fisse + risposta, `dropna(ALL_COLS)`
(`:72`). Kruskal-Wallis **e** Mann-Whitney su due gruppi (`:88-89`: con due gruppi sono lo stesso test). Nota fissa «The split
point (SPLIT_DATE) is estimated from this same data» (`:50-58`) vera solo per Livorno. `decline_pct` = (pre−post)/pre
(`:48`): assume che il calo sia la direzione d'interesse. «295 individual determinations» nei commenti. Contrasto per prova
su `ec50_raw.csv` ordinato per ID (`:29`).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Variabili | (b) | quelle elencate; ognuna sui propri mesi (niente `dropna` congiunto) | `dropna(ALL_COLS)` |
| Test | (b) | Mann-Whitney bilaterale come unico test per variabile; Kruskal scritto per compatibilità, **non contato** due volte | entrambi |
| Variazione | (b) R1 | `change_toward_adverse_pct = adverse_sign·(post−pre)/|pre|·100` accanto a `decline_pct` | `decline_pct` |
| Nota sulla cesura | (a) `split_date_basis` | testo generato: stimata dai dati / esterna / non dichiarato | «estimated from this same data» |
| Composizione stagionale | (b) proposta | riportare per lato i mesi dell'anno presenti; se un lato ha < 12 mesi distinti dell'anno, avviso «le medie mescolano stagioni diverse» | — |
| Contrasto per prova | (b) | solo `granularity: per_trial`; nessun ordine necessario | idem |

**3. Minimi.** `split_date` dichiarata; per la risposta ≥ 12 mesi reali per lato (un ciclo stagionale); per prova ≥ 10
determinazioni per lato. Sotto: (c) per la parte.

**4. Test.** 1 per variabile (V+1) + 1 per prova. Famiglia descrittiva (R5): mesi autocorrelati e, se `split_date_basis` è
«stimata dai dati», cesura scelta sugli stessi dati (p ottimistici). BH sulle variabili riportato, senza verdetto.

**5. Pannello.** Boxplot prima/dopo per variabile con etichette di periodo dai dati (come `dist_*.csv`); barre della variazione
%; scheda per prova (n, medie, mediane). Frase: «{label}: media {pre} → {post} {unit} ({±x}% verso il peggioramento), Mann-Whitney
p={p} (descrittivo: {motivo})».

**6. Rischi.** Il contrasto prima/dopo su una serie con trend trova sempre una differenza: dirlo. Il selettore dell'anno di
cesura della dashboard di Livorno (`dashboard.py:2181-2247`) è un'esplorazione: nel generico la cesura è quella dichiarata.

---

## 3. `correlations` — matrici di Spearman sui trend

**1. Del caso oggi.** Media mobile centrata a 12 mesi su **tutta** la risposta, valori reali compresi (`correlations.py:246-248`,
ADR-0000 voce 8), poi decomposizione moltiplicativa (`:198-204`) con interpolazione lineare dei buchi interni (`:199`: è
un'imputazione non dichiarata). p di Spearman sui trend (`:225`) mostrati come significativi (`dashboard.py:2290`: «\* p≥0.05»):
le componenti di trend hanno n effettivo di pochi gradi di libertà. Pre/post a `SPLIT_DATE` (`:250-251`). MHW grezze accanto
(`:265`).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Pre-lisciatura della risposta | (a) `analysis.correlations.response_presmoothing_months` | `null` (nessuna: la media mobile 2×12 del trend liscia già) | 12 |
| Decomposizione | (a) | `analysis.decomposition` (§1) | moltiplicativa |
| Buchi della risposta | (b) R2/R3 | niente interpolazione: risposta solo se continua (imputazione dichiarata o nessun buco nel tratto); altrimenti la matrice è senza risposta, con il motivo | interpolazione lineare |
| p | (b) R5 | r sempre; p corretto per l'autocorrelazione con i gradi di libertà efficaci di Pyper & Peterman (1998, *CJFAS* 55:2127) — su trend così lisci n_eff è spesso < 10 e il pannello lo mostra | p di Spearman |
| Pre/post | (b) | solo con `split_date`, ≥ 36 mesi per lato | idem |

**3. Minimi.** ≥ 36 mesi per periodo e per coppia (oggi 2×12 per la decomposizione, 5 punti comuni: troppo pochi).

**4. Test.** C(k,2) coppie × 3 periodi; descrittivi (R5) anche con n_eff: nessuna correzione, nessuna stella.

**5. Pannello.** Tre mappe di calore (tutto / prima / dopo) con r; al passaggio n_eff e p corretto. Frase: «Correlazioni fra
componenti di trend: descrivono co-andamenti, non relazioni causali; n efficace da {min} a {max}».

**6. Rischi.** È l'analisi più facile da fraintendere: due serie con trend hanno |r| alto «gratis». Testo fisso di metodo (non
di conclusione): «Due serie che crescono o calano entrambe sono correlate anche senza alcun legame».

---

## 4. `stationarity` — ADF e KPSS

**1. Del caso oggi.** Risposta su `df_real` con `.dropna()` (`stationarity.py:99,142`): mesi reali accostati come se fossero
consecutivi. Minimo 10 valori (`:100`). Soglia 0.05 fissa (`:111-112`). Variabili fisse + `mhw_peak_intensity`, `mhw_days`.

**2. Proposta.** (b) risposta sulla corsa contigua più lunga di mesi reali (R2), o sulla serie imputata se dichiarata (R3,
detto); variabili elencate + le due metriche delle ondate; α = `analysis.alpha` (a, default 0.05).

**3. Minimi.** 48 mesi contigui per serie (ADF con `autolag` sceglie fino a 12·(n/100)^¼ ritardi: con meno di 4 anni il test
non ha potenza).

**4. Test.** 2 per serie; diagnostica, non un risultato: nessuna correzione, dichiarato.

**5. Pannello.** Tabella per serie: n, periodo usato, ADF p, KPSS p, conclusione («stazionaria», «non stazionaria», «incerta»).

**6. Rischi.** `mhw_days` è per lo più zero: ADF/KPSS su serie a inflazione di zeri non sono affidabili (avviso generato se
> 50% di zeri). La stazionarietà condiziona la scelta delle differenze prime nella CCF: il pannello lo collega.

---

## 5. `mhw_analysis` — CCF, Granger, ARDL fra metrica delle ondate e variabili

**1. Del caso oggi.** Ritardi 0..`TAU_MAX`=12 fissi (`common.py:45`, `mhw_analysis.py:67`), non `max_lag_months`. Driver
`mhw_peak_intensity` (`:387`). CCF sulle differenze prime calcolate sulla risposta **imputata** e poi mascherata (`:402-403`): una
differenza può avere un estremo imputato (ADR-0012: le coppie reali sono la regola generica). Prewhitening ARIMA con ordine
non riproducibile (`:116-146`, #9). Granger con `ffill` della risposta e `ffill().bfill()` del driver (`:278-283`) e minimo
`3·TAU_MAX` (`:287`). ARDL sui soli mesi reali **accostati** (`:322-326`: le righe consecutive non sono mesi consecutivi),
3 ritardi della risposta (`:335`), minimo 20 righe (`:328`).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Ritardi | (a, esiste) `analysis.max_lag_months` | 0..max_lag (default 12) | 12 |
| Driver | (b) | `mhw_peak_intensity` (definita in D3, etichettata) | idem |
| CCF livelli | (b) R5 | descrittiva (confusa dal trend, lo dice il modulo stesso) | idem |
| CCF differenze prime | (b) | coppie di mesi consecutivi entrambi reali (`run_study.consecutive_real_difference`) | maschera dopo la differenza (fino a M1.9) |
| Prewhitening | (c) | non eseguito fino a V3.1 (§0.3) | eseguito |
| Granger | (b) R2 | corsa contigua più lunga di mesi reali (nessun `ffill`); maxlag = max_lag | `ffill` |
| ARDL | (b)/(c) | solo sulla corsa contigua (o imputazione dichiarata, detto); ritardi della risposta (a) `analysis.ardl_response_lags`, default 3; errori HC1 come oggi | righe accostate, 3 |
| Segno | (b) R1 | colonna `r_toward_adverse = adverse_sign·r` (come `ccf.csv`) | — |

**3. Minimi.** Catalogo: ≥ 5 eventi e driver > 0 in ≥ 10% dei mesi (altrimenti la CCF misura i pochi mesi con un'ondata). CCF:
≥ 10 coppie per ritardo (`MIN_PAIRS`, sotto: ritardo «non eseguito» con il motivo), avviso R10 sotto 30. Granger: corsa contigua
≥ max(3·L, 2L+31) mesi (≈ 10 osservazioni per parametro del modello a 2L+1 parametri; Harrell 2015). ARDL: corsa contigua ≥ 5·(L+5).

**4. Test.** CCF differenze: (V+1)·(L+1), BH dentro ogni variabile (famiglia per variabile) e conteggio sull'insieme (R4).
Granger: (V+1)·L, BH per variabile (come oggi). ARDL: coefficienti descrittivi (cumulata con IC, nessun p di famiglia). CCF
livelli: descrittiva.

**5. Pannello.** Come «Spearman CCF» di Livorno (`dashboard.py:1453-1527`): barre di r per ritardo con soglia BH, mappa
ritardo × variabile; tabella Granger (p minimo BH per variabile e ritardo); curva cumulata ARDL con IC. Selettore della variabile
con default la risposta (oggi la stringa `"EC50"`, `dashboard.py:1463`). Frase: «{k} di {n} test superano BH; il più forte:
{var} al ritardo {lag} (r={r}, p_BH={p}), nel verso {peggioramento|miglioramento} della risposta».

**6. Rischi.** Tasso di falsi positivi della CCF sulle differenze 1–3 punti sopra il nominale (ADR-0000 voce 20): dichiararlo
nel testo finché V3.2 non decide. Granger ≠ causalità: testo di metodo.

---

## 6. `mhw_lag_extra` — analisi per epoche sovrapposte (SEA) e modello misto

**1. Del caso oggi.** Ritardi −6..12 (`mhw_lag_extra.py:35`). Abbinamento entro 20 giorni con il primo indice trovato
(`:42-50`): con le date della risposta al primo del mese un picco dopo il giorno ~20 cade nel mese dopo («ritardo 0» che non
è 0). Nullo: date estratte senza reinserimento fra le date osservate (`:80`), **senza riguardo alla stagione** (una risposta
stagionale e ondate estive danno un composito «significativo» senza alcun effetto); fallisce se gli eventi sono più delle date.
`significant = boot_p < 0.05` per 19 ritardi senza correzione (`:96`). Stagioni dell'emisfero nord (`:103-106`). Griglia di
intensità 0.5–2.0 °C fissa (`:154`); curva prevista con la stagione «Summer» (`:171`); nessun controllo di convergenza di
`mixedlm` (`:143`). Seme 42 (`:37`), 999 repliche (`:36`).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Ritardi | (a) | `−analysis.sea_lags_before_months` (default 6) .. `max_lag_months` | −6..12 |
| Abbinamento | (b) | per mese di calendario: mese del picco + k (risoluzione mensile dichiarata) | 20 giorni |
| Nullo | (b) | date casuali **nello stesso mese dell'anno** di ciascun picco, in anni diversi (conserva la stagionalità; sul principio del bootstrap a eventi casuali di Adams et al. 2003, *Nature* 426:274) | non stagionale |
| Repliche, seme | (a) | `analysis.sea_bootstrap` 999, `analysis.seed` | 999, 42 |
| Correzione | (b) | BH sui ritardi; «significativo» = p_BH < α | p grezzo |
| Griglia di intensità | (b) | 10°, 50°, 90° percentile di `intensity_max` degli eventi | 0.5–2.0 |
| Stagione di riferimento | (b) | previsione mediata sulle stagioni, pesata per le osservazioni | Summer |
| Stagioni | (b) R6 | DJF/MAM/JJA/SON, dichiarate | idem |
| Convergenza | (b) | modello non convergente → uscita con il motivo, nessun coefficiente | — |

**3. Minimi.** SEA: ≥ 10 eventi e ≥ 30 mesi reali; per ritardo ≥ 5 eventi abbinati (sotto: ritardo non eseguito).
Modello misto: ≥ 10 eventi, ≥ 60 osservazioni post-evento, ogni stagione ≥ 5 osservazioni (≈ 10 osservazioni per ognuno dei
~8 parametri fissi; Harrell 2015).

**4. Test.** SEA: L+7 ritardi (con i default 19), BH. Modello misto: 3 test d'interesse (`lag_post_end`, `intensity_max`,
interazione), Bonferroni su 3; gli altri coefficienti sono di disturbo, mostrati senza verdetto.

**5. Pannello.** Composito con banda del nullo (2.5–97.5%) e linea a 0 (come `dashboard.py:1979-2002`, senza «Composite EC50»
e «µg/L» scritti: etichetta e unità dallo studio); curve previste per le tre intensità (`dashboard.py:2027-2042`). Frase: «{n}
eventi; {k} di {L} ritardi con p_BH<α; il composito al ritardo {lag} è {±x} {unit} dal nullo stagionale».

**6. Rischi.** Eventi vicini condividono le stesse osservazioni (pseudo-replicazione; l'intercetta casuale per evento non la
toglie): dirlo con il numero di osservazioni condivise. Il termine «intensità» è quella sopra la soglia (D2).

---

## 7. `mhw_robustness` — batteria di robustezza

**1. Del caso oggi.** (1) Ondate Severe/Extreme (`mhw_robustness.py:67`): con Hobday quasi sempre 0–2 eventi (D1); braccio
ARIMA sempre `not_applicable` con un motivo costruito sulla cesura di Livorno (`:52-63`, `:96-104`). (2) Estate giugno–agosto,
data di riferimento 15 luglio (`:114,121`), trend della temperatura a 25 mesi con `min_periods=12` (`:112`). (3) ML con ritardi
0..`TAU_MAX`; «MHW helps» se la media del R² migliora di qualunque quantità (`:186`). (4) CCM e (5) wavelet su `df_full` con la
risposta **imputata** (`:202,237`), E=3, τ=1 (`:206`), banda 1–8 mesi (`:243`, 1 mese è sotto Nyquist), 100 surrogati (`:229`:
risoluzione di p = 0.01).

**2. Proposta.**

| Braccio | Tipo | Generico | Livorno → |
|---|---|---|---|
| (1) Ondate severe | (b)/(c) | Hobday categoria ≥ 3 (Hobday et al. 2018, *Oceanography* 31:162); braccio differenze prime come CCF di §5; braccio ARIMA (c) per il motivo di §0.3 | idem + motivo sulla cesura |
| (2) Stagione calda | (a)+(b) R6 | `analysis.warm_season_months` o i 3 mesi più caldi della climatologia della baseline; riferimento = giorno 15 del mese centrale; ritardi 0..max_lag | [6,7,8], 15/7 |
| (3) ML | (b) | ritardi 0..max_lag; testo «migliora il R² medio di {d}; in {k} di {n} blocchi» invece di un sì/no | idem |
| (4) CCM | (b)/(c) R2 | solo sulla corsa contigua di mesi reali; E, τ (a) `analysis.ccm_embedding` default E=3, τ=1; niente serie imputata (la lisciatura crea abilità di previsione incrociata spuria) | `df_full` imputata |
| (5) Wavelet | (a) | banda `analysis.wavelet_band_months` default [2, 8] (2 = Nyquist mensile); 999 surrogati a spostamento circolare ≥ 12 mesi; stessa corsa contigua | [1,8], 100 |

**3. Minimi.** (1) ≥ 3 eventi di categoria ≥ 3 in ≥ 3 mesi distinti (la lezione di ADR-0024: 2 eventi in 2 mesi hanno
prodotto test sopra Bonferroni). (2) ≥ 10 anni completi per ritardo; nota: il predittore cambia solo per anno, quindi n
efficace = anni, non mesi. (3) ≥ 100 mesi reali con tutti i ritardi presenti (5 blocchi, ≥ 20 di addestramento, ≥ 5 di
verifica come oggi). (4)(5) corsa contigua ≥ 96 mesi.

**4. Test.** (1) L+1 (differenze), BH; livelli descrittivi. (2) L+1, BH. (3) nessuno (descrittivo). (4) nessuno (descrittivo:
convergenza dell'abilità con la libreria). (5) 1. Totale dichiarato.

**5. Pannello.** Cinque riquadri come `dashboard.py:2066-2180`, con «estate» sostituita dai mesi effettivi («luglio–settembre»),
il motivo di ogni braccio non eseguito, nessuna frase introduttiva sull'indagine di Livorno (`dashboard.py:2052-2060`).

**6. Rischi.** Cinque metodi su una stessa domanda moltiplicano le occasioni di un falso positivo: il testo conta i test
(R4). CCM e wavelet sono sensibili alla lunghezza: un «non converge» su 8 anni non esclude un legame.

---

## 8. `regime_shift` — rotture di Pettitt, indice ambientale, segnali precoci

**1. Del caso oggi.** Narrativa di Livorno nel docstring («2016 shift in copper EC50», «2025 experiment»,
`regime_shift.py:4-26`). `ENV` fisso (`:42`); `STRESS_SIGN` fisso (`:49`) — **ma l'indice non ne dipende**: la PCA delle
variabili con segno cambiato dà lo stesso PC1 a meno del segno, e il segno finale lo fissa la correlazione con il tempo
(`:85-86`); cambiano solo i segni dei loadings riportati. Pettitt con p asintotico senza autocorrelazione (`:52-62`). Annuali
MHW da `load_mhw_annual` (D4) e medie annuali ambientali con anni parziali (`:142`). EWS con finestre in numero di
osservazioni sui mesi reali accostati (`:95-99`) e p di Kendall su finestre sovrapposte (`:100-101`), che non è un p valido.
`SPLIT_YEAR` letto e non usato (`:115`). Riquadri della dashboard che mostrano anno e distanza anche se non significativi (STATO).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Variabili dell'indice | (b) | quelle elencate (≥ 2) | le cinque |
| Orientamento | (b) | nessun segno «di stress»: «PC1 delle anomalie destagionalizzate, orientata a crescere nel tempo», loadings con il loro segno | `STRESS_SIGN` per i loadings |
| Pettitt della risposta | (b) R5 | descrittivo; il test che tiene conto dell'autocorrelazione è `changepoint` (rimando nel testo) | idem |
| Annuali | (b) R7 | anni completi, griglia con zeri | tabella di Livorno |
| Ambientali annuali | (b) | anni con 12 mesi presenti | anni parziali |
| EWS | (b) | griglia mensile contigua; finestra = 50% della serie (Dakos et al. 2012, *PLoS ONE* 7:e41010), detrend con media mobile gaussiana; significatività con 1000 surrogati AR(1) (stesso lavoro) | 30 osservazioni, p di Kendall |
| Distanza fra rotture | (b) | solo se entrambe significative (già così) | idem |

**3. Minimi.** Pettitt della risposta ≥ 30 mesi reali; annuali ≥ 10 anni completi; PC1 ≥ 2 variabili e ≥ 36 mesi completi;
EWS corsa contigua ≥ 60 mesi.

**4. Test.** Pettitt: 1 + 3 + V (descrittivi, BH riportato). EWS: 2 (surrogati). PC1: nessuno.

**5. Pannello.** Serie della risposta con la rottura (se significativa); serie annuale delle ondate con la sua rottura; PC1 nel
tempo e loadings; tendenze di varianza e AR(1). Il verdetto è già generato dai valori (`:163-216`): si tiene, togliendo
«T/S/CO2/O2/pH» scritto a mano (`:210,229`) a favore delle variabili presenti. Riquadri numerici solo per ciò che è significativo.

**6. Rischi.** Due rotture vicine nel tempo invitano a leggere una causa: il testo dice «la vicinanza non è un test». Una
baseline fissa con un mare che si scalda produce una rottura nelle ondate anche senza cambiamento di regime (ADR-0024).

---

## 9. `changepoint` — QLR con AR(1)

**1. Del caso oggi.** Metodo generico; caso solo nel testo (`changepoint.py:272-281`: «~110 of 295», «many determinations
record only the month») e nell'ordine per `ID` (`common.py:297`). La serie mensile è quella dei mesi reali accostati
(`:258`): φ è stimato fra osservazioni adiacenti nell'ordine, non nel tempo. Trim 0.15 (`:82`, lo standard di Andrews 1993,
*Econometrica* 61:821), B=3000, seme 0. Il registro chiede `per_trial` anche per la parte mensile (`analyses.py:118`).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Parte mensile | (b) | sempre (anche risposta aggregata): il requisito `per_trial` vale solo per la sequenza ordinale | idem |
| Ordine a parità di data | (a) `responses[].source.tie_order` | `file_order` (riga del file, `observations.line`); `none` → sequenza ordinale (c) se ci sono date ripetute | `ID` |
| Testo | (b) | numero di righe con data ripetuta, `temporal_resolution` dichiarata | testo di Livorno |
| Buchi | (b) | dichiarati nel testo («{g} mesi senza misura fra le osservazioni: φ è fra osservazioni successive, non fra mesi») | — |
| B, seme, trim | (a) | `analysis.changepoint_bootstrap` 3000, `analysis.seed`, trim 0.15 fisso documentato | 3000, 0, 0.15 |

**3. Minimi.** n ≥ 30 per serie (con trim 0.15 almeno ~20 posizioni candidate; sotto, il bootstrap non ha senso).

**4. Test.** 2: mensile (primario), ordinale (secondario, dichiarato tale). Nessuna correzione: è dichiarato quale conta.

**5. Pannello.** Serie con la rottura e l'IC al 90% della posizione; p bootstrap; φ. Frase: «Rottura di {label} dopo {data}
(IC 90% {da}–{a}), p={p} con B={B}; per la sequenza delle singole prove solo l'anno è interpretabile se {k} prove hanno la
stessa data».

**6. Rischi.** Un modello a due medie su una serie con trend trova una rottura anche in un cambiamento graduale: testo di metodo.

---

## 10. `mhw_lag_annual` — metriche annuali delle ondate contro la risposta annuale

**1. Del caso oggi.** Anni 2004–2025 fissi (`mhw_lag_annual.py:40`). Narrativa nel docstring (`:2-24`: «total MHW days, lag
1 yr», «2025 experiment»). Miglior segnale cercato **solo fra i ρ negativi** (`:78`): il verso dell'EC50 è nel codice; se non
c'è alcun ρ negativo `cand.iloc[0]` solleva un errore (`:79`). Ritardi 0–3 anni, quattro predittori (`:38-39`). Minimo 8 anni
per cella (`:63`). Media annuale della risposta da quanti mesi ci sono (anche 1). Dashboard: «MHW days (t−1)» scritto a mano e
interpretazione fissa (`dashboard.py:2733-2754`).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Anni | (a)+(b) R7 | `analysis.annual.years` facoltativo; default anni completi con ≥ `annual.min_response_months` (6) mesi reali | 2004–2025 |
| Verso del miglior segnale | (b) R1 | `adverse_sign·ρ > 0` per la risposta (più esposizione → peggio); nessun candidato → «nessuna associazione nel verso del peggioramento», non un errore | ρ < 0 |
| Ritardi | (a) | `analysis.annual.max_lag_years` default 3 | 0–3 |
| Testo | (b) | predittore, ritardo, verdetto dai valori | fisso in dashboard |

**3. Minimi.** ≥ 12 anni completi (al ritardo 3 restano ≥ 9 coppie; con 16 test e n≈10 la potenza è minima: R10 lo dice).

**4. Test.** 4×(L+1) sui detrendizzati (16 con i default), BH sulla griglia (come oggi); grezzi descrittivi; jackknife,
Pearson e verso inverso sono **dopo la selezione** del migliore: descrittivi.

**5. Pannello.** Griglia predittore × ritardo (ρ detrendizzato, p_BH); scatter del migliore; quattro numeri (predittore, ρ,
quota del jackknife, sopravvive a BH sì/no). Avviso «esplorativo» generato dal verdetto (`verdict` esiste già).

**6. Rischi.** Scegliere il migliore di 16 e poi «verificarlo» sugli stessi dati: il testo dice che la verifica non è
indipendente. Media annuale di una risposta stagionale da pochi mesi: dipende da quali mesi (R7).

---

## 11. `mhw_annual_changepoint` — rottura della serie annuale delle ondate

**1. Del caso oggi.** Quattro intervalli d'anni fissi 2003/2004–2025/2026 (`mhw_annual_changepoint.py:188-193`). Due metriche
(z-score composito dei quattro descrittori; giorni totali). QLR di §9.

**2. Proposta.** (b) un solo intervallo: gli anni completi (R7, griglia con zeri), dichiarato nel file; (a) l'intervallo si può
sovrascrivere con `analysis.annual.years`. Livorno → i quattro intervalli.

**3. Minimi.** ≥ 15 anni completi (con trim 0.15 almeno ~10 anni candidati).

**4. Test.** 2 (una per metrica), nessuna delle due primaria (come oggi); Bonferroni su 2 riportato.

**5. Pannello.** Serie annuale con la rottura e l'IC; tabella delle varianti.

**6. Rischi.** Con baseline fissa e riscaldamento la serie dei giorni di ondata cresce: il QLR la spezza in due medie anche se
cresce in modo continuo. Testo: «una rottura qui può essere un trend letto come gradino».

---

## 12. `cu_speciation` — quota del calo spiegabile dal pH (rame)

**1. Del caso oggi.** Alcalinità totale 2600 µmol/kg scalata con S/38 «NW-Mediterranean» (`cu_speciation.py:53,90`). Fattore di
letteratura 2.3 per −0.4 pH (`:57-59`). Docstring: «natural filtered seawater» (`:34-36`), affermazione in
attesa dei coautori. Riferimento = media prima della cesura (`:125,137`). Calo = (pre−post)/pre (`:101-102`); Mann-Whitney
unilaterale «greater» (`:165-168`): assume il calo. La quota attribuita al pH è un rapporto di due cali: instabile se il calo
nominale è piccolo. Dashboard: «only ~0.01 units… genuinely biological» fisso (`dashboard.py:2601-2603`). Temperatura di Livorno
0–10 m (D5).

**2. Proposta (condizioni decise il 29/11 + forma generica).**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Contaminante | esiste | rame (nome o CAS 7440-50-8) | rame |
| Verso | (c) | solo `adverse_direction: decrease` | decrease |
| Unità | (b) | elenco ammesso, vedi sotto | `ug/L` |
| Acqua delle prove | (a) **campo nuovo** `responses[].assay_water` | valori `site_natural_seawater`, `other_natural_seawater`, `artificial_seawater`; assente = non dichiarato → (c). Si esegue solo con `site_natural_seawater` | non dichiarato (in attesa) → (c) |
| Riferimento | (b) | media prima di `split_date` (serve la cesura) | idem |
| Alcalinità | (b) | regola di oggi (TA ∝ S, 2600 µmol/kg a S=38), dichiarata nell'uscita; la quota è insensibile a ±100 µmol/kg (verifica del modulo, `:50-52`); alternativa citabile: relazione TA–S del Mediterraneo di Schneider et al. 2007 (*GRL* 34:L15608) | idem |
| Quota del pH | (b) | riportata solo se il calo nominale è > 0 **e** il Mann-Whitney unilaterale pre>post ha p < α; altrimenti «quota non riportata: la risposta non cala» (decisione del 29/11 resa operativa: la soglia sul p è la mia proposta) *(31/12, per delega del proprietario: la soglia sul p non è stata adottata; vale il codice, solo calo > 0; ADR-0025)* | sempre |
| Scala del pH | (b) | il prodotto MEDSEA dà il pH in scala totale, coerente con le costanti (Lueker 2000, Dickson 1990): dichiararlo | idem |

**Elenco delle unità di concentrazione** (riconoscimento, nessuna conversione: la correzione è un rapporto, indipendente dalla
scala). Normalizzazione: `µ`↔`u`, `l`↔`L`, spazi tolti. Ammesse: massa per volume `ng/L`, `ug/L`, `mg/L`, `g/L`; molari
`nmol/L`, `umol/L`, `mmol/L`, `mol/L`, `nM`, `uM`, `mM`, `M`; massa per massa d'acqua `ug/kg`, `mg/kg`. Rifiutate con il
suggerimento: `ppb`, `ppm` (ambigue fra massa/massa e massa/volume), `%`, adimensionali. Costante `CONCENTRATION_UNITS` nel
codice (non un campo: è una regola di riconoscimento).

**3. Minimi.** ≥ 12 mesi reali con pH, temperatura e salinità per lato della cesura.

**4. Test.** 2 (carbonato, letteratura) Mann-Whitney unilaterali sul residuo «biologico»; mesi autocorrelati → descrittivi (R5)
con Bonferroni su 2 riportato.

**5. Pannello.** Quattro numeri (calo nominale, quota spiegata dal pH con i due metodi, calo residuo, p) come
`dashboard.py:2590-2600`; serie nominale e corretta; Δ pH e Δ[CO₃²⁻]. Frase generata: «Il pH medio passa da {pre} a {post}
(Δ{d}); a parità di sensibilità biologica spiegherebbe al più il {s}% del calo di {label} (limite superiore: assume CuCO₃ dominante)».

**6. Rischi.** La correzione vale per il rame inorganico in acqua di mare naturale del sito; con acqua artificiale a pH fisso la
correzione è falsa (motivo della condizione). Il limite «superiore» va sempre scritto. Il pH è del modello alla cella più
vicina, non misurato nelle prove.

---

## 13. `thermal_legacy` — dose termica cumulata

**1. Del caso oggi.** Soglia 24 °C di *P. lividus* (Amato et al. 2025) fissa (`thermal_legacy.py:83`), finestre 12–60 mesi
(`:88`), sensibilità 22–26 °C alla finestra di 24 mesi scelta **perché risultata robusta** (`:93-95`: selezione sui risultati).
Dose normalizzata sulla lunghezza nominale della finestra anche quando la SST copre solo parte della finestra (`:98-104`): le
prime prove hanno una dose sottostimata. «Segno corretto» negativo (`:183`, `:282`). Testi con il caso (`:2-53`; dashboard
`dashboard.py:2610-2685`, «Temperature is at most a short-window contributor»). OLS con errori standard ordinari su osservazioni
autocorrelate.

**2. Proposta — la soglia.** Tre opzioni:

| Opzione | Pro | Contro |
|---|---|---|
| A. Solo dichiarata dall'utente, senza default (analisi spenta senza) | è l'unica soglia con un significato fisiologico | la maggior parte degli utenti non ne ha una citabile: analisi quasi sempre spenta |
| B. Percentile della baseline (es. 90° della SST giornaliera di tutti i giorni) | dai dati | mescola le stagioni: è una soglia estiva arbitraria, e si sovrappone al concetto di ondata (che usa una soglia stagionale) |
| **C. Massimo della climatologia mensile della baseline (MMM)** più uno scarto dichiarato | concetto consolidato della dose termica: i *Degree Heating Weeks* sono calcolati sopra MMM (Liu, Strong & Skirving 2003, *EOS* 84:137; Skirving et al. 2020, *Remote Sens.* 12:3856); assoluta (non stagionale), propria del sito, calcolata sulla stessa baseline delle ondate | non è una soglia fisiologica della specie: va detto in ogni uscita |

**Raccomando C come default** (scarto 0 °C), con la soglia dichiarata (A) come alternativa preferita quando c'è un riferimento.
Campo `analysis.thermal_dose.threshold`: `{method: climatology_mmm, offset_degC: 0}` (default) oppure `{method: declared,
value_degC: float, source: str}` (la fonte è testo mostrato, mai interpretato). Livorno → `declared, 24, "Amato et al. 2025"`.

| Altre scelte | Tipo | Generico | Livorno → |
|---|---|---|---|
| Finestre | (a) `analysis.thermal_dose.windows_months` | [12, 24, 36]; una finestra entra solo se ≥ 30 prove hanno la finestra coperta | [12,24,36,48,60] |
| Copertura della finestra | (a) `min_window_coverage` | 1.0 (finestra coperta per intero, altrimenti dose mancante: R2) | normalizzazione sulla finestra nominale |
| Sensibilità | (a) `sensitivity_offsets_degC` | [−2,−1,0,+1,+2] attorno alla soglia, **a ogni finestra** (non alla finestra «robusta») | 22–26 alla 24 mesi |
| Segno atteso | (b) R1 | `adverse_sign·coef > 0` (più dose → peggio) | negativo |
| Errori dell'OLS | (a) `ols_covariance` | `HAC` (Newey & West 1987, ritardi ⌊4(n/100)^{2/9}⌋) sulle prove ordinate, dichiarato approssimato con i buchi *(proposta non adottata: F5 usa GLSAR, senza campo; ADR-0025)* | `nonrobust` |

**3. Minimi.** SST giornaliera; ≥ 30 prove reali con la finestra coperta (OLS a 3 parametri e Spearman detrendizzato); la soglia
superata in almeno 2 anni distinti nel periodo (altrimenti la dose è quasi ovunque 0).

**4. Test.** 2 per finestra (rango detrendizzato, OLS parziale), Bonferroni e BH sulle finestre per ciascuno dei due (come
oggi); «robusta» solo se entrambi superano Bonferroni nel verso atteso. Sensibilità: descrittiva.

**5. Pannello.** Tabella per finestra come `dashboard.py:2640-2671` (stato, ρ, p grezzo/BH/Bonferroni, ΔR², p parziale,
collinearità, VIF); serie della dose; tabella di sensibilità. Frase: «Dose sopra {soglia} °C ({metodo}: MMM della baseline
{y0}–{y1} | dichiarata da {fonte}): finestre robuste {…}, solo sul rango {…}, nessuna {…}».

**6. Rischi.** Dose e tempo sono collineari (VIF mostrato): un effetto «oltre il trend» è debole per costruzione. Con l'opzione
C la soglia non ha significato biologico per la specie: testo obbligatorio.

---

## 14. `negative_control` — stabilità dei controlli negativi

**1. Del caso oggi.** Tre colonne con nome fisso (`negative_control.py:78`); data pubblicata 2016-01-01 (`:82`, `:176`); trim
0.10 e 0.15 (`:178-179`); controllo dei replicati anomali a 3 DS (`:97-117`) che richiede almeno 3 replicati; narrativa sulla
prova 224 (`:23-65`); `trial_id` dalla colonna `ID` (`:110`). Non mostrato da nessuna app (MILESTONE §6).

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Colonne | esiste | `control_columns`, k ≥ 1; valore per prova = media delle colonne presenti (una prova senza alcun valore è fuori) | le tre |
| Etichetta, unità | (a) `responses[].source.control_label`, `control_unit` | facoltative, testo; senza: «negative control», nessuna unità | «% malformed» |
| Ordine | (a) `tie_order` (§9) | `file_order` | `ID` |
| Trend | (b) | Spearman con l'ordine (come oggi) | idem |
| Contrasto | (b) | solo alla `split_date` dichiarata (Mann-Whitney + Levene, centro mediana; le altre due varianti in un campo secondario) | + 2016-01-01 |
| Senza cesura | (b) | solo trend e QLR | — |
| QLR | (a) `analysis.negative_control.qlr_trims` | [0.15] | [0.10, 0.15] |
| Replicati anomali | (b) | solo con k ≥ 3 (servono almeno due «altri»); soglia 3 DS documentata | idem |

**3. Minimi.** ≥ 20 prove con controllo; contrasto ≥ 8 per lato; QLR ≥ 30.

**4. Test.** Trend 1, contrasto 2 (posizione, dispersione), QLR 1 per trim. Domanda dell'analisi: «nessun cambiamento»; la
conclusione «stabile» si scrive solo con tutti i p ≥ α **e** con R10 (con 20 prove un cambiamento grande può passare inosservato).

**5. Pannello.** Serie per prova del controllo (media e replicati), linee alla cesura e alla rottura QLR; tabella dei test;
elenco dei replicati segnalati. Frase: «{n} di {N} prove hanno il controllo; trend ρ={r} (p={p}); prima/dopo {pre}→{post}
{unit} (p={p}); nessuna rottura significativa | rottura dopo {data}».

**6. Rischi.** Assenza di cambiamento ≠ stabilità dimostrata (potenza). Le prove con controllo sono un sottoinsieme non casuale
(criterio di validità): il testo lo dice con i conteggi.

---

## 15. `forecast` — proiezione della risposta

**1. Del caso oggi (perché non è difendibile come strumento generico).**
- Addestramento dal 2016-01-01 fisso (`forecast.py:184`), diverso da `split_date`.
- Ritardo del driver scelto massimizzando |r| su 13 ritardi (`:66-85`): selezione sui dati, nessuna correzione.
- Scenari «bad/mean/good» = moltiplicatori 1.5/1.0/0.5 della pendenza lineare **locale** di ciascuna variabile (`:62`, `:114-146`),
  ondate proiettate con una sinusoide fissa di picco in agosto (`:161`) e moltiplicatori 2.0/1.0/0.5 (`:63`): nessun legame con
  scenari climatici (SSP), e l'assunto che «bad» sia la direzione del trend.
- Aggiustamento a posteriori ±0.30/0.15 della pendenza della risposta (`:264-278`), che la dashboard dichiara assente
  («no arbitrary post-hoc adjustment», `dashboard.py:2483`; #39).
- Ritaglio 3–200 (`:262`): unità di Livorno (µg/L) nel codice.
- IC = 1.96·σ·(1+0.03·anni), limitato a 3·DS (`:281-284`): non è l'incertezza del modello.
- Interpolazione lineare della risposta nei buchi (`:107`).

**2. Proposta: spento di default.** `analysis.forecast` assente → (c) «lo studio non dichiara scenari». Raccomando di tenerlo
spento di default e di non proporlo nella demo: una proiezione a 15 anni da 10–20 anni di serie locale estrapola fuori dal
supporto dei dati e sarà letta come una previsione.

Versione minima onesta, se dichiarata:

| Scelta | Tipo | Generico |
|---|---|---|
| Modello | (b) | regressione della risposta sulle variabili esogene dichiarate con errori SARIMA (1,0,1)(1,0,1,12) e costante (come oggi), stimata sui **mesi reali**: il filtro di Kalman tratta i mancanti della risposta, nessuna interpolazione |
| Esogene | (a) `forecast.exogenous` | id del catalogo elencati dallo studio, al ritardo 0 (nessuna scelta del ritardo sui dati); niente metrica delle ondate (la sua proiezione richiederebbe di simulare eventi) |
| Addestramento | (a) `forecast.training_start` | default: `split_date` se dichiarata, altrimenti tutto il periodo; esogene complete nel periodo |
| Orizzonte | (a) `forecast.horizon_years` | default 10, al più metà del periodo di addestramento e al più 20 |
| Scenari | (a) `forecast.scenarios` | lista di `{name, source, deltas_per_decade: {catalog_id: valore}}` dichiarati dall'utente (es. da proiezioni regionali CMIP6/Med-CORDEX), applicati alla climatologia mensile degli ultimi 10 anni; nomi dell'utente, mai «buono/cattivo» |
| Scenari di riferimento | (b) | sempre: «persistenza» (climatologia degli ultimi 10 anni) e «continuazione del trend lineare» (pendenza stimata, moltiplicatore 1), dichiarati come tali |
| Intervalli | (b) | quelli del modello (`get_forecast().conf_int()`), senza tetti; limite fisico solo «≥ 0» per un'unità di concentrazione |
| Abilità | (b) | verifica a origine mobile sugli ultimi 3 anni (Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*): errore contro la climatologia; abilità ≤ 0 → il pannello lo dice per primo |

Livorno → resta `forecast.py` della pipeline di Livorno, **non** riprodotto dalla funzione generica: il metodo generico è
diverso per scelta (non ha aggiustamenti né sinusoidi), quindi non c'è un insieme di parametri che renda uguali i due. È
un'eccezione alla regola «stesse funzioni con i parametri di Livorno» da far decidere al proprietario.

**3. Minimi.** ≥ 72 mesi di addestramento con le esogene complete e ≥ 48 mesi reali della risposta (un modello stagionale con
termini a 12 mesi ha bisogno di più cicli: almeno 6), almeno uno scenario dichiarato oltre ai due di riferimento.

**4. Test.** Nessun test d'ipotesi; si dichiarano i coefficienti delle esogene con IC (descrittivi) e l'abilità.

**5. Pannello.** Storico + proiezioni per scenario con IC del modello; tabella degli scenari (fonte e delta); abilità. Nessun
sotto-pannello «meccanicistico» (Approach B di `dashboard.py:2389-2470` non esiste nella pipeline).

**6. Rischi.** Testo obbligatorio: «Una proiezione condizionata agli scenari dichiarati, non una previsione: assume che il legame
stimato sul periodo di addestramento resti lo stesso fuori dai valori osservati».

---

## 16. `dlnm` (R) — modello non lineare a ritardi distribuiti

**1. Del caso oggi.** `MAX_LAG <- 12` (`scripts/mhw_lag_analysis.R:88`); esposizione `mhw_peak_intensity` (`:93`); `ns` df 4 ×
`bs` df 4 (`:95-96`); GAM con `s(month, bs="cc", k=6) + year` (`:101`). Le metriche mancanti diventano 0 (`:76-77`, #38). La
risposta è quella di `data_extended.csv` (imputata) e le righe senza risposta sono tolte **prima** di costruire la cross-basis
(`:79`, `:92`): con una risposta a buchi i ritardi sarebbero in righe, non in mesi. La colonna si chiama `cumulative_rr` ma con
famiglia gaussiana è una differenza nelle unità della risposta (`:132`). IC puntuali su 13 ritardi senza correzione.

**2. Proposta.**

| Scelta | Tipo | Generico | Livorno → |
|---|---|---|---|
| Esposizione | (a) `analysis.dlnm.exposure` | `mhw_peak_intensity` (oppure `mhw_days`, `mhw_cum_intensity`, `anomaly_mean`) | idem |
| Ritardo massimo | (a, esiste) | `max_lag_months` | 12 |
| Gradi di libertà | (a) `var_df`, `lag_df` | 3 e 3 (9 coefficienti della cross-basis: con 120–200 mesi reali 4×4 = 16 è troppo, ~10 osservazioni per parametro) | 4 e 4 |
| Costruzione | (b) R2 | cross-basis sulla **griglia mensile completa**, la risposta mancante tolta dal GAM dopo; esposizione mancante resta mancante (righe senza la storia completa escluse) | righe filtrate prima, NA→0 |
| Risposta | (b) | mesi reali (imputazione mai usata come dato) | imputata |
| Inferenza | (b) | un test globale: rapporto di verosimiglianza del GAM con e senza cross-basis (1 test); i profili per ritardo descrittivi | IC puntuali |
| Nome dell'effetto | (b) | `cumulative_effect` nelle unità della risposta | `cumulative_rr` |
| Centratura | (b) | 0 = nessun eccesso sopra la soglia (per `anomaly_mean`: 0 = climatologia) | 0 |

**R mancante.** (c) motivo «R (Rscript) con i pacchetti dlnm e mgcv non è disponibile su questo server»: il controllo verifica
anche i pacchetti (`Rscript -e 'library(dlnm); library(mgcv)'`), non solo `shutil.which("Rscript")` (`run_study.py:72-73`).
Il pacchetto è un fatto della macchina, come `machine.r_available`. Nota: la decisione del 29/11 (ADR-0023) teneva il DLNM fuori
dal motore; quella di oggi lo fa entrare: l'ADR nuovo deve dirlo e correggere D6 di MILESTONE §5.

**3. Minimi.** ≥ 120 mesi reali con la storia di esposizione completa; esposizione > 0 in ≥ 24 mesi (la funzione esposizione-
risposta deve avere un supporto); ≥ 10 eventi.

**4. Test.** 1 (rapporto di verosimiglianza). Ritardi con IC che esclude 0: contati e mostrati come descrittivi.

**5. Pannello.** Profilo cumulato all'intensità media non nulla con IC (`dashboard.py:2004-2025`, asse «Δ{label} cumulata
({unit})» invece di «ΔEC50 (µg/L)»); superficie intensità × ritardo; sezioni ai ritardi 0, L/4, L/2, 3L/4, L.

**6. Rischi.** Con poche ondate la funzione non lineare si regge su pochi mesi estremi; il test globale con p < α e nessun
ritardo singolo significativo (o viceversa) va spiegato. «Rischio relativo» non è il termine giusto (gaussiano).

---

## Campi nuovi della specifica

Tutti facoltativi, con default documentato; il default è scritto nell'uscita di ogni analisi che lo usa (nessun default
silenzioso). `analysis.max_lag_months` esiste già.

| Percorso | Tipo | Default | Livorno | Usato da |
|---|---|---|---|---|
| `responses[].split_date_basis` | `estimated_from_this_series` \| `external` | assente → «non dichiarato» nel testo | `estimated_from_this_series` | period_split, timeseries, correlations, cu_speciation, negative_control |
| `responses[].assay_water` | `site_natural_seawater` \| `other_natural_seawater` \| `artificial_seawater` | assente → speciazione (c) | assente (in attesa dei coautori) | cu_speciation |
| `responses[].source.tie_order` | `file_order` \| `none` | `file_order` | `ID` (sorgente google_sheet: resta com'è) | changepoint, negative_control |
| `responses[].source.control_label` | str | assente → «negative control» | «malformed larvae» | negative_control |
| `responses[].source.control_unit` | str | assente | `%` | negative_control |
| `analysis.alpha` | float (0.001–0.1) | 0.05 | 0.05 | tutti i testi e i verdetti |
| `analysis.seed` | int | 0 | per modulo (0/42/0) | changepoint, mhw_lag_extra, mhw_robustness, regime_shift (surrogati), negative_control |
| `analysis.decomposition` | `additive` \| `multiplicative` | `additive` | `multiplicative` | timeseries, correlations |
| `analysis.correlations.response_presmoothing_months` | int \| null | null | 12 | correlations |
| `analysis.ardl_response_lags` | int (1–12) | 3 | 3 | mhw_analysis |
| `analysis.sea_lags_before_months` | int (0–12) | 6 | 6 | mhw_lag_extra |
| `analysis.sea_bootstrap` | int (≥ 199) | 999 | 999 | mhw_lag_extra |
| `analysis.changepoint_bootstrap` | int (≥ 499) | 3000 | 3000 | changepoint, mhw_annual_changepoint, negative_control |
| `analysis.warm_season_months` | lista di 3 mesi consecutivi \| null | null → ricavata dalla climatologia della baseline | [6,7,8] | mhw_robustness |
| `analysis.ccm_embedding` | `{E: int, tau: int}` | `{E: 3, tau: 1}` | idem | mhw_robustness |
| `analysis.wavelet_band_months` | [min, max], min ≥ 2 | [2, 8] | [1, 8] | mhw_robustness |
| `analysis.annual.years` | [start, end] \| null (anni delle ondate, ognuno con l'anno in cui comincia) | null → anni completi (R7) | [2004, 2025]; intervalli multipli per mhw_annual_changepoint | mhw_lag_annual, mhw_annual_changepoint, regime_shift |
| `analysis.annual.year_start_month` | int (1–12) \| null | null → gennaio, o luglio se la stagione calda comprende dicembre o gennaio (metodologo, 26/12, ADR-0026) | — (pipeline per anno solare) | mhw_lag_annual, mhw_annual_changepoint, regime_shift |
| `analysis.annual.min_response_months` | int (1–12) | 6 | — (anni dati) | mhw_lag_annual |
| `analysis.annual.max_lag_years` | int (0–5) | 3 | 3 | mhw_lag_annual |
| `analysis.thermal_dose.threshold` | `{method: climatology_mmm, offset_degC}` \| `{method: declared, value_degC, source}` | `climatology_mmm`, 0 | `declared`, 24, Amato et al. 2025 | thermal_legacy |
| `analysis.thermal_dose.windows_months` | lista di int | [12, 24, 36] | [12,24,36,48,60] | thermal_legacy |
| `analysis.thermal_dose.min_window_coverage` | float (0.5–1) | 1.0 | — (normalizzazione nominale) | thermal_legacy |
| `analysis.thermal_dose.sensitivity_offsets_degC` | lista di float | [−2,−1,0,1,2] | 22–26 alla 24 mesi | thermal_legacy |
| `analysis.thermal_dose.ols_covariance` | `HAC` \| `nonrobust` | `HAC` | `nonrobust` | thermal_legacy |
| `analysis.negative_control.qlr_trims` | lista di float (0.05–0.25) | [0.15] | [0.10, 0.15] | negative_control |
| `analysis.dlnm` | `{exposure, var_df, lag_df}` | `{mhw_peak_intensity, 3, 3}` | `{mhw_peak_intensity, 4, 4}` | dlnm |
| `analysis.forecast` | oggetto \| null | **null (spento)** | (pipeline di Livorno) | forecast |
| `analysis.forecast.exogenous` | lista di id del catalogo | — | — | forecast |
| `analysis.forecast.training_start` | data \| null | `split_date` o tutto | — | forecast |
| `analysis.forecast.horizon_years` | int (1–20) | 10 | — | forecast |
| `analysis.forecast.scenarios[]` | `{name, source, deltas_per_decade}` | — (≥ 1 richiesto) | — | forecast |

Costanti del codice (regole, non campi), da documentare nell'ADR: `CONCENTRATION_UNITS` (§12), trim QLR 0.15, `MIN_PAIRS` 10,
quota del 70% della PCA, soglia 3 DS dei replicati, alcalinità 2600 µmol/kg a S=38, i minimi di ogni analisi (tabella sotto).

### Minimi in una tabella (per il registro `analyses.py`)

| Analisi | Minimo (sotto: `not_applicable` con il motivo) |
|---|---|
| timeseries | 24 mesi contigui per variabile; PCA ≥ 120 mesi completi e ≥ 2 variabili oltre la risposta |
| period_split | `split_date`; ≥ 12 mesi reali per lato; per prova ≥ 10 per lato |
| correlations | ≥ 36 mesi per periodo e coppia; risposta continua |
| stationarity | 48 mesi contigui per serie |
| mhw_analysis | ≥ 5 eventi, driver > 0 in ≥ 10% dei mesi; ≥ 10 coppie per ritardo; Granger/ARDL su corsa contigua (§5) |
| mhw_lag_extra | ≥ 10 eventi, ≥ 30 mesi reali; modello misto ≥ 60 osservazioni post-evento |
| mhw_robustness | per braccio (§7) |
| regime_shift | ≥ 30 mesi reali; ≥ 10 anni completi; EWS ≥ 60 mesi contigui |
| changepoint | n ≥ 30 per serie |
| mhw_lag_annual | ≥ 12 anni completi |
| mhw_annual_changepoint | ≥ 15 anni completi |
| cu_speciation | condizioni del 29/11 + ≥ 12 mesi per lato |
| thermal_legacy | ≥ 30 prove con finestra coperta; soglia superata in ≥ 2 anni |
| negative_control | ≥ 20 prove con controllo; ≥ 8 per lato; QLR ≥ 30 |
| forecast | dichiarato; ≥ 72 mesi di esogene, ≥ 48 reali della risposta |
| dlnm | R + dlnm + mgcv; ≥ 120 mesi reali; esposizione > 0 in ≥ 24 mesi |

Nota sul registro: oggi `min_months` è uno solo per analisi e conta i mesi con risposta e temperatura (`analyses.py:52,152`); i
minimi proposti hanno unità diverse (mesi contigui, anni completi, eventi, prove). Propongo che il registro dichiari il
minimo per analisi con unità e che `evaluate` riceva dal costruttore un riepilogo (mesi reali, corsa contigua più lunga, anni
completi, eventi, eventi di categoria ≥ 3, prove, prove con controllo).

---

## Ordine di implementazione consigliato

Sei famiglie, ognuna con il proprio codice condiviso; una PR per famiglia o per analisi, a deriva zero sul golden master di
Livorno a ogni PR (le funzioni cambiano firma, i valori di Livorno no).

| # | Famiglia | Analisi | Codice condiviso | Perché in quest'ordine |
|---|---|---|---|---|
| F0 | **Contesto generico** (prerequisito) | — | `StudyFrame` dal `Dataset` (§0.1), `adverse_sign`, `longest_contiguous_run`, griglia annuale degli anni completi con zeri (R7), forma comune `tests`, frase R10, campi nuovi della specifica con i default scritti nelle uscite | tutto il resto lo usa |
| F1 | **Ritardi mensili ondate → risposta** | mhw_analysis, mhw_robustness | `ccf_at_lags` (esiste), coppie reali, BH per famiglia, stagione calda ricavata | la più vicina alla CCF già nel comando (`run_study`); fissa le regole di §0.2 sul caso più semplice |
| F2 | **Serie mensili descrittive** | timeseries, stationarity, correlations, period_split | decomposizione con modello dichiarato, contiguità, gradi di libertà efficaci | poche scelte di metodo, molti pannelli; chiude la parte «descrittiva» della dashboard |
| F3 | **Rotture** | changepoint, regime_shift, mhw_annual_changepoint, negative_control | `qlr_ar1_changepoint`, `pettitt`, ordine `tie_order`, osservazioni per prova | stesso nucleo (QLR); `negative_control` qui perché è un QLR su una serie per prova |
| F4 | **Eventi e anni** | mhw_lag_extra, mhw_lag_annual | abbinamento per mese di calendario, nullo stagionale, griglia annuale | dipende dalla griglia annuale di F0 e dalle regole di segno di F1 |
| F5 | **Dose e chimica** | thermal_legacy, cu_speciation | SST giornaliera, climatologia della baseline (MMM), unità di concentrazione, `assay_water` | due scelte del proprietario (soglia, quota del pH): meglio quando il resto è stabile |
| F6 | **Modelli esterni e prospettici** | dlnm, forecast | sottoprocesso R e controllo dei pacchetti; modello con scenari dichiarati | i più costosi e i più facili da fraintendere; il forecast spento di default |

---

## Decisioni da chiedere al proprietario (in ordine di peso)

1. **Soglia della dose termica:** default MMM della baseline (C, raccomandata) o solo soglia dichiarata (A, analisi spenta senza).
2. **Forecast spento di default** e metodo generico diverso da quello di Livorno (eccezione alla regola «stesse funzioni con i
   parametri di Livorno»).
3. **Quota del pH nella speciazione:** riportata solo con calo > 0 **e** Mann-Whitney p < α (la soglia sul p è mia). *(31/12: adottata senza la soglia sul p; ADR-0025.)*
4. **Prewhitening** non eseguito nel motore generico fino a V3.1 (rispetta ADR-0000 voce 10).
5. **Griglia annuale con gli anni tranquilli ai bordi a 0** solo nel percorso generico (Livorno invariato fino a M1.9).
6. **DLNM nel motore:** rivede ADR-0023 (29/11) e D6 di MILESTONE §5; df 3×3 nel generico.
7. Nuove scelte di metodo da confermare una per una: nullo stagionale della SEA, abbinamento per mese di calendario, EWS con
   surrogati, HAC nell'OLS della dose, Sen + Mann-Kendall modificato in `timeseries`, gradi di libertà efficaci in `correlations`.
   *(31/12: al posto di HAC, che rifiutava nel 14% dei casi sotto il nullo, la PR di F5 ha adottato una regressione con errori AR(1),
   GLSAR; confermate per delega del proprietario, ADR-0025.)*
