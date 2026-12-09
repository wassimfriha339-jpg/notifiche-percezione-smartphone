# notifiche-percezione-smartphone
# Notifiche e suoni dello smartphone: perché alcuni avvisi vengono ignorati e altri stressano

Progetto individuale per il corso **Principi e modelli della percezione** — Università degli Studi di Milano.  
**Autore:** Wassim Friha

## 1. Obiettivo e legame con la percezione
Analizzo i pattern quotidiani di utilizzo dello smartphone per esplorare come l'esposizione alle notifiche e la frequenza di interazione si colleghino ai meccanismi attentivi e percettivi:
- **Abituazione e filtro attenzionale:** elevato volume di notifiche ricevute accompagnato da una risposta comportamentale contenuta rispetto agli stimoli.
- **Reattività e carico cognitivo:** frequenti aperture di app e continui cambi di contesto.
- **Uso selettivo:** esposizione e interazioni più contenute.

> **Nota sul perimetro dei dati:** il dataset utilizzato (`random_smartphone_usage_dataset.csv`) comprende 50 utenti con dati sintetici/casuali e **non** include variabili acustiche dirette (suoni, volume, decibel) né misure cliniche di stress. La componente uditiva resta quindi sul piano teorico-percettivo e costituisce un limite esplicito dello studio.

## 2. Dataset e variabili
- **Fonte:** [Smartphone Usage Dataset (Kaggle)](https://www.kaggle.com/datasets/prince7489/smartphone-usage-dataset)
- **Campioni:** 50 utenti (`User_ID` da 1 a 50), 0 valori mancanti.
- **Variabili originali:** `Daily_Screen_Time_Min` (minuti), `Daily_App_Opens` (conteggio), `Primary_App_Category` (categorica), `Notifications_Received` (conteggio), `Battery_Used_%` (percentuale).
- **Variabile derivata:** `Response_Ratio = Daily_App_Opens / Notifications_Received` (rapporto tra aperture app e notifiche ricevute).

## 3. Metodo e risultati principali
1. **Standardizzazione (Z-score):** applicata tramite `StandardScaler` prima del clustering K-Means affinché variabili con scale diverse (es. minuti di schermo fino a 473 vs rapporti tra 0.04 e 4.33) pesino in modo equilibrato nella distanza euclidea.
2. **Clustering K-Means ($K = 3$, Silhouette Score = `0.2108`):**
   - **Uso Selettivo (Basso Carico)** (*19 utenti*): media `152.79` notifiche/giorno, `230.95` min schermo, `Response_Ratio = 0.27`.
   - **Abituazione (Avvisi Ignorati)** (*17 utenti*): media `226.53` notifiche/giorno, `350.71` min schermo, `Response_Ratio = 0.61`.
   - **Iper-Reattivo (Sovraccarico)** (*14 utenti*): media `106.57` notifiche/giorno, `204.86` min schermo, `Response_Ratio = 1.49`.
3. **Importanza delle variabili (Test ANOVA):**
   - `Daily_App_Opens`: $F = 36.49, p < 0.0001$
   - `Notifications_Received`: $F = 23.78, p < 0.0001$
   - `Response_Ratio`: $F = 21.22, p < 0.0001$
   - `Daily_Screen_Time_Min`: $F = 10.95, p = 0.0001$
   - `Battery_Used_%`: $F = 0.81, p = 0.4522$ *(non significativa nella separazione dei profili)*

![Mappa PCA dei Profili Percettivi](outputs/04_pca_clusters.png)

## 4. Uso attivo e critico degli LLM
- **Come ho usato l'AI:** per velocizzare la scrittura della pipeline Python (preprocessing, Z-score, K-Means, PCA, test ANOVA, grafici) e impostare la struttura del lavoro.
- **Limiti riscontrati e correzioni:** un modello linguistico tende a generalizzare i risultati anche quando il campione è piccolo ($N=50$) e sintetico. Ho quindi verificato i dati reali, esplicitato che mancano misure dirette di suoni e stress, costruito un indicatore coerente (`Response_Ratio`) e evidenziato che `Battery_Used_%` non separa i gruppi.

## 5. Struttura della repository
- `data/random_smartphone_usage_dataset.csv` — dataset originale
- `outputs/` — grafici `.png` e dataset arricchito (`smartphone_usage_clustered.csv`)
- `analisi_notifiche.ipynb` / `project_analysis.py` — codice dell'analisi
- `presentazione.pptx` — presentazione d'esame

## 6. Come riprodurre l'analisi
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
python3 project_analysis.py  
