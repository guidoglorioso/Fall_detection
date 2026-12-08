# Documentación Técnica: `Fall_detection`

## 1. Propósito del proyecto y evolución post-paper

El repositorio `Fall_detection` implementa el diseño, entrenamiento, fusión, *fine-tuning* y validación de los modelos de Machine Learning y Deep Learning para el sistema híbrido de detección de caídas en pulsera (acelerómetro triaxial + barómetro).

El trabajo partió de una línea base ya documentada en el artículo científico del proyecto (*"Sistema de detección de caídas basado en sensores inercial y barométrico con algoritmos de Machine Learning"*, versión **V1**), y evolucionó posteriormente para lograr compatibilidad nativa con el hardware real de la pulsera y mitigar falsos positivos detectados en pruebas prácticas.

### Evolución de versiones del modelo

| Versión | Cambios principales respecto a la versión anterior | Motivación técnica |
| :--- | :--- | :--- |
| **V1 (Paper)** | Entrada desde CSVs de FallAllD a `40 Hz` (`520` muestras = `13 s`) para acelerómetro y `10 Hz` (`130` muestras = `13 s`) para barómetro; escalado externo; mezcla de datos de cintura (`30%` en CNN, `100%` en barómetro). | Validar la hipótesis bimodal (CNN + Barómetro) y superar el estado del arte en muñeca (*Saleh et al.*). |
| **V2** | Modelo de acelerómetro entrenado exclusivamente con datos de **muñeca (`Wrist`)** (`modelo_acelerometro-V2.keras`), más incorporación de `comprobacion_datos_medidos.ipynb`. | Evaluar el desempeño sobre la dinámica real de muñeca sin mezclar grados de libertad de cintura y comenzar pruebas con hardware propio. |
| **V3 (Base actual)** | Migración completa a formato **JSON**; adaptación a las **frecuencias nativas de la pulsera** (`50 Hz` en acelerómetro → `520` muestras / `10.4 s`, y `16 Hz` en barómetro → `130` muestras / `8.125 s`); **capa `Normalization` embebida** dentro de los modelos Keras; reentrenamiento completo de Autoencoder, CNN (muñeca pura) y los 3 modelos barométricos (`NN`, `XGBoost`, `SVM`). | Eliminar el *downsampling* en inferencia, asegurar paridad exacta entre entrenamiento y producción (sin *scaler* externo), y mantener consistencia de dominio en muñeca. |
| **V3-FT (Fine-tuning)** | Reentrenamiento selectivo de la cabeza clasificadora de `V3` (congelando `Normalization` y `Encoder`) con mezcla balanceada de eventos reales conflictivos (`Data finetune/`), mediciones generales y FallAllD, usando `EarlyStopping`. | Corregir falsos positivos críticos detectados al llevar `V3` a la práctica (dejar caer brazos, sentarse en silla y movimientos cotidianos bruscos) sin perder generalización en FallAllD. |

---

## 2. Arquitectura y entrenamiento del sistema base (`V3`)

El sistema se construye en **cuatro etapas secuenciales** sobre el dataset estandarizado de muñeca de FallAllD (`2.515` registros: `523` caídas y `1.992` no caídas). Todas las particiones usan semilla fija (`random_state=21`): un **20% (`503` muestras: `404` no caídas, `99` caídas)** se reserva como validación final independiente y el 80% restante (`2.012`) se divide 75/25 en entrenamiento (`1.509`) y test interno (`503`).

### 2.1 Etapa 1 — Autoencoder auto-supervisado (`autoencoder.ipynb`)

Se entrena un autoencoder convolucional sobre la señal triaxial del acelerómetro `(520, 3, 1)` para aprender filtros extractores de características espaciotemporales sin depender de etiquetas.

- **Encoder (`32.640` parámetros):**
  - `CONV1_16`: `Conv2D(16, kernel=(3,3), relu, valid)` → `(518, 1, 16)` (`160` params) + `MaxPooling2D(2,1)` → `(259, 1, 16)`
  - `CONV2_32`: `Conv2D(32, kernel=(3,1), relu, valid)` → `(257, 1, 32)` (`1.568` params) + `MaxPooling2D(2,1)` → `(129, 1, 32)`
  - `CONV3_64`: `Conv2D(64, kernel=(3,1), relu, valid)` → `(127, 1, 64)` (`6.208` params) + `MaxPooling2D(2,1)` → `(64, 1, 64)`
  - `CONV4_128`: `Conv2D(128, kernel=(3,1), relu, valid)` → cuello de botella **`(62, 1, 128)`** (`24.704` params)
- **Decoder (`32.513` parámetros):** 4 bloques simétricos de `Conv2DTranspose` (`64, 32, 16, 1` filtros, activación `relu` y salida `linear`), `UpSampling2D(2,1)` y `Cropping2D` para ajustar dimensiones impares hasta reconstruir `(520, 3, 1)`.
- **Total Autoencoder:** **`65.153` parámetros**.
- **Parámetros de entrenamiento:** split 80/20 (`2.012` train / `503` val), optimizador `Adam(lr=1e-3)`, pérdida `MeanSquaredError`, `75` épocas. La pérdida de reconstrucción descendió de `0.4777` a `0.0348` en entrenamiento y de `0.2414` a `0.0362` en validación. Los coeficientes del encoder se exportan en CSV y Keras para reutilización.

### 2.2 Etapa 2 — Clasificador Inercial CNN (`sensor_acelerometro.ipynb`)

Se desacopla el decoder, se **congela el encoder** (`trainable = False`) y se construye un modelo secuencial autocontenido que incorpora la normalización como primera capa:

1. **`Normalization`** (`3` parámetros no entrenables: media, varianza y contador adaptados sobre entrenamiento).
2. **`Encoder` congelado** (`32.640` parámetros no entrenables).
3. **Cabeza clasificadora densa (`NN`, `31.753` parámetros entrenables):** `Flatten` (`7.936`) → `Dropout(0.5)` → `Dense(4, relu, L2=0.01)` (`31.748` params) → `Dropout(0.5)` → `Dense(1, sigmoid, L2=0.01)` (`5` params).

- **Total CNN (`modelo_acelerometro-V3.keras`):** **`64.396` parámetros** (`31.753` entrenables / `32.643` no entrenables).
- **Entrenamiento:** `Adam(lr=1e-4)`, pérdida `binary_crossentropy`, `100` épocas sobre `1.509` muestras de entrenamiento y `503` de test interno.
- **Desempeño base `V3` (umbral `0.3`):**
  - En validación independiente (`n=503`): **Exactitud `0.94`**, **Sensibilidad (Recall FALL) `0.87`**, **Precisión FALL `0.83`**, **F1 FALL `0.85`**, **Especificidad `0.96`** (`387 TN, 17 FP, 13 FN, 86 TP`).
  - En dataset completo de muñeca (`n=2.515`): **Exactitud `0.94`**, **Sensibilidad `0.91`**, **Precisión `0.81`**, **F1 FALL `0.86`**, **Especificidad `0.94`** (`1.881 TN, 111 FP, 48 FN, 475 TP`).

**Estudios clave y decisiones sobre el canal inercial:**
- **Evaluación cruzada y descarte de mezcla con cintura (`Waist`):** al probar la CNN entrenada en muñeca directamente sobre cintura (`1.798` registros), el rendimiento bajó a `Acc = 0.91`, `Precision FALL = 0.78`, `F1 FALL = 0.83`. Se entrenó una variante combinada incorporando un 60% de datos de cintura (`modelo_acelerometro_merge_waist-V3.keras`), pero en validación de muñeca (`n=503`) obtuvo métricas prácticamente idénticas (`Acc = 0.94`, `Recall = 0.86`, `Precision = 0.84`, `F1 FALL = 0.85` — `388 TN, 16 FP, 14 FN, 85 TP`). Al no aportar mejora apreciable tras adaptar las frecuencias nativas en `V3`, se optó por **mantener el modelo puro de muñeca** para no mezclar dinámicas con distintos grados de libertad.
- **Sensibilidad crítica a la orientación de ejes:** al aplicar una rotación artificial a los datos de validación de muñeca, la sensibilidad de detección de caídas se desplomó de **`0.87` a `0.42`** (`F1 FALL = 0.51`, `57 FN`), demostrando la fuerte dependencia de la CNN con la orientación del sensor y fundamentando la calibración espacial $SO(3)$ resuelta en `Deteccion de caidas-Datos`.

### 2.3 Etapa 3 — Clasificadores Barométricos (`sensor_presion.ipynb`)

Las señales de presión y temperatura (`130` muestras a `16 Hz`) se transforman en altitud relativa mediante la fórmula barométrica estándar, se suavizan con un **filtro de mediana móvil (`window_filter = 20`)** —que reduce el ruido sin atenuar escalones bruscos de caída— y se resumen en **12 características estadísticas tabulares** (`min`, `max`, `dif_altura`, `min_ubicacion`, `max_ubicacion`, `desvio`, `asimetria`, `curtosis`, `rms`, `percentil90`, `percentil10`, `media`).

Se evaluaron tres familias de clasificadores sobre las `1.509` muestras de entrenamiento de muñeca (`V3`):

| Modelo barométrico (`V3`) | Arquitectura / Hiperparámetros principales | Parámetros / Estructura | Umbral | Acc (Val `503`) | Sensibilidad (FALL) | Especificidad | Precisión (FALL) | F1 (FALL) | TN / FP / FN / TP |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Red Neuronal (`NN`)** | `Normalization` → `Dense(12)` + `BN` → `Dense(6)` + `Drop(0.5)` + `BN` → `Dense(8)` + `Drop(0.5)` + `BN` → `Dense(1, sigmoid)`, `L2=0.01`, `Adam(1e-4)`, `200` épocas | `428` params (`351` entr. / `77` no entr.) | `0.3` | 0.84 | 0.84 | 0.85 | 0.57 | 0.68 | `342 / 62 / 16 / 83` |
| **XGBoost [Elegido]** | `n_estimators=40`, `max_depth=7`, `lr=0.1`, `scale_pos_weight=5`, `reg_lambda=10` (ajustados por *greedy search*) | `40` árboles | `0.5` | **0.92** | **0.93** | 0.92 | 0.75 | **0.83** | `373 / 31 / 7 / 92` |
| **SVM (RBF)** | `StandardScaler` + `SVC(C=0.1, kernel='rbf', gamma=2.8, class_weight={0:1, 1:4})` (*greedy search*) | Vectores soporte RBF | — | 0.90 | 0.60 | **0.97** | **0.84** | 0.70 | `393 / 11 / 40 / 59` |

**Conclusión del canal barométrico:** **XGBoost** ofreció el mejor equilibrio global (`F1 = 0.83`, `Recall = 0.93`, solo `7` caídas perdidas en validación), superando ampliamente a la NN (alta tasa de falsos positivos: `62 FP`) y al SVM (baja sensibilidad: `40 FN`).

### 2.4 Etapa 4 — Fusión Bimodal (`baseline_model.ipynb`)

Se estudiaron dos estrategias de combinación entre la probabilidad del acelerómetro ($P_{\text{acel}}$) y la del barómetro ($P_{\text{bar}}$):
- **Fusión secuencial (cascada):** un clasificador actúa como filtro primario de alta sensibilidad y el segundo confirma el evento.
- **Promedio ponderado [Elegido]:** combinación lineal continua $P_{\text{fusión}} = K \cdot P_{\text{bar}} + (1 - K) \cdot P_{\text{acel}}$ evaluada contra un umbral único. Se barrió $K \in [0.0, 0.5]$ (paso `0.1`) sobre el test interno, resultando superior por simplicidad operativa y mejor balance sensibilidad/especificidad.

#### Comparativa de combinaciones bimodales en `V3` (Promedio Ponderado sobre FallAllD muñeca)

| Combinación (`V3`) | Config. ($K$, $th$) | Conjunto | Exactitud | Sensibilidad (FALL) | Especificidad | Precisión (FALL) | F1 (FALL) | TN / FP / FN / TP |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **CNN + NN** | `K=0.5`, `th=0.30` | Val (`503`) | 0.95 | 0.86 | 0.97 | 0.87 | 0.86 | `391 / 13 / 14 / 85` |
| **CNN + NN** | `K=0.5`, `th=0.30` | Full (`2.515`) | 0.95 | 0.91 | 0.97 | 0.87 | 0.89 | `1923 / 69 / 49 / 474` |
| **CNN + XGBoost [Elegida]** | `K=0.4`, `th=0.40` | Val (`503`) | **0.98** | **0.96** | **0.98** | **0.92** | **0.94** | `396 / 8 / 4 / 95` |
| **CNN + XGBoost [Elegida]** | `K=0.4`, `th=0.40` | Full (`2.515`) | **0.98** | **0.98** | **0.98** | **0.94** | **0.96** | `1957 / 35 / 11 / 512` |
| **CNN + SVM** | `K=0.3`, `th=0.35` | Val (`503`) | 0.96 | 0.87 | 0.98 | 0.91 | 0.89 | `396 / 8 / 13 / 86` |
| **CNN + SVM** | `K=0.3`, `th=0.35` | Full (`2.515`) | 0.96 | 0.92 | 0.98 | 0.91 | 0.91 | `1943 / 49 / 41 / 482` |

La arquitectura **CNN + XGBoost por promedio ponderado** redujo los falsos positivos en validación de `17` (acelerómetro solo) y `31` (barómetro solo) a apenas **`8`**, al tiempo que elevó la sensibilidad de `0.87` a **`0.96`** (`F1 = 0.94`, `F1 NO CAÍDA = 0.99`).

---

## 3. Paso a la práctica, necesidad de Fine-tuning (`V3` → `V3-FT`) y comparativa

### 3.1 Problema detectado en hardware real

Pese al excelente desempeño de `V3` sobre FallAllD (`Acc = 0.98` en fusión), al llevar el modelo a pruebas reales con la pulsera se identificaron **eventos cotidianos específicos** que disparaban de forma errónea el clasificador de acelerómetro:
- **Dejar caer los brazos bruscamente** (`outputs_mediciones_dejar_caer_brazos`, `52` registros, 0 caídas): `V3` los clasificaba sistemáticamente como caídas (`0%` de especificidad en test).
- **Sentarse en una silla** (`outputs_mediciones_sentarse_en_silla`, `51` registros, 0 caídas): `V3` presentaba un `50%` de falsos positivos en test.
- **Lote variado de eventos reales adicionales** (`outputs_mediciones_varios`, `71` registros: `23` caídas y `48` no caídas): `V3` arrojaba `0%` de especificidad en test (`5/5` no caídas disparadas como falsas alarmas, `AUC = 0.6667`).

Estos falsos positivos demostraron una brecha de dominio entre las simulaciones de FallAllD y gestos reales de muñeca registrados con la pulsera, motivando la incorporación de una etapa sistemática de **fine-tuning**.

### 3.2 Estrategia de Fine-tuning genérico (`finetune.ipynb`)

Para adaptar el modelo sin producir olvido catastrófico sobre FallAllD ni perder reproducibilidad, se diseñó un pipeline genérico que itera automáticamente sobre todas las subcarpetas de `data/processed/Data finetune/`:

- **Congelamiento selectivo:** se mantienen congelados la capa `Normalization` y todo el `Encoder` convolucional (`32.643` parámetros fijos), reentrenando únicamente los **`31.753` parámetros** de la cabeza clasificadora densa (`NN`).
- **Partición reproducible (`SEED = 21`):**
  - De cada subcarpeta en `Data finetune/` se reserva un **10% para test independiente** y se usa el **90% restante** para entrenamiento (`46` de *dejar caer brazos*, `45` de *sentarse en silla*, `63` de *varios* → **`154` muestras**).
  - De los datasets base se reserva un **20% de test independiente** (`24` muestras de `outputs_mediciones` y `503` de `outputs_FallAI_Dataset`).
  - Se conforma una mezcla balanceada buscando la proporción **1/4 (`Data finetune`) : 1/4 (`outputs_mediciones`) : 2/4 (`outputs_FallAI_Dataset`)**. En la corrida actual con las 3 subcarpetas (`154` muestras en `Data finetune`), se utilizaron las `92` muestras disponibles del pool de `outputs_mediciones` (`16.6%`) y `308` de `outputs_FallAI_Dataset` (`55.6%`), totalizando **`554` muestras** (`497` train / `57` validación interna del `10%`).
- **Parámetros de entrenamiento:** `Adam(lr=1e-4)`, `binary_crossentropy`, `batch_size=8`, `epochs=100`, callback **`EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)`** (convergió en la **época 57**, restaurando los mejores pesos de la **época 47**).

### 3.3 Comparativa directa: `Original (V3)` vs `Fine-tuneado (V3-FT)` (solo acelerómetro, `th = 0.5`)

Evaluación estrictamente *out-of-sample* sobre los **5 conjuntos de test independientes** (ninguna de estas muestras fue vista durante el *fine-tuning*):

| Dataset de Test | Modelo | N | Accuracy | Especificidad | Sensibilidad | F1 (FALL) | AUC | TN / FP / FN / TP |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Data finetune / dejar_caer_brazos` | Original (`V3`) | 6 | 0.0000 | 0.0000 | — | — | — | `0 / 6 / 0 / 0` |
| `Data finetune / dejar_caer_brazos` | **Finetune (`V3-FT`)** | 6 | **1.0000** | **1.0000** | — | — | — | **`6 / 0 / 0 / 0`** |
| `Data finetune / sentarse_en_silla` | Original (`V3`) | 6 | 0.5000 | 0.5000 | — | — | — | `3 / 3 / 0 / 0` |
| `Data finetune / sentarse_en_silla` | **Finetune (`V3-FT`)** | 6 | **1.0000** | **1.0000** | — | — | — | **`6 / 0 / 0 / 0`** |
| `Data finetune / mediciones_varios` | Original (`V3`) | 8 | 0.3750 | 0.0000 | 1.0000 | 0.5455 | 0.6667 | `0 / 5 / 0 / 3` |
| `Data finetune / mediciones_varios` | **Finetune (`V3-FT`)** | 8 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **`5 / 0 / 0 / 3`** |
| `outputs_mediciones` (general) | Original (`V3`) | 24 | 0.9167 | 0.8333 | 1.0000 | 0.9231 | 0.9792 | `10 / 2 / 0 / 12` |
| `outputs_mediciones` (general) | **Finetune (`V3-FT`)** | 24 | 0.8750 | **1.0000** | 0.7500 | 0.8571 | **0.9792** | `12 / 0 / 3 / 9` |
| `outputs_FallAI_Dataset` (muñeca) | Original (`V3`) | 503 | 0.9622 | 0.9849 | 0.8762 | 0.9064 | 0.9850 | `392 / 6 / 13 / 92` |
| `outputs_FallAI_Dataset` (muñeca) | **Finetune (`V3-FT`)** | 503 | 0.9404 | 0.9648 | 0.8476 | 0.8558 | 0.9744 | `384 / 14 / 16 / 89` |

**Hallazgos principales de la comparativa:**
- El *fine-tuning* eliminó por completo los falsos positivos en los tres sets de eventos cotidianos problemáticos (**`100%` de exactitud y especificidad** en los tres casos, elevando el AUC en `mediciones_varios` de `0.6667` a `1.0000`).
- La capacidad discriminativa global se preservó intacta en `outputs_mediciones` (**AUC idéntico `0.9792`**) y con mínima variación en `FallAllD` (`0.9850` → `0.9744`). La leve caída de sensibilidad a umbral fijo `0.5` en `outputs_mediciones` (`1.00` → `0.75`) responde a un desplazamiento hacia abajo de la calibración de probabilidades tras incorporar ejemplos negativos, compensable al ajustar el umbral de operación (`th = 0.4`) y al fusionar con el barómetro.

### 3.4 Evaluación bimodal integrada en hardware real (`comprobacion_datos_medidos.ipynb`)

Al combinar **`V3-FT` (acelerómetro)** con **`XGBoost V3` (barómetro)** sobre la campaña general de hardware real (`outputs_mediciones`, `116` registros: `57` caídas y `59` no caídas) con el punto de operación configurado (`K = 0.5`, `th_acc = 0.4`, `th_bar = 0.5`, `th_fusion = 0.4`):

| Configuración evaluada | Umbral | Exactitud | Sensibilidad | Especificidad | Precisión | F1-Score | AUC-ROC | TN / FP / FN / TP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Acelerómetro Solo (`V3-FT`)** | `0.4` | 0.940 | 0.930 | **0.949** | **0.946** | **0.938** | 0.991 | `56 / 3 / 4 / 53` |
| **Barómetro Solo (`XGBoost V3`)** | `0.5` | 0.853 | 0.930 | 0.780 | 0.803 | 0.862 | 0.928 | `46 / 13 / 4 / 53` |
| **Fusión Ponderada (`K = 0.5`)** | `0.4` | 0.931 | **1.000** | 0.864 | 0.877 | 0.934 | **1.000** | `51 / 8 / 0 / 57` |

> **Nota metodológica:** el conjunto completo de `116` muestras evaluado en `comprobacion_datos_medidos.ipynb` incluye los `92` registros de `outputs_mediciones` utilizados dentro de la mezcla de *fine-tuning* de `V3-FT`. Las métricas estrictamente *out-of-sample* del acelerómetro corresponden a la Sección 3.3 (`n=24`), mientras que esta tabla refleja el efecto complementario de la fusión bimodal con el barómetro (rescatando los `4` falsos negativos del acelerómetro hasta alcanzar `57/57` caídas detectadas y `AUC = 1.000`).

---

## 4. Ficha técnica de modelos y parámetros de despliegue

| Archivo en `models/` | Rol en el sistema | Entrada esperada | Parámetros totales (entr. / no entr.) | Tamaño en disco | Umbral / Uso típico |
| :--- | :--- | :--- | :--- | ---: | :--- |
| `modelo_acelerometro-V3.keras` | CNN base (muñeca `50 Hz`) | `(None, 520, 3, 1)` en `g` | `64.396` (`31.753` / `32.643`) | `557.9 KB` | Base para *fine-tuning* (`th=0.3–0.4`) |
| `modelo_acelerometro-V3-FT.keras` | **CNN productiva fine-tuneada** | `(None, 520, 3, 1)` en `g` | `64.396` (`31.753` / `32.643`) | `557.3 KB` | **Canal inercial productivo (`th=0.4`)** |
| `modelo_acelerometro_merge_waist-V3.keras` | Variante experimental (+60% cintura) | `(None, 520, 3, 1)` en `g` | `64.396` (`31.753` / `32.643`) | `557.9 KB` | Evaluada, no seleccionada sobre muñeca pura |
| `modelo_barometro_xgboost-V3.json` | **Clasificador barométrico productivo** | `(None, 12)` features de altitud | `40` árboles (`max_depth=7`) | `155.3 KB` | **Canal barométrico productivo (`th=0.5`)** |
| `modelo_barometro_nn-V3.keras` | Alternativa barométrica NN | `(None, 12)` features de altitud | `428` (`351` / `77`) | `60.0 KB` | Comparativa en `baseline_model.ipynb` |
| `modelo_barometro_svm-V3.joblib` | Alternativa barométrica SVM RBF | `(None, 12)` features de altitud | `StandardScaler + SVC` | `161.6 KB` | Comparativa en `baseline_model.ipynb` |

- **Huella total del sistema bimodal productivo (`V3-FT` + `XGBoost V3`):** **`~712.6 KB`** en disco (`557.3 KB` + `155.3 KB`), con fusión lineal $P_{\text{fusión}} = K \cdot P_{\text{bar}} + (1 - K) \cdot P_{\text{acel}}$ (`K = 0.4` en FallAllD; `K = 0.5` con `th = 0.4` en pruebas de hardware real).

---

## 5. Índice de gráficos sugeridos en los notebooks para el informe final

Referencia de las figuras ya generadas dentro de los notebooks de `Fall_detection/notebooks/` (numeración de celda base 0; cuando una celda itera sobre un parámetro, se agrupa el barrido en una sola entrada):

| Notebook | Celda | Barrido / Cantidad | Qué muestra y utilidad sugerida para el informe |
| :--- | :--- | :--- | :--- |
| `autoencoder.ipynb` | Celda #10 | 1 figura (3 ejes) | Reconstrucción triaxial (`Acc X, Y, Z`: señal medida vs reconstruida por el Autoencoder `V3`). Ideal para ilustrar la calidad de compresión del encoder. |
| `sensor_acelerometro.ipynb` | Celda #9 | 1 figura | Curvas de evolución de `loss` y `accuracy` (entrenamiento vs validación) de la CNN base `V3` a lo largo de `100` épocas. |
| `sensor_acelerometro.ipynb` | Celda #10 | 1 figura | Distribución de densidad de probabilidades y curva ROC/AUC de la CNN `V3` sobre el set de validación de FallAllD (`n=503`). |
| `sensor_acelerometro.ipynb` | Celda #11 | 1 figura | Desglose de errores (`FP` y `FN`) por actividad específica en validación (`n=503`, `th=0.3`). Útil para mostrar qué ADLs confunden al acelerómetro solo. |
| `sensor_acelerometro.ipynb` | Celda #25 | 1 figura | Desglose de errores por actividad de la variante `merge_waist-V3` en validación (`n=503`), para respaldar su comparación frente al modelo puro de muñeca. |
| `sensor_presion.ipynb` | Celda #10 | 1 figura | Matriz de dispersión (*scatter matrix*) de las 12 features barométricas coloreadas por clase (`caída` vs `no caída`), justificando la separabilidad estadística. |
| `sensor_presion.ipynb` | Celda #15 y #16 | 2 figuras | Curvas de entrenamiento (`200` épocas) y distribución/ROC de la NN barométrica `V3`. |
| `sensor_presion.ipynb` | Celda #23 y #24 | 2 figuras | Distribución de probabilidades + ROC y errores por actividad de **XGBoost `V3`** sobre validación (`n=503`). |
| `sensor_presion.ipynb` | Celda #26 | 1 figura | Importancia relativa de las 12 features en **XGBoost `V3`** (`feature_importances_`). Muy valiosa para explicar qué variables físicas de altitud pesan más. |
| `sensor_presion.ipynb` | Celda #30 | 1 figura | Errores por actividad del clasificador **SVM RBF `V3`** sobre validación (`n=503`). |
| `baseline_model.ipynb` | Celda #13 | Barrido `K = 0.0` a `0.5` (paso `0.1`, 6 gráficos) | Barrido de densidad y curva ROC de la fusión **CNN + NN** variando el peso del barómetro `K`. |
| `baseline_model.ipynb` | Celda #19 | Barrido `K = 0.0` a `0.5` (paso `0.1`, 6 gráficos) | Barrido de densidad y curva ROC de la fusión **CNN + XGBoost** variando `K` (respalda la selección de `K = 0.4`). |
| `baseline_model.ipynb` | Celda #20 y #21 | 2 figuras | Errores por actividad de la arquitectura ganadora **CNN + XGBoost (`K=0.4, th=0.4`)** en validación (`n=503`) y dataset completo (`n=2.515`). |
| `baseline_model.ipynb` | Celda #26 | Barrido `K = 0.0` a `0.5` (paso `0.1`, 6 gráficos) | Barrido de densidad y curva ROC de la fusión **CNN + SVM** variando `K`. |
| `finetune.ipynb` | Celda #5 | 1 figura | Curvas de `loss` y `accuracy` (train vs val) del *fine-tuning* con `EarlyStopping` (detención en época `57`, mejores pesos en época `47`). |
| `finetune.ipynb` | Celda #6 | 5 datasets × 2 modelos (`V3` vs `V3-FT`, 17 gráficos) | Gráficos emparejados de distribución/ROC y errores por actividad comparando `V3` contra `V3-FT` en los 5 sets de test independientes (`dejar_caer_brazos`, `sentarse_en_silla`, `mediciones_varios`, `outputs_mediciones`, `FallAllD`). |
| `comprobacion_datos_medidos.ipynb` | Celdas #10–#11, #13–#14, #16–#17 | 3 bloques × (ROC + errores + heatmap) | Evaluación en hardware real (`outputs_mediciones`, `n=116`): distribución/ROC, desglose por actividad y matriz de confusión heatmap para Acelerómetro solo (`V3-FT`), Barómetro solo (`XGBoost V3`) y Fusión Ponderada (`K=0.5`). |
| `comprobacion_datos_medidos.ipynb` | Celda #20 | 1 figura | Gráfico de barras comparativo unificado (`Sensibilidad`, `Especificidad`, `Precisión`, `F1-Score`, `AUC-ROC`) entre los tres modos en hardware real. |
