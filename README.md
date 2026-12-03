# Exactitud interna no es generalización: redes ligeras para detectar tumores cerebrales en CT

Código, particiones y scripts de análisis del artículo *Exactitud interna no es generalización: redes ligeras para detectar tumores cerebrales en tomografía computarizada* (Pariona Vilca, 2026). Se comparan MobileNetV4, RepViT y SHViT, con MobileNetV3 y ResNet18 como líneas base, con validación cruzada agrupada sin fuga, análisis de atajos, validación externa en 340 pacientes y análisis de robustez.

**Autor:** Kevin Maik Pariona Vilca, Universidad Nacional de San Cristóbal de Huamanga (UNSCH).
**Origen:** trabajo del curso IS-481 Metodología de la Investigación Científica (docente: Dr. Jose Yauri).
**Licencia del código:** MIT (ver [`LICENSE`](LICENSE)). Los datos no se redistribuyen; ver la sección 2.
**Cómo citar:** ver [`CITATION.cff`](CITATION.cff). DOI: [10.5281/zenodo.24765848](https://doi.org/10.5281/zenodo.24765848).

### Propuesta de Investigación Aprobada
> **"Comparación del desempeño y la eficiencia computacional de MobileNetV4, RepViT y SHViT para la clasificación de imágenes de tumores cerebrales en tomografía computarizada mediante transferencia de aprendizaje."**

---

## 1. Estructura del Repositorio

```plaintext
tumorescerebrales/
├── configs/          # experiment.yaml (fuente única de parámetros) y environment.json
├── splits/           # Grupos pHash, folds por semilla y auditoría de fuga (versionados)
├── src/              # Entrenamiento, estadística, validación externa, robustez y figuras
├── tests/            # Pruebas unittest
├── notebooks/        # Verificación del entorno, reproducción del artículo semilla y figuras
├── scripts/          # Lanzadores de la grilla
├── odd/tasks/        # Bitácoras de cada fase del trabajo
├── latex_simbig/     # Artículo (main.tex), figuras y suplemento CLAIM
├── results/          # Salidas (no versionadas; ver sección 6)
├── LICENSE
├── CITATION.cff
└── requirements.txt  # Dependencias exactas con wheels CUDA 12.8
```

---

## 2. Dataset Utilizado

- **Dataset Público:** Subconjunto de Tomografía Computarizada (CT) de Kaggle ([murtozalikhon/brain-tumor-multimodal-image-ct-and-mri](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri)).
- **Ubicación:** se descarga de Kaggle y se indica con la variable de entorno `CT_DATASET_DIR` (o `data.dataset_dir` en `configs/experiment.yaml`).
- **Datos externos:** la cohorte CT-MRI de la Universidad Sun Yat-sen ([Zenodo, doi:10.5281/zenodo.17486320](https://doi.org/10.5281/zenodo.17486320), CC BY 4.0) y CQ500 (Chilamkurthy et al., 2018; CC BY-NC-SA 4.0). Ninguno se redistribuye en este repositorio.
- **Distribución de Clases:**
  - `Healthy` (Sin tumor): **2,300 imágenes**
  - `Tumor` (Con tumor): **2,318 imágenes**
  - **Total:** **4,618 imágenes** balanceadas (~50% / 50%).

---

### 2.1. Particiones sin fuga de datos (Fase 1)

El dataset agrega seis fuentes públicas y **no trae identificadores de paciente**. Una partición aleatoria por imagen pone cortes vecinos del mismo estudio en train y en test: con el split antiguo 70/15/15 (semilla 42), **164 de 693 imágenes de test (23.7%) tenían en train una imagen a distancia pHash ≤ 4**, es decir, un corte del mismo estudio.

Protocolo actual (`src/build_splits.py`):
1. **Duplicados exactos** (MD5): se conserva la primera copia y se excluyen las demás (3 imágenes).
2. **Hash perceptual** (pHash DCT de 64 bits). Dos imágenes quedan enlazadas si su distancia de Hamming es ≤ `k` o si su MD5 es idéntico; las componentes conexas forman **grupos de similitud**, que funcionan como sustituto del paciente.
3. **Elección de `k = 4`**, a partir del barrido 0–16 y de una inspección visual de pares:
   - d ≤ 4: cortes del mismo estudio.
   - d = 6: casos mixtos.
   - d ≥ 8: imágenes no relacionadas.
   - Además, por encima de 6 la cadena transitiva se dispara: con d = 8, el grupo más grande reúne 2,338 imágenes.
4. **`StratifiedGroupKFold` con 5 folds** para test. Dentro de cada fold, otro split por grupos reserva ~15% del desarrollo para validación. Se generan 3 semillas (42, 1337, 2024).
5. **Auditoría:** 0 grupos compartidos entre train/val/test y 0 pares a d ≤ 4 entre particiones. Como diagnóstico, también se reporta cuántas imágenes de val/test tienen un vecino en train a d ≤ 6.

Limitaciones: los grupos son una aproximación, no un agrupamiento real por paciente. 16 grupos mezclan etiquetas (posibles cortes del mismo paciente con y sin lesión visible).

```powershell
.\.venv\Scripts\python.exe -m src.build_splits --config configs/experiment.yaml
```

Salidas en `splits/` (versionadas):
- `groups.csv`: MD5, pHash, grupo y exclusiones por imagen.
- `folds_seed{S}.json`: los folds de cada semilla.
- `dedup_report.json`: barrido de umbrales y auditoría de fuga.

### 2.2. Configuración y reproducibilidad (Fase 0)

- `configs/experiment.yaml` es la única fuente de parámetros. Los flags de la CLI la sobrescriben, y la variable de entorno `CT_DATASET_DIR` sobrescribe la ruta del dataset.
- `src/reproducibility.py` fija las semillas de Python, NumPy y PyTorch (CPU/CUDA), activa `cudnn.deterministic` y siembra los `DataLoader`. Dos corridas con la misma semilla producen historiales y probabilidades idénticos.
- `sensitivity` es el recall de la clase **Tumor**. Antes se reportaba el recall macro. También se reporta `balanced_accuracy`.
- Pruebas: `.\.venv\Scripts\python.exe -m unittest discover -s tests -t .`

### 2.3. Grilla experimental (Fase 2)

Diseño: (3 modelos + 2 baselines CNN) × 3 tratamientos × 5 folds × 3 semillas. Cada corrida usa las particiones por grupos de la Fase 1.

- **Tratamientos sobre bloques reales** (`src/treatments.py`). Las capas se agrupan con el `group_matcher` fino de timm (stem, cada bloque y la conv final); RepViT usa un respaldo por etapa/bloque.
  - **T1:** linear probe **convergido** sobre las características congeladas (`src/linear_probe.py`):
    - Se extraen una vez por modelo las características agregadas (pooling) previas a los logits, en modo `eval` y sin aumento de datos.
    - Se estandarizan con estadísticas de train y se entrena una regresión logística L2 (lbfgs) hasta converger.
    - `C` se elige entre 1e-4 y 100 sobre la validación de cada fold.
    - Reemplaza al probe por SGD, que chocaba con el tope de 20 épocas y con el borde de la grilla de LR (1e-2) en la mayoría de los modelos.
  - **T2:** se entrenan el último 25% de los grupos del backbone más el clasificador.
  - **T3:** se entrena todo.
- **Learning rate por modelo × tratamiento** (`src/tune_lr.py`). Se prueba la grilla {1e-4, 3e-4, 1e-3} sobre la **validación** del fold 0 (semilla 42) y gana el mayor F1 macro (en empate, la menor pérdida). El test nunca se usa para elegir.
- **Baselines:** MobileNetV3-Large y ResNet18 con el mismo protocolo; EfficientNet-B0 está disponible en el catálogo. Además, la réplica híbrida de Ghasemi et al. corre sobre los mismos folds: `train_hybrid.py --splits_seed ...`.
- **Reanudable:** cada corrida se guarda en `results/group_cv/seed{S}/{tratamiento}/fold{k}/{modelo}.json`; si ya existe, se salta.

```powershell
.\.venv\Scripts\python.exe -m src.tune_lr
```
```powershell
.\.venv\Scripts\python.exe -m src.run_grid
```
```powershell
.\.venv\Scripts\python.exe src\train_hybrid.py --splits_seed 42 1337 2024 --cache_file notebooks/results/ct_features_cache.npz
```
```powershell
.\.venv\Scripts\python.exe -m src.aggregate
```

`src.aggregate` genera dos tablas en `results/group_cv/`:
- `runs.csv`: una fila por corrida.
- `summary.csv`: media ± desviación estándar por modelo × tratamiento.

### 2.4. Benchmark de eficiencia (Fase 3)

`src/benchmark.py` mide cada arquitectura **tal como se desplegaría**, en lugar de usar la latencia que se registra durante el entrenamiento:

- **Reparametrización:** se aplica `timm.utils.reparameterize_model`. RepViT y SHViT fusionan todas sus BatchNorm, con diferencia máxima de logits < 1e-3 comprobada en cada corrida. MobileNetV4/V3 y ResNet18 no tienen reparametrización estructural.
- **Backends:**
  - `torch-gpu`: FP32 y FP16, cronometrado con eventos CUDA.
  - `torch-cpu`: FP32.
  - `onnx-cpu`: ONNX Runtime con optimización completa del grafo. Como fusiona Conv+BN en **todos** los modelos, es la comparación justa entre arquitecturas.
- **Configuraciones:** batch 1 y 32. Se reporta mediana e IQR (p25–p75) sobre 1000 corridas en GPU (200 en CPU a batch 1), además de latencia por imagen, throughput, parámetros y GFLOPs (`torch.utils.flop_counter`; GFLOPs = 2 × GMACs).
- **Guardia de GPU:** si `nvidia-smi` reporta más de 10% de uso (por ejemplo, durante el entrenamiento), el script se niega a medir en GPU, salvo que se pase `--force`. Las latencias medidas con la GPU compartida no son válidas.
- **Las mediciones de CPU también deben tomarse con la máquina en reposo.**

```powershell
.\.venv\Scripts\python.exe -m src.benchmark
```

Salidas en `results/efficiency/`: `benchmark.json` (entorno, versiones y resultados), `benchmark.csv` y los modelos en `onnx/`.

### 2.5. Análisis estadístico (Fase 4)

`src/stats.py` lee las corridas de `results/group_cv/` y el benchmark, y analiza el F1 macro y la sensibilidad. Los bloques son las 15 combinaciones semilla × fold.

- **ANOVA de dos vías de medidas repetidas** (modelo × tratamiento): reporta eta² parcial y p corregido por Greenhouse-Geisser.
- **Friedman + Nemenyi** por tratamiento: rangos promedio, diferencia crítica (CD) y p por pares.
- **t-test corregido de Nadeau-Bengio**: es la inferencia principal, porque los folds comparten datos de entrenamiento. Se reporta con IC 95% corregido y ajuste de Holm por familia:
  - `H1`: RepViT/SHViT contra MobileNetV4.
  - `models_<tratamiento>`: todos los pares de modelos dentro de un tratamiento.
  - `treatments`: comparaciones entre tratamientos para cada modelo.
  - `hybrid`: cada modelo contra el híbrido de Ghasemi.
- **McNemar exacto**:
  - por fold, con Holm sobre los 15 folds;
  - por semilla, sobre todas las imágenes, ya que los 5 folds de test de una semilla particionan el dataset.
- **Intervalos de confianza:** IC corregido y bootstrap percentil. Este último es descriptivo, porque las corridas no son independientes.
- **Frontera de Pareto** (F1 de T3 contra latencia medida) y verificación de H2.

Los p-values del ANOVA y de Friedman tratan los folds como bloques independientes, así que son optimistas. Las implementaciones están probadas en `tests/test_phase4.py`.

```powershell
.\.venv\Scripts\python.exe -m src.stats
```

Salidas en `results/stats/`:
- `stats_report.md`;
- las tablas CSV: `anova`, `friedman_ranks`, `nemenyi_pairs`, `corrected_ttests`, `mcnemar_folds`, `mcnemar_seeds`, `summary_ci`, `pareto`;
- las figuras `pareto_t3.png` y `friedman_ranks_<métrica>.png`.

### 2.6. Valor clínico y detección de atajos (Fase 5)

`src/clinical.py` trabaja sobre las probabilidades guardadas por la grilla, sin reentrenar:

- **Calibración:** ECE (15 bins), Brier y diagrama de confiabilidad de T3.
- **Puntos de operación:**
  - Sensibilidad con especificidad fija (0.95 y 0.98).
  - El umbral de cada fold se elige con las predicciones de los **otros** folds de la misma semilla (*out-of-fold*), así que el fold evaluado nunca fija su propio umbral.
  - Los valores `roc`, calculados sobre el propio fold, son optimistas y se reportan solo como referencia.
  - La grilla no guardó probabilidades de validación, por lo que no se ajusta temperature scaling.
- **Atajo por metadatos:**
  - Un random forest que solo ve tamaño, formato y modo de color, entrenado con los mismos folds por grupos.
  - Además, se reporta el desempeño de cada modelo por subgrupo de metadatos (por ejemplo, `512x512 png` contra `640x640 jpg`).

`src/shortcut_cam.py` usa los checkpoints T3 del fold 0 (semilla 42), reentrenados de forma determinista en `results/phase5/`:

- **Grad-CAM** sobre el último mapa espacial: fracción de la atención que cae dentro de la máscara de la cabeza (la componente conexa más grande, con huecos rellenos), comparada con el área que ocupa la cabeza.
- **Enmascarado del fondo:** se reevalúa con todo lo que está fuera de la cabeza en negro (texto incrustado, reglas, camilla). Si la sensibilidad cae, el modelo usaba esas pistas.

```powershell
.\.venv\Scripts\python.exe -m src.clinical
.\.venv\Scripts\python.exe -m src.shortcut_cam
```

Salidas en `results/clinical/`:
- `clinical_report.md`;
- las tablas CSV: `summary`, `per_run`, `metadata_shortcut`, `subgroups`, `gradcam_summary`;
- las figuras `reliability_t3.png` y `gradcam_examples.png`.

**Reentrenamiento con la cabeza enmascarada.** Con `data.mask_background: true` (o `--mask_background`), todo lo que está fuera de la cabeza se pone en negro antes de cualquier transformación (`src/masking.py`). Se usan los mismos LR ajustados, así que el enmascarado es el único cambio entre condiciones.

```powershell
.\.venv\Scripts\python.exe -m src.run_grid --mask_background --treatments t3_full --output_dir results/masked
.\.venv\Scripts\python.exe -m src.compare_masking
.\.venv\Scripts\python.exe -m src.shortcut_cam --masked_input --ckpt_dir results/masked_ckpt/group_cv/seed42/t3_full/fold0/checkpoints --output_dir results/clinical_masked
.\.venv\Scripts\python.exe -m src.stats --results_dir results/masked/group_cv --output_dir results/masked/stats
.\.venv\Scripts\python.exe -m src.clinical --results_dir results/masked/group_cv --output_dir results/masked/clinical
```

Con un solo tratamiento, `src.stats` reporta solo el efecto del modelo (ANOVA de medidas repetidas de una vía). `src.clinical` guarda en caché `metadata.csv` dentro de su `--output_dir`.

`src/compare_masking.py` aplica el t-test corregido de Nadeau-Bengio a la diferencia pareada (enmascarado − original), con Holm entre modelos. También reporta la sensibilidad por subgrupo de metadatos. El reporte queda en `results/masked/masking_report.md`.

### 2.7. Validación externa

Los modelos enmascarados de T3 se evalúan congelados, sin reentrenar ni ajustar umbrales, sobre tomografías de fuentes independientes:

- **Sun Yat-sen paired head CT-MRI** ([Zenodo 10.5281/zenodo.17486320](https://doi.org/10.5281/zenodo.17486320), CC BY 4.0). Incluye 60 tumores pituitarios, 20 meningiomas y 20 schwannomas vestibulares como positivos, y 20 casos cerebrovasculares del mismo hospital como negativos.
- **CQ500** ([Academic Torrents](https://academictorrents.com/details/47e9d8aab761e75fd0a81982fa62bddf3a173831), CC BY-NC-SA). Se usan solo los 222 estudios que los 3 radiólogos leyeron negativos para todos los hallazgos. Esto significa sin hemorragia, fractura ni efecto de masa; no es una confirmación de ausencia de tumor.

`src/external.py` convierte cada volumen en cortes axiales con el formato de las imágenes de entrenamiento:

- orientación radiológica;
- slabs de 5 mm;
- ventana cerebral L40/W80;
- recorte cuadrado alrededor de la cabeza;
- solo los cortes con parénquima.

Se aceptan inclinaciones de gantry de hasta 30°. `src/evaluate_external.py` puntúa cada corte con los checkpoints del fold 0 de las 3 semillas y agrega por paciente: la media de los 3 cortes más altos, el máximo, la media y, de forma post hoc, la media de los cortes medios. Reporta sensibilidad por tipo de tumor, especificidad por fuente negativa y AUROC, con intervalos bootstrap por paciente.

```powershell
.\.venv\Scripts\python.exe -m src.external --sysu_dir D:/datasets/external/sysu_ct_mri --cq500_dir D:/datasets/external/cq500 --output_dir D:/datasets/external/prepared
.\.venv\Scripts\python.exe -m src.evaluate_external
```

`D:/datasets/external/cq500/qure.headct.study/` debe contener `reads.csv` y los zips de los estudios negativos. Alcanza con descargar esos zips del torrent. El reporte queda en `results/external/external_report.md`.

### 2.8. Cambio de dominio y sonda lineal externa

`src/domain_shift.py` hace dos análisis exploratorios para explicar el fallo externo:

1. **Clasificador de dominio:** una regresión logística que predice si un corte viene de Kaggle o de las fuentes externas. Usa histogramas de intensidad dentro de la cabeza y características profundas, con CV agrupada por grupo pHash y por paciente.
2. **Sonda lineal externa:** una regresión logística ajustada sobre los cortes externos, con CV estratificada y agrupada por paciente (5 particiones × 5 repeticiones, `C` elegido por CV interna). Se usan características de ImageNet y de los checkpoints $T_3$ enmascarados (semilla 42, fold 0). La puntuación de cada paciente es la media de sus 3 cortes más altos.

```powershell
.\.venv\Scripts\python.exe -m src.domain_shift
```

Las características se guardan en `results/domain_shift/features/` y el reporte en `results/domain_shift/domain_shift_report.md`.

### 2.9. Intervalos de confianza de la latencia ($H_2$)

`src/latency_ci.py` mide la latencia en GPU (FP32, lote 1) en 60 rondas de 30 pasadas por modelo, aleatorizando el orden de los modelos en cada ronda. Calcula por *bootstrap* de rondas tres resultados:

- El IC 95% de la mediana de cada modelo ($H_{2a}$).
- La diferencia pareada de MobileNetV4 frente a los demás ($H_{2b}$).
- La frecuencia con que cada modelo queda en la frontera de Pareto al remuestrear también las 15 corridas de $T_3$ enmascarado ($H_{2c}$).

```powershell
.\.venv\Scripts\python.exe -m src.latency_ci
```

El reporte queda en `results/latency_ci/latency_ci_report.md`.

---

### 2.10. Análisis de robustez

`src/run_robustness.py` implementa los análisis de `odd/tasks/reviewer-robustness.md`: estratos de casi duplicados, modelo solo-fondo, exclusión por exportación (LOEO) y armonización de intensidad de los cortes externos. `src/domain_shift.py` añade los controles de la sonda lineal (histograma y codificador aleatorio) y la línea base médica BiomedCLIP (Hugging Face, `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, revisión fijada en el código).

```powershell
.\.venv\Scripts\python.exe -m src.run_robustness neighbors
.\.venv\Scripts\python.exe -m src.run_grid --mask_mode background --seeds 42 --treatments t3_full --output_dir results/robustness/background_only
.\.venv\Scripts\python.exe -m src.run_robustness loeo
.\.venv\Scripts\python.exe -m src.run_robustness harmonize
.\.venv\Scripts\python.exe -m src.evaluate_external --manifests D:/datasets/external/harmonized/manifest_sysu.csv D:/datasets/external/harmonized/manifest_cq500.csv --output_dir results/robustness/external_harmonized
.\.venv\Scripts\python.exe -m src.domain_shift --output_dir results/robustness/medical_encoder --feature_dir results/domain_shift/features
.\.venv\Scripts\python.exe -m src.run_robustness report
```

El informe consolidado queda en `results/robustness/robustness_report.md`.

---

## 3. Script Principal de Tesis: `src/train_comparison.py`

Compara rigurosamente **MobileNetV4**, **RepViT** y **SHViT** (y opcionalmente **MobileNetV3** como baseline del artículo seminal de Mathivanan et al. 2024):

### Variables Evaluadas:
1. **Desempeño Predictivo:** Accuracy, Sensibilidad (Recall), Especificidad, Precisión, F1-Score y AUC-ROC.
2. **Eficiencia Computacional:**
   - **Latencia de inferencia:** Milisegundos por imagen en GPU con sincronización estricta (`torch.cuda.synchronize()`).
   - **Throughput:** Cuadros procesados por segundo (FPS).
   - **Parámetros:** Cantidad de parámetros del modelo (M).
   - **Memoria VRAM:** Consumo pico en MiB.

### Comandos de Ejecución en PowerShell:

Por defecto se usan los splits por grupos (`--split group`), así que primero hay que generarlos con `src.build_splits`. Los resultados se guardan en `results/group_cv/seed{S}/{tratamiento}/fold{k}/`.

- **Prueba rápida de verificación (smoke test, fold 0):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_comparison.py --max_samples 20 --epochs 2 --fold 0
  ```

- **Ejecución completa (5 folds de una semilla y un tratamiento):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_comparison.py --seed 42 --treatment t3_full
  ```

- **Reproducir el split antiguo por imagen (solo para comparar con resultados previos):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_comparison.py --split legacy
  ```

- **Incluir el baseline del artículo semilla (MobileNetV3):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_comparison.py --models mobilenetv4 repvit shvit mobilenetv3 --epochs 20
  ```

---

## 4. Script del Modelo Híbrido Semilla: `src/train_hybrid.py`

Implementa el pipeline del artículo:
> *Ghasemi et al. (2025) "Detection and classification of brain tumor using a hybrid learning model in CT scan images"* (Scientific Reports 15:35085).

- Preprocesamiento: recorte craneal, resize a 256×256, filtro mediano 3×3 y ecualización de histograma (CDF).
- Extracción: LBP (65,536) + HOG (72,900) con `SelectKBest` ($k=10,000$), Mediana (1), ResNet-50 (2,048) y AlexNet (9,216) $\rightarrow$ **21,265 dimensiones**.
- Clasificador: MLP de 5 capas densas con BatchNorm y Dropout (0.3).

### Comandos:
```powershell
# Entrenamiento del modelo híbrido
.\.venv\Scripts\python.exe src\train_hybrid.py --mode hybrid --epochs 100

# Estudio de ablación completo (Base vs ResNet vs AlexNet vs Híbrido)
.\.venv\Scripts\python.exe src\train_hybrid.py --mode all_ablation
```

---

## 5. Notebooks Interactivos

0. **[`notebooks/03_figuras_paper.ipynb`](notebooks/03_figuras_paper.ipynb)**: Figuras del paper (`latex_simbig/main.tex`) a partir de los resultados guardados, sin entrenar. Abrilo con `.venv\Scripts\jupyter lab`. El mismo código se ejecuta por consola con `python -m src.paper_figures` (escribe los PDF en `latex_simbig/figures/`; `--only roc pareto` regenera solo algunas).
1. **[`notebooks/02_comparacion_mobilenetv4_repvit_shvit.ipynb`](notebooks/02_comparacion_mobilenetv4_repvit_shvit.ipynb)**: Cuaderno para la defensa y sustentación del proyecto de investigación. Contiene la carga de datos, benchmarking de latencia, entrenamiento y generación de la gráfica de la **frontera de trade-off (Desempeño vs Latencia)**.
2. **[`notebooks/01_reproduccion_articulo_semilla.ipynb`](notebooks/01_reproduccion_articulo_semilla.ipynb)**: Visualización paso a paso del pipeline de preprocesamiento, extracción y ablación del modelo híbrido.
3. **[`notebooks/00_verificar_entorno.ipynb`](notebooks/00_verificar_entorno.ipynb)**: Verificación básica del entorno CUDA y kernelspec.

---

## 6. Resultados y Gráficos Generados

`results/` no se versiona en git (unos 690 MB). Hay un respaldo comprimido en la release privada [`results-2026-12-02`](https://github.com/kevinpariona27/tumorescerebrales/releases/tag/results-2026-12-02) (SHA-256 `f97209ba0aac0ebecedb5a71f248686e4ad414975179683624ac0c521fabd03d`). Para restaurarlo desde la raíz del repositorio:

```powershell
gh release download results-2026-12-02
tar -xzf results-2026-12-02.tar.gz
```

Las salidas se guardan en [`results/`](results/) y [`results/plots/`](results/plots/):
- `comparison_accuracy_f1.png`: Comparativa de exactitud y F1-score entre arquitecturas.
- `comparison_latency_fps.png`: Comparativa de latencia en ms y throughput (FPS) en GPU.
- `tradeoff_accuracy_vs_latency.png`: Gráfico de dispersión de la frontera de equilibrio exactitud vs velocidad.
- `roc_curves_comparison.png`: Curvas ROC multicurva para evaluar la capacidad discriminativa.
- `comparison_summary.json`: Reporte cuantitativo reproducible en formato JSON.

---

## 7. Licencia y cita

El código se distribuye bajo licencia MIT. Los conjuntos de datos conservan sus licencias originales y deben obtenerse de sus fuentes. Para citar este trabajo, use los metadatos de [`CITATION.cff`](CITATION.cff); la versión 1.0.0 está archivada en Zenodo con DOI [10.5281/zenodo.24765848](https://doi.org/10.5281/zenodo.24765848), y el DOI [10.5281/zenodo.24765847](https://doi.org/10.5281/zenodo.24765847) apunta siempre a la última versión.
