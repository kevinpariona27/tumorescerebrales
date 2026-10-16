# Investigación: Detección y Clasificación de Tumores Cerebrales en Tomografía Computarizada (CT)

**Estudiante:** Kevin Maik Pariona Vilca  
**Asignatura:** IS-481 Metodología de la Investigación Científica — Universidad Nacional de San Cristóbal de Huamanga (UNSCH)  
**Docente:** Dr. Jose Yauri  

### Propuesta de Investigación Aprobada
> **"Comparación del desempeño y la eficiencia computacional de MobileNetV4, RepViT y SHViT para la clasificación de imágenes de tumores cerebrales en tomografía computarizada mediante transferencia de aprendizaje."**
> 
> **Objetivo:** Comparar MobileNetV4, RepViT y SHViT para determinar cuál ofrece el mejor equilibrio entre desempeño de clasificación y tiempo de inferencia en imágenes CT etiquetadas con y sin tumor (`Healthy` vs `Tumor`).

---

## 1. Estructura del Repositorio

```plaintext
tumorescerebrales/
├── configs/
│   └── environment.json         # Registro verificado de especificaciones de hardware y paquetes
├── notebooks/
│   ├── 00_verificar_entorno.ipynb               # Verificación inicial de CUDA y modelos
│   ├── 01_reproduccion_articulo_semilla.ipynb   # Replicación del modelo híbrido (Ghasemi et al., 2025)
│   └── 02_comparacion_mobilenetv4_repvit_shvit.ipynb # Experimento de tesis (Pariona Vilca)
├── results/
│   ├── checkpoints/             # Mejores pesos guardados (.pt)
│   ├── plots/                   # Gráficos generados (ROC, matrices de confusión, trade-off)
│   ├── comparison_summary.json  # Resumen de resultados del benchmark comparativo
│   └── metrics_hybrid.json      # Resumen de resultados del modelo híbrido
├── src/
│   ├── dataset.py               # Preprocesamiento médico CT, aumentación y particionado estratificado
│   ├── evaluate.py              # Cálculo de métricas clínicas y utilidades gráficas
│   ├── feature_extractor.py     # Extracción LBP, HOG, mediana, ResNet50, AlexNet y SelectKBest
│   ├── models.py                # Red neuronal Multilayer Perceptron (MLP)
│   ├── train_comparison.py      # SCRIPT PRINCIPAL DE TESIS: MobileNetV4 vs RepViT vs SHViT
│   ├── train_hybrid.py          # Script de replicación del paper semilla Ghasemi et al. (2025)
│   └── verificar_entorno.py     # Test de inferencia sintética en CUDA
├── README.md                    # Este documento
└── requirements.txt             # Dependencias exactas con wheels CUDA 12.8
```

---

## 2. Dataset Utilizado

- **Dataset Público:** Subconjunto de Tomografía Computarizada (CT) de Kaggle ([murtozalikhon/brain-tumor-multimodal-image-ct-and-mri](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri)).
- **Ubicación local:** `C:\Users\kevin\Downloads\Brain Tumor CT scan Images`
- **Distribución de Clases:**
  - `Healthy` (Sin tumor): **2,300 imágenes**
  - `Tumor` (Con tumor): **2,318 imágenes**
  - **Total:** **4,618 imágenes** balanceadas (~50% / 50%).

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

- **Prueba rápida de verificación (smoke test):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_comparison.py --max_samples 20 --epochs 2
  ```

- **Ejecución completa del experimento de tesis (20 épocas, dataset completo):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_comparison.py --epochs 20 --batch_size 32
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

1. **[`notebooks/02_comparacion_mobilenetv4_repvit_shvit.ipynb`](notebooks/02_comparacion_mobilenetv4_repvit_shvit.ipynb)**: Cuaderno para la defensa y sustentación del proyecto de investigación. Contiene la carga de datos, benchmarking de latencia, entrenamiento y generación de la gráfica de la **frontera de trade-off (Desempeño vs Latencia)**.
2. **[`notebooks/01_reproduccion_articulo_semilla.ipynb`](notebooks/01_reproduccion_articulo_semilla.ipynb)**: Visualización paso a paso del pipeline de preprocesamiento, extracción y ablación del modelo híbrido.
3. **[`notebooks/00_verificar_entorno.ipynb`](notebooks/00_verificar_entorno.ipynb)**: Verificación básica del entorno CUDA y kernelspec.

---

## 6. Resultados y Gráficos Generados

Las salidas se guardan en [`results/`](results/) y [`results/plots/`](results/plots/):
- `comparison_accuracy_f1.png`: Comparativa de exactitud y F1-score entre arquitecturas.
- `comparison_latency_fps.png`: Comparativa de latencia en ms y throughput (FPS) en GPU.
- `tradeoff_accuracy_vs_latency.png`: Gráfico de dispersión de la frontera de equilibrio exactitud vs velocidad.
- `roc_curves_comparison.png`: Curvas ROC multicurva para evaluar la capacidad discriminativa.
- `comparison_summary.json`: Reporte cuantitativo reproducible en formato JSON.
