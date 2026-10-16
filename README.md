# Entorno local para investigación con CT

Este proyecto verifica CUDA y la ejecución de MobileNetV4, RepViT y SHViT con entradas sintéticas. No entrena, no descarga pesos y no modifica el dataset. La prueba no demuestra precisión, validez clínica ni rendimiento comparativo.

## Inicio rápido en PowerShell

Abra esta carpeta en VS Code. No necesita activar el entorno ni cambiar las políticas de PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe src\verificar_entorno.py
```

Seleccione **Python: Select Interpreter** y elija `.venv\Scripts\python.exe`. Abra `notebooks/00_verificar_entorno.ipynb`, seleccione manualmente el kernel **Python (tumorescerebrales)** y ejecute todas las celdas. El intérprete predeterminado no cambia automáticamente el kernel de notebooks existentes.

Para abrir JupyterLab como alternativa:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

## Entorno y recreación

Python 3.13.16 x64; torch 2.10.0+cu128; torchvision 0.25.0+cu128; timm 1.0.30. Las versiones completas están fijadas en `requirements.txt`; los resultados observados están en `configs/environment.json`. CUDA 12.8 viene con los wheels: no instale un Toolkit independiente ni cambie el driver para seguir esta guía.

En una carpeta nueva, con CPython 3.13 x64 instalado, use su ejecutable real (no el alias de Microsoft Store):

```powershell
& '<ruta-al-python-3.13.exe>' -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --only-binary=:all: --timeout 20 --retries 0 -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name tumorescerebrales --display-name 'Python (tumorescerebrales)'
.\.venv\Scripts\python.exe src\verificar_entorno.py
```

Sustituya el marcador de ruta antes de ejecutar. Los pins CUDA usan URLs oficiales con SHA-256; el wheel torch ocupa aproximadamente 2,87 GB. Una conexión lenta puede impedir la instalación: conserve la descarga parcial y verifique el hash antes de usar un wheel local. No hay fallback a CPU. El kernel queda dentro de `.venv`; registre nuevamente el kernel si mueve o recrea el entorno.

## Qué comprueba

- Versiones, ejecutable Python, disponibilidad CUDA, nombre de GPU y VRAM.
- Multiplicación CUDA y tres inferencias independientes con `pretrained=False`, modo evaluación/inferencia y entrada `[2,3,224,224]`.
- Salidas `[2,2]` finitas y limpieza de memoria entre modelos.

La memoria libre depende de otras aplicaciones. Las salidas provienen de pesos aleatorios y no son predicciones útiles.

## Fuentes oficiales y siguiente paso

- [Versiones de PyTorch](https://pytorch.org/get-started/previous-versions/)
- [Wheels torch CUDA 12.8](https://download.pytorch.org/whl/cu128/torch/)
- [Wheels torchvision CUDA 12.8](https://download.pytorch.org/whl/cu128/torchvision/)
- [Documentación timm](https://huggingface.co/docs/timm/index)

## Reproducción del Artículo Semilla (Ghasemi et al., 2025)

El script `src/train_hybrid.py` reproduce el pipeline del artículo:
> **"Detection and classification of brain tumor using a hybrid learning model in CT scan images"**  
> *Scientific Reports (2025) 15:35085* | DOI: 10.1038/s41598-025-18979-8

### Componentes del pipeline:
1. **Preprocesamiento:** Recorte de contorno cerebral (*brain cropping*), redimensionamiento a 256×256, escala de grises, filtro mediano 3×3 y ecualización de histograma (CDF).
2. **Características:**
   - **Handcrafted:** LBP ($n=65,536$) + HOG ($n=72,900$) + Mediana de intensidad ($1$).
   - **Deep Features:** ResNet-50 ($2,048$) y AlexNet ($9,216$) congelados en GPU.
3. **Selección:** `SelectKBest` ($k=10,000$) sobre las 138,436 características tradicionales.
4. **Fusión:** Vector híbrido unificado de **21,265 dimensiones** ($10,000 + 2,048 + 9,216 + 1$).
5. **Clasificador MLP:** 5 capas densas (1024, 512, 256, 64, 2) con BatchNorm, Dropout(0.3), ReLU y Adam ($lr=0.0001$).

### Comandos de ejecución:

- **Prueba rápida (smoke test):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_hybrid.py --max_samples 50 --epochs 5
  ```

- **Entrenamiento y evaluación del Modelo Híbrido (21,265 dims):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_hybrid.py --mode hybrid --epochs 100
  ```

- **Estudio de ablación completo (Base vs ResNet vs AlexNet vs Híbrido):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_hybrid.py --mode all_ablation
  ```

- **Validación Cruzada (5-Fold Cross Validation):**
  ```powershell
  .\.venv\Scripts\python.exe src\train_hybrid.py --mode hybrid --k_folds 5
  ```

Los resultados, métricas en formato JSON, matrices de confusión y curvas de aprendizaje se guardan automáticamente en `results/` y `results/plots/`. También puede ejecutarse de forma interactiva en `notebooks/01_reproduccion_articulo_semilla.ipynb`.

