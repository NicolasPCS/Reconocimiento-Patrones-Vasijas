# Reconocimiento de patrones en vasijas arqueológicas

Repositorio de trabajo para preparar datos arqueológicos y comparar métodos de detección, segmentación y búsqueda visual de patrones. El desarrollo está organizado por versiones; cada una conserva sus propios scripts, datos, checkpoints y resultados.

## Versiones

### `v1`: primeros experimentos

Contiene las primeras exportaciones del dataset de Cerámica-Arica-1, remapeo de clases, aumentación manual y experimentos iniciales de YOLO, RT-DETR, Mask R-CNN y SAM. Se mantiene como historial reproducible de los experimentos iniciales.

### `v2`: preparación y modelos supervisados

Es la línea de trabajo para datos anotados en formato YOLO y entrenamiento/evaluación supervisados.

- `v2/data/`: exportaciones y versiones procesadas. Entre ellas `yolov11`, `no_color_crop_vessels` y `no_color_crop_vessels_aug`.
- `v2/scripts/`: auditoría del dataset, remapeo/creación de versiones, recorte de vasijas, aumentación, entrenamiento y evaluación.
- `v2/experiments/`: configuraciones, logs, pesos, métricas y visualizaciones de las corridas.
- `v2/checkpoints/`: checkpoints externos, por ejemplo el de SAM.

Los scripts de entrenamiento disponibles cubren YOLO11 detección/segmentación, RT-DETR y RT-DETR-X detección, DINOv3 detección/segmentación, Mask R-CNN, SAM con decoder ajustable y RF-DETR segmentación. Algunos requieren dependencias y checkpoints específicos; revisar cada script y su entorno antes de ejecutar. DINOv3 y modelos de segmentación pesados pueden tener requisitos importantes de memoria.

### `v3`: análisis visual y retrieval

Se enfoca en análisis por imagen y comparación de embeddings preentrenados (DINOv2 y CLIP), sin ajuste fino. Puede comparar cerámica, Arte Rupestre y geoglifos.

- `v3/scripts/prepare_sample.py`: selecciona hasta 100 imágenes, una vista por artefacto, elimina duplicados exactos por SHA-256 y **copia** las imágenes a `v3/data/samples/<nombre_del_dataset>/`; también crea un manifiesto CSV.
- `v3/scripts/run_pretrained_retrieval.py`: vecinos más cercanos a partir de un manifiesto. Acepta una sola materialidad; en ese caso la búsqueda es dentro de ese conjunto.
- `v3/scripts/run_center_crop_retrieval.py`: mismo análisis usando el recorte central de la imagen.
- `v3/scripts/run_full_image_materiality_retrieval.py`: compara imágenes completas (sin recorte central) de cerámica, Arte Rupestre y EAA/geoglifos.
- `v3/scripts/evaluate_ceramics_photos.py`: evaluación supervisada de modelos de detección/segmentación sobre fotos de cerámica, con Ground Truth, predicciones y resultados por imagen.
- `v3/experiments/`: resultados de retrieval y revisión por foto.

`v3/data/README.md` describe cómo se accede a los datos. En general, los datasets fuente no se duplican en `v3`; las muestras sí se copian para tener entradas reproducibles. El manifiesto identifica las rutas y los artefactos seleccionados.

## Datos y anotaciones

Los datasets supervisados usan la estructura YOLO habitual:

```text
dataset/
  data.yaml
  train/images/  train/labels/
  valid/images/  valid/labels/
  test/images/   test/labels/
```

`data.yaml` define las rutas de los splits y los nombres de clases. Las etiquetas pueden ser cajas YOLO (detección) o polígonos YOLO (segmentación). Algunos exports usan `val` en lugar de `valid`; revisar el YAML y el script correspondiente.

Mantener `test` reservado para la evaluación final de modelos supervisados. El retrieval de `v3` es exploratorio y no entrena con etiquetas; si su manifiesto incluye imágenes que vienen de `test`, estas entrarán en el análisis de vecinos. No interpretar similitud visual como precisión, clasificación correcta o evidencia de rendimiento de un detector.

## Flujo habitual en `v2`

Desde la raíz del repositorio:

```bash
cd v2

# Auditar splits, etiquetas inválidas y duplicados entre particiones
python scripts/audit_dataset.py data/yolov11

# Crear una versión aumentada del dataset recortado; valid/test se conservan
python scripts/augment_vasijas.py \
  --input-dir data/no_color_crop_vessels \
  --output-dir data/no_color_crop_vessels_aug \
  --copies 6 --profile balanced --seed 42 --preview 20

# Entrenamiento: los parámetros por defecto están definidos en cada script
python scripts/train_yolov11_det.py
python scripts/train_yolov11_seg.py
python scripts/train_rtdetr_det.py
```

Los scripts suelen crear sus resultados bajo `v2/experiments/<nombre_del_experimento>/`. Ver `--help` cuando el script exponga CLI; varios scripts de entrenamiento usan constantes configurables dentro del archivo. Antes de entrenar, confirmar que el `data.yaml` apunta a la versión deseada y que las clases corresponden a las anotaciones.

Evaluaciones existentes incluyen `evaluate_detectors_by_size.py` (detección agrupada por tamaño de caja) y `evaluate_segmentation_views.py` (métricas de máscaras y análisis por imagen). Consultar `--help` para especificar checkpoints y modelos.

## Flujo de muestra y retrieval en `v3`

Desde la raíz del repositorio:

```bash
cd v3

# Crear una muestra reproducible desde un directorio de imágenes
python scripts/prepare_sample.py /ruta/al/dataset

# Comparar DINOv2 y CLIP entre cerámica, Arte Rupestre y EAA/geoglifos
python scripts/run_full_image_materiality_retrieval.py \
  --top-k 10 --batch-size 16 --seed 42 --device auto
```

La muestra se guarda en `v3/data/samples/<nombre_del_dataset>/manifest.csv`. Para una búsqueda dentro de un solo conjunto:

```bash
python scripts/run_pretrained_retrieval.py \
  --manifest data/samples/<nombre_del_dataset>/manifest.csv \
  --top-k 10 --batch-size 16 --device auto
```

Los experimentos se guardan bajo `v3/experiments/` con configuración, embeddings, vecinos, resúmenes y hojas de contacto. El comparador entre materialidades toma por defecto el manifiesto `data/samples/no_color_crop_vessels/manifest.csv` y las carpetas `data/Arte_Rupestre` y `data/EAA_geoglifos_crops_por_poligono`; se pueden reemplazar mediante argumentos CLI.