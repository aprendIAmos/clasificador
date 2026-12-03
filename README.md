# Clasificación de frutas con redes convolucionales (CNN)

**Hugo D. Peña · aprendIAmos**

Proyecto educativo de visión por computadora con Python, TensorFlow y Keras. El objetivo es distinguir manzanas y naranjas y visualizar el funcionamiento de una CNN.

## Caso de estudio interactivo

[Explorar el proyecto, simuladores y resultados](https://cnn-fruit-classifier.netlify.app/)

## Material audiovisual
- [Exposición IFTS 24: redes convolucionales desde cero](https://www.youtube.com/watch?v=tdz72eWVvQk)
- [Construcción del clasificador en Python](https://www.youtube.com/watch?v=avgReYQDIl8)
- [Prueba del clasificador](https://www.youtube.com/watch?v=2ckFCzCWuJY)

## Notebooks
| Notebook | Contenido |
|---|---|
| [01](notebooks/01_clasificador_frutas.ipynb) | Entrenamiento, evaluación, data augmentation, TensorBoard y variantes del modelo. |
| [02](notebooks/02_filtros_aleatorios.ipynb) | Simulación visual con filtros aleatorios. |
| [03](notebooks/03_filtros_entrenados.ipynb) | Simulación visual con pesos convolucionales extraídos de un modelo entrenado. |
| [04](notebooks/04_comparacion_modelos.ipynb) | Experimento de resolución y canales, con evaluación en un conjunto de prueba separado. |
| [05](notebooks/05_crea_tu_propia_cnn.ipynb) | Actividad para estudiantes: resolución, canales, filtros, kernels, neuronas, batch size y épocas configurables. |

Los notebooks 02 y 03 ilustran operaciones mediante OpenCV. Sus mapas y capas densas no constituyen una reproducción exacta de la inferencia Keras. En el notebook 03, las capas densas se inicializan de nuevo. La inferencia real se realiza con el modelo de Keras.

## Resultados registrados del notebook 04

| Entrada | Accuracy (test) | F1 ponderado | Parámetros | Tiempo/época | RAM dataset |
|---|---:|---:|---:|---:|---:|
| 100 × 100 × 1 | 78,22 % | 78,20 % | 1,73 M | 2,7 s | 155 MB |
| 256 × 256 × 1 | 69,97 % | 69,45 % | 14,84 M | 11,6 s | 517 MB |
| 100 × 100 × 3 | 92,41 % | 92,41 % | 1,73 M | 5,3 s | 238 MB |

Una corrida registrada con semilla 42 en Google Colab (TensorFlow 2.20, GPU T4). El incremento de resolución también modifica la cantidad de parámetros debido a Flatten. Estos resultados no aíslan causalmente la resolución ni establecen una superioridad universal del color. Una extensión sería controlar el número de parámetros y repetir con varias semillas.

## Ejecución
1. Abre los notebooks en Google Colab y monta Drive cuando corresponda.
2. Ajusta BASE_DIR y MODEL_DIR a tus carpetas. Para 01, organiza las imágenes en trainA (manzanas), trainB (naranjas), testA (manzanas) y testB (naranjas). Para 04 se usan trainA y trainB con partición estratificada.
3. Ejecuta 01 antes de 03 y ajusta RUTA al archivo cnn_aug_expo.keras generado.
4. En 02 y 03 puedes sustituir URL_IMAGEN por una imagen propia o autorizada.
5. Para 05, prepara las carpetas Manzanas y Naranjas bajo /content/dataset/Naranjas_y_Manzanas y cambia los parámetros de la primera celda.

No se incluyen las imágenes del dataset ni se indica una licencia de redistribución. Usa un conjunto de imágenes de procedencia y permisos conocidos.

## Scripts originales
El proyecto también conserva entrenador.py, predictor.py y los modelos H5 históricos. La corrección propuesta de entrenador.py utiliza los arrays de test al mezclar el test. Los pesos históricos no se reentrenaron. El script utiliza el test para validación durante el entrenamiento de su segunda variante; los resultados de referencia de este README proceden del notebook 04, no de esos archivos históricos.

## Autor
Hugo D. Peña · [aprendIAmos](https://www.youtube.com/@aprendIAmos)
