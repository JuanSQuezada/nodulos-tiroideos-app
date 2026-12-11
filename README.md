# Clasificación de nódulos tiroideos en ecografía con deep learning

Demostración del trabajo de titulación de Juan Quezada (ESPOCH, 2026), dentro del proyecto DIPI-086 OPTIMUS-THY.

Compara ResNet50, ResNet101, ResNet152 y EfficientNetV2-S, entrenadas con el mismo protocolo sobre los recortes
de la región de interés (margen del 10 %, cuadrados, 224 × 224 px) del conjunto TN5000.

El clasificador acepta:
1. una ecografía y un recuadro dibujado con el ratón;
2. una ecografía y las coordenadas `xmin, ymin, xmax, ymax`;
3. un lote de ecografías con anotaciones PASCAL VOC (XML) o CSV; si traen etiqueta, calcula métricas.

Cada predicción incluye su mapa Grad-CAM.

## Despliegue

App de Streamlit (`app.py`). Los modelos (`<arch>.keras`, sin estado del optimizador) se descargan del repositorio
de Hugging Face `juansquezada/nodulos-tiroideos-modelos`; si es privado, definir el secreto `HF_TOKEN`.
En local también se pueden copiar a `models/`.

**Prototipo de investigación. No es un dispositivo médico.**
