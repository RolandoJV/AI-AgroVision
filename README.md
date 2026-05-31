# 🌿 AgroVisionAI

Sistema inteligente para la detección de enfermedades en cultivos agrícolas mediante análisis de imágenes y aprendizaje supervisado.

> Proyecto universitario — Inteligencia Artificial II  
> Facultad de Ingeniería en Telecomunicaciones, Informática y Biomédica  
> Universidad de Oriente · Carrera Ingeniería Informática · 2025–2026

---

## 📋 Descripción

AgroVisionAI es una aplicación de Visión por Computadora que permite clasificar imágenes de hojas agrícolas como **sanas (Healthy)** o **enfermas (Diseased)** de forma automática. El sistema utiliza un modelo de red neuronal convolucional entrenado con el dataset PlantVillage y está diseñado para apoyar a agricultores en la detección temprana de enfermedades, reduciendo pérdidas de cosecha y mejorando la productividad.

---

## 🎯 Problema que resuelve

La identificación manual de enfermedades agrícolas es lenta, subjetiva y depende del conocimiento técnico del agricultor. En muchos casos las enfermedades se detectan tarde, lo que provoca pérdidas de cosechas, aumento de costos de producción y disminución del rendimiento. En zonas rurales, además, el acceso a especialistas agrícolas puede ser limitado.

---

## ✅ Objetivos

- Recolectar y organizar imágenes de cultivos sanos y enfermos
- Preprocesar imágenes para entrenamiento del modelo
- Entrenar un modelo de clasificación binaria con aprendizaje supervisado
- Implementar una interfaz interactiva para analizar imágenes en tiempo real
- Evaluar el rendimiento del modelo mediante métricas de clasificación

---

## 🧠 Modelo y tecnología

El sistema emplea **Transfer Learning** sobre **MobileNetV2**, una arquitectura de red neuronal convolucional optimizada para clasificación de imágenes en entornos con recursos limitados.

### Arquitectura del modelo

```
MobileNetV2 (base preentrenada, ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
Dropout (0.3)
    ↓
Dense (128, ReLU)
    ↓
Dense (1, Sigmoid) → Healthy / Diseased
```

- Parámetros totales: 2,422,081
- Parámetros entrenables: 164,097
- Precisión en validación: **94.2%**
- Entrenamiento detenido automáticamente con `EarlyStopping`

---

## 🌱 Cultivos soportados

| Cultivo | Estado sano | Estado enfermo |
|---------|-------------|----------------|
| Tomate | Tomato___healthy | Tomato___Late_blight |
| Maíz | Corn_(maize)___healthy | Corn_(maize)___Common_rust_ |
| Papa | Potato___healthy | Potato___Late_blight |

> El sistema fue diseñado para expandirse posteriormente a otros cultivos del contexto agrícola cubano, como café.

---

## 📦 Dataset

Se utilizó el dataset público **PlantVillage**, ampliamente empleado en investigaciones de Visión por Computadora aplicadas a la agricultura.

- Fuente: [Kaggle — emmarex/plantdisease](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Imágenes de entrenamiento: 480 (240 healthy / 240 diseased)
- Imágenes de validación: 120 (60 healthy / 60 diseased)
- Resolución de entrada: 224×224 píxeles

---

## 🛠 Tecnologías utilizadas

| Librería | Uso |
|----------|-----|
| Python 3.10 | Lenguaje principal |
| TensorFlow / Keras | Entrenamiento del modelo |
| MobileNetV2 | Arquitectura base (Transfer Learning) |
| OpenCV | Procesamiento de imágenes |
| Streamlit | Interfaz web interactiva |
| NumPy | Manejo de arrays |
| Pillow | Carga y redimensionamiento de imágenes |
| Matplotlib | Visualización de resultados |

---

## 📁 Estructura del proyecto

```
AgroVisionAI/
├── dataset/
│   ├── train/
│   │   ├── healthy/          # 240 imágenes de entrenamiento sanas
│   │   └── diseased/         # 240 imágenes de entrenamiento enfermas
│   └── validation/
│       ├── healthy/           # 60 imágenes de validación sanas
│       └── diseased/          # 60 imágenes de validación enfermas
├── train_model.py             # Script de entrenamiento
├── app.py                     # Interfaz Streamlit
├── best_model.keras           # Modelo guardado (mejor epoch)
├── plant_disease_model.keras  # Modelo guardado (epoch final)
└── README.md
```

---

## 🚀 Instalación y uso

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/AgroVisionAI.git
cd AgroVisionAI
```

### 2. Crear entorno virtual e instalar dependencias

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

pip install tensorflow opencv-python pillow matplotlib streamlit numpy scipy
```

### 3. Preparar el dataset

Descarga el dataset PlantVillage desde Kaggle y organiza las imágenes en la estructura de carpetas indicada arriba (480 imágenes de entrenamiento + 120 de validación).

### 4. Entrenar el modelo

```bash
python train_model.py
```

Al finalizar se generará el archivo `best_model.keras`.

### 5. Ejecutar la aplicación

```bash
streamlit run app.py
```

Se abrirá automáticamente en `http://localhost:8501`. Sube una imagen de hoja y el sistema indicará si la planta está sana o enferma junto con el porcentaje de confianza.

---

## 📊 Resultados del entrenamiento

| Epoch | Train Accuracy | Val Accuracy | Val Loss |
|-------|---------------|--------------|----------|
| 1 | 75.2% | 85.8% | 0.2826 |
| 2 | 90.2% | 90.0% | 0.2598 |
| 3 | 92.9% | 90.0% | 0.2000 |
| 4 ⭐ | 93.9% | **90.8%** | **0.1803** |
| 7 | 94.5% | 91.6% | — |

> El `EarlyStopping` detuvo el entrenamiento en el epoch 7 y restauró los pesos del epoch 4, que presentó la menor pérdida en validación.

---

## 👥 Integrantes

- Francis Alejandro Liranza Liranza
- Rolando Javier Villa Rodríguez
- Alejandro Manuel Tamayo Morales

---

## 📚 Referencias

- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419

- Hughes, D. P., & Salathé, M. (2015). *An Open Access Repository of Images on Plant Health to Enable the Development of Mobile Disease Diagnostics.* arXiv:1511.08060. https://arxiv.org/abs/1511.08060

- PlantVillage Dataset. Kaggle. https://www.kaggle.com/datasets/emmarex/plantdisease

- Howard, A. G., et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications.* https://arxiv.org/abs/1704.04861
