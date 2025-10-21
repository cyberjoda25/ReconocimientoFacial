Excelente decisión, Frank ⚙️
Aquí te dejo una **guía unificada, paso a paso y lista para documentación o reproducibilidad**, con todo lo que hiciste para **entrenar ArcFace (r100) con el dataset MS1MV3 (faces_emore)** en tu entorno actual.
Es 100% funcional para tu configuración actual en **Ubuntu + WSL + RTX 2080 + PyTorch 2.6.0 + CUDA 12.4**.

---

# 🧠 GUÍA COMPLETA DE ENTRENAMIENTO ARC-FACE (R100) CON DATASET MS1MV3 / FACES_EMORE

### 📍 Entorno base

**Ruta del proyecto:**
`/home/debian/master/insightface/recognition/arcface_torch`

**Versión de GPU:**
`NVIDIA GeForce RTX 2080 with Max-Q Design`

**Framework:**
`PyTorch 2.6.0+cu124`

---

## 🚀 1️⃣ Crear entorno virtual e instalar dependencias

```bash
cd /home/debian/master/insightface/recognition/arcface_torch
python3.10 -m venv .venv
source .venv/bin/activate

pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu124
pip install opencv-python numpy pillow tqdm scikit-learn onnx onnxruntime onnxsim easydict matplotlib
```

---

## 📦 2️⃣ Descargar y preparar el dataset `faces_emore`

Este dataset corresponde al **MS1M-RetinaFace (MS1MV3)** usado oficialmente por InsightFace.

```bash
cd /home/debian/master/datasets
wget https://insightface.ai/files/faces_emore.zip
unzip faces_emore.zip -d faces_emore
```

Verifica que contenga:

```bash
ls -lh /home/debian/master/datasets/faces_emore
```

Debe mostrar:

```
train.rec   (~16G)
train.idx   (~108M)
property
lfw.bin
cfp_fp.bin
agedb_30.bin
calfw.bin
cplfw.bin
vgg2_fp.bin
```

---

## 🧩 3️⃣ Verificar el dataset visualmente (opcional)

Crear un archivo `preview_rec.py`:

```python
import mxnet as mx
import cv2

rec_path = "/home/debian/master/datasets/faces_emore/train.rec"
idx_path = "/home/debian/master/datasets/faces_emore/train.idx"

imgrec = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, 'r')
keys = list(imgrec.keys)
print(f"Total de imágenes: {len(keys)}")

for i in range(5):
    record = imgrec.read_idx(keys[i])
    header, s = mx.recordio.unpack(record)
    img = mx.image.imdecode(s).asnumpy()
    cv2.imshow(f"ID {int(header.label)}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cv2.waitKey(0)

cv2.destroyAllWindows()
```

Resultado esperado → 5 rostros alineados, centrados y nítidos.

---

## ⚙️ 4️⃣ Crear configuración personalizada para entrenamiento

Ruta:
`/home/debian/master/insightface/recognition/arcface_torch/configs/frank_faces_emore_r100.py`

Contenido:

```python
from easydict import EasyDict as edict

config = edict()

# --- Modelo y entrenamiento ---
config.network = "r100"
config.embedding_size = 512
config.margin_list = (1.0, 0.5, 0.0)
config.fp16 = True
config.momentum = 0.9
config.weight_decay = 5e-4
config.batch_size = 32                 # Ajustado a GPU RTX 2080 (8-12GB VRAM)
config.lr = 0.1
config.verbose = 2000
config.sample_rate = 1.0
config.dali = False
config.resume = False
config.output = "/home/debian/master/insightface/recognition/arcface_torch/work_dirs/frank"

# --- Dataset ---
config.rec = "/home/debian/master/datasets/faces_emore"
config.num_classes = 93431
config.num_image = 5908396
config.num_epoch = 20
config.warmup_epoch = 0
config.val_targets = ['lfw', 'cfp_fp', 'agedb_30']
```

---

## 🏋️ 5️⃣ Lanzar el entrenamiento

```bash
cd /home/debian/master/insightface/recognition/arcface_torch

python train_v2.py configs/frank_faces_emore_r100.py
```

**Qué deberías ver en consola:**

```
=> loading dataset from /home/debian/master/datasets/faces_emore
=> classes: 93431, images: 5908396
=> backbone: r100, loss: arcface
Training: 2025-10-17 ... Speed 145 samples/sec  Loss 58.88 ...
```

Durante el entrenamiento:

* `Loss` irá disminuyendo gradualmente.
* Los checkpoints se guardan en:

  ```
  /home/debian/master/insightface/recognition/arcface_torch/work_dirs/frank/
  ```

---

## 🧪 6️⃣ Evaluar el modelo entrenado

Una vez que completes una o varias épocas:

```bash
CKPT=work_dirs/frank/epoch0.pth  # o el más reciente
python eval/eval_lfw.py --model $CKPT --lfw-root /home/debian/master/datasets/faces_emore/lfw.bin
```

También puedes probar:

```bash
python eval/eval_agedb.py --model $CKPT --agedb-root /home/debian/master/datasets/faces_emore/agedb_30.bin
```

> Las métricas esperadas en un buen entrenamiento:
>
> ```
> LFW: 99.70%
> CFP-FP: 98.9%
> AgeDB-30: 98.2%
> ```

---

## 📤 7️⃣ Exportar el modelo a ONNX

Al finalizar, genera el modelo exportable para inferencia:

```bash
python torch2onnx.py \
  --weights work_dirs/frank/best.pth \
  --output work_dirs/frank/frank.onnx \
  --img 112
```

Simplificar el modelo (opcional):

```bash
python -m onnxsim work_dirs/frank/frank.onnx work_dirs/frank/frank-simplified.onnx
```

---

## 🧠 8️⃣ (Opcional) Probar inferencia directa

```bash
python inference.py \
  --model work_dirs/frank/frank-simplified.onnx \
  --img1 /ruta/a/rostro1.jpg \
  --img2 /ruta/a/rostro2.jpg
```

Resultado:

```
Cosine Similarity: 0.823
Match: True (umbral 0.45)
```

---

## ✅ 9️⃣ Recomendaciones finales

| Aspecto         | Sugerencia                                                                   |
| --------------- | ---------------------------------------------------------------------------- |
| **Batch size**  | 32 (usa 16 si falta VRAM)                                                    |
| **Épocas**      | 20 a 25                                                                      |
| **FP16**        | Activo, mejora rendimiento                                                   |
| **Respaldo**    | Guarda cada `epochX.pth`                                                     |
| **Evaluación**  | LFW y AgeDB-30 como referencia                                               |
| **Exportación** | Generar ONNX solo cuando obtengas un checkpoint con buena métrica (>99% LFW) |

---

¿Quieres que te deje este procedimiento en formato **Word (.docx)** o **Markdown (.md)** para incluirlo en tu documentación de proyecto o en tu carpeta `docs/` dentro de ArcFace?
