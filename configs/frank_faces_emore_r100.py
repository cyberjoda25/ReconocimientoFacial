from easydict import EasyDict as edict

config = edict()

# --- Modelo y entrenamiento ---
config.network = "r100"               # Backbone: ResNet100
config.embedding_size = 512           # Tamaño del vector facial
config.margin_list = (1.0, 0.5, 0.0)  # Parámetros ArcFace
config.fp16 = True                    # Mixed precision
config.momentum = 0.9
config.weight_decay = 5e-4
config.batch_size = 32                # Ajustado a tu GPU (8GB–12GB)
config.lr = 0.1
config.verbose = 2000                 # Cada cuántos steps evaluar/verificar
config.sample_rate = 1.0
config.dali = False                   # No usamos DALI
config.resume = True                  # 🔁 Reanuda si existe checkpoint
config.output = "/home/debian/master/insightface/recognition/arcface_torch/work_dirs/frank"  # Carpeta de salida

# --- Dataset ---
config.rec = "/home/debian/master/datasets/faces_emore"  # Ruta a train.rec y train.idx
config.num_classes = 93431         # Identidades del dataset MS1MV3
config.num_image = 5908396         # Total de imágenes detectadas
config.num_epoch = 30              # Épocas totales
config.warmup_epoch = 0
config.val_targets = ['lfw', 'cfp_fp', 'agedb_30']  # Validaciones incluidas

# --- Checkpoints y logging ---
config.ckpt_interval = 2000        # Guardar cada 2000 steps
config.ckpt_epoch_interval = 1     # Guardar al final de cada época
config.save_all_states = True      # Guarda pesos, optimizador y scheduler
config.save_model_only = False
config.save_optimizer = True
config.frequent = 2000             # Frecuencia de log intermedio
config.gradient_acc = 1            # Acumulación de gradientes
config.num_workers = 4             # Hilos del DataLoader

# --- Notas ---
# Si tienes más VRAM (por ejemplo 16GB), puedes subir config.batch_size a 64.
# Los checkpoints se guardarán en work_dirs/frank/
