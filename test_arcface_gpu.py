import torch
import time
from torch import nn

print("=" * 60)
print("🚀 Verificando entorno PyTorch con GPU")
print("=" * 60)

# Verifica CUDA
print("PyTorch versión:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU detectada:", torch.cuda.get_device_name(0))
else:
    print("⚠️ No se detecta GPU activa, revisa instalación de CUDA o PyTorch cu124")

# Modelo de prueba (simula ArcFace backbone)
model = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(128, 512)
)

# Datos simulados (imagen 112x112, como usa ArcFace)
x = torch.randn(32, 3, 112, 112)

# Prueba en CPU
start = time.time()
for _ in range(50):
    _ = model(x)
cpu_time = time.time() - start
print(f"\n🧠 Tiempo en CPU: {cpu_time:.3f} s")

# Prueba en GPU (si disponible)
if torch.cuda.is_available():
    model = model.to("cuda")
    x = x.to("cuda")
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(50):
        _ = model(x)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"⚡ Tiempo en GPU: {gpu_time:.3f} s")
    print(f"🏎️ Aceleración: {cpu_time / gpu_time:.1f}x más rápido")
else:
    print("🚫 No se ejecutó en GPU porque CUDA no está disponible")

print("\n✅ Verificación completada")
print("=" * 60)
