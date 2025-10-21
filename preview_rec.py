import mxnet as mx
import cv2
import numpy as np

# Rutas del dataset
rec_path = "/home/debian/master/datasets/faces_emore/train.rec"
idx_path = "/home/debian/master/datasets/faces_emore/train.idx"

# Cargar dataset
imgrec = mx.recordio.MXIndexedRecordIO(idx_path, rec_path, 'r')

# Ver cuántos registros hay
keys = list(imgrec.keys)
print(f"Total de imágenes: {len(keys)}")

# Mostrar algunas imágenes
for i in range(5):
    record = imgrec.read_idx(keys[i])
    header, s = mx.recordio.unpack(record)
    img = mx.image.imdecode(s).asnumpy()
    cv2.imshow(f"ID {int(header.label)}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cv2.waitKey(0)

cv2.destroyAllWindows()
