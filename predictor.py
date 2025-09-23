import tensorflow as tf
import numpy as np
import cv2
from keras_preprocessing.image import img_to_array

# declaramos las rutas de los modelos
ruta_modelo1 = "modeloCNN1.h5"
ruta_modelo2 = "modeloCNN2.h5"

# cargamos los modelos desde las rutas
modeloCNN1 = tf.keras.models.load_model(ruta_modelo1)
modeloCNN2 = tf.keras.models.load_model(ruta_modelo2)

# generar la activación de la cámara
cap = cv2.VideoCapture(0)

# tomar un frame y procesarlo para pasarlo por el .predict() del modelo
while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (100,100), interpolation=cv2.INTER_CUBIC)
    gray = np.array(gray).astype(float) / 255.0

    img = img_to_array(gray)
    img = np.expand_dims(img, axis=0)

    prediction = modeloCNN2.predict(img)
    prediction = prediction[0]
    prediction = prediction[0]
    print(prediction)

    if prediction <= 0.3:
        cv2.putText(frame, "Manzana", (200,70), cv2.FONT_HERSHEY_PLAIN, 3, (0,0,255), 2)
    elif prediction >= 0.98:
        cv2.putText(frame, "Naranja", (200,70), cv2.FONT_HERSHEY_PLAIN, 3, (0,255,0), 2)
    
    cv2.imshow("CNN2", frame)
    t = cv2.waitKey(1)
    if t == 27:
        break
cv2.destroyAllWindows()
cap.release()