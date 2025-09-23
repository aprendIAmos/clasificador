import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# rutas
ruta_train_apple = "dataset/trainA/"
ruta_train_orange = "dataset/trainB/"
ruta_test_apple = "dataset/testA/"
ruta_test_orange = "dataset/testB/" 

# fotos
fotos_train_apple = []
fotos_train_orange = []
fotos_test_apple = []
fotos_test_orange = []

# convertimos las fotos de los directorios en imágenes procesadas para el modelo
for i in os.listdir(ruta_train_apple):
    img = cv2.imread(ruta_train_apple+i, 0) #,0 para escala de grises
    img = cv2.resize(img, (100,100)) #redimensiono la imagen
    img = img.reshape(100,100,1) #agrego una dimensión
    fotos_train_apple.append(img) #guardo en la lista

for i in os.listdir(ruta_train_orange):
    img = cv2.imread(ruta_train_orange+i, 0) #,0 para escala de grises
    img = cv2.resize(img, (100,100)) #redimensiono la imagen
    img = img.reshape(100,100,1) #agrego una dimensión
    fotos_train_orange.append(img) #guardo en la lista

for i in os.listdir(ruta_test_apple):
    img = cv2.imread(ruta_test_apple+i, 0) #,0 para escala de grises
    img = cv2.resize(img, (100,100)) #redimensiono la imagen
    img = img.reshape(100,100,1) #agrego una dimensión
    fotos_test_apple.append(img) #guardo en la lista

for i in os.listdir(ruta_test_orange):
    img = cv2.imread(ruta_test_orange+i, 0) #,0 para escala de grises
    img = cv2.resize(img, (100,100)) #redimensiono la imagen
    img = img.reshape(100,100,1) #agrego una dimensión
    fotos_test_orange.append(img) #guardo en la lista

# etiquetas
etiquetas_train_apple = np.zeros(len(fotos_train_apple))
etiquetas_train_orange = np.ones(len(fotos_train_orange))
etiquetas_test_apple = np.zeros(len(fotos_test_apple))
etiquetas_test_orange = np.ones(len(fotos_test_orange))

# concatenamos X_train e y_train
X_train = np.concatenate((fotos_train_apple, fotos_train_orange), axis= 0)
y_train = np.concatenate((etiquetas_train_apple, etiquetas_train_orange), axis= 0)

# concatenamos X_test e y_test
X_test = np.concatenate((fotos_test_apple, fotos_test_orange), axis= 0)
y_test = np.concatenate((etiquetas_test_apple, etiquetas_test_orange), axis= 0)

# mezclar datos de train
indices_train = np.random.permutation(len(X_train))
X_train = X_train[indices_train]
y_train = y_train[indices_train]

# mezclar datos de test
indices_test = np.random.permutation(len(X_test))
X_test = X_train[indices_test]
y_test = y_train[indices_test]

# normalizar las imágenes
X_train = X_train.astype(float) / 255
X_test = X_test.astype(float) / 255

# nos aseguramos de que sean arrays
y_train = np.array(y_train)
y_test = np.array(y_test)

# creamos un primer modelo
modeloCNN1 = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation= "relu", input_shape= (100,100,1)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation= "relu"),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation= "relu"),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(100, activation= "relu"),
    tf.keras.layers.Dense(1, activation= "sigmoid")
])
modeloCNN1.compile(optimizer="adam", loss="binary_crossentropy",metrics=['accuracy'])
tensorBoardCNN1 = TensorBoard(log_dir="logs/CNN1")
modeloCNN1.fit(X_train, y_train, batch_size=32, validation_split=0.15, epochs=100, callbacks=[tensorBoardCNN1])

# guardamos el primer modelo
modeloCNN1.save("modeloCNN1.h5")

# creamos otro modelo pero usaremos ImageDataGenerator
modeloCNN2 = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation= "relu", input_shape= (100,100,1)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation= "relu"),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation= "relu"),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(100, activation= "relu"),
    tf.keras.layers.Dense(1, activation= "sigmoid")
])
modeloCNN2.compile(optimizer="adam", loss="binary_crossentropy",metrics=['accuracy'])
imgTrainGen = ImageDataGenerator(rotation_range=50, width_shift_range=0.3, height_shift_range=0.3,shear_range=15, zoom_range=[0.5,1.5],vertical_flip=True,horizontal_flip=True)
imgTrainGen.fit(X_train)
data_gen = imgTrainGen.flow(X_train, y_train, batch_size= 32)
tensorBoardCNN2 = TensorBoard(log_dir="logs/CNN2")
modeloCNN2.fit(data_gen, batch_size= 32, validation_data=(X_test, y_test), epochs= 100, callbacks=[tensorBoardCNN2], steps_per_epoch= int(np.ceil(len(X_train) / float(32))), validation_steps = int(np.ceil(len(X_test) / float(32))))

# guardamos el último modelo
modeloCNN2.save("modeloCNN2.h5")