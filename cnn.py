#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jan 22 17:47:19 2026

@author: chris
"""

#Convolutional neural network

#Parte1 contruir el modelo de CNN

#Importar la librerias y paquetes
from keras.models import Sequential
from keras.layers import Convolution2D
from keras.layers import MaxPooling2D
from keras.layers import Flatten
from keras.layers import Dense

#Inicializar la CNN
classifier = Sequential()

#Paso 1 - Convolucion
#32 ventanas decaracteristicas con dimensiones de 3x3
classifier.add(Convolution2D(32, 3, 3, input_shape=(64,64,3), activation="relu"))

#Paso 2 - Max poling
classifier.add(MaxPooling2D(pool_size=(2,2)))

#Paso 3 - Flattening
classifier.add(Flatten())

#Paso 4 full connection
classifier.add(Dense(units = 128, activation="relu"))
classifier.add(Dense(units = 1, activation="sigmoid"))

#Compilar la CNN
classifier.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

#Ajustar la cnn a las iamgenes para entrenar
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

training_dataset = train_datagen.flow_from_directory(
    '/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 8 - Deep Learning/Section 40 - Convolutional Neural Networks (CNN)/dataset/training_set',
    target_size=(64, 64),
    batch_size=32,
    class_mode='binary'
)

testing_dataset = test_datagen.flow_from_directory(
    '/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 8 - Deep Learning/Section 40 - Convolutional Neural Networks (CNN)/dataset/test_set',
    target_size=(64, 64),
    batch_size=32,
    class_mode='binary'
)

classifier.fit(
    training_dataset,
    steps_per_epoch=8000,
    epochs=25,
    validation_data=testing_dataset,
    validation_steps=2000
)
