#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 01:19:15 2026

@author: chris
"""

#Redes neuronales artificiales


#Preprocesado de datos

#Importat librerias
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 8 - Deep Learning/Section 39 - Artificial Neural Networks (ANN)/Churn_Modelling.csv"

#importar el dataset
dataset = pd.read_csv(path)

X = dataset.iloc[:,3:13].values
y = dataset.iloc[:, 13].values

from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

labelencoder_X_1 = LabelEncoder()
X[:,1] = labelencoder_X_1.fit_transform(X[:, 1])

labelencoder_X_2 = LabelEncoder()
X[:,2] = labelencoder_X_1.fit_transform(X[:, 2])

ct_1 = ColumnTransformer(
    [('one_hot_encoder', OneHotEncoder(categories='auto'), [1])],   
    remainder='passthrough'                        
)
X = np.array(ct_1.fit_transform(X), dtype=float)
X = X[:, 1:]

#Dividir el dataset en conjunto de entramineto y conjunto de test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test =  train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=0
    )

#Escalado de variables
from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)

#Parte 2 Construir la RNA
#Importar Kera y librerias adicionales
import keras
from keras.models import Sequential
from keras.layers import Dense

#Inicializar la RNA
classifier = Sequential()

#Añadir las capas de entrada y primera capa oculta
classifier.add(Dense(units=6, kernel_initializer="uniform", activation="relu", input_dim=11))

#Añadir la segunda capa oculta
classifier.add(Dense(units=6, kernel_initializer="uniform", activation="relu"))

#Añadimos la capa de salida
classifier.add(Dense(units=1, kernel_initializer="uniform", activation="sigmoid"))

#Compilar la red neuronal artificial
classifier.compile(optimizer = "adam", loss="binary_crossentropy", metrics = ["accuracy"])

#Ajustamos la RNA al conjunto de entrenamiento
classifier.fit(X_train, y_train, batch_size=10, epochs=100)

#Parte 3 evaluar el modelo y calcular predicciones finales
#Prediccion de los resultados con el conjutno de testing
y_pred = classifier.predict(X_test)
y_pred = (y_pred>0.5)

#Elaborar una matriz de confusion
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)