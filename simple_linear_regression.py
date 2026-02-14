#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3 05:11:04 2026

@author: chris
"""
#Regresion lineal simple
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 4 - Simple Linear Regression/Python/Salary_Data.csv"

dataset = pd.read_csv(path)

X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 1].values

#Dividir el dataset en conjunto de entramineto y conjunto de test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test =  train_test_split(
        X,
        y,
        test_size=1/3,
        random_state=0
)

"""
from sklearn.preprocessing import StandardScaler
sc_X = StandardScaler()
X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)
"""

#Crear modelo de regresion lineal simple con el conjunto de entrenamineto
from sklearn.linear_model import LinearRegression
regression = LinearRegression()
regression.fit(X_train, y_train)

#Predecir el conjunto de test
y_pred = regression.predict(X_test)

#Visualizar los resultados de entrenamiento
plt.scatter(X_train, y_train, color="red")
plt.plot(X_train, regression.predict(X_train), color="blue")
plt.title("Sueldo VS Años de experiencia (Conjunto de entrenamineto)")
plt.xlabel("Años de experiencia")
plt.ylabel("Sueldo en dolares")
plt.show()

#Visualizar los resultados de test
plt.scatter(X_test, y_test, color="red")
plt.plot(X_train, regression.predict(X_train), color="blue")
plt.title("Sueldo VS Años de experiencia (Conjunto de testing)")
plt.xlabel("Años de experiencia")
plt.ylabel("Sueldo en dolares")
plt.show()