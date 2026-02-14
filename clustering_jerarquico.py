#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jan 10 02:29:56 2026

@author: chris
"""

#Clustering jerarquico
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 4 - Clustering/Section 25 - Hierarchical Clustering/Mall_Customers.csv"

dataset = pd.read_csv(path)

X = dataset.iloc[:, [3,4]].values

#Utilizar el dendograma para encontrar el numero optimo de clusters
import scipy.cluster.hierarchy as sch
dendogram = sch.dendrogram(sch.linkage(X, method = "ward"))
plt.title("Dendograma")
plt.xlabel("Clientes")
plt.ylabel("Distacnia euclidia")
plt.show()

#Ajustar el clusterin jerarquico a nuestro conjunto de datos
from sklearn.cluster import AgglomerativeClustering
hc = AgglomerativeClustering(n_clusters=5, metric = "euclidean", linkage="ward")
y_hc = hc.fit_predict(X)

#Visualizacion de los closters
plt.scatter(X[y_hc == 0, 0], X[y_hc == 0, 1], s=100, c = "red", label="Cautos")
plt.scatter(X[y_hc == 1, 0], X[y_hc == 1, 1], s=100, c = "blue", label="Estandar")
plt.scatter(X[y_hc == 2, 0], X[y_hc == 2, 1], s=100, c = "green", label="Objetivo")
plt.scatter(X[y_hc == 3, 0], X[y_hc == 3, 1], s=100, c = "cyan", label="Descuidados")
plt.scatter(X[y_hc == 4, 0], X[y_hc == 4, 1], s=100, c = "magenta", label="Conservadores")
plt.title("Cluster de clientes")
plt.xlabel("Sueldos anuales")
plt.ylabel("Puntuacion de gastos (1-100)")
plt.legend()
plt.show()