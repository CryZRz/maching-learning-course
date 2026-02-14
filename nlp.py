#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 00:18:07 2026

@author: chris
"""

#Natural languaje procesing
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 7 - Natural Language Processing/Section 36 - Natural Language Processing/Restaurant_Reviews.tsv"

#Importar las librerias
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#Importar el dataset
dataset = pd.read_csv(path, delimiter="\t", quoting=3)

#Limpieza de texto
import re
import nltk
nltk.download("stopwords")
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

corpus = []

for text in dataset["Review"]:
    review = re.sub("[^a-zA-Z]", " ", text)
    review = review.lower()
    review = review.split()
    ps = PorterStemmer()

    review = [ps.stem(word) for word in review if not word in set(stopwords.words("english"))]
    review = " ".join(review)
    corpus.append(review)

#Crear el bag of words
from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=1500)
X = cv.fit_transform(corpus).toarray()
y = dataset.iloc[:,-1].values

#Dividir el dataset en conjunto de entramineto y conjunto de test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test =  train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=0
)

#Ajustar el classficador de naive bayes en el conjuto de entrenamineto
#Crear el modelo de clasificacion aqui
from sklearn.naive_bayes import GaussianNB
classifier = GaussianNB()
classifier.fit(X_train, y_train)

#Prediccion de los resultados con el conjutno de testing
y_pred = classifier.predict(X_test)

#Elaborar una matriz de confusion
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
(55+91)/200