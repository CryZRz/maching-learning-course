#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 4 - Simple Linear Regression/Python/Salary_Data.csv"

dataset = read.csv(path)

#Regresion lineal simple
dataset = read.csv(path)

library(caTools)
set.seed(123)
split = sample.split(dataset$Purchased, SplitRatio = 0.8)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
trainning_set[,2:3] = scale(trainning_set[,2:3])
testing_set[,2:3] = scale(testing_set[,2:3])