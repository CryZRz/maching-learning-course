#Clasificacion logistica

#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 3 - Classification/Section 14 - Logistic Regression/Social_Network_Ads.csv"

dataset = read.csv(path)
dataset = dataset[, 3:5]

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
library(caTools)
set.seed(123)
split = sample.split(dataset$Purchased, SplitRatio = 0.75)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
trainning_set[,1:2] = scale(trainning_set[,1:2])
testing_set[,1:2] = scale(testing_set[,1:2])

#Ajustar el modelo de regresion logistica con el conjunto de entrenamiento
classifier = glm(formula = Purchased ~ ., data = trainning_set, family = binomial)

#Prediccion de los resultados con el conjunto de testing
prob_pred = predict(classifier, type = "response", newdata = testing_set[, -3])

y_pred = ifelse(prob_pred>0.5, 1, 0)

#Crear matriz de confunsion
cm = table(testing_set[, 3], y_pred)

#Visualizacion de l conjunto de entrenamiento
#install.packages("ElemStatLearn_2015.6.26.tar.gz")
library(ElemStatLearn)
set = trainning_set
X1 = seq(min(set[, 1]) - 1, max(set[, 1]) + 1, by = 0.01)
X2 = seq(min(set[, 2]) - 1, max(set[, 2]) + 1, by = 0.01)
grid_set = expand.grid(X1, X2)
colnames(grid_set) = c('Age', 'EstimatedSalary')
prob_set = predict(classifier, type = 'response', newdata = grid_set)
y_grid = ifelse(prob_set > 0.5, 1, 0)
plot(set[, -3],
     main = 'Clasificación (Conjunto de Entrenamiento)',
     xlab = 'Edad', ylab = 'Sueldo Estimado',
     xlim = range(X1), ylim = range(X2))
contour(X1, X2, matrix(as.numeric(y_grid), length(X1), length(X2)), add = TRUE)
points(grid_set, pch = '.', col = ifelse(y_grid == 1, 'springgreen3', 'tomato'))
points(set, pch = 21, bg = ifelse(set[, 3] == 1, 'green4', 'red3')).

library(ElemStatLearn)
set = testing_set
X1 = seq(min(set[, 1]) - 1, max(set[, 1]) + 1, by = 0.01)
X2 = seq(min(set[, 2]) - 1, max(set[, 2]) + 1, by = 0.01)
grid_set = expand.grid(X1, X2)
colnames(grid_set) = c('Age', 'EstimatedSalary')
prob_set = predict(classifier, type = 'response', newdata = grid_set)
y_grid = ifelse(prob_set > 0.5, 1, 0)
plot(set[, -3],
     main = 'Clasificación (Conjunto de testing)',
     xlab = 'Edad', ylab = 'Sueldo Estimado',
     xlim = range(X1), ylim = range(X2))
contour(X1, X2, matrix(as.numeric(y_grid), length(X1), length(X2)), add = TRUE)
points(grid_set, pch = '.', col = ifelse(y_grid == 1, 'springgreen3', 'tomato'))
points(set, pch = 21, bg = ifelse(set[, 3] == 1, 'green4', 'red3'))
