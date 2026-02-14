#Redes neuronales artificiales

path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 8 - Deep Learning/Section 39 - Artificial Neural Networks (ANN)/Churn_Modelling.csv"

dataset = read.csv(path)
dataset = dataset[, 4:14]

#Codificar los factores para la RNA
#Codificar las variables categoricas
dataset$Geography = as.numeric(
  factor(
    dataset$Geography, 
    levels = c("France", "Spain", "Germany"),
    labels = c(1,2,3)
))

dataset$Gender = as.numeric(
  factor(
    dataset$Gender,
    levels = c("Female", "Male"),
    labels = c(0,1)
))

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
library(caTools)
set.seed(123)
split = sample.split(dataset$Exited, SplitRatio = 0.80)
trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
trainning_set[,-11] = scale(trainning_set[,-11])
testing_set[,-11] = scale(testing_set[,-11])

#Crear la red neuronal
#install.packages("h2o")
library(h2o)
h2o.init(nthreads = -1)
classifier = h2o.deeplearning(
    y="Exited", 
    training_frame = as.h2o(trainning_set),
    activation = "Rectifier",
    hidden = c(6,6),
    epochs = 100,
    train_samples_per_iteration = -2
)

#Prediccion de los resultados con el conjunto de testing
prob_pred = h2o.predict(classifier, newdata = as.h2o(testing_set[, -11]))
y_pred = ifelse(prob_pred>0.5, 1, 0)
y_pred = as.vector(y_pred)

#Crear matriz de confunsion
cm = table(testing_set[, 11], y_pred)

#Cerrar la sesion de h2o
h2o.shutdown()