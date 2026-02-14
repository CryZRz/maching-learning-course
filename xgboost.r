#XGBoost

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

#Ajustar xgboost al conjunto de entrenamiento
#install.packages("xgboost")
library(xgboost)
classifier = xgboost(data = as.matrix(trainning_set[,-11]), label=trainning_set$Exited, nrounds = 10)

#Aplicar algoritmo de k-fold corss validation
#install.packages("caret")
library(caret)
folds = createFolds(trainning_set$Exited, k=10)
cv = lapply(folds, function(x) {
  trainning_fold = trainning_set[-x,]
  test_fold = trainning_set[x,]
  
  classifier = xgboost(data = as.matrix(trainning_fold[,-11]), label=trainning_fold$Exited, nrounds = 10)
  y_pred = predict(classifier, newdata = as.matrix(test_fold[, -11]))
  y_pred = (y_pred > 0.5)
  cm = table(test_fold[, 11], y_pred)
  
  accuracy = (cm[1,1]+cm[2,2])/(cm[1,1]+cm[1,2]+cm[2,1]+cm[2,2])
  return(accuracy)
})

accuracy = mean(as.numeric(cv))
accuracy_sd = sd(as.numeric(cv))