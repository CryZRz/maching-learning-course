#Regresion lineal multiple
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 2 - Regression/Section 5 - Multiple Linear Regression/Python/50_Startups.csv"

dataset = read.csv(path)

#Codificar las variables categoricas
dataset$State = factor(
  dataset$State, 
  levels = c("New York", "California", "Florida"),
  labels = c(1,2,3)
)

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
library(caTools)
set.seed(123)
split = sample.split(dataset$Profit, SplitRatio = 0.8)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
#trainning_set[,2:3] = scale(trainning_set[,2:3])
#testing_set[,2:3] = scale(testing_set[,2:3])

#Ajustar el modelo de regresion lineal multiple con el conjunto de entramineto
regression = lm(formula = Profit ~ ., data = trainning_set)

#Predecir los resultado socn el conjunto de testing
y_pred = predict(regression, newdata = testing_set)

#Construir un modelo optimo con la Eliminacion hacia atras
SL = 0.05
regression = lm(formula = Profit ~ R.D.Spend + Administration + Marketing.Spend + State, data = dataset)
summary(regression)

regression = lm(formula = Profit ~ R.D.Spend + Administration + Marketing.Spend, data = dataset)
summary(regression)

regression = lm(formula = Profit ~ R.D.Spend  + Marketing.Spend, data = dataset)
summary(regression)

regression = lm(formula = Profit ~ R.D.Spend, data = dataset)
summary(regression)


#implementación automática de la eliminación
backwardElimination <- function(x, sl) {
  numVars = length(x)
  for (i in c(1:numVars)){
    regressor = lm(formula = Profit ~ ., data = x)
    maxVar = max(coef(summary(regressor))[c(2:numVars), "Pr(>|t|)"])
    if (maxVar > sl){
      j = which(coef(summary(regressor))[c(2:numVars), "Pr(>|t|)"] == maxVar)
      x = x[, -j]
    }
    numVars = numVars - 1
  }
  return(summary(regressor))
}

SL = 0.05
dataset = dataset[, c(1,2,3,4,5)]
backwardElimination(training_set, SL)
