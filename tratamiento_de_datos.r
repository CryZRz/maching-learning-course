#Plantilla para el preprocesado de datos

#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/update/Part 1 - Data Preprocessing/Section 2 -------------------- Part 1 - Data Preprocessing --------------------/Python/Data.csv"

dataset = read.csv(path)

#Tratamineto de los valores NA
dataset$Age = ifelse(
      is.na(dataset$Age), 
      ave(dataset$Age, FUN = function(x) mean(x, na.rm =TRUE) ),
      dataset$Age
      )

dataset$Salary = ifelse(
  is.na(dataset$Salary), 
  ave(dataset$Salary, FUN = function(x) mean(x, na.rm =TRUE) ),
  dataset$Salary
)

#Codificar las variables categoricas
dataset$Country = factor(
    dataset$Country, 
    levels = c("France", "Spain", "Germany"),
    labels = c(1,2,3)
    )

dataset$Purchased = factor(
  dataset$Purchased,
  levels = c("No", "Yes"),
  labels = c(0,1)
)

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
library(caTools)
set.seed(123)
split = sample.split(dataset$Purchased, SplitRatio = 0.8)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)

#Escalado de valores
trainning_set[,2:3] = scale(trainning_set[,2:3])
testing_set[,2:3] = scale(testing_set[,2:3])
