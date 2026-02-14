#Kmeans

#importar los datos
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 4 - Clustering/Section 24 - K-Means Clustering/Mall_Customers.csv"
dataset = read.csv(path)

X = dataset[,4:5]

#Metodo del codo
set.seed(6)
wcss = vector()

for(i in 1:10){
  wcss[i] = sum(kmeans(X, i)$withinss)
}

plot(1:10, wcss, type = "b", main = "Metodo del codo", xlab = "Numero de clusters (k)", ylab = "Wcss(k)")

#Aplicar el algoritmo de kmeans con k optimo
set.seed(29)
kmeans <- kmeans(X, 5, iter.max = 300, nstart = 10)

#Visualizacion de los clusters
#install.packages("cluster")
library(cluster)
clusplot(X, kmeans$cluster, lines = 0, shade = TRUE, color = TRUE, labels = 2, plotchar = FALSE, span = TRUE, main = "Clusterign de clientes", xlab = "Ingresos anuelaes", ylab = "Puntuacion del centro comercial")