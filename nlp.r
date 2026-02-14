#Natural language processing

#Importar el dataset
path = "/home/chris/Documents/Code/python/maching_learning_course/machinelearning-az/original/Part 7 - Natural Language Processing/Section 36 - Natural Language Processing/Restaurant_Reviews.tsv"
dataset_orgininal = read.delim(path, quote = "", stringsAsFactors = FALSE)

#Limpieza de textos
#install.packages("tm")
#install.packages("SnowballC")
library(tm)
library(SnowballC)
corpus = VCorpus(VectorSource(dataset_orgininal$Review))
corpus = tm_map(corpus, content_transformer(tolower))

#Consultar el primer elemento de un corpus
#as.character(corpus[[1]])

corpus = tm_map(corpus, removeNumbers)
corpus = tm_map(corpus, removePunctuation)
corpus = tm_map(corpus, removeWords, stopwords("en"))
corpus = tm_map(corpus, stemDocument)
corpus = tm_map(corpus, stripWhitespace)

#Calcular el modelo de bag of words
dtm = DocumentTermMatrix(corpus)
dtm = removeSparseTerms(dtm, 0.999)

dataset = as.data.frame(as.matrix(dtm))
dataset$liked = dataset_orgininal$Liked

#Codificar la variable de calificacion como factor
dataset$liked = factor(dataset$liked, levels = c(0,1))

#Dividir los datos en conjunto de entreamiento y  conjunto de test
#install.packages("caTools")
library(caTools)
set.seed(123)
split = sample.split(dataset$liked, SplitRatio = 0.80)

trainning_set = subset(dataset, split == TRUE)
testing_set = subset(dataset, split == FALSE)


#Ajustar el modelo de Random forest con el conjunto de entrenamiento
library(randomForest)
classifier = randomForest(x = trainning_set[,-692], y = trainning_set$liked, ntree = 10)

#Prediccion de los resultados con el conjunto de testing
y_pred = predict(classifier, newdata = testing_set[, -692])

#Crear matriz de confunsion
cm = table(testing_set[, 692], y_pred)