# Importing needed packages
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import functions


# Taking input from user
text = input("Please input your news article, or type 'exit' to exit the program: ")

# Loading the tfidf data that has been saved from the training process
with open('Tfidf.pickle', 'rb') as file:
  tfidf = pickle.load(file)

# Testing the user given news article, and  looping the pro mpt
while text.lower() != "exit":
  text = text.lower()
  hold = [text]
  # Converting the user given text into readable data through TfidfVectorizer
  # Ensuring that there are similar number of features that the models in "Training.py" were trained with by
  # setting the vocabulary the same as the trained data set
  x = TfidfVectorizer(analyzer=functions.clean_words, vocabulary=tfidf.vocabulary_).fit_transform(hold)
  # Multimodeltest runs multiple ML algorithms and returns an array of the results
  y = functions.multimodeltest(x)
  lrReturn = y[0]
  nbReturn = y[1]
  print("Output of Logistical Regression: ", lrReturn)
  print("Output of Naive Bayes:           ", nbReturn)
  text = input("Please input your news article, or type 'exit' to exit the program: ")

print('proccess finished')