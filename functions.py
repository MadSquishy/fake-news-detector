import nltk
from nltk.corpus import stopwords
import string
from nltk.stem import PorterStemmer
import pickle
# Functions
nltk.download('stopwords', quiet=True)
# Data Preproccessing
def stem_words(text):
  # stem_words stemms the given string to its root form, operates one word at a time
  stemma = PorterStemmer()
  return stemma.stem(text)
def clean_words(text):
  # clean_words cleans large paragraphs, by removing stop words, punctuation, and stemming the words
  # Removing the punctuation from the string, and putting the words into an array
  removepunctuation = [char for char in text if char not in string.punctuation]
  # Rejoining the array into string of words separated by " "
  text = ''.join(removepunctuation)
  # Removing stop words such as "as" , "a" , "the" and putting the words back as a matrix
  removestopwords = [word for word in text.split() if word.lower() not in stopwords.words('english')]
  # Stemming the words using stem_words
  index = 0
  for index in range(len(removestopwords)):
    removestopwords[index]=stem_words(removestopwords[index])
  return removestopwords
def logReg(text):
  # Runs a logistical regression on the given text and returns if it is real or fake
  # Loading the saved logistical regression model
  with open('logReg.pickle', 'rb') as file:
    LR = pickle.load(file)
  # Returning the perdicted value
  return LR.predict(text)
def naiveBayes(text):
  # Runs a Naive Bayes on the given text and returns if it is real or fake
  # Loading the saved logistical regression model
  with open('logReg.pickle', 'rb') as file:
    NB = pickle.load(file)
  # Returning the perdicted value
  return NB.predict(text)
def multimodeltest(text):
  # Consolidates all of the loaded models and their predictions into a single usable function
  # Puts the predicted values into an array to return
  resultarray = [logReg(text), naiveBayes(text)]
  return resultarray