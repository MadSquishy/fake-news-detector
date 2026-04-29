# Importing needed packages
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
import pickle
import functions

#Limit the training to save time during intial test runs. Final training can be on large set
training_limit=3000
#reading the training data
print('begun reading file')
df_fake = pd.read_csv("Fake.csv")
df_real = pd.read_csv("True.csv")

# Add label column and default to "Fake" for data read from fake samples
df_fake = df_fake[["text"]]
df_fake["label"] = "Fake"
limit = df_fake.shape[0] if training_limit > df_fake.shape[0] else training_limit
#Truncate to limit the training time during testing
df_fake = df_fake.head(limit)

# Add label column and default to "Real" for data read from real samples
df_real = df_real[["text"]]
df_real["label"] = "Real"
limit = df_real.shape[0] if training_limit > df_real.shape[0] else training_limit
#Truncate to limit the training time during testing
df_real = df_real.head(limit)
#Concatenate both types of samples into one training set
df = pd.concat([df_real,df_fake],ignore_index=True)

# Converting all the text in the training data to be lowercase
r = df.shape[0]
for index in range(r):
  df.iloc[index, 0] = df.iloc[index, 0].lower()

# Converting text into data through tfidfvectorizer
raw_tfidf = TfidfVectorizer(analyzer=functions.clean_words, lowercase=True)
# Transforming the vectors into the usable data after running analyzers
tfidf=raw_tfidf.fit_transform(df['text'])
# Saving the feature matrix
with open('Tfidf.pickle', 'wb') as file:
  pickle.dump(raw_tfidf, file)

# Splitting the data into training and test sets, 20% of the data is for testing
x_train, x_test, y_train, y_test = train_test_split(tfidf, df['label'], test_size = 0.2, random_state = 756)

# Initializing a logistical regression object
LR = LogisticRegression()
# Training the model
LR.fit(x_train, y_train)
# Testing the model
pred = LR.predict(x_test)
print(pred)
print(y_test.values)
# Checking the accuracy of the model
classifier = LR.predict(x_train)
print(classification_report(y_train, classifier))
# Saving the model
with open('logReg.pickle', 'wb') as file:
  pickle.dump(LR, file)

# Initializing a Naive Bayes object
NB = ComplementNB()
# Training the model
NB.fit(x_train, y_train)
# Testing the model
pred = NB.predict(x_test)
print(pred)
print(y_test.values)
# Checking the accuracy of the model
classifier = NB.predict(x_train)
print(classification_report(y_train, classifier))
# Saving the model
with open('naiveBayes.pickle', 'wb') as file:
  pickle.dump(NB, file)

