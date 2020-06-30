# Program 1
Change the classifier in the given code to
a.  SVM and see how accuracy changes
b. change the tfidf vectorizer to use bigram and see how the accuracy changes TfidfVectorizer(ngram_range=(1,2))
c. Set argument stop_words='english' and see how accuracy changes

# Program Description
1. The most important step is to download all the necessary libraries and loading the data in pycharm.
2. the data loading is only from the training data from fetch_20 news groups.
3. test file will be containing series of words, we will be running machine learning algorithms
4. we will use scikit learn to create feature vectors by countvectorizer
5. the code using TF_IDF term frequency times inverse document frequency will give the output showing the dimension of the document
6. Then we will run the ML algorithm the NBclassifier is used which will train the NB classifier on the training data provided.
7. Then we will create a pipeline with the names vect, tfidf and clf.
8. As per the given source code we can see the accuracy is 77.38%
# Part 1
9. We will use the SVM algorithm on the same dataset to see the accuracy change
10. The SVM algorithm changes the accuracy to 82.32%.
# Part 2
11. The next tool is gridsearch toolto create a list of parameters .
12. we create instances and pass various classifiers and arguments .
13. this will run multiple cores of the machine and takes time to run
14. The last line will give the output consisting of the mean score of the code which is 90%
# Part 3
15. Removing stop words will increase the accuracy as compared to the classifier used in the source code which is 81.69%.

# Program/ Source Code

import pandas as pd
import numpy as np
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.datasets import fetch_20newsgroups
from sklearn.preprocessing import LabelEncoder
from collections import defaultdict
from nltk.corpus import wordnet as wn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn import model_selection, naive_bayes, svm
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import metrics
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB

twenty_train = fetch_20newsgroups(subset='train', shuffle=True)
twenty_train.target_names #prints all the categories
print("\n".join(twenty_train.data[0].split("\n")[:3])) #prints first line of the first data file


from sklearn.feature_extraction.text import CountVectorizer
count_vect = CountVectorizer()
X_train_counts = count_vect.fit_transform(twenty_train.data)
X_train_counts.shape
from sklearn.feature_extraction.text import TfidfTransformer
tfidf_transformer = TfidfTransformer()
X_train_tfidf = tfidf_transformer.fit_transform(X_train_counts)
X_train_tfidf.shape

print(X_train_tfidf.shape)
from sklearn.naive_bayes import MultinomialNB
clf = MultinomialNB().fit(X_train_tfidf, twenty_train.target)
from sklearn.pipeline import Pipeline
text_clf = Pipeline([('vect', CountVectorizer()),('tfidf', TfidfTransformer()),('clf', MultinomialNB())])
text_clf = text_clf.fit(twenty_train.data, twenty_train.target)
twenty_test = fetch_20newsgroups(subset='test', shuffle=True)
predicted = text_clf.predict(twenty_test.data)
np.mean(predicted == twenty_test.target)
from sklearn.linear_model import SGDClassifier

text_clf = Pipeline([('vect',CountVectorizer()),('tfidf',TfidfTransformer()),('clf',SGDClassifier(loss='hinge',alpha=1e-3,max_iter= 50,random_state=42))])
text_clf.fit(twenty_train.data,twenty_train.target)

predicted_svm = text_clf.predict(twenty_test.data)
print ("SVM Accuracy:")
print(np.mean(predicted_svm ==twenty_test.target))
from sklearn.model_selection import GridSearchCV
parameters = {'vect__ngram_range': [(1, 2)],'tfidf__use_idf': (True, False),'clf__alpha': (1e-2, 1e-3)}
gs_clf = GridSearchCV(text_clf, parameters, cv=5, n_jobs=-1)
gs_clf = gs_clf.fit(twenty_train.data[:400], twenty_train.target[:400])
gs_clf = GridSearchCV(text_clf, parameters, n_jobs=-1)
gs_clf = gs_clf.fit(twenty_train.data, twenty_train.target)
gs_clf.best_score_
gs_clf.best_params_
print("Accuracy using ngram range:")
print(gs_clf.best_score_)
from sklearn.pipeline import Pipeline
text_clf = Pipeline([('vect', CountVectorizer(stop_words='english')),('tfidf', TfidfTransformer()),('clf', MultinomialNB())])
import nltk
nltk.download()
from nltk.stem.snowball import SnowballStemmer
stemmer = SnowballStemmer("english", ignore_stopwords=True)
class StemmedCountVectorizer(CountVectorizer):
    def build_analyzer(self):
        analyzer = super(StemmedCountVectorizer, self).build_analyzer()
        return lambda doc: ([stemmer.stem(w) for w in analyzer(doc)])
stemmed_count_vect = StemmedCountVectorizer(stop_words='english')
text_mnb_stemmed = Pipeline([('vect', stemmed_count_vect),('tfidf', TfidfTransformer()),('mnb', MultinomialNB(fit_prior=False))])
text_mnb_stemmed = text_mnb_stemmed.fit(twenty_train.data, twenty_train.target)
predicted_mnb_stemmed = text_mnb_stemmed.predict(twenty_test.data)
np.mean(predicted_mnb_stemmed == twenty_test.target)
print("Accuracy using argument stop words:")
print(np.mean(predicted_mnb_stemmed == twenty_test.target))

# Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/zip.py"
From: lerxst@wam.umd.edu (where's my thing)
Subject: WHAT car is this!?
Nntp-Posting-Host: rac3.wam.umd.edu
(11314, 130107)
SVM Accuracy:
0.8240839086563994
Accuracy using ngram range:
0.9051618841994754
showing info https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml
Accuracy using argument stop words:
0.8167817312798725

Process finished with exit code 0

# Program 2:
Extract the following web URL text using BeautifulSoup
https://en.wikipedia.org/wiki/Google

Program Description:

1. The first step is to import the beautiful soup library to scrape the given URL.
2. The next step is to use get function to get the data from the url.
3. After getting the data we need to make sure its downloaded in the text format and not HTML format.

Program/ Source Code:

import urllib

import requests
from bs4 import BeautifulSoup

url = ('https://en.wikipedia.org/wiki/Google')
res = requests.get(url)
text = ("downloaded")
html_page = res.content
soup = BeautifulSoup(html_page, 'html.parser')
text = soup.find_all(text=True)

output = ''
blacklist = [
    '[document]',
    'noscript',
    'header',
    'html',
    'meta',
    'head',
    'input',
    'script',
    # there may be more elements you don't want, such as "style", etc.
]

for t in text:
    if t.parent.name not in blacklist:
        output += '{} '.format(t)

print(output)

# Output:
# The output is the entire text from the URL

# Program 3
Save it in input.txt

Program Description:
1. The scraping of URL done in the above program is followed by saving the output data in a text file.
2. The text file is created with inputfinal name and the data is written in the file. 
3. After closing the file, the new file created with the data is saved in the same location where the pycharm source code pf the program is located. 

# Program/ Source Code:
file = open("inputfinal.txt", 'w+', encoding='utf-8')
source_code = urllib.request.urlopen(url)
plain_text = source_code
soup = BeautifulSoup(plain_text, "html.parser")
file.write(soup.body.text.encode('utf-8', "rb").decode('utf-8'))
file.close()


4. Apply the following on the text and show output:
a. Tokenization
b. POS
c. Stemming
d. Lemmatization 
e. Trigram
f. Named Entity Recognition




Program Description:
1. The input file consisting of the web URL data is used as a text file on which the above functions will be applied.
# Part a
2. Tokenization
3. The nltk library is imported in pycharm to apply the nltk modules.
4. the file consisting of the input data is opened and read.
5. token function is applied to the file content. 
# Program:

import nltk
file_content = open("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt",encoding='utf-8').read()
tokens = nltk.word_tokenize(file_content)
print (tokens)

Output:
Part of the output is shown here
"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Input file.py"
['Google', 'From', 'Wikipedia', ',', 'the', 'free', 'encyclopedia', 'Jump', 'to', 'navigation', 'Jump', 'to', 'search', 'This', 'article', 'is', 'about', 'the', 'company', '.', 'For', 'the', 'search', 'engine', ',', 'see', 'Google', 'Search', '.', 'For', 'other', 'uses', ',', 'see', 'Google', '(', 'disambiguation', ')', '.', 'Not', 'to', 'be', 'confused', 'with', 'Googol', 'or', 'Goggles', '.', 'American', 'technology', 'company', 'Google', 'LLCGoogle', "'s", 'logo', 'since', '2015', '[', 'update', ']', 'Google', "'s", 'headquarters', ',', 'the', 'GoogleplexFormerlyGoogle', 'Inc.', '(', '1998–2017', ')', 'TypeSubsidiaryIndustryInternetCloud', 'computingComputer', 'softwareComputer', 'hardwareArtificial', 'intelligenceAdvertisingFoundedSeptember', '4', ',', '1998', ';', '21', 'years', 'ago', '(', '1998-09-04', ')', '[', 'a', ']', 'in', 'Menlo', 'Park', ',', 'California', ',', 'U.S.FoundersLarry', 'PageSergey', 'BrinHeadquarters1600'

# Part b
6. POS 
7. The same libraries imported for tokenization are used and is followed by using a syntax to assign parts of speech to the words in the file and on  its content nltk.pos_tag. 
8. This assigns the POs tagging to content of the file.

# Program

import nltk

from nltk.tokenize import word_tokenize
file_content = open("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt",encoding='utf-8').read()

nltk.pos_tag(file_content)
print(nltk.pos_tag(file_content))

Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/POS tag.py"
, 'NNP'), ('g', 'NN'), ('e', 'NN'), ('n', 'JJ'), ('e', 'NN'), ('r', 'VBZ'), ('a', 'DT'), ('t', 'NN'), ('e', 'NN'), (' ', 'NNP'), ('t', 'NN'), ('e', 'NN'), ('n', 'JJ'), ('s', 'NN'), (' ', 'NNP'), ('o', 'VBZ'), ('f', 'JJ'), (' ', 'NNP'), ('m', 'NN'), ('i', 'NN'), ('l', 'VBP'), ('l', 'NN'), ('i', 'NN'), ('o', 'VBP'), ('n', 'JJ'), ('s', 'NN'), (' ', 'NNP'), ('o', 'VBZ'), ('f', 'JJ'), (' ', 'NNP'), ('d', 'NN'), ('o', 'NN'), ('l', 'NN'), ('l', 'VBZ'), ('a', 'DT'), ('r', 'NN'), ('s', 'NN'), (' ', 'NNP'), ('p', 'NN'), ('e', 'NN'), ('r', 'NN'), (' ', 'NNP'), ('y', 'NNP'), ('e', 'VBZ'), ('a', 'DT'), ('r', 'NN'), (' ', 'NN'), ('i', 'NN'), ('n', 'VBP'), (' ', 'JJ'), ('r', 'NN'), ('e', 'NN'), ('v', 'NN'), ('e', 'NN'), ('n', 'JJ'), ('u', 'JJ'), ('e', 'NN'), (' ', 'NNP'), ('t', 'NN'), ('o', 'NN'), (' ', 'NNP'), ('l', 'NN'), ('o', 'NN'), ('c', 'VBZ'), ('a', 'DT'), ('l', 'NN'), (' ', 'NN'), ('p', 'NN'), ('r', 'NN'), ('o', 'NN'), ('p', 'NN'), ('e', 'NN'), ('r', 'NN'), ('t', 'NN'), ('y', 'NN'), (' ', 'NNP'), ('o', 'VBZ'), ('w', 'JJ'), ('n', 'JJ'), ('e', 'NN'), ('r', 'NN'), ('s', 'NN'), (',', ','), (' ', 'VB'), ('a', 'DT'), ('n', 'JJ'), ('d', 'NN'), (' ', 'NNP'), ('t', 'NN'), ('e', 'NN'), ('n', 'JJ'), ('s', 'NN')

# Part c
1. Name entity
2. The name entity function is applied using other functions maxent_ne_chunker, wordpunct_tokenize, pos_tag, ne_chunk as well.

Program:

import nltk
nltk.download('maxent_ne_chunker')
nltk.download('words')
from nltk import wordpunct_tokenize, pos_tag, ne_chunk
file_content = open("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt",encoding='utf-8').read()

print(ne_chunk(pos_tag(wordpunct_tokenize(file_content))))

Output:
"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/Name entity.py"
[nltk_data] Downloading package maxent_ne_chunker to C:\Users\Devna
[nltk_data]     Chaturvedi\AppData\Roaming\nltk_data...
[nltk_data]   Package maxent_ne_chunker is already up-to-date!
[nltk_data] Downloading package words to C:\Users\Devna
[nltk_data]     Chaturvedi\AppData\Roaming\nltk_data...
[nltk_data]   Package words is already up-to-date!
(S
  (GPE Google/NN)
  (ORGANIZATION From/IN Wikipedia/NNP)
  ,/,
  the/DT
  free/JJ
  encyclopedia/NN
  (PERSON Jump/NNP)
  to/TO
  navigation/VB
  (PERSON Jump/NNP)
  to/TO
  search/VB

# Part d
1. stemming
2. The stemming process gives the output consisting of the root words, the stemming function is applied to the input file. 
3. different stemmers are used porterstemmer, lancasterstemmer and snowballstemmer to give the root words

# Program:

import nltk
nltk.download()
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer
file=open("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt",encoding='utf-8')
file.read()


text_file=nltk.corpus.gutenberg.words("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt")
my_lines_list=[]
for line in text_file:
    my_lines_list.append(line)
my_lines_list
print(my_lines_list)

# Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 7 stemming.py"
showing info https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/index.xml
['Google', 'From', 'Wikipedia', ',', 'the', 'free', 'encyclopedia', 'Jump', 'to', 'navigation', 'Jump', 'to', 'search', 'This', 'article', 'is', 'about', 'the', 'company', '.', 'For', 'the', 'search', 'engine', ',', 'see', 'Google', 'Search', '.', 'For', 'other', 'uses', ',', 'see', 'Google', '(', 'disambiguation', ').', 'Not', 'to', 'be', 'confused', 'with', 'Googol', 'or', 'Goggles', '.', 'American', 'technology', 'company', 'Google', 'LLCGoogle', "'", 's', 'logo', 'since', '2015', '[', 'update', ']', 'Google', "'", 's', 'headquarters', ',', 'the', 'GoogleplexFormerlyGoogle', 'Inc', '.', '(', '1998â', '\x80\x93', '2017', ')', 'TypeSubsidiaryIndustryInternetCloud', 'computingComputer', 'softwareComputer', 'hardwareArtificial', 'intelligenceAdvertisingFoundedSeptemberÂ', '4', ',', '1998', ';', '21Â', 'years', 'agoÂ', '(', '1998', '-', '09', '-', '04', ')[', 'a', ']', 'in', 'Menlo', 'Park', ',', 'California', ',', 'U', '.', 'S', '.', 'FoundersLarry', 'PageSergey', 'BrinHeadquarters1600', 'Amphitheatre', 'Parkway', ',', 'Mountain', 'View', ',', 'California', ',', 'U', '.', 'S', '.', 'Area', 'servedWorldwideKey', 'peopleSundar', 'Pichai', '(', 'CEO', ')', 'Ruth', 'Porat', '(', 'CFO', ')', 'ProductsList', 'of', 'Google', 'productsRevenue66', ',', '001', ',', '000', ',', '000', 'US', 'dollar', '[', '5', ']', '(', '2014', ')', 'Â',

# Part e:

1. Lemmetization
2. The lemmetization process helps in serving the root word from the text.
3. The lemmetization library uses different modules

# Program:
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer
nltk.download('wordnet')

file_content = open("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt",encoding='utf-8').read()
lemmatizer = WordNetLemmatizer(file_content)

print(lemmatizer)




# Part f:
Trigram
1. The imported libraries for nltk are used to tokenize the words.
2. The Ingram model here used is a trigram.
3. The trigram will divide the sentences into groups of 3 words each.

# Program:

import nltk
from nltk import word_tokenize
from nltk.util import ngrams
from collections import Counter

file = open("C:/Users/Devna Chaturvedi/PycharmProjects/untitled/inputfinal.txt",encoding='utf-8').read()

token = nltk.word_tokenize(file)

trigrams = ngrams(token,3)


print (Counter(trigrams))

Output:

"C:\Users\Devna Chaturvedi\anaconda3\envs\om\python.exe" "C:/Users/Devna Chaturvedi/PycharmProjects/untitled/ICP 7 trigram.py"
Counter({('from', 'the', 'original'): 269, ('the', 'original', 'on'): 269, ('Archived', 'from', 'the'): 264, ('.', 'Archived', 'from'): 245, (')', '.', '``'): 191, (',', '2017', '.'): 146, ('.', '``', 'Google'): 115, ('.', '^', '``'): 96, (',', '2016', '.'): 96, ('2017', '.', '^'): 77, (',', '2010', '.'): 77, (',', '2018', '.'): 71, ("''", '.', 'The'): 70, (',', '2019', '.'): 65, ('2017', '.', 'Retrieved'): 64, ('2010', '.', '^'): 51, ('2016', '.', 'Retrieved'): 49, ('2016', '.', '^'): 44, ('^', '``', 'Google'): 44, ('.', 'Retrieved', 'June'): 40, ('.', 'Retrieved', 'November'): 38, ('original', 'on', 'October'): 36, ('2018', '.', '^'): 35, ('.', 'Retrieved', 'March'): 35, ('2019', '.', '^'): 34, ('original', 'on', 'November'): 31, ('original', 'on', 'February'): 29, ('.', 'Retrieved', 'October'): 28, ('2019', '.', 'Retrieved'): 27, ('.', 'Retrieved', 'February'): 26, (',', '2012', '.'): 26, ('original', 'on', 'March'): 26, ('original', 'on', 'June'): 24, (',', '2013', '.'): 24, ('2018', '.', 'Retrieved'): 24, ('.', 'The', 'Verge'): 23, ('The', 'Verge', '.'): 23, ('12', ',', '2017'): 23, ('29', ',', '2016'): 


