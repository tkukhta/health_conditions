import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score

output = open('results.txt', 'w')

data = np.load('y_values_.npz')
y_test = data['y']
y_hat = data['y_hat']
y_pred = (y_hat > 0.5).astype(int)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='binary')
recall = recall_score(y_test, y_pred, average='binary')
f1 = f1_score(y_test, y_pred)
ap = average_precision_score(y_test, y_hat)

output.write(f'Accuracy:\t{accuracy}\nPrecision:\t{precision}\nRecall:\t{recall}\nF1:\t{f1}\nAP:{ap}\n\n')
