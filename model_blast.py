import os
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

def training(x_train, y_train, x_validation, y_validation, save_dir):
  model = tf.keras.Sequential()
  model.add(tf.keras.layers.Dense(32, activation='relu', input_shape=(4,)))
  model.add(tf.keras.layers.Dense(16, activation='relu'))
  model.add(tf.keras.layers.Dense(2, activation='softmax'))
  model.summary()
  model.compile(loss='categorical_crossentropy', optimizer='sgd', metrics=['accuracy'])
  model.fit(
    x_train,
    y_train, 
    validation_data=(x_validation, y_validation), 
    batch_size=256, 
    epochs=10
  )
  os.makedirs(save_dir.parent, exist_ok=True)
  model.save(save_dir)
  return model
    
# Crear rutas combinando carpetas con el operador /
db_path = Path('./BLAST110')
data_path = db_path / 'data-balanceado'

# Carga de los datos
train_data = np.load(data_path / 'train.npz')
validation_data = np.load(data_path /'validation.npz')
test_data = np.load(data_path / 'test.npz')

x_train, y_train = train_data['X'], train_data['y']
x_validation, y_validation = validation_data['X'], validation_data['y']
x_test, y_test = test_data['X'], test_data['y']

# Escalado
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_validation = scaler.transform(x_validation)
x_test = scaler.transform(x_test)

# Clases
y_train = to_categorical(y_train, num_classes=2)
y_validation = to_categorical(y_validation, num_classes=2)
y_test = to_categorical(y_test, num_classes=2)

model_file = db_path / 'model' / 'MLP-balanceado.keras'
# model = training(x_train, y_train, x_validation, y_validation, model_file)
model = load_model(model_file) 

def classify_data(data, labels, threshold):
  print('Umbral ', threshold)
  predictions = model.predict(data)
  labels_true = np.argmax(labels, axis=1)
  labels_pred = (predictions[:, 1] >= threshold).astype(int) 
  matriz = confusion_matrix(labels_true, labels_pred)
  report = classification_report(labels_true, labels_pred, target_names=['No-Blasto', 'Blasto'], digits=4)
  print(report)
  print('Matriz de Confusión:\n', matriz)

print('Probando umbrales sobre el conjunto de validación')
for threshold in range(5, 100, 5):
  classify_data(x_validation, y_validation, threshold / 100)

print('Sobre el conjunto de test para umbral de 0.45')
classify_data(x_test, y_test, 0.45)
print('Sobre el conjunto de test para umbral de 0.5')
classify_data(x_test, y_test, 0.5)
