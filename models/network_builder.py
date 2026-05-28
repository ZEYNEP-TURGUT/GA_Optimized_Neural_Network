"""
Model Oluşturma ve Veri Hazırlama Modülü
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import time
from models.fitness import calculate_fitness

def prepare_data():
    """MNIST verilerini yükler ve normalize eder."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    return x_train, y_train, x_test, y_test

def create_dynamic_model(layer_structure, learning_rate, dropout_rate):
    """Belirtilen yapıya göre model üretir."""
    model = keras.Sequential()
    model.add(layers.Flatten(input_shape=(28, 28)))
    
    for neuron_count in layer_structure:
        model.add(layers.Dense(neuron_count, activation='relu'))
        model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Dense(10, activation='softmax'))
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def evaluate_model(model, data, epochs=2, batch_size=256):
    """Modeli eğitir ve fitness sonucunu döndürür."""
    x_train, y_train, x_test, y_test = data
    
    start_time = time.time()
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    end_time = time.time()
    
    training_time = end_time - start_time
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    parameters = model.count_params()
    
    fitness = calculate_fitness(accuracy, parameters, training_time)
    
    return {
        "accuracy": float(accuracy),
        "parameters": int(parameters),
        "training_time": float(training_time),
        "fitness": float(fitness)
    }
