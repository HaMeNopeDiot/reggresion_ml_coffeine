import kagglehub
import os
# import shutil
from enum import Enum
# import random
import tqdm
from tqdm import tqdm
import pandas as pd

# import tensorflow as tf
# from keras._tf_keras.keras.preprocessing.image  import ImageDataGenerator
# from keras  import layers, models


import keras
from keras  import layers
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# PATH GLOBAL VARS
DEFAULT_DATASET_DIR = "datasets"

TARGET_DIR = 'data'
DATASET_CONTAINER = "datasets/uom190346a/global-coffee-health-dataset/versions/1/synthetic_coffee_health_10000.csv"

    
# ================================================================================
# Downloading
# ================================================================================

def download_dataset():
    # Download latest version
    os.makedirs(DEFAULT_DATASET_DIR, exist_ok=True)
    os.environ['KAGGLEHUB_CACHE'] = './'
    path = kagglehub.dataset_download("uom190346a/global-coffee-health-dataset")
    print("Path to dataset files:", path)
    

if not os.path.isdir("./" + DEFAULT_DATASET_DIR):
    download_dataset()
    

# ================================================================================
# Dataset prepare
# ================================================================================
    
df = pd.read_csv(DATASET_CONTAINER)

# Подготовка dataset'a
df = df.dropna() # Drop rows with missing data

df = df.drop("ID", axis=1)
df = df.drop("Gender", axis=1)
df = df.drop("Country", axis=1)

quality_sleep_mapping = {
    "Poor": 0,
    "Fair": 1, 
    "Good": 2,
    "Excellent": 3
}

health_issues_mapping = {
    "Severe": 0, 
    "Moderate": 1, 
    "Mild": 2,
    "None": 3 
}

stress_level_mapping = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}

# Применяем преобразование
df["Sleep_Quality_encoded"] = df["Sleep_Quality"].map(quality_sleep_mapping)
df["Health_Issues_encoded"] = df["Health_Issues"].map(health_issues_mapping)
df["Stress_Level_encoded"] = df["Stress_Level"].map(stress_level_mapping)
df = df.drop("Sleep_Quality", axis=1)
df = df.drop("Health_Issues", axis=1)
df = df.drop("Stress_Level", axis=1)
df = df.drop("Coffee_Intake", axis=1)

# Простой one-hot encoding через pandas
print(df['Occupation'].value_counts().sort_index())
dummies = pd.get_dummies(df['Occupation'], prefix='Occupation')
df = pd.concat([df, dummies], axis=1)
df = df.drop("Occupation", axis=1)


print(df)

# exit()


# ================================================================================
# Divide Train&Test
# ================================================================================

MAIN_CRITERIA = "BMI"
X = df.drop(MAIN_CRITERIA, axis=1)
Y = df[MAIN_CRITERIA]

# Анализируем целевую переменную перед обработкой
print("=" * 50)
print("АНАЛИЗ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ:")
print(f"Min: {Y.min()}, Max: {Y.max()}, Mean: {Y.mean():.2f}")
print(f"Стандартное отклонение: {Y.std():.2f}")
print(f"Количество нулевых значений: {(Y == 0).sum()}")

# Проверяем на выбросы
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(Y, bins=50)
plt.title(f'Распределение {MAIN_CRITERIA}')
plt.subplot(1, 2, 2)
plt.boxplot(Y)
plt.title(f'Boxplot {MAIN_CRITERIA}')
plt.tight_layout()
plt.show()

# Разделяем на тренировочную и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Сборка многослойного перцептрона
def create_mlp_model(input_dim):
    model = keras.Sequential([
        # Входной слой
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(), 
        layers.Dropout(0.2),  # для предотвращения переобучения
        
        # Скрытые слои
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(), 
        layers.Dropout(0.2),
        
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.1),
        
        # Выходной слой (1 нейрон для регрессии)
        layers.Dense(1, activation='linear')  # linear для регрессии
    ])
    
    return model

# Создаем модель
input_dim = X_train_scaled.shape[1]
model = create_mlp_model(input_dim)

# Компилируем модель
model.compile(
    optimizer='adam',
    loss='mse',  # Mean Squared Error для регрессии
    metrics=['mae', 'mape']  # Mean Absolute Error, Mean Absolute Percentage Error
)

# Выводим архитектуру модели
print(f"============================= Architecture =============================")
model.summary()
    
    
# ================================================================================
# Train 
# ================================================================================

# Callbacks для улучшения обучения
callbacks = [
    # Ранняя остановка при переобучении
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True
    ),
    # Уменьшение learning rate при плато
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10
    )
]

# Обучение модели
history = model.fit(
    X_train_scaled, y_train,
    epochs=200,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)


# ================================================================================
# Visualisation
# ================================================================================

# Графики обучения
def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # График потерь
    ax1.plot(history.history['loss'], label='Training Loss')
    ax1.plot(history.history['val_loss'], label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # График MAE
    ax2.plot(history.history['mae'], label='Training MAE')
    ax2.plot(history.history['val_mae'], label='Validation MAE')
    ax2.set_title('Model MAE')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

plot_training_history(history)

# ================================================================================
# Rank
# ================================================================================
# Оценка на тестовых данных
test_loss, test_mae, test_mape = model.evaluate(X_test_scaled, y_test, verbose=1)
print(f"Test Loss (MSE): {test_loss:.4f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Test MAPE: {test_mape:.2f}%")

# Предсказания
y_pred = model.predict(X_test_scaled).flatten()

# Визуализация предсказаний vs реальные значения
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title(f'Actual vs Predicted {MAIN_CRITERIA}')
plt.show()

# Остатки
residuals = y_test - y_pred
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.7)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')
plt.show()