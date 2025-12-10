import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv('https://storage.yandexcloud.net/academy.ai/practica/parkinsons.data')

x = df.drop(['name', 'status'], axis=1)
y = df['status']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2,
                                                    random_state=42, stratify=y)

print(f'Размер обучающей выборки: {x_train.shape}')
print(f'Размер тестовой выборки: {x_test.shape}')

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = xgb.XGBClassifier(
    n_estimators = 200,
    learning_rate = 0.01,
    max_depth = 7,
    min_child_weight = 1,
    subsample = 0.8,
    gamma = 0.1,
    reg_alpha = 0.1,
    reg_lambda = 1,
    colsample_bytree = 0.8,
    random_state = 42,
    use_label_encoder = False,
    eval_metric = 'logloss'
)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

acc = accuracy_score(y_test, y_pred)
print(f'Точность модели на тестовой выборке: {acc:.4f} ({acc * 100:.2f}%)')

print('Отчёт классификации:')
print(classification_report(y_test, y_pred, target_names=['Healthy', 'Parkinson\'s']))

print('Матрица ошибок:')
confusion_matrix = confusion_matrix(y_test, y_pred)
print(f'Здоровые: {confusion_matrix[0, 0]}')
print(f'Ложные срабатывания: {confusion_matrix[0, 1]}')
print(f'Пропущено: {confusion_matrix[1, 0]}')
print(f'Больные: {confusion_matrix[1, 1]}')

print('10 самых заметных признаков:')
feature_importance = pd.DataFrame({
    'feature': x.columns,
    'importance': model.feature_importances_
}).sort_values(by='importance', ascending=False)

print(feature_importance.head(10))