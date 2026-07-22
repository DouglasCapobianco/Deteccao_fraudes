#importar as bibliotecas necessárias

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_curve, roc_auc_score, precision_recall_curve
import matplotlib.pyplot as plt

 #definir e carregar dados

url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)
print(df.head())

#proporção de fraudes
proporcao = df["Class"].value_counts(normalize=True)
print(proporcao)

#features
df["Amount_log"] = np.log1p(df["Amount"]) 
scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

#treino e teste
x = df.drop("Class", axis=1)
y = df["Class"]

# garantir que não tenha valores estranhos
x = x.replace([np.inf, -np.inf], np.nan)
x = x.fillna(x.mean())

x_train, x_test, y_train, y_test = train_test_split(x, y, stratify=y, test_size=0.3, random_state=42)

#treinando o modelo
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

#avaliando o modelo
print(classification_report(y_test, y_pred))

#ROC e AUC

y_probs = model.predict_proba(x_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)
plt.plot(fpr, tpr)
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

print("AUC Score:", roc_auc_score(y_test, y_probs))

precision, recall, _ = precision_recall_curve(y_test, y_probs)
plt.plot(recall, precision)
plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()

#Random Forest e XGBoost
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt



# Criando o modelo Random Forest
rf = RandomForestClassifier(
    n_estimators=100,        # número de árvores
    max_depth=10,            # profundidade máxima de cada árvore
    class_weight="balanced", # dá mais peso para a classe fraude
    n_jobs=-1,               # usa todos os núcleos do computador
    random_state=42          # garante resultados iguais sempre
)

# Treinando o modelo
rf.fit(x_train, y_train)

# Fazendo previsões
y_pred_rf = rf.predict(x_test)

# Avaliando o modelo
print(classification_report(y_test, y_pred_rf))

#criando o modelo XGBoost
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

# Calculando o peso para balancear as classes
scale_pos_weight = len(y[y==0]) / len(y[y==1])



# Criando o modelo XGBoost
xgb = XGBClassifier(
    scale_pos_weight=scale_pos_weight, # dá mais atenção às fraudes
    eval_metric="logloss",             # métrica de avaliação
    use_label_encoder=False,           # evita warnings
    random_state=42
)

# Treinando o modelo
xgb.fit(x_train, y_train)

# Fazendo previsões
y_pred_xgb = xgb.predict(x_test)

# Avaliando o modelo
print(classification_report(y_test, y_pred_xgb))


#comparando modelos
from sklearn.metrics import classification_report, roc_auc_score

# Logistic Regression
y_pred_lr = model.predict(x_test)
y_probs_lr = model.predict_proba(x_test)[:, 1]
auc_lr = roc_auc_score(y_test, y_probs_lr)

# Random Forest
y_pred_rf = rf.predict(x_test)
y_probs_rf = rf.predict_proba(x_test)[:, 1]
auc_rf = roc_auc_score(y_test, y_probs_rf)

# XGBoost
y_pred_xgb = xgb.predict(x_test)
y_probs_xgb = xgb.predict_proba(x_test)[:, 1]
auc_xgb = roc_auc_score(y_test, y_probs_xgb)

# Guardar resultados
resultados = {
    "Logistic Regression": auc_lr,
    "Random Forest": auc_rf,
    "XGBoost": auc_xgb
}

print(resultados)

# melhor modelo
melhor_modelo = max(resultados, key=resultados.get)

{'Logistic Regression': 0.9300096802353676, 'Random Forest': 0.9799503472051687, 'XGBoost': 0.9613151811756654}
O modelo mais eficiente foi: Random Forest




