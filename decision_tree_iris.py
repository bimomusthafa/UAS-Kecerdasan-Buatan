# =====================================================
# Implementasi Decision Tree pada Dataset Iris
# =====================================================

# 1. Import Library
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =====================================================
# 2. Load Dataset
# =====================================================
iris = load_iris()

df = pd.DataFrame(
    data=iris.data,
    columns=iris.feature_names
)

df['target'] = iris.target
df['species'] = df['target'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})


# =====================================================
# 3. Exploratory Data Analysis (EDA)
# =====================================================
print("Jumlah data:", df.shape)
print("\nInfo dataset:")
df.info()

print("\nCek missing value:")
print(df.isnull().sum())

print("\nStatistik deskriptif:")
print(df.describe())


# Visualisasi hubungan antar fitur
sns.pairplot(df, hue='species')
plt.show()


# =====================================================
# 4. Preprocessing Data
# (Dataset Iris tidak memiliki missing value dan
#  semua fitur sudah numerik)
# =====================================================
X = df[iris.feature_names]
y = df['target']


# =====================================================
# 5. Split Data Training dan Testing
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData training:", X_train.shape)
print("Data testing:", X_test.shape)


# =====================================================
# 6. Membangun Model Decision Tree
# =====================================================
dt_model = DecisionTreeClassifier(
    criterion='gini',    # bisa diganti 'entropy'
    max_depth=3,
    random_state=42
)

dt_model.fit(X_train, y_train)


# =====================================================
# 7. Prediksi
# =====================================================
y_pred = dt_model.predict(X_test)


# =====================================================
# 8. Evaluasi Model
# =====================================================
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()


# =====================================================
# 9. Visualisasi Pohon Keputusan
# =====================================================
plt.figure(figsize=(16, 10))
plot_tree(
    dt_model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True,
    rounded=True
)
plt.show()
