
# ==============================================================================
# ENTRENAMIENTO DE MACHINE LEARNING
# SISTEMA PREDICTIVO DE MANTENIMIENTO INDUSTRIAL
# ==============================================================================

import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("=" * 65)
print("SISTEMA PREDICTIVO DE MANTENIMIENTO INDUSTRIAL")
print("=" * 65)

# 1. Cargar conjunto de datos
print("\n1. Cargando sensores_planta.csv...")

try:
    df = pd.read_csv("sensores_planta.csv")
    print(f"Registros encontrados: {len(df)}")

except FileNotFoundError:
    print("ERROR: No se encontró sensores_planta.csv")
    raise SystemExit(1)

# 2. Limpiar datos nulos
df = df.dropna().copy()

# 3. Validar columnas
columnas = [
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi",
    "estado"
]

if not all(col in df.columns for col in columnas):
    print("ERROR: El CSV no contiene todas las columnas requeridas.")
    raise SystemExit(1)

# Convertir los datos a formato numérico
df[columnas] = df[columnas].apply(
    pd.to_numeric,
    errors="coerce"
)

df = df.dropna(subset=columnas)

# Validar las clases disponibles
if set(df["estado"].unique()) != {0, 1, 2}:
    print("ERROR: Se requieren los estados 0, 1 y 2.")
    raise SystemExit(1)

print(f"Registros válidos: {len(df)}")

# 4. Separar variables predictoras y objetivo
X = df[
    [
        "temperatura_c",
        "vibracion_mms",
        "horas_operacion",
        "presion_psi"
    ]
]

y = df["estado"].astype(int)

# 5. División 80% entrenamiento y 20% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print(f"\nDatos de entrenamiento: {len(X_train)}")
print(f"Datos de prueba: {len(X_test)}")

# 6. Entrenar Random Forest
print("\n2. Entrenando RandomForestClassifier...")

modelo = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    class_weight="balanced"
)

modelo.fit(X_train, y_train)

# 7. Evaluar precisión
y_pred = modelo.predict(X_test)

precision = accuracy_score(y_test, y_pred)

print("\n3. RESULTADOS DEL ENTRENAMIENTO")
print("-" * 45)

print(f"Precisión del modelo: {precision * 100:.2f}%")

print("\nReporte de clasificación:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

# 8. Exportar modelo
joblib.dump(modelo, "modelo_mantenimiento.pkl")

print("\n4. Modelo exportado correctamente:")
print("modelo_mantenimiento.pkl")

if precision >= 0.80:
    print("\nRESULTADO: Se alcanzó la precisión mínima del 80%.")
else:
    print("\nADVERTENCIA: La precisión es inferior al 80%.")
    print("Se recomienda ampliar y validar el conjunto de datos.")

print("=" * 65)
