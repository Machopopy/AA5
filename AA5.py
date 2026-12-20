
import hashlib
import numpy as np
import pandas as pd

# Semilla fija para reproducibilidad de resultados
np.random.seed(42)

# 1. Dataset sintético de ejemplo con identificadores directos, cuasi-identificadores y datos sensibles
datos_originales = pd.DataFrame({
    "nombre": ["Ana Pérez", "Luis Gómez", "María Vera", "Carlos Ruiz", "Sofía León", "Pedro Cruz"],
    "cedula": ["0601234561", "0602345672", "0603456783", "0604567894", "0605678905", "0606789016"],
    "edad": [22, 24, 27, 31, 34, 38],
    "codigo_postal": ["060101", "060102", "060104", "060150", "060152", "060155"],
    "ingreso_mensual": [650, 720, 810, 1200, 1350, 1400],
    "diagnostico": ["Asma", "Ninguno", "Alergia", "Hipertensión", "Ninguno", "Diabetes"]
})

print("=== DATASET ORIGINAL ===")
print(datos_originales, "\n")


# 2. Supresión y Seudonimización (Art. 4.5 GDPR)
# Eliminamos el nombre directo y aplicamos hash SHA-256 con sal a la cédula
SAL_SECRETA = "UNACH_PRIVACIDAD_2026"

def seudonimizar(valor: str, sal: str) -> str:
    return hashlib.sha256(f"{valor}{sal}".encode("utf-8")).hexdigest()[:12]

df_anonimo = datos_originales.drop(columns=["nombre"]).copy()
df_anonimo["id_seudonimo"] = df_anonimo["cedula"].apply(lambda x: seudonimizar(x, SAL_SECRETA))
df_anonimo = df_anonimo.drop(columns=["cedula"])


# 3. Generalización para k-Anonimato (Sweeney, 2002)
# Agrupamos edad en rangos y enmascaramos los últimos 2 dígitos del código postal
df_anonimo["rango_edad"] = pd.cut(
    df_anonimo["edad"],
    bins=[18, 29, 45],
    labels=["18-29", "30-45"]
)
df_anonimo["codigo_postal_gen"] = df_anonimo["codigo_postal"].str[:4] + "**"
df_anonimo = df_anonimo.drop(columns=["edad", "codigo_postal"])

# Verificación del valor k obtenido en los cuasi-identificadores
k_minimo = df_anonimo.groupby(["rango_edad", "codigo_postal_gen"], observed=True).size().min()
print(f"Nivel de k-anonimato verificado (k mínimo): {k_minimo}\n")


# 4. Privacidad Diferencial con mecanismo de Laplace (Dwork, 2006)
# Agregamos ruido calibrado al ingreso mensual para proteger registros individuales
def aplicar_privacidad_diferencial(serie: pd.Series, sensibilidad: float, epsilon: float) -> pd.Series:
    escala = sensibilidad / epsilon
    ruido = np.random.laplace(loc=0.0, scale=escala, size=len(serie))
    return (serie + ruido).round(2)

EPSILON = 1.0          # Presupuesto de privacidad (menor epsilon = mayor privacidad)
SENSIBILIDAD = 100.0   # Impacto máximo esperado por registro

df_anonimo["ingreso_dp"] = aplicar_privacidad_diferencial(
    df_anonimo["ingreso_mensual"],
    sensibilidad=SENSIBILIDAD,
    epsilon=EPSILON
)
df_anonimo = df_anonimo.drop(columns=["ingreso_mensual"])

# Reordenar columnas para presentación final
df_anonimo = df_anonimo[
    ["id_seudonimo", "rango_edad", "codigo_postal_gen", "ingreso_dp", "diagnostico"]
]

print("=== DATASET ANONIMIZADO ===")
print(df_anonimo, "\n")

# Comparación de utilidad analítica (promedio real vs. promedio protegido)
print(f"Ingreso promedio original:  ${datos_originales['ingreso_mensual'].mean():.2f}")
print(f"Ingreso promedio protegido: ${df_anonimo['ingreso_dp'].mean():.2f}")