
# ==============================================================================
# DASHBOARD WEB: MANTENIMIENTO PREDICTIVO CON MACHINE LEARNING Y GROQ
# ==============================================================================

import streamlit as st
import pandas as pd
import joblib

from groq import Groq
from datetime import datetime

# 1. CONFIGURACIÓN DE STREAMLIT
st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="🏭",
    layout="wide"
)

# 2. CONFIGURACIÓN SEGURA DE GROQ
try:
    api_key = st.secrets["GROQ_API_KEY"]

    if not api_key:
        st.error("La API Key de Groq está vacía.")
        st.stop()

    client = Groq(api_key=api_key)

except Exception:
    st.error(
        "No se encontró GROQ_API_KEY. "
        "Configúrala en .streamlit/secrets.toml "
        "o en los Secrets de Streamlit Cloud."
    )
    st.stop()

# 3. CARGAR MODELO ENTRENADO
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

try:
    modelo = cargar_modelo()

except Exception as e:
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

# 4. ENCABEZADO
st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")

st.markdown(
    """
    Plataforma inteligente para supervisar las condiciones
    operativas de una planta mediante Machine Learning
    y generar órdenes de trabajo con inteligencia artificial.
    """
)

st.divider()

# 5. PANEL LATERAL: SENSORES
st.sidebar.header("⚙️ Parámetros de los sensores")

temperatura = st.sidebar.slider(
    "Temperatura (°C)",
    min_value=30.0,
    max_value=120.0,
    value=65.0,
    step=0.5
)

vibracion = st.sidebar.slider(
    "Vibración (mm/s)",
    min_value=0.0,
    max_value=12.0,
    value=2.0,
    step=0.1
)

horas = st.sidebar.slider(
    "Horas de operación",
    min_value=0,
    max_value=5000,
    value=500,
    step=50
)

presion = st.sidebar.slider(
    "Presión (PSI)",
    min_value=50.0,
    max_value=180.0,
    value=95.0,
    step=0.5
)

st.sidebar.divider()

st.sidebar.caption(
    "Sistema de clasificación: "
    "0 = Normal | 1 = Preventivo | 2 = Crítico"
)

# 6. MOSTRAR LECTURAS ACTUALES
st.subheader("📊 Lecturas actuales de los sensores")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "🌡️ Temperatura",
    f"{temperatura:.1f} °C"
)

col2.metric(
    "〰️ Vibración",
    f"{vibracion:.1f} mm/s"
)

col3.metric(
    "⏱️ Operación",
    f"{horas} hrs"
)

col4.metric(
    "🔧 Presión",
    f"{presion:.1f} PSI"
)

st.divider()

# 7. EVALUACIÓN DEL SISTEMA
if st.button("🔍 Evaluar estado de la maquinaria", type="primary"):

    datos = pd.DataFrame([{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion
    }])

    try:
        # Predicción
        estado = int(modelo.predict(datos)[0])

        # Probabilidades por clase
        probabilidades = modelo.predict_proba(datos)[0]

        clases = list(modelo.classes_)

        indice = clases.index(estado)

        probabilidad = probabilidades[indice] * 100

        # Diagnóstico
        st.subheader("📋 Diagnóstico del equipo")

        if estado == 0:

            st.success(
                f"✅ ESTADO NORMAL — "
                f"Confianza del modelo: {probabilidad:.2f}%"
            )

            diagnostico = "FUNCIONAMIENTO NORMAL"

        elif estado == 1:

            st.warning(
                f"⚠️ MANTENIMIENTO PREVENTIVO — "
                f"Probabilidad: {probabilidad:.2f}%"
            )

            diagnostico = "MANTENIMIENTO PREVENTIVO REQUERIDO"

        else:

            st.error(
                f"🚨 ESTADO CRÍTICO — "
                f"Probabilidad: {probabilidad:.2f}%"
            )

            diagnostico = "RIESGO CRÍTICO DE FALLA"

        # Mostrar probabilidades de las tres clases
        st.markdown("### Probabilidad por estado")

        p0, p1, p2 = st.columns(3)

        for columna, clase, nombre in [
            (p0, 0, "Normal"),
            (p1, 1, "Preventivo"),
            (p2, 2, "Crítico")
        ]:
            if clase in clases:
                porcentaje = probabilidades[clases.index(clase)] * 100
            else:
                porcentaje = 0

            columna.metric(nombre, f"{porcentaje:.2f}%")

        st.divider()

        # 8. GENERAR ORDEN DE TRABAJO CON GROQ
        st.subheader("🤖 Asistente de Mantenimiento Industrial")

        with st.spinner("Analizando condiciones y generando dictamen..."):

            # Selección dinámica de modelos
            modelos_excluidos = [
                "whisper",
                "guard",
                "tts",
                "playai",
                "embed",
                "orpheus",
                "audio",
                "speech"
            ]

            modelos_activos = [
                m.id
                for m in client.models.list().data
                if not any(
                    palabra in m.id.lower()
                    for palabra in modelos_excluidos
                )
            ]

            if not modelos_activos:
                st.error(
                    "No se encontraron modelos candidatos. "
                    "Verifica los modelos habilitados en Groq."
                )
                st.stop()

            modelo_groq = next(
                (
                    m for m in modelos_activos
                    if "llama" in m.lower()
                ),
                modelos_activos[0]
            )

            # System Prompt
            prompt_sistema = """
            Eres un Jefe de Mantenimiento Industrial experto en
            mantenimiento preventivo, predictivo y correctivo.

            Tu responsabilidad es analizar las condiciones de
            maquinaria industrial y redactar recomendaciones
            técnicas claras, profesionales y seguras.

            No inventes mediciones ni afirmes que una falla
            está confirmada cuando solo existe una predicción.
            """

            # Prompt según el estado
            if estado == 0:

                prompt_usuario = f"""
                La maquinaria presenta un estado normal.

                Lecturas:
                - Temperatura: {temperatura} °C
                - Vibración: {vibracion} mm/s
                - Horas de operación: {horas}
                - Presión: {presion} PSI

                Confianza de la clasificación: {probabilidad:.2f}%.

                Genera un dictamen breve de monitoreo preventivo.
                Incluye:
                1. Evaluación general.
                2. Recomendación de seguimiento.
                3. Próxima revisión sugerida.

                No generes una orden correctiva.
                """

            else:

                prompt_usuario = f"""
                Se ha detectado una condición que requiere atención.

                DIAGNÓSTICO: {diagnostico}

                LECTURAS:
                - Temperatura: {temperatura} °C
                - Vibración: {vibracion} mm/s
                - Horas de operación: {horas}
                - Presión: {presion} PSI

                Probabilidad de la clase predicha:
                {probabilidad:.2f}%.

                Genera una ORDEN DE TRABAJO en Markdown con:

                1. Folio: utiliza el identificador {datetime.now().strftime("%Y%m%d%H%M%S")}.
                2. Diagnóstico: explica la condición detectada.
                3. Tres acciones técnicas concretas y ordenadas.
                4. Equipo de Protección Personal (EPP) necesario.

                Diferencia entre mantenimiento preventivo y crítico.
                Para estado crítico, recomienda evaluar la detención
                segura del equipo según los procedimientos de planta.

                No inventes componentes dañados ni resultados
                de inspecciones que todavía no se han realizado.
                """

            # Consulta a Groq
            respuesta = client.chat.completions.create(
            model=modelo_groq,
            messages=[
                {
                    "role": "system",
                    "content": prompt_sistema
                },
                {
                    "role": "user",
                    "content": prompt_usuario
                }
            ],
            temperature=0.4,
            max_tokens=800
        )

            st.caption(
                f"Modelo de IA utilizado: {modelo_groq}"
            )

            st.markdown(respuesta.choices[0].message.content)

    except Exception as e:

        st.error(
            f"Error durante la evaluación o consulta a Groq: {e}"
        )

st.divider()

st.caption(
    "Sistema de demostración académica. "
    "Las predicciones no sustituyen las inspecciones "
    "ni los procedimientos de seguridad industrial."
)
