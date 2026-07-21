
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Predicción de precio de laptops",
    page_icon="💻",
    layout="centered"
)

st.title("💻 Predicción del precio de una laptop")
st.write("Ingrese las características para estimar el precio en euros.")


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_laptops.pkl")


modelo = cargar_modelo()


def predecir_precio_laptop(modelo, nuevo_registro):

    df_prediccion = pd.DataFrame([nuevo_registro])

    df_prediccion = df_prediccion.reindex(
        columns=modelo.feature_names_in_,
        fill_value=0
    )

    precio_predicho = modelo.predict(df_prediccion)[0]

    return precio_predicho


nuevo_registro = {
    columna: 0
    for columna in modelo.feature_names_in_
}


ram = st.number_input(
    "Memoria RAM",
    min_value=1,
    max_value=128,
    value=16
)

peso = st.number_input(
    "Peso en kilogramos",
    min_value=0.5,
    max_value=10.0,
    value=1.8,
    step=0.1
)

pulgadas = st.number_input(
    "Tamaño de pantalla",
    min_value=10.0,
    max_value=25.0,
    value=15.6,
    step=0.1
)

cpu_ghz = st.number_input(
    "Velocidad del procesador en GHz",
    min_value=0.5,
    max_value=6.0,
    value=2.5,
    step=0.1
)


if "Ram" in nuevo_registro:
    nuevo_registro["Ram"] = ram

if "Weight" in nuevo_registro:
    nuevo_registro["Weight"] = peso

if "Inches" in nuevo_registro:
    nuevo_registro["Inches"] = pulgadas

if "Cpu_GHz" in nuevo_registro:
    nuevo_registro["Cpu_GHz"] = cpu_ghz


if st.button("Predecir precio"):

    precio_estimado = predecir_precio_laptop(
        modelo,
        nuevo_registro
    )

    st.success(
        f"Precio estimado de la laptop: € {precio_estimado:,.2f}"
    )
