"""App interactiva: elige un viaje de prueba al azar y el modelo final predice si dejará propina generosa.

Uso (desde la raíz del repo):
    pip install streamlit pandas pyarrow scikit-learn
    streamlit run web/app.py

Requiere datos/modelo_final.parquet, que genera notebooks/03_modelado.ipynb.
"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

RAIZ = Path(__file__).resolve().parent.parent
st.set_page_config(page_title="¿Propina generosa?", page_icon="🚕", layout="centered")


@st.cache_resource
def cargar():
    datos = pd.read_parquet(RAIZ / "datos" / "modelo_final.parquet")
    variables = [c for c in datos.columns if not c.startswith("info_") and c not in ("propina_generosa", "conjunto")]
    train, prueba = datos[datos.conjunto == "entrenamiento"], datos[datos.conjunto == "prueba"]
    # mismo modelo y parámetros que el modelo final del notebook 03
    modelo = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    modelo.fit(train[variables], train["propina_generosa"])
    return modelo, variables, prueba.reset_index(drop=True)


modelo, variables, prueba = cargar()
resultados = json.load(open(RAIZ / "figuras" / "03_resultados.json", encoding="utf-8"))

st.title("🚕 ¿Dejará propina generosa?")
st.write(
    f"Elige al azar uno de los **{len(prueba):,} viajes de prueba** (viajes que el modelo nunca vio al entrenar). "
    "El modelo predice si la propina será **al menos el 25 % de la tarifa**, y después puedes ver qué pasó de verdad."
)
with st.sidebar:
    st.header("El modelo")
    st.write(f"{resultados['mejor']} con {len(variables)} variables.")
    st.metric("Acierto en la prueba", f"{resultados['test_final']['accuracy']:.1%}")
    st.metric("Línea base (siempre «no»)", f"{resultados['accuracy_dummy_test']:.1%}")
    st.caption("Solo viajes pagados con tarjeta, taxis verdes de Nueva York, enero–marzo 2026.")

st.session_state.setdefault("intentos", 0)
st.session_state.setdefault("aciertos", 0)

if st.button("🎲 Elegir un viaje al azar", type="primary", use_container_width=True):
    st.session_state.fila = int(prueba.sample(1).index[0])
    st.session_state.revelado = False

if "fila" not in st.session_state:
    st.info("Pulsa el botón para elegir un viaje.")
    st.stop()

v = prueba.loc[st.session_state.fila]
st.subheader("El viaje")
st.write(f"📅 **{v.info_fecha}**  \n🟢 **Origen:** {v.info_origen}  \n🏁 **Destino:** {v.info_destino}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Distancia", f"{v.info_distancia_millas * 1.609344:.2f} km")
c2.metric("Duración", f"{v.info_duracion_min:.0f} min")
c3.metric("Tarifa", f"${v.info_tarifa:.2f}")
c4.metric("Recargos", f"${v.info_recargos:.2f}")
st.caption(f"Propina generosa = al menos ${0.25 * v.info_tarifa:.2f} (25 % de la tarifa).")

prob = float(modelo.predict_proba(v[variables].to_frame().T)[0, 1])
pred = int(prob >= 0.5)
st.subheader("Predicción del modelo")
st.markdown(f"### {'✅ Sí, propina generosa' if pred else '❌ No, propina no generosa'}")
st.progress(prob, text=f"Probabilidad de propina generosa: {prob:.0%}")

if not st.session_state.revelado and st.button("👀 Ver qué pasó en realidad", use_container_width=True):
    st.session_state.revelado = True
    st.session_state.intentos += 1
    st.session_state.aciertos += int(pred == v.propina_generosa)

if st.session_state.revelado:
    pct = v.info_propina / v.info_tarifa
    real = "propina generosa" if v.propina_generosa else "propina no generosa"
    st.subheader("Lo que pasó")
    st.write(f"El pasajero dejó **${v.info_propina:.2f}**, el **{pct:.0%} de la tarifa**: {real}.")
    (st.success if pred == v.propina_generosa else st.error)(
        "🎯 El modelo acertó" if pred == v.propina_generosa else "El modelo se equivocó")

if st.session_state.intentos:
    st.divider()
    st.write(f"Aciertos del modelo en esta sesión: **{st.session_state.aciertos} de {st.session_state.intentos}** "
             f"({st.session_state.aciertos / st.session_state.intentos:.0%}).")
