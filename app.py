import streamlit as st
import pandas as pd
from PIL import Image, ImageDraw
from inference_sdk import InferenceHTTPClient

# -------------------------------------------------
# CONFIGURACIÓN
# -------------------------------------------------
st.set_page_config(
    page_title="Detector de Volquetes",
    page_icon="🚛",
    layout="wide"
)

st.title("🚛 Detector de Volquetes")
st.write("Sube una imagen y el modelo detectará los volquetes.")

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="ZqcKuyUD8sLf9nGgvT24"
)

MODEL_ID = "volquete/1"

# -------------------------------------------------
# FUNCIONES
# -------------------------------------------------
def infer_image(image_pil):
    # PASAR PIL DIRECTO, NO BytesIO
    return CLIENT.infer(image_pil, model_id=MODEL_ID)

def draw_boxes(image, predictions):
    img = image.copy()
    draw = ImageDraw.Draw(img)

    for pred in predictions:
        x = pred["x"]
        y = pred["y"]
        w = pred["width"]
        h = pred["height"]
        clase = pred.get("class", "objeto")
        confianza = float(pred.get("confidence", 0))

        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2

        etiqueta = f"{clase} {confianza:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline="red", width=4)
        draw.text((x1, max(0, y1 - 20)), etiqueta, fill="red")

    return img

def predictions_to_df(predictions):
    filas = []
    for i, p in enumerate(predictions, start=1):
        filas.append({
            "N°": i,
            "Clase": p.get("class", ""),
            "Confianza": round(float(p.get("confidence", 0)), 4),
            "X": round(float(p.get("x", 0)), 2),
            "Y": round(float(p.get("y", 0)), 2),
            "Ancho": round(float(p.get("width", 0)), 2),
            "Alto": round(float(p.get("height", 0)), 2),
        })
    return pd.DataFrame(filas)

# -------------------------------------------------
# INTERFAZ
# -------------------------------------------------
archivo = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])

if archivo is not None:
    image = Image.open(archivo).convert("RGB")
    st.image(image, caption="Imagen original", width=700)

    if st.button("🔍 Detectar volquetes", type="primary"):
        try:
            result = infer_image(image)
            predictions = result.get("predictions", [])
            total = len(predictions)

            imagen_resultado = draw_boxes(image, predictions)

            st.success(f"Volquetes detectados: {total}")
            st.image(imagen_resultado, caption="Resultado", width=700)

            if total > 0:
                df = predictions_to_df(predictions)
                st.dataframe(df, use_container_width=True)
            else:
                st.warning("No se detectaron volquetes en la imagen.")

            with st.expander("Ver respuesta JSON"):
                st.json(result)

        except Exception as e:
            st.error(f"Ocurrió un error: {e}")
else:
    st.info("Carga una imagen para comenzar.")