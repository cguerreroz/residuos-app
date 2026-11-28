"""Clasificador de residuos: app de Streamlit para el modelo MobileNetV2 entrenado en Colab."""
import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image, ImageOps
from torchvision import transforms

CLASES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
NOMBRES = {'cardboard': 'Cartón', 'glass': 'Vidrio', 'metal': 'Metal',
           'paper': 'Papel', 'plastic': 'Plástico', 'trash': 'Basura general'}
MEDIA, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_eval = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEDIA, STD)])


@st.cache_resource
def cargar_modelo():
    # Misma arquitectura que en el notebook; los pesos vienen de modelo_residuos.pt
    modelo = timm.create_model('mobilenetv2_100', pretrained=False, num_classes=len(CLASES), drop_rate=0.3)
    modelo.load_state_dict(torch.load('modelo_residuos.pt', map_location='cpu'))
    return modelo.eval()


def preparar(archivo):
    # Igual que en el notebook: respeta la orientación EXIF y pega la transparencia sobre fondo blanco
    imagen = ImageOps.exif_transpose(Image.open(archivo))
    if imagen.mode == 'P' or 'transparency' in imagen.info:
        imagen = imagen.convert('RGBA')
    if imagen.mode == 'RGBA':
        fondo = Image.new('RGB', imagen.size, (255, 255, 255))
        fondo.paste(imagen, mask=imagen.getchannel('A'))
        return fondo
    return imagen.convert('RGB')


st.set_page_config(page_title='Clasificador de residuos', page_icon='♻️')
st.title('♻️ Clasificador de residuos')
st.write('Sube o toma una foto de un residuo y el modelo (MobileNetV2 con transferencia de aprendizaje) '
         'indicará su material: cartón, vidrio, metal, papel, plástico o basura general.')

origen = st.radio('Imagen', ['Subir archivo', 'Usar la cámara'], horizontal=True)
archivo = (st.file_uploader('Foto del residuo', type=['jpg', 'jpeg', 'png', 'webp'])
           if origen == 'Subir archivo' else st.camera_input('Toma una foto'))

if archivo is not None:
    imagen = preparar(archivo)
    with torch.no_grad():
        probs = torch.softmax(cargar_modelo()(tf_eval(imagen).unsqueeze(0)), 1)[0].numpy()
    orden = probs.argsort()[::-1]
    mejor = CLASES[orden[0]]

    col1, col2 = st.columns(2)
    col1.image(imagen, use_container_width=True)
    col2.metric('Predicción', NOMBRES[mejor], f'{probs[orden[0]]:.0%} de confianza', delta_color='off')
    if probs[orden[0]] < 0.5:
        col2.warning('Confianza baja: prueba con otra foto, con el objeto centrado y buena luz.')
    tabla = pd.DataFrame({'Probabilidad': probs}, index=[NOMBRES[c] for c in CLASES]).sort_values('Probabilidad')
    col2.bar_chart(tabla, horizontal=True)

st.caption('Maestría en Ciencia de Datos - UAP · Redes Neuronales y Aprendizaje Profundo. Proyecto integrador · '
           'Dataset: Garbage Classification (Kaggle).')
st.caption('Autores: Alfredo Herrera, Carlos Guerrero, Luis Arhuide @ 2026')

