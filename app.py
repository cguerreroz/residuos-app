"""Clasificador de residuos con MobileNetV2."""
import base64
import io

import numpy as np
import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

try:   # eliminación de fondo opcional: si rembg no está instalado la app sigue funcionando
    from rembg import new_session, remove
    HAY_REMBG = True
except Exception:
    HAY_REMBG = False

CLASES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
NOMBRES = {'cardboard': 'Cartón', 'glass': 'Vidrio', 'metal': 'Metal',
           'paper': 'Papel', 'plastic': 'Plástico', 'trash': 'Basura general'}
MEDIA, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_eval = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEDIA, STD)])

# Capas que se pueden inspeccionar (nombre del módulo en timm -> descripción)
CAPAS = {
    'bn1': 'Stem: conv 3×3 (stride 2)',
    'blocks.0': 'Etapa 1: separable en profundidad',
    'blocks.1': 'Etapa 2: residual invertido',
    'blocks.2': 'Etapa 3: residual invertido',
    'blocks.3': 'Etapa 4: residual invertido',
    'blocks.4': 'Etapa 5: residual invertido',
    'blocks.5': 'Etapa 6: residual invertido',
    'blocks.6': 'Etapa 7: residual invertido',
    'bn2': 'Cabeza: conv 1×1 a 1280 canales',
}


# ---------------------------------------------------------------- recursos en caché
@st.cache_resource
def cargar_modelo():
    modelo = timm.create_model('mobilenetv2_100', pretrained=False, num_classes=len(CLASES), drop_rate=0.3)
    modelo.load_state_dict(torch.load('modelo_residuos.pt', map_location='cpu'))
    return modelo.eval()


@st.cache_resource
def sesion_rembg():
    return new_session('u2netp')   # versión ligera de U²-Net (~5 MB), adecuada para CPU


@st.cache_resource
def resumen_arquitectura(_modelo):
    # Pasa una imagen ficticia y registra la forma de salida y los parámetros de cada etapa
    modulos = dict(_modelo.named_modules())
    formas = {}
    ganchos = [modulos[n].register_forward_hook(lambda m, i, o, n=n: formas.__setitem__(n, tuple(o.shape[1:])))
               for n in CAPAS]
    with torch.no_grad():
        _modelo(torch.zeros(1, 3, 224, 224))
    for g in ganchos:
        g.remove()

    filas = []
    for n, desc in CAPAS.items():
        m = modulos[n]
        params = sum(p.numel() for p in m.parameters())
        if n == 'bn1':
            params += sum(p.numel() for p in _modelo.conv_stem.parameters())
        if n == 'bn2':
            params += sum(p.numel() for p in _modelo.conv_head.parameters())
        bloques, expansion, stride = '1', '-', '-'
        if n.startswith('blocks'):
            bloques = str(len(m))
            b0 = m[0]
            stride = str(b0.conv_dw.stride[0])
            if hasattr(b0, 'conv_pw') and hasattr(b0, 'conv_pwl'):
                expansion = str(b0.conv_pw.out_channels // b0.conv_pw.in_channels)
        c, h, w = formas[n]
        filas.append({'Capa': n, 'Descripción': desc, 'Bloques': bloques, 'Expansión': expansion,
                      'Stride': stride, 'Salida (C×H×W)': f'{c}×{h}×{w}', 'Parámetros': params})
    clf = _modelo.classifier
    filas.append({'Capa': 'classifier', 'Descripción': 'Pooling global + Dropout 0.3 + lineal',
                  'Bloques': '1', 'Expansión': '-', 'Stride': '-', 'Salida (C×H×W)': f'{clf.out_features}',
                  'Parámetros': sum(p.numel() for p in clf.parameters())})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- utilidades
def preparar(imagen):
    # Respeta la orientación EXIF y pega la transparencia sobre fondo blanco (igual que en el notebook)
    imagen = ImageOps.exif_transpose(imagen)
    if imagen.mode == 'P' or 'transparency' in imagen.info:
        imagen = imagen.convert('RGBA')
    if imagen.mode in ('RGBA', 'LA'):
        imagen = imagen.convert('RGBA')
        fondo = Image.new('RGB', imagen.size, (255, 255, 255))
        fondo.paste(imagen, mask=imagen.getchannel('A'))
        return fondo
    return imagen.convert('RGB')


def quitar_fondo(imagen):
    return preparar(remove(imagen, session=sesion_rembg()))


ANCLAS = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], dtype=float)


def colorear(mapa):
    # Normaliza un mapa 2D a [0, 1] y le aplica una paleta tipo "inferno"
    mapa = mapa - mapa.min()
    mapa = mapa / (mapa.max() + 1e-8)
    pos = np.linspace(0, 1, len(ANCLAS))
    rgb = np.stack([np.interp(mapa, pos, ANCLAS[:, k]) for k in range(3)], -1)
    return Image.fromarray(rgb.astype(np.uint8))


def superponer(imagen, mapa, alfa=0.5, lado=224):
    calor = colorear(mapa).resize((lado, lado), Image.BILINEAR)
    return Image.blend(imagen.resize((lado, lado)), calor, alfa)


def rotular(imagen, texto):
    imagen = imagen.copy()
    d = ImageDraw.Draw(imagen)
    d.rectangle([0, 0, imagen.width, 18], fill=(0, 0, 0))
    d.text((4, 3), texto, fill=(255, 255, 255))
    return imagen


def mostrar_gif(cuadros, ms):
    buf = io.BytesIO()
    cuadros[0].save(buf, format='GIF', save_all=True, append_images=cuadros[1:], duration=ms, loop=0)
    datos = base64.b64encode(buf.getvalue()).decode()
    st.markdown(f'<img src="data:image/gif;base64,{datos}" style="width:100%;max-width:420px">',
                unsafe_allow_html=True)


def activaciones(modelo, x):
    # Una sola pasada guardando la salida de todas las capas inspeccionables
    modulos = dict(modelo.named_modules())
    salida = {}
    ganchos = [modulos[n].register_forward_hook(lambda m, i, o, n=n: salida.__setitem__(n, o[0].detach().clone()))
               for n in CAPAS]
    with torch.no_grad():
        modelo(x)
    for g in ganchos:
        g.remove()
    return salida


def grad_cam(modelo, x, clase, nombre_capa):
    capa = dict(modelo.named_modules())[nombre_capa]
    guardado = {}

    def gancho(m, i, o):
        guardado['a'] = o
        o.register_hook(lambda g: guardado.__setitem__('g', g))

    h = capa.register_forward_hook(gancho)
    with torch.enable_grad():
        salida = modelo(x)
        modelo.zero_grad()
        salida[0, clase].backward()
    h.remove()
    a, g = guardado['a'][0].detach(), guardado['g'][0]
    pesos = g.mean(dim=(1, 2))                          # importancia de cada canal
    cam = torch.relu((pesos[:, None, None] * a).sum(0))
    return cam.numpy()


def diagrama(resumen, seleccion):
    lineas = ['digraph G {', 'rankdir=TB; node [shape=box, style="rounded,filled", fontname="Helvetica", '
              'fillcolor="#eef3f8", color="#5b7083"]; edge [color="#5b7083"];',
              'entrada [label="Entrada\\n3×224×224", fillcolor="#dfe9df"];']
    previo = 'entrada'
    for i, fila in resumen.iterrows():
        nodo = f'n{i}'
        extra = f"\\n{fila['Bloques']} bloques · t={fila['Expansión']}" if fila['Capa'].startswith('blocks') else ''
        color = ', fillcolor="#f9c74f", penwidth=2' if fila['Capa'] == seleccion else ''
        lineas.append(f'{nodo} [label="{fila["Descripción"]}{extra}\\nsalida {fila["Salida (C×H×W)"]}"{color}];')
        lineas.append(f'{previo} -> {nodo};')
        previo = nodo
    lineas += ['softmax [label="Softmax\\n6 clases", fillcolor="#dfe9df"];', f'{previo} -> softmax;', '}']
    return '\n'.join(lineas)


# ---------------------------------------------------------------- interfaz
st.set_page_config(page_title='Clasificador de residuos', page_icon='♻️', layout='wide')
modelo = cargar_modelo()
resumen = resumen_arquitectura(modelo)

with st.sidebar:
    st.header('Modelo')
    st.write('**MobileNetV2** preentrenado en ImageNet y ajustado a 6 clases de residuos '
             '(transferencia de aprendizaje).')
    st.metric('Parámetros', f"{sum(p.numel() for p in modelo.parameters()):,}".replace(',', ' '))
    st.divider()
    capa = st.selectbox('Capa a inspeccionar', list(CAPAS), index=4, format_func=lambda n: f'{n} · {CAPAS[n]}')
    velocidad = st.slider('Velocidad de animación (ms por cuadro)', 150, 1500, 500, 50)
    st.divider()
    origen = st.radio('Imagen', ['Usar la cámara', 'Subir archivo'])
    if HAY_REMBG:
        sin_fondo = st.checkbox('Eliminar el fondo (U²-Net)', value=(origen == 'Usar la cámara'),
                                help='Quita el fondo y lo reemplaza por blanco antes de clasificar.')
    else:
        sin_fondo = False
        st.caption('La eliminación de fondo no está disponible (falta el paquete rembg).')

st.title('♻️ Clasificador de residuos')
st.write('Toma o sube una foto de un residuo: el modelo indica su material (cartón, vidrio, metal, papel, '
         'plástico o basura general) y muestra cómo llega a esa decisión.')

archivo = (st.camera_input('Toma una foto del residuo') if origen == 'Usar la cámara'
           else st.file_uploader('Foto del residuo', type=['jpg', 'jpeg', 'png', 'webp']))

original = entrada = None
if archivo is not None:
    original = preparar(Image.open(archivo))
    entrada = original
    if sin_fondo:
        with st.spinner('Eliminando el fondo...'):
            entrada = quitar_fondo(original)

tab_clas, tab_arq, tab_act, tab_cam = st.tabs(['Clasificar', 'Arquitectura', 'Activaciones', 'Grad-CAM'])

x = probs = None
if entrada is not None:
    x = tf_eval(entrada).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(modelo(x), 1)[0].numpy()
    orden = probs.argsort()[::-1]

with tab_clas:
    if entrada is None:
        st.info('Toma o sube una foto para ver la predicción.')
    else:
        columnas = st.columns(3 if sin_fondo else 2)
        columnas[0].image(original, caption='Original', width='stretch')
        if sin_fondo:
            columnas[1].image(entrada, caption='Sin fondo (entrada del modelo)', width='stretch')
        col = columnas[-1]
        col.metric('Predicción', NOMBRES[CLASES[orden[0]]], f'{probs[orden[0]]:.0%} de confianza', delta_color='off')
        if probs[orden[0]] < 0.5:
            col.warning('Confianza baja: prueba con otra foto, con el objeto centrado y buena luz.')
        tabla = pd.DataFrame({'Probabilidad': probs}, index=[NOMBRES[c] for c in CLASES]).sort_values('Probabilidad')
        col.bar_chart(tabla, horizontal=True)

with tab_arq:
    st.subheader('MobileNetV2: bloques residuales invertidos')
    st.write('Cada etapa expande los canales con una conv 1×1 (factor t), filtra con una conv 3×3 en profundidad '
             'y los vuelve a comprimir con otra conv 1×1. La capa resaltada es la elegida en el panel lateral.')
    c1, c2 = st.columns([1, 1.4])
    c1.graphviz_chart(diagrama(resumen, capa), width='stretch')
    c2.dataframe(resumen, hide_index=True, width='stretch')
    c2.caption(f"Total de parámetros: {resumen['Parámetros'].sum():,}".replace(',', ' '))

with tab_act:
    if x is None:
        st.info('Toma o sube una foto para ver qué detecta cada capa.')
    else:
        acts = activaciones(modelo, x)
        nombres = list(CAPAS)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('**Recorrido por la red**: activación media de cada etapa, de la entrada a la salida')
            cuadros = [rotular(entrada.resize((224, 224)), 'Entrada')]
            for n in nombres:
                a = acts[n]
                cuadros.append(rotular(superponer(entrada, a.mean(0).numpy()), f'{n} · {a.shape[0]}x{a.shape[1]}x{a.shape[2]}'))
            mostrar_gif(cuadros, velocidad)
        with c2:
            a = acts[capa]
            top = a.mean((1, 2)).argsort(descending=True)[:16]
            st.markdown(f'**{capa}**: los 16 canales más activos (de {a.shape[0]}), uno por cuadro')
            mostrar_gif([rotular(colorear(a[k].numpy()).resize((224, 224), Image.NEAREST), f'canal {int(k)}')
                         for k in top], velocidad)
        st.markdown(f'**Mosaico de {capa}**')
        st.image([colorear(a[k].numpy()).resize((96, 96), Image.NEAREST) for k in top],
                 caption=[f'canal {int(k)}' for k in top], width=96)
        st.caption('Las primeras capas responden a bordes y texturas; las profundas, a partes del objeto '
                   'con menor resolución espacial.')

with tab_cam:
    if x is None:
        st.info('Toma o sube una foto para ver en qué zonas se fija el modelo.')
    else:
        c1, c2 = st.columns([1, 2])
        with c1:
            clase = st.selectbox('Clase a explicar', range(len(CLASES)), index=int(orden[0]),
                                 format_func=lambda i: f'{NOMBRES[CLASES[i]]} ({probs[i]:.0%})')
            capa_cam = st.selectbox('Capa para Grad-CAM', nombres[3:], index=len(nombres) - 4,
                                    format_func=lambda n: f'{n} · {CAPAS[n]}')
            alfa = st.slider('Opacidad del mapa', 0.1, 0.9, 0.5, 0.05)
            st.caption('Grad-CAM pondera cada canal de la capa por el gradiente de la clase elegida: '
                       'las zonas amarillas son las que más empujan la predicción hacia esa clase.')
        cam = grad_cam(modelo, x, clase, capa_cam)
        with c2:
            g1, g2 = st.columns(2)
            g1.image(entrada.resize((224, 224)), caption='Entrada', width='stretch')
            g2.image(superponer(entrada, cam, alfa), caption=f'Grad-CAM: {NOMBRES[CLASES[clase]]}',
                     width='stretch')

st.divider()
st.caption('Maestría en Ciencia de Datos - UAP · Redes Neuronales y Aprendizaje Profundo. Proyecto integrador · '
           'Dataset: Garbage Classification (Kaggle).')
st.caption('Autores: Alfredo Herrera, Carlos Guerrero, Luis Arhuide @ 2026')

