"""Genera informe.pdf y presentacion.pptx a partir de lo que guardan los notebooks en ../figuras/.

Ninguna cifra está escrita a mano: todas se leen de los CSV y de 03_resultados.json.
Uso (desde la raíz del repo):
    pip install weasyprint python-pptx pillow pandas
    python informe/generar.py
"""
import json, tempfile
from pathlib import Path
import pandas as pd
from PIL import Image

INTEGRANTES = ["Integrante 1", "Integrante 2", "Integrante 3"]   # cambiar por los nombres reales

RAIZ = Path(__file__).resolve().parent.parent
FIG, OUT = RAIZ / "figuras", RAIZ / "informe"
R = json.load(open(FIG / "03_resultados.json", encoding="utf-8"))
csv = lambda n, **k: pd.read_csv(FIG / n, **k)

limpieza = csv("01_tabla_limpieza.csv")
antes_despues = csv("01_resumen_antes_despues.csv", index_col=0)
skew = csv("02_skew_log.csv", index_col=0)
base = csv("03_metricas_cv.csv", index_col=0)
comparacion = csv("03_comparacion_modelos.csv", index_col=0)
test = csv("03_metricas_test.csv", index_col=0)
curva = csv("03_curva_aprendizaje.csv")
errores = csv("03_errores_por_tarifa.csv", index_col=0)
botones = csv("03_botones_propina.csv")
ratio = csv("03_clase_por_ratio.csv")
umbrales = csv("03_umbrales.csv")
pagos = csv("03_propina_por_tipo_pago.csv")
preguntas = csv("03_otras_preguntas.csv")
importancia = csv("03_importancia_variables.csv", index_col=0)["importancia"]

# figuras en blanco y negro
TMP = Path(tempfile.mkdtemp())
def bn(nombre):
    destino = TMP / nombre
    Image.open(FIG / nombre).convert("L").save(destino)
    return destino

pct = lambda x: f"{100 * x:.1f} %".replace(".", ",")
num = lambda x: f"{x:,.0f}".replace(",", ".")
dec = lambda x, n=3: f"{x:.{n}f}".replace(".", ",")
p1 = lambda x: f"{x:.1f} %".replace(".", ",")

N, TF, TB, MEJOR = R["filas"], R["test_final"], R["test_base"], R["mejor"]
DUMMY = R["accuracy_dummy_test"]
G = R["grupo_ejemplo"]
crudo = int(limpieza["Filas"].iloc[0])
minmax = lambda fila, i: float(antes_despues.loc[fila, "Antes (crudo)"].split("/")[i].replace(",", ""))
DIST_MAX, TARIFA_MIN, DUR_MIN = minmax("Distancia mín / máx (millas)", 1), minmax("Tarifa mín / máx (USD)", 0), minmax("Duración mín / máx (min)", 0)
tarjeta = pagos.set_index("tipo de pago").loc["1. Tarjeta"]
efectivo = pagos.set_index("tipo de pago").loc["2. Efectivo"]
mejor_cv = comparacion.loc[MEJOR]
acc_min, acc_max = comparacion["accuracy"].min(), comparacion["accuracy"].max()
c_ini, c_fin = curva.iloc[3], curva.iloc[-1]
mc = R["matriz_confusion"]
sinlim = base.loc["Random Forest (sin límite)"]
boton20 = float(botones.set_index("propina / total").loc["20 %", "% de viajes"])
def fila(pregunta, grupo):
    return preguntas[(preguntas.pregunta == pregunta) & (preguntas.grupo == grupo)].iloc[0]
aero, otro = fila("Destino aeropuerto", "Aeropuerto"), fila("Destino aeropuerto", "Otro destino")
finde = preguntas[(preguntas.pregunta == "Día") & preguntas.grupo.isin(["Sábado", "Domingo"])]["% generosa"]
semana = preguntas[(preguntas.pregunta == "Día") & ~preguntas.grupo.isin(["Sábado", "Domingo"])]["% generosa"]
lento, medio = fila("Velocidad (tráfico)", "< 5 mph"), fila("Velocidad (tráfico)", "10–15 mph")
manh, bronx = fila("Borough de destino", "Manhattan"), fila("Borough de destino", "Bronx")

NOMBRES = {"log_trip_distance": "distancia", "log_fare_amount": "tarifa", "log_duracion_min": "duración",
           "ratio_total_tarifa": "total / tarifa", "recargos": "recargos ($)", "extra": "recargo 'extra'",
           "hora": "hora", "DOLocationID": "zona de destino", "PULocationID": "zona de origen",
           "congestion_surcharge": "recargo por congestión"}
top3 = ", ".join(NOMBRES.get(v, v) for v in importancia.index[:3])

# ---------------------------------------------------------------- textos compartidos
CONCLUSIONES = [
    f"Con las características del viaje se puede predecir si un pasajero que paga con tarjeta dejará una propina generosa "
    f"con un acierto de {pct(TF['accuracy'])}, frente a {pct(DUMMY)} de un modelo que siempre responde «no».",
    f"Agregar variables sobre los recargos del viaje subió el acierto de {pct(TB['accuracy'])} a {pct(TF['accuracy'])}. "
    f"Los modelos de árboles superaron a la regresión logística, pero entre los cuatro mejores la diferencia es de {dec(100 * (acc_max - comparacion['accuracy'].nlargest(4).min()), 1)} puntos: "
    f"ni las redes neuronales ni otros algoritmos mejoraron el resultado.",
    f"Más datos casi no ayudarían: con {num(c_ini['filas'])} filas el acierto ya era {pct(c_ini['accuracy validación'])} "
    f"y con {num(c_fin['filas'])} llegó a {pct(c_fin['accuracy validación'])}.",
    f"El {p1(boton20)} de los pasajeros deja el 20 % del total del viaje (redondeado al entero). Que eso supere o no el 25 % de la tarifa "
    f"depende de los recargos; qué porcentaje elige cada persona no está en los datos, y por eso el acierto se queda cerca del {round(100 * TF['accuracy'])} %.",
]
LIMITACIONES = [
    "Solo se usan pagos con tarjeta: en efectivo la propina no queda registrada.",
    "El 25 % se mide sobre la tarifa, pero los pasajeros calculan su propina sobre el total. Parte de lo que predice el modelo es la estructura de cobro del viaje y no solo la generosidad.",
    "No hay datos del pasajero (historial, motivo del viaje, trato del conductor), que es lo que decide cuánto deja.",
    "Solo se analizaron 3 meses de invierno (enero a marzo de 2026).",
    "Las tablas de la sección 8 comparan una variable a la vez: muestran diferencias, no causas.",
    "El patrón del 20 % se descubrió mirando todos los viajes limpios (incluida la prueba), y la prueba ya se había usado con el primer modelo. No hay fuga en las variables, pero la prueba no quedó intacta hasta el final.",
]

# ---------------------------------------------------------------- informe PDF
def tabla(df, formatos=None, indice=True):
    formatos = formatos or {}
    cab = ([df.index.name or ""] if indice else []) + list(df.columns)
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in cab) + "</tr>"
    for i, r in df.iterrows():
        celdas = ([str(i)] if indice else []) + [formatos.get(c, str)(r[c]) for c in df.columns]
        h += "<tr>" + "".join(f"<td>{v}</td>" for v in celdas) + "</tr>"
    return h + "</table>"

img = lambda n, ancho="100%": f'<img src="{bn(n).as_uri()}" style="width:{ancho}">'
ul = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"

t_limpieza = limpieza[["Paso", "Filas", "Eliminadas"]].set_index("Paso")
t_base = base[["accuracy", "f1", "roc_auc", "accuracy entrenamiento"]].rename(
    columns={"accuracy": "Acierto", "f1": "F1", "roc_auc": "AUC", "accuracy entrenamiento": "Acierto en entrenamiento"})
t_comp = comparacion[["accuracy", "f1", "roc_auc", "accuracy entrenamiento"]].rename(
    columns={"accuracy": "Acierto", "f1": "F1", "roc_auc": "AUC", "accuracy entrenamiento": "Acierto en entrenamiento"})
t_test = test[["accuracy", "precision", "recall", "f1", "roc_auc"]].rename(
    columns={"accuracy": "Acierto", "precision": "Precisión", "recall": "Recall", "f1": "F1", "roc_auc": "AUC"})
fpct = lambda x: pct(x)
f3 = lambda x: dec(x)

html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 2cm 2cm 2.2cm; @bottom-center {{ content: "Página " counter(page) " de " counter(pages); font-size: 8.5pt; }} }}
body {{ font-family: "DejaVu Serif", Georgia, serif; font-size: 10.5pt; line-height: 1.45; color: #000; }}
h1 {{ font-size: 19pt; margin: 0 0 4pt; }} h2 {{ font-size: 13pt; border-bottom: 1px solid #000; padding-bottom: 2pt; margin-top: 18pt; }}
h3 {{ font-size: 11pt; margin-bottom: 4pt; }}
.sub {{ font-size: 10pt; margin-bottom: 14pt; }}
.caja {{ border: 1px solid #000; padding: 8pt 12pt; margin: 10pt 0; }}
table {{ border-collapse: collapse; margin: 6pt 0 10pt; font-size: 9pt; width: 100%; }}
th, td {{ border: 1px solid #000; padding: 3pt 5pt; text-align: left; }} th {{ background: #e6e6e6; }}
td:not(:first-child) {{ text-align: right; }}
.nota {{ font-size: 8.5pt; }} img {{ margin: 6pt 0; }}
</style></head><body>
<h1>¿Deja el pasajero una propina generosa?</h1>
<div class="sub">Informe del parcial de Aprendizaje de Máquinas · {" · ".join(INTEGRANTES)}<br>
Datos: taxis verdes de Nueva York (NYC TLC), enero a marzo de 2026</div>

<div class="caja"><b>Resumen.</b> {" ".join(CONCLUSIONES)}</div>

<h2>1. La pregunta</h2>
<p>Queremos predecir, para cada viaje pagado con tarjeta, si el pasajero dejó una <b>propina generosa</b>:
una propina igual o mayor al <b>25 % de la tarifa</b> (el cobro por tiempo y distancia).</p>
<ul><li><b>Clase 1 (sí):</b> propina ≥ 25 % de la tarifa. Es el {p1(R['pct_clase1'])} de los viajes.</li>
<li><b>Clase 0 (no):</b> propina menor al 25 % o sin propina. Es el {p1(100 - R['pct_clase1'])}.</li></ul>
<p>Elegimos el 25 % porque divide los datos en dos grupos de tamaño parecido y porque está justo encima de la propina típica
(la mediana es el {p1(R['mediana_pct_tarifa'])} de la tarifa). Otros cortes dejaban grupos muy desiguales:</p>
{tabla(umbrales.set_index('corte'), {'% clase 1': p1, '% clase 0': p1})}

<h2>2. Los datos</h2>
<p>Usamos los registros oficiales de los taxis verdes de Nueva York de enero, febrero y marzo de 2026:
<b>{num(crudo)} viajes</b> y 21 columnas (distancia, tarifa, recargos, zonas, horas, forma de pago y propina).</p>
<p><b>Solo pagos con tarjeta.</b> La propina en efectivo no queda registrada: de los {num(efectivo['viajes'])} viajes pagados en efectivo,
el {p1(efectivo['% con propina registrada'])} tiene propina registrada, mientras que con tarjeta es el {p1(tarjeta['% con propina registrada'])}.
Incluirlos le enseñaría al modelo un error de registro.</p>
{tabla(pagos.set_index('tipo de pago'), {'viajes': num, '% con propina registrada': p1, 'propina media $': lambda x: f'$ {dec(x, 2)}'})}

<h2>3. Cómo se trabajó</h2>
<p>Seguimos los 11 pasos del diagrama del curso, repartidos entre los tres integrantes. Cada parte entrega un archivo a la siguiente
y todo está en un notebook que se puede volver a ejecutar.</p>
<table><tr><th>Parte</th><th>Responsable</th><th>Pasos</th><th>Entrega</th></tr>
<tr><td>1</td><td>{INTEGRANTES[0]}</td><td>Datos crudos y limpieza</td><td>{num(N)} viajes limpios</td></tr>
<tr><td>2</td><td>{INTEGRANTES[1]}</td><td>Transformación, variables nuevas y unión de tablas</td><td>{R['variables_base']} variables listas para el modelo</td></tr>
<tr><td>3</td><td>{INTEGRANTES[2]}</td><td>División, entrenamiento, validación, prueba y análisis</td><td>Modelo final y conclusiones</td></tr></table>

<h2>4. Limpieza</h2>
<p>Se unieron los 3 meses y se aplicaron reglas en orden, anotando cuántos viajes quitó cada una.
Quedaron <b>{num(N)} viajes</b> ({pct(N / crudo)} del total). La mayor reducción viene de quedarnos solo con pagos con tarjeta.</p>
{tabla(t_limpieza, {'Filas': num, 'Eliminadas': num})}
<p class="nota">Ejemplos de datos que había que quitar: distancias de hasta {num(DIST_MAX)} millas, tarifas negativas
(mínimo {dec(TARIFA_MIN, 2)} USD) y duraciones negativas (mínimo {dec(DUR_MIN, 1)} minutos).</p>

<h2>5. Preparación de los datos</h2>
<p>La distancia, la tarifa y la duración tienen muchos viajes cortos y unos pocos muy largos. Para que los valores extremos no dominen,
se transformaron con un logaritmo, que deja la distribución más equilibrada (una asimetría entre −1 y 1 se considera aceptable):</p>
{tabla(skew.rename_axis('Variable'), {'skew original': lambda x: dec(x, 2), 'skew con log1p': lambda x: dec(x, 2)})}
{img('02_histogramas_log.png')}
<p>Además se crearon variables de tiempo (hora, fin de semana, hora pico) y de lugar (borough de origen, entrada a la zona de congestión).
Se dejaron fuera a propósito la propina y el total cobrado, porque contienen la respuesta (<i>fuga de datos</i>).</p>

<h2>6. El modelo</h2>
<p>Separamos los datos en <b>{num(R['filas_train'])} viajes para entrenar (75 %)</b> y <b>{num(R['filas_test'])} para la prueba final (25 %)</b>,
con la misma proporción de clases en ambos. La prueba se usó dos veces: una con el primer modelo y otra con el modelo final. Para comparar modelos usamos <i>validación cruzada</i>:
el entrenamiento se divide en 5 partes y cada modelo se evalúa 5 veces en la parte que no vio.</p>
<h3>Primer intento: 12 variables</h3>
{tabla(t_base, {c: f3 for c in t_base.columns})}
<p>El Random Forest sin límite de profundidad es un ejemplo de <b>sobreajuste</b>: acierta el {pct(sinlim['accuracy entrenamiento'])}
de los viajes que ya vio, pero solo el {pct(sinlim['accuracy'])} de los nuevos. El mejor fue el Random Forest con profundidad 12,
que en la prueba acertó el <b>{pct(TB['accuracy'])}</b>.</p>

<h3>Lo que encontramos en los datos: el 20 % del total</h3>
<p>Al revisar las propinas como porcentaje del <b>total del viaje</b> (tarifa más recargos), apareció un patrón claro:</p>
{tabla(botones.set_index('propina / total'), {'% de viajes': p1})}
<p class="nota">Porcentajes redondeados al entero más cercano.</p>
<p>El {p1(boton20)} de los pasajeros deja <b>el 20 % del total</b> (redondeado al entero), lo que sugiere que eligen un porcentaje fijo. Como nuestro 25 % se mide
sobre la tarifa, el mismo 20 % puede quedar por encima o por debajo del corte según cuántos recargos tenga el viaje.
Por eso agregamos {R['variables_final'] - R['variables_base']} variables, entre ellas <b>total / tarifa</b> (calculada sumando la tarifa y los recargos,
sin usar la propina).</p>

<h3>Segundo intento: 25 variables y 8 modelos</h3>
{tabla(t_comp, {c: f3 for c in t_comp.columns})}
<p>Los dos modelos que se probaron en ambos intentos mejoraron: la regresión logística pasó de {pct(base.loc['Regresión logística', 'accuracy'])} a {pct(comparacion.loc['Regresión logística', 'accuracy'])} y el Random Forest de {pct(base.loc['Random Forest (max_depth=12)', 'accuracy'])} a {pct(comparacion.loc['Random Forest (max_depth=12)', 'accuracy'])}. Entre los cuatro mejores hay menos de un punto de diferencia. Las redes neuronales
(MLP) no superaron a los modelos de árboles. El elegido, por tener el mayor F1 (por un margen mínimo), fue <b>{MEJOR}</b>, sin sobreajuste
(acierto de {pct(mejor_cv['accuracy entrenamiento'])} en entrenamiento y {pct(mejor_cv['accuracy'])} en validación).</p>

<h2>7. Resultado final en la prueba</h2>
<p>El modelo final se evaluó una sola vez con los {num(R['filas_test'])} viajes que nunca vio:</p>
{tabla(t_test, {c: f3 for c in t_test.columns})}
{img('03_matriz_confusion_roc.png')}
<ul>
<li><b>Acierto:</b> {pct(TF['accuracy'])} de los viajes bien clasificados (un modelo que siempre dice «no» acierta {pct(DUMMY)}).</li>
<li><b>Precisión:</b> cuando el modelo dice «generosa», acierta el {pct(TF['precision'])} de las veces.</li>
<li><b>Recall:</b> de todas las propinas generosas reales, el modelo encontró el {pct(TF['recall'])} ({num(mc['vp'])} de {num(mc['vp'] + mc['fn'])}).</li>
<li><b>AUC:</b> {dec(TF['roc_auc'])}; 0,5 sería adivinar al azar y 1 sería perfecto.</li></ul>
<p>Según el Random Forest, las variables que más pesan son: {top3}. El modelo acierta más en viajes caros ({p1(errores['accuracy %'].iloc[-1])} con tarifa mayor a $40),
pero ahí casi todos son clase 0 (solo el {p1(errores['% clase 1 real'].iloc[-1])} es clase 1), así que es más fácil.</p>
{tabla(errores.rename_axis('Tarifa'), {'viajes': num, '% clase 1 real': p1, 'accuracy %': p1})}

<h3>¿Por qué no se llega a un acierto más alto?</h3>
<p>Viajes con la misma relación total / tarifa terminan en clases distintas:</p>
{tabla(ratio.set_index('total / tarifa'), {'viajes': num, '% clase 1': p1})}
<p>Si solo se conociera esa relación, el mejor acierto posible sería {pct(R['acc_max_solo_ratio'])}. Un ejemplo concreto: {num(G['viajes'])} viajes
entre semana, de 6:00 a 8:59 p. m., dentro de Manhattan, con tarifa de $10 a $12 y recargo por congestión. Son viajes muy parecidos,
pero el {p1(G['pct_clase1'])} dejó propina generosa y el {p1(100 - G['pct_clase1'])} no. Esa diferencia depende de la persona y no está en los datos.</p>
<p>Tampoco ayudan más datos. La curva de aprendizaje muestra que, a partir de unos {num(c_ini['filas'])} viajes, el acierto casi no sube:</p>
{img('03_curva_aprendizaje.png', '70%')}

<h2>8. Qué aprendimos de las propinas</h2>
<p>La propina mediana es el {p1(R['mediana_pct_total'])} del total del viaje en casi todos los grupos. Aun así hay diferencias:</p>
<ul>
<li><b>Destino aeropuerto:</b> el {p1(aero['% generosa'])} deja propina generosa (contra {p1(otro['% generosa'])} del resto), aunque la propina
mediana sobre el total es la misma ({p1(aero['propina mediana % del total'])}).</li>
<li><b>Fines de semana:</b> entre {p1(finde.min())} y {p1(finde.max())} de propinas generosas, contra {p1(semana.min())}–{p1(semana.max())} entre semana.</li>
<li><b>Tráfico:</b> en viajes a menos de 5 mph, el {p1(lento['% generosa'])} deja propina generosa y el {p1(lento['% sin propina'])} no deja nada;
entre 10 y 15 mph es {p1(medio['% generosa'])} y {p1(medio['% sin propina'])}.</li>
<li><b>Quién no deja propina:</b> el {p1(manh['% sin propina'])} de los viajes que terminan en Manhattan contra el {p1(bronx['% sin propina'])} de los que terminan en el Bronx.</li>
</ul>
<p>En los {num(N)} viajes limpios, la propina media fue de $ {dec(R['propina_media'], 2)} y el total de propinas sumó $ {num(R['propina_total'])}.</p>

<h2>9. Limitaciones</h2>{ul(LIMITACIONES)}
<h2>10. Conclusiones</h2><ol>{"".join(f"<li>{c}</li>" for c in CONCLUSIONES)}</ol>
<p class="nota">Todas las cifras salen de los notebooks del repositorio (<code>figuras/*.csv</code> y <code>figuras/03_resultados.json</code>).</p>
</body></html>"""

from weasyprint import HTML
HTML(string=html).write_pdf(OUT / "informe.pdf")

# ---------------------------------------------------------------- diapositivas
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

# paleta de las diapositivas: verdes y blanco (el informe PDF sigue en blanco y negro)
VERDE_OSCURO, VERDE, VERDE_CLARO, MENTA = RGBColor(0x1B, 0x5E, 0x20), RGBColor(0x2E, 0x7D, 0x32), RGBColor(0xE8, 0xF5, 0xE9), RGBColor(0xA5, 0xD6, 0xA7)
BLANCO, NEGRO, GRIS = RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x1F, 0x2D, 0x27), RGBColor(0x4E, 0x6E, 0x58)

def rect(s, x, y, w, h, color):
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background()
    return r
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
VACIA = prs.slide_layouts[6]

def texto(s, x, y, w, h, lineas, tam=20, negrita=False, color=NEGRO):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame; tf.word_wrap = True
    for i, l in enumerate(lineas if isinstance(lineas, list) else [lineas]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text, p.font.size, p.font.bold, p.font.color.rgb = l, Pt(tam), negrita, color
        p.space_after = Pt(8)

def diapo(titulo, quien=None):
    s = prs.slides.add_slide(VACIA)
    rect(s, 0, 0, 13.333, 1.15, VERDE_OSCURO); rect(s, 0, 1.15, 13.333, 0.07, MENTA)
    texto(s, 0.6, 0.22, 12, 0.8, titulo, 30, True, BLANCO)
    rect(s, 0, 7.3, 13.333, 0.2, VERDE_CLARO)
    if quien: texto(s, 0.6, 6.9, 12, 0.4, f"Presenta: {quien}", 11, color=GRIS)
    return s

def ptabla(s, df, x, y, w, formatos=None, indice=True, tam=13):
    formatos = formatos or {}
    cab = ([df.index.name or ""] if indice else []) + list(df.columns)
    t = s.shapes.add_table(len(df) + 1, len(cab), Inches(x), Inches(y), Inches(w), Inches(0.4 * (len(df) + 1))).table
    filas = [cab] + [([str(i)] if indice else []) + [formatos.get(c, str)(r[c]) for c in df.columns] for i, r in df.iterrows()]
    if indice and len(cab) > 2:   # primera columna (nombres) más ancha
        t.columns[0].width = Inches(w * 0.4)
        for j in range(1, len(cab)): t.columns[j].width = Inches(w * 0.6 / (len(cab) - 1))
    for i, f in enumerate(filas):
        for j, v in enumerate(f):
            c = t.cell(i, j); c.text = str(v); c.fill.solid()
            c.fill.fore_color.rgb = VERDE if i == 0 else (VERDE_CLARO if i % 2 == 0 else BLANCO)
            for p in c.text_frame.paragraphs:
                p.font.size, p.font.color.rgb, p.font.bold = Pt(tam), BLANCO if i == 0 else NEGRO, i == 0

def pimg(s, nombre, x, y, w=None, h=None):
    s.shapes.add_picture(str(bn(nombre)), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)

s = prs.slides.add_slide(VACIA)
rect(s, 0, 0, 13.333, 7.5, VERDE_OSCURO); rect(s, 0.8, 3.45, 2.5, 0.08, MENTA)
texto(s, 0.8, 2.0, 11.7, 1.5, "¿Deja el pasajero una propina generosa?", 40, True, BLANCO)
texto(s, 0.8, 3.7, 11.7, 1, "Parcial de Aprendizaje de Máquinas · Taxis verdes de Nueva York, enero–marzo 2026", 20, color=MENTA)
texto(s, 0.8, 4.7, 11.7, 1, " · ".join(INTEGRANTES), 18, color=BLANCO)

s = diapo("La pregunta", INTEGRANTES[0])
texto(s, 0.6, 1.5, 12, 1, "Para cada viaje pagado con tarjeta: ¿la propina fue al menos el 25 % de la tarifa?", 24, True, VERDE_OSCURO)
texto(s, 0.6, 2.5, 6, 3, [f"Clase 1 (sí): {p1(R['pct_clase1'])} de los viajes",
                          f"Clase 0 (no): {p1(100 - R['pct_clase1'])}",
                          f"Propina mediana: {p1(R['mediana_pct_tarifa'])} de la tarifa",
                          "Ejemplo: tarifa $10 → generosa desde $2,50"], 20)
ptabla(s, umbrales.set_index("corte"), 7.2, 2.5, 5.4, {"% clase 1": p1, "% clase 0": p1}, tam=14)
texto(s, 7.2, 5.2, 5.4, 1, "El 25 % es el corte que deja grupos de tamaño parecido.", 14, color=GRIS)

s = diapo("Los datos", INTEGRANTES[0])
texto(s, 0.6, 1.5, 5.6, 4.5, [f"{num(crudo)} viajes en 3 meses", "Datos oficiales de la NYC TLC",
                              "Solo pagos con tarjeta: en efectivo la propina no se registra",
                              f"Tras la limpieza: {num(N)} viajes"], 20)
ptabla(s, pagos.set_index("tipo de pago")[["viajes", "% con propina registrada"]], 6.5, 1.6, 6.2,
       {"viajes": num, "% con propina registrada": p1}, tam=14)

s = diapo("Limpieza", INTEGRANTES[0])
ptabla(s, t_limpieza, 0.6, 1.5, 12.1, {"Filas": num, "Eliminadas": num}, tam=13)

s = diapo("Preparación de los datos", INTEGRANTES[1])
pimg(s, "02_histogramas_log.png", 0.6, 1.4, w=7.6)
ptabla(s, skew.rename_axis("Variable"), 8.5, 1.6, 4.3, {"skew original": lambda x: dec(x, 2), "skew con log1p": lambda x: dec(x, 2)}, tam=13)
texto(s, 8.5, 3.6, 4.3, 3, [f"Logaritmo en distancia, tarifa y duración", "Variables de hora, día y lugar",
                            f"{R['variables_base']} variables en total", "Sin propina ni total cobrado (fuga de datos)"], 15)

s = diapo("Primer modelo: 12 variables", INTEGRANTES[2])
ptabla(s, t_base, 0.6, 1.5, 12.1, {c: f3 for c in t_base.columns}, tam=14)
texto(s, 0.6, 4.4, 12, 2.4, [f"División: {num(R['filas_train'])} viajes para entrenar (75 %) y {num(R['filas_test'])} para la prueba (25 %)",
                             f"Random Forest sin límite: {pct(sinlim['accuracy entrenamiento'])} en entrenamiento y {pct(sinlim['accuracy'])} en validación → sobreajuste",
                             f"Mejor modelo base en la prueba: {pct(TB['accuracy'])} de acierto"], 17)

s = diapo("Lo que encontramos: el 20 % del total", INTEGRANTES[2])
ptabla(s, botones.set_index("propina / total"), 0.6, 1.5, 5, {"% de viajes": p1}, tam=15)
texto(s, 6.1, 1.5, 6.6, 5, [f"El {p1(boton20)} de los pasajeros deja el 20 % del total (tarifa + recargos, redondeado)",
                            "Nuestro 25 % se mide sobre la tarifa: el mismo 20 % pasa o no el corte según los recargos",
                            f"Agregamos {R['variables_final'] - R['variables_base']} variables, entre ellas total / tarifa"], 19)

s = diapo("Segundo modelo: 25 variables, 8 algoritmos", INTEGRANTES[2])
ptabla(s, t_comp, 0.6, 1.4, 12.1, {c: f3 for c in t_comp.columns}, tam=13)
texto(s, 0.6, 5.3, 12, 1.5, [f"Los 4 mejores, entre {pct(comparacion['accuracy'].nlargest(4).min())} y {pct(acc_max)}: casi iguales",
                             f"Elegido: {MEJOR} (mayor F1 por un margen mínimo, sin sobreajuste)"], 16)

s = diapo("Resultado final en la prueba", INTEGRANTES[2])
pimg(s, "03_matriz_confusion_roc.png", 0.4, 1.4, w=8.2)
texto(s, 8.9, 1.5, 4, 5, [f"Acierto: {pct(TF['accuracy'])}", f"Modelo que siempre dice «no»: {pct(DUMMY)}",
                          f"Primer modelo: {pct(TB['accuracy'])}", f"Precisión: {pct(TF['precision'])}",
                          f"Recall: {pct(TF['recall'])}", f"AUC: {dec(TF['roc_auc'])}"], 19)

s = diapo(f"¿Por qué no más de ~{round(100 * TF['accuracy'])} %?", INTEGRANTES[2])
ptabla(s, ratio.set_index("total / tarifa"), 0.6, 1.5, 5.6, {"viajes": num, "% clase 1": p1}, tam=14)
texto(s, 6.6, 1.5, 6.1, 5, [f"{num(G['viajes'])} viajes muy parecidos (Manhattan, 6:00–8:59 p. m., tarifa $10–12):",
                            f"el {p1(G['pct_clase1'])} deja propina generosa y el {p1(100 - G['pct_clase1'])} no",
                            "La diferencia la decide la persona y no está en los datos",
                            f"Solo con total / tarifa, el máximo sería {pct(R['acc_max_solo_ratio'])}"], 18)

s = diapo("¿Y con más datos?", INTEGRANTES[2])
pimg(s, "03_curva_aprendizaje.png", 0.6, 1.5, h=4.6)
texto(s, 8.8, 1.8, 4, 4, [f"{num(c_ini['filas'])} filas → {pct(c_ini['accuracy validación'])}",
                          f"{num(c_fin['filas'])} filas → {pct(c_fin['accuracy validación'])}",
                          "Más datos casi no ayudan: el límite está en la información, no en la cantidad"], 18)

s = diapo("Qué aprendimos de las propinas", "Todos")
texto(s, 0.6, 1.5, 12, 5, [
    f"Propina mediana: {p1(R['mediana_pct_total'])} del total en casi todos los grupos",
    f"Destino aeropuerto: {p1(aero['% generosa'])} generosas (resto: {p1(otro['% generosa'])}), pero el mismo {p1(aero['propina mediana % del total'])} del total",
    f"Fin de semana: {p1(finde.min())}–{p1(finde.max())} generosas; entre semana: {p1(semana.min())}–{p1(semana.max())}",
    f"Tráfico lento (< 5 mph): {p1(lento['% sin propina'])} no deja propina; entre 10 y 15 mph: {p1(medio['% sin propina'])}",
    f"Sin propina: {p1(manh['% sin propina'])} si el destino es Manhattan, {p1(bronx['% sin propina'])} si es el Bronx"], 19)

s = diapo("Limitaciones", "Todos")
texto(s, 0.6, 1.5, 12, 5, LIMITACIONES, 18)

s = diapo("Conclusiones", "Todos")
texto(s, 0.6, 1.5, 12, 5.4, CONCLUSIONES, 17)

prs.save(OUT / "presentacion.pptx")
print("Generados:", OUT / "informe.pdf", OUT / "presentacion.pptx")
