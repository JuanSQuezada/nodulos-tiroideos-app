"""Landing y clasificador de la tesis: nódulos tiroideos en ecografía (TN5000)."""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from core import inference as inf

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
R = json.loads((ASSETS / "results.json").read_text(encoding="utf-8"))
ORDER = ["resnet50", "resnet101", "resnet152", "efficientnetv2s"]
LABELS = {a: inf.ARCHS[a]["label"] for a in ORDER}
COLORS = {"ResNet50": "#1f77b4", "ResNet101": "#ff7f0e",
          "ResNet152": "#2ca02c", "EfficientNetV2-S": "#d62728"}

st.set_page_config(page_title="Nódulos tiroideos · Deep learning", page_icon="🩺",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown((ASSETS / "style.css").read_text(encoding="utf-8").join(["<style>", "</style>"]),
            unsafe_allow_html=True)


def table(key):
    rows = R[key]
    return pd.DataFrame(rows[1:], columns=rows[0])


def point(s):
    return float(str(s).split(" ")[0])


def ci(s):
    a, b = str(s).split("(")[1].rstrip(")").split("–")
    return float(a), float(b)


T5, T6, T10 = table("T5"), table("T6"), table("T10")
met = T6.set_index("Métrica")


# =================================================================== HERO
st.markdown("""
<section class="hero">
  <div class="hero-kicker">ESPOCH · Ingeniería en Tecnologías de la Información · Proyecto DIPI-086 OPTIMUS-THY</div>
  <h1>Clasificación de nódulos tiroideos en ecografía con <span>deep learning</span></h1>
  <p class="hero-sub">Comparación experimental de ResNet50, ResNet101, ResNet152 y EfficientNetV2-S,
  entrenadas con el mismo protocolo sobre 5,000 ecografías del conjunto TN5000 con diagnóstico confirmado por biopsia por aspiración con aguja fina.</p>
  <div class="hero-cta">
    <a class="btn primary" href="#clasificador">Probar el clasificador ↓</a>
    <a class="btn ghost" href="#resultados">Ver resultados</a>
  </div>
</section>
""", unsafe_allow_html=True)

best_acc = met.loc["Accuracy"].map(point)
best_auc = met.loc["AUC-ROC"].map(point)
st.markdown(f"""
<div class="stats">
  <div class="stat"><b>5,000</b><span>ecografías anotadas (TN5000)</span></div>
  <div class="stat"><b>4</b><span>arquitecturas CNN comparadas</span></div>
  <div class="stat"><b>{best_auc.max():.3f}</b><span>AUC-ROC más alto en prueba ({best_auc.idxmax()})</span></div>
  <div class="stat"><b>{best_acc.max():.1%}</b><span>accuracy más alta en prueba ({best_acc.idxmax()})</span></div>
  <div class="stat"><b>4 / 4</b><span>modelos cumplen el criterio de éxito (&gt; 85 % y AUC &gt; 0.85)</span></div>
</div>
""", unsafe_allow_html=True)

# =================================================================== CONTEXTO
st.markdown('<h2 class="sec">¿Por qué este trabajo?</h2>', unsafe_allow_html=True)
c1, c2 = st.columns([1.15, 1], gap="large")
with c1:
    st.markdown("""
<div class="card prose">
<p>La ecografía es el primer examen para estudiar un nódulo tiroideo, pero su lectura depende de la experiencia de quien la
realiza y muchas biopsias terminan siendo benignas. Las redes neuronales convolucionales pueden aprender patrones de la
imagen que ayuden a decidir qué nódulos necesitan más estudio.</p>
<p>La pregunta de esta tesis no es solo si una red funciona, sino <b>cuál arquitectura conviene</b>: se entrenaron cuatro
modelos con <b>los mismos datos, el mismo recorte, la misma cabeza y el mismo protocolo</b>, y se compararon con pruebas
estadísticas, costo computacional e interpretabilidad (Grad-CAM).</p>
</div>""", unsafe_allow_html=True)
with c2:
    t1 = table("T1")
    t1 = t1[t1["Conjunto"] != "Total"]
    d = pd.concat([
        pd.DataFrame({"Conjunto": t1["Conjunto"], "Clase": "Maligno",
                      "Recortes": t1["Malignos"].str.replace(",", "").astype(int)}),
        pd.DataFrame({"Conjunto": t1["Conjunto"], "Clase": "Benigno",
                      "Recortes": t1["Benignos"].str.replace(",", "").astype(int)})])
    ch = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Conjunto:N", sort=["Entrenamiento", "Validación", "Prueba"], title=None),
        x=alt.X("Recortes:Q", stack=True, title="Recortes de nódulos"),
        color=alt.Color("Clase:N", scale=alt.Scale(domain=["Maligno", "Benigno"],
                                                   range=["#b4475e", "#3b8ea5"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Conjunto", "Clase", "Recortes"]).properties(height=190,
        title="Partición oficial de TN5000 (70 / 10 / 20)")
    st.altair_chart(ch, width="stretch")
    st.caption("TN5000 (Zhang et al. 2025): 3,574 nódulos malignos y 1,426 benignos; un nódulo por imagen, "
               "con caja delimitadora en formato PASCAL VOC.")

# =================================================================== MÉTODO
st.markdown('<h2 class="sec">Cómo se procesa cada ecografía</h2>', unsafe_allow_html=True)
steps = [("1", "Caja del nódulo", "Se toma la caja delimitadora anotada (PASCAL VOC)."),
         ("2", "Margen del 10 %", "Se amplía sobre el lado mayor para incluir el borde y el tejido vecino."),
         ("3", "Recorte cuadrado", "Mismo centro; si sale de la imagen se rellena con negro."),
         ("4", "224 × 224 px", "Entrada común a las cuatro redes."),
         ("5", "CNN + Grad-CAM", "Probabilidad de malignidad y mapa de las zonas que pesaron en la decisión.")]
st.markdown('<div class="steps">' + "".join(
    f'<div class="step"><div class="num">{n}</div><b>{t}</b><span>{s}</span></div>' for n, t, s in steps)
    + "</div>", unsafe_allow_html=True)
st.markdown("""
<div class="card prose small">
<b>Protocolo común.</b> Pesos iniciales de ImageNet · cabeza GAP → Dense 256 (ReLU) → Dropout 0.5 → sigmoide ·
Adam con decaimiento de pesos 1e-4 · fase 1 con el backbone congelado (15 épocas, LR 1e-3) · fase 2 con ajuste fino completo
(LR elegida en validación entre 1e-4, 5e-5 y 1e-5; hasta 200 épocas con Early Stopping) · pesos de clase para el desbalance ·
aumento de datos: volteo horizontal, rotación ±15°, zoom, brillo y contraste ±10 %.
</div>""", unsafe_allow_html=True)

# =================================================================== MODELOS
st.markdown('<h2 class="sec">Las cuatro arquitecturas</h2>', unsafe_allow_html=True)
desc = {"ResNet50": "Red residual de 50 capas (He et al. 2016). La más rápida de las ResNet.",
        "ResNet101": "Misma familia residual con 101 capas: más profundidad y más parámetros.",
        "ResNet152": "La ResNet más profunda del estudio, con 152 capas.",
        "EfficientNetV2-S": "Bloques Fused-MBConv y MBConv (Tan y Le 2021). La más liviana."}
cols = st.columns(4, gap="medium")
for col, (_, r) in zip(cols, T5.iterrows()):
    name = r["Modelo"]
    col.markdown(f"""
<div class="model" style="--c:{COLORS[name]}">
  <div class="mname">{name}</div>
  <p>{desc[name]}</p>
  <div class="kv"><span>Parámetros</span><b>{r['Parámetros (millones)']} M</b></div>
  <div class="kv"><span>Accuracy (prueba)</span><b>{point(met.loc['Accuracy', name]):.3f}</b></div>
  <div class="kv"><span>AUC-ROC (prueba)</span><b>{point(met.loc['AUC-ROC', name]):.3f}</b></div>
  <div class="kv"><span>Inferencia (GPU L4)</span><b>{r['Inferencia (ms por imagen, L4)'].split(' ')[0]} ms</b></div>
  <div class="kv"><span>Entrenamiento</span><b>{r['Entrenamiento (horas)']} h</b></div>
</div>""", unsafe_allow_html=True)

# =================================================================== RESULTADOS
st.markdown('<h2 class="sec" id="resultados">Resultados en el conjunto de prueba (n = 1,000)</h2>',
            unsafe_allow_html=True)
opts = ["Accuracy", "AUC-ROC", "Sensibilidad", "Especificidad", "VPP", "VPN", "F1 macro", "mAP"]
sel = st.multiselect("Métricas", opts, default=["Accuracy", "AUC-ROC", "Sensibilidad", "Especificidad"])
rows = []
for m in sel:
    for name in COLORS:
        lo, hi = ci(met.loc[m, name])
        rows.append({"Métrica": m, "Modelo": name, "Valor": point(met.loc[m, name]), "lo": lo, "hi": hi})
if rows:
    d = pd.DataFrame(rows)
    base = alt.Chart(d).encode(
        x=alt.X("Modelo:N", title=None, axis=alt.Axis(labels=False, ticks=False), sort=list(COLORS)),
        color=alt.Color("Modelo:N", scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                        legend=alt.Legend(orient="bottom", title=None)))
    yscale = alt.Scale(domain=[0.6, 1.0], clamp=True)
    err = base.mark_rule(strokeWidth=3, opacity=0.55).encode(
        y=alt.Y("lo:Q", scale=yscale, title=None), y2="hi:Q")
    pts = base.mark_circle(size=110, opacity=1).encode(
        y=alt.Y("Valor:Q", scale=yscale, title=None),
        tooltip=["Modelo", "Métrica", alt.Tooltip("Valor:Q", format=".3f"),
                 alt.Tooltip("lo:Q", title="IC 95 % inf.", format=".3f"),
                 alt.Tooltip("hi:Q", title="IC 95 % sup.", format=".3f")])
    ch = alt.layer(err, pts, data=d).properties(width=190, height=260).facet(
        column=alt.Column("Métrica:N", sort=sel, title=None,
                          header=alt.Header(labelFontWeight="bold", labelFontSize=13)))
    st.altair_chart(ch, width="content")
    st.caption("Puntos: valor puntual con umbral 0.5; líneas: intervalo de confianza del 95 % por bootstrap "
               "(2,000 remuestreos). Clase positiva: maligna. El eje vertical empieza en 0.6.")

st.markdown("""
<div class="callout">
<b>Lectura principal.</b> ResNet50 obtuvo los valores puntuales más altos de accuracy (0.886) y AUC-ROC (0.936),
pero las pruebas de DeLong y McNemar con corrección de Holm <b>no encontraron diferencias significativas</b> entre ninguna
pareja de modelos. Con 1,000 imágenes de prueba no hay evidencia de que una arquitectura clasifique mejor que otra;
la elección práctica se apoya en el costo: ResNet50 es la más rápida y EfficientNetV2-S la más liviana.
</div>""", unsafe_allow_html=True)

tab_t, tab_c, tab_s, tab_u = st.tabs(["Tabla completa", "Curvas ROC y PR", "Comparación estadística",
                                       "Umbral clínico"])
with tab_t:
    st.dataframe(T6, hide_index=True, width="stretch")
with tab_c:
    a, b = st.columns(2)
    a.image(str(ASSETS / "roc_prueba.png"), caption="Curvas ROC", width="stretch")
    b.image(str(ASSETS / "pr_prueba.png"), caption="Curvas de precisión-recall", width="stretch")
with tab_s:
    st.dataframe(table("T8"), hide_index=True, width="stretch")
    st.caption("DeLong compara AUC; McNemar compara aciertos con umbral 0.5 (b y c: casos acertados solo por uno "
               "de los dos modelos). Nivel de significancia 0.05 con corrección de Holm.")
with tab_u:
    st.dataframe(table("T7"), hide_index=True, width="stretch")
    st.caption("Umbral elegido en validación para una sensibilidad de al menos 95 %. En prueba la sensibilidad bajó "
               "a 0.881–0.919: ningún modelo sostuvo el 95 %, por lo que el umbral necesita calibrarse con más datos.")

# =================================================================== GRAD-CAM
st.markdown('<h2 class="sec">¿Dónde miran los modelos? Grad-CAM</h2>', unsafe_allow_html=True)
g1, g2 = st.columns([1.6, 1], gap="large")
with g1:
    st.image(str(ASSETS / "gradcam_casos.jpg"), width="stretch",
             caption="Ocho casos de prueba (2 VP, 2 VN, 2 FN, 2 FP) en los cuatro modelos. "
                     "El recuadro verde es la caja del nódulo.")
with g2:
    t9 = table("T9")
    st.markdown('<div class="card prose small">', unsafe_allow_html=True)
    for _, r in t9.iterrows():
        n_eval = int(r["Casos evaluables"].split(" ")[0])
        st.markdown(f"**{r['Modelo']}**: atención en el nódulo en {r['Atención en el nódulo']} de {n_eval} casos; "
                    f"en marcas de medición en {r['Atención en marcas de medición']}.")
        st.progress(float(r["Fracción media de activación en la caja"]),
                    text=f"Fracción media de activación dentro de la caja: {r['Fracción media de activación en la caja']}")
    st.markdown("""EfficientNetV2-S fue el modelo con la atención más centrada en el nódulo. Las ResNet se fijaron con
frecuencia en las <b>marcas de medición (calipers)</b> que deja el ecografista, un atajo que puede no generalizar a
imágenes sin marcas.</div>""", unsafe_allow_html=True)

# =================================================================== CLASIFICADOR
st.markdown('<h2 class="sec" id="clasificador">Clasificador</h2>', unsafe_allow_html=True)
st.markdown("""<div class="warn">Prototipo de investigación. <b>No es un dispositivo médico</b> ni sustituye la valoración
clínica, la clasificación TI-RADS ni la punción. Las imágenes que subas se procesan en memoria y no se guardan.</div>""",
            unsafe_allow_html=True)

arch = st.radio("Modelo", ORDER, format_func=lambda a: LABELS[a], horizontal=True, index=0)


def _hf_token():
    import os
    try:
        return st.secrets.get("HF_TOKEN") or os.environ.get("HF_TOKEN")
    except Exception:  # noqa: BLE001  (sin secrets.toml)
        return os.environ.get("HF_TOKEN")


@st.cache_resource(show_spinner="Cargando el modelo (la primera vez tarda unos segundos)…", max_entries=1)
def get_model(a):
    import gc
    gc.collect()
    return inf.load_model(a, token=_hf_token())


def show_single(img, box_xyxy):
    try:
        xmin, ymin, xmax, ymax = inf.validate_box(img, *box_xyxy)
    except ValueError as e:
        st.error(str(e)); return
    crop, box = inf.crop_roi(img, xmin, ymin, xmax, ymax)
    model = get_model(arch)
    with st.spinner("Clasificando y calculando Grad-CAM…"):
        p, cam = inf.predict_with_cam(model, arch, crop)
    malign = p >= inf.THRESHOLD
    conf = p if malign else 1 - p
    cls = "Maligno" if malign else "Benigno"
    a, b, c = st.columns([1, 1, 1.1], gap="medium")
    a.image(inf.draw_box(crop, box), caption="Recorte de entrada (224 × 224) y caja del nódulo",
            width="stretch")
    b.image(inf.draw_box(inf.overlay(crop, cam), box), caption="Grad-CAM de la clase predicha",
            width="stretch")
    with c:
        st.markdown(f"""
<div class="result {'mal' if malign else 'ben'}">
  <div class="rlab">Predicción de {LABELS[arch]}</div>
  <div class="rcls">{cls}</div>
  <div class="rprob">Probabilidad de malignidad: <b>{p:.3f}</b></div>
  <div class="rbar"><div style="width:{p * 100:.1f}%"></div><i style="left:50%"></i></div>
  <div class="rnote">Umbral 0.5 · confianza en la clase predicha {conf:.1%}</div>
  <div class="rnote">Activación dentro de la caja: {inf.share_inside_box(cam, box):.0%}</div>
</div>""", unsafe_allow_html=True)


tab0, tab1, tab2, tab3 = st.tabs(["Probar con un ejemplo", "① Dibujar el recuadro", "② Escribir coordenadas",
                                  "③ Lote con anotaciones"])

with tab0:
    exdir = ASSETS / "ejemplos"
    ex_csv = exdir / "anotaciones_ejemplo.csv"
    if ex_csv.exists():
        ex_df = pd.read_csv(ex_csv, dtype={"filename": str})
        ex_df["etiqueta"] = ex_df["label"].map({0: "benigno", 1: "maligno"})
        opts = {f"{r.filename} · diagnóstico real: {r.etiqueta}": r for r in ex_df.itertuples()}
        st.caption("Cuatro ecografías del conjunto de prueba de TN5000 con la caja del nódulo anotada en el conjunto de datos.")
        sel = st.selectbox("Ejemplo", list(opts), key="ex_sel")
        r = opts[sel]
        img0 = inf.read_image((exdir / r.filename).read_bytes())
        st.image(inf.draw_box(img0, (r.xmin, r.ymin, r.xmax, r.ymax), thick=3),
                 caption="Ecografía y caja anotada", width=min(img0.shape[1], 520))
        if st.button("Clasificar", type="primary", key="b0"):
            show_single(img0, (r.xmin, r.ymin, r.xmax, r.ymax))


with tab1:
    up = st.file_uploader("Ecografía (JPG o PNG)", type=["jpg", "jpeg", "png"], key="u1")
    if up is not None:
        from streamlit_cropper import st_cropper
        img = inf.read_image(up.getvalue())
        st.caption("Arrastra y ajusta el recuadro verde alrededor del nódulo; luego pulsa **Clasificar**.")
        pil = Image.fromarray(img)
        box = st_cropper(pil, realtime_update=True, box_color="#00C853", aspect_ratio=None,
                         return_type="box", key="crop1")
        if st.button("Clasificar", type="primary", key="b1"):
            l, t, w, h = box["left"], box["top"], box["width"], box["height"]
            show_single(img, (l, t, l + w, t + h))

with tab2:
    up2 = st.file_uploader("Ecografía (JPG o PNG)", type=["jpg", "jpeg", "png"], key="u2")
    if up2 is not None:
        img2 = inf.read_image(up2.getvalue())
        H, W = img2.shape[:2]
        st.caption(f"Tamaño de la imagen: {W} × {H} px. Coordenadas en píxeles de la imagen original.")
        q = st.columns(4)
        xmin = q[0].number_input("xmin", 0, W - 1, W // 4)
        ymin = q[1].number_input("ymin", 0, H - 1, H // 4)
        xmax = q[2].number_input("xmax", 1, W, 3 * W // 4)
        ymax = q[3].number_input("ymax", 1, H, 3 * H // 4)
        st.image(inf.draw_box(img2, (xmin, ymin, xmax, ymax), thick=3), caption="Caja indicada",
                 width=min(W, 520))
        if st.button("Clasificar", type="primary", key="b2"):
            show_single(img2, (xmin, ymin, xmax, ymax))

with tab3:
    st.markdown("""Sube varias ecografías y sus anotaciones: <b>XML PASCAL VOC</b> (uno por imagen, como TN5000) o un
<b>CSV</b> con las columnas <code>filename, xmin, ymin, xmax, ymax</code> y, si las tienes, <code>label</code>
(0 o benigno, 1 o maligno). Si hay etiquetas, se calculan las métricas sobre tus datos (validación externa).""",
                unsafe_allow_html=True)
    ims = st.file_uploader("Imágenes", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="u3")
    anns = st.file_uploader("Anotaciones (XML o CSV)", type=["xml", "csv"], accept_multiple_files=True, key="a3")
    if ims and anns and st.button("Clasificar el lote", type="primary", key="b3"):
        recs, errs = [], []
        for f in anns:
            try:
                rows = inf.parse_csv(f.getvalue()) if f.name.lower().endswith(".csv") else inf.parse_voc(f.getvalue())
                if not f.name.lower().endswith(".csv"):
                    for r in rows:
                        r["filename"] = r["filename"] or f.name
                        r["_xml"] = inf.stem(f.name)
                recs += rows
            except Exception as e:  # noqa: BLE001
                errs.append(f"{f.name}: {e}")
        by_stem = {inf.stem(f.name): f for f in ims}
        crops, meta = [], []
        for r in recs:
            f = by_stem.get(inf.stem(r["filename"])) or by_stem.get(r.get("_xml", ""))
            if f is None:
                errs.append(f"Sin imagen para la anotación de {r['filename']}"); continue
            try:
                img = inf.read_image(f.getvalue())
                xyxy = inf.validate_box(img, r["xmin"], r["ymin"], r["xmax"], r["ymax"])
                crop, _ = inf.crop_roi(img, *xyxy)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{f.name}: {e}"); continue
            crops.append(crop)
            meta.append({"imagen": f.name, "nódulo": r["object_idx"], "etiqueta": r["label"]})
        if errs:
            with st.expander(f"{len(errs)} avisos"):
                st.write("\n".join(f"- {e}" for e in errs))
        if crops:
            with st.spinner(f"Clasificando {len(crops)} nódulos con {LABELS[arch]}…"):
                p = inf.predict_batch(get_model(arch), np.stack(crops))
            out = pd.DataFrame(meta)
            out["prob_malignidad"] = p.round(4)
            out["predicción"] = np.where(p >= inf.THRESHOLD, "Maligno", "Benigno")
            labeled = out["etiqueta"].notna()
            if labeled.any():
                out["etiqueta"] = out["etiqueta"].map({0: "Benigno", 1: "Maligno", 0.0: "Benigno", 1.0: "Maligno"})
                y = (out.loc[labeled, "etiqueta"] == "Maligno").astype(int).values
                m = inf.metrics(y, p[labeled.values])
                st.markdown(f"**Métricas sobre {m['n']} nódulos etiquetados** (umbral 0.5)")
                keys = [k for k in ["Accuracy", "AUC-ROC", "Sensibilidad", "Especificidad", "VPP", "VPN",
                                    "F1 maligno", "AP maligno"] if k in m]
                mc = st.columns(len(keys))
                for c, k in zip(mc, keys):
                    c.metric(k, "—" if np.isnan(m[k]) else f"{m[k]:.3f}")
                st.caption(f"VP {m['VP']} · VN {m['VN']} · FP {m['FP']} · FN {m['FN']}")
                if "AUC-ROC" not in m:
                    st.caption("El AUC necesita casos de ambas clases.")
            st.dataframe(out, hide_index=True, width="stretch")
            st.download_button("Descargar resultados (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name=f"predicciones_{arch}.csv", mime="text/csv")
            show = st.columns(min(len(crops), 6))
            for c, cr, (_, r) in zip(show, crops, out.iterrows()):
                c.image(cr, caption=f"{r['imagen']} · p={r['prob_malignidad']:.2f}", width="stretch")

    ex = ASSETS / "ejemplos"
    if ex.exists() and any(ex.iterdir()):
        with st.expander("¿No tienes imágenes? Descarga ejemplos del conjunto de prueba de TN5000"):
            for fp in sorted(ex.iterdir()):
                st.download_button(fp.name, fp.read_bytes(), file_name=fp.name, key=f"ex_{fp.name}")

# =================================================================== PIE
st.markdown("""
<footer>
  <div><b>Trabajo de titulación</b> · Juan Quezada · Escuela Superior Politécnica de Chimborazo (ESPOCH), 2026<br>
  Director: Ing. Isaac David Torres Paredes · Asesor técnico: Ing. Ramiro Isa · Proyecto de investigación DIPI-086 OPTIMUS-THY</div>
  <div class="muted">Datos: TN5000 (Zhang et al. 2025). Arquitecturas: He et al. (2016), Tan y Le (2021). Grad-CAM: Selvaraju et al. (2017).
  Entrenamiento en Google Colab (NVIDIA T4 y L4) con TensorFlow/Keras.</div>
</footer>
""", unsafe_allow_html=True)
