"""
Build the report (memoria) of the practical as a PDF.

Reads the experiment results in results/, computes the final ensemble,
draws every chart and writes memoria/memoria.html and memoria/memoria.pdf
(printed with headless Chrome or Edge).

Run from the project folder after `python experiments.py all`:
    python memoria/build_memoria.py
"""

import datetime
import html
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import figures as F  # noqa: E402
from app.inference import build_model  # noqa: E402

HERE = os.path.join(ROOT, "memoria")
MODELS = os.path.join(ROOT, "results", "models")
AUTHOR = "mustafasm99"
CNN_SEEDS = (42, 7, 2024)


def pct(x, digits=2):
    """Error rate (fraction) as a Spanish percentage string."""
    return f"{100 * x:.{digits}f}".replace(".", ",") + " %"


def num(x, digits=0):
    s = f"{x:,.{digits}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def esc(text):
    return html.escape(str(text))


def load_mnist_arrays():
    path = os.path.expanduser("~/.keras/datasets/mnist.npz")
    with np.load(path) as d:
        return d["x_train"], d["y_train"], d["x_test"], d["y_test"]


def train_probabilities(name, x_train):
    """Training-set probabilities of a saved final model (cached)."""
    cache = os.path.join(MODELS, f"{name}_train_proba.npy")
    if not os.path.exists(cache):
        model = build_model(os.path.join(MODELS, f"{name}.npz"))
        inputs = (x_train.reshape(-1, 784).T / 255.0).astype(np.float32)
        np.save(cache, model.predict_proba(inputs, 1000).astype(np.float32))
    return np.load(cache)


def optimizer_text(config):
    kind, lr, momentum = config["optimizer"]
    lr_s = str(lr).replace(".", ",")
    if kind == "adam":
        text = f"Adam (η₀ = {lr_s}, β₁ = 0,9, β₂ = 0,999)"
    elif momentum:
        text = f"SGD con momento {str(momentum).replace('.', ',')} (η₀ = {lr_s})"
    else:
        text = f"SGD sin momento (η = {lr_s})"
    if config["schedule"] == "cosine":
        text += ", decaimiento coseno"
    if config["weight_decay"]:
        text += f", L2 = {config['weight_decay']}"
    return text


def table(headers, rows, cls=""):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def figure(name, caption, width="100%"):
    return (f'<figure><img src="figures/{name}" style="width:{width}">'
            f"<figcaption>{caption}</figcaption></figure>")


def main():
    r = F.load_results()
    x_train, y_train, x_test, y_test = load_mnist_arrays()

    # ----------------------------------------------------------------- final
    cnn_names = [f"final_cnn_seed{s}" for s in CNN_SEEDS]
    test_probas = [np.load(os.path.join(MODELS, f"{n}_test_proba.npy"))
                   for n in cnn_names]
    ensemble_test = np.mean(test_probas, axis=0)
    ensemble_pred = np.argmax(ensemble_test, axis=0)
    ensemble_error = float(np.mean(ensemble_pred != y_test))
    ensemble_errors = int(np.sum(ensemble_pred != y_test))

    train_probas = [train_probabilities(n, x_train) for n in cnn_names]
    ensemble_train_pred = np.argmax(np.mean(train_probas, axis=0), axis=0)
    ensemble_train_error = float(np.mean(ensemble_train_pred != y_train))
    ensemble_time = sum(r[n]["training_time"] for n in cnn_names)

    # Ensembles of 2 models, to show how the error falls with more members
    pair_errors = []
    for i in range(3):
        for j in range(i + 1, 3):
            pred = np.argmax(test_probas[i] + test_probas[j], axis=0)
            pair_errors.append(float(np.mean(pred != y_test)))

    labels_text = "".join(str(d) for d in ensemble_pred)
    with open(os.path.join(HERE, "etiquetas_prueba.txt"), "w") as f:
        f.write(labels_text)

    cnn_test = [r[n]["eval_error"] for n in cnn_names]
    best_single = min(cnn_test)
    mlp_final = r["final_mlp"]
    cnn0 = r[cnn_names[0]]

    # --------------------------------------------------------------- figures
    F.fig_learning_rate(r)
    F.fig_optimizers(r)
    F.fig_architectures(r)
    F.fig_regularisation(r)
    F.fig_epochs_batch(r)
    F.fig_mlp_vs_cnn(r)
    F.fig_final_curves(r, [("final_mlp", "MLP 512-256")] + [
        (n, f"CNN semilla {s}") for n, s in zip(cnn_names, CNN_SEEDS)])
    F.fig_final_summary([
        ("Red simple (softmax)", 100 * r["ref_softmax"]["eval_error"]),
        ("Versión inicial (MLP 128)", 100 * r["ref_initial"]["eval_error"]),
        ("MLP 256 logísticas", 100 * r["ref_mlp_sigmoid"]["eval_error"]),
        ("MLP 512-256 final", 100 * mlp_final["eval_error"]),
        *[(f"CNN (semilla {s})", 100 * e)
          for s, e in zip(CNN_SEEDS, cnn_test)],
        ("Conjunto de 3 CNN", 100 * ensemble_error),
    ])
    matrix = F.fig_confusion(
        y_test, ensemble_pred,
        f"Conjunto de 3 CNN: los {ensemble_errors} errores de prueba")
    confidence = ensemble_test[ensemble_pred, np.arange(len(y_test))]
    F.fig_misclassified(x_test, y_test, ensemble_pred, confidence)

    shutil.copy(os.path.join(ROOT, "docs", "images", "app_upload.png"),
                os.path.join(HERE, "figures", "app.png"))

    # Most frequent confusions
    off = matrix.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off.ravel()), off.shape))[0][:4]
    confusions = ", ".join(f"{t} → {p} ({off[t, p]})" for t, p in top
                           if off[t, p])
    per_class = 100 * (1 - np.diag(matrix) / matrix.sum(axis=1))
    hardest = int(np.argmax(per_class))
    easiest = int(np.argmin(per_class))

    # ------------------------------------------------------------ the report
    def e(name, key="eval_error"):
        return pct(r[name][key])

    ref = {n: r[n] for n in ("ref_softmax", "ref_mlp_sigmoid", "ref_initial")}

    reference_rows = [
        ["Red simple: 784 → 10 softmax", "7,8 %", "5,6 %",
         e("ref_softmax"), e("ref_softmax", "train_error"),
         f"{ref['ref_softmax']['training_time']:.0f} s"],
        ["MLP: 784 → 256 logísticas → 10 softmax", "3,0 %", "0,0 %",
         e("ref_mlp_sigmoid"), e("ref_mlp_sigmoid", "train_error"),
         f"{ref['ref_mlp_sigmoid']['training_time']:.0f} s"],
        ["Versión inicial: 784 → 128 ReLU → 10 softmax, 5 épocas", "—", "—",
         e("ref_initial"), e("ref_initial", "train_error"),
         f"{ref['ref_initial']['training_time']:.0f} s"],
    ]

    final_rows = [
        ["MLP 512-256 ReLU (40 épocas)", f"{num(mlp_final['parameters'])}",
         pct(mlp_final["train_error"]), f"<b>{pct(mlp_final['eval_error'])}</b>",
         str(mlp_final["eval_errors"]),
         f"{mlp_final['training_time']:.0f} s"],
    ] + [
        [f"CNN, semilla {s}", num(r[n]["parameters"]),
         pct(r[n]["train_error"]), f"<b>{pct(r[n]['eval_error'])}</b>",
         str(r[n]["eval_errors"]), f"{r[n]['training_time']:.0f} s"]
        for n, s in zip(cnn_names, CNN_SEEDS)
    ] + [
        ["<b>Conjunto de las 3 CNN</b>", num(3 * cnn0["parameters"]),
         pct(ensemble_train_error), f"<b>{pct(ensemble_error)}</b>",
         str(ensemble_errors), f"{ensemble_time:.0f} s"],
    ]

    tuning_rows = []
    for name in ["mlp_base", "mlp_lr_0.005", "mlp_lr_0.01", "mlp_lr_0.05",
                 "mlp_lr_0.1", "mlp_opt_sgd", "mlp_opt_adam",
                 "mlp_schedule_constant", "mlp_arch_128", "mlp_arch_256",
                 "mlp_arch_512", "mlp_arch_512-256", "mlp_arch_1024-512",
                 "mlp_act_sigmoid", "mlp_no_augment", "mlp_no_augment_wd",
                 "mlp_dropout", "mlp_epochs_10", "mlp_epochs_40",
                 "mlp_batch_32", "mlp_batch_128", "mlp_combined",
                 "cnn_no_augment", "cnn_base"]:
        x = r[name]
        tuning_rows.append([
            esc(x["title"]), esc(x["topology"].replace("784 -> ", "")
                                 .replace(" -> ", " → ")),
            pct(x["train_error"]), f"<b>{pct(x['eval_error'])}</b>",
            f"{x['training_time']:.0f} s"])

    today = datetime.date.today()
    months = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
              "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
    date_text = f"{today.day} de {months[today.month - 1]} de {today.year}"

    base = r["mlp_base"]
    combined = r["mlp_combined"]
    cnn_val = r["cnn_base"]
    cnn_noaug = r["cnn_no_augment"]
    cnn_beats_mlp = next(
        (h["epoch"] for h in cnn_val["history"]
         if h["eval_error"] < combined["eval_error"]), None)

    body = f"""
<section class="cover">
  <p class="uni">Universidad de Granada<br>Máster en Ingeniería Informática</p>
  <h1>Inteligencia Computacional</h1>
  <p class="sub">Práctica de redes neuronales<br>
  <b>Reconocimiento óptico de caracteres MNIST</b></p>
  <p class="kicker">Memoria de la práctica</p>
  <div class="cover-result">
    <div><span>{pct(ensemble_error)}</span>error de prueba<br>(mejor red)</div>
    <div><span>{pct(mlp_final['eval_error'])}</span>error de prueba<br>(mejor MLP)</div>
    <div><span>{len(r)}</span>redes entrenadas<br>y evaluadas</div>
  </div>
  <p class="meta">Autor: <b>{AUTHOR}</b><br>Curso 2026-2027<br>{date_text}</p>
  <p class="meta small">Implementación propia en Python + NumPy, sin bibliotecas de
  aprendizaje automático. Código: <a href="https://github.com/mustafasm99/mnist-digit-recognition">github.com/mustafasm99/mnist-digit-recognition</a></p>
</section>

<nav class="toc">
<h2>Índice</h2>
<ol>
<li><a href="#s1">Resumen</a></li>
<li><a href="#s2">Implementación</a></li>
<li><a href="#s3">Metodología experimental</a></li>
<li><a href="#s4">Redes de referencia del enunciado</a></li>
<li><a href="#s5">Ajuste del perceptrón multicapa</a></li>
<li><a href="#s6">Red neuronal convolutiva</a></li>
<li><a href="#s7">Resultados finales sobre el conjunto de prueba</a></li>
<li><a href="#s8">Aplicación de reconocimiento de dígitos</a></li>
<li><a href="#s9">Conclusiones</a></li>
<li><a href="#a1">Anexo A. Datos del envío de resultados</a></li>
<li><a href="#a2">Anexo B. Tabla completa de experimentos</a></li>
<li><a href="#a3">Anexo C. Reproducción de los experimentos</a></li>
</ol>
</nav>

<h2 id="s1">1. Resumen</h2>

<p>En esta práctica se ha resuelto el reconocimiento de los dígitos manuscritos de
MNIST con redes neuronales artificiales <b>implementadas desde cero</b> en Python con
NumPy: capas densas y convolutivas, funciones de activación, retropropagación del
error y los optimizadores. No se ha usado ninguna biblioteca de aprendizaje
automático para definir ni para entrenar las redes.</p>

<p>Se han evaluado varios tipos de redes, de menor a mayor complejidad:</p>
<ul>
<li>las redes de referencia del enunciado: una red simple con una capa softmax y un
perceptrón multicapa (MLP) con 256 unidades logísticas;</li>
<li>perceptrones multicapa con unidades ReLU, cuyos hiperparámetros se han ajustado
con {sum(1 for x in r.values() if x['group'] == 'mlp')} experimentos sobre un conjunto
de validación;</li>
<li>una red convolutiva (CNN) y un conjunto (<i>ensemble</i>) de tres CNN.</li>
</ul>

<p>El mejor resultado es el del <b>conjunto de tres redes convolutivas</b>, con un
<b>error de {pct(ensemble_error)}</b> sobre el conjunto de prueba
({ensemble_errors} errores de 10.000). El mejor perceptrón multicapa consigue un
{pct(mlp_final['eval_error'])}.</p>

{table(["Red", "Parámetros", "Error entrenamiento", "Error prueba", "Errores", "Tiempo"], final_rows, "num")}
<p class="note">Error de entrenamiento: medido al final con las 60.000 imágenes
originales (sin distorsiones). Tiempo: entrenamiento completo en CPU (AMD Zen 3,
sin GPU).</p>

<h2 id="s2">2. Implementación</h2>

<p>Todo el código es propio salvo la descarga de MNIST. Está organizado como una
pequeña biblioteca de redes neuronales en el paquete <code>app/</code>:</p>

{table(["Módulo", "Contenido"], [
    ["<code>layers.py</code>", "Capa densa, <i>dropout</i>, y capas de cambio de forma (<code>Reshape</code>, <code>Flatten</code>)"],
    ["<code>conv_layers.py</code>", "Capa convolutiva (<code>Conv2D</code>) y de agrupamiento máximo (<code>MaxPool2D</code>)"],
    ["<code>activations.py</code>", "ReLU, sigmoide (logística), softmax y sus derivadas"],
    ["<code>losses.py</code>", "Entropía cruzada y su gradiente combinado con softmax"],
    ["<code>neural_network.py</code>", "Red secuencial: propagación hacia delante y hacia atrás, actualización, guardado"],
    ["<code>optimizer.py</code>", "SGD (con momento y regularización L2) y Adam"],
    ["<code>trainer.py</code>", "Bucle de entrenamiento por minilotes y evaluación"],
    ["<code>dataset.py</code>", "Carga de MNIST y aumento de datos"],
    ["<code>experiments.py</code>", "Definición y ejecución de todos los experimentos de esta memoria"],
    ["<code>tests/test_gradients.py</code>", "Pruebas de unidad: verificación numérica del gradiente"],
])}

<h3>2.1 Propagación hacia delante</h3>

<p>Los datos de una capa densa se representan por columnas: un minilote de <i>m</i>
ejemplos es una matriz <i>X</i> de tamaño (entradas × <i>m</i>). Cada capa calcula</p>
<p class="eq">Z = W·X + b,&nbsp;&nbsp;&nbsp; A = f(Z)</p>
<p>donde <i>W</i> es la matriz de pesos (salidas × entradas), <i>b</i> el vector de
sesgos y <i>f</i> la función de activación:</p>
<ul>
<li><b>ReLU</b>: f(z) = max(0, z), con derivada 1 si z &gt; 0 y 0 en otro caso.</li>
<li><b>Logística (sigmoide)</b>: f(z) = 1 / (1 + e<sup>−z</sup>), con derivada
f(z)·(1 − f(z)).</li>
<li><b>Softmax</b> en la capa de salida: p<sub>k</sub> = e<sup>z<sub>k</sub></sup> /
Σ<sub>j</sub> e<sup>z<sub>j</sub></sup>. Para evitar desbordamientos se resta antes
el máximo de cada columna, lo que no cambia el resultado.</li>
</ul>

<h3>2.2 Función de error y retropropagación</h3>

<p>La función de error es la <b>entropía cruzada</b> media del minilote,
J = −(1/m) Σ<sub>i</sub> Σ<sub>k</sub> y<sub>ik</sub> log p<sub>ik</sub>, con las
etiquetas codificadas <i>one-hot</i>. Al combinar softmax y entropía cruzada, el
gradiente respecto a las entradas de la capa de salida es simplemente</p>
<p class="eq">δ<sup>(L)</sup> = (P − Y) / m</p>
<p>A partir de ahí, el algoritmo de <b>retropropagación</b> recorre las capas en orden
inverso. Para una capa densa con gradiente de salida G:</p>
<p class="eq">δ = G ⊙ f′(Z),&nbsp;&nbsp; ∂J/∂W = δ·Xᵀ,&nbsp;&nbsp;
∂J/∂b = Σ<sub>columnas</sub> δ,&nbsp;&nbsp; ∂J/∂X = Wᵀ·δ</p>
<p>La primera capa con pesos no necesita calcular ∂J/∂X, así que la red se lo
salta para ahorrar tiempo.</p>

<h3>2.3 Capas convolutivas y de agrupamiento</h3>

<p>Las capas convolutivas trabajan con tensores (lote, canales, alto, ancho). Una
implementación directa con bucles sería demasiado lenta en Python, así que la
convolución se implementa con la técnica <b>im2col</b>: cada ventana k×k de la entrada
(con todos sus canales) se copia en una fila de una matriz, de modo que toda la
convolución se reduce a <b>un único producto de matrices</b>, que NumPy ejecuta con
BLAS en varios núcleos.</p>
<ul>
<li><b>Hacia delante</b>: Z = columnas · W<sub>filtros</sub>ᵀ + b, y se reordena el
resultado a (lote, filtros, alto, ancho).</li>
<li><b>Hacia atrás</b>: ∂J/∂W = δᵀ · columnas y ∂J/∂b = Σ δ. El gradiente
respecto a la entrada se calcula como δ · W<sub>filtros</sub> y se devuelve a
cada píxel de origen (<b>col2im</b>) con k² sumas vectorizadas.</li>
<li><b>Agrupamiento máximo 2×2</b>: se guarda una máscara con la posición del
máximo de cada ventana; en la retropropagación, el gradiente solo pasa a esa
posición.</li>
</ul>
<p>Con esta implementación, una época de la CNN sobre 60.000 imágenes tarda en torno a
un minuto en CPU.</p>

<h3>2.4 Optimizadores, inicialización y regularización</h3>
<ul>
<li><b>SGD por minilotes</b>: w ← w − η·∇J, con los ejemplos barajados en cada época.</li>
<li><b>SGD con momento</b>: v ← μ·v − η·∇J; w ← w + v, con μ = 0,9. Suaviza el
ruido de los minilotes y acelera la convergencia.</li>
<li><b>Adam</b>: medias móviles del gradiente y de su cuadrado (β₁ = 0,9,
β₂ = 0,999) con corrección de sesgo; cada peso tiene su propia tasa efectiva.</li>
<li><b>Decaimiento coseno</b> de la tasa de aprendizaje por época:
η<sub>e</sub> = η₀ · ½ · (1 + cos(π·e/E)), de η₀ hasta casi 0 en la última época.</li>
<li><b>Inicialización</b>: He, N(0, 2/n<sub>entradas</sub>), para capas ReLU y
convolutivas; Glorot, N(0, 1/n<sub>entradas</sub>), para capas logísticas; sesgos
a cero.</li>
<li><b>Regularización L2</b> (opcional): se suma λ·W al gradiente de los pesos.</li>
<li><b><i>Dropout</i> invertido</b>: durante el entrenamiento cada unidad se anula con
probabilidad p y las demás se escalan por 1/(1−p); en prueba no hace nada.</li>
</ul>

<h3>2.5 Aumento de datos</h3>
<p>En cada época (salvo la última) se genera una versión distorsionada nueva del 80 %
de las imágenes de entrenamiento mediante una transformación afín aleatoria:
rotación de ±15°, escala de 0,85 a 1,12, cizalla horizontal de ±0,2 y desplazamiento
de ±2 píxeles. La red ve así ejemplos distintos en cada época, lo que reduce el
sobreaprendizaje (apartado 5.4). La última época usa las imágenes originales.</p>

<h3>2.6 Verificación del gradiente</h3>
<p>Como recomienda el enunciado, el gradiente de cada capa se ha verificado
numéricamente con la diferencia centrada g<sub>i</sub>(θ) ≈ (J(θ + ε·e<sub>i</sub>) −
J(θ − ε·e<sub>i</sub>)) / 2ε, con ε = 10<sup>−5</sup> y en doble precisión. Las 16
pruebas de unidad de <code>tests/test_gradients.py</code> comprueban:</p>
<ul>
<li>cada tipo de capa por separado (densa con ReLU, sigmoide y lineal; convolutiva con
y sin relleno; agrupamiento máximo; cambios de forma; <i>dropout</i>), respecto a
todos sus pesos y a su entrada;</li>
<li>redes completas con softmax y entropía cruzada: un MLP de tres capas y una CNN con
dos capas convolutivas;</li>
<li>que SGD, SGD con momento y Adam minimizan una función cuadrática conocida.</li>
</ul>
<p>En todas, el error relativo entre el gradiente analítico y el numérico es menor que
10<sup>−6</sup>. Para comprobar que las pruebas detectan errores de verdad, se
introdujeron a propósito cuatro fallos pequeños (en el gradiente del sesgo de la
convolución, en col2im, en la derivada de la sigmoide y en el agrupamiento): las
pruebas detectaron los cuatro.</p>

<h3>2.7 Bibliotecas externas</h3>
<ul>
<li><b>NumPy 2.2</b> (<a href="https://numpy.org">numpy.org</a>): álgebra lineal. Todas
las redes se basan solo en sus operaciones con matrices.</li>
<li><b>TensorFlow / Keras 2.22</b> (<a href="https://www.tensorflow.org">tensorflow.org</a>):
<b>solo</b> para descargar MNIST (<code>tensorflow.keras.datasets.mnist</code>).
Ninguna parte de las redes usa TensorFlow.</li>
<li><b>OpenCV 5.1</b> (<a href="https://opencv.org">opencv.org</a>): transformaciones
afines del aumento de datos y segmentación de dígitos en la aplicación.</li>
<li><b>Matplotlib</b> (<a href="https://matplotlib.org">matplotlib.org</a>): gráficos de
esta memoria.</li>
<li><b>PyQt6</b> (<a href="https://www.riverbankcomputing.com/software/pyqt/">riverbankcomputing.com</a>):
interfaz gráfica de la aplicación.</li>
</ul>

<h2 id="s3">3. Metodología experimental</h2>

<p>Para que el error de prueba sea una estimación honesta, <b>el conjunto de prueba no
se ha usado para tomar ninguna decisión</b>:</p>
<ol>
<li><b>Ajuste</b>: cada configuración se entrena con las primeras 50.000 imágenes del
conjunto de entrenamiento y se evalúa con las 10.000 restantes (conjunto de
<b>validación</b>).</li>
<li><b>Modelo final</b>: las configuraciones elegidas por su error de validación se
entrenan con las 60.000 imágenes y se evalúan <b>una sola vez</b> sobre las 10.000
imágenes de prueba.</li>
</ol>
<p>Las únicas excepciones son las redes de referencia del enunciado (apartado 4), que se
entrenan directamente con las 60.000 imágenes porque su configuración viene dada.</p>
<p>Todos los experimentos usan semillas fijas, de modo que se pueden repetir con
exactamente el mismo resultado. Los tiempos se han medido en el mismo equipo (CPU AMD
Zen 3 de 16 hilos, Windows 11, sin GPU) e incluyen el aumento de datos y la
evaluación tras cada época. Los resultados de cada experimento, con su configuración
completa y su evolución época a época, se guardan en
<code>results/&lt;nombre&gt;.json</code>.</p>

<h2 id="s4">4. Redes de referencia del enunciado</h2>

<p>Para validar la implementación se han entrenado primero las dos redes de referencia
del enunciado, con SGD por minilotes de 64 ejemplos, tasa de aprendizaje constante
0,1, sin momento ni aumento de datos (20 épocas para la red simple y 30 para el MLP).
También se incluye la versión inicial de este proyecto.</p>

{table(["Red", "Prueba<br>(enunciado)", "Entren.<br>(enunciado)", "Prueba<br>(obtenido)",
        "Entren.<br>(obtenido)", "Tiempo"], reference_rows, "num")}

<p>Los resultados coinciden con los valores orientativos del enunciado:</p>
<ul>
<li>La red simple obtiene un {e('ref_softmax')} de error de prueba, frente al 7,8 % del
enunciado.</li>
<li>El MLP con 256 unidades logísticas obtiene un {e('ref_mlp_sigmoid')}, frente al
3,0 %. Su error de entrenamiento ({e('ref_mlp_sigmoid', 'train_error')}) aún no ha
llegado al 0,0 % del enunciado, que con toda probabilidad entrena durante más
épocas; con más entrenamiento el error de entrenamiento seguiría bajando más deprisa
que el de prueba.</li>
</ul>
<p>Como NumPy ejecuta los productos de matrices con una biblioteca BLAS compilada y
multihilo, los tiempos son de segundos en lugar de los minutos indicados para
Matlab.</p>

<h2 id="s5">5. Ajuste del perceptrón multicapa</h2>

<p>Se parte de una configuración base y se cambia <b>un factor cada vez</b>, midiendo el
error de validación:</p>
<p class="box"><b>Base</b>: 784 → 256 ReLU → 128 ReLU → 10 softmax; SGD con momento
0,9; η₀ = 0,02 con decaimiento coseno; minilotes de 64; 20 épocas; aumento de datos.
Error de validación: <b>{pct(base['eval_error'])}</b>.</p>

<h3>5.1 Tasa de aprendizaje</h3>
{figure("lr.png", "Error de entrenamiento y de validación según la tasa de aprendizaje inicial.", "80%")}
<p>Con η₀ pequeño (0,005) la red aprende demasiado despacio y en 20 épocas no llega a
ajustarse ({e('mlp_lr_0.005')}). El error baja hasta η₀ = 0,05
(<b>{e('mlp_lr_0.05')}</b>) y vuelve a subir con 0,1 ({e('mlp_lr_0.1')}), cuando los
pasos empiezan a ser demasiado grandes. El intervalo bueno es amplio: entre 0,02 y 0,1
el error apenas cambia.</p>

<h3>5.2 Optimizador y planificación de la tasa</h3>
{figure("optimizadores.png", "Error de validación en cada época con distintos optimizadores.", "92%")}
<ul>
<li><b>El momento es importante</b>: SGD sin momento termina en {e('mlp_opt_sgd')},
peor que con momento ({e('mlp_base')}).</li>
<li><b>Adam</b>, con su tasa habitual η₀ = 0,001 ({e('mlp_opt_adam')}), es algo mejor
que SGD con momento con η₀ = 0,02, aunque cada paso es más costoso ({r['mlp_opt_adam']['training_time']:.0f} s
frente a {base['training_time']:.0f} s).</li>
<li>Con una tasa <b>constante</b> (sin decaimiento) se obtiene
{e('mlp_schedule_constant')}, ligeramente mejor que con decaimiento coseno
({e('mlp_base')}). La diferencia es pequeña
({r['mlp_base']['eval_errors'] - r['mlp_schedule_constant']['eval_errors']} errores
de 10.000) y del orden de la variación entre ejecuciones, así que este estudio no
permite concluir que una sea mejor que la otra. La configuración final mantiene el
decaimiento coseno, que no se volvió a comparar con la tasa constante: es una
limitación de este estudio.</li>
</ul>

<h3>5.3 Arquitectura</h3>
{figure("arquitecturas.png", "Error según el número de capas ocultas y de unidades por capa.", "90%")}
<ul>
<li>Con <b>una capa oculta</b>, más unidades mejoran el resultado (128:
{e('mlp_arch_128')}, 256: {e('mlp_arch_256')}, 512: {e('mlp_arch_512')}).</li>
<li><b>Dos capas ocultas</b> son mejores que una con un número parecido de
parámetros: 256-128 ({e('mlp_base')}, 235.146 parámetros) supera a 512
({e('mlp_arch_512')}, 407.050 parámetros).</li>
<li>La mejor es <b>512-256</b> ({e('mlp_arch_512-256')}). Duplicarla de nuevo
(1024-512) no mejora ({e('mlp_arch_1024-512')}) y tarda más del doble.</li>
<li>Las unidades <b>logísticas</b> son peores que ReLU con la misma arquitectura
({e('mlp_act_sigmoid')}, incluso con η₀ = 0,1): se saturan y su gradiente se hace
pequeño.</li>
</ul>

<h3>5.4 Sobreaprendizaje y regularización</h3>
{figure("regularizacion.png", "Error de entrenamiento y de validación con distintas formas de regularización.", "85%")}
<p>Sin aumento de datos la red <b>sobreaprende</b> claramente: memoriza el conjunto de
entrenamiento ({e('mlp_no_augment', 'train_error')} de error) pero el error de
validación es el doble ({e('mlp_no_augment')}). La regularización L2 reduce algo esa
diferencia ({e('mlp_no_augment_wd')}), pero el <b>aumento de datos</b> es mucho más
eficaz ({e('mlp_base')}): al ver dígitos ligeramente distintos en cada época, la red
aprende la forma del dígito en lugar de memorizar ejemplos. Añadir <i>dropout</i> sobre
el aumento no aporta nada ({e('mlp_dropout')}).</p>

<h3>5.5 Número de épocas y tamaño del minilote</h3>
{figure("epocas_lote.png", "Error de validación según el número de épocas y el tamaño del minilote.", "92%")}
<p>Más épocas mejoran el resultado (10: {e('mlp_epochs_10')}, 40:
{e('mlp_epochs_40')}): con aumento de datos la red sigue aprendiendo sin sobreaprender.
Los minilotes pequeños también ayudan (32: {e('mlp_batch_32')}; 128:
{e('mlp_batch_128')}), porque hacen más actualizaciones por época, a costa de más
tiempo.</p>

<h3>5.6 Combinación de los mejores valores</h3>
<p>Los mejores valores de cada estudio se han combinado en una configuración (512-256,
η₀ = 0,05, minilotes de 32, 40 épocas), que también se ha comprobado sobre el
conjunto de validación antes de usarla: el error baja a
<b>{pct(combined['eval_error'])}</b>, mejor que cualquier cambio por separado (el mejor
era {e('mlp_epochs_40')}). Esta es la configuración del MLP final.</p>

<h2 id="s6">6. Red neuronal convolutiva</h2>

<p>Los MLP tratan cada píxel por separado y no saben que los píxeles vecinos están
relacionados. Una red convolutiva aplica los mismos filtros pequeños en todas las
posiciones de la imagen, lo que le permite detectar trazos y formas
independientemente de dónde aparezcan. La red utilizada es:</p>
<p class="box">{esc(cnn_val['topology']).replace(' -&gt; ', ' → ')}<br>
{num(cnn_val['parameters'])} parámetros. Convoluciones de 5×5 sin relleno (28×28 →
24×24 → 12×12 → 8×8 → 4×4).</p>
<p>Se entrena con SGD con momento 0,9, η₀ = 0,02 con decaimiento coseno, minilotes de
64, 12 épocas y <i>dropout</i> 0,5 antes de la capa de salida.</p>

{figure("mlp_vs_cnn.png", "Error de validación del MLP y de la CNN en cada época.", "92%")}

<p>La CNN obtiene <b>{pct(cnn_val['eval_error'])}</b> de error de validación, mucho
mejor que el mejor MLP ({pct(combined['eval_error'])}) con menos parámetros
({num(cnn_val['parameters'])} frente a {num(combined['parameters'])}) y en solo 12
épocas. A partir de la época {cnn_beats_mlp} ya mejora al mejor MLP. El aumento de datos también la
mejora (sin aumento: {pct(cnn_noaug['eval_error'])}), aunque menos que al MLP, porque la
convolución y el agrupamiento ya dan cierta tolerancia a los desplazamientos. A
cambio, cada época de la CNN es unas veinte veces más lenta que la del MLP.</p>

<h2 id="s7">7. Resultados finales sobre el conjunto de prueba</h2>

<p>Las configuraciones elegidas se han entrenado con las 60.000 imágenes de
entrenamiento y se han evaluado una sola vez sobre las 10.000 de prueba. La CNN se ha
entrenado tres veces con distintas semillas aleatorias, y las tres redes se han
combinado en un <b>conjunto</b> que promedia sus probabilidades de salida:
P = (P<sub>1</sub> + P<sub>2</sub> + P<sub>3</sub>) / 3.</p>

{table(["Red", "Parámetros", "Error entrenamiento", "Error prueba", "Errores", "Tiempo"], final_rows, "num")}

{figure("resumen_final.png", "Error de prueba de todas las redes evaluadas sobre el conjunto de prueba (escala logarítmica). Las líneas discontinuas marcan los extremos de la escala de calificación del enunciado.", "95%")}

{figure("curvas_finales.png", "Error de prueba de los modelos finales en cada época (solo como seguimiento: no se usó para decidir nada).", "92%")}

<p>Análisis:</p>
<ul>
<li>Las tres CNN obtienen errores de prueba muy parecidos
({", ".join(pct(x) for x in cnn_test)}): el resultado no depende de la semilla.</li>
<li>El conjunto mejora a la mejor CNN individual ({pct(best_single)} →
<b>{pct(ensemble_error)}</b>). Cada red comete errores algo distintos y al promediarlas
se compensan. Con solo dos redes, el error ya es de
{", ".join(pct(x) for x in pair_errors)} según la pareja.</li>
<li>Los errores de entrenamiento y de prueba son parecidos en todas las redes finales,
así que no hay sobreaprendizaje apreciable.</li>
<li>Las tres CNN tienen el mismo coste de cálculo. Las diferencias de tiempo entre
ellas se deben a que el equipo ejecutaba otras tareas a la vez durante parte del
entrenamiento, no a la red.</li>
</ul>

<h3>7.1 Análisis de los errores</h3>
{figure("confusion.png", "Matriz de confusión del conjunto de 3 CNN sobre el conjunto de prueba (la diagonal, en gris, son los aciertos).", "70%")}
<p>Las confusiones más frecuentes son {confusions}. El dígito más difícil es el
{hardest} ({F.pct(per_class[hardest])} % de error) y el más fácil el {easiest}
({F.pct(per_class[easiest])} %).</p>
<p>Estas son todas las imágenes de prueba que el conjunto clasifica mal (dígito real →
predicho). Muchas son ambiguas incluso para una persona:</p>
{figure("errores.png", "Las imágenes de prueba mal clasificadas por el conjunto de 3 CNN, de mayor a menor confianza.", "100%")}

<h2 id="s8">8. Aplicación de reconocimiento de dígitos</h2>
<p>Además de los experimentos, se ha desarrollado una aplicación de escritorio
(<code>digit_recognizer.py</code>, PyQt6) que usa la red para reconocer números
manuscritos en imágenes o dibujados con el ratón:</p>
<ul>
<li>segmenta los dígitos con OpenCV (umbral de Otsu y contornos);</li>
<li>convierte cada uno al formato de MNIST: grosor del trazo normalizado, caja de
20×20 y centrado por el centro de masas;</li>
<li>muestra la predicción y las probabilidades softmax de cada dígito.</li>
</ul>
{figure("app.png", "La aplicación reconociendo un número escrito a mano.", "88%")}

<h2 id="s9">9. Conclusiones</h2>
<ul>
<li>La implementación propia, verificada con pruebas numéricas del gradiente, reproduce
los resultados de referencia del enunciado y permite entrenar en CPU tanto MLP como
redes convolutivas en tiempos razonables.</li>
<li>En el MLP, los factores con más efecto han sido el <b>aumento de datos</b> (reduce
el error de validación de {e('mlp_no_augment')} a {e('mlp_base')} al evitar el
sobreaprendizaje), el <b>momento</b>, la <b>arquitectura</b> (dos capas ocultas) y
entrenar <b>más épocas</b>. Combinados, el MLP llega a un
<b>{pct(mlp_final['eval_error'])}</b> de error de prueba.</li>
<li>La <b>red convolutiva</b> es claramente superior: aprovecha la estructura espacial
de la imagen y, con menos parámetros, obtiene un {pct(best_single)}–{pct(max(cnn_test))}
de error de prueba.</li>
<li>Combinar tres CNN en un <b>conjunto</b> reduce el error hasta el
<b>{pct(ensemble_error)}</b> ({ensemble_errors} errores de 10.000), el mejor resultado
de la práctica.</li>
</ul>

<h2 id="a1" class="pb">Anexo A. Datos del envío de resultados</h2>
<p>Datos del mejor resultado (conjunto de 3 CNN), tal y como pide el formulario de
envío:</p>
{table(["Campo", "Valor"], [
    ["Topología de la red",
     "Conjunto de 3 redes convolutivas idénticas (semillas 42, 7 y 2024) cuyas "
     "probabilidades de salida se promedian. Cada red (4 capas con pesos): "
     "entrada 28×28 → convolución 5×5 con 32 filtros ReLU → agrupamiento máximo 2×2 → "
     "convolución 5×5 con 64 filtros ReLU → agrupamiento máximo 2×2 → capa densa de "
     "256 unidades ReLU → <i>dropout</i> 0,5 → capa densa de 10 unidades softmax. "
     f"{num(cnn0['parameters'])} parámetros por red."],
    ["Algoritmo de entrenamiento",
     "Retropropagación con SGD por minilotes y momento 0,9; función de error: "
     "entropía cruzada; tasa de aprendizaje inicial 0,02 con decaimiento coseno por "
     "época; minilotes de 64; 12 épocas; inicialización He; aumento de datos en las "
     "épocas 1-11 (80 % de las imágenes: rotación ±15°, escala 0,85-1,12, cizalla "
     "±0,2, desplazamiento ±2 px); entrenamiento con las 60.000 imágenes."],
    ["Tasa de error sobre el conjunto de prueba", f"<b>{pct(ensemble_error)}</b> ({ensemble_errors} errores de 10.000)"],
    ["Tasa de error sobre el conjunto de entrenamiento", pct(ensemble_train_error)],
    ["Tiempo de entrenamiento", f"{ensemble_time:.0f} s (suma de las tres redes: "
     + " + ".join(f"{r[n]['training_time']:.0f}" for n in cnn_names) + " s)"],
    ["Implementación",
     "Python 3.10 + NumPy 2.2, implementación propia de las redes (capas densas y "
     "convolutivas, retropropagación, SGD con momento). TensorFlow/Keras solo para "
     "descargar MNIST; OpenCV para el aumento de datos."],
], "kv")}
<p>Etiquetas asignadas a los 10.000 casos del conjunto de prueba, en su orden original
(también en el fichero <code>etiquetas_prueba.txt</code>):</p>
<p class="labels">{labels_text}</p>

<h2 id="a2" class="pb">Anexo B. Tabla completa de experimentos de ajuste</h2>
<p>Todos los experimentos sobre el conjunto de validación (entrenamiento con 50.000
imágenes, evaluación con las 10.000 restantes del conjunto de entrenamiento).</p>
{table(["Experimento", "Topología", "Error entren.", "Error valid.", "Tiempo"], tuning_rows, "num small")}

<h2 id="a3">Anexo C. Reproducción de los experimentos</h2>
<pre>pip install -r requirements.txt
python -m unittest discover -s tests -v   # verificación del gradiente
python experiments.py --list              # lista de experimentos
python experiments.py all                 # entrena todas las redes de esta memoria
python memoria/build_memoria.py           # gráficos y esta memoria en PDF
python digit_recognizer.py                # aplicación</pre>
"""

    css = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm;
  @bottom-center { content: counter(page); font: 9pt 'Segoe UI', sans-serif; color: #888; } }
@page :first { @bottom-center { content: none; } }
body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 10.5pt;
  line-height: 1.5; color: #1b1b1b; }
h1, h2, h3 { font-family: 'Segoe UI Semibold', 'Segoe UI', sans-serif; color: #10233f; }
h2 { font-size: 16pt; margin: 26px 0 8px; padding-bottom: 4px; border-bottom: 2px solid #257de0;
  break-after: avoid; }
h3 { font-size: 12pt; margin: 18px 0 6px; break-after: avoid; }
p { margin: 6px 0; text-align: justify; }
ul, ol { margin: 6px 0; padding-left: 22px; } li { margin: 3px 0; }
a { color: #1c64b8; text-decoration: none; }
code, pre { font-family: 'Cascadia Mono', Consolas, monospace; font-size: 9pt; }
code { background: #f1f4f8; padding: 1px 4px; border-radius: 3px; }
pre { background: #f1f4f8; padding: 10px 12px; border-radius: 6px; white-space: pre-wrap; break-inside: avoid; }
.eq { text-align: center; font-family: 'Cambria Math', Cambria, serif; font-size: 11.5pt; margin: 8px 0; }
.box { background: #f2f7fd; border-left: 4px solid #257de0; padding: 8px 12px; border-radius: 4px; }
.note { font-size: 8.5pt; color: #666; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9pt; break-inside: avoid; }
th { background: #10233f; color: white; font-weight: 600; text-align: left; padding: 5px 7px; }
td { padding: 4px 7px; border-bottom: 1px solid #e3e7ee; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f8fafc; }
table.num td:not(:first-child), table.num th:not(:first-child) { text-align: right; white-space: nowrap; }
table.num td:first-child { min-width: 46mm; }
table.small { font-size: 7.8pt; } table.small td:nth-child(2) { white-space: normal; text-align: left; }
table.kv td:first-child { width: 28%; font-weight: 600; }
figure { margin: 12px 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.5pt; color: #555; margin-top: 4px; }
.labels { font-family: 'Cascadia Mono', Consolas, monospace; font-size: 6.4pt; line-height: 1.25;
  word-break: break-all; text-align: left; letter-spacing: 0.3px; }
.pb { break-before: page; }
.cover { height: 250mm; display: flex; flex-direction: column; align-items: center;
  justify-content: center; text-align: center; break-after: page; }
.cover .uni { font-size: 12pt; color: #444; letter-spacing: 0.5px; }
.cover h1 { font-size: 30pt; margin: 30px 0 10px; }
.cover .sub { font-size: 15pt; text-align: center; line-height: 1.4; }
.cover .kicker { margin-top: 26px; font-size: 12pt; color: #257de0; font-weight: 600;
  text-transform: uppercase; letter-spacing: 2px; }
.cover-result { display: flex; gap: 18px; margin: 34px 0; }
.cover-result div { background: #f2f7fd; border-radius: 10px; padding: 14px 20px; font-size: 9pt;
  color: #555; min-width: 120px; }
.cover-result span { display: block; font-size: 20pt; font-weight: 700; color: #10233f; }
.cover .meta { font-size: 11pt; text-align: center; margin-top: 8px; }
.cover .small { font-size: 8.5pt; color: #666; max-width: 140mm; }
.toc { break-after: page; } .toc ol { font-size: 11pt; line-height: 1.9; }
"""

    document = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<title>Memoria — Práctica MNIST — {AUTHOR}</title>
<style>{css}</style></head><body>{body}</body></html>"""

    html_path = os.path.join(HERE, "memoria.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(document)

    pdf_path = os.path.join(HERE, "memoria.pdf")
    browser = next((p for p in [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chromium") or "", shutil.which("google-chrome") or "",
    ] if p and os.path.exists(p)), None)
    if browser is None:
        print("Chrome/Edge not found: open memoria.html and print it to PDF.")
        return

    subprocess.run([
        browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}", "file:///" + html_path.replace("\\", "/"),
    ], check=True, capture_output=True)
    print("Written", pdf_path)
    print(f"Ensemble test error {100 * ensemble_error:.2f}% "
          f"({ensemble_errors} errors), train error "
          f"{100 * ensemble_train_error:.2f}%, time {ensemble_time:.0f} s")


if __name__ == "__main__":
    main()
