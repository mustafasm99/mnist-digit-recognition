<p align="center">
  <img src="docs/images/banner.png" alt="Handwritten Digit Recognition — neural networks from scratch in NumPy" width="100%">
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://numpy.org/"><img alt="NumPy" src="https://img.shields.io/badge/NumPy-from%20scratch-013243?logo=numpy&logoColor=white"></a>
  <img alt="Test error 0.34%" src="https://img.shields.io/badge/MNIST%20test%20error-0.34%25-2ea44f">
  <img alt="Gradient checks" src="https://img.shields.io/badge/gradient%20checks-16%20passing-2ea44f">
  <a href="https://www.riverbankcomputing.com/software/pyqt/"><img alt="PyQt6" src="https://img.shields.io/badge/GUI-PyQt6-41CD52?logo=qt&logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue"></a>
</p>

<p align="center">
  <b>Neural networks written from scratch in NumPy — MLPs and CNNs on MNIST,<br>
  with a desktop app that reads your own handwriting.</b>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="memoria/memoria.pdf">Report (PDF, Spanish)</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#running-the-app">Run the app</a> ·
  <a href="#project-structure">Project structure</a>
</p>

---

## About

Practical 1 of *Inteligencia Computacional* (Máster en Ingeniería Informática,
Universidad de Granada): optical character recognition on the MNIST handwritten digits
(60,000 training images, 10,000 test images).

Everything that learns is **implemented from scratch with NumPy**:
- dense and convolutional layers, ReLU, sigmoid, softmax
- cross-entropy, backpropagation
- SGD with momentum, Adam, dropout

No machine-learning framework is used to build or train the networks, and every
gradient is verified numerically by unit tests.

**Highlights**

- 🏆 **0.34 % test error** (34 / 10,000) with an ensemble of three convolutional
  networks; 0.81 % with the best multilayer perceptron.
- 🔬 **31 experiments** with every
  parameter saved. Hyperparameters were chosen on a validation split, never on the
  test set.
- ✅ **Gradient checking**: 16 unit tests compare backpropagation with numerical
  derivatives.
- 🖥️ **Desktop app** (PyQt6) that recognises digits in photos or drawn with the mouse.
- 📄 **Full report** (in Spanish): [memoria/memoria.pdf](memoria/memoria.pdf).

![The application recognising a handwritten number](docs/images/app_upload.png)

## Results

Final models, trained on all 60,000 training images and evaluated **once** on the
10,000 test images:

| Network | Parameters | Training error | **Test error** | Training time |
|---|---:|---:|---:|---:|
| Simple network: 784 → 10 softmax *(assignment reference: 7.8 %)* | 7,850 | 7.12 % | 7.62 % | 4 s |
| MLP 784 → 256 sigmoid → 10 *(assignment reference: 3.0 %)* | 203,530 | 2.59 % | 3.36 % | 20 s |
| MLP 784 → 512 → 256 → 10, ReLU | 535,818 | 0.06 % | **0.81 %** | 193 s |
| CNN (seed 42) | 317,066 | 0.30 % | 0.45 % | 756 s |
| CNN (seed 7) | 317,066 | 0.28 % | 0.39 % | 1160 s |
| CNN (seed 2024) | 317,066 | 0.28 % | 0.41 % | 836 s |
| **Ensemble of the 3 CNNs** | 951,198 | **0.24 %** | **0.34 %** | 2752 s |

All times are on a CPU (AMD Zen 3, no GPU). The three CNNs cost the same to train; the
differences in their times come from other work running on the machine at the same time.

![Test error of every network](memoria/figures/resumen_final.png)

## Experiments

Each change was tested on a **validation split**: the network is trained on the first
50,000 training images and evaluated on the last 10,000. Only the final configurations
were evaluated on the test set. The full analysis, with all charts, is in the
[report](memoria/memoria.pdf); every result is saved in [`results/`](results/).

| Finding (MLP 256-128 base: 1.26 % validation error) | Validation error |
|---|---:|
| Without data augmentation the MLP overfits: 0.01 % training error | 2.08 % |
| Momentum, learning rate 0.05, 2 hidden layers (512-256), batch 32 and 40 epochs, combined | 0.83 % |
| Convolutional network without augmentation | 0.77 % |
| **Convolutional network with augmentation** | **0.63 %** |

![Validation error per epoch: MLP vs CNN](memoria/figures/mlp_vs_cnn.png)

*Charts from the report keep their Spanish labels (época = epoch, error de validación
= validation error).*

### Best model (submission details)

| Field | Value |
|---|---|
| Topology | Ensemble of 3 identical CNNs (seeds 42, 7, 2024); their softmax outputs are averaged. Each CNN: 28×28 input → conv 5×5, 32 filters, ReLU → max-pool 2×2 → conv 5×5, 64 filters, ReLU → max-pool 2×2 → dense 256 ReLU → dropout 0.5 → dense 10 softmax (317,066 parameters) |
| Training algorithm | Backpropagation, mini-batch SGD with momentum 0.9, cross-entropy loss, initial learning rate 0.02 with cosine decay per epoch, batch 64, 12 epochs, He initialisation, data augmentation in epochs 1–11 (rotation ±15°, scale 0.85–1.12, shear ±0.2, shift ±2 px), trained on all 60,000 images |
| Test error rate | **0.34 %** (34 / 10,000) |
| Training error rate | 0.24 % |
| Training time | 2752 s (three networks) |
| Implementation | Python 3.10 + NumPy 2.2, own implementation; TensorFlow/Keras only to download MNIST; OpenCV for data augmentation |

The 10,000 labels it assigns to the test set, in their original order, are in
[`memoria/etiquetas_prueba.txt`](memoria/etiquetas_prueba.txt):

<details>
<summary>Show the 10,000 labels</summary>

```
7210414959069015973496654074013134727121174235124463556041957893746430702917329776278473613693141769605499219487397444925476790585665781016467317182029955156034465465451447232718181850892501110903164236111395294593903655722712841733887922415987230442419577282685779181803019941821297592641582920400284712402743300319652592930420711215339786561381051315561851794622506563720885411403376162192861952544283824503177579719214292049148184598837600302064933323912680566638827589618412591975408991052378940639521313657422632654897130383193446421825488400232770874479690980460635483393337802217065438096380996868578602402231975108462679329822927359180205213767125803724091867743491931739769137833672858511443107707944855408210845040617326726931462542062173410543117499484024511647194241553831456894153803251283440883317359632613607217142421796112481774807313107703552766928352256082928888749306632132293005781446029147473988471212232323917403558632676632781175649513347891169144540622315120381267162390122089902519781041795426813754418138125806211715346950922482172494403922338357358124464951069595973803713678597969637445354787807688733195273511214747545408369602744446647934558737270241166928720150917060868180337236216113790805402822984045851213174572058862541921581024436882405044793415973588053366016035441291469939844313188794887971456052221552496277221128372417176782731758262256509243397668041382918067210552022024780994654918349912281964094838602519629409606254238455038535865763396112904336957377787983072794549321402375788501148390006623784779241452499184098487707886048824766647188236300376979954336123733203384363502090746935196145450595212919940845292121736884919857511865244323568862310589296704871741097200917878472046031133967415308739693502745175808815030314037271807043198771499321790203376923377007529874426619682908311635111312302013557489696836685142445119024957183569871167632208925108145796906155838265074613473234252717264157860182577693584240883492758656086736494663241014629110639565658464391341917119354073617553301375865104234679818492862700675860937135433556302342309947284706285285730823282557646848274520399672561123678764894863831062256958141784618431280859142027090257679426244804458068985690487134580913369871057175279185249472234919217944167278819711753351376138759900288237130344389239711704965917020046707146454991795338236221111169843716450474240701988600496822384822175440439731012592101891683893628322104292437915249038536094625007466866869172599072767065247209922944233217076413874592518737155091406336049751689557938381535055386777370590255317786593895379170037238186295757862514845830627332107340393289038076547390862511004401232778525769141642435439501538919795527460111044763004306196138125627360197668929583100766216931869060006359345585304029682312115698066553862145437850935110447017016145665784472537077964285783958998628923611893407964141349314774729308884044152834952815379425635935931953069840452901031658153303559287049197755209186239621913550383376601406981299597378013046102584411546606926271794003822316057792679786884684128239403732337340620815354171575732273737854525653674171523631426743806216539193218446586977869739405464123002665708647907342188592718882760127108360536289014211444471629900188434206161222123781002166016251748214383994834727570433267600677055810702815088032772647555292846865008761711274007763864209405782747113662919483695962467706694835349005250711107679664143112241087634006330717113109975414895351982339901029393362498374047849899759282202238468682467933943144705960444461233645968565864186528455477078223701807198755917549122166711407424064769534650188283578085711013785071101145276230285969721364182405102264439616579202601435288088909676393477749064842728100783331376131665747595849918501370348220251514889121351094483259766200058715238518204996233564809283675729491286070911675991959250410890898942579898099689959851033521650281562302264355172169199551622867146040332236898538545205632839957946713736609019928801697534749943631176918411994368160413774951001162198403649071657525185470670258104571851900607318397008959832729721137531982228857389886823975629288168879180172075190209862393802111142977511219991020211464154977156222806961977148534349750748815395976903639822128685539492515144144359122330290099609328419972799595118351953549593190975492010514933615252209266012030255795508950325908845884548549221268870366438872200939919866426928545799921834078393465623926006128798204775056467430750742089942467876941373088769392292183296840128452781130357031936317730848265297390996429721167475968214457613259936114697215146381103168490730290666367728608302983253880019513960141712379749939282718091017796999216135719764576699636298122552372101045282835178112978405078847785849813803179551657493547120816073473960864877938697234021835572467283087890844585663093768934958912886813790114708174571211396212807669370528054384662795132436194476541992780136134111560707232522949812161278000822922799275134941856283128499370772324039984106096861198923559421943960406012347890123478901234567898347863409719384730914546206211117247529458429700751176668227740242189610596980308396301234567012345678901234567854874773988315827421545586444187551891363322699655338165681976837470900379302010104010479626229901234567890123456789012345678980566080237947191714004175713331697430252608943548159064363381475722001779598968823612989526248465015678901234567890123456789742090158802784461045394205013291601180477636073542418356706712581938287671462930123456701234501289140950807711293672381298871711034264742749106855535974859693038918160012345678901234567890123456789353293214552321397212891887810027875061574612507990384481865900037164266045413863995937856476220940123456789012356012345687132807599609413212383265682748180539419219679046173872965839057161093344062542346002014567890123456780123456789871375280759909115886321832656741053192196046173872965835716109625423446002012345678901234567890123456789865068941953048914055215407601706895179860817713231420078464938472563696322469025513397872257982131301234567890123456789012345678912653070414367231212960130275762919060602061584301544857578348852971381075969477993443862012345678901234567890123456789083955268491712359691112956812077582989046713456036870427475434281512025643000335706488634699827710123456789012345678012345678217250802788360276612887747737454338411974373302556635259984106096885611989235594219392060400123478901237890123478973031876402683281207104458062315185940758838926253173919960392814352925895012456012345671234510456634428105497233920933715231784024024780706932867575108167297958626281750113249186890123456789012347890178998984177337666190176321713917684143696144724401234567890123456901234781351772148344397412359160100287114047368037406926586904061920951376930220123456789012345678901234567892172508027883060276612887747737454338454119743733025563152599841060968856119892355942194913920604060123456789012345678901234567893807107556901008343150095349376924572649494122581329438221286516721393875707488506637699484106601234567890123456789012345678974040179514289437824433699586706826393286174889033905294103758778297126425236650028161043161901456789123456701234567898400724386632633014780319019127013829276559982913234319093687010582770123456789012345678901234567891748156572863386540917291513223064376904814061269223551077962947023400888513749889098902656747541353123456123460124567817241414968453784335670616870150850158423976919067123924553753182230294970274992598386700123456789012345678901234567890072655378666643883019054191270138292742655991157682943190936870105827701234567890123458901234567892121399853707757994703415814841866460553357259692621208383087495097004609162768352183861021401234567890123456789012345678976476234878698322848565020112968210652975393718381955011982604503186759930314404901235678012356789012356789970901588093278461049420501693291601187763607241706712581828768716293012345678901234567890123456789895703168415642781343472050192323557849971190783486380962101062389072345528546667918215347940001234567890123456789012345690131512492468011926687429702103601234567890123456789012345678986597023438515230121326530727464059989531747654006620637744392896095388714048523901915174862168801234789012346789012347891453309543084670771691362382389588717110342647427429279210653485969063081600123456701234789012347251643990971643620986570017432413764777984352835805471317962091733916439821864155650123456789012345678901234567896970234385130121320726405998953174700666374289871404852390191517612168012345678901234567801235678104566344281064972920933915231673784024024780706932486057510816729795652628175573501138494518689012345678901234567890123456789353293214552321397212891887810067787506157461250799034484186590003716460454138639959378564762209401234567890123456789012345678964264755472939382095601065353800341530830627817138542097674162671980694996237192253780123478901234789017898926135482643459203949738744985826623132731901135078151460049166907611012347234567012786397193961724457001668277242161069839630123456789012345678901234567891689901244374440387582175385251162138642625502806817919267668749213305580379702791780353601234567890123456789012347896426478929393001042635303415308306178092671969499671253780124567890134567801347897551997100597172236832006175862948871087758534611550723641241542048619025693636012345678901234567890123567810957518690419384470192878259606553339811061006211327788784602070368715993724943622532559417201234567890123456789012345678910127534400696657234491407957231440996183373988477621987887223933550795651411282615012345678901234567890123456788060023794717171400175713331697130260894354815906138147520017896882361295201234567890123456789012346678974614099378475853220586038103047492957171665628764995374304661132100123478901234567801234789083955268417123569111212077582986734687042775434281510233570686399827710178901234567801234789786419384470192878260653339140610062117784607036871524943641726501234567890123456
```

</details>

### Verifying the gradients

```bash
python -m unittest discover -s tests -v
```

The 16 tests in [`tests/test_gradients.py`](tests/test_gradients.py) compare the
gradient of every layer type, and of whole networks, with the central difference
`(J(θ+ε) − J(θ−ε)) / 2ε`. To show the tests really catch mistakes, four small bugs
were planted in the backward passes; all four were caught.

---

## Project structure

```
practica 1/
├── README.md               This document
├── LICENSE                 MIT License
├── requirements.txt        Python dependencies
│
├── digit_recognizer.py     ★ The complete app in a single file (network + vision + interface)
├── mnist_model.npz         ★ Weights of the app's network (MLP 784-256-128-10)
├── mnist_model_v1.npz      Previous model (784-128-10, 7.8 % error), kept for reference
│
├── experiments.py          Defines and runs every experiment in the report
├── main.py                 Trains the app's MLP; saves the model, labels and history
├── test_labels.txt         Test-set labels assigned by the app's MLP
├── training_history.csv    Loss and accuracy per epoch of the app's MLP
├── run_app.py              Starts the app from the app/ package (multi-file version)
├── test_prediction.py      Predicts and shows one test-set digit
│
├── app/                    The neural-network library (from scratch) and the app
│   ├── layers.py           Dense layer, dropout, reshape/flatten
│   ├── conv_layers.py      Convolution (im2col) and max-pooling layers
│   ├── activations.py      ReLU, sigmoid, softmax and their derivatives
│   ├── losses.py           Cross-entropy and its gradient
│   ├── neural_network.py   Sequential network: forward, backward, update, save
│   ├── optimizer.py        SGD (momentum, L2) and Adam
│   ├── trainer.py          Mini-batch training loop and evaluation
│   ├── dataset.py          MNIST loading and data augmentation
│   ├── mathematics.py      Helpers (one-hot encoding, normalisation)
│   ├── inference.py        Rebuilding a saved model and predicting
│   ├── image_processing.py Digit segmentation and conversion to the MNIST format
│   ├── gui.py              The app's main window
│   └── ui/                 Theme and custom widgets of the app
│
├── tests/
│   └── test_gradients.py   Gradient checking of every layer and of whole networks
│
├── results/                One JSON file per experiment (config, errors, history, time)
│   └── models/             Final trained models and their test-set probabilities
│
├── memoria/
│   ├── memoria.pdf         The report (Spanish)
│   ├── build_memoria.py    Builds the report and its charts from results/
│   ├── figures.py          Charts of the report
│   ├── figures/            Generated charts
│   └── etiquetas_prueba.txt Test-set labels of the best model (3-CNN ensemble)
│
└── docs/
    ├── make_banner.py      Generates the header banner of this README
    ├── make_figures.py     Generates the charts in docs/images/
    ├── make_screenshots.py Generates the app screenshots in docs/images/
    └── images/             Images used in this README
```

The files marked ★ are the only ones needed to use the app. `digit_recognizer.py`
contains the same code as `app/` + `run_app.py`, without the training part. The app uses
the fast MLP from `main.py` (1.04 % test error); the convolutional networks are used in
the experiments.

## Installation

You need **Python 3.10** or newer.

**1. Create and activate a virtual environment** (recommended), from the project folder:

```bash
python -m venv env

# Windows (PowerShell or cmd)
env\Scripts\activate

# Linux / macOS
source env/bin/activate
```

**2. Install the dependencies:**

```bash
pip install -r requirements.txt
```

`requirements.txt` includes TensorFlow, which is only needed for **training** (it
downloads MNIST). To only **use the app**, this is enough:

```bash
pip install numpy opencv-python PyQt6
```

## Running the app

With the environment activated:

```bash
python digit_recognizer.py
```

It looks for `mnist_model.npz` in the same folder as the script, so it works from any
directory. You can also give it a different weights file:

```bash
python digit_recognizer.py path/to/other_model.npz
```

The multi-file version does exactly the same:

```bash
python run_app.py
```

On Windows, without activating the environment: `env\Scripts\python.exe digit_recognizer.py`.

## How the app works

The window has two input tabs and a results panel.

**"Upload image" tab**

1. Load an image of digits written in dark ink on a light background. There are four ways:
   - drag it onto the window
   - click the empty area
   - press **Open image…** (`Ctrl+O`)
   - paste it from the clipboard (`Ctrl+V`)

   PNG, JPG, BMP, WEBP and TIFF are supported.
2. Press **Recognize digits** (`Ctrl+Enter`).
3. The buttons at the bottom switch the view:
   - **Original:** the loaded image
   - **Detections:** each digit found, with its box, prediction and confidence
   - **Binary:** the black-and-white image used to separate the digits

<p align="center">
  <img src="docs/images/app_binary_view.png" width="600" alt="Binary view: ink in white on black, as MNIST">
</p>

**"Draw digits" tab**

- Write one or more digits with the mouse, side by side.
- With **Live** on, the result updates after each stroke.
- **Brush** changes the brush size.
- **Undo** (`Ctrl+Z`) removes the last stroke and **Clear** (`Esc`) erases everything.

![Drawing digits, in dark mode](docs/images/app_draw_dark.png)

**Results panel**

- **Recognized sequence:** the number read from left to right, with:
  - the number of digits
  - the average confidence
  - the processing time
  - the **Copy result** button (`Ctrl+Shift+C`)
- **Detected digits:** one row per digit, with:
  - the 28×28 image the network actually receives
  - the prediction
  - a confidence bar: green ≥ 80 %, orange ≥ 50 %, red < 50 %
- **Class probabilities:** the 10 softmax output probabilities for the selected digit.
  Switch digit by clicking its row or with `Alt+←` / `Alt+→`.

**Other shortcuts:** `Ctrl+T` switches between light and dark theme; `Ctrl+1` / `Ctrl+2`
switch tabs.

**Responsive layout:** the window adapts to its size. When it is narrow, the results move
below the image.

<p align="center">
  <img src="docs/images/app_narrow.png" width="420" alt="Narrow window: results below the image">
</p>

**Tips for best results**

- dark, clearly marked strokes on a light background
- a small gap between digits
- digits that don't touch each other

## How the model works

Recognition has two parts: **finding** each digit in the image (OpenCV) and
**classifying** it with the neural network (NumPy).

```
image ─► grey + Otsu threshold ─► contours ─► group strokes ─► crop each digit
                                                                     │
     digit + confidence ◄─ softmax ◄─ 784-256-128-10 network ◄─ MNIST 28×28 format
```

**1. Segmentation.**
- The image is converted to greyscale, smoothed and binarised with Otsu's threshold.
  The ink becomes white on black, as in MNIST.
- Each connected component (outer contour) is a digit candidate; tiny specks are
  discarded.
- Strokes that sit above each other are grouped into one digit, for example the top bar
  of a "5" or a "4" written in two strokes.
- The digits are sorted from left to right.

**2. Conversion to the MNIST format.** This is key for the network to recognise real
digits well, because they must look like the training ones:
- The stroke width is normalised to MNIST's: thin strokes are thickened and thick ones
  thinned. So the pen or brush size doesn't matter.
- The digit is scaled to fit in a 20×20-pixel box, keeping its aspect ratio, with
  anti-aliasing.
- It is placed in a 28×28 image with its **centre of mass** at the centre, the same way
  MNIST was built.
- The pixels are scaled to [0, 1] and flattened into a vector of 784 values.

**3. Classification.** The vector goes through the network:
- two ReLU hidden layers (256 and 128 neurons)
- an output layer of 10 neurons with softmax

The network gives a probability for each digit from 0 to 9. The prediction is the most
probable class, and its probability is the "confidence" the app shows.

The app only runs the forward pass, with the weights saved in `mnist_model.npz`:
`W0, b0, W1, b1, W2, b2`. The architecture is worked out from the shapes of those
matrices, so the app also works with models of other sizes.

**Effect of the improvements.** The improved preprocessing and the retrained network
together change the results a lot. Measured on 1,000 test-set digits drawn the way a user
would (dark ink on white, at large size) and passed through the whole app:

![Accuracy before and after the improvements](docs/images/before_after.png)

| | Initial version (784-128-10, 5 epochs) | Current version |
|---|---|---|
| Error on the MNIST test set | 7.8 % | 1.04 % |
| Accuracy in the app, normal stroke | 66.5 % | 96.8 % |
| Accuracy in the app, thin stroke | 45.2 % | 77.5 % |
| Accuracy in the app, thick stroke | 69.1 % | 97.3 % |

## Reproducing the experiments

```bash
python -m unittest discover -s tests -v   # gradient checks
python experiments.py --list              # list of experiments (x = already done)
python experiments.py reference mlp cnn   # assignment references + tuning (validation)
python experiments.py combined final      # final models, evaluated on the test set
python memoria/build_memoria.py           # charts, ensemble and the PDF report
```

Each experiment saves its result to `results/<name>.json` and is skipped if it already
exists, so the script can be stopped and resumed. With fixed seeds, every run gives the
same result. All experiments together take about 1.5 hours on a CPU; most of that is
the four CNN trainings.

## Retraining the app's model

```bash
python main.py
```

The script does the following:
1. Downloads MNIST the first time, with Keras.
2. Trains the 784-256-128-10 MLP for 20 epochs, printing the loss and accuracy of each
   epoch; it takes about 45 s on a CPU.
3. Prints the training time and the final error rates.
4. Saves `mnist_model.npz`, `test_labels.txt` and `training_history.csv`.

The app uses the new model the next time it opens. To regenerate the images in this
README:

```bash
python docs/make_banner.py
python docs/make_figures.py
python docs/make_screenshots.py
```

To see the prediction for one specific test-set digit:

```bash
python test_prediction.py
```

## License

Released under the [MIT License](LICENSE).
