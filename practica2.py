import logging
logging.disable(logging.WARNING)
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import time
from random import sample
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from keras.datasets import cifar10
from keras.layers import Input, Flatten, Rescaling, Dense, Activation, Conv2D, MaxPooling2D, Dropout, BatchNormalization
from keras.layers import GlobalAveragePooling2D, RandomFlip, RandomTranslation
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping

#
# FUNCIONES PARA HACER LAS GRÁFICAS
#

def plot_history(history, title=None, show=True, save_file_name=None):
    '''
        * history: el objeto history que devuelve model.fit()
        * title: texto para el título de la figura
        * show: ponlo a False para que no se muestre la figura por pantalla
            Si está a True, utiliza plt.show(block=False), al final de la función, para que
                no se pare la ejecución mientras se muestra la imagen
            Si deseas que se creen las imágenes y queden abiertas mientras sigue la ejecución,
                tendrás que devolver las figuras a la función principal para que no "mueran" al
                salir del scope actual.
        * save_file_name: nombre del archivo donde guardar la figura (ha de ser un .pdf)
    '''

    accuracy = history[0]
    loss = history[1]
    val_accuracy = history[2]
    val_loss = history[3]

    # fig cubre toda la figura, ax1 solo la parte entre ejes
    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Epoch')

    ax1.set_ylabel('Accuracy', color='r')
    ax1.plot(accuracy, 'r--', label='train_acc')   # r--: red line
    ax1.plot(val_accuracy, 'r-', label='val_acc')  # r-: red dashed line
    ax1.tick_params(axis='y', labelcolor='r')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Loss', color='b')
    ax2.plot(loss, 'b--', label='train_loss')
    ax2.plot(val_loss, 'b-', label='val_loss')
    ax2.tick_params(axis='y', labelcolor='b')

    plt.title((title if title else "")+' Training history ')
    fig.legend(loc='center left', bbox_to_anchor=(0.66, 0.52))  # mostrar leyenda
    fig.tight_layout()  # para que no queden recortadas algunas de las etiquetas
    
    if save_file_name:
        plt.savefig(save_file_name)
    if show:
        plt.show(block=True)
    plt.close()


def plot_grouped_bars(results, errors, xlabels, title, y1log=False, y2log=False, show=True, save_file_name=None):
    '''
        * results: lista con los valores (medios) de accuracy y tiempo
        * errors: lista con los márgenes de error (max-media y media-min) de accuracy y tiempo
        * xlabels: lista con las etiquetas del eje x
        * title: texto para el título de la figura
        * y1log e y2log: ponlos a True para emplear escala logarítmica
        * show: ponlo a False para que no se muestre la figura por pantalla
        * save_file_name: nombre del archivo donde guardar la figura (ha de ser un .pdf)
    '''

    # Preparar los valores a mostrar en un dataframe
    df = pd.DataFrame(results, columns=['accuracy', 'time'])
    ax = df.plot(kind='bar', secondary_y=['time'], rot=0, yerr=errors)
    ax.right_ax.set_ylabel('time')
    ax.set_ylabel('accuracy')

    # Calcular mínimo del eje izquierdo (accuracy)
    min_acc = df['accuracy'].min()
    min_y1 = np.floor(min_acc*10)/10
    if min_y1 + 0.05 > min_acc:
        min_y1 = max(0, min_y1 - 0.05)
    ax.set_ylim(bottom=min_y1)

    # Calcular mínimo del eje derecho (time, que a menudo será 0)
    min_t = df['time'].min()
    min_y2 = np.floor(min_t/5)*5
    if min_y2 + 10 > min_t:
        min_y2 = max(0, min_y2 - 10)
    ax.right_ax.set_ylim(bottom=min_y2)

    if y1log:
        ax.set_yscale('log')
    if y2log:
        ax.right_ax.set_yscale('log')
    ax.set_xticks(range(len(results)), xlabels)
    plt.title(title)
    # Si no coloca la leyenda en un buen lugar puedes fijarla tú aquí: 
    #ax.legend(loc='lower right')
    
    if save_file_name:
        plt.savefig(save_file_name)
    if show:
        plt.show(block=True) #utiliza block=False para que no se pare la ejecución
        # Si deseas que se creen las imágenes y queden abiertas mientras sigue la ejecución,
        # tendrás que hacer return del plot a la función principal para que no "mueran" al salir
    plt.close()


#
# FUNCIONES GENERALES PARA ENTRENAR MLPs Y MOSTRAR LOS RESULTADOS
#

def load_cifar10():

    # Cargar los datos, divididos entre entrenamiento y test
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    # Escalar las imagenes al rango [0,1] nada más cargar es lo típico:
    #x_train = np.asarray(x_train) / 255.0
    #x_test = np.asarray(x_test) / 255.0
    # Pero nosotros vamos a escalar diferente según la activación, usando una capa en el modelo

    # Convertir las etiquetas a matrices categóricas
    y_train = keras.utils.to_categorical(np.asarray(y_train), 10)
    y_test = keras.utils.to_categorical(np.asarray(y_test), 10)

    return (x_train, y_train), (x_test, y_test)


def defntest_model(x_train, y_train, x_test, y_test, batch_size=128, verbose=True,
                   layers=[("Flaten",), ("Dense", 128), ("sigmoid", ), ("Dense", 64, ), ("sigmoid", ), ],
                   scaling=[0, 1], kernel_initializer="glorot_uniform",
                   epochs=50, learning_rate=0.001, patience=0, repetitions=1, monitor="val_accuracy",
                   model_file_name=None, fig_file_name=None, show_fig=True, label=None):
    '''
    El parámetro layers es una lista con una tupla para cada capa
    Realiza [repetitions] entrenamientos independientes (modelos creados de cero)
    Acumula y promedia el history para su ploteado, devuelve las tasas de acierto y tiempos min, max y avg
    Nota: el promediado de los valores de accuracy y tiempo es útil para comparar entre modelos, y el
          promediado de los histories es útil para estimar el número de épocas ideales pero es engañoso
          para evaluar la calidad de un entrenamiento ya que esconde los posibles vaivenes de accuracy y loss
          Idealmente, se dibujaría el history promedio y uno o más de los individuales para informar mejor.
    '''

    assert(repetitions >= 1)
    
    activaciones = ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "selu", "mish", "swish", ]
    histories = []
    total_time = 0.0
    total_score = 0.0
    min_time = 9999.9
    min_score = 9999.9
    max_time = 0.0
    max_score = 0.0
    
    first = True
    for _ in range(repetitions):
        # Iniciar un modelo secuencial, siempre con una capa de entrada y otra de reescalado
        model = keras.models.Sequential()
        model.add(Input(x_train[0].shape))
        model.add(Rescaling(scale=(scaling[1]-scaling[0])/255.0, offset=scaling[0]))
        # Añadir el resto de capas descritas por la configuración que se le pasa
        for layer in layers:
            if layer[0] == "Flaten":
                model.add(Flatten())
            elif layer[0] == "Dense":  
                model.add(Dense(layer[1], kernel_initializer=kernel_initializer))
            elif layer[0] == "BN":
                model.add(BatchNormalization())
            elif layer[0] == "DO":
                model.add(Dropout(layer[1]))
            elif layer[0] in activaciones:
                model.add(Activation(layer[0]))
            elif layer[0] == "Conv2D":
                # Tercer elemento opcional: padding ("valid" por defecto, como en la plantilla; "same" conserva el tamaño)
                padding = layer[2] if len(layer) > 2 else "valid"
                model.add(Conv2D(layer[1], kernel_size=(3, 3), padding=padding, kernel_initializer=kernel_initializer))
            elif layer[0] == "MaxPooling2D":
                model.add(MaxPooling2D(pool_size=layer[1]))
            elif layer[0] == "GAP":
                # Global Average Pooling: media de cada mapa de características (alternativa a Flatten)
                model.add(GlobalAveragePooling2D())
            elif layer[0] == "DA":
                # Data augmentation: solo actúa al entrenar (en evaluate/predict estas capas no hacen nada)
                model.add(RandomFlip("horizontal"))
                model.add(RandomTranslation(layer[1], layer[1]))
            else:
                print("Parámetro desconocido en configuraciones: "+str(layer[0]))
        # Cerrar siempre con la capa de salida softmax
        model.add(Dense(10, activation="softmax"))

        model.compile(loss="categorical_crossentropy", metrics=["accuracy"],
                      optimizer=Adam(learning_rate=learning_rate))

        if first:
            model.summary()
            first = False

        callbacks = []
        if patience>0:
            callbacks.append(EarlyStopping(monitor=monitor, patience=patience, restore_best_weights=True))

        start = time.time()
        history = model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs,
                            validation_split=0.1, callbacks=callbacks, verbose=verbose)
        fit_time = time.time() - start

        test_score = model.evaluate(x_test, y_test, verbose=verbose)
        print("Test accuracy, test loss and fit time:", test_score[1], test_score[0], fit_time)

        # Acumular histories para promediar antes de plotear
        histories.append(np.asarray(list(history.history.values())))
        
        if min_time > fit_time:
            min_time = fit_time
        if max_time < fit_time:
            max_time = fit_time

        if min_score > test_score[1]:
            min_score = test_score[1]
        if max_score < test_score[1]:
            max_score = test_score[1]
        
        total_time = total_time + fit_time
        total_score = total_score + test_score[1]

    # Obtener la longitud máxima de las historias
    max_epocas = max(arr.shape[1] for arr in histories)
    # Rellenar las historias con el último valor para que todas tengan la misma longitud 
    arrays_padded = [np.pad(arr, ((0, 0), (0, max_epocas - arr.shape[1])), mode='edge') for arr in histories]
    # Promediar historias
    historia_promedio = np.mean(np.stack(arrays_padded), axis=0)
    
    plot_history(historia_promedio, label, show=show_fig, save_file_name=fig_file_name)

    if model_file_name:
        model.save(model_file_name)
    
    return (min_score, total_score/repetitions, max_score), (min_time, total_time/repetitions, max_time)
    

def train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=1, title="Results", save_file_name=None,
                        csv_file_name=None):
    '''
    Entrena múltiples modelos, en función de la configuración que se le pasa, y muestra los resultados en una gráfica de barras.
    
    Formato para una configuración (ver ejemplos en el ejercicio 2):
        {
            "layers": [("nombre_capa", parámetros opcionales según el tipo de capa), ...] 
            "scaling": [valor_inferior, valor_superior],
            "kernel_initializer": "nombre_inicialzador", 
            "batch_size": entero,
            "learning_rate": real, 
            "epochs": entero,
            "label": "título", # para la gráfica de evolución del entrenamiento y la etiqueta del eje X en la gráfica de barras
            "fig_file_name": "fichero.pdf", # nombre del archivo donde guardar la gráfica de evolución del entrenamiento 
        }
    '''
    results = []
    avgs_acc = []
    mins_acc = []
    maxs_acc = []
    avgs_t = []
    mins_t = []
    maxs_t = []
    xlabels = []

    for cfg in configs: 
        accs, times = defntest_model(x_train, y_train, x_test, y_test, **cfg, repetitions=repetitions)
        mins_acc.append(accs[0])
        avgs_acc.append(accs[1])
        maxs_acc.append(accs[2])
        mins_t.append(times[0])
        avgs_t.append(times[1])
        maxs_t.append(times[2])
        results.append((accs[1], times[1]))
        xlabels.append(cfg["label"])
        if csv_file_name:
            # Guardar cada resultado en un CSV para construir después la tabla resumen
            fila = pd.DataFrame([{"experimento": title, "config": cfg["label"],
                                  "acc_media": accs[1], "acc_min": accs[0], "acc_max": accs[2],
                                  "tiempo_medio": times[1]}])
            fila.to_csv(csv_file_name, mode="a", index=False, header=not os.path.exists(csv_file_name))

    errors = {
        'accuracy': [ np.array(avgs_acc) - np.array(mins_acc), np.array(maxs_acc) - np.array(avgs_acc) ],
        'time': [ np.array(avgs_t) - np.array(mins_t), np.array(maxs_t) - np.array(avgs_t) ]
    }

    plot_grouped_bars(results, errors, xlabels, title, show=True, save_file_name=save_file_name)


#
# FUNCIONES PARA LOS EJERCICIOS
#

def show_image(imagen, titulo):
    plt.figure()
    plt.suptitle(titulo)
    plt.imshow(imagen, cmap="Greys")
    plt.show()


def plot_curva(Y, titulo, xscale="linear", yscale="linear"):
    plt.title(titulo)
    plt.plot(Y)
    plt.xscale(xscale)
    plt.yscale(yscale)
    plt.show()


def apartado2():
    '''Apartado 2: toma de contacto con CIFAR-10 y las gráficas de Matplotlib'''
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    print(x_train.shape, x_train.dtype)
    print(y_train.shape, y_train.dtype)
    print(x_test.shape, x_test.dtype)
    print(y_test.shape, y_test.dtype)

    # Mostrar tres imágenes al azar del conjunto de entrenamiento
    for i in sample(list(range(len(x_train))), 3):
        titulo = "Mostrando imagen x_train[" + str(i) + "]"
        titulo = titulo + " -- y_train[" + str(i) + "] = " + str(y_train[i])
        show_image(x_train[i], titulo)

    # Gráfica con las etiquetas de las 20 primeras imágenes de test
    plot_curva(y_test[:20], "Etiquetas de los primeros 20 valores")


def ejercicio1(x_train, y_train, x_test, y_test):

    defntest_model(x_train, y_train, x_test, y_test, epochs=100, repetitions=3,
                   layers=[("Flaten",), ("Dense", 128), ("sigmoid", ), ("Dense", 64, ), ("sigmoid", ), ],
                   fig_file_name="128+64_Sigm_EP100.pdf")


def ejercicio2(x_train, y_train, x_test, y_test):

    configs = [
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 16,
            "learning_rate": 0.001,
            "label": "BS 16",
            "fig_file_name": "2x128_Sigm_BS16.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 128,
            "learning_rate": 0.001,
            "label": "BS 128",
            "fig_file_name": "2x128_Sigm_BS128.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 1024,
            "learning_rate": 0.001,
            "label": "BS 1024",
            "fig_file_name": "2x128_Sigm_BS1024.pdf",
        },
    ]
    train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3, title="2x128 Sigmoid, variando BS",
                              save_file_name="comp_2x128_Sigm_BS.pdf")

    configs = [
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.05,
            "label": "LR 0.05",
            "fig_file_name": "2x128_Sigm_LR05.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.001,
            "label": "LR 0.001",
            "fig_file_name": "2x128_Sigm_LR001.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.00002,
            "label": "LR 0.00002",
            "fig_file_name": "2x128_Sigm_LR00002.pdf",
        },
    ]
    train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3, title="2x128 Sigmoid, variando LR",
                              save_file_name="comp_2x128_Sigm_LR.pdf")


def ejercicio2_extra(x_train, y_train, x_test, y_test):
    '''Ejercicio 2 (extra): BS 1024 y LR 0.00002 seguían mejorando en la época 50.
       Se repiten con EarlyStopping (máx. 200 épocas, patience 10) para ver hasta dónde llegan.'''
    configs = [
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 1024,
            "learning_rate": 0.001,
            "epochs": 200,
            "patience": 10,
            "label": "BS 1024 (ES)",
            "fig_file_name": "2x128_Sigm_BS1024_ES.pdf",
        },
        {
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 256,
            "learning_rate": 0.00002,
            "epochs": 200,
            "patience": 10,
            "label": "LR 0.00002 (ES)",
            "fig_file_name": "2x128_Sigm_LR00002_ES.pdf",
        },
    ]
    train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                        title="BS 1024 y LR 0.00002 con EarlyStopping",
                        save_file_name="comp_2x128_Sigm_ES.pdf")


def ejercicio2_bs(x_train, y_train, x_test, y_test):
    '''Ejercicio 2 (ajuste del batch size): BS 1024 era el mejor, pero también el mayor
       que se había probado. Se rodea con valores mayores (2048, 4096) y se añade el valor
       por defecto de Keras (32) como referencia. BS 16 se descarta (claramente peor).'''
    configs = []
    for bs in [32, 256, 1024, 2048, 4096]:
        configs.append({
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": bs,
            "learning_rate": 0.001,
            "epochs": 200,
            "patience": 10,
            "show_fig": False,
            "label": "BS " + str(bs),
            "fig_file_name": "2x128_Sigm_BS" + str(bs) + "_ES.pdf",
        })
    train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                        title="2x128 Sigmoid, ajuste del BS (LR 0.001, EarlyStopping)",
                        save_file_name="comp_2x128_Sigm_BS_ajuste.pdf")


def ejercicio2_lr(x_train, y_train, x_test, y_test):
    '''Ejercicio 2 (ajuste del learning rate): los valores iniciales (0.05, 0.001, 0.00002)
       estaban muy separados. Con el BS elegido (1024) se prueban valores más cercanos
       alrededor de 0.001 (valor por defecto de Adam) para encontrar el óptimo.'''
    configs = []
    for lr in [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]:
        configs.append({
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 1024,
            "learning_rate": lr,
            "epochs": 200,
            "patience": 10,
            "show_fig": False,
            "label": "LR " + str(lr),
            "fig_file_name": "2x128_Sigm_LR" + str(lr) + "_ES.pdf",
        })
    train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                        title="2x128 Sigmoid, ajuste del LR (BS 1024, EarlyStopping)",
                        save_file_name="comp_2x128_Sigm_LR_ajuste.pdf")


def ejercicio2_es(x_train, y_train, x_test, y_test):
    '''Ejercicio 2 (ajuste de EarlyStopping): con BS 1024 y LR 0.001 se prueban
       distintas paciencias (5, 10, 20) vigilando val_accuracy, y paciencia 10
       vigilando val_loss, para justificar la configuración elegida.'''
    pruebas = [("val_accuracy", 5), ("val_accuracy", 10), ("val_accuracy", 20), ("val_loss", 10)]
    configs = []
    for monitor, paciencia in pruebas:
        configs.append({
            "layers": [("Flaten", ), ("Dense", 128), ("sigmoid", ), ("Dense", 128), ("sigmoid", )],
            "scaling": [0, 1],
            "kernel_initializer": "glorot_uniform",
            "batch_size": 1024,
            "learning_rate": 0.001,
            "epochs": 200,
            "patience": paciencia,
            "monitor": monitor,
            "show_fig": False,
            "label": f"{monitor} P{paciencia}",
            "fig_file_name": f"2x128_Sigm_ES_{monitor}_P{paciencia}.pdf",
        })
    train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                        title="2x128 Sigmoid, ajuste de EarlyStopping (BS 1024, LR 0.001)",
                        save_file_name="comp_2x128_Sigm_ES_ajuste.pdf")


def mlp(n_capas, activacion, bn=False, dropout=0.0):
    '''Lista de capas (formato de la plantilla) de un MLP con n_capas ocultas de 128 neuronas.
       Con bn=True añade BatchNormalization entre cada Dense y su activación, salvo en la
       última capa oculta (como recomienda el enunciado).
       Con dropout>0 añade una capa Dropout con esa tasa tras la activación de cada capa oculta.'''
    capas = [("Flaten", )]
    for i in range(n_capas):
        capas.append(("Dense", 128))
        if bn and i < n_capas - 1:
            capas.append(("BN", ))
        capas.append((activacion, ))
        if dropout > 0:
            capas.append(("DO", dropout))
    return capas


def ejercicio3(x_train, y_train, x_test, y_test):
    '''Ejercicio 3: funciones de activación (cada una con su inicializador y escalado
       recomendados en el enunciado) en MLPs de 2, 4 y 8 capas de 128 neuronas.
       BS 1024, LR 0.001 y EarlyStopping, según las conclusiones del ejercicio 2.'''
    # activación: (inicializador de pesos, rango de escalado de la entrada)
    activaciones = {
        "sigmoid": ("glorot_normal", [0, 1]),
        "tanh":    ("glorot_normal", [-1, 1]),
        "relu":    ("he_normal",     [-2, 2]),
        "gelu":    ("he_normal",     [-2, 2]),
        "selu":    ("lecun_normal",  [-2, 2]),
    }
    for n_capas in [2, 4, 8]:
        configs = []
        for act, (inicializador, escalado) in activaciones.items():
            configs.append({
                "layers": mlp(n_capas, act),
                "scaling": escalado,
                "kernel_initializer": inicializador,
                "batch_size": 1024,
                "learning_rate": 0.001,
                "epochs": 200,
                "patience": 10,
                "show_fig": False,
                "label": act,
                "fig_file_name": f"{n_capas}x128_{act}.pdf",
            })
        train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                            title=f"{n_capas} capas de 128, variando la activación",
                            save_file_name=f"comp_{n_capas}x128_activaciones.pdf")


def ejercicio4(x_train, y_train, x_test, y_test):
    '''Ejercicio 4: Batch Normalization en MLPs de 2 y 8 capas con sigmoid y ReLU,
       comparando cada modelo con y sin BN. No se usa SELU (BN rompe su autonormalización).
       Configuración del ejercicio 2: BS 1024, LR 0.001, EarlyStopping (val_loss, paciencia 10).'''
    activaciones = {
        "sigmoid": ("glorot_normal", [0, 1]),
        "relu":    ("he_normal",     [-2, 2]),
    }
    for n_capas in [2, 8]:
        configs = []
        for act, (inicializador, escalado) in activaciones.items():
            for bn in [False, True]:
                sufijo = " + BN" if bn else ""
                configs.append({
                    "layers": mlp(n_capas, act, bn),
                    "scaling": escalado,
                    "kernel_initializer": inicializador,
                    "batch_size": 1024,
                    "learning_rate": 0.001,
                    "epochs": 200,
                    "patience": 10,
                    "monitor": "val_loss",
                    "show_fig": False,
                    "label": act + sufijo,
                    "fig_file_name": f"{n_capas}x128_{act}{'_BN' if bn else ''}.pdf",
                })
        train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                            title=f"{n_capas} capas de 128, con y sin Batch Normalization",
                            save_file_name=f"comp_{n_capas}x128_BN.pdf")


def ejercicio5(x_train, y_train, x_test, y_test):
    '''Ejercicio 5: Dropout (0.2, 0.3 y 0.5, y 0.0 como referencia) en MLPs ReLU de 2 y 8 capas,
       sin BN (modelos del ej. 3) y con BN (modelos del ej. 4).
       Configuración del ejercicio 2: BS 1024, LR 0.001, EarlyStopping (val_loss, paciencia 10).'''
    for n_capas in [2, 8]:
        for bn in [False, True]:
            nombre_bn = " + BN" if bn else ""
            fichero_bn = "_BN" if bn else ""
            configs = []
            for tasa in [0.0, 0.2, 0.3, 0.5]:
                configs.append({
                    "layers": mlp(n_capas, "relu", bn, tasa),
                    "scaling": [-2, 2],
                    "kernel_initializer": "he_normal",
                    "batch_size": 1024,
                    "learning_rate": 0.001,
                    "epochs": 200,
                    "patience": 10,
                    "monitor": "val_loss",
                    "show_fig": False,
                    "label": f"DO {tasa}",
                    "fig_file_name": f"{n_capas}x128_relu{fichero_bn}_DO{tasa}.pdf",
                })
            train_many_and_plot(x_train, y_train, x_test, y_test, configs, repetitions=3,
                                title=f"ReLU {n_capas} capas{nombre_bn}, variando Dropout",
                                save_file_name=f"comp_{n_capas}x128_relu{fichero_bn}_DO.pdf")


def subconjunto(x, y, fraccion, semilla=0):
    '''Devuelve una fracción aleatoria de los datos (siempre la misma, gracias a la semilla).
       Al ser aleatoria, las 10 clases mantienen la proporción del conjunto completo.
       Sirve para elegir parámetros más rápido; el modelo final se entrena con todas las imágenes.'''
    rng = np.random.default_rng(semilla)
    indices = rng.choice(len(x), int(len(x) * fraccion), replace=False)
    return x[indices], y[indices]


# CNN básica del enunciado: 2 bloques Conv2D 3x3 + ReLU + MaxPooling 2x2 (16 y 32 filtros) y Dense 128.
# Flatten va después de las convoluciones para que estas reciban la imagen con su forma 32x32x3.
CNN_BASICA = [("Conv2D", 16), ("relu", ), ("MaxPooling2D", (2, 2)),
              ("Conv2D", 32), ("relu", ), ("MaxPooling2D", (2, 2)),
              ("Flaten", ), ("Dense", 128), ("relu", )]


def ejercicio6_epocas(x_train, y_train, x_test, y_test):
    '''Ejercicio 6 (paso A): CNN básica con los valores por defecto del enunciado (BS 32, LR 0.001),
       sin EarlyStopping y con 30 épocas, para ver cuándo empieza a sobreentrenar
       y elegir con ese dato la paciencia de EarlyStopping. Se usa el 50 % de train.'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    defntest_model(x_sub, y_sub, x_test, y_test, layers=CNN_BASICA, batch_size=32,
                   epochs=30, repetitions=3, show_fig=False, fig_file_name="CNN_basica_EP30.pdf")


def ejercicio6(x_train, y_train, x_test, y_test):
    '''Ejercicio 6 (paso B): CNN básica con EarlyStopping. En el paso A, val_loss tocaba fondo entre
       las épocas 6 y 9 y luego subía sin parar (de 1.1 a 3.0), con pequeños vaivenes de 2-3 épocas
       cerca del mínimo. Por eso se usa paciencia 5 (no 10 como en los MLP: aquí cada época cuenta mucho
       más y el sobreentrenamiento llega antes). Se comparan los valores por defecto (BS 32) con
       los elegidos en los MLP (BS 1024), manteniendo LR 0.001 para que solo cambie el BS.'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    configs = []
    for bs in [32, 1024]:
        configs.append({
            "layers": CNN_BASICA,
            "batch_size": bs,
            "learning_rate": 0.001,
            "epochs": 100,
            "patience": 5,
            "monitor": "val_loss",
            "show_fig": False,
            "label": "BS " + str(bs),
            "fig_file_name": "CNN_basica_BS" + str(bs) + "_ES.pdf",
        })
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="CNN básica: BS por defecto (32) frente a BS de los MLP (1024)",
                        save_file_name="comp_CNN_basica_BS.pdf")


#
# TAREA FINAL: CNN OPTIMIZADA
# Proceso incremental: en cada paso se prueba una técnica sobre el mejor modelo del paso anterior.
# Para elegir se usa el 50 % de train; el modelo final se entrena con todas las imágenes.
# Configuración de entrenamiento del ejercicio 6: BS 1024, LR 0.001, EarlyStopping (val_loss, paciencia 5).
#

RESULTADOS_CNN = "resultados_cnn.csv"   # todos los resultados de la tarea final, para la tabla resumen

CLASES_CIFAR10 = ["avión", "coche", "pájaro", "gato", "ciervo", "perro", "rana", "caballo", "barco", "camión"]


def matriz_confusion(modelo, x_test, y_test):
    '''Matriz de confusión normalizada por filas: la fila i indica cómo se reparten las predicciones
       de las imágenes cuya clase real es i (la diagonal es el acierto de cada clase).'''
    reales = np.argmax(y_test, axis=1)
    predichas = np.argmax(modelo.predict(x_test, verbose=0), axis=1)
    matriz = np.zeros((10, 10))
    np.add.at(matriz, (reales, predichas), 1)
    return matriz / matriz.sum(axis=1, keepdims=True)


def plot_matrices_confusion(matrices, titulos, save_file_name=None, show=True):
    '''Dibuja varias matrices de confusión una al lado de otra para poder compararlas.'''
    fig, axes = plt.subplots(1, len(matrices), figsize=(6.5 * len(matrices), 6))
    for ax, matriz, titulo in zip(np.atleast_1d(axes), matrices, titulos):
        ax.imshow(matriz, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f"{matriz[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if matriz[i, j] > 0.5 else "black")
        ax.set_xticks(range(10), CLASES_CIFAR10, rotation=45, ha="right")
        ax.set_yticks(range(10), CLASES_CIFAR10)
        ax.set_xlabel("Clase predicha")
        ax.set_ylabel("Clase real")
        ax.set_title(titulo)
    fig.tight_layout()
    if save_file_name:
        plt.savefig(save_file_name)
    if show:
        plt.show(block=True)
    plt.close()


def cnn(bloques, activacion="relu", bn=False, dropout=0.0, cabeza="flatten", augmentation=0.0):
    '''Lista de capas (formato de la plantilla) de una CNN.
       * bloques: lista de bloques; cada bloque es la lista de filtros de sus Conv2D (3x3, padding "same"),
         y termina con MaxPooling 2x2. Ej.: [[32], [64, 64], [128, 128]].
         El primer bloque debe tener una sola Conv2D de 32 filtros como mucho (pooling obligatorio tras la primera).
       * bn: BatchNormalization entre cada Conv2D y su activación.
       * dropout: tasa de Dropout tras cada bloque y tras la capa Dense.
       * cabeza: "flatten" (Flatten + Dense 128) o "gap" (GlobalAveragePooling + Dense 128).
       * augmentation: si > 0, volteo horizontal y desplazamiento aleatorio de hasta esa fracción de la imagen.'''
    assert len(bloques[0]) == 1 and bloques[0][0] <= 32 and max(max(b) for b in bloques) <= 128
    capas = []
    if augmentation > 0:
        capas.append(("DA", augmentation))
    for filtros_bloque in bloques:
        for filtros in filtros_bloque:
            capas.append(("Conv2D", filtros, "same"))
            if bn:
                capas.append(("BN", ))
            capas.append((activacion, ))
        capas.append(("MaxPooling2D", (2, 2)))
        if dropout > 0:
            capas.append(("DO", dropout))
    capas.append(("GAP", ) if cabeza == "gap" else ("Flaten", ))
    capas.append(("Dense", 128))
    capas.append((activacion, ))
    if dropout > 0:
        capas.append(("DO", dropout))
    return capas


def config_cnn(capas, label, fichero, kernel_initializer="glorot_uniform", scaling=[0, 1], patience=5):
    '''Configuración común de entrenamiento para la tarea final (la elegida en el ejercicio 6).'''
    return {
        "layers": capas,
        "scaling": scaling,
        "kernel_initializer": kernel_initializer,
        "batch_size": 1024,
        "learning_rate": 0.001,
        "epochs": 200,   # tope alto: quien decide cuándo parar es EarlyStopping
        "patience": patience,
        "monitor": "val_loss",
        "show_fig": False,
        "label": label,
        "fig_file_name": fichero,
    }


def tarea_final_arquitectura(x_train, y_train, x_test, y_test):
    '''Paso 1: arquitectura. La CNN básica sólo tiene 2 convoluciones y su imagen final es de 6x6x32.
       Se prueba (a) un tercer bloque, doblando los filtros al reducir la imagen (32-64-128, como en VGG),
       con padding "same" para poder hacer 3 poolings (32->16->8->4); (b) dos Conv2D en los bloques 2 y 3
       (más profundidad sin perder resolución; el bloque 1 sólo puede tener una por el pooling obligatorio);
       y (c) lo mismo con GlobalAveragePooling en lugar de Flatten (muchos menos parámetros en la Dense).'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    configs = [
        config_cnn(CNN_BASICA, "Básica", "CNN_final_basica.pdf"),
        config_cnn(cnn([[32], [64], [128]]), "32-64-128", "CNN_final_3b.pdf"),
        config_cnn(cnn([[32], [64, 64], [128, 128]]), "32-64x2-128x2", "CNN_final_3b_x2.pdf"),
        config_cnn(cnn([[32], [64, 64], [128, 128]], cabeza="gap"), "32-64x2-128x2 GAP", "CNN_final_3b_x2_gap.pdf"),
    ]
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="Tarea final, paso 1: arquitectura", save_file_name="comp_CNN_final_arquitectura.pdf",
                        csv_file_name=RESULTADOS_CNN)
    # Resultados (test, media de 3): Básica 61.6 %, 32-64-128 67.4 %, 32-64x2-128x2 65.6 %, con GAP 66.5 %.
    # El tercer bloque da +6 puntos. Duplicar convoluciones empeora: sobreentrena antes (para en ~22 épocas,
    # el hueco train-val se abre en la época 8). GAP no mejora, tarda 2.4 veces más y varía mucho -> descartado.


def tarea_final_bn(x_train, y_train, x_test, y_test):
    '''Paso 2: BatchNormalization (con inicializador he_normal, el recomendado para ReLU) en las dos
       arquitecturas de 3 bloques. Hipótesis: la versión con dos Conv2D por bloque no rendía por ser
       más difícil de entrenar y sobreentrenar antes; BN estabiliza el entrenamiento y regulariza un poco,
       así que podría sacarle partido a la red más profunda (como en el ej. 4 con 8 capas).'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    configs = [
        config_cnn(cnn([[32], [64], [128]], bn=True), "32-64-128 BN", "CNN_final_3b_BN.pdf",
                   kernel_initializer="he_normal"),
        config_cnn(cnn([[32], [64, 64], [128, 128]], bn=True), "32-64x2-128x2 BN", "CNN_final_3b_x2_BN.pdf",
                   kernel_initializer="he_normal"),
    ]
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="Tarea final, paso 2: BatchNormalization", save_file_name="comp_CNN_final_BN.pdf",
                        csv_file_name=RESULTADOS_CNN)
    # Resultado: ~23 % (!). En train llegaba al 65 %, pero val_accuracy se quedaba en 17-29 % y ES paraba en la
    # época 7. Causa: BN evalúa con medias móviles de las estadísticas (momentum 0.99), y con BS 1024 sólo hay
    # ~22 actualizaciones por época, así que al principio esas medias van muy por detrás de los pesos.
    # -> Se repite con paciencia 10 para dar tiempo a que se estabilicen (tarea_final_bn_p10).


def tarea_final_bn_p10(x_train, y_train, x_test, y_test):
    '''Paso 2 (repetición): BN con paciencia 10 (la de los MLP), por el problema de las medias móviles de BN.'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    configs = [
        config_cnn(cnn([[32], [64], [128]], bn=True), "32-64-128 BN P10", "CNN_final_3b_BN_P10.pdf",
                   kernel_initializer="he_normal", patience=10),
        config_cnn(cnn([[32], [64, 64], [128, 128]], bn=True), "32-64x2-128x2 BN P10", "CNN_final_3b_x2_BN_P10.pdf",
                   kernel_initializer="he_normal", patience=10),
    ]
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="Tarea final, paso 2: BatchNormalization (paciencia 10)",
                        save_file_name="comp_CNN_final_BN_P10.pdf", csv_file_name=RESULTADOS_CNN)
    # Resultados: 32-64-128 BN 62.9 % (sin BN 67.4 %), 32-64x2-128x2 BN 65.1 % (61.3-70.5 %, mucha varianza).
    # Con BN la red llega al ~99 % en train mientras val se queda en ~68 %: BN acelera el ajuste, pero sin
    # regularización eso sólo adelanta el sobreentrenamiento. BN no se adopta por ahora; se vuelve a probar
    # junto con regularización (paso 4).


def tarea_final_regularizacion(x_train, y_train, x_test, y_test):
    '''Paso 3: regularización sobre el mejor modelo (32-64-128 sin BN). En todas las curvas anteriores
       el límite es el sobreentrenamiento (train muy por encima de val). Se prueban:
       * Dropout 0.2 y 0.3 tras cada bloque y tras la Dense (0.3 fue la mejor tasa en los MLP del ej. 5).
       * Data augmentation (volteo horizontal y desplazamientos de hasta el 10 %): genera variaciones
         realistas de las imágenes, así la red no puede memorizarlas. Un objeto volteado sigue siendo
         la misma clase; no se usa volteo vertical (un barco boca abajo no es realista).
       * Data augmentation + Dropout 0.2, por si se complementan (o si juntos regularizan demasiado).
       Paciencia 10 a partir de aquí: con regularización val_loss mejora más despacio y con más ruido,
       y con 5 se cortaría antes de tiempo (se incluye la base con P10 para comparar en igualdad).'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    base = [[32], [64], [128]]
    configs = [
        config_cnn(cnn(base), "Sin regul.", "CNN_final_3b_P10.pdf", patience=10),
        config_cnn(cnn(base, dropout=0.2), "DO 0.2", "CNN_final_3b_DO0.2.pdf", patience=10),
        config_cnn(cnn(base, dropout=0.3), "DO 0.3", "CNN_final_3b_DO0.3.pdf", patience=10),
        config_cnn(cnn(base, augmentation=0.1), "DA", "CNN_final_3b_DA.pdf", patience=10),
        config_cnn(cnn(base, dropout=0.2, augmentation=0.1), "DA + DO 0.2", "CNN_final_3b_DA_DO0.2.pdf",
                   patience=10),
    ]
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="Tarea final, paso 3: regularización (32-64-128)",
                        save_file_name="comp_CNN_final_regularizacion.pdf", csv_file_name=RESULTADOS_CNN)
    # Resultados: sin regul. 67.1 %, DO 0.2 72.2 %, DO 0.3 73.7 %, DA 71.9 %, DA + DO 0.2 76.3 % (76.1-76.6).
    # Las dos técnicas se complementan: DA da imágenes nuevas y Dropout impide depender de neuronas concretas.
    # Coste: DA + DO necesita ~118 épocas (frente a ~44) y tarda casi 3 veces más, pero sigue siendo poco (~90 s).


def tarea_final_combinaciones(x_train, y_train, x_test, y_test):
    '''Paso 4: con la regularización del paso 3 (DA + Dropout) se vuelven a probar las ideas que no
       funcionaron solas porque sobreentrenaban:
       * DA + DO 0.3: DO 0.3 era mejor que 0.2 por sí solo; se comprueba si con DA sobra o sigue sumando.
       * Red profunda (dos Conv2D en los bloques 2 y 3): más capacidad, que ahora puede aprovecharse.
       * Red profunda + BN (he_normal): BN aceleraba el ajuste; ahora que la red no puede memorizar,
         puede ayudar a entrenar mejor la red profunda.'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    base, profunda = [[32], [64], [128]], [[32], [64, 64], [128, 128]]
    configs = [
        config_cnn(cnn(base, dropout=0.3, augmentation=0.1), "DA + DO 0.3", "CNN_final_3b_DA_DO0.3.pdf",
                   patience=10),
        config_cnn(cnn(profunda, dropout=0.2, augmentation=0.1), "Prof. DA + DO 0.2",
                   "CNN_final_3b_x2_DA_DO0.2.pdf", patience=10),
        config_cnn(cnn(profunda, bn=True, dropout=0.2, augmentation=0.1), "Prof. BN DA + DO 0.2",
                   "CNN_final_3b_x2_BN_DA_DO0.2.pdf", kernel_initializer="he_normal", patience=10),
    ]
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="Tarea final, paso 4: combinaciones con regularización",
                        save_file_name="comp_CNN_final_combinaciones.pdf", csv_file_name=RESULTADOS_CNN)
    # Resultados: DA + DO 0.3 75.3 % (con DA, DO 0.3 regulariza de más; DO 0.2 daba 76.3 %),
    # profunda DA + DO 0.2 77.4 % (76.7-77.8) -> mejor modelo: ahora la capacidad extra sí se aprovecha.
    # Profunda + BN 67.6 % (62.5-72.6): la validación con BN sigue siendo ruidosa con BS 1024 (pocas
    # actualizaciones por época) y ES para entre las épocas 29 y 56. BN se descarta con esta configuración.


def tarea_final_activacion(x_train, y_train, x_test, y_test):
    '''Paso 5: activación, probada al final sobre el mejor modelo (red profunda + DA + DO 0.2), porque su
       efecto depende de la arquitectura y de la regularización. Candidatas: GELU y Swish, versiones suaves
       de ReLU que usan las CNN modernas (EfficientNet, ConvNeXt) y que no "apagan" del todo los valores
       negativos. ReLU no se repite: ya está medida en el paso 4. SELU se descarta: su autonormalización
       se rompe con Dropout normal (necesita AlphaDropout) y con BN. Sigmoid y tanh se descartan por el
       desvanecimiento del gradiente que ya se vio en el ej. 3.'''
    x_sub, y_sub = subconjunto(x_train, y_train, 0.5)
    profunda = [[32], [64, 64], [128, 128]]
    configs = [
        config_cnn(cnn(profunda, activacion=act, dropout=0.2, augmentation=0.1), act.upper(),
                   f"CNN_final_3b_x2_DA_DO0.2_{act}.pdf", patience=10)
        for act in ["gelu", "swish"]
    ]
    train_many_and_plot(x_sub, y_sub, x_test, y_test, configs, repetitions=3,
                        title="Tarea final, paso 5: activación (red profunda + DA + DO 0.2)",
                        save_file_name="comp_CNN_final_activacion.pdf", csv_file_name=RESULTADOS_CNN)


    # Resultados: GELU 75.6 % (148 s), Swish 74.0 % (116 s), frente a ReLU 77.4 % (116 s, paso 4).
    # Las dos paran antes (~78 épocas frente a ~103) con peor val_loss: en esta red pequeña y regularizada
    # su suavidad no aporta, y GELU además es más lenta. Se mantiene ReLU.


# Mejor configuración encontrada (pasos 1-5)
ACTIVACION_FINAL = "relu"
MEJOR_CNN = cnn([[32], [64, 64], [128, 128]], activacion=ACTIVACION_FINAL, dropout=0.2, augmentation=0.1)


def tarea_final(x_train, y_train, x_test, y_test):
    '''Modelo final: la mejor configuración y la CNN básica del ej. 6 (como referencia) se entrenan con
       todas las imágenes de entrenamiento. Se comparan con matrices de confusión, para ver qué clases
       mejora el modelo final, y se muestra la tabla resumen con todos los experimentos de la tarea final.'''
    basica = config_cnn(CNN_BASICA, "CNN básica", "CNN_final_100_basica.pdf")
    basica["model_file_name"] = "cnn_basica.keras"
    mejor = config_cnn(MEJOR_CNN, "CNN final", "CNN_final_100_mejor.pdf", patience=10)
    mejor["model_file_name"] = "cnn_final.keras"
    train_many_and_plot(x_train, y_train, x_test, y_test, [basica, mejor], repetitions=3,
                        title="Modelo final frente a CNN básica (100 % de train)",
                        save_file_name="comp_CNN_final_100.pdf", csv_file_name=RESULTADOS_CNN)

    # Matrices de confusión (del último de los 3 modelos entrenados de cada configuración)
    matrices = [matriz_confusion(keras.models.load_model(f), x_test, y_test)
                for f in ["cnn_basica.keras", "cnn_final.keras"]]
    plot_matrices_confusion(matrices, ["CNN básica", "CNN final"], save_file_name="matrices_confusion_CNN.pdf",
                            show=False)
    print("Acierto por clase (básica / final):")
    for clase, a, b in zip(CLASES_CIFAR10, np.diag(matrices[0]), np.diag(matrices[1])):
        print(f"  {clase:8s} {a * 100:5.1f} % / {b * 100:5.1f} %")

    # Tabla resumen de todos los experimentos de la tarea final
    print(pd.read_csv(RESULTADOS_CNN).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":

    (x_train, y_train), (x_test, y_test) = load_cifar10()

    # Descomentar la línea del ejercicio que se quiera ejecutar
    #apartado2()                                           # Apartado 2: toma de contacto con CIFAR-10
    #ejercicio1(x_train, y_train, x_test, y_test)          # Ej. 1: número de épocas
    #ejercicio2(x_train, y_train, x_test, y_test)          # Ej. 2: exploración inicial de BS y LR (50 épocas)
    #ejercicio2_extra(x_train, y_train, x_test, y_test)    # Ej. 2: BS 1024 y LR 0.00002 con EarlyStopping
    #ejercicio2_bs(x_train, y_train, x_test, y_test)       # Ej. 2: ajuste del batch size
    #ejercicio2_lr(x_train, y_train, x_test, y_test)       # Ej. 2: ajuste del learning rate
    #ejercicio2_es(x_train, y_train, x_test, y_test)       # Ej. 2: ajuste de EarlyStopping
    #ejercicio3(x_train, y_train, x_test, y_test)          # Ej. 3: activaciones y profundidad
    #ejercicio4(x_train, y_train, x_test, y_test)          # Ej. 4: Batch Normalization
    #ejercicio5(x_train, y_train, x_test, y_test)          # Ej. 5: Dropout
    #ejercicio6_epocas(x_train, y_train, x_test, y_test)   # Ej. 6: épocas de la CNN básica (sin ES)
    #ejercicio6(x_train, y_train, x_test, y_test)          # Ej. 6: CNN básica con ES, BS 32 frente a 1024
    #tarea_final_arquitectura(x_train, y_train, x_test, y_test)  # Tarea final, paso 1: arquitectura
    #tarea_final_bn(x_train, y_train, x_test, y_test)           # Tarea final, paso 2: BatchNormalization
    #tarea_final_bn_p10(x_train, y_train, x_test, y_test)       # Tarea final, paso 2: BN con paciencia 10
    #tarea_final_regularizacion(x_train, y_train, x_test, y_test) # Tarea final, paso 3: Dropout y augmentation
    #tarea_final_combinaciones(x_train, y_train, x_test, y_test)  # Tarea final, paso 4: BN y red profunda con regul.
    #tarea_final_activacion(x_train, y_train, x_test, y_test)     # Tarea final, paso 5: activación
    tarea_final(x_train, y_train, x_test, y_test)                 # Tarea final: modelo final, matrices y tabla

