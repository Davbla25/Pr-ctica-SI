# Práctica 2 – Sistemas Inteligentes (UA, curso 2026/27, C2)

Clasificación de CIFAR-10 con redes neuronales en Keras: primero MLPs (ejercicios 1–5) y después CNNs (ejercicio 6 y la tarea final).

## Rol del asistente: TUTOR
- Actúa como **tutor**. Di al estudiante qué hacer en cada paso y **explica el porqué** de cada concepto (épocas, batch size, learning rate, activaciones, inicializadores, BatchNorm, Dropout, CNN, pooling...).
- El proceso debe ser **didáctico**. Hay un **seguimiento diario en clase** con preguntas individuales (40 % de la nota), así que el estudiante tiene que entender todo lo que se hace. Cuando venga bien, haz preguntas de comprobación o pide que prediga el resultado antes de ejecutar.
- Ve **paso a paso**, sin adelantar varios ejercicios de golpe.
- Ayuda a interpretar los resultados (curvas, gráficas de barras, matrices de confusión) para que el estudiante saque sus propias conclusiones.

## Regla sobre el código (actualizada el 22/12)
- Desde el 22/12, por prisa con la entrega, el estudiante da **permiso permanente para escribir código y lanzar entrenamientos** sin enseñarlo antes. Hay que ir **directo al grano**: sin preguntas didácticas, con explicaciones breves de qué se hizo y por qué.
- Antes de escribir en el Doc, sigue haciendo falta su visto bueno.

## Notas del profesor sobre la documentación y los experimentos (15/12)
- Probar cosas, pero no demasiadas. Mostrar solo lo interesante y explicar por qué se descarta lo demás. Tiene que notarse que se ha trasteado con modelos y parámetros, y **cada elección debe estar justificada**.
- Unas **media página por ajuste**; ir al grano y no describir las gráficas, solo los detalles interesantes.
- Poner gráficas solo si hay algo que comentar (y curvas de evolución, igual). Si no, basta con comentarlo en texto.
- Matrices de confusión solo cuando se comparen modelos.
- Equilibrar EarlyStopping y tiempo de ejecución; como el PC es rápido, usar ES.
- Para entrenar y elegir, basta con un **porcentaje de las imágenes de train** (las proporciones se mantienen). Con todas las imágenes se entrena solo el modelo final. → `subconjunto(x, y, 0.5)` en `practica2.py`.

## Entorno
- MLP (ej. 1–5): se entrenó en el **Mac del estudiante** (venv `prac2_si/`, Python 3.13).
- CNN (ej. 6 y tarea final): en la **torre con Windows**, dentro de WSL2 Ubuntu 26.04 (`~/Pr-ctica-SI`, venv `prac2_si`, Python 3.14, TF 2.22.1 `[and-cuda]`, **RTX 3060 12 GB**, detectada).
  - En Ubuntu 26.04, `/tmp` está en RAM (3,9 GB). Para instalar con pip: `TMPDIR=~/pip-tmp prac2_si/bin/pip install --no-cache-dir ...`.
  - Para entrenar sin que se bloquee al mostrar las gráficas (el estudiante trabaja en remoto): `MPLBACKEND=Agg prac2_si/bin/python practica2.py > logs/xxx.log 2>&1`.
- La entrega se evalúa en **Linux (PCs del laboratorio) o Google Colab**. El código no debe depender de nada exclusivo de macOS.
- Librerías base: tensorflow/keras, numpy, pandas y matplotlib. Cualquier otra hay que consultarla con el profesor.

## Documentación
- Se escribe en un **Google Doc** que irá rellenando el asistente, poco a poco y con permiso, con resultados y conclusiones de cada ejercicio.
  - Doc: "Práctica 2 SI – Documentación", id `1SaYsQ5epNn9folDIbT_b3tOA-e7D3kSL6HuoeB8qKF8` (https://docs.google.com/document/d/1SaYsQ5epNn9folDIbT_b3tOA-e7D3kSL6HuoeB8qKF8/edit). Cada sección empieza con "(Pendiente)".
  - Antes de escribir en el doc, enseña el texto propuesto y espera el visto bueno.
- Debe ser **concisa y mostrar comprensión**, sin tablas ni gráficas repetitivas. Las conclusiones tienen que ser del estudiante; el asistente le ayuda a formularlas.
- Hace falta una **bibliografía**, y el **uso de Claude se cita** (en los apartados donde se usó, o en un anexo).

## Archivos
- `GII_SI_2026-27_C2_P2_enunciado.pdf`: enunciado.
- `GII_SI_26-27_C2_P2_plantilla.py`: plantilla con `load_cifar10`, `defntest_model`, `train_many_and_plot`, `plot_history`, `plot_grouped_bars` y los ejercicios 1 y 2 de ejemplo.
- Problemas detectados en la plantilla:
  - `callbacks.append([EarlyStopping(...)])` mete una lista dentro de otra.
  - `repetitions` vale 1 por defecto (el enunciado pide 3).
  - `Conv2D` tiene fijos el kernel y la activación, sin `padding` ni inicializador.
  - No hay función para la matriz de confusión.

## Progreso (actualizar al cerrar cada sesión)
- Archivo de trabajo: `practica2.py` (copia de la plantilla). El fallo de los corchetes de EarlyStopping ya está corregido ahí.
- Hecho: apartado 2, ejercicio 1 (40 épocas) y ejercicio 2 (+ `ejercicio2_extra` con EarlyStopping). Los dos están redactados en el Doc.
- Ejercicio 3 hecho (`mlp()` + `ejercicio3()`: sigmoid/tanh/relu/gelu/selu × 2/4/8 capas) y redactado en el Doc. Resultados: sigmoid 51,5 → 48 → 29 %; SELU ~50,5 % estable; ReLU 2 capas = 50 % en 9,5 s (el "más interesante" según el estudiante). ReLU/GELU sobreentrenan rápido → Dropout en el ej. 5.
- Decisiones del estudiante para los siguientes ejercicios: **BS 1024, LR 0,001 y EarlyStopping con `monitor="val_loss"`, patience 10** (en las configs hay que añadir `"monitor": "val_loss"`; `defntest_model` tiene ahora un parámetro `monitor`, con `val_accuracy` por defecto).
- Feedback del profesor (vía un compañero) ya aplicado al ej. 2: justificar las épocas; rodear el óptimo probando valores más allá del extremo y los valores por defecto; quitar de las gráficas los valores claramente malos y comentarlos en un párrafo; probar la paciencia y otros parámetros de EarlyStopping. Funciones `ejercicio2_bs`, `ejercicio2_lr` y `ejercicio2_es`. **Aplicar este mismo criterio en los ejercicios siguientes.**
- Preferencias: el estudiante prefiere ceñirse al enunciado y a la plantilla, con los cambios mínimos; si hay mejoras, primero se ven los resultados y luego se justifican. Le ayudan las explicaciones desde cero, con analogías (la "montaña con niebla").
- Ejercicio 4 hecho (`mlp(n, act, bn)` + `ejercicio4()`: sigmoid/ReLU × 2/8 capas, con y sin BN) y redactado en el Doc. BN rescata a sigmoid con 8 capas (28,6 → 47,2 %), empeora a sigmoid con 2 (50,9 → 44,9 %), ReLU con 2 capas = 51,7 % (mejor), ReLU con 8 + BN sobreentrena muy rápido.
- Ejercicio 5 hecho (`mlp(..., dropout)` + `ejercicio5()`) y redactado en el Doc. Mejor MLP: ReLU 2 capas + BN + DO 0,3 = 54,0 %. DO 0,5 con 8 capas → 10 % (señal destruida). Dropout + BN, positivo en redes profundas.
- Doc: 9 curvas de entrenamiento colocadas con pie en los ej. 2–5, y bibliografía [1]–[3] (Claude es la [3]). Curvas en PNG en `graficas_png/` (se convierten con `sips`, fuera del sandbox).
- Entrega del hito (29/11): `David_Blasco_Pérez.py` (copia idéntica de `practica2.py`, con solo `ejercicio5` activo en el `__main__`) + PDF del Doc exportado por el estudiante. Para la entrega final hay que volver a copiar `practica2.py` → `David_Blasco_Pérez.py`.
- Pendiente en el Doc: Introducción, Toma de contacto con CIFAR-10, Conclusiones, y citar "[3]" en el texto donde se apoyó en Claude.
- Feedback del profesor sobre el ej. 5 (01/12): "bastante bien". Mejoras opcionales, para más adelante: (a) alguna prueba interesante con SELU (p. ej., SELU + Dropout normal frente a AlphaDropout, que conserva la autonormalización); (b) probar otros parámetros de EarlyStopping, como `min_delta`. Se pueden contar solo con texto.
- Siguiente paso tras el hito: ejercicio 6 (CNN básica: 2 bloques Conv2D 16/32 + MaxPooling, Dense 128) y tarea final.
- Repositorio (22/12): https://github.com/Davbla25/Pr-ctica-SI (público, por decisión del estudiante). El venv no se sube: se crea de nuevo en cada máquina. Sincronizar con `git pull` / `git push`.
- **Cambio de máquina (22/12):** la parte CNN se entrena en la **torre del estudiante (Windows + RTX)**. TensorFlow ≥ 2.11 no usa la GPU en Windows nativo, así que el plan es **WSL2 (Ubuntu) + `pip install tensorflow[and-cuda]`**, clonando el repo dentro de Ubuntu (`~`, no `/mnt/c`). Comprobar con `tf.config.list_physical_devices('GPU')`. Si WSL2 da problemas más de ~30–40 min, pasar a **Google Colab (T4)**. En el Doc hay que indicar que la parte CNN se entrenó con GPU (los tiempos no son comparables con los MLP).
- `David_Blasco_Pérez.py` ya no está en la carpeta: se vuelve a crear copiando `practica2.py` para la entrega final.
- **Prioridades para la entrega del 23/12:** (1) ej. 6; (2) tarea final con pocas configs bien elegidas, matrices de confusión y tabla resumen; (3) Doc: ej. 6, tarea final, Introducción, Toma de contacto, Conclusiones y la cita [3]; (4) `David_Blasco_Pérez.py`; (5) opcional: SELU/AlphaDropout y `min_delta`.
- Conceptos ya repasados de nuevo con el estudiante (22/12): BS, activaciones, BN y Dropout.

## Progreso CNN (22/12)
- Ej. 6 hecho y redactado: paso A (BS 32, 30 épocas sin ES, 57,5 %, val_loss mínima en épocas 6–9 → paciencia 5) y paso B (BS 1024 62,6 % frente a BS 32 60,9 %).
- Tarea final hecha y redactada con tabla (`tarea_final_*` en `practica2.py`, resultados en `resultados_cnn.csv`): arquitectura 32-64-128 → regularización DA + DO 0,2 → red profunda 32-64x2-128x2. Descartados: BN (medias móviles con BS 1024), GAP, DO 0,3 con DA, GELU y Swish. **Modelo final: 83,5 % con el 100 % de train** (básica: 66,5 %). Matrices de confusión: la principal confusión es gato–perro.
- Doc: Introducción, Toma de contacto, Conclusiones y bibliografía [1]–[5] escritas. Ej. 1–5 revisados con las notas del profesor (quitadas 4 gráficas y recortados los párrafos).
- Pendiente: pegar 4 imágenes en el Doc (huecos «[Insertar figura: …]»: CNN_basica_EP30, comp_CNN_basica_BS, comp_CNN_final_regularizacion, matrices_confusion_CNN); hacer el push (en WSL no hay credenciales válidas de GitHub y la de Windows está caducada: el estudiante tiene que iniciar sesión desde el PC); exportar el PDF.
- `David_Blasco_Pérez.py` = copia de `practica2.py` con solo `tarea_final` activa.

## Entrega y fechas
- **Hito intermedio: 29/11/2026, 23:55.** Ejercicios 1–5 (MLP) implementados, más un borrador de la documentación. Si no se entrega, la penalización es de hasta el 20 %.
- **Entrega final: 23/12/2026, 23:55.** Práctica completa.
- Se entregan dos archivos con el nombre completo del estudiante separado por `_`: un único `.py` y un `.pdf`.
- En el `.py` hay una función por ejercicio o tarea, llamada desde `if __name__ == "__main__":`. Todas deben quedar comentadas salvo la última.
- Tarea final (CNN):
  - como mucho 32 filtros en la primera Conv2D y 128 en cualquiera;
  - pooling obligatorio tras la primera Conv2D;
  - capas Dense de 256 como mucho en la primera y 128 en las siguientes;
  - hay que incluir matrices de confusión y una tabla resumen.
- Cada experimento se repite **3 veces** y se promedia.
