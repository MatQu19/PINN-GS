# PINN-GS

Redes neuronales informadas por la física (PINNs) para el **sistema de Gray-Scott en estado estacionario en 2D**, implementadas con [JAX-PI](https://github.com/PredictiveIntelligenceLab/jaxpi). Incluye el problema directo, dos problemas inversos y la recuperación de la fórmula de un parámetro variable con SINDy.

Proyecto final del curso *Aprendizaje de Máquina Informado por Modelos Físicos* (PUC Chile) — Mateo Quezada.

## Problema

$$
\begin{aligned}
0 &= D_u\,\Delta u - u v^2 + F\,(1-u), \\
0 &= D_v\,\Delta v + u v^2 - (F+k)\,v
\end{aligned}
$$

en el dominio $[0, L]^2$ con borde Neumann ($\partial u/\partial n = \partial v/\partial n = 0$, recipiente cerrado). Se usan los parámetros del patrón "laberinto" de VisualPDE: $D_u = 2$, $D_v = 1$, $F = 0.037$, $k = 0.06$, con $L = N = 128$ y $h = 1$.

## Contenido del notebook (`Codigo_Final.ipynb`)

1. **Solución de referencia: Euler explícito.** Igual que VisualPDE, se integra la ecuación en el tiempo hasta el estado estacionario ($|R| < 10^{-8}$). Usa el Laplaciano de 5 puntos con borde Neumann (nodo fantasma reflejado con `np.pad(..., mode="reflect")`) y un paso estable $\Delta t = 0.12 < h^2/(4D) = 0.125$. Parte de $u = 1$, $v = 0$ con 6 parches de 20 × 20 y 1 % de ruido. Guarda la solución y 2000 puntos de entrenamiento en `datos_generados/solucion_euler.npz`.
2. **PINN directa.** Es la red de la ayudantía de JAX-PI, con los cambios mínimos: ModifiedMlp de 4 capas × 256, Fourier features (escala 10, 256), factorización de pesos y pesos `grad_norm` en vez de `ntk`. La pérdida junta los residuos de las dos ecuaciones, el borde Neumann y los 2000 datos de Euler, que fijan cuál de los muchos laberintos posibles se busca. Para evitar los saltos del error usa recorte del gradiente (norma 1), decaimiento de la tasa de aprendizaje y selección de los mejores parámetros con una pérdida de validación.
3. **Problema inverso (4 parámetros).** Estima $D_u$, $D_v$, $F$ y $k$ a partir de 1000 observaciones de $v$ y 100 de $u$, con 2 % de ruido. Los parámetros se entrenan como $\log$ junto con la red, que es más chica (128 neuronas). El residuo se escala por una constante fija (0.1), porque $F + k$ es desconocido.
4. **$F(x, y)$ variable.** El mismo Euler genera una referencia con $F = 0.030 + 0.015\,y/L$. Una segunda red pequeña ($2 \to 32 \to 32 \to 1$, tanh) entrega $\log F$ y se entrena junto con la red de $(u, v)$. $D_u$, $D_v$ y $k$ se suponen conocidos. La regularización $\lambda\,\overline{|\nabla \log F|^2}$, con $\lambda = 10^{-3}$ fijo (excluido de `grad_norm`), evita que $F$ se sobreajuste al ruido.
5. **SINDy sobre el $F$ estimado.** Recupera la fórmula de $F(x, y)$ a partir del campo que entrega la red. Usa una biblioteca de polinomios de Legendre $P_i(x)\,P_j(y)$ hasta grado 3 (10 candidatos, ortogonales en $[-1, 1]$) y STLSQ con un barrido de umbrales. Se ignora el 10 % de arriba y de abajo del dominio, donde la red tiene más error.

## Resultados principales

| Caso | Resultado |
|---|---|
| PINN directa | Error L2 relativo: $u$ 0.13 %, $v$ 0.24 % |
| Inverso, 4 parámetros | $F$ 0.0373 (0.8 %), $k$ 0.0599 (0.1 %), $D_u$ 1.87 (6.5 %), $D_v$ 0.943 (5.7 %); $u$ 1.5 %, $v$ 2.2 % |
| Inverso, cociente $D_u/D_v$ | 1.983 frente a 2 (0.8 %) |
| Campo $F(x, y)$ | Error L2 relativo de $F$: 3.4 % (suponer $F$ constante da 13.3 %); $u$ 1.5 %, $v$ 2.2 % |
| SINDy | $F = 0.0313 + 0.0132\,y$ (verdadero: $0.030 + 0.015\,y$), 2 de 10 términos, error de $F$ 1.8 % |

Observaciones:
- **$D_u$ y $D_v$ quedan ambos ~6 % bajo, pero su cociente sale casi exacto.** El patrón fija bien la razón de difusión, que es la que controla la inestabilidad de Turing, y deja libre parte de su escala absoluta.
- **Regularización del campo $F$.** Sin ella aparece una banda diagonal falsa; con $\lambda$ demasiado grande, $F$ queda plano. El barrido de $\lambda$ se hizo en pruebas previas con otra referencia.
- **Legendre en vez de potencias.** En $[0, 1]$, $y$, $y^2$ e $y^3$ están muy correlacionadas y SINDy daba una fórmula con $y^2$ e $y^3$. La base ortogonal, sobre una grilla uniforme, recupera la forma lineal correcta.

## Requisitos e instalación

Python 3.11 o más nuevo, con `numpy`, `matplotlib`, `jax`, `flax`, `optax` y `ml_collections`. JAX-PI se instala desde GitHub. Su módulo `jaxpi.samplers` importa `torch`, así que también hay que instalarlo (basta la versión para CPU):

```bash
git clone https://github.com/PredictiveIntelligenceLab/jaxpi.git
git -C jaxpi checkout f944a0cd03c7f35a239955505d83bbdc5a07f831   # versión usada en el proyecto
pip install ./jaxpi torch
pip install -U "flax>=0.12.8" optax
```

La celda de instalación del notebook hace lo mismo.

## Cómo correrlo

Corre el notebook de arriba a abajo; cada parte usa clases y variables de las anteriores.

- **Guardado automático.** Cada solución de Euler y cada red entrenada se guarda al terminar. Al volver a correr, si el archivo existe se carga en vez de recalcularse. Para recalcular algo, borra su archivo.
- **Tiempos aproximados en un MacBook (CPU).** Euler ~80 s por solución (unos 540 000 pasos). La PINN directa (10 000 pasos) es la parte más lenta, del orden de 20 minutos. Las redes del problema inverso (8000 pasos) y de $F$ variable (12 000 pasos) usan menos puntos por paso.
- **Corridas largas en Mac.** Deja el computador enchufado y evita que se suspenda, por ejemplo con `caffeinate -i` en la Terminal.

## Archivos generados

| Archivo | Contenido |
|---|---|
| `datos_generados/solucion_euler.npz` | Referencia de Euler ($F$ constante): grilla, $u$, $v$, parámetros y los 2000 puntos de entrenamiento |
| `datos_generados/solucion_euler_F_variable.npz` | Referencia de Euler con $F(y)$ variable, más el campo $F$ |
| `resultados_guardados/red_directa.pkl` | Mejores parámetros, paso y historial de la PINN directa |
| `resultados_guardados/red_inversa.pkl` | Ídem para el problema inverso |
| `resultados_guardados/red_F_variable.pkl` | Ídem para el caso con $F$ variable |

Los demás archivos de esas carpetas (`gray_scott_*.npz`, `newton_*.pkl`, `pinn_*.pkl`, `euler_explicito.pkl`) son de una versión anterior que usaba Newton como referencia, y el notebook actual no los usa. Las dos carpetas están en `.gitignore`.

## Trabajo futuro

**Funciones $F$ más complejas.** El caso probado es un $F$ lineal en $y$. Para ver qué tan lejos llega el enfoque convendría probar:
- $F$ que varíe en las dos direcciones, por ejemplo $F(x, y) = a + b\,x + c\,y + d\,xy$.
- Formas no polinomiales: una alimentación central gaussiana, una variación sinusoidal o una zona con un salto brusco (dos regiones con $F$ distinto). Esto pondría a prueba la regularización de suavidad, que tiende a redondear los saltos.
- Variaciones de $F$ que crucen regímenes de patrón (manchas, laberinto, uniforme), donde $F$ deja menos huella en los datos.
- Estimar $F(x, y)$ junto con $D_u$, $D_v$ y $k$, en vez de suponerlos conocidos.

**Integración de SINDy con PINNs.** Hoy se usan en dos etapas: primero la PINN estima $F$ y después SINDy busca su fórmula. Algunas formas de integrarlos más:
- **Entrenamiento conjunto.** Reemplazar la red de $F$ por $F = \Theta(x, y)\,\xi$ dentro de la pérdida de la PINN, con una penalización de dispersión sobre $\xi$. Se puede alternar entre pasos de Adam para la red y pasos de STLSQ para $\xi$, al estilo de PINN-SR (Chen, Liu y Sun, 2021).
- **Ciclo de refinamiento.** Fijar $F$ a la fórmula que encontró SINDy, volver a entrenar la PINN y comprobar si el residual y el ajuste a los datos se mantienen o mejoran. Si empeoran, la fórmula está incompleta.
- **Descubrir el término de reacción completo.** Usar las derivadas de la red de $(u, v)$ (que son suaves gracias a la PINN) para que SINDy identifique toda la cinética, con una biblioteca como $\{1, u, v, uv, uv^2, u^2v, \dots\}$, en vez de suponer la forma de Gray-Scott.
- **Elegir el umbral sin conocer la respuesta.** Aquí el umbral se eligió comparando con el $F$ verdadero. En un caso real habría que usar validación cruzada, criterios de información (AIC o BIC) o ensambles de SINDy, y medir la estabilidad de los términos elegidos frente al ruido.
- **Bibliotecas más ricas.** Agregar funciones no polinomiales (exponenciales, gaussianas, senos) para representar los $F$ complejos de arriba, cuidando que sigan bien condicionadas.

## Referencias

- J. E. Pearson, *Complex patterns in a simple system*, Science 261(5118), 189–192 (1993).
- B. J. Walker, A. K. Townsend, A. K. Chudasama, A. L. Krause, *VisualPDE: rapid interactive simulations of partial differential equations*, Bulletin of Mathematical Biology 85, 113 (2023). Gray-Scott: https://visualpde.com/nonlinear-physics/gray-scott.html
- M. Raissi, P. Perdikaris, G. E. Karniadakis, *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations*, Journal of Computational Physics 378, 686–707 (2019).
- S. Wang, Y. Teng, P. Perdikaris, *Understanding and mitigating gradient flow pathologies in physics-informed neural networks*, SIAM Journal on Scientific Computing 43(5), A3055–A3081 (2021).
- M. Tancik et al., *Fourier features let networks learn high frequency functions in low dimensional domains*, NeurIPS 33 (2020).
- S. Wang, S. Sankaran, H. Wang, P. Perdikaris, *An Expert's Guide to Training Physics-informed Neural Networks*, arXiv:2308.08468 (2023). JAX-PI: https://github.com/PredictiveIntelligenceLab/jaxpi
- S. L. Brunton, J. L. Proctor, J. N. Kutz, *Discovering governing equations from data by sparse identification of nonlinear dynamical systems*, PNAS 113(15), 3932–3937 (2016).
- Z. Chen, Y. Liu, H. Sun, *Physics-informed learning of governing equations from scarce data*, Nature Communications 12, 6136 (2021). https://doi.org/10.1038/s41467-021-26434-1
- Y. Feng, N. M. Mangan, M. Jayadharan, *Ill-conditioning in dictionary-based dynamic-equation learning: a systems biology case study*, arXiv:2603.11330 (2026).
