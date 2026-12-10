# PINN-GS

Redes neuronales informadas por la física (PINNs) para el **sistema de Gray-Scott en estado estacionario en 2D**, implementadas con [JAX-PI](https://github.com/PredictiveIntelligenceLab/jaxpi).

Proyecto final del curso *Aprendizaje de Máquina Informado por Modelos Físicos* (PUC Chile) — Mateo Quezada.

## Problema

$$
\begin{aligned}
0 &= D_u\,\Delta u - u v^2 + F\,(1-u), \\
0 &= D_v\,\Delta v + u v^2 - (F+k)\,v
\end{aligned}
$$

en el dominio $[0, L]^2$ con borde Neumann (flujo nulo). Se usan los parámetros del patrón "laberinto" de VisualPDE: $D_u = 2$, $D_v = 1$, $F = 0.037$, $k = 0.06$, con $L = 128$.

## Contenido del notebook (`Codigo_Final.ipynb`)

1. **Solución de referencia (Newton).** Diferencias finitas de 5 puntos y continuación pseudo-transitoria: pasos de Euler implícito, cada uno resuelto con Newton y con $\Delta t$ creciente, y Newton puro al final. Parte de una condición inicial de parches aleatorios, así que no necesita suponer la forma de la solución.
2. **PINN directa.** Ajusta $(u, v)$ a la solución de referencia (2000 puntos de datos) más los residuos de las ecuaciones y la condición de borde. Usa MLP modificada, Fourier features, factorización de pesos, pesos `grad_norm`, recorte de gradiente y selección de los mejores parámetros con una pérdida de validación.
3. **Problema inverso.** Estima $D_u$, $D_v$, $F$ y $k$ a partir de 1000 observaciones de $v$ y 100 de $u$, con 2 % de ruido. Los parámetros se entrenan como $\log$ junto con la red. En el diccionario `estimar` se elige qué parámetros estimar.
4. **$F(x, y)$ variable.** Estima un campo completo $F(x, y)$ con una segunda red pequeña y regularización de Tikhonov sobre $|\nabla \log F|^2$.

## Resultados principales

| Caso | Resultado |
|---|---|
| Inverso, solo $F$ y $k$ (solo se observa $v$) | $F$: 0.25 % de error, $k$: 0.12 % |
| Inverso, 4 parámetros ($v$ + 100 obs. de $u$) | $D_u$: 1.8 %, $D_v$: 4.4 %, $F$: 0.8 %, $k$: 0.6 % |
| Campo $F(x, y)$ (de 0.030 a 0.045) | Error L2 relativo de $F$: 3.3 % (suponer $F$ constante da 14 %) |

Hallazgos que se discuten en el notebook:
- **Tamaño de la red en el problema inverso.** Con la red grande (256 neuronas), la red aprende el ruido y sesga los parámetros. Con 128 neuronas el sesgo desaparece.
- **Solo $v$ no alcanza para 4 parámetros.** Con los 4 desconocidos, la PINN deriva hacia combinaciones equivocadas de parámetros. Una prueba con Newton muestra que los datos sí los distinguen. Agregar 100 observaciones de $u$ elimina la deriva.
- **Regularización del campo $F$.** Sin ella, la red de $F$ crea estructuras falsas para compensar el ruido.

## Requisitos e instalación

Python 3.11 o más nuevo, con `numpy`, `scipy`, `matplotlib`, `jax`, `flax`, `optax` y `ml_collections`. JAX-PI se instala desde GitHub. Su módulo `jaxpi.samplers` importa `torch`, así que también hay que instalarlo (basta la versión para CPU):

```bash
git clone https://github.com/PredictiveIntelligenceLab/jaxpi.git
git -C jaxpi checkout f944a0cd03c7f35a239955505d83bbdc5a07f831   # versión usada en el proyecto
pip install ./jaxpi torch
pip install -U "flax>=0.12.8" optax
```

La celda de instalación del notebook hace lo mismo.

## Cómo correrlo

Corre el notebook de arriba a abajo. Las celdas de las Partes 2 y 3 usan clases y variables definidas en las anteriores.

- **Guardado automático.** Las soluciones de Newton y los pesos de las redes entrenadas se guardan en `resultados_guardados/`. Cada parte revisa si existe un resultado calculado con la misma configuración: si existe lo carga en segundos, y si no, lo calcula y lo guarda. Los interruptores `RECALCULAR_NEWTON` y `REENTRENAR_*` fuerzan un recálculo.
- **Tamaño del dominio.** `L` y `N` se cambian al inicio de la celda de Newton, y la PINN ajusta sola la escala de Fourier, los puntos de colocación y la cantidad de datos. Los resultados de arriba son con $L = N = 128$. Con dominios más grandes, Newton puede no converger: hay más defectos en el patrón, que tardan mucho en asentarse.
- **Tiempos aproximados en un MacBook (CPU).** Newton ~1 min por solución; PINN directa ~2 min cada 1000 pasos; problema inverso ~3 min; $F(x, y)$ ~4 min. En Colab con GPU debería ser más rápido.
- **Corridas largas en Mac.** Deja el computador enchufado y evita que se suspenda, por ejemplo con `caffeinate -i` en la Terminal.

## Archivos generados

| Archivo | Contenido |
|---|---|
| `gray_scott_laberinto.npz` | Solución de referencia ($F$ constante) usada como datos |
| `gray_scott_observaciones.npz` | Observaciones ruidosas del problema inverso |
| `gray_scott_F_variable.npz` | Solución de referencia con $F(y)$ variable |
| `resultados_guardados/*.pkl` | Soluciones de Newton y pesos de las redes, con su configuración |

## Referencias

- S. Wang, S. Sankaran, H. Wang, P. Perdikaris, *An Expert's Guide to Training Physics-informed Neural Networks*, arXiv:2308.08468 (2023).
- JAX-PI: https://github.com/PredictiveIntelligenceLab/jaxpi
- J. E. Pearson, *Complex patterns in a simple system*, Science 261, 189–192 (1993).
- VisualPDE, Gray-Scott: https://visualpde.com/nonlinear-physics/gray-scott.html
