# Detector de "Ofertas Ocultas"

## Que es

Una herramienta visual en Streamlit que analiza propiedades del archivo `properati_ml.csv` y detecta posibles **ofertas ocultas**: propiedades cuyo precio publicado parece estar por debajo de comparables similares.

La app compara cada propiedad contra otras del mismo tipo, banda de superficie y cantidad de ambientes. Luego estima un precio esperado y calcula el descuento potencial.

## Valor comercial

Ayuda a una empresa inmobiliaria a priorizar oportunidades comerciales. En lugar de revisar miles de propiedades manualmente, el asesor puede ver un ranking de inmuebles con posible descuento, ahorro estimado y ubicación.

Esto sirve para:

- Detectar propiedades subvaloradas.
- Priorizar llamadas o visitas.
- Justificar oportunidades frente a compradores.
- Dar una primera lectura de mercado con datos.

## Valor agregado

La herramienta no solo muestra datos: convierte el CSV en una accion comercial. Entrega KPIs, gráficos, mapa, ranking y una metodología explicable para que el usuario entienda por qué una propiedad fue marcada como oportunidad.

También incluye una sección de validación de hipótesis. Ahí se explican posibles falsos positivos, posibles falsos negativos, casos frontera y la relación entre precio, superficie y volumen de propiedades. Como el dataset no trae precio final de cierre ni una etiqueta real de oportunidad, estos casos se presentan como señales de revisión, no como verdades definitivas.

## Como explicar falsos positivos y falsos negativos

- **Posible falso positivo:** la herramienta marca una propiedad como oportunidad, pero puede requerir cautela porque hay pocos comparables o porque una referencia más amplia no confirma el descuento.
- **Posible falso negativo:** la herramienta no marca una propiedad, pero podría merecer revisión porque quedó cerca del umbral o porque otra referencia sí la ve barata.
- **Caso frontera:** propiedad muy cerca del umbral de decisión; un pequeño cambio en el criterio puede cambiar si se clasifica como oportunidad.

## Como ejecutarla

1. Instala dependencias:

```bash
pip install -r requirements.txt
```

2. Ejecuta la app:

```bash
streamlit run app.py
```

3. Abre el enlace local que Streamlit muestra en la terminal.

## Archivos

- `app.py`: aplicación visual.
- `properati_ml.csv`: data usada por defecto.
- `requirements.txt`: librerías necesarias.

## Nota importante

Esta app es una demo analítica. No reemplaza una tasación profesional porque el dataset no incluye variables como barrio, estado del inmueble, amenities, fecha de publicación o precio final de cierre.
