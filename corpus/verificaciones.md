# Consultas en paralelo
El cliente puede pedir un lote de hasta 32 identificadores mediante POST /batch. Se usan hasta cuatro trabajadores en paralelo. Cada lectura tiene 250 milisegundos y el lote completo dispone de cinco segundos. El servidor conserva el orden original. Si un dato falta devuelve missing; si se supera el tiempo devuelve timeout y se mantienen los demás resultados.
