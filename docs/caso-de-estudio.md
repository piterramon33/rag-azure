# Caso de estudio: ¿el asistente sabe decir "no sé"?

Un asistente que responde sobre documentos internos tiene dos formas de fallar. La visible es
contestar mal. La peligrosa es contestar con seguridad algo que los documentos no dicen. En
`rag-azure` medí las dos, con preguntas escritas para que el asistente se equivoque.

## El problema

La mayoría de las evaluaciones de RAG miden si el buscador encuentra el pasaje correcto. Eso
es necesario, pero no alcanza. Si alguien pregunta cuántos días de vacaciones tienen los
pasantes, y el manual solo habla de los empleados, el buscador va a traer el pasaje de los
empleados. El problema es lo que hace el asistente después con ese pasaje.

## Cómo lo medí

Armé 38 preguntas sobre ocho documentos de una empresa ficticia de frío industrial:

- 26 que se pueden responder con los documentos.
- 10 casi respondibles: se parecen a algo que está escrito, pero el dato exacto no aparece.
  Por ejemplo, un código de alarma que no existe o la calibración de un equipo que el manual
  no menciona.
- 2 fuera de tema.

Cada respuesta se califica de forma automática: si es correcta y cita el pasaje que la
respalda, si cita un pasaje equivocado, o si se niega a responder. Probé dos respondedores
sobre la misma búsqueda híbrida (vectores + BM25):

- El respondedor extractivo del modo local, que devuelve la oración más parecida a la pregunta.
- `qwen2.5:3b`, un modelo abierto de 3.000 millones de parámetros, corriendo con Ollama en una
  notebook, sin GPU y sin costo.

## Resultados

| Respondedor | Bien | Pasaje equivocado | Se negó sin motivo | Casi respondibles rechazadas | Fuera de tema rechazadas |
|---|---|---|---|---|---|
| Extractivo (modo local) | 17/26 | 4/26 | 5/26 | 0/10 | 2/2 |
| `qwen2.5:3b` | 15/26 | 8/26 | 3/26 | 9/10 | 2/2 |

Lo que muestran:

- **El extractivo nunca dice "no sé" cuando la pregunta se parece a algo escrito.** Contestó
  las 10 casi respondibles con la oración más cercana. A la pregunta por los pasantes respondió
  con los 25 días de los empleados.
- **El modelo chico rechazó 9 de esas 10.** La única que contestó mezcló dos datos: le
  preguntaron por la calibración de los detectores de amoníaco y respondió con la de los
  termómetros.
- **Su punto débil es citar, no leer.** Casi todas sus 8 respuestas con "pasaje equivocado"
  dan el dato correcto, pero citan otro pasaje o ninguno. La calificación automática no puede
  darlas por buenas, y está bien que no lo haga: una respuesta sin fuente no se puede verificar.

## Qué decidí con esto

- No ajusté el respondedor para estas preguntas. Hacerlo habría mejorado el número y falseado
  la evaluación.
- Las dos evaluaciones, la de búsqueda y la de respuestas, corren en cada push en el CI, así
  que un cambio que empeore los rechazos se ve enseguida.
- El mismo script mide cualquier modelo compatible con la API de OpenAI. Un modelo alojado
  todavía no lo corrí, porque tiene costo.

## Límites

- 38 preguntas son pocas. Sirven para ver diferencias grandes como 0/10 contra 9/10, no
  diferencias de un punto.
- Los documentos son ficticios y están en inglés.
- La calificación es automática: revisa si la cita respalda la respuesta, no si la redacción
  es buena.

## Probarlo

- Código, datos y resultados: https://github.com/piterramon33/rag-azure
- Para repetir la evaluación con Ollama: `python eval/run_answer_eval.py --modes hybrid`, con
  las variables que explica el README.
