"""
Resolución del Problema del Viajante (TSP) con D-Wave
Actividad 2 - Algoritmos Cuánticos - UNIR

Grafo:
  Nodos: 0, 1, 2, 3, 4
  Aristas y distancias:
    0-1: 3,  0-2: 5,  0-3: 4,  0-4: 2
    1-2: 3,  1-3: 4
    2-3: 1,  2-4: 6

Restricciones:
  - Posición 0: nodo 0 (inicio)
  - Posición 2: nodo 2 (ciudad fija intermedia)
  - Posición 4 → regreso a nodo 0
  - Todas las ciudades visitadas exactamente una vez
  Estructura del tour: 0 -> x -> 2 -> y -> z -> 0
"""

import numpy as np
import itertools
from collections import defaultdict

# ─────────────────────────────────────────────
# 1. DEFINICIÓN DEL GRAFO
# ─────────────────────────────────────────────
n_cities = 5
INF = 1e9

dist = np.full((n_cities, n_cities), INF)
np.fill_diagonal(dist, 0)

edges = [
    (0, 1, 3), (0, 2, 5), (0, 3, 4), (0, 4, 2),
    (1, 2, 3), (1, 3, 4),
    (2, 3, 1), (2, 4, 6),
]
for u, v, w in edges:
    dist[u][v] = w
    dist[v][u] = w

print("Matriz de distancias:")
print(dist)
print()

# ─────────────────────────────────────────────
# 2. FORMULACIÓN QUBO
# ─────────────────────────────────────────────
# x[i][p] = 1  si ciudad i se visita en posición p
# Índice lineal: idx(city, pos) = city * n_cities + pos
#
# Posiciones fijas:
#   pos 0 → ciudad 0   (inicio)
#   pos 2 → ciudad 2   (restricción del enunciado)

def idx(city, pos):
    return city * n_cities + pos

A = 500   # penalización restricciones duras
B = 1     # peso objetivo de distancia

Q = defaultdict(float)

# ── Restricción 1: cada posición tiene exactamente una ciudad ──
for p in range(n_cities):
    for i in range(n_cities):
        Q[(idx(i, p), idx(i, p))] -= A
        for j in range(i + 1, n_cities):
            Q[(idx(i, p), idx(j, p))] += 2 * A

# ── Restricción 2: cada ciudad aparece exactamente una vez ──
for i in range(n_cities):
    for p in range(n_cities):
        Q[(idx(i, p), idx(i, p))] -= A
        for q in range(p + 1, n_cities):
            Q[(idx(i, p), idx(i, q))] += 2 * A

# ── Restricción 3: ciudad 0 fijada en posición 0 ──
Q[(idx(0, 0), idx(0, 0))] -= 10 * A

# ── Restricción 4: ciudad 2 fijada en posición 2 ──
Q[(idx(2, 2), idx(2, 2))] -= 10 * A

# ── Objetivo: minimizar distancia total ──
for u in range(n_cities):
    for v in range(n_cities):
        if u == v or dist[u][v] >= INF:
            continue
        for p in range(n_cities):
            p_next = (p + 1) % n_cities
            Q[(idx(u, p), idx(v, p_next))] += B * dist[u][v]

print(f"QUBO generado: {len(Q)} términos")
print(f"Variables binarias: {n_cities**2}  ({n_cities} ciudades x {n_cities} posiciones)")

# ─────────────────────────────────────────────
# 3. RESOLUCIÓN CON D-WAVE
# ─────────────────────────────────────────────
try:
    from dwave.system import DWaveSampler, EmbeddingComposite
    sampler = EmbeddingComposite(DWaveSampler())
    use_dwave = True
    print("Usando D-Wave QPU")
except Exception:
    from neal import SimulatedAnnealingSampler
    sampler = SimulatedAnnealingSampler()
    use_dwave = False
    print("D-Wave no disponible, usando SimulatedAnnealingSampler (neal)")

num_reads = 1000
if use_dwave:
    response = sampler.sample_qubo(dict(Q), num_reads=num_reads, label="TSP_Act2")
else:
    response = sampler.sample_qubo(dict(Q), num_reads=num_reads)

# ─────────────────────────────────────────────
# 4. FUNCIONES AUXILIARES
# ─────────────────────────────────────────────

def normalize_sample(sample, n):
    """
    Convierte el sample a {int_index: 0/1} independientemente de si las
    claves son enteros (neal) o tuplas (D-Wave QPU).
    """
    first_key = next(iter(sample))
    if isinstance(first_key, tuple):
        return {city * n + pos: val for (city, pos), val in sample.items()}
    return dict(sample)


def decode_solution(sample, n):
    """
    Traduce el vector binario de la solución al orden de visita de ciudades.

    Parámetros
    ----------
    sample : dict  {int_index: 0/1}  (normalizado con normalize_sample)
    n      : int   número de ciudades

    Retorna
    -------
    route  : list[int] | None
        Lista de n ciudades en orden de visita,
        o None si la solución no es válida.
    """
    x = np.zeros((n, n), dtype=int)
    for var_idx, val in sample.items():
        city = var_idx // n
        pos  = var_idx % n
        if 0 <= city < n and 0 <= pos < n:
            x[city][pos] = val

    route = []
    for p in range(n):
        cities_at_p = [i for i in range(n) if x[i][p] == 1]
        if len(cities_at_p) != 1:
            return None
        route.append(cities_at_p[0])
    return route


def route_distance(route, dist_matrix):
    """Calcula la distancia total del tour (incluyendo vuelta al origen)."""
    total = 0.0
    n = len(route)
    for k in range(n):
        u = route[k]
        v = route[(k + 1) % n]
        d = dist_matrix[u][v]
        if d >= INF:
            return INF
        total += d
    return total

# ─────────────────────────────────────────────
# 5. EXTRACCIÓN DE LA MEJOR SOLUCIÓN
# ─────────────────────────────────────────────
best_route    = None
best_distance = INF
best_energy   = None

for sample, energy in response.data(['sample', 'energy']):
    normalized = normalize_sample(sample, n_cities)
    route = decode_solution(normalized, n_cities)

    if route is None:
        continue
    if route[0] != 0:    # posición 0 debe ser nodo 0
        continue
    if route[2] != 2:    # posición 2 debe ser nodo 2
        continue
    if len(set(route)) != n_cities:
        continue

    d = route_distance(route, dist)
    if d < best_distance:
        best_distance = d
        best_route    = route
        best_energy   = energy

# ─────────────────────────────────────────────
# 6. VERIFICACIÓN POR FUERZA BRUTA
# ─────────────────────────────────────────────
# Estructura: 0 -> x -> 2 -> y -> z -> 0
# x, y, z son permutaciones de {1, 3, 4}
others = [c for c in range(n_cities) if c not in (0, 2)]

bf_best_route = None
bf_best_dist  = INF

print("\n-- Verificación por fuerza bruta (estructura: 0->x->2->y->z->0) --")
print(f"{'Ruta':<44} {'Distancia':>10} {'Válida':>6}")
print("-" * 62)

for x in others:
    remaining = [c for c in others if c != x]
    for perm in itertools.permutations(remaining):
        y, z = perm
        route = [0, x, 2, y, z]
        d = route_distance(route, dist)
        valid = d < INF
        route_str = " -> ".join(str(c) for c in route) + " -> 0"
        dist_str  = str(int(d)) if valid else "inf"
        print(f"{route_str:<44} {dist_str:>10} {'Si' if valid else 'No':>6}")
        if valid and d < bf_best_dist:
            bf_best_dist  = d
            bf_best_route = route

bf_str = " -> ".join(str(c) for c in bf_best_route) + " -> 0"
print(f"\nÓptimo (bruta): {bf_str}  |  d = {int(bf_best_dist)}")

# ─────────────────────────────────────────────
# 7. RESULTADOS FINALES
# ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("RESULTADOS FINALES")
print("=" * 55)

if best_route is not None:
    tour_str = " -> ".join(str(c) for c in best_route) + " -> 0"
    print(f"Ruta óptima (D-Wave) : {tour_str}")
    print(f"Distancia total      : {int(best_distance)}")
    print(f"Energía QUBO         : {best_energy:.2f}")
    match = (best_route == bf_best_route)
    print(f"Coincide con bruta   : {'Si' if match else 'No'}")
else:
    print("No se encontró ruta válida con D-Wave/neal.")
    print("Prueba a aumentar num_reads o el parámetro A.")

print(f"\nÓptimo (bruta)       : {bf_str}  |  d = {int(bf_best_dist)}")
print("=" * 55)