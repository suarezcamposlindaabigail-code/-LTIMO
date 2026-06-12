"""
solver_cvrp.py
================================================================
Resolutor del problema CVRP (Vehicle Routing Problem con
Capacidad y ENTREGAS DIVIDIDAS) para Florida Bebidas - Provincia
de Cartago.

Como la demanda de varios cantones (p.ej. Cartago = 124 pallets)
supera la capacidad de un camion (24 pallets), un mismo canton
debe ser visitado por VARIOS viajes (split delivery). Para
modelarlo con un CVRP clasico de una sola visita por nodo, cada
canton se "expande" en N_i nodos de entrega (uno por viaje
necesario), todos en la misma ubicacion geografica y con
distancia 0 entre ellos, repartiendo la demanda total en cargas
<= Q.

Sobre ese conjunto expandido se resuelve el modelo de dos indices:

  - Conservacion de flujo:        Camion entra - Camion sale = 0
  - Balance de carga acumulada:   u_j >= u_i + d_j - M(1-x_ij)
  - Capacidad del camion:         d_i <= u_i <= Q
  - Flota (Big-M sobre el CD):    sum x[0,j] <= K
================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pulp


@dataclass
class CVRPResult:
    status: str
    objective_km: float
    arcs: list[tuple[int, int]]
    routes: list[list[int]]          # rutas en nodos expandidos
    routes_real: list[list[int]]     # rutas mapeadas a nodos reales (cantones)
    route_loads: list[float]
    route_km: list[float]
    n_vehicles: int


def _split_demand(demand: float, capacity: float) -> list[float]:
    """Divide una demanda total en cargas <= capacity (lo mas parejo posible)."""
    if demand <= 0:
        return []
    n_loads = max(1, int(-(-demand // capacity)))  # ceil
    base = demand / n_loads
    loads = [base] * n_loads
    diff = demand - sum(loads)
    loads[0] += diff
    return loads


def _build_expanded_problem(
    demand: dict[int, float], capacity: float
) -> tuple[dict[int, float], dict[int, int], dict[int, list[int]]]:
    """
    Expande cada canton con demanda > 0 en uno o mas nodos virtuales
    (uno por viaje necesario), cada uno con carga <= capacity.

    Devuelve:
      - exp_demand: {nodo_virtual: carga}
      - node_to_real: {nodo_virtual: canton_real}
      - real_to_nodes: {canton_real: [nodos_virtuales]}
    """
    exp_demand: dict[int, float] = {}
    node_to_real: dict[int, int] = {}
    real_to_nodes: dict[int, list[int]] = {}

    next_id = 1
    for canton, dem in demand.items():
        loads = _split_demand(dem, capacity)
        real_to_nodes[canton] = []
        for load in loads:
            vid = next_id
            next_id += 1
            exp_demand[vid] = load
            node_to_real[vid] = canton
            real_to_nodes[canton].append(vid)

    return exp_demand, node_to_real, real_to_nodes


def _expand_dist(
    dist: dict[tuple[int, int], float], node_to_real: dict[int, int]
) -> dict[tuple[int, int], float]:
    """Construye la matriz de distancias sobre el conjunto expandido (0 = CD)."""
    nodes = [0] + list(node_to_real.keys())
    exp_dist: dict[tuple[int, int], float] = {}
    for i in nodes:
        ri = 0 if i == 0 else node_to_real[i]
        for j in nodes:
            if i == j:
                continue
            rj = 0 if j == 0 else node_to_real[j]
            if ri == rj:
                exp_dist[(i, j)] = 0.0
            else:
                exp_dist[(i, j)] = dist[(ri, rj)]
    return exp_dist


def _extract_routes(arcs: list[tuple[int, int]], depot: int = 0) -> list[list[int]]:
    """Reconstruye las rutas (secuencias de nodos) a partir de los arcos x[i,j]=1."""
    next_node: dict[int, int] = {}
    for i, j in arcs:
        if i == depot:
            continue
        next_node[i] = j

    starts = [j for (i, j) in arcs if i == depot]
    routes = []
    for start in starts:
        route = [depot, start]
        current = start
        visited = {start}
        while current != depot:
            nxt = next_node.get(current)
            if nxt is None or (nxt in visited and nxt != depot):
                break
            route.append(nxt)
            if nxt == depot:
                break
            visited.add(nxt)
            current = nxt
        routes.append(route)
    return routes


def solve_cvrp(
    demand: dict[int, float],
    dist: dict[tuple[int, int], float],
    capacity: float = 24,
    n_vehicles_max: int | None = None,
    time_limit_s: int = 60,
    msg: bool = False,
) -> CVRPResult:
    """
    Resuelve el CVRP con entregas divididas para cantones cuya demanda
    supere la capacidad del camion.

    Parameters
    ----------
    demand : dict {canton_real: demanda_total}, sin incluir el deposito (0)
    dist   : dict {(i, j): distancia_km} sobre nodos REALES (0..n)
    capacity : capacidad maxima por camion (pallets)
    n_vehicles_max : flota maxima disponible (None = cota automatica)
    """
    exp_demand, node_to_real, real_to_nodes = _build_expanded_problem(demand, capacity)
    exp_dist = _expand_dist(dist, node_to_real)

    nodos_virtuales = sorted(exp_demand.keys())
    nodos = [0] + nodos_virtuales

    if n_vehicles_max is None:
        n_vehicles_max = len(nodos_virtuales)

    big_m = capacity + (max(exp_demand.values()) if exp_demand else 0)

    prob = pulp.LpProblem("CVRP_Cartago", pulp.LpMinimize)

    arcs = [(i, j) for i in nodos for j in nodos if i != j]
    x = pulp.LpVariable.dicts("x", arcs, cat="Binary")
    u = pulp.LpVariable.dicts("u", nodos_virtuales, lowBound=0, upBound=capacity)

    # Objetivo: minimizar distancia total
    prob += pulp.lpSum(exp_dist[(i, j)] * x[(i, j)] for (i, j) in arcs)

    # (R1) Cada nodo virtual tiene exactamente una entrada
    for j in nodos_virtuales:
        prob += pulp.lpSum(x[(i, j)] for i in nodos if i != j) == 1

    # (R2) Cada nodo virtual tiene exactamente una salida
    for i in nodos_virtuales:
        prob += pulp.lpSum(x[(i, j)] for j in nodos if j != i) == 1

    # (R3) Conservacion de flujo: Camion entra - Camion sale = 0
    for i in nodos_virtuales:
        entrada = pulp.lpSum(x[(j, i)] for j in nodos if j != i)
        salida = pulp.lpSum(x[(i, j)] for j in nodos if j != i)
        prob += entrada - salida == 0

    # (R4) Flota: salidas del deposito <= K ; entradas == salidas
    salidas_dep = pulp.lpSum(x[(0, j)] for j in nodos_virtuales)
    entradas_dep = pulp.lpSum(x[(i, 0)] for i in nodos_virtuales)
    prob += salidas_dep <= n_vehicles_max
    prob += entradas_dep == salidas_dep

    # (R5) Balance de carga acumulada (Big-M, elimina subtours)
    for i in nodos:
        for j in nodos_virtuales:
            if i == j:
                continue
            if i == 0:
                prob += u[j] >= exp_demand[j] - big_m * (1 - x[(0, j)])
            else:
                prob += u[j] >= u[i] + exp_demand[j] - big_m * (1 - x[(i, j)])

    # (R6) Capacidad: demanda_i <= u_i <= Q
    for i in nodos_virtuales:
        prob += u[i] >= exp_demand[i]
        prob += u[i] <= capacity

    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit_s)
    prob.solve(solver)

    status = pulp.LpStatus[prob.status]

    chosen_arcs = [
        (i, j) for (i, j) in arcs
        if pulp.value(x[(i, j)]) is not None and pulp.value(x[(i, j)]) > 0.5
    ]
    routes = _extract_routes(chosen_arcs, depot=0)

    routes_real: list[list[int]] = []
    for r in routes:
        real_route = [0 if n == 0 else node_to_real[n] for n in r]
        collapsed = [real_route[0]]
        for node in real_route[1:]:
            if node != collapsed[-1]:
                collapsed.append(node)
        routes_real.append(collapsed)

    route_loads = [sum(exp_demand[n] for n in r if n != 0) for r in routes]
    route_km = [
        sum(exp_dist[(r[k], r[k + 1])] for k in range(len(r) - 1)) for r in routes
    ]

    objective_value = pulp.value(prob.objective) or 0.0

    return CVRPResult(
        status=status,
        objective_km=objective_value,
        arcs=chosen_arcs,
        routes=routes,
        routes_real=routes_real,
        route_loads=route_loads,
        route_km=route_km,
        n_vehicles=len(routes),
    )


def build_dist_dict(dist_matrix: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Convierte un DataFrame (filas/columnas = nodos) en dict {(i,j): km}."""
    d = {}
    for i in dist_matrix.index:
        for j in dist_matrix.columns:
            if i != j:
                d[(int(i), int(j))] = float(dist_matrix.loc[i, j])
    return d
