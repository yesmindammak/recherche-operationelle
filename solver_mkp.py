from gurobipy import Model, GRB

def solve_mkp(values, weights, capacities, risk=None, alpha=0):
    n = len(values)
    m = len(capacities)

    model = Model("MKP")

    # Variables binaires
    x = model.addVars(n, vtype=GRB.BINARY, name="x")

    # Fonction objectif multicritère (valeur - alpha * risque)
    if risk:
        model.setObjective(
            sum(values[i] * x[i] for i in range(n)) -
            alpha * sum(risk[i] * x[i] for i in range(n)),
            GRB.MAXIMIZE
        )
    else:
        model.setObjective(sum(values[i] * x[i] for i in range(n)), GRB.MAXIMIZE)

    # Contraintes de capacité
    for k in range(m):
        model.addConstr(
            sum(weights[k][i] * x[i] for i in range(n)) <= capacities[k],
            name=f"cap_{k}"
        )

    # Exemple de contrainte logique
    # x1 + x2 <= 1
    if n >= 2:
        model.addConstr(x[0] + x[1] <= 1)

    # x3 <= x4
    if n >= 4:
        model.addConstr(x[2] <= x[3])

    model.optimize()

    selected = [i for i in range(n) if x[i].X > 0.5]
    return model.ObjVal, selected
