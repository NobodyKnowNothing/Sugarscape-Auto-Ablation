import math
import numpy as np

def init(env, rng):
    pop = env["initial_population"]
    state = {
        "sugar_grid": np.array(env["landscape"][0], dtype=float),
        "spice_grid": np.array(env["landscape"][1], dtype=float),
        "cap_sugar": np.array(env["landscape"][0], dtype=float),
        "cap_spice": np.array(env["landscape"][1], dtype=float),
        "pos": np.zeros((pop, 2), dtype=int),
        "res": np.zeros((pop, 2), dtype=float),
        "met": np.zeros((pop, 2), dtype=float),
        "vis": np.zeros(pop, dtype=int),
        "alive": np.ones(pop, dtype=bool),
        "occ": np.full((50, 50), -1, dtype=int),
        "env": env,
        "rng": rng,
        "exchanges": []
    }
    
    for i in range(pop):
        while True:
            x, y = rng.integers(0, 50, size=2)
            if state["occ"][x, y] == -1:
                state["occ"][x, y] = i
                state["pos"][i] = [x, y]
                break
        state["res"][i] = [float(rng.integers(env["endowment_min"], env["endowment_max"], endpoint=True)),
                           float(rng.integers(env["endowment_min"], env["endowment_max"], endpoint=True))]
        state["met"][i] = [float(rng.integers(env["metabolism_min"], env["metabolism_max"], endpoint=True)),
                           float(rng.integers(env["metabolism_min"], env["metabolism_max"], endpoint=True))]
        state["vis"][i] = rng.integers(env["vision_min"], env["vision_max"], endpoint=True)
    return state

def get_welfare(res, met):
    tm = sum(met)
    return (res[0] ** (met[0] / tm)) * (res[1] ** (met[1] / tm))

def get_mrs(res, met):
    return (res[1] / met[1]) / (res[0] / met[0])

def step(state, rng):
    env, sugar_grid, spice_grid = state["env"], state["sugar_grid"], state["spice_grid"]
    cap_s, cap_p, occ = state["cap_sugar"], state["cap_spice"], state["occ"]
    res, met, vis, alive, pos = state["res"], state["met"], state["vis"], state["alive"], state["pos"]
    
    state["exchanges"] = []
    reg = env["regrowth_rate"]
    sugar_grid[:] = np.minimum(sugar_grid + reg, cap_s)
    spice_grid[:] = np.minimum(spice_grid + reg, cap_p)
    
    for i in rng.permutation(len(res)):
        if not alive[i]: continue
        x, y = pos[i]
        v = vis[i]
        best_w, best_d, candidates = -1.0, 100, []
        for dx in range(-v, v + 1):
            for dy in range(-(v - abs(dx)), (v - abs(dx)) + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 50 and 0 <= ny < 50 and occ[nx, ny] == -1:
                    w = get_welfare(res[i] + [sugar_grid[nx, ny], spice_grid[nx, ny]], met[i])
                    d = abs(nx-x) + abs(ny-y)
                    if w > best_w + 1e-9:
                        best_w, best_d, candidates = w, d, [(nx, ny)]
                    elif abs(w - best_w) < 1e-9:
                        if d < best_d:
                            best_d, candidates = d, [(nx, ny)]
                        elif d == best_d:
                            candidates.append((nx, ny))
        if candidates:
            nx, ny = rng.choice(candidates)
            occ[x, y], occ[nx, ny], pos[i] = -1, i, [nx, ny]
            x, y = nx, ny
        res[i] += [sugar_grid[x, y], spice_grid[x, y]]
        sugar_grid[x, y] = spice_grid[x, y] = 0
        res[i] -= met[i]
        if np.any(res[i] <= 0):
            occ[x, y], alive[i] = -1, False

    if env["enable_trade"]:
        for i in rng.permutation(len(res)):
            if not alive[i]: continue
            x, y, v = pos[i][0], pos[i][1], vis[i]
            for dx in range(-v, v + 1):
                for dy in range(-(v - abs(dx)), (v - abs(dx)) + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 50 and 0 <= ny < 50:
                        j = occ[nx, ny]
                        if j != -1 and j != i and alive[j]:
                            while True:
                                mrs1, mrs2 = get_mrs(res[i], met[i]), get_mrs(res[j], met[j])
                                if abs(mrs1 - mrs2) < 1e-9: break
                                price = math.sqrt(mrs1 * mrs2)
                                ds, dp = (1, int(price)) if price >= 1 else (int(1/price), 1)
                                s_id, b_id = (i, j) if mrs1 > mrs2 else (j, i)
                                s_res, b_res = res[s_id], res[b_id]
                                if any(r <= 0 for r in [s_res[0]+ds, s_res[1]-dp, b_res[0]-ds, b_res[1]+dp]): break
                                if not (get_welfare(s_res + [ds, -dp], met[s_id]) > get_welfare(s_res, met[s_id]) and 
                                        get_welfare(b_res + [-ds, dp], met[b_id]) > get_welfare(b_res, met[b_id])): break
                                if not (get_mrs(s_res + [ds, -dp], met[s_id]) > get_mrs(b_res + [-ds, dp], met[b_id])): break
                                res[s_id] += [ds, -dp]
                                res[b_id] += [-ds, dp]
                                state["exchanges"].append((s_id, b_id, (ds, -dp)))

def observe(state):
    alive = state["alive"]
    return {
        "ids": np.where(alive)[0].tolist(),
        "positions": state["pos"][alive].tolist(),
        "holdings": state["res"][alive].tolist(),
        "exchanges": state["exchanges"],
        "resources": np.stack([state["sugar_grid"], state["spice_grid"]]),
    }
