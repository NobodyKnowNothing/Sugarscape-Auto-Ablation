import math
import numpy as np

def init(env, rng):
    pop = env["initial_population"]
    state = {
        "grids": np.array(env["landscape"], dtype=float),
        "caps": np.array(env["landscape"], dtype=float),
        "pos": np.zeros((pop, 2), dtype=int),
        "a": np.zeros((pop, 4), dtype=float),
        "vis": np.zeros(pop, dtype=int),
        "alive": np.ones(pop, dtype=bool),
        "occ": np.full((50, 50), -1, dtype=int),
        "env": env,
        "rng": rng,
        "exchanges": []
    }
    
    state["a"][:, :2] = rng.integers(env["endowment_min"], env["endowment_max"] + 1, (pop, 2)).astype(float)
    state["a"][:, 2:] = rng.integers(env["metabolism_min"], env["metabolism_max"] + 1, (pop, 2)).astype(float)
    state["vis"] = rng.integers(env["vision_min"], env["vision_max"] + 1, pop)
    for i in range(pop):
        while True:
            x, y = rng.integers(0, 50, size=2)
            if state["occ"][x, y] == -1:
                state["occ"][x, y] = i
                state["pos"][i] = [x, y]
                break
    return state

def get_welfare(res, met):
    return (res[0] ** (met[0] / (met[0] + met[1]))) * (res[1] ** (met[1] / (met[0] + met[1])))

def get_mrs(res, met):
    return (res[1] / met[1]) / (res[0] / met[0])

def step(state, rng):
    env, grids, caps, occ = state["env"], state["grids"], state["caps"], state["occ"]
    a, vis, alive, pos = state["a"], state["vis"], state["alive"], state["pos"]
    
    state["exchanges"] = []
    reg = env["regrowth_rate"]
    grids[:] = np.minimum(grids + reg, caps)
    
    for i in rng.permutation(len(a)):
        if not alive[i]: continue
        x, y = pos[i]
        v = vis[i]
        best_s, candidates = -1e18, []
        for dx in range(-v, v + 1):
            for dy in range(-(v - abs(dx)), (v - abs(dx)) + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 50 and 0 <= ny < 50 and occ[nx, ny] == -1:
                    w = get_welfare(a[i, :2] + grids[:, nx, ny], a[i, 2:])
                    s = w - 1e-10 * (abs(nx-x) + abs(ny-y))
                    if s > best_s + 1e-11:
                        best_s, candidates = s, [(nx, ny)]
                    elif abs(s - best_s) < 1e-11:
                        candidates.append((nx, ny))
        if candidates:
            nx, ny = rng.choice(candidates)
            occ[x, y], occ[nx, ny], pos[i] = -1, i, [nx, ny]
            x, y = nx, ny
        a[i, :2] += grids[:, x, y]
        grids[:, x, y] = 0
        a[i, :2] -= a[i, 2:]
        if np.any(a[i, :2] <= 0):
            occ[x, y], alive[i] = -1, False
  
    if env["enable_trade"]:
        for i in rng.permutation(len(a)):
            if not alive[i]: continue
            x, y, v = pos[i][0], pos[i][1], vis[i]
            for dx in range(-v, v + 1):
                for dy in range(-(v - abs(dx)), (v - abs(dx)) + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 50 and 0 <= ny < 50:
                        j = occ[nx, ny]
                        if j != -1 and j != i and alive[j]:
                            while True:
                                mrs1, mrs2 = get_mrs(a[i, :2], a[i, 2:]), get_mrs(a[j, :2], a[j, 2:])
                                if abs(mrs1 - mrs2) < 1e-9: break
                                price = math.sqrt(mrs1 * mrs2)
                                ds, dp = (1, int(price)) if price >= 1 else (int(1/price), 1)
                                s_id, b_id = (i, j) if mrs1 > mrs2 else (j, i)
                                s_res, b_res = a[s_id, :2], a[b_id, :2]
                                if any(r <= 0 for r in [s_res[0]+ds, s_res[1]-dp, b_res[0]-ds, b_res[1]+dp]): break
                                if not (get_welfare(s_res + [ds, -dp], a[s_id, 2:]) > get_welfare(s_res, a[s_id, 2:]) and 
                                         get_welfare(b_res + [-ds, dp], a[b_id, 2:]) > get_welfare(b_res, a[b_id, 2:])): break
                                if not (get_mrs(s_res + [ds, -dp], a[s_id, 2:]) > get_mrs(b_res + [-ds, dp], a[b_id, 2:])): break
                                a[s_id, :2] += [ds, -dp]
                                a[b_id, :2] += [-ds, dp]
                                state["exchanges"].append((s_id, b_id, (ds, -dp)))
  
def observe(state):
    alive = state["alive"]
    return {
        "ids": np.where(alive)[0].tolist(),
        "positions": state["pos"][alive].tolist(),
        "holdings": state["a"][alive, :2].tolist(),
        "exchanges": state["exchanges"],
        "resources": state["grids"],
    }
