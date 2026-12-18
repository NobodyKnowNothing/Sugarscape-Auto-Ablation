import math
import numpy as np

def init(env, rng):
    pop = env["initial_population"]
    # State contains everything needed for simulation
    state = {
        "sugar_grid": np.array(env["landscape"][0], dtype=float),
        "spice_grid": np.array(env["landscape"][1], dtype=float),
        "cap_sugar": np.array(env["landscape"][0], dtype=float),
        "cap_spice": np.array(env["landscape"][1], dtype=float),
        "agents": [],
        "occ": np.full((50, 50), -1, dtype=int),
        "env": env,
        "rng": rng,
        "exchanges": []
    }
    
    for i in range(pop):
        # Random position
        while True:
            x, y = rng.integers(0, 50, size=2)
            if state["occ"][x, y] == -1:
                state["occ"][x, y] = i
                break
        
        # Traits
        state["agents"].append({
            "id": i,
            "pos": (x, y),
            "res": [
                float(rng.integers(env["endowment_min"], env["endowment_max"], endpoint=True)),
                float(rng.integers(env["endowment_min"], env["endowment_max"], endpoint=True))
            ],
            "met": [
                float(rng.integers(env["metabolism_min"], env["metabolism_max"], endpoint=True)),
                float(rng.integers(env["metabolism_min"], env["metabolism_max"], endpoint=True))
            ],
            "vis": rng.integers(env["vision_min"], env["vision_max"], endpoint=True)
        })
    return state

def get_welfare(res, met):
    tm = sum(met)
    return (res[0] ** (met[0] / tm)) * (res[1] ** (met[1] / tm))

def get_mrs(res, met):
    return (res[1] / met[1]) / (res[0] / met[0])

def step(state, rng):
    env = state["env"]
    sugar_grid, spice_grid = state["sugar_grid"], state["spice_grid"]
    cap_s, cap_p = state["cap_sugar"], state["cap_spice"]
    occ = state["occ"]
    agents = state["agents"]
    
    state["exchanges"] = []
    
    # 1. Regrowth
    reg = env["regrowth_rate"]
    sugar_grid[:] = np.minimum(sugar_grid + reg, cap_s)
    spice_grid[:] = np.minimum(spice_grid + reg, cap_p)
    
    # 2. Agents: Move, Eat, Die
    order = list(range(len(agents)))
    rng.shuffle(order)
    
    dead = []
    for idx in order:
        a = agents[idx]
        if a is None: continue
        x, y = a["pos"]
        vis = a["vis"]
        
        # Movement
        best_w = -1.0
        candidates = []
        
        # Search neighborhood
        for dx in range(-vis, vis + 1):
            for dy in range(-(vis - abs(dx)), (vis - abs(dx)) + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 50 and 0 <= ny < 50 and occ[nx, ny] == -1:
                    w = get_welfare([a["res"][0] + sugar_grid[nx, ny], a["res"][1] + spice_grid[nx, ny]], a["met"])
                    if w > best_w + 1e-9:
                        best_w = w
                        candidates = [(nx, ny)]
                    elif abs(w - best_w) < 1e-9:
                        candidates.append((nx, ny))
        
        if candidates:
            # Tie-break: Min Manhattan distance
            min_d = min(abs(cx-x) + abs(cy-y) for cx, cy in candidates)
            final = [c for c in candidates if abs(abs(c[0]-x) + abs(c[1]-y) - min_d) < 1e-2]
            nx, ny = rng.choice(final)
            occ[x, y] = -1
            occ[nx, ny] = a["id"]
            a["pos"] = (nx, ny)
            x, y = nx, ny
            
        # Eat
        a["res"][0] += sugar_grid[x, y]
        sugar_grid[x, y] = 0
        a["res"][0] -= a["met"][0]
        a["res"][1] += spice_grid[x, y]
        spice_grid[x, y] = 0
        a["res"][1] -= a["met"][1]
        
        # Die
        if a["res"][0] <= 0 or a["res"][1] <= 0:
            occ[x, y] = -1
            dead.append(idx)
            
    for idx in dead:
        agents[idx] = None

    # 3. Trade
    if env["enable_trade"]:
        order = list(range(len(agents)))
        rng.shuffle(order)
        for idx in order:
            a = agents[idx]
            if a is None: continue
            x, y = a["pos"]
            vis = a["vis"]
            
            # Find agents in vision
            for dx in range(-vis, vis + 1):
                for dy in range(-(vis - abs(dx)), (vis - abs(dx)) + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 50 and 0 <= ny < 50:
                        other_id = occ[nx, ny]
                        if other_id != -1 and other_id != a["id"]:
                            other = agents[other_id]
                            if other is None: continue
                            
                            # Repeated trade
                            while True:
                                mrs1 = get_mrs(a["res"], a["met"])
                                mrs2 = get_mrs(other["res"], other["met"])
                                if abs(mrs1 - mrs2) < 1e-9: break
                                
                                price = math.sqrt(mrs1 * mrs2)
                                if mrs1 > mrs2:
                                    seller, buyer = a, other
                                    s_id, b_id = a["id"], other["id"]
                                else:
                                    seller, buyer = other, a
                                    s_id, b_id = other["id"], a["id"]
                                
                                # Bundle
                                if price >= 1:
                                    ds, dp = 1, int(price)
                                else:
                                    ds, dp = int(1/price), 1
                                
                                # Check resources and welfare
                                s_res_new = [seller["res"][0] + ds, seller["res"][1] - dp]
                                b_res_new = [buyer["res"][0] - ds, buyer["res"][1] + dp]
                                
                                if any(r <= 0 for r in s_res_new + b_res_new): break
                                
                                w_s_old = get_welfare(seller["res"], seller["met"])
                                w_b_old = get_welfare(buyer["res"], buyer["met"])
                                if not (get_welfare(s_res_new, seller["met"]) > w_s_old and 
                                        get_welfare(b_res_new, buyer["met"]) > w_b_old):
                                    break
                                
                                # MRS Cross check
                                if not (get_mrs(s_res_new, seller["met"]) > get_mrs(b_res_new, buyer["met"])):
                                    break
                                
                                # Execute
                                seller["res"][0] += ds
                                seller["res"][1] -= dp
                                buyer["res"][0] -= ds
                                buyer["res"][1] += dp
                                state["exchanges"].append((s_id, b_id, (ds, -dp)))

def observe(state):
    agents = [a for a in state["agents"] if a is not None]
    return {
        "ids": [a["id"] for a in agents],
        "positions": [a["pos"] for a in agents],
        "holdings": [tuple(a["res"]) for a in agents],
        "exchanges": state["exchanges"],
        "resources": np.stack([state["sugar_grid"], state["spice_grid"]]),
    }
