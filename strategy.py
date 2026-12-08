import math
import numpy as np

def init(env, rng):
    landscape = np.array(env["landscape"], dtype=float)
    pop = env["initial_population"]
    
    # Agent data: [x, y, sugar, spice, m_sugar, m_spice, vision, alive]
    agents = np.zeros((pop, 8))
    agents[:, 0] = rng.integers(0, 50, pop)
    agents[:, 1] = rng.integers(0, 50, pop)
    agents[:, 2] = rng.integers(env["endowment_min"], env["endowment_max"] + 1, pop)
    agents[:, 3] = rng.integers(env["endowment_min"], env["endowment_max"] + 1, pop)
    agents[:, 4] = rng.integers(env["metabolism_min"], env["metabolism_max"] + 1, pop)
    agents[:, 5] = rng.integers(env["metabolism_min"], env["metabolism_max"] + 1, pop)
    agents[:, 6] = rng.integers(env["vision_min"], env["vision_max"] + 1, pop)
    agents[:, 7] = 1
    
    state = {
        "agents": agents,
        "landscape": landscape,
        "res": landscape.copy(),
        "env": env,
        "rng": rng,
        "exchanges": []
    }
    return state

def step(state, rng):
    agents = state["agents"]
    res = state["res"]
    env = state["env"]
    state["exchanges"] = []
    
    # Regrowth
    res[:] = np.minimum(res + env["regrowth_rate"], state["landscape"])
    
    # Grid for occupancy
    grid = np.full((50, 50), -1, dtype=int)
    for i in range(len(agents)):
        if agents[i, 7]: grid[int(agents[i,0]), int(agents[i,1])] = i

    # Step Agents
    indices = np.arange(len(agents))
    rng.shuffle(indices)
    for i in indices:
        if not agents[i, 7]: continue
        
        # Move
        x, y, vision = int(agents[i,0]), int(agents[i,1]), int(agents[i,6])
        best_w, best_cells = -1.0, []
        for dx in range(-vision, vision + 1):
            for dy in range(-(vision - abs(dx)), (vision - abs(dx)) + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < 50 and 0 <= ny < 50 and grid[nx, ny] == -1:
                    w = (agents[i,2] + res[0,nx,ny])**(agents[i,4]/(agents[i,4]+agents[i,5])) * \
                        (agents[i,3] + res[1,nx,ny])**(agents[i,5]/(agents[i,4]+agents[i,5]))
                    if w > best_w + 1e-9:
                        best_w, best_cells = w, [(nx, ny)]
                    elif math.isclose(w, best_w, rel_tol=1e-9):
                        best_cells.append((nx, ny))
        
        if best_cells:
            min_d = min((x-cx)**2 + (y-cy)**2 for cx, cy in best_cells)
            final = [c for c in best_cells if math.isclose((x-c[0])**2 + (y-c[1])**2, min_d, rel_tol=1e-2)]
            nx, ny = rng.choice(final)
            grid[x, y], grid[nx, ny] = -1, i
            agents[i, 0], agents[i, 1] = nx, ny

        # Eat & Die
        agents[i, 2] += res[0, int(agents[i,0]), int(agents[i,1])]
        agents[i, 3] += res[1, int(agents[i,0]), int(agents[i,1])]
        res[0, int(agents[i,0]), int(agents[i,1])] = res[1, int(agents[i,0]), int(agents[i,1])] = 0
        agents[i, 2] -= agents[i, 4]
        agents[i, 3] -= agents[i, 5]
        if agents[i, 2] <= 0 or agents[i, 3] <= 0:
            agents[i, 7] = 0
            grid[int(agents[i,0]), int(agents[i,1])] = -1

    # Trade
    if env["enable_trade"]:
        rng.shuffle(indices)
        for i in indices:
            if not agents[i, 7]: continue
            x, y, vision = int(agents[i,0]), int(agents[i,1]), int(agents[i,6])
            for dx in range(-vision, vision + 1):
                for dy in range(-(vision - abs(dx)), (vision - abs(dx)) + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 50 and 0 <= ny < 50:
                        j = grid[nx, ny]
                        if j != -1 and j != i:
                            # Bilateral trade loop
                            while True:
                                h_i, h_j = agents[i, 2:4], agents[j, 2:4]
                                m_i, m_j = agents[i, 4:6], agents[j, 4:6]
                                mrs_i = (h_i[1]/m_i[1])/(h_i[0]/m_i[0])
                                mrs_j = (h_j[1]/m_j[1])/(h_j[0]/m_j[0])
                                if math.isclose(mrs_i, mrs_j): break
                                price = math.sqrt(mrs_i * mrs_j)
                                s_ex = 1 if price >= 1 else int(1/price)
                                p_ex = int(price) if price >= 1 else 1
                                
                                if mrs_i > mrs_j: # i sells spice
                                    hi_new, hj_new = h_i + [s_ex, -p_ex], h_j - [s_ex, -p_ex]
                                    if np.any(hi_new <= 0) or np.any(hj_new <= 0): break
                                    wi = (h_i[0]**(m_i[0]/(m_i[0]+m_i[1]))) * (h_i[1]**(m_i[1]/(m_i[0]+m_i[1])))
                                    wj = (h_j[0]**(m_j[0]/(m_j[0]+m_j[1]))) * (h_j[1]**(m_j[1]/(m_j[0]+m_j[1])))
                                    wi_n = (hi_new[0]**(m_i[0]/(m_i[0]+m_i[1]))) * (hi_new[1]**(m_i[1]/(m_i[0]+m_i[1])))
                                    wj_n = (hj_new[0]**(m_j[0]/(m_j[0]+m_j[1]))) * (hj_new[1]**(m_j[1]/(m_j[0]+m_j[1])))
                                    if wi_n > wi and wj_n > wj and (hi_new[1]/m_i[1])/(hi_new[0]/m_i[0]) > (hj_new[1]/m_j[1])/(hj_new[0]/m_j[0]):
                                        agents[i, 2:4] += [s_ex, -p_ex]; agents[j, 2:4] -= [s_ex, -p_ex]
                                        state["exchanges"].append((i, j, (s_ex, -p_ex)))
                                    else: break
                                else: # j sells spice
                                    hi_new, hj_new = h_i - [s_ex, -p_ex], h_j + [s_ex, -p_ex]
                                    if np.any(hi_new <= 0) or np.any(hj_new <= 0): break
                                    wi = (h_i[0]**(m_i[0]/(m_i[0]+m_i[1]))) * (h_i[1]**(m_i[1]/(m_i[0]+m_i[1])))
                                    wj = (h_j[0]**(m_j[0]/(m_j[0]+m_j[1]))) * (h_j[1]**(m_j[1]/(m_j[0]+m_j[1])))
                                    wi_n = (hi_new[0]**(m_i[0]/(m_i[0]+m_i[1]))) * (hi_new[1]**(m_i[1]/(m_i[0]+m_i[1])))
                                    wj_n = (hj_new[0]**(m_j[0]/(m_j[0]+m_j[1]))) * (hj_new[1]**(m_j[1]/(m_j[0]+m_j[1])))
                                    if wi_n > wi and wj_n > wj and (hj_new[1]/m_j[1])/(hj_new[0]/m_j[0]) > (hi_new[1]/m_i[1])/(hi_new[0]/m_i[0]):
                                        agents[i, 2:4] -= [s_ex, -p_ex]; agents[j, 2:4] += [s_ex, -p_ex]
                                        state["exchanges"].append((j, i, (s_ex, -p_ex)))
                                    else: break

def observe(state):
    agents = state["agents"]
    alive = agents[:, 7] == 1
    return {
        "ids": np.where(alive)[0].tolist(),
        "positions": agents[alive, 0:2].astype(int).tolist(),
        "holdings": agents[alive, 2:4].tolist(),
        "exchanges": state["exchanges"],
        "resources": state["res"]
    }
