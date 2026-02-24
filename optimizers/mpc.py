import sys
import os
import numpy as np
from scipy.optimize import minimize
from utils import get_distance_to_center, cost_step
# Check for SUMO_HOME
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")


from Param import INCOMING_EDGE, JUNCTION_ID, OUTGOING_EDGE
from Param import CTRL_VEHICLE_ID
from Param import dt, n_steps, d_vals, v_vals, a_vals
from Param import TARGET_D, SAFE_DIST
from Param import W_a, W_v, W_f, W_prog, W_collision
import traci


# ==== DP Optimizer (MPC Version) ====
def solve_mpc_trajectory(d0, v0):
    nd, nv = len(d_vals), len(v_vals)

    dp = np.full((n_steps, nd, nv), np.inf)
    prev = np.zeros((n_steps, nd, nv, 2), dtype=int)
    prev_u = np.zeros((n_steps, nd, nv))  # store acceleration

    # Init State
    id0 = np.argmin(abs(d_vals - d0))
    iv0 = np.argmin(abs(v_vals - v0))
    dp[0, id0, iv0] = 0.0

    # Forward DP
    for t in range(1, n_steps):
        for id_prev in range(nd):
            for iv_prev in range(nv):
                if np.isinf(dp[t-1, id_prev, iv_prev]):
                    continue

                d_p = d_vals[id_prev]
                v_p = v_vals[iv_prev]

                for a in a_vals:
                    d_next = d_p - (v_p * dt + 0.5 * a * dt**2)
                    v_next = v_p + a * dt

                    # Bounds
                    if not (d_vals[0] <= d_next <= d_vals[-1]):
                        continue
                    if not (v_vals[0] <= v_next <= v_vals[-1]):
                        continue

                    id_next = np.argmin(abs(d_vals - d_next))
                    iv_next = np.argmin(abs(v_vals - v_next))

                    step_c = cost_step(v_next, a, v_p, d_next, d_p)
                    new_cost = dp[t-1, id_prev, iv_prev] + step_c

                    if new_cost < dp[t, id_next, iv_next]:
                        dp[t, id_next, iv_next] = new_cost
                        prev[t, id_next, iv_next] = [id_prev, iv_prev]
                        prev_u[t, id_next, iv_next] = a

    # Terminal cost
    for i_d in range(nd):
        dist_diff = d_vals[i_d] - TARGET_D
        dp[-1, i_d, :] += W_f * dist_diff**2

    # Find best terminal state
    idx_flat = np.argmin(dp[-1])
    id_curr, iv_curr = np.unravel_index(idx_flat, dp[-1].shape)

    # Backtrack accelerations
    opt_a = []
    for t in reversed(range(1, n_steps)):
        a = prev_u[t, id_curr, iv_curr]
        opt_a.append(a)
        id_curr, iv_curr = prev[t, id_curr, iv_curr]

    opt_a = opt_a[::-1]

    # Return the immediate MPC control
    return opt_a[0]




# ==== Gradient-Based MPC ====
def solve_mpc_gradient(d0, v0):
    
    def objective(u_sequence, f):
        cost = 0.0
        d_curr, v_curr = d0, v0
        
        a_prev = u_sequence[0]
        # Unroll the trajectory over the horizon
        cost_dictionary = {"safety": 0, "accel": 0, "progress": 0, "terminal": 0, "speed_bound": 0, "velocity": 0}
        for a in u_sequence:
            # Dynamics update
            d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)
            v_next = v_curr + a * dt
            
            # --- Constraints as Penalties ---
            # violate speed bounds, add a huge penalty
            if v_next < v_vals[0]: 
                cost += 10000 * (v_vals[0] - v_next)**2
                cost_dictionary["speed_bound"] += float(10000 * (v_vals[0] - v_next)**2)
            elif v_next > v_vals[-1]: 
                cost += 10000 * (v_next - v_vals[-1])**2
                cost_dictionary["speed_bound"] += float(10000 * (v_next - v_vals[-1])**2)
            
            # # violate distance bounds 
            # if d_next < d_vals[0]:
            #     cost += 10000 * (d_vals[0] - d_next)**2
            
            # --- Standard Cost ---
            # 
            cost += cost_step(v_next, a, a_prev, v_curr, d_next, d_curr, cost_dictionary)
            
            # Update state for next step
            d_curr, v_curr = d_next, v_next
            a_prev = a
            
        # Terminal Cost (Distance to Target)
        dist_diff = d_curr - TARGET_D
        cost += W_f * dist_diff**2
        cost_dictionary["terminal"] += float(W_f * dist_diff**2)/10000
        
        f.write(f"time {traci.simulation.getTime():.1f}s, d={d0:.2f}, v={v0:.2f} -> Cost: {cost:.2f}\n")
        f.write(f"Cost Breakdown: {cost_dictionary}\n")
        
        return cost

    # Initial guess: assume 0 acceleration for the whole horizon
    u_init = np.zeros(n_steps)
    
    # Hard bounds for acceleration (u)
    a_bounds = [(a_vals[0], a_vals[-1]) for _ in range(n_steps)]
    f = open("mpc_log.txt", "a")
    result = minimize(
        objective, 
        u_init, f, 
        method='L-BFGS-B', 
        bounds=a_bounds,
        options={'maxiter': 50, 'disp': False}
    )
    f.close()
    optimal_u = result.x
    return optimal_u[0]


# ==== Gradient-Based MPC Multi Agent With Constant Velocity====
def solve_mpc_gradient_MA_CV(d0, v0, A_other_traj):
    def objective(u_sequence, f):
        count = 1
        cost = 0.0
        d_curr, v_curr = d0, v0

        ### Change the code here to fit multiple vehicles (Currently the first leading vehicle)
        for veh_id, traj in A_other_traj.items():
            if traj['dir'] != 'in':
                continue
            d_other = 40 - traj['pos']
            v_other = traj['speed']
        # Unroll the trajectory over the horizon
        a_prev = u_sequence[0]
        cost_dictionary = {"safety": 0, "accel": 0, "progress": 0, "terminal": 0, "speed_bound": 0, "velocity": 0}
        for a in u_sequence:

            # Dynamics update
            d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)
            v_next = v_curr + a * dt


            # Predict Obstacle Dynamics (Constant Velocity)
            
            d_obs_next = d_other - (v_other * dt)
            gap = d_next - d_obs_next

            violation = SAFE_DIST - gap
            if violation > 0:
                cost += W_collision * (violation ** 2)/(SAFE_DIST**2) #/count
                cost_dictionary["safety"] += float(W_collision * (violation ** 2)/(SAFE_DIST**2))
            
            # --- Constraints as Penalties ---
            # violate speed bounds,
            if v_next < v_vals[0]: 
                cost += 20000 * (v_vals[0] - v_next)**2
                cost_dictionary["speed_bound"] += float(20000 * (v_vals[0] - v_next)**2)
            elif v_next > v_vals[-1]: 
                cost += 20000 * (v_next - v_vals[-1])**2
                cost_dictionary["speed_bound"] += float(20000 * (v_next - v_vals[-1])**2)
            
            # # violate distance bounds 
            # if d_next < d_vals[0]:
            #     cost += 10000 * (d_vals[0] - d_next)**2
            
            # --- Standard Cost ---
            cost += cost_step(v_next, a, a_prev, v_curr, d_next, d_curr, cost_dictionary)
            
            # Update state for next step
            d_curr, v_curr = d_next, v_next
            count += 1
            a_prev = a
            
        # Terminal Cost (Distance to Target)
        dist_diff = d_curr - TARGET_D
        cost += W_f * dist_diff**2
        cost_dictionary["terminal"] += float(W_f * dist_diff**2)/10000
        
        f.write(f"time {traci.simulation.getTime():.1f}s, d={d0:.2f}, v={v0:.2f} -> Cost: {cost:.2f}\n")
        f.write(f"Cost Breakdown: {cost_dictionary}\n")
        return cost

    # Initial guess: assume 0 acceleration for the whole horizon
    u_init = np.zeros(n_steps)
    
    # Hard bounds for acceleration (u)
    a_bounds = [(a_vals[0], a_vals[-1]) for _ in range(n_steps)]

    # Run the Optimizer

    f = open("mpc_log_MACV.txt", "a")
    result = minimize(
        objective, 
        u_init, f, 
        method='L-BFGS-B', 
        bounds=a_bounds,
        options={'maxiter': 50, 'disp': False}
    )
    f.close()

    # Return the first optimal control
    optimal_u = result.x
    return optimal_u[0]





# ==== Gradient-Based MPC Multi Agent With Accelarations====
def solve_mpc_gradient_MA_CVA(d0, v0, A_other_traj):
    def objective(u_sequence, f):
        count = 1
        cost = 0.0
        d_curr, v_curr = d0, v0
        pos_curr = traci.vehicle.getPosition(CTRL_VEHICLE_ID)

        ### Change the code here to fit multiple vehicles (Currently the first leading vehicle)
        for veh_id, traj in A_other_traj.items():
            if traj['dir'] != 'in':
                continue
            d_other = 40 - traj['pos']
            v_other = traj['speed']

            pos_other = traci.vehicle.getPosition(veh_id)
            vel_other = traci.vehicle.getSpeed(veh_id)
            angle_other = traci.vehicle.getAngle(veh_id)
        # Unroll the trajectory over the horizon
        a_prev = u_sequence[0]
        cost_dictionary = {"safety": 0, "accel": 0, "progress": 0, "terminal": 0, "speed_bound": 0, "velocity": 0}
        for a in u_sequence:
            

            # Dynamics update
            d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)
            v_next = v_curr + a * dt


            # Predict Obstacle Dynamics (Constant Velocity)
            
            d_obs_next = d_other - (v_other * dt + 0.5 * traj['accel'] * dt**2)
            gap = d_next - d_obs_next

            violation = SAFE_DIST - ((pos_other[0] - pos_curr[0])**2 + (pos_other[1] - pos_curr[1])**2)**0.5
            if violation > 0:
                cost += W_collision * (violation ** 2)/(SAFE_DIST**2) #/count
                cost_dictionary["safety"] += float(W_collision * (violation ** 2)/(SAFE_DIST**2))
            
            # --- Constraints as Penalties ---
            # violate speed bounds,

            if v_next < v_vals[0]: 
                cost += 20000 * (v_vals[0] - v_next)**2
                cost_dictionary["speed_bound"] += float(20000 * (v_vals[0] - v_next)**2)
            elif v_next > v_vals[-1]: 
                cost += 20000 * (v_next - v_vals[-1])**2
                cost_dictionary["speed_bound"] += float(20000 * (v_next - v_vals[-1])**2)
            
            # # violate distance bounds 
            # if d_next < d_vals[0]:
            #     cost += 10000 * (d_vals[0] - d_next)**2
            
            # --- Standard Cost ---
            cost += cost_step(v_next, a, a_prev, v_curr, d_next, d_curr, cost_dictionary)
            
            # Update state for next step
            d_curr, v_curr = d_next, v_next
            count += 1
            a_prev = a
            
        # Terminal Cost (Distance to Target)
        # print(d_curr)
        dist_diff = d_curr - TARGET_D
        cost += W_f * dist_diff**2/10000
        cost_dictionary["terminal"] += float(W_f * dist_diff**2)/10000
        f.write(f"time {traci.simulation.getTime():.1f}s, d={d0:.2f}, v={v0:.2f} -> Cost: {cost:.2f}\n")
        f.write(f"Cost Breakdown: {cost_dictionary}\n")            
        return cost

    # Initial guess: assume 0 acceleration for the whole horizon
    u_init = np.zeros(n_steps)
    
    # Hard bounds for acceleration (u)
    a_bounds = [(a_vals[0], a_vals[-1]) for _ in range(n_steps)]

    # Run the Optimizer
    f = open("mpc_log_MACVA.txt", "a")
    result = minimize(
        objective, 
        u_init, f,
        method='L-BFGS-B', 
        bounds=a_bounds,
        options={'maxiter': 50, 'disp': False}
    )

    # Return the first optimal control
    optimal_u = result.x
    f.close()
    return optimal_u[0]