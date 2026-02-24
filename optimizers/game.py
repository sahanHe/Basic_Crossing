import sys
import os
import numpy as np
from scipy.optimize import minimize
from utils import get_distance_to_center, cost_step, predict_other_vehicle_at_t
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


# ==== Gradient-Based MPC Multi Agent With Constant Velocity====
def solve_mpc_gradient_MA_GAME_orig(d0, v0, A_other_traj):
    def objective(u_sequence, f):
        count = 1
        cost = 0.0
        d_curr, v_curr = d0, v0

        ### Change the code here to fit multiple vehicles (Currently the first leading vehicle)
        for veh_id, traj in A_other_traj.items():
            if traj['dir'] != 'in':
                continue

            pos_other = traci.vehicle.getPosition(veh_id)
            vel_other = traci.vehicle.getSpeed(veh_id)
            angle_other = traci.vehicle.getAngle(veh_id)
            vx_other = vel_other * np.sin(np.radians(angle_other))
            vy_other = vel_other * np.cos(np.radians(angle_other))
            # print(f"Other Vehicle {veh_id} at position {pos_other} with velocity {vel_other} and angle {angle_other}")
            # print(f"Other Vehicle {veh_id} velocity components: vx={vx_other:.2f}, vy={vy_other:.2f}")
        # Unroll the trajectory over the horizon
        a_prev = u_sequence[0]
        cost_dictionary = {"safety": 0, "accel": 0, "progress": 0, "terminal": 0, "speed_bound": 0, "velocity": 0}
        pos_curr = traci.vehicle.getPosition(CTRL_VEHICLE_ID)
        angle_curr = traci.vehicle.getAngle(CTRL_VEHICLE_ID)
        for a in u_sequence:

            vx_curr = v_curr * np.sin(np.radians(angle_curr))
            vy_curr = v_curr * np.cos(np.radians(angle_curr))

            # print(f"Other Vehicle {CTRL_VEHICLE_ID} at position {pos_curr} with velocity {v_curr} and angle {angle_curr}")


            d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)
            v_next = v_curr + a * dt

            pos_next = {"x": pos_curr[0] + vx_curr * dt + 0.5 * a * dt**2 , "y": pos_curr[1] + vy_curr * dt + 0.5 * a * dt**2}


            # Predict Obstacle Dynamics (Constant Velocity)
            
            d_obs_next = {"x": pos_other[0] + (vx_other * dt), "y": pos_other[1] + (vy_other * dt)}
            gap = ((pos_next["x"] - d_obs_next["x"])**2 + (pos_next["y"] - d_obs_next["y"])**2)**0.5
            # print(f"pos_next: {pos_next}, d_obs_next: {d_obs_next}, gap: {gap}")

            violation = SAFE_DIST - gap
            if violation > 0:
                cost += W_collision * 1/gap #/count
                cost_dictionary["safety"] += float(W_collision * 1/gap)
            
            # --- Constraints as Penalties ---
            # violate speed bounds,
            if v_next < v_vals[0]: 
                cost += 20000 * (v_vals[0] - v_next)**2
                cost_dictionary["speed_bound"] += float(20000 * (v_vals[0] - v_next)**2)
            elif v_next > v_vals[-1]: 
                cost += 20000 * (v_next - v_vals[-1])**2
                cost_dictionary["speed_bound"] += float(20000 * (v_next - v_vals[-1])**2)

            
            # --- Standard Cost ---
            cost += cost_step(v_next, a, a_prev, v_curr, d_next, d_curr, cost_dictionary)
            
            # Update state for next step
            d_curr, v_curr = d_next, v_next
            pos_curr = (pos_next["x"], pos_next["y"])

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

def solve_mpc_game_theory_IBR(all_vehicles_data):
    """
    Iterative Best Response (IBR) Game Theory MPC.
    Each vehicle optimizes its trajectory assuming others' trajectories are fixed.
    """
    # 1. Initialize trajectories for all agents (e.g., constant velocity guess)
    # trajectories[veh_id] = np.array of shape (n_steps,) representing accelerations
    trajectories = {v_id: np.zeros(n_steps) + all_vehicles_data[v_id]['accel'] for v_id in all_vehicles_data.keys()}
    
    num_game_iterations = 2  # How many times agents react to each other
    
    for game_iter in range(num_game_iterations):
        # print(all_vehicles_data.keys())
        # --- THE VEHICLE LOOP (Outside the sequence loop) ---
        for ego_id in all_vehicles_data.keys():
            cost_dictionary = {"safety": 0, "accel": 0, "progress": 0, "terminal": 0, "speed_bound": 0, "velocity": 0}
            
            # The current state of the ego vehicle
            d0 = all_vehicles_data[ego_id]['d0']
            v0 = all_vehicles_data[ego_id]['v0']
            pos0 = all_vehicles_data[ego_id]['pos0']
            angle = all_vehicles_data[ego_id]['angle']

            # Define the objective for THIS specific vehicle
            def ego_objective(u_sequence):
                cost = 0.0
                d_curr, v_curr = d0, v0
                pos_curr = pos0
                a_prev = u_sequence[0]
                
                # --- THE SEQUENCE LOOP (Future Projection) ---
                for t in range(n_steps):
                    a = u_sequence[t]
                    
                    # Ego Physics
                    vx_curr = v_curr * np.sin(np.radians(angle))
                    vy_curr = v_curr * np.cos(np.radians(angle))
                    
                    v_next = v_curr + a * dt
                    pos_next = (
                        pos_curr[0] + vx_curr * dt + 0.5 * a * dt**2,
                        pos_curr[1] + vy_curr * dt + 0.5 * a * dt**2
                    )
                    d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)

                    # --- SAFETY: Check against all OTHER vehicles' fixed trajectories ---
                    for other_id, other_u_seq in trajectories.items():
                        if other_id == ego_id:
                            continue
                        
                        # Predict where the 'other' vehicle is at time 't'
                        # (Using their currently 'fixed' optimal trajectory)
                        pos_other_t = predict_other_vehicle_at_t(all_vehicles_data[other_id], other_u_seq, t, dt)
                        
                        # print(f"Predicting position of vehicle {other_id} at time step {t}: {pos_other_t}")
                        # print(f"Ego vehicle {ego_id} predicted position at time step {t}: {pos_next}")
                        
                        gap = np.sqrt((pos_next[0] - pos_other_t[0])**2 + (pos_next[1] - pos_other_t[1])**2)
                        
                        if gap < SAFE_DIST:
                            cost += W_collision * (1.0 / max(0.1, gap))
                            cost_dictionary["safety"] += float(W_collision * (1.0 / max(0.1, gap)))

                    # --- EFFICIENCY & COMFORT (Same weights as requested) ---

                    cost = cost_step(v_next, a, a_prev, v_curr, d_next, d_curr, cost_dictionary)
                    
                    # Boundary Penalties
                    if v_next < v_vals[0] or v_next > v_vals[-1]:
                        cost += 20000 * (v_next - np.clip(v_next, v_vals[0], v_vals[-1]))**2

                    # Update ego state for next horizon step
                    d_curr, v_curr, pos_curr, a_prev = d_next, v_next, pos_next, a

                # Terminal Cost
                cost += W_f * (d_curr - TARGET_D)**2/10000
                cost_dictionary["terminal"] += float(W_f * (d_curr - TARGET_D)**2)/10000
                # print(cost_dictionary)
                return cost

            # --- OPTIMIZE FOR EGO ---
            print("optimizing for vehicle:", ego_id)
            res = minimize(
                ego_objective, 
                trajectories[ego_id], 
                method='L-BFGS-B', 
                bounds=[(a_vals[0], a_vals[-1])] * n_steps
            )
            
            # Update the global trajectory set with ego's new "Best Response"
            trajectories[ego_id] = res.x

    # Return the dictionary of first accelerations for all vehicles
    # return {v_id: u_seq[0] for v_id, u_seq in trajectories.items()}
    return trajectories[CTRL_VEHICLE_ID][0]  # Return only the control for our ego vehicle