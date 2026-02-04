import os 
import sys
import time 
from matplotlib import pyplot as plt
import numpy as np
from scipy.optimize import minimize



# Check for SUMO_HOME
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")

import traci

ctrl_vehicle_id = "t_0"  # ego vehicle id
INCOMING_EDGE = "E1"  # Edge approaching intersection
OUTGOING_EDGE = "-E0.59"  # Edge leaving intersection (opposite side)
JUNCTION_ID = "clusterJ5_J6_J7_J8_3"  # Intersection junction id

# ==== MPC Parameters ====
dt = 0.1                     # Time Step (s)                      
SAFE_DIST = 5.0              # Meters (Minimum gap allowed)
n_steps = 25                        # Planning Horizon
d_vals = np.linspace(-60, 60, 241)  # State Space: Distance
v_vals = np.linspace(0, 20, 81)     # State Space: Velocity
a_vals = np.linspace(-2, 2, 9)      # Action Space: Acceleration

# Fixed Goal: The end of the control zone on the other side
TARGET_D = -50.0 

# Weights
w_a = 1000.0     # Penalty: Jerk or Acceleration change
w_v = 1000.0     # Penalty: Velocity change
w_f = 8000.0    # Penalty: Deviation from TARGET_D at end of horizon 
w_prog = 500.0   # Reward: Progress towards goal
w_collision = 10000.0  # Penalty: Collision


# ==== SUMO Setup ====
Sumo_config = [
    'sumo-gui',
    '-c', 'cross.sumocfg',
    '--step-length', str(dt),
    '--delay', '1000', 
    '--lateral-resolution', '0.1'
]

# Start SUMO
traci.start(Sumo_config)

# ==== Helper: continuous distance to center ====
def get_distance_to_center(veh_id):
    """
    Returns positive distance when approaching center, 
    negative distance when moving away.
    """
    edge = traci.vehicle.getRoadID(veh_id)
    pos = traci.vehicle.getLanePosition(veh_id)
    
    print(f"Vehicle {veh_id} on edge {edge} at position {pos}")
    
    if edge == INCOMING_EDGE:
        traci.vehicle.setSpeedMode(veh_id, 0b00000) # Disable SUMO driver
        return 70 - pos
    elif edge == JUNCTION_ID:
        return 30- pos
    elif edge == OUTGOING_EDGE and pos <= 5:
        traci.vehicle.setSpeedMode(veh_id, 0b11111) # Re-enable SUMO driver
        return -1.0 * pos
    else:
        # Not in control zone logic
        return None

# ==== Cost Function ====
def cost_step(v_next, a, a_prev, v_prev, d_next=None, d_prev=None):
    cost = w_a * (a - a_prev)**2  # Penalty for acceleration change
    cost += w_v * (v_next - v_prev)**2

    # progress reward
    if d_prev is not None and d_next is not None:
        cost -= w_prog * (d_prev - d_next)

    return cost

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
        dp[-1, i_d, :] += w_f * dist_diff**2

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
    def objective(u_sequence):
        cost = 0.0
        d_curr, v_curr = d0, v0
        
        a_prev = u_sequence[0]
        # Unroll the trajectory over the horizon
        for a in u_sequence:
            # Dynamics update
            d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)
            v_next = v_curr + a * dt
            
            # --- Constraints as Penalties ---
            # violate speed bounds, add a huge penalty
            if v_next < v_vals[0]: 
                cost += 10000 * (v_vals[0] - v_next)**2
            elif v_next > v_vals[-1]: 
                cost += 10000 * (v_next - v_vals[-1])**2
            
            # violate distance bounds 
            if d_next < d_vals[0]:
                cost += 10000 * (d_vals[0] - d_next)**2
            
            # --- Standard Cost ---
            # 
            cost += cost_step(v_next, a, a_prev, v_curr, d_next, d_curr)
            
            # Update state for next step
            d_curr, v_curr = d_next, v_next
            a_prev = a
            
        # Terminal Cost (Distance to Target)
        dist_diff = d_curr - TARGET_D
        cost += w_f * dist_diff**2
        
        return cost

    # Initial guess: assume 0 acceleration for the whole horizon
    u_init = np.zeros(n_steps)
    
    # Hard bounds for acceleration (u)
    a_bounds = [(a_vals[0], a_vals[-1]) for _ in range(n_steps)]

    result = minimize(
        objective, 
        u_init, 
        method='L-BFGS-B', 
        bounds=a_bounds,
        options={'maxiter': 50, 'disp': False}
    )

    optimal_u = result.x
    return optimal_u[0]


# ==== Gradient-Based MPC Multi Agent ====
def solve_mpc_gradient_MA(d0, v0, A_other_traj):
    def objective(u_sequence):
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
        for a in u_sequence:

            # Dynamics update
            d_next = d_curr - (v_curr * dt + 0.5 * a * dt**2)
            v_next = v_curr + a * dt


            # Predict Obstacle Dynamics (Constant Velocity)
            
            d_obs_next = d_other - (v_other * dt)
            gap = d_next - d_obs_next

            violation = SAFE_DIST - gap
            if violation > 0:
                cost += w_collision * (violation ** 2)/count
            
            # --- Constraints as Penalties ---
            # violate speed bounds,
            if v_next < v_vals[0]: 
                cost += 10000 * (v_vals[0] - v_next)**2
            elif v_next > v_vals[-1]: 
                cost += 10000 * (v_next - v_vals[-1])**2
            
            # violate distance bounds 
            if d_next < d_vals[0]:
                cost += 10000 * (d_vals[0] - d_next)**2
            
            # --- Standard Cost ---
            cost += cost_step(v_next, a, a_prev, v_curr, d_next, d_curr)
            
            # Update state for next step
            d_curr, v_curr = d_next, v_next
            count += 1
            a_prev = a
            
        # Terminal Cost (Distance to Target)
        dist_diff = d_curr - TARGET_D
        cost += w_f * dist_diff**2
        
        return cost

    # Initial guess: assume 0 acceleration for the whole horizon
    u_init = np.zeros(n_steps)
    
    # Hard bounds for acceleration (u)
    a_bounds = [(a_vals[0], a_vals[-1]) for _ in range(n_steps)]

    # Run the Optimizer
    result = minimize(
        objective, 
        u_init, 
        method='L-BFGS-B', 
        bounds=a_bounds,
        options={'maxiter': 50, 'disp': False}
    )

    # Return the first optimal control
    optimal_u = result.x
    return optimal_u[0]

# ==== Main Control Loop ====
print("Starting MPC Simulation...")


# Storage for plotting
accel_history = []
time_history = []
current_sim_time = 0

while traci.simulation.getMinExpectedNumber() > 0:
    traci.simulationStep()


    vehicle_ids = traci.vehicle.getIDList()
    
    # Dictionary to store positions
    vehicle_positions = {}

    for veh_id in vehicle_ids:
        if veh_id.startswith("t_0"):
            continue  # Skip controlled vehicle for now
        edge = traci.vehicle.getRoadID(veh_id)
        lane = traci.vehicle.getLaneIndex(veh_id)
        pos = traci.vehicle.getLanePosition(veh_id)
        if veh_id not in vehicle_positions.keys():
            vehicle_positions[veh_id] = {'edge': edge, 'lane': lane, 'pos': pos, 'dir': 'in', 'speed': traci.vehicle.getSpeed(veh_id)}
    
        if edge == "clusterJ5_J6_J7_J8_3":
            vehicle_positions[veh_id]['dir'] = 'inside'
        elif edge == "-E0.59":
            vehicle_positions[veh_id]['dir'] = 'outside'
        vehicle_positions[veh_id]['speed'] = traci.vehicle.getSpeed(veh_id)
        # 
        # print (f"Time {traci.simulation.getTime():.1f}s: Vehicle {veh_id} at position edge={edge}, pos={pos:.2f}, speed={speed:.2f} lane={lane}")    

    # time.sleep(2)  # Slow down for visualization (optional)
    
    if ctrl_vehicle_id in traci.vehicle.getIDList():
        traci.vehicle.setSpeedMode(ctrl_vehicle_id, 0b00000) # Disable SUMO driver
        
        # Sense Current State
        d_curr = get_distance_to_center(ctrl_vehicle_id)
        v_curr = traci.vehicle.getSpeed(ctrl_vehicle_id)
        # print(f"Time {traci.simulation.getTime():.1f}s: Vehicle {ctrl_vehicle_id} d={d_curr}, v={v_curr}")

        # Check Control Logic
        if d_curr is not None:
            if d_curr > TARGET_D: 
                # We are in the zone (approaching OR leaving, but not finished)
                
                # 
                
                # Optimize (MPC Step)
                # Calculates 25 steps into future, returns the immediate best speed
                # next_speed = solve_mpc_trajectory(d_curr, v_curr)
                a_cmd = solve_mpc_gradient_MA(d_curr, v_curr, vehicle_positions)


                # Calculate the effective accelerati
                applied_accel = a_cmd
                
                # Store for plotting
                accel_history.append(applied_accel)
                time_history.append(traci.simulation.getTime())
                
                # Actuate
                traci.vehicle.setAcceleration(ctrl_vehicle_id, a_cmd, duration=dt)
                
                # Logging
                print(f"MPC Update: d={d_curr:.2f}, v_curr={v_curr:.2f} -> Cmd={a_cmd:.2f}")

            else:
                # Vehicle has passed the target (d < -50)
                # Release control back to SUMO or keep constant speed
                # print("Target reached. Releasing control.")
                traci.vehicle.setSpeedMode(ctrl_vehicle_id, 0b11111) # Re-enable SUMO driver
                pass 
        else:
            # Vehicle is on some other edge (before start or far after)
            pass


# ==== Plotting Acceleration ====
plt.figure(figsize=(10, 5))

# Plot the acceleration history
plt.plot(time_history, accel_history, 'b-', label='Applied Acceleration')
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)

# Add labels and limits
plt.xlabel('Simulation Time (s)')
plt.ylabel('Acceleration $(m/s^2)$')
plt.title('MPC Control Action: Acceleration over Time')
plt.grid(True)
plt.legend()

# Show constraints (optional)
plt.axhline(2, color='r', linestyle=':', label='Max Accel (+2)')
plt.axhline(-2, color='r', linestyle=':', label='Max Decel (-2)')
plt.legend()

plt.show()

traci.close()

