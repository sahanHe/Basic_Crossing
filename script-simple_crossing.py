import os 
import sys
import time 
from matplotlib import pyplot as plt
import numpy as np
from scipy.optimize import minimize
from utils import get_distance_to_center, cost_step, read_junction_cords
from optimizers.game import solve_mpc_game_theory_IBR

from Param import OUTGOING_EDGE
from Param import INCOMING_EDGE
from Param import JUNCTION_ID
from Param import CTRL_VEHICLE_ID
from Param import dt, n_steps, d_vals, v_vals, a_vals
from Param import TARGET_D
from Param import W_a, W_v, W_f, W_prog, W_collision



# Check for SUMO_HOME
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")


import traci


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



# ==== Main Control Loop ====
print("Starting MPC Simulation...")


# Storage for plotting
accel_history = []
time_history = []
current_sim_time = 0

junction_path = read_junction_cords("lane_2_path.txt")

while traci.simulation.getMinExpectedNumber() > 0:
    traci.simulationStep()


    vehicle_ids = traci.vehicle.getIDList()
    print(traci.vehicle.getRoute(CTRL_VEHICLE_ID))
    print(traci.vehicle.getPosition(CTRL_VEHICLE_ID))
    print(traci.vehicle.getLanePosition(CTRL_VEHICLE_ID))
    print(traci.vehicle.getRoadID(CTRL_VEHICLE_ID))

    
    ### Dictionary to store positions for other planners
    # vehicle_positions = {}

    # for veh_id in vehicle_ids:
    #     if veh_id.startswith("t_0"):
    #         continue  # Skip controlled vehicle for now
    #     edge = traci.vehicle.getRoadID(veh_id)
    #     lane = traci.vehicle.getLaneIndex(veh_id)
    #     pos = traci.vehicle.getLanePosition(veh_id)
    #     if veh_id not in vehicle_positions.keys():
    #         vehicle_positions[veh_id] = {'edge': edge, 'lane': lane, 'pos': pos, 'dir': 'in', 'speed': traci.vehicle.getSpeed(veh_id)}
    
    #     if edge == "clusterJ5_J6_J7_J8_3":
    #         vehicle_positions[veh_id]['dir'] = 'inside'
    #     elif edge == "-E0.59":
    #         vehicle_positions[veh_id]['dir'] = 'outside'
    #     vehicle_positions[veh_id]['speed'] = traci.vehicle.getSpeed(veh_id)
    #     vehicle_positions[veh_id]['accel'] = traci.vehicle.getAcceleration(veh_id)
        # 
        # print (f"Time {traci.simulation.getTime():.1f}s: Vehicle {veh_id} at position edge={edge}, pos={pos:.2f}, speed={speed:.2f} lane={lane}")    

    # time.sleep(2)  # Slow down for visualization (optional)


    ### for game based trajectory planner

    vehicle_positions = {}

    for veh_id in vehicle_ids:
        edge = traci.vehicle.getRoadID(veh_id)
        lane = traci.vehicle.getLaneIndex(veh_id)
        pos = traci.vehicle.getLanePosition(veh_id)

        if veh_id not in vehicle_positions.keys():
            vehicle_positions[veh_id] = {'edge': edge, 'lane': lane, 'd0': pos, 'dir': 'in', 'v0': traci.vehicle.getSpeed(veh_id)}
    
        if "Junction" in edge:
            vehicle_positions[veh_id]['dir'] = 'inside'
        elif edge == "-E0.59":
            vehicle_positions[veh_id]['dir'] = 'outside'
        
        vehicle_positions[veh_id]['speed'] = traci.vehicle.getSpeed(veh_id)
        vehicle_positions[veh_id]['accel'] = traci.vehicle.getAcceleration(veh_id)

        vehicle_positions[veh_id]['pos0'] = traci.vehicle.getPosition(veh_id)
        vehicle_positions[veh_id]['angle'] = traci.vehicle.getAngle(veh_id)
    
    if CTRL_VEHICLE_ID in traci.vehicle.getIDList():
        # print(traci.vehicle.getRoute(CTRL_VEHICLE_ID))
        # print(traci.lane.getIDList())
        # print(traci.lane.getShape("E1_0"))
        # print(traci.lane.getShape("E1_1"))
        # print(traci.lane.getShape("E1_2"))
        # break

        # # print(traci.lane.getShape("clusterJ5_J6_J7_J8_3"))
        # # ==== Usage inside your simulation loop ====
        # coords = get_future_cartesian_path(CTRL_VEHICLE_ID)
        # print(f"First 5 waypoints for v_0: {coords}")
        # break
        traci.vehicle.setSpeedMode(CTRL_VEHICLE_ID, 0b00000) # Disable SUMO driver
        
        # Sense Current State
        d_curr = get_distance_to_center(CTRL_VEHICLE_ID, junction_path)
        # print(f"Vehicle {CTRL_VEHICLE_ID} at position {d_curr}")
        v_curr = traci.vehicle.getSpeed(CTRL_VEHICLE_ID)
        # print(f"Time {traci.simulation.getTime():.1f}s: Vehicle {CTRL_VEHICLE_ID} d={d_curr}, v={v_curr}")

        # Check Control Logic
        if d_curr is not None:
            if d_curr > TARGET_D: 
                # We are in the zone (approaching OR leaving, but not finished)
                
                # 
                
                # Optimize (MPC Step)
                # Calculates 25 steps into future, returns the immediate best speed
                # next_speed = solve_mpc_trajectory(d_curr, v_curr)
                a_cmd = solve_mpc_game_theory_IBR(vehicle_positions)


                # Calculate the effective accelerati
                applied_accel = a_cmd
                
                # Store for plotting
                accel_history.append(applied_accel)
                time_history.append(traci.simulation.getTime())
                
                # Actuate
                traci.vehicle.setAcceleration(CTRL_VEHICLE_ID, a_cmd, duration=dt)
                
                # Logging
                # print(f"MPC Update: d={d_curr:.2f}, v_curr={v_curr:.2f} -> Cmd={a_cmd:.2f}")

            else:
                # Vehicle has passed the target (d < -50)
                # Release control back to SUMO or keep constant speed
                # print("Target reached. Releasing control.")
                traci.vehicle.setSpeedMode(CTRL_VEHICLE_ID, 0b11111) # Re-enable SUMO driver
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

