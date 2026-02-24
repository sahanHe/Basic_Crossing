import sys
import os
import numpy as np
# Check for SUMO_HOME
if 'SUMO_HOME' in os.environ:
    tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
    sys.path.append(tools)
else:
    sys.exit("Please declare environment variable 'SUMO_HOME'")


from Param import INCOMING_EDGE, JUNCTION_ID, LEFT_LANE, OUTGOING_EDGE
from Param import CTRL_VEHICLE_ID
from Param import dt, n_steps, d_vals, v_vals, a_vals
from Param import TARGET_D
from Param import W_a, W_v, W_f, W_prog, W_collision
import traci


INCOMING_EDGE_LENGTH = LEFT_LANE[1][1] - LEFT_LANE[0][1]

# ==== Helper: continuous distance to center ====
def get_distance_to_center(veh_id, junction_path):
    """
    Returns positive distance when approaching center, 
    negative distance when moving away.
    """
    edge = traci.vehicle.getRoadID(veh_id)
    # print(f"Vehicle {veh_id} on edge {edge}")
    pos = traci.vehicle.getLanePosition(veh_id)
    
    # print(f"Vehicle {veh_id} on edge {edge} at position {pos}")

    if edge == INCOMING_EDGE:
        control = True
        traci.vehicle.setSpeedMode(veh_id, 0b00000) # Disable SUMO driver
        return INCOMING_EDGE_LENGTH + junction_path[-1][1] - pos
    elif JUNCTION_ID in edge:
        print("############JUNCTION MODE##########")
        return junction_path[-1][1]- pos
    elif edge == OUTGOING_EDGE and pos <= 5:
        # traci.vehicle.setSpeedMode(veh_id, 0b11111) # Re-enable SUMO driver
        return -1.0 * pos
    elif edge == OUTGOING_EDGE and pos > 5:
        traci.vehicle.setSpeedMode(veh_id, 0b11111) # Re-enable SUMO driver
        return None
    else:
        # Not in control zone logic
        return None

# ==== Cost Function ====
def cost_step(v_next, a, a_prev, v_prev, d_next=None, d_prev=None, cost_dictionary={}):
    cost = W_a * ((a - a_prev)**2) / (a_vals[-1] - a_vals[0])**2  # Penalty for acceleration change
    cost += W_v * ((v_next - v_prev)**2)/(a_vals[0]*dt)**2
    cost_dictionary["accel"] +=    float(cost)
    cost_dictionary["velocity"] += float(W_v * ((v_next - v_prev)**2)/(a_vals[0]*dt)**2)

    # progress reward
    if d_prev is not None and d_next is not None:
        cost -= W_prog * (d_prev - d_next)/abs((v_vals[-1]-a_vals[0]*dt)*dt + 0.5*a_vals[-1]*dt**2)  # Reward for progress towards goal
        cost_dictionary["progress"] += float(-1* W_prog * (d_prev - d_next)/abs((v_vals[-1]-a_vals[0]*dt)*dt + 0.5*a_vals[-1]*dt**2))

    return cost


def get_future_cartesian_path(veh_id):
    """
    Returns a list of (x, y) coordinates representing the vehicle's 
    planned path, including the curved intersection geometry.
    """
    path_coords = []
    
    # 1. Get the list of edges the vehicle plans to take
    route_edges = traci.vehicle.getRoute(veh_id)
    curr_route_idx = traci.vehicle.getRouteIndex(veh_id)
    
    if curr_route_idx < 0:
        return path_coords # Vehicle hasn't spawned yet
        
    future_edges = route_edges[curr_route_idx:]
    
    # 2. Get the specific lane the vehicle is currently on
    curr_lane = traci.vehicle.getLaneID(veh_id)
    
    # If the vehicle is currently in an intersection, curr_lane starts with ':'
    if curr_lane:
        path_coords.extend(traci.lane.getShape(curr_lane))
    
    # 3. Loop through the remaining edges to build the future path
    for i in range(len(future_edges) - 1):
        current_edge = future_edges[i]
        next_edge = future_edges[i+1]
        
        # Assume the vehicle stays in the current lane index, or defaults to 0
        # (You can make this smarter by tracking traci.vehicle.getBestLanes())
        lane_index = curr_lane.split('_')[-1] if curr_lane else "0"
        search_lane = f"{current_edge}_{lane_index}"
        
        try:
            # 4. Find the "Internal Lane" (The intersection curve)
            # We look at all connections leaving our current lane
            links = traci.lane.getLinks(search_lane)
            
            for link in links:
                approached_lane = link[0]    # e.g., "EdgeB_1"
                internal_lane = link[4]      # e.g., ":Junction1_3_0" (The curve!)
                
                # If this link connects to our planned next edge...
                if approached_lane.startswith(next_edge):
                    # Add the curved intersection coordinates
                    if internal_lane: 
                        path_coords.extend(traci.lane.getShape(internal_lane))
                    
                    # Add the straight coordinates of the next road
                    path_coords.extend(traci.lane.getShape(approached_lane))
                    
                    # Update curr_lane for the next loop iteration
                    curr_lane = approached_lane
                    break
                    
        except traci.exceptions.TraCIException:
            pass # Edge case where lane doesn't exist
            
    # Remove duplicate consecutive points (happens at lane boundaries)
    clean_coords = []
    for pt in path_coords:
        if not clean_coords or clean_coords[-1] != pt:
            clean_coords.append(pt)
            
    return clean_coords


def predict_other_vehicle_at_t(data, u_seq, t_idx, dt):
    """Helper to project where an opponent will be at a future time step."""
    curr_v = data['v0']
    curr_pos = np.array(data['pos0'])
    angle = np.radians(data['angle'])
    
    # Project up to time t_idx
    for i in range(t_idx + 1):
        a = u_seq[i]
        vx = curr_v * np.sin(angle)
        vy = curr_v * np.cos(angle)
        
        curr_pos[0] += vx * dt + 0.5 * a * dt**2
        curr_pos[1] += vy * dt + 0.5 * a * dt**2
        curr_v += a * dt
        
    return curr_pos

def read_junction_cords(path="junction_coords.txt"):
    junction_coords = []
    with open(path, 'r') as f:
        for line in f:
            x_str, y_str, angle_str = line.strip().split(',')
            junction_coords.append((float(x_str), float(y_str), float(angle_str)))
    return junction_coords
